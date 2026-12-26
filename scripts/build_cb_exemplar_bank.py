"""Round 8: build the verified CypherBench exemplar bank (docs/round8_notes.md).

Every train question of the given graphs is converted from its gold Cypher to AGGREGATE_PROJECT
tool arguments, executed through the live executor with the current default repairs, and kept
only if it reproduces the gold rows (EX = 1). Writes bank.jsonl, bank_emb.npy (masked-question
embeddings) and coverage.json; exits 3 if the bank gate fails.

    python scripts/build_cb_exemplar_bank.py --out artifacts/cb_exemplars \
        --graphs art,soccer,terrorist_attack
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.exemplars.bank import ExemplarRecord, compact_ast_json, mask_question
from witness_rag.exemplars.cypher_to_ast import (
    UnsupportedCypher,
    convert_gold_cypher,
    cypher_literals,
)
from witness_rag.exemplars.verify import bank_gate, verify_spec
from witness_rag.ingest.cypherbench_loader import load_cypherbench_questions
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.runtime.live_graph import open_live_graph
from witness_rag.vector.faiss_mmap import Qwen3Embedder

QA = Path("data/raw/cypherbench/fd80c26a9f5447e4c9ba952cc70575544117306c/train.json")


def _new_counts() -> dict[str, int]:
    return {"total": 0, "converted": 0, "verified": 0}


def build(graphs: list[str], qa_path: Path) -> tuple[list[ExemplarRecord], dict[str, Any]]:
    budget = AgentBudgetConfig()
    records: list[ExemplarRecord] = []
    totals = _new_counts()
    pairs: dict[str, dict[str, int]] = defaultdict(_new_counts)
    per_graph: dict[str, dict[str, int]] = defaultdict(_new_counts)
    reasons: Counter[str] = Counter()
    for graph in graphs:
        questions = load_cypherbench_questions(qa_path, graph_filter=graph)
        with open_live_graph(f"cypherbench_{graph}", Path(f"artifacts/cypherbench_{graph}")) as c:
            executor = OperatorExecutor(c.client, c.registry, compiler=c.compiler)
            executor.distinct_by_node = budget.distinct_by_node  # same flags as live_runner
            executor.ast_repair_v2 = budget.ast_repair_v2
            executor.superlative_one = budget.superlative_one
            executor.ast_repair_v3 = budget.ast_repair_v3
            executor.ast_repair_v4 = budget.ast_repair_v4
            for q in questions:
                pair = f"{q.match_category}|{q.return_category}"
                for bucket in (totals, pairs[pair], per_graph[graph]):
                    bucket["total"] += 1
                if q.answer_rows is None:
                    reasons["no gold rows"] += 1
                    continue
                template = {"match_category": q.match_category,
                            "return_pattern_id": q.return_category}
                try:
                    spec = convert_gold_cypher(q.gold_cypher, template)
                except UnsupportedCypher as exc:
                    reasons[f"unsupported: {exc.reason}"] += 1
                    continue
                for bucket in (totals, pairs[pair], per_graph[graph]):
                    bucket["converted"] += 1
                ok, note = verify_spec(executor, q.question, spec, q.answer_rows, q.gold_cypher)
                if not ok:
                    reasons[f"verify: {note.split(' (')[0].split(':')[0]}"] += 1
                    continue
                for bucket in (totals, pairs[pair], per_graph[graph]):
                    bucket["verified"] += 1
                records.append(ExemplarRecord(
                    qid=q.qid, graph=graph, question=q.question,
                    masked_question=mask_question(q.question, cypher_literals(q.gold_cypher)),
                    match_category=q.match_category, return_pattern_id=q.return_category,
                    ast_json=compact_ast_json(spec),
                ))
            print(f"{graph}: {per_graph[graph]}", flush=True)
    stats: dict[str, Any] = {
        **totals, "graphs": dict(per_graph), "pairs": dict(sorted(pairs.items())),
        "drop_reasons": dict(reasons.most_common()),
    }
    return records, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/cb_exemplars"))
    ap.add_argument("--graphs", default="art,soccer,terrorist_attack")
    ap.add_argument("--qa", type=Path, default=QA)
    ap.add_argument("--embed-device", default="cpu")
    args = ap.parse_args()
    graphs = [g.strip() for g in args.graphs.split(",") if g.strip()]
    records, stats = build(graphs, args.qa)
    manifest = json.loads(
        Path(f"artifacts/cypherbench_{graphs[0]}/manifest.json").read_text(encoding="utf-8")
    )
    embedder = Qwen3Embedder(model_id=manifest["embedding_model_id"],
                             device=args.embed_device, dim=manifest["embedding_dim"])
    vectors = np.asarray(
        embedder.encode([r.masked_question for r in records], is_query=True), dtype=np.float32
    )
    gate = bank_gate(stats)
    stats.update(kept=len(records), embedding_model_id=manifest["embedding_model_id"],
                 verified_rate=stats["verified"] / max(stats["total"], 1), gate_passed=gate)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bank.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8"
    )
    np.save(args.out / "bank_emb.npy", vectors)
    (args.out / "coverage.json").write_text(
        json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"kept {len(records)}/{stats['total']} ({stats['verified_rate']:.1%}); gate {gate}")
    return 0 if gate else 3


if __name__ == "__main__":
    sys.exit(main())
