"""Replay the final AGGREGATE_PROJECT spec of CB dev traces through the current executor.

Run from the repo root with PYTHONPATH pointing at the src tree to test (old or new):
    PYTHONPATH=<src> python cb_replay.py OUT.jsonl RUN [RUN ...]
Scores each replayed spec's raw rows with the official EX, so old vs new isolates the
deterministic repair/compiler changes from LLM noise (trajectories are not re-run).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from witness_rag.contracts.clauses import OperatorName, OutputMode
from witness_rag.contracts.trace import RetrievalTrace
from witness_rag.ingest.cypherbench_loader import load_cypherbench_questions
from witness_rag.memory.workspace import Workspace
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.runtime.live_graph import open_live_graph
from witness_rag.runtime.scoring import score_cypherbench_rows

QA = Path("data/raw/cypherbench/fd80c26a9f5447e4c9ba952cc70575544117306c/train.json")
_SPEC_KEYS_DROP = {"bound_clause_ids"}


def last_spec(trace: dict[str, Any]) -> dict[str, Any] | None:
    for step in reversed(trace["steps"]):
        args = step["arguments"]
        if step["operator"] == "AGGREGATE_PROJECT":
            return {k: v for k, v in args.items() if v is not None}
        spec = args.get("compiled_plan_spec")
        if step["operator"] == "SUBMIT_WITNESS" and spec:
            out = {k: v for k, v in spec.items() if k not in _SPEC_KEYS_DROP and v is not None}
            out["clause_ids"] = spec.get("bound_clause_ids") or args.get("claimed_clause_ids")
            return out
    return None


def main() -> None:
    out_path, runs = Path(sys.argv[1]), sys.argv[2:]
    gold = {
        q.qid: q for q in load_cypherbench_questions(QA, graph_filter="terrorist_attack")
    }
    with open_live_graph(
        "cypherbench_terrorist_attack", Path("artifacts/cypherbench_terrorist_attack")
    ) as g, out_path.open("w") as fh:
        ex = OperatorExecutor(g.client, g.registry, compiler=g.compiler,
                              output_mode=OutputMode.EXACT_TABLE)
        for run in runs:
            for line in Path(f"artifacts/runs/{run}/traces.jsonl").open():
                t = json.loads(line)
                qid = t["request"]["query_id"]
                spec = last_spec(t)
                rec: dict[str, Any] = {"run": run, "qid": qid, "has_spec": spec is not None}
                if spec is not None:
                    ex.question = t["request"]["query"]
                    plan = RetrievalTrace.model_validate(t).final_plan
                    res = ex.execute(
                        OperatorName.AGGREGATE_PROJECT, spec,
                        Workspace(db_snapshot_id=t["db_snapshot_id"]),
                        clause_plan=plan, max_steps=10,
                    )
                    q = gold[qid]
                    rows = list(res.raw_rows) if res.ok else []
                    rec.update(
                        ok=res.ok, error=res.error_code, n_rows=len(rows),
                        ex=score_cypherbench_rows(
                            rows, q.answer_rows or (), gold_cypher=q.gold_cypher
                        )["ex"],
                        notes=[n for n in res.extra_notes if "AST_REPAIR" in n][:3],
                    )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
