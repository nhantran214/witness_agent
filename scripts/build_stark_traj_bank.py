"""Round 9: build the STaRK trajectory exemplar bank (docs/round9_notes.md).

Reads train-split harvest runs (outcomes.jsonl + traces.jsonl), keeps every question the agent
answered with hit@1 = 1 through its own non-empty SUBMIT_WITNESS, with no verifier rejection
and no anchor-completion top-1 (so the shown calls produced the answer), compacts the steps the
witness depends on (no clause_ids, exemplar-local handles, <= 1500 chars) and
writes coverage.json, plus bank.jsonl and bank_emb.npy (raw-question embeddings) only if at
least 300 exemplars survive (bank gate; exit 3 otherwise).

    python scripts/build_stark_traj_bank.py --run artifacts/runs/sx_harvest [--run ...] \
        --out artifacts/stark_exemplars
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from witness_rag.exemplars.trajectory import TrajectoryRecord, compact_trajectory, witness_steps

MIN_BANK = 300
_PRE_GROUNDED = re.compile(r"PRE_GROUNDED: .* -> (\S+)$")


def _last_by_qid(path: Path, qid_of: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            qid = qid_of(row)
            if qid is not None:
                out[str(qid)] = row  # a resumed run's last row per question wins
    return out


def _pre_grounded(diagnostics: list[Any]) -> frozenset[str]:
    """Handles the system anchored before the first turn (`PRE_GROUNDED: name -> p_1`)."""
    out = set()
    for d in diagnostics:
        m = _PRE_GROUNDED.match(str(d))
        if m:
            out.add(m.group(1))
    return frozenset(out)


def collect(*run_dirs: Path) -> tuple[list[TrajectoryRecord], dict[str, int]]:
    outcomes: dict[str, dict[str, Any]] = {}
    traces: dict[str, dict[str, Any]] = {}
    for run_dir in run_dirs:
        outcomes |= _last_by_qid(
            run_dir / "outcomes.jsonl",
            lambda o: o["query_id"] if o.get("method") == "witness_agent" else None,
        )
        traces |= _last_by_qid(run_dir / "traces.jsonl", lambda t: t["request"]["query_id"])
    stats = {"outcomes": len(outcomes), "hit1": 0, "kept": 0, "no_own_witness": 0,
             "verifier_rejected": 0, "anchor_completion_top": 0, "too_long_or_empty": 0}
    records: list[TrajectoryRecord] = []
    for qid, o in outcomes.items():
        if float(o["scores"].get("hit@1", 0.0)) < 1.0 or qid not in traces:
            continue
        stats["hit1"] += 1
        trace = traces[qid]
        diagnostics = list(trace.get("error_diagnostics") or [])
        steps = witness_steps(trace.get("steps") or [])
        if steps is None:
            stats["no_own_witness"] += 1
            continue
        if trace.get("verifier_rejections"):
            stats["verifier_rejected"] += 1
            continue
        if any(str(d).startswith("ANCHOR_COMPLETION_TOP") for d in diagnostics):
            stats["anchor_completion_top"] += 1  # top-1 came from anchor completion
            continue
        calls = compact_trajectory(steps, pre_grounded=_pre_grounded(diagnostics))
        if calls is None:
            stats["too_long_or_empty"] += 1
            continue
        records.append(TrajectoryRecord(qid=qid, question=trace["request"]["query"], calls=calls))
    stats["kept"] = len(records)
    return records, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, action="append",
                    help="harvest run dir (repeatable; default artifacts/runs/sx_harvest)")
    ap.add_argument("--out", type=Path, default=Path("artifacts/stark_exemplars"))
    ap.add_argument("--manifest", type=Path, default=Path("artifacts/stark_prime/manifest.json"))
    ap.add_argument("--embed-device", default="cpu")
    args = ap.parse_args()
    records, stats = collect(*(args.run or [Path("artifacts/runs/sx_harvest")]))
    from witness_rag.vector.faiss_mmap import Qwen3Embedder  # heavy import, after collect

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    embedder = Qwen3Embedder(model_id=manifest["embedding_model_id"],
                             device=args.embed_device, dim=manifest["embedding_dim"])
    vectors = np.asarray(
        embedder.encode([r.question for r in records], is_query=True), dtype=np.float32
    ).reshape(len(records), manifest["embedding_dim"])
    gate = len(records) >= MIN_BANK
    report: dict[str, Any] = {**stats, "embedding_model_id": manifest["embedding_model_id"],
                              "min_bank": MIN_BANK, "gate_passed": gate}
    args.out.mkdir(parents=True, exist_ok=True)
    if gate:  # a failed bank is never left where a treatment run would load it
        (args.out / "bank.jsonl").write_text(
            "".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8"
        )
        np.save(args.out / "bank_emb.npy", vectors)
    (args.out / "coverage.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"kept {len(records)} of {stats['hit1']} hit@1 successes "
          f"({stats['outcomes']} harvested); gate {gate}")
    return 0 if gate else 3


if __name__ == "__main__":
    sys.exit(main())
