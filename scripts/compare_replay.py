"""Check that a replay from the LLM cache gives the same answers as the run it replays.

Usage: python scripts/compare_replay.py BASE REPLAY   (run directories under artifacts/runs)
Prints what differs in the answers, scores and statuses, and how the evidence levels moved.
Exit code 1 if an answer that was replayed entirely from the cache differs.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def load(run: str) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    root = Path("artifacts/runs") / run
    outcomes = {o["query_id"]: o for o in map(json.loads, (root / "outcomes.jsonl").open())}
    out = {}
    for line in (root / "traces.jsonl").open():
        t = json.loads(line)
        qid = t["request"]["query_id"]
        if qid in outcomes:
            out[qid] = (outcomes[qid], t["final_artifact"])
    return out


def answer(artifact: dict[str, Any]) -> str:
    table = (artifact.get("clause_proofs") or {}).get("aggregate_results") or {}
    ranked = [c["domain_id"] for c in artifact.get("ranked_candidates") or ()]
    return json.dumps([ranked, table.get("rows")], sort_keys=True, default=str)


def main() -> int:
    base, new = load(sys.argv[1]), load(sys.argv[2])
    changed, fresh = [], 0
    levels: Counter[tuple[str, str]] = Counter()
    for qid in base.keys() & new.keys():
        (o1, a1), (o2, a2) = base[qid], new[qid]
        levels[str(a1.get("evidence_level")), str(a2.get("evidence_level"))] += 1
        same = (answer(a1), o1["scores"], o1["status"]) == (answer(a2), o2["scores"], o2["status"])
        # A miss is an LLM call the base run did not make: not a replay any more.
        missed = o2["cache_hits"] < o2["llm_turns"]
        fresh += missed
        if not same and not missed:
            changed.append(qid)
    print(f"{len(base)} / {len(new)} questions, {len(base.keys() & new.keys())} in both; "
          f"{fresh} needed a new LLM call; {len(changed)} replayed answers differ {changed[:5]}")
    for (old, now), n in levels.most_common():
        print(f"  {n:5d}  {old} -> {now}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
