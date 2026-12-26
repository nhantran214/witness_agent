"""Paired before/after of the WitnessRank Tier-2 parser fix (docs/backbone_diagnostic.md §8.5).

The fix reads candidate numbers under `ranked_element_ids` as prompt keys [1..M]; before it,
such replies were dropped and the Tier-1 (packed) order was kept. Tier-2 runs after
SUBMIT_WITNESS, so the trajectory is the same either way and the pre-fix ranking can be rebuilt
exactly from a post-fix run: the parsed numbers say where each re-ordered candidate sat in the
packed list, and the candidates the model did not mention follow in packed order.

    .venv/bin/python scripts/rerank_fix_ab.py artifacts/runs/rerank_fix_val100_qwen3_32b_awq \
        --config configs/experiments/rerank_fix_val100.yaml
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from witness_rag.eval.stats import exact_mcnemar_test
from witness_rag.runtime.experiment import PhaseAConfig, _load_queries


def _numbers(reply: str) -> list[int] | None:
    """Candidate numbers the pre-fix parser ignored; None if the reply was parsed before."""
    try:
        p = json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(p, dict) or (isinstance(p.get("ranking"), list) and p["ranking"]):
        return None
    raw = p.get("ranked_element_ids")
    if not isinstance(raw, list):
        return None
    out: list[int] = []
    for x in raw:
        s = str(x).strip().strip("[]")
        if s.isdigit() and int(s) not in out:
            out.append(int(s))
    return out or None


def pre_fix_order(post: list[str], nums: list[int]) -> list[str]:
    """Rebuild the packed (Tier-1) order from the post-fix order and the parsed numbers."""
    m = len(post)
    valid = [k for k in nums if 1 <= k <= m]
    packed: list[str | None] = [None] * m
    for i, k in enumerate(valid):
        packed[k - 1] = post[i]
    rest = iter(post[len(valid):])
    return [e if e is not None else next(rest) for e in packed]


def _metrics(ranked: list[int], gold: set[int]) -> dict[str, float]:
    rr = next((1.0 / i for i, d in enumerate(ranked[:20], 1) if d in gold), 0.0)
    return {"hit@1": float(bool(ranked) and ranked[0] in gold),
            "hit@5": float(bool(set(ranked[:5]) & gold)), "mrr": rr}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("artifacts/cache/phase_a.sqlite"))
    args = ap.parse_args(argv)

    cfg = PhaseAConfig(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    gold = {str(q.query_id): {int(x) for x in q.gold_answer_ids}
            for s in cfg.splits for q in _load_queries(s, seed=cfg.seed, limit=None,
                                                         allow_test_eval=True)}
    db = sqlite3.connect(f"file:{args.cache}?mode=ro", uri=True)
    replies = {json.loads(mj)["prompt_prefix_hash"].split(":", 1)[1]: json.loads(rj).get("content")
               or "" for rj, mj in db.execute(
                   "SELECT response_json, metadata_json FROM llm_cache "
                   "WHERE metadata_json LIKE '%witness_rank_tier2:%'")}
    outcomes = {str(r["query_id"]): r for r in map(json.loads, (args.run_dir / "outcomes.jsonl")
                .read_text().splitlines()) if r.get("method") == "witness_agent"}

    rows: list[dict[str, Any]] = []
    for line in (args.run_dir / "traces.jsonl").read_text().splitlines():
        t = json.loads(line)
        qid = str((t.get("request") or {}).get("query_id", ""))
        if qid not in outcomes or qid not in gold:
            continue
        out = outcomes[qid]
        e2d = {c["element_id"]: int(c["domain_id"])
               for c in (t.get("phase1_regime_b") or {}).get("candidates") or []
               if c.get("domain_id") is not None}
        v = t.get("witness_rank_tier2") or {}
        post = [e for e in v.get("ranked_element_ids") or []]
        nums = _numbers(replies.get(v.get("prompt_hash") or "", "")) if len(post) > 1 else None
        after = out["scores"]
        before = dict(after)
        if nums and all(e in e2d for e in post):
            tail = list(out["predicted_top"])[len(post):]
            reproduced = _metrics([e2d[e] for e in post] + tail, gold[qid])
            if reproduced["hit@1"] != after["hit@1"]:  # reconstruction must reproduce the run
                print(f"warning: q{qid} post-fix order does not reproduce the reported hit@1")
            before = _metrics([e2d[e] for e in pre_fix_order(post, nums)] + tail, gold[qid])
        rows.append({"qid": qid, "affected": bool(nums), "before": before, "after": after})

    n = len(rows)
    print(f"{args.run_dir.name}: n={n}, replies the old parser dropped: "
          f"{sum(r['affected'] for r in rows)} ({sum(r['affected'] for r in rows) / n:.1%})")
    for k in ("hit@1", "hit@5", "mrr"):
        b = sum(r["before"][k] for r in rows) / n * 100
        a = sum(r["after"][k] for r in rows) / n * 100
        print(f"  {k:6s} before {b:5.1f}  after {a:5.1f}  ({a - b:+.1f})")
    mc = exact_mcnemar_test([r["before"]["hit@1"] == 1 for r in rows],
                            [r["after"]["hit@1"] == 1 for r in rows])
    print(f"  hit@1 McNemar: {mc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
