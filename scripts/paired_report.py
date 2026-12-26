"""Pooled paired A/B report over run directories in artifacts/runs (markdown on stdout).

    python scripts/paired_report.py cb base1,base2,base3 treat1,treat2,treat3 [--gate cbx]

base_i is paired with treat_i on query_id (witness_agent outcomes; a resumed run's last
outcome per question wins). With --gate cbx (CB) or stx (STaRK) the round-8/9 decision is
printed last.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from witness_rag.eval.paired import cbx_gate, paired_summary, stx_gate

RUNS = Path("artifacts/runs")
METRICS = {"cb": ("ex",), "stark": ("hit@1", "hit@5", "mrr", "recall@20")}
SIM_TIERS = ((0.0, 0.7, "< 0.70"), (0.7, 0.8, "0.70-0.80"), (0.8, 0.9, "0.80-0.90"),
             (0.9, 9.0, ">= 0.90"))
_TOP_SIM = re.compile(r"TRAJ_EXEMPLARS: top_sim=([0-9.]+)")


def load(run: str, runs: Path = RUNS) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in (runs / run / "outcomes.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            if o.get("method") == "witness_agent":
                out[o["query_id"]] = o
    return out


def load_top_sims(run: str, runs: Path = RUNS) -> dict[str, float]:
    """Round 9: query_id -> similarity of the nearest trajectory exemplar (treatment traces)."""
    out: dict[str, float] = {}
    for line in (runs / run / "traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            for d in t.get("error_diagnostics") or []:
                m = _TOP_SIM.match(str(d))
                if m:
                    out[str(t["request"]["query_id"])] = float(m.group(1))
    return out


def print_sim_tiers(pairs: list[tuple[dict[str, Any], dict[str, Any]]],
                    sims: dict[str, float], metric: str) -> None:
    print()
    print(f"| top_sim | n | base {metric} | treat {metric} | only-base | only-treat |")
    print("|---|---|---|---|---|---|")
    for lo, hi, label in SIM_TIERS:
        rows = [(b, t) for b, t in pairs if lo <= sims.get(b["query_id"], -1.0) < hi]
        if not rows:
            continue
        sb = [float(b["scores"].get(metric, 0.0)) for b, _ in rows]
        stt = [float(t["scores"].get(metric, 0.0)) for _, t in rows]
        only_b = sum(x >= 0.5 > y for x, y in zip(sb, stt, strict=True))
        only_t = sum(y >= 0.5 > x for x, y in zip(sb, stt, strict=True))
        print(f"| {label} | {len(rows)} | {100 * sum(sb) / len(rows):.2f} | "
              f"{100 * sum(stt) / len(rows):.2f} | {only_b} | {only_t} |")
    missing = sum(b["query_id"] not in sims for b, _ in pairs)
    if missing:
        print(f"\n{missing} paired questions have no TRAJ_EXEMPLARS note in the treatment traces")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", choices=sorted(METRICS))
    ap.add_argument("base")
    ap.add_argument("treat")
    ap.add_argument("--gate", choices=["cbx", "stx"])
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--by-run", action="store_true",
                    help="split table by base run instead of the outcomes' split field")
    ap.add_argument("--sim-tiers", action="store_true",
                    help="round 9: bucket pairs by the treatment's top exemplar similarity")
    ap.add_argument("--expect", type=int, default=None,
                    help="expected number of pairs; the gate is refused (exit 2) otherwise")
    args = ap.parse_args()
    bases, treats = args.base.split(","), args.treat.split(",")
    if len(bases) != len(treats):
        raise SystemExit("base and treat lists must have the same length")
    pairs = []
    sims: dict[str, float] = {}
    for b, t in zip(bases, treats, strict=True):
        ob, ot = load(b, args.runs_dir), load(t, args.runs_dir)
        if args.by_run:
            ob = {q: {**o, "split": b} for q, o in ob.items()}
        if args.sim_tiers:
            sims |= load_top_sims(t, args.runs_dir)
        pairs += [(ob[q], ot[q]) for q in sorted(set(ob) & set(ot))]
    print(f"## {args.bench}: {len(pairs)} paired runs ({', '.join(bases)} vs {', '.join(treats)})")
    print()
    summaries = {m: paired_summary(pairs, m) for m in METRICS[args.bench]}
    for m, s in summaries.items():
        lo, hi = s.ci95
        print(f"- {m}: {100 * s.base_mean:.2f} -> {100 * s.treat_mean:.2f} "
              f"({100 * s.diff:+.2f}, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]); "
              f"only-base {s.only_base} / only-treat {s.only_treat}, McNemar p={s.p:.4f}")
    s = summaries[METRICS[args.bench][0]]
    print()
    print("| cost | base | treat | change |")
    print("|---|---|---|---|")
    for f, (mb, mt, pct) in s.costs.items():
        print(f"| {f} | {mb:.1f} | {mt:.1f} | {pct:+.1f}% |")
    print()
    print(f"| status | base share | base {s.metric} | treat share | treat {s.metric} |")
    print("|---|---|---|---|---|")
    for st in sorted(set(s.base_by_status) | set(s.treat_by_status)):
        bs, bm = s.base_by_status.get(st, (0.0, 0.0))
        ts, tm = s.treat_by_status.get(st, (0.0, 0.0))
        print(f"| {st} | {bs:.1%} | {bm:.1%} | {ts:.1%} | {tm:.1%} |")
    print()
    print(f"| split | n | base {s.metric} | treat {s.metric} |")
    print("|---|---|---|---|")
    for sp, (n, mb, mt) in s.by_split.items():
        print(f"| {sp} | {n} | {100 * mb:.2f} | {100 * mt:.2f} |")
    if args.sim_tiers:
        print_sim_tiers(pairs, sims, s.metric)
    if args.gate:
        print()
        if args.expect is not None and len(pairs) != args.expect:
            print(f"GATE {args.gate}: REFUSED — {len(pairs)} of {args.expect} expected pairs "
                  "(a run is missing or incomplete)")
            return 2
        if args.gate == "stx":
            ok, why = stx_gate(summaries["hit@1"], summaries["hit@5"])
        else:
            ok, why = cbx_gate(s)
        print(f"GATE {args.gate}: PASS" if ok else f"GATE {args.gate}: FAIL — " + "; ".join(why))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
