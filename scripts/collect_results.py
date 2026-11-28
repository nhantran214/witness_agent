#!/usr/bin/env python3
"""Collect every experiment run into one results table (Markdown + CSV).

Reads `<run_dir>/outcomes.jsonl` (+ `summary.json` / `run_meta.json` when present) of each run,
so partially finished (still running or resumed) sweeps are reported too.

Per run, split and method:
- n and the quality metrics with 95% CIs (Wilson for hit@1 / EX, bootstrap for MRR);
- crashed queries;
- mean prompt tokens and seconds per query.

Benchmark-level rows:
- CypherBench "ALL" = micro EX over every test graph, as in the paper's Table 3;
- STaRK "test-0.1" = the official 10% subset (the protocol of the published LLM rerankers).

Paired tests vs witness_agent are run on shared queries: exact McNemar on hit@1 / EX and a
paired randomization test on MRR.

    python scripts/collect_results.py                      # all runs under artifacts/runs
    python scripts/collect_results.py --runs artifacts/runs/full_*   # selected runs
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from witness_rag.eval.stats import exact_mcnemar_test, paired_randomization_test, wilson_ci_95

STARK_SUBSET_INDEX = Path(
    "data/raw/stark/88269e23e90587f99476c5dd74e235a0877e69be/qa/prime/split/test-0.1.index"
)
REFERENCE = "witness_agent"
METHOD_ORDER = (
    "witness_agent",
    "ark_style_agent",
    "vss_llm_reranker",
    "hybrid_rag",
    "vss",
    "bm25",
    "cypherbench_zeroshot",
    "freeform_cypher",
)
ERROR_STATUSES = {"RUNTIME_ERROR", "OOM_ERROR"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def _method_key(m: str) -> tuple[int, str]:
    return (METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER), m)


def _row(rows: list[dict[str, Any]], bench: str) -> dict[str, Any]:
    n = len(rows)
    binary = "hit@1" if bench == "stark" else "ex"
    hits = sum(1 for r in rows if r["scores"].get(binary, 0.0) >= 1.0)
    _, lo, hi = wilson_ci_95(hits, n) if n else (0.0, 0.0, 0.0)
    out: dict[str, Any] = {
        "n": n,
        binary: hits / n if n else 0.0,
        f"{binary}_ci": (lo, hi),
        "errors": sum(1 for r in rows if r["status"] in ERROR_STATUSES),
        "prompt_tok": sum(r.get("prompt_tokens", 0) for r in rows) / n if n else 0.0,
        "sec_per_q": sum(r.get("wall_ms", 0.0) for r in rows) / n / 1000.0 if n else 0.0,
        "statuses": dict(Counter(r["status"] for r in rows).most_common(4)),
    }
    if bench == "stark":
        for m in ("hit@5", "recall@20", "mrr"):
            out[m] = sum(r["scores"].get(m, 0.0) for r in rows) / n if n else 0.0
        out["mrr_ci"] = _bootstrap_ci([r["scores"].get("mrr", 0.0) for r in rows])
    return out


def _paired(ref: dict[str, dict[str, Any]], other: dict[str, dict[str, Any]], bench: str) -> str:
    shared = sorted(set(ref) & set(other))
    if len(shared) < 2:
        return ""
    binary = "hit@1" if bench == "stark" else "ex"
    mc = exact_mcnemar_test(
        [ref[q]["scores"].get(binary, 0.0) >= 1.0 for q in shared],
        [other[q]["scores"].get(binary, 0.0) >= 1.0 for q in shared],
    )
    text = f"{binary} +{mc.a_only}/-{mc.b_only} p={mc.p_value:.2g}"
    if bench == "stark":
        rnd = paired_randomization_test(
            [ref[q]["scores"].get("mrr", 0.0) for q in shared],
            [other[q]["scores"].get("mrr", 0.0) for q in shared],
        )
        text += f"; MRR {rnd.observed_diff:+.3f} p={rnd.p_value:.2g}"
    return f"{text} (n={len(shared)})"


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def _ci(ci: tuple[float, float]) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def collect(run_dirs: Sequence[Path]) -> tuple[str, list[dict[str, Any]]]:
    subset_ids = (
        set(STARK_SUBSET_INDEX.read_text().split()) if STARK_SUBSET_INDEX.exists() else set()
    )
    md: list[str] = ["# Experiment results", ""]
    csv_rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        outcomes = _read_jsonl(run_dir / "outcomes.jsonl")
        if not outcomes:
            continue
        meta: dict[str, Any] = {}
        for name in ("run_meta.json", "summary.json"):
            if (run_dir / name).exists():
                meta.update(json.loads((run_dir / name).read_text(encoding="utf-8")))
        bench = outcomes[0]["benchmark"]
        md += [
            f"## {run_dir.name}",
            "",
            f"- model: `{meta.get('model_profile', '?')}` ({meta.get('model_id', '?')}), "
            f"git `{str(meta.get('git_sha', '?'))[:7]}`, benchmark `{bench}`",
            "",
        ]
        groups: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
        for o in outcomes:
            groups[o["split"]].setdefault(o["method"], {})[o["query_id"]] = o
        views = dict(groups)
        if bench == "cypherbench" and len(groups) > 1:
            merged: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for split, by_m in groups.items():
                for m, by_q in by_m.items():
                    merged[m].update({f"{split}:{q}": r for q, r in by_q.items()})
            views["ALL (micro)"] = dict(merged)
        if bench == "stark" and subset_ids:
            for split, by_m in list(groups.items()):
                sub = {
                    m: {q: r for q, r in by_q.items() if q in subset_ids}
                    for m, by_q in by_m.items()
                }
                if any(sub.values()):
                    views[f"{split} @ test-0.1"] = {m: v for m, v in sub.items() if v}
        for split, by_m in views.items():
            md.append(f"### {split}")
            md.append("")
            if bench == "stark":
                md.append(
                    "| method | n | hit@1 [95% CI] | hit@5 | R@20 | MRR [95% CI] "
                    "| vs witness | errors | prompt tok/q | s/q |"
                )
                md.append("|---|---|---|---|---|---|---|---|---|---|")
            else:
                md.append("| method | n | EX [95% CI] | vs witness | errors | prompt tok/q | s/q |")
                md.append("|---|---|---|---|---|---|---|")
            ref = by_m.get(REFERENCE, {})
            for m in sorted(by_m, key=_method_key):
                r = _row(list(by_m[m].values()), bench)
                cmp_ = "" if m == REFERENCE else _paired(ref, by_m[m], bench)
                if bench == "stark":
                    md.append(
                        f"| {m} | {r['n']} | {_fmt(r['hit@1'])} {_ci(r['hit@1_ci'])} | "
                        f"{_fmt(r['hit@5'])} | {_fmt(r['recall@20'])} | "
                        f"{_fmt(r['mrr'])} {_ci(r['mrr_ci'])} | {cmp_} | {r['errors']} | "
                        f"{r['prompt_tok']:.0f} | {r['sec_per_q']:.1f} |"
                    )
                else:
                    md.append(
                        f"| {m} | {r['n']} | {_fmt(r['ex'])} {_ci(r['ex_ci'])} | {cmp_} | "
                        f"{r['errors']} | {r['prompt_tok']:.0f} | {r['sec_per_q']:.1f} |"
                    )
                csv_rows.append(
                    {
                        "run": run_dir.name,
                        "model_profile": meta.get("model_profile"),
                        "benchmark": bench,
                        "split": split,
                        "method": m,
                        "n": r["n"],
                        "hit@1_or_ex": round(r.get("hit@1", r.get("ex", 0.0)), 4),
                        "hit@5": round(r.get("hit@5", 0.0), 4) if bench == "stark" else "",
                        "recall@20": round(r.get("recall@20", 0.0), 4) if bench == "stark" else "",
                        "mrr": round(r.get("mrr", 0.0), 4) if bench == "stark" else "",
                        "errors": r["errors"],
                        "prompt_tokens_per_q": round(r["prompt_tok"], 1),
                        "sec_per_q": round(r["sec_per_q"], 2),
                        "vs_witness": cmp_,
                    }
                )
            md.append("")
    return "\n".join(md) + "\n", csv_rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="*", default=None, help="Run dirs (default: all).")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    patterns = args.runs or ["artifacts/runs/*"]
    run_dirs = sorted(
        {Path(p) for pat in patterns for p in glob.glob(pat) if Path(p, "outcomes.jsonl").exists()}
    )
    md, rows = collect(run_dirs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "RESULTS.md").write_text(md, encoding="utf-8")
    with (args.out_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        if rows:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(md)
    out_md, out_csv = args.out_dir / "RESULTS.md", args.out_dir / "results.csv"
    print(f"Wrote {out_md} and {out_csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
