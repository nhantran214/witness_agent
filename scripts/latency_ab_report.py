"""Paired report for the latency A/Bs (docs/latency_group1.md, docs/latency_group2.md).

For each benchmark: quality on the shared queries (exact McNemar on the per-query metric),
per-query wall time, LLM turns, vector time and spot-check counts, baseline vs treatment.

  scripts/latency_ab_report.py                              # group 1: latency_ab_*_{base,g1}
  scripts/latency_ab_report.py --prefix latency_ab2 --base g1 --treat g2   # group 2
  scripts/latency_ab_report.py --prefix latency_ab3 --base base --treat ngram  # group 3
  scripts/latency_ab_report.py --prefix latency_ab5 --base base --treat g4     # group 4
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from math import comb
from pathlib import Path

RUNS = Path("artifacts/runs")
BENCHES = {"stark": "hit@1", "cb": "ex"}


def _load(name: str) -> tuple[dict[str, dict], dict[str, dict]]:
    out: dict[str, dict] = {}
    for line in (RUNS / name / "outcomes.jsonl").open():
        if line.strip():
            x = json.loads(line)
            if x["method"] == "witness_agent":
                out[x["query_id"]] = x
    traces: dict[str, dict] = {}
    tp = RUNS / name / "traces.jsonl"
    if tp.exists():
        for line in tp.open():
            if line.strip():
                t = json.loads(line)
                traces[t["request"]["query_id"]] = {
                    "lat": t.get("latency_ms") or {},
                    "diag": t.get("error_diagnostics") or [],
                }
    return out, traces


_SPEC_RE = re.compile(
    r"Mean acceptance length: ([0-9.]+).*?Accepted: (\d+) tokens, Drafted: (\d+) tokens"
)


def _spec_stats(name: str) -> tuple[int, int, float] | None:
    """Sum vLLM's periodic SpecDecoding log lines: (accepted, drafted, drafts) or None."""
    log = RUNS / name / "vllm.log"
    if not log.exists():
        return None
    acc = drafted = 0
    drafts = 0.0
    for line in log.open(errors="replace"):
        m = _SPEC_RE.search(line)
        if m:
            mal, a, d = float(m.group(1)), int(m.group(2)), int(m.group(3))
            acc += a
            drafted += d
            if mal > 1:
                drafts += a / (mal - 1)
    return (acc, drafted, drafts) if drafted else None


_GEN_RE = re.compile(r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs")


def _gen_tps(name: str, running: int = 2) -> float:
    """Median vLLM generation tokens/s over 10 s log intervals with `running` requests."""
    log = RUNS / name / "vllm.log"
    if not log.exists():
        return 0.0
    vals = [float(m.group(1)) for line in log.open(errors="replace")
            if (m := _GEN_RE.search(line)) and int(m.group(2)) == running and float(m.group(1)) > 0]
    return st.median(vals) if vals else 0.0


def _mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def _mean(xs: list[float]) -> float:
    return st.mean(xs) if xs else 0.0


def report(bench: str, prefix: str = "latency_ab", arm_b: str = "base", arm_t: str = "g1") -> str:
    metric = BENCHES[bench]
    base, tb = _load(f"{prefix}_{bench}_{arm_b}")
    g1, tg = _load(f"{prefix}_{bench}_{arm_t}")
    ids = sorted(set(base) & set(g1))
    if not ids:
        return f"## {bench}: no shared queries yet\n"
    lines = [f"## {bench} ({len(ids)} paired queries, metric {metric})", ""]
    lines.append(f"| | {arm_b} | {arm_t} | change |")
    lines.append("|---|---|---|---|")

    def row(label: str, fb: float, fg: float, fmt: str = "{:.1f}", rel: bool = True) -> None:
        ch = f"{(fg - fb) / fb * 100:+.0f}%" if rel and fb else f"{fg - fb:+.2f}"
        lines.append(f"| {label} | {fmt.format(fb)} | {fmt.format(fg)} | {ch} |")

    sb = [base[q]["scores"].get(metric, 0.0) for q in ids]
    sg = [g1[q]["scores"].get(metric, 0.0) for q in ids]
    row(f"{metric} (%)", 100 * _mean(sb), 100 * _mean(sg), "{:.2f}", rel=False)
    b = sum(1 for x, y in zip(sb, sg, strict=True) if x >= 0.5 > y)
    c = sum(1 for x, y in zip(sb, sg, strict=True) if y >= 0.5 > x)
    diffs = [y - x for x, y in zip(sb, sg, strict=True)]
    se = st.pstdev(diffs) / len(diffs) ** 0.5 * 100
    lo, hi = 100 * _mean(diffs) - 1.96 * se, 100 * _mean(diffs) + 1.96 * se
    lines.append(f"| only {arm_b} / only {arm_t} correct | {b} | {c} | "
                 f"McNemar p={_mcnemar(b, c):.3f}; paired 95% CI [{lo:+.1f}, {hi:+.1f}] |")
    for key, label in (("wall_ms", "wall s / query (mean)"),):
        row(label, _mean([base[q][key] for q in ids]) / 1000,
            _mean([g1[q][key] for q in ids]) / 1000)
    row("wall s / query (median)", st.median(base[q]["wall_ms"] for q in ids) / 1000,
        st.median(g1[q]["wall_ms"] for q in ids) / 1000)
    row("LLM calls / query", _mean([base[q]["llm_turns"] for q in ids]),
        _mean([g1[q]["llm_turns"] for q in ids]), "{:.2f}")
    row("operator calls / query", _mean([base[q]["steps_used"] for q in ids]),
        _mean([g1[q]["steps_used"] for q in ids]), "{:.2f}")
    row("ms / LLM call",
        _mean([base[q]["llm_latency_ms"] / base[q]["llm_turns"] for q in ids
               if base[q]["llm_turns"]]),
        _mean([g1[q]["llm_latency_ms"] / g1[q]["llm_turns"] for q in ids if g1[q]["llm_turns"]]),
        "{:.0f}")
    row("LLM time s / query (sum over calls)",
        _mean([base[q]["llm_latency_ms"] for q in ids]) / 1000,
        _mean([g1[q]["llm_latency_ms"] for q in ids]) / 1000)
    for k in ("vector_ms", "witness_close_ms"):
        row(f"{k.replace('_ms', '')} s / query",
            _mean([tb[q]["lat"].get(k, 0) or 0 for q in ids if q in tb]) / 1000,
            _mean([tg[q]["lat"].get(k, 0) or 0 for q in ids if q in tg]) / 1000, "{:.2f}")
    row("verifier rejections / query", _mean([base[q]["verifier_rejections"] for q in ids]),
        _mean([g1[q]["verifier_rejections"] for q in ids]), "{:.2f}")
    req_b = sum(any("SPOT_CHECK_REQUIRED" in d for d in tb[q]["diag"]) for q in ids if q in tb)
    req_g = sum(any("SPOT_CHECK_REQUIRED" in d for d in tg[q]["diag"]) for q in ids if q in tg)
    inl_b, inl_g = (
        sum(any(d.startswith("SPOT_CHECK_SHOWN_INLINE") for d in t[q]["diag"])
            for q in ids if q in t)
        for t in (tb, tg)
    )
    lines.append(f"| queries with SPOT_CHECK_REQUIRED | {req_b} | {req_g} | |")
    lines.append(f"| queries with inline spot-check | {inl_b} | {inl_g} | |")
    def ms_per_tok(arm: dict[str, dict]) -> float:
        toks = sum(arm[q]["completion_tokens"] for q in ids)
        return sum(arm[q]["llm_latency_ms"] for q in ids) / max(1, toks)

    row("LLM ms / completion token", ms_per_tok(base), ms_per_tok(g1), "{:.1f}")
    row("vLLM gen tok/s with 2 running (median)", _gen_tps(f"{prefix}_{bench}_{arm_b}"),
        _gen_tps(f"{prefix}_{bench}_{arm_t}"))
    same = sum((base[q]["llm_turns"], base[q]["completion_tokens"], base[q]["status"])
               == (g1[q]["llm_turns"], g1[q]["completion_tokens"], g1[q]["status"]) for q in ids)
    lines.append(f"| queries with identical turns, completion tokens and status | {same} | | |")
    row("prompt tokens / query (k)", _mean([base[q]["prompt_tokens"] for q in ids]) / 1000,
        _mean([g1[q]["prompt_tokens"] for q in ids]) / 1000)
    row("completion tokens / query", _mean([base[q]["completion_tokens"] for q in ids]),
        _mean([g1[q]["completion_tokens"] for q in ids]), "{:.0f}")
    for status in ("VERIFIED_COMPLETE", "PARTIAL_BUDGET_EXHAUSTED", "PARTIAL_RELAXED",
                   "LLM_PARSE_FAILURE"):
        nb = sum(base[q]["status"] == status for q in ids)
        ng = sum(g1[q]["status"] == status for q in ids)
        lines.append(f"| status {status} | {nb} | {ng} | |")
    for tag in ("MULTI_CALL_TURN", "HISTORY_COMPACTED", "JSON_REPAIRED"):
        nb = sum(any(d.startswith(tag) for d in tb[q]["diag"]) for q in ids if q in tb)
        ng = sum(any(d.startswith(tag) for d in tg[q]["diag"]) for q in ids if q in tg)
        lines.append(f"| queries with {tag} | {nb} | {ng} | |")
    for arm in (arm_b, arm_t):
        sp = _spec_stats(f"{prefix}_{bench}_{arm}")
        if sp:
            acc, drafted, drafts = sp
            mal = f", mean acceptance length {1 + acc / drafts:.2f}" if drafts else ""
            lines.append(f"| spec decode ({arm}) | accepted {acc} / drafted {drafted} | "
                         f"{100 * acc / drafted:.1f}% accepted{mal} | |")
    pe_b = sum(d.startswith("PARSE_ERROR") for q in ids if q in tb for d in tb[q]["diag"])
    pe_g = sum(d.startswith("PARSE_ERROR") for q in ids if q in tg for d in tg[q]["diag"])
    row("PARSE_ERROR turns / query", pe_b / len(ids), pe_g / len(ids), "{:.2f}")
    err_b = sum(bool(base[q].get("error")) for q in ids)
    err_g = sum(bool(g1[q].get("error")) for q in ids)
    lines.append(f"| runtime errors | {err_b} | {err_g} | |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("benches", nargs="*", default=list(BENCHES))
    ap.add_argument("--prefix", default="latency_ab")
    ap.add_argument("--base", default="base")
    ap.add_argument("--treat", default="g1")
    a = ap.parse_args()
    print("\n".join(report(b, a.prefix, a.base, a.treat) for b in a.benches))


if __name__ == "__main__":
    main()
