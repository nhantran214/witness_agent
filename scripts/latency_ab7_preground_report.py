"""Group 5 (pre_ground_anchors) drill-down: effect on the queries where pre-grounding fired.

Pools the repeats per arm (default latency_ab7_stark_{base,base2} vs {g5,g52}; group 5b:
--base latency_ab8_stark_base latency_ab8_stark_base2 --treat latency_ab8_stark_g5f
latency_ab8_stark_g5f2) and splits the
queries by whether the g5 arm pre-grounded at least one anchor (PRE_GROUNDED diagnostic).
Reports per-query LLM turns, completion tokens, wall time and hit@1 on each subset, and how
often the model re-searched an entity that had already been pre-grounded.
"""

import argparse
import json
import statistics as st
from pathlib import Path

RUNS = Path("artifacts/runs")
BASE = ["latency_ab7_stark_base", "latency_ab7_stark_base2"]
TREAT = ["latency_ab7_stark_g5", "latency_ab7_stark_g52"]


def load(run: str) -> dict[str, dict]:
    out = {}
    for line in (RUNS / run / "outcomes.jsonl").open():
        x = json.loads(line)
        if x.get("method", "witness_agent") == "witness_agent":
            out[x["query_id"]] = {"o": x}
    for line in (RUNS / run / "traces.jsonl").open():
        t = json.loads(line)
        q = t["request"]["query_id"]
        if q in out:
            out[q]["t"] = t
    return out


def pre_grounded(t: dict) -> list[str]:
    for d in t.get("error_diagnostics") or []:
        if d.startswith("PRE_GROUNDED: "):
            return [p.split(" -> ")[0].strip().casefold() for p in d[14:].split(", ")]
    return []


def researched(t: dict, names: list[str]) -> int:
    """LLM-issued ANCHOR_SEARCH steps whose query repeats a pre-grounded name."""
    n = 0
    for s in t["steps"][len(names) :]:  # the first steps are the pre-ground searches themselves
        if s["operator"] != "ANCHOR_SEARCH":
            continue
        a = s.get("arguments") or {}
        txt = [(a.get("query_text") or "").casefold()]
        txt += [str(f.get("value", "")).casefold() for f in a.get("prop_filters") or []]
        if any(nm and nm in x for nm in names for x in txt):
            n += 1
    return n


def empty_clause_ids(t: dict) -> tuple[int, int]:
    """(LLM-issued operator calls without clause_ids, all such calls), SUBMIT_WITNESS excluded."""
    calls = [s for s in t["steps"][len(pre_grounded(t)) :] if s["operator"] != "SUBMIT_WITNESS"]
    return sum(not (s.get("arguments") or {}).get("clause_ids") for s in calls), len(calls)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", default=BASE, help="run names of the baseline arm")
    ap.add_argument("--treat", nargs="+", default=TREAT, help="run names of the g5 arm")
    a = ap.parse_args()
    base = [load(r) for r in a.base]
    treat = [load(r) for r in a.treat]
    qs = set.intersection(*(set(r) for r in base + treat))
    fired = {q for q in qs if any(pre_grounded(r[q]["t"]) for r in treat)}
    print(f"shared queries {len(qs)}; pre-grounding fired (in >=1 g5 run) on {len(fired)}")
    for name, sub in (("fired", fired), ("not fired", qs - fired), ("all", qs)):
        print(f"\n== {name}: {len(sub)} queries (mean over 2 runs per arm)")
        for key, f in (
            ("LLM turns", lambda x: x["o"]["llm_turns"]),
            ("completion tokens", lambda x: x["o"]["completion_tokens"]),
            ("wall s", lambda x: x["o"]["wall_ms"] / 1000),
            ("hit@1", lambda x: x["o"]["scores"]["hit@1"]),
            ("VERIFIED_COMPLETE", lambda x: x["o"]["status"] == "VERIFIED_COMPLETE"),
        ):
            b = st.mean(f(r[q]) for r in base for q in sub)
            t = st.mean(f(r[q]) for r in treat for q in sub)
            rel = f" ({(t - b) / b:+.1%})" if b else ""
            print(f"   {key:18s} base {b:8.3f}   g5 {t:8.3f}   delta {t - b:+.3f}{rel}")
    rs = [
        (researched(r[q]["t"], pre_grounded(r[q]["t"])), bool(pre_grounded(r[q]["t"])))
        for r in treat
        for q in qs
    ]
    n_pg = sum(p for _, p in rs)
    again = sum(1 for x, p in rs if p and x)
    print(
        f"\ng5 trajectories with pre-grounding: {n_pg}; of these, re-searched a pre-grounded "
        f"name: {again} ({again / max(1, n_pg):.0%})"
    )

    for name, runs in (("base", base), ("g5", treat)):
        for label, sub in (("fired", fired), ("not fired", qs - fired)):
            e = [empty_clause_ids(r[q]["t"]) for r in runs for q in sub]
            n_empty, n_all = sum(x for x, _ in e), sum(y for _, y in e)
            print(
                f"{name:4s} calls without clause_ids ({label}): {n_empty}/{n_all} "
                f"= {n_empty / max(1, n_all):.0%}"
            )


if __name__ == "__main__":
    main()
