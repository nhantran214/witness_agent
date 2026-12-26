"""Every number the paper quotes for the full system with one LLM (runs sub_main_*).

Reads outcomes and traces only: no LLM, no database. Baselines come from the first full test run of
the same backbone, which is not repeated.
A question without an outcome counts as wrong.

Usage: PYTHONPATH=src python scripts/paper_evidence/current_version_numbers.py [q14|q32|l8|g20] [out.json]
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, "scripts")
from check_artifact import check_line  # noqa: E402

from witness_rag.eval.stats import exact_mcnemar_test, wilson_ci_95  # noqa: E402

RUNS = Path("artifacts/runs")
SUBSET = Path("data/raw/stark/88269e23e90587f99476c5dd74e235a0877e69be/qa/prime/split/test-0.1.index")
FIRST = {"q14": "qwen3_14b_awq", "q32": "qwen3_32b_awq", "l8": "llama3_1_8b"}
LLM = next((a for a in sys.argv[1:] if a in (*FIRST, "g20")), "q14")
SHORT = {"stark_prime": "stark", "cypherbench": "cb"}
RUN = {b: f"sub_main_{s}_{LLM}" for b, s in SHORT.items()}


def baselines(bench: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Method -> outcomes; "witness_agent" is the first version, where that backbone has one."""
    runs = [f"full_{bench}_test_{FIRST[LLM]}"] if LLM in FIRST else []
    by: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        if (RUNS / run / "outcomes.jsonl").exists():
            by |= outcomes(run)
    return by


def outcomes(run: str) -> dict[str, dict[str, dict[str, Any]]]:
    by: dict[str, dict[str, dict[str, Any]]] = {}
    for line in (RUNS / run / "outcomes.jsonl").open():
        o = json.loads(line)
        by.setdefault(o["method"], {})[o["query_id"]] = o
    return by


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))] if s else float("nan")


def one_trace(line: str) -> dict[str, Any]:
    t = json.loads(line)
    a = t["final_artifact"]
    level, bad, _ = check_line(t, None)
    row: dict[str, Any] = {
        "qid": t["request"]["query_id"], "level": level, "bad": len(bad),
        "close_ms": t["latency_ms"].get("witness_close_ms", 0.0),
        "touched": len((t.get("provenance_dag") or {}).get("touched_element_ids") or []),
    }
    if match := a.get("question_match"):
        row["match"] = not (match["unused_literals"] or match["foreign_constants"]
                            or any(c["part"] is None for c in match["clauses"]))
    if proof := a.get("answer_proof"):
        row["rows"] = len(proof["rows"])
        row["proof_size"] = len(proof["nodes"]) + len(proof["edges"])
        row["minimal"] = proof["minimal"]
        row["gaps"] = len(proof["gaps"])
        row["agg"] = proof["query"].get("aggregate") is not None
        if not row["agg"]:
            row["row_sizes"] = [len({v for v in d["bindings"].values() if v}) for d in proof["derivations"]]
        row["obligations"] = [k for k, on in (
            ("absence", proof["query"].get("absent")), ("order", proof["query"].get("limit")),
            ("count", row["agg"])) if on]
    if cover := a.get("answer_cover"):
        row["cover_size"] = len(cover["nodes"]) + len(cover["edges"])
        row["longest_path"] = max((len(c["path"]) for c in cover["clauses"]), default=0)
        row["clauses"] = Counter(c["status"] for c in cover["clauses"])
    return row


def paired(a: dict[str, float], b: dict[str, float]) -> str:
    both = a.keys() & b.keys()
    won, lost = (sum(1 for q in both if x[q] > y[q]) for x, y in ((a, b), (b, a)))
    return f"+{won}/-{lost} n={len(both)} p={exact_mcnemar_test([a[q] > 0 for q in both], [b[q] > 0 for q in both]).p_value:.2g}"


def share(rows: list[float]) -> str:
    return f"{len(rows)} at {100 * sum(rows) / len(rows):.1f}" if rows else "0"


def main() -> None:
    dump: dict[str, Any] = {}
    for bench, metric, total in (("stark_prime", "hit@1", 2801), ("cypherbench", "ex", 2348)):
        new, first = outcomes(RUN[bench])["witness_agent"], baselines(bench)
        correct = {q: o["scores"][metric] for q, o in new.items()}
        listed = outcomes(f"full_{bench}_test_qwen3_14b_awq")["witness_agent"]  # every test question
        ids = set(listed)
        assert set(new) <= ids and len(ids) == total
        for q in ids - set(new):
            print("no outcome, counted as wrong:", q)
            correct[q] = 0.0
        k = sum(correct.values())
        _, lo, hi = wilson_ci_95(int(k), total)
        print(f"\n=== {bench}: {metric} {100 * k / total:.2f} [{100 * lo:.1f}, {100 * hi:.1f}] n={total}")
        if bench == "stark_prime":
            for m in ("hit@5", "recall@20", "mrr"):
                print(m, round(100 * sum(o["scores"][m] for o in new.values()) / total, 2))
            rng, mrr = random.Random(0), [o["scores"]["mrr"] for o in new.values()]
            boot = [100 * sum(rng.choices(mrr, k=total)) / total for _ in range(2000)]
            print("mrr CI", round(pct(boot, .025), 1), round(pct(boot, .975), 1))
            sub = {i.strip() for i in SUBSET.read_text().split()}
            q01 = [q for q in ids if q in sub]
            print("test-0.1:", {m: round(100 * sum(new[q]["scores"][m] for q in q01) / len(q01), 2)
                                for m in ("hit@1", "hit@5", "recall@20", "mrr")}, len(q01))
        else:
            for g in sorted({o["split"] for o in listed.values()}):
                qs = [q for q in ids if listed[q]["split"] == g]
                print(g, len(qs), round(100 * sum(correct[q] for q in qs) / len(qs), 1),
                      {m: round(100 * sum(first[m][q]["scores"]["ex"] for q in qs if q in first[m]) / len(qs), 1)
                       for m in first if m != "witness_agent"})
        for m, by in first.items():
            label = "first version" if m == "witness_agent" else m
            print("vs", label, paired(correct, {q: o["scores"][metric] for q, o in by.items()}))
        mean = lambda key: round(sum(o[key] for o in new.values()) / len(new), 1)  # noqa: E731
        print("LLM calls", mean("llm_turns"), "prompt tokens", mean("prompt_tokens"), "output", mean("completion_tokens"))
        status = {q: o["status"] for q, o in new.items()}
        for s, n in Counter(status.values()).most_common():
            print("  status", s, f"{100 * n / total:.1f}%", share([correct[q] for q in new if status[q] == s]))
        ok = {q for q in new if status[q] == "VERIFIED_COMPLETE"}
        empty = {q for q in new if status[q].startswith("EMPTY")}
        print("  other non-empty", share([correct[q] for q in new if q not in ok and q not in empty]))

        with (RUNS / RUN[bench] / "traces.jsonl").open() as f, ProcessPoolExecutor(8) as pool:
            rows = {r["qid"]: r for r in pool.map(one_trace, f, chunksize=20) if r["qid"] in new}
        assert set(rows) == set(new)
        for name, group in (("verified", ok), ("other", set(new) - ok)):
            for lv in ("PROVEN", "EMPTY", "COVERED", "PARTIAL", "TEXT_ONLY", "NONE"):
                if any(rows[q]["level"] == lv for q in group):
                    print("  level", name, lv, share([correct[q] for q in group if rows[q]["level"] == lv]))
        print("level-1 failures", [(q[:8], r["level"]) for q, r in rows.items() if r["bad"]])
        close = [rows[q]["close_ms"] for q in ok]
        print("evidence ms, verified: mean", round(sum(close) / len(close)), "median", round(pct(close, .5)), "p95", round(pct(close, .95)))
        if bench == "cypherbench":
            answered = [r for q, r in rows.items() if q not in empty]
            print("non-empty answers", len(answered), "PROVEN", sum(r["level"] == "PROVEN" for r in answered))
            for m in (True, False):
                print("  proven and match", m, share([correct[q] for q in ok if rows[q]["level"] == "PROVEN" and rows[q].get("match") is m]))
            proven = [rows[q] for q in ok if rows[q]["level"] == "PROVEN"]
            sizes = [x for r in proven for x in r.get("row_sizes", [])]
            print("elements per row: median", pct(sizes, .5), "p90", pct(sizes, .9), "max", max(sizes), "rows", len(sizes))
            print("proof size: median", pct([r["proof_size"] for r in proven], .5), "p90", pct([r["proof_size"] for r in proven], .9))
            print("minimal", sum(r["minimal"] for r in proven), "of", len(proven), "| obligations", Counter(x for r in proven for x in r["obligations"]),
                  "positive part only", sum(not r["obligations"] for r in proven))
        else:
            cov = [r for r in rows.values() if r["level"] == "COVERED"]
            print("covered", len(cov), "size median", pct([r["cover_size"] for r in cov], .5), "p90", pct([r["cover_size"] for r in cov], .9),
                  "longest path", Counter(r["longest_path"] for r in cov))
            touched = [r["touched"] for r in cov if r["touched"]]
            ratio = [r["cover_size"] / r["touched"] for r in cov if r["touched"]]
            print("covered answers: touched median", pct(touched, .5), "cover/touched median", round(pct(ratio, .5), 3))
        dump[bench] = [{**r, "status": status[q], "correct": correct[q]} for q, r in rows.items()]
    if sys.argv[-1].endswith(".json"):
        Path(sys.argv[-1]).write_text(json.dumps(dump))


if __name__ == "__main__":
    main()
