"""Backbone diagnostic: tool-call error taxonomy and paired tests across LLM backbones.

Analysis pre-registered in docs/backbone_diagnostic.md. Every arm is restricted to the
diagnostic query sets (STaRK test-0.1, 280 questions; CypherBench 50 per test graph, 350), so
full-test runs (llama3_1_8b, qwen3_14b_awq) pair with the diagnostic runs question by question.
Arms whose run dirs do not exist yet are skipped.

    .venv/bin/python scripts/analyze_backbone_diagnostic.py
    -> results/BACKBONE_DIAGNOSTIC.md, results/backbone_diagnostic.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from witness_rag.eval.stats import (
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    paired_randomization_test,
)
from witness_rag.eval.tool_errors import CATEGORIES, count_categories
from witness_rag.runtime.experiment import PhaseAConfig, _load_queries

RUNS = Path("artifacts/runs")
DIAG_CONFIGS = {
    "stark": Path("configs/experiments/diag_stark_test01.yaml"),
    "cypherbench": Path("configs/experiments/diag_cypherbench_s50.yaml"),
}
# Arm label -> model profile. Run dirs: diagnostic run first, else the full-test run (PREFIXES).
ARMS: dict[str, str] = {
    "L8": "llama3_1_8b",
    "L8-C": "llama3_1_8b_constrained",
    "Q8": "qwen3_8b_awq",
    "Q14": "qwen3_14b_awq",
    "Q14-C": "qwen3_14b_awq_constrained",
    "Q32": "qwen3_32b_awq",
}
PREFIXES = {
    "stark": ("diag_stark_test01_", "full_stark_prime_test_"),
    "cypherbench": ("diag_cypherbench_s50_", "full_cypherbench_test_"),
}
# Pre-registered comparisons (docs/backbone_diagnostic.md §4): (id, arm A, arm B, question).
COMPARISONS: tuple[tuple[str, str, str, str], ...] = (
    ("C1", "Q8", "L8", "same size, other family"),
    ("C2", "Q8", "Q14", "Qwen3 scale 8B -> 14B"),
    ("C3", "Q14", "Q32", "Qwen3 scale 14B -> 32B"),
    ("C4", "L8", "L8-C", "constrained decoding, 8B"),
    ("C5", "Q14", "Q14-C", "constrained decoding, 14B"),
    ("C6", "L8-C", "Q14", "gap left after constraining"),
)
CONTRACT = ("REF_AS_TEXT", "SCHEMA_VIOLATION")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def diag_query_ids(bench: str) -> set[str]:
    cfg = PhaseAConfig(**yaml.safe_load(DIAG_CONFIGS[bench].read_text(encoding="utf-8")))
    return {
        str(q.query_id)
        for split in cfg.splits
        for q in _load_queries(split, seed=cfg.seed, limit=None, allow_test_eval=True)
    }


def load_arm(bench: str, profile: str, ids: set[str]) -> dict[str, dict[str, Any]] | None:
    """query_id -> witness outcome + parse-error categories, from the first run dir found."""
    for prefix in PREFIXES[bench]:
        run_dir = RUNS / f"{prefix}{profile}"
        outcomes = [
            r for r in _jsonl(run_dir / "outcomes.jsonl")
            if r.get("method") == "witness_agent" and str(r["query_id"]) in ids
        ]
        if not outcomes:
            continue
        traces: dict[str, list[str]] = {}
        for t in _jsonl(run_dir / "traces.jsonl"):  # later lines (resumed runs) win
            qid = str((t.get("request") or {}).get("query_id", ""))
            if qid in ids:
                traces[qid] = list(t.get("error_diagnostics") or [])
        rows: dict[str, dict[str, Any]] = {}
        for r in outcomes:
            qid = str(r["query_id"])
            rows[qid] = {**r, "err": count_categories(traces.get(qid, [])),
                         "run_dir": run_dir.name, "has_trace": qid in traces}
        return rows
    return None


def _acc_key(bench: str) -> str:
    return "hit@1" if bench == "stark" else "ex"


def _correct(row: dict[str, Any], bench: str) -> bool:
    return float(row["scores"].get(_acc_key(bench), 0.0)) >= 1.0


def _pf(row: dict[str, Any]) -> bool:
    return bool(row["status"] == "LLM_PARSE_FAILURE")


def _contract(row: dict[str, Any]) -> bool:
    return any(row["err"][c] > 0 for c in CONTRACT)


def summarize(rows: dict[str, dict[str, Any]], bench: str) -> dict[str, Any]:
    n = len(rows)
    turns = sum(int(r.get("llm_turns") or 0) for r in rows.values())
    ok = [r for r in rows.values() if not _pf(r)]
    out: dict[str, Any] = {
        "n": n,
        "run_dir": next(iter(rows.values()))["run_dir"],
        "traces_missing": sum(not r["has_trace"] for r in rows.values()),
        "acc": sum(_correct(r, bench) for r in rows.values()) / n,
        "acc_without_parse_failure": (
            sum(_correct(r, bench) for r in ok) / len(ok) if ok else float("nan")
        ),
        "parse_failure_rate": sum(_pf(r) for r in rows.values()) / n,
        "contract_error_query_rate": sum(_contract(r) for r in rows.values()) / n,
        "llm_turns": turns,
        "status": dict(Counter(r["status"] for r in rows.values()).most_common()),
    }
    if bench == "stark":
        out["mrr"] = sum(float(r["scores"].get("mrr", 0.0)) for r in rows.values()) / n
    for c in CATEGORIES:
        errs = sum(r["err"][c] for r in rows.values())
        out[f"{c}_per_100_turns"] = 100.0 * errs / turns if turns else 0.0
        out[f"{c}_query_rate"] = sum(r["err"][c] > 0 for r in rows.values()) / n
    return out


def compare(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], bench: str
            ) -> dict[str, Any]:
    shared = sorted(set(a) & set(b))
    res: dict[str, Any] = {"n": len(shared)}
    for name, fn in (("acc", lambda r: _correct(r, bench)), ("parse_failure", _pf),
                     ("contract_error", _contract)):
        mc = exact_mcnemar_test([fn(a[q]) for q in shared], [fn(b[q]) for q in shared])
        res[name] = {"a_only": mc.a_only, "b_only": mc.b_only, "p": mc.p_value}
    if bench == "stark":
        rnd = paired_randomization_test(
            [float(a[q]["scores"].get("mrr", 0.0)) for q in shared],
            [float(b[q]["scores"].get("mrr", 0.0)) for q in shared],
        )
        res["mrr"] = {"diff_a_minus_b": rnd.observed_diff, "p": rnd.p_value}
    return res


def _pct(x: float) -> str:
    return "—" if x != x else f"{100 * x:.1f}"


def render(report: dict[str, Any]) -> str:
    md = ["# Backbone diagnostic", "",
          "Pre-registered in docs/backbone_diagnostic.md. Witness agent only; paired on the",
          "same questions. Error rates are parse errors per 100 LLM turns.", ""]
    for bench, data in report.items():
        acc = "hit@1" if bench == "stark" else "EX"
        md += [f"## {bench} (n={data['n_queries']})", "",
               f"| Arm | n | {acc} | {acc} w/o PF | PF % | contract-err q % | "
               "SER /100t | REF /100t | VIOL /100t | run dir |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for arm, s in data["arms"].items():
            md.append(
                f"| {arm} | {s['n']} | {_pct(s['acc'])} | {_pct(s['acc_without_parse_failure'])}"
                f" | {_pct(s['parse_failure_rate'])} | {_pct(s['contract_error_query_rate'])}"
                f" | {s['SERIALIZATION_per_100_turns']:.1f} | {s['REF_AS_TEXT_per_100_turns']:.1f}"
                f" | {s['SCHEMA_VIOLATION_per_100_turns']:.1f} | {s['run_dir']} |"
            )
        md += ["", "| Test | A vs B | n | contract-error q (A only/B only, p, Holm) | "
               f"PF (p) | {acc} (A only/B only, p, Holm) |", "|---|---|---|---|---|---|"]
        for cid, c in data["comparisons"].items():
            ce, pf, ac = c["contract_error"], c["parse_failure"], c["acc"]
            md.append(
                f"| {cid} {c['question']} | {c['a']} vs {c['b']} | {c['n']} | "
                f"{ce['a_only']}/{ce['b_only']}, {ce['p']:.2g}, {ce.get('holm', float('nan')):.2g}"
                f" | {pf['a_only']}/{pf['b_only']}, {pf['p']:.2g} | "
                f"{ac['a_only']}/{ac['b_only']}, {ac['p']:.2g}, "
                f"{ac.get('holm', float('nan')):.2g} |"
            )
        md.append("")
    return "\n".join(md)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    report: dict[str, Any] = {}
    for bench in ("stark", "cypherbench"):
        ids = diag_query_ids(bench)
        arms = {label: rows for label, prof in ARMS.items()
                if (rows := load_arm(bench, prof, ids)) is not None}
        comps: dict[str, Any] = {}
        for cid, a, b, question in COMPARISONS:
            if a in arms and b in arms:
                comps[cid] = {"a": a, "b": b, "question": question,
                              **compare(arms[a], arms[b], bench)}
        # Holm over the pre-registered primary family of this benchmark: contract-error rate for
        # C1-C3 (does the error type depend on size or family?), accuracy for C4-C6.
        primary = {f"{cid}:contract_error": c["contract_error"]["p"]
                   for cid, c in comps.items() if cid in ("C1", "C2", "C3")}
        primary |= {f"{cid}:acc": c["acc"]["p"]
                    for cid, c in comps.items() if cid in ("C4", "C5", "C6")}
        for key, entry in holm_bonferroni_adjust(primary).items():
            cid, metric = key.split(":")
            comps[cid][metric]["holm"] = entry.adjusted_p_value
        report[bench] = {
            "n_queries": len(ids),
            "arms": {label: summarize(rows, bench) for label, rows in arms.items()},
            "comparisons": comps,
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md = render(report)
    (args.out_dir / "BACKBONE_DIAGNOSTIC.md").write_text(md, encoding="utf-8")
    (args.out_dir / "backbone_diagnostic.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
