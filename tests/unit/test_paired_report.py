"""Round 8 Task 5: paired A/B summary and the cbx decision gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from witness_rag.eval.paired import cbx_gate, mcnemar_exact, paired_summary


def _o(ex: float, status: str = "VERIFIED_COMPLETE", *, turns: int = 3, prompt: int = 1000,
       split: str = "cb_art") -> dict[str, Any]:
    return {"scores": {"ex": ex}, "status": status, "llm_turns": turns,
            "prompt_tokens": prompt, "completion_tokens": 100, "split": split}


def test_mcnemar_exact() -> None:
    assert mcnemar_exact(24, 83) < 0.001
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_verified_precision_by_status() -> None:
    pairs = [
        (_o(1.0), _o(1.0)),
        (_o(0.0), _o(1.0)),
        (_o(0.0, "EMPTY_VERIFIED"), _o(0.0, "PARTIAL_BUDGET_EXHAUSTED")),
        (_o(1.0, "PARTIAL_BUDGET_EXHAUSTED"), _o(0.0)),
    ]
    s = paired_summary(pairs, "ex")
    assert s.base_by_status["VERIFIED_COMPLETE"] == (0.5, 0.5)  # (share of runs, EX among them)
    assert s.treat_by_status["VERIFIED_COMPLETE"] == (0.75, pytest.approx(2 / 3))
    assert s.treat_by_status["PARTIAL_BUDGET_EXHAUSTED"] == (0.25, 0.0)
    assert (s.only_base, s.only_treat) == (1, 1)
    assert s.base_mean == 0.5 and s.treat_mean == 0.5


def _gate_pairs(*, wins: int = 30, losses: int = 5, prec_drop: bool = False,
                turns: int = 3, prompt: int = 1000) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs = [(_o(0.0), _o(1.0, turns=turns, prompt=prompt)) for _ in range(wins)]
    pairs += [(_o(1.0), _o(0.0, turns=turns, prompt=prompt)) for _ in range(losses)]
    pairs += [(_o(1.0), _o(1.0, turns=turns, prompt=prompt)) for _ in range(100)]
    if prec_drop:  # 40 extra VERIFIED_COMPLETE runs, all wrong, only on the treatment side
        pairs += [(_o(0.0, "PARTIAL_BUDGET_EXHAUSTED"), _o(0.0, turns=turns, prompt=prompt))
                  for _ in range(40)]
    return pairs


def test_cbx_gate_blocks_on_each_criterion() -> None:
    ok, why = cbx_gate(paired_summary(_gate_pairs(), "ex"))
    assert ok and why == []
    cases = {
        "mcnemar": _gate_pairs(wins=8, losses=5),
        "verified precision": _gate_pairs(prec_drop=True),
        "llm turns": [(b, {**t, "llm_turns": 4}) for b, t in _gate_pairs()],
        "prompt tokens": [(b, {**t, "prompt_tokens": 1300}) for b, t in _gate_pairs()],
    }
    for name, pairs in cases.items():
        ok, why = cbx_gate(paired_summary(pairs, "ex"))
        assert not ok and len(why) == 1 and name in why[0], (name, why)


_RUNS = Path("artifacts/runs")


@pytest.mark.skipif(not (_RUNS / "_cb_r4").exists() or not (_RUNS / "_cb_r6").exists(),
                    reason="CB test runs r4/r6 not present")
def test_cli_matches_known_numbers() -> None:
    out = subprocess.run(
        [sys.executable, "scripts/paired_report.py", "cb", "_cb_r4", "_cb_r6"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "56.81 -> 59.33" in out
    assert "only-base 24 / only-treat 83" in out


def _write_run(root: Path, name: str, qids: list[str]) -> None:
    (root / name).mkdir(parents=True)
    rows = [{**_o(1.0), "method": "witness_agent", "query_id": q} for q in qids]
    (root / name / "outcomes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_cli_refuses_gate_on_missing_pairs(tmp_path: Path) -> None:
    """A crashed or partial run must not be judged on the questions that happen to pair."""
    _write_run(tmp_path, "b", ["q1", "q2", "q3"])
    _write_run(tmp_path, "t", ["q1", "q2"])
    cmd = [sys.executable, "scripts/paired_report.py", "cb", "b", "t", "--gate", "cbx",
           "--runs-dir", str(tmp_path)]
    res = subprocess.run([*cmd, "--expect", "3"], capture_output=True, text=True)
    assert res.returncode == 2
    assert "GATE cbx: REFUSED" in res.stdout and "2 of 3" in res.stdout
    ok = subprocess.run([*cmd, "--expect", "2"], capture_output=True, text=True)
    assert ok.returncode == 0 and "REFUSED" not in ok.stdout


def _write_stark(root: Path, name: str, hits: dict[str, float],
                 sims: dict[str, float] | None = None) -> None:
    (root / name).mkdir(parents=True)
    rows = [{"method": "witness_agent", "query_id": q, "status": "VERIFIED_COMPLETE",
             "scores": {"hit@1": h, "hit@5": h, "mrr": h, "recall@20": h}, "llm_turns": 5,
             "prompt_tokens": 1000, "completion_tokens": 100, "split": "stark_prime_val"}
            for q, h in hits.items()]
    (root / name / "outcomes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if sims is not None:
        traces = [{"request": {"query_id": q},
                   "error_diagnostics": ["PRE_GROUNDED: x -> p_1",
                                         f"TRAJ_EXEMPLARS: top_sim={s:.2f}"]}
                  for q, s in sims.items()]
        (root / name / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))


def test_cli_by_run_and_similarity_tiers(tmp_path: Path) -> None:
    _write_stark(tmp_path, "s6b", {"1": 0.0, "2": 1.0})
    _write_stark(tmp_path, "s6t", {"1": 1.0, "2": 1.0}, sims={"1": 0.93, "2": 0.65})
    _write_stark(tmp_path, "s5b", {"3": 1.0})
    _write_stark(tmp_path, "s5t", {"3": 0.0}, sims={"3": 0.85})
    out = subprocess.run(
        [sys.executable, "scripts/paired_report.py", "stark", "s6b,s5b", "s6t,s5t",
         "--runs-dir", str(tmp_path), "--by-run", "--sim-tiers"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "| s6b | 2 | 50.00 | 100.00 |" in out
    assert "| s5b | 1 | 100.00 | 0.00 |" in out
    assert "| top_sim | n | base hit@1 | treat hit@1 | only-base | only-treat |" in out
    assert "| < 0.70 | 1 | 100.00 | 100.00 | 0 | 0 |" in out
    assert "| 0.80-0.90 | 1 | 100.00 | 0.00 | 1 | 0 |" in out
    assert "| >= 0.90 | 1 | 0.00 | 100.00 | 0 | 1 |" in out
