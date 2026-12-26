"""Round 9: harvesting the STaRK trajectory bank from train-split runs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

_SPEC = importlib.util.spec_from_file_location(
    "build_stark_traj_bank", Path(__file__).parents[2] / "scripts/build_stark_traj_bank.py"
)
assert _SPEC and _SPEC.loader
bst = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bst)


def _step(op: str, args: dict[str, Any], handle: str | None = None, **kw: Any) -> dict[str, Any]:
    return {"operator": op, "arguments": args, "output_handle": handle, "error_code": None,
            "memoized": False, **kw}


_SUBMIT = _step("SUBMIT_WITNESS", {"target_handle": "p_1"}, "p_1")


def _write(tmp: Path, rows: list[tuple[str, str, float, list[dict[str, Any]]]],
           **trace_extra: Any) -> None:
    with (tmp / "outcomes.jsonl").open("w") as fo, (tmp / "traces.jsonl").open("w") as ft:
        for qid, q, h1, steps in rows:
            fo.write(json.dumps({"method": "witness_agent", "query_id": qid,
                                 "scores": {"hit@1": h1}}) + "\n")
            trace = {"request": {"query_id": qid, "query": q}, "steps": steps,
                     "error_diagnostics": [], "verifier_rejections": [], **trace_extra}
            ft.write(json.dumps(trace) + "\n")


def test_collect_keeps_hit1_successes_with_compact_calls(tmp_path: Path) -> None:
    good = [_step("ANCHOR_SEARCH", {"clause_ids": ["c1"], "query_text": "melanoma"}, "p_1"),
            _step("SUBMIT_WITNESS", {"clause_ids": ["c1"], "handle": "p_1"})]
    long_ = [_step("ANCHOR_SEARCH", {"query_text": "x" * 2000}, "p_1"), _SUBMIT]
    _write(tmp_path, [
        ("1", "Which genes relate to melanoma?", 1.0, good),
        ("2", "Missed question?", 0.0, good),
        ("3", "Too long?", 1.0, long_),
        ("4", "No steps?", 1.0, []),
    ])
    records, stats = bst.collect(tmp_path)
    assert [r.qid for r in records] == ["1"]
    assert records[0].question == "Which genes relate to melanoma?"
    assert records[0].calls == ('ANCHOR_SEARCH {"query_text":"melanoma"} -> h1\n'
                                'SUBMIT_WITNESS {"handle":"h1"}')
    assert stats == {"outcomes": 4, "hit1": 3, "kept": 1, "no_own_witness": 1,
                     "verifier_rejected": 0, "anchor_completion_top": 0,
                     "too_long_or_empty": 1}


def test_collect_uses_last_outcome_and_trace_of_a_resumed_question(tmp_path: Path) -> None:
    first = [_step("ANCHOR_SEARCH", {"query_text": "old"}, "p_1"), _SUBMIT]
    second = [_step("ANCHOR_SEARCH", {"query_text": "new"}, "p_1"), _SUBMIT]
    _write(tmp_path, [("1", "Q?", 0.0, first), ("1", "Q?", 1.0, second)])
    records, _ = bst.collect(tmp_path)
    assert [r.calls for r in records] == ['ANCHOR_SEARCH {"query_text":"new"} -> h1\n'
                                          'SUBMIT_WITNESS {"target_handle":"h1"}']


def test_collect_drops_answers_that_came_from_a_fallback(tmp_path: Path) -> None:
    """hit@1 via relaxation after an empty or missing submit teaches the wrong calls."""
    anchor = _step("ANCHOR_SEARCH", {"query_text": "a"}, "p_1")
    empty = _step("SUBMIT_WITNESS", {"target_handle": "p_1", "empty_verified": True}, "p_1")
    failed = {**_SUBMIT, "error_code": "VERIFIER_REJECTED"}
    _write(tmp_path, [("1", "Q1?", 1.0, [anchor, empty]),
                      ("2", "Q2?", 1.0, [anchor]),
                      ("3", "Q3?", 1.0, [anchor, failed]),
                      ("4", "Q4?", 1.0, [anchor, empty, _SUBMIT])])
    records, stats = bst.collect(tmp_path)
    assert [r.qid for r in records] == ["4"]
    assert stats["no_own_witness"] == 3


def test_collect_merges_several_harvest_runs(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    steps = [_step("ANCHOR_SEARCH", {"query_text": "a"}, "p_1"), _SUBMIT]
    _write(a, [("1", "Q1?", 1.0, steps)])
    _write(b, [("2", "Q2?", 1.0, steps)])
    records, stats = bst.collect(a, b)
    assert [r.qid for r in records] == ["1", "2"] and stats["outcomes"] == 2


def test_collect_drops_rejected_or_anchor_completion_answers(tmp_path: Path) -> None:
    steps = [_step("ANCHOR_SEARCH", {"query_text": "a"}, "p_1"), _SUBMIT]
    for name, extra in {
        "verifier_rejected": {"verifier_rejections": [{"code": "X"}]},
        "anchor_completion_top": {"error_diagnostics": [
            "ANCHOR_COMPLETION_TOP: a completion candidate ranks first"]},
    }.items():
        d = tmp_path / name
        d.mkdir()
        _write(d, [("1", "Q?", 1.0, steps)], **extra)
        records, stats = bst.collect(d)
        assert records == [] and stats[name] == 1, name


def test_collect_marks_pre_grounded_anchors(tmp_path: Path) -> None:
    steps = [_step("ANCHOR_SEARCH", {"query_text": "a"}, "p_1"), _SUBMIT]
    _write(tmp_path, [("1", "Q?", 1.0, steps)],
           error_diagnostics=["PRE_GROUNDED: melanoma -> p_1"])
    records, _ = bst.collect(tmp_path)
    assert records[0].calls.splitlines()[0] == (
        'ANCHOR_SEARCH {"query_text":"a"} -> h1 (pre-grounded by the system)')
