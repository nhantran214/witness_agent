"""Round 9: STaRK trajectory exemplars.

Spec: docs/superpowers/specs/2026-12-22-stark-trajectory-exemplars-design.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from witness_rag.exemplars.trajectory import (
    TRAJ_FOOTER,
    TRAJ_HEADER,
    TrajectoryBank,
    TrajectoryRecord,
    compact_trajectory,
    render_trajectory_lines,
    witness_steps,
)


def _step(op: str, args: dict[str, Any], *, handle: str | None = None, error: str | None = None,
          memoized: bool = False, parents: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"operator": op, "arguments": args, "output_handle": handle, "error_code": error,
            "memoized": memoized, "parent_handles": list(parents)}


def test_compact_trajectory_keeps_successful_calls_without_clause_ids() -> None:
    steps = [
        _step("ANCHOR_SEARCH", {"clause_ids": ["c1"], "labels": ["drug"], "query_text": "Sorafenib",
                                "k": 5, "prop_filters": [], "entity_ref": None}, handle="p_1"),
        _step("TYPED_EXPAND", {"clause_ids": ["c2"], "source_handle": "p_9"},
              error="UNKNOWN_HANDLE"),
        _step("ANCHOR_SEARCH", {"labels": ["drug"], "query_text": "Sorafenib", "k": 5},
              handle="p_1", memoized=True),
        _step("TYPED_EXPAND", {"clause_ids": ["c2"], "source_handle": "p_1",
                               "rel_type": "INDICATION", "target_label": "disease"}, handle="p_2"),
        _step("SUBMIT_WITNESS", {"claimed_clause_ids": ["c1", "c2"], "target_handle": "p_2"},
              handle="p_2"),
    ]
    text = compact_trajectory(steps)
    assert text is not None
    assert text.splitlines() == [
        'ANCHOR_SEARCH {"labels":["drug"],"query_text":"Sorafenib","k":5} -> h1',
        'TYPED_EXPAND {"source_handle":"h1","rel_type":"INDICATION","target_label":"disease"}'
        " -> h2",
        'SUBMIT_WITNESS {"target_handle":"h2"}',
    ]
    assert "clause_ids" not in text


def test_compact_trajectory_renames_handles_cleans_nested_and_marks_pre_grounded() -> None:
    """Exemplar handles must never name a live workspace pool (p_1 exists after pre-grounding)."""
    steps = [
        _step("ANCHOR_SEARCH", {"query_text": "A2M"}, handle="p_1"),
        _step("ANCHOR_SEARCH", {"query_text": "PDGFRB"}, handle="p_3"),
        _step("SET_COMBINE", {"op": "INTERSECT", "handles": ["p_1", "p_3"],
                              "hops": [{"rel": "X", "dst_entity_ref": None, "extra": []}]},
              handle="p_5", parents=("p_1", "p_3")),
        _step("SUBMIT_WITNESS", {"target_handle": "p_5"}, handle="p_5", parents=("p_5",)),
    ]
    text = compact_trajectory(steps, pre_grounded=frozenset({"p_1"}))
    assert text is not None
    assert text.splitlines() == [
        'ANCHOR_SEARCH {"query_text":"A2M"} -> h1 (pre-grounded by the system)',
        'ANCHOR_SEARCH {"query_text":"PDGFRB"} -> h2',
        'SET_COMBINE {"op":"INTERSECT","handles":["h1","h2"],"hops":[{"rel":"X"}]} -> h3',
        'SUBMIT_WITNESS {"target_handle":"h3"}',
    ]
    assert "p_" not in text


def test_compact_trajectory_drops_long_or_empty() -> None:
    long_args = {"query_text": "x" * 2000}
    assert compact_trajectory([_step("ANCHOR_SEARCH", long_args, handle="p_1")]) is None
    assert compact_trajectory([_step("TYPED_EXPAND", {}, error="E")]) is None


def test_witness_steps_keeps_only_ancestors_of_the_final_submit() -> None:
    a1 = _step("ANCHOR_SEARCH", {"query_text": "a"}, handle="p_1")
    a2 = _step("ANCHOR_SEARCH", {"query_text": "dead end"}, handle="p_2")
    ex = _step("TYPED_EXPAND", {"source_handle": "p_1"}, handle="p_3", parents=("p_1",))
    ex_dead = _step("TYPED_EXPAND", {"source_handle": "p_2"}, handle="p_4", parents=("p_2",))
    first = _step("SUBMIT_WITNESS", {"target_handle": "p_4"}, handle="p_4", parents=("p_4",),
                  error="VERIFIER_REJECTED")
    sub = _step("SUBMIT_WITNESS", {"target_handle": "p_3"}, handle="p_3", parents=("p_3",))
    assert witness_steps([a1, a2, ex, ex_dead, first, sub]) == [a1, ex, sub]


def test_witness_steps_none_without_a_non_empty_submit() -> None:
    a1 = _step("ANCHOR_SEARCH", {"query_text": "a"}, handle="p_1")
    empty = _step("SUBMIT_WITNESS", {"target_handle": "p_1", "empty_verified": True},
                  handle="p_1", parents=("p_1",))
    assert witness_steps([a1]) is None
    assert witness_steps([a1, empty]) is None
    # parent_handles missing (older traces): handle-valued arguments are followed instead
    sub = {**_step("SUBMIT_WITNESS", {"target_handle": "p_1"}, handle="p_1"),
           "parent_handles": None}
    assert witness_steps([a1, sub]) == [a1, sub]


def test_render_trajectory_lines() -> None:
    rec = TrajectoryRecord(qid="9117", question="Which drug?", calls="A {} -> p_1\nB {}")
    lines = render_trajectory_lines([rec])
    assert lines == [TRAJ_HEADER, "Q: Which drug?", "A {} -> p_1", "B {}", TRAJ_FOOTER]
    assert render_trajectory_lines([]) == []
    assert "clause_ids" in TRAJ_FOOTER


def test_bank_load_and_select(tmp_path: Path) -> None:
    recs = [TrajectoryRecord(qid=str(i), question=f"q{i}", calls="A {}") for i in range(3)]
    (tmp_path / "bank.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in recs))
    np.save(tmp_path / "bank_emb.npy", np.asarray([[1, 0], [0, 1], [0.8, 0.6]], np.float32))
    bank = TrajectoryBank.load(tmp_path)
    picked = bank.select(np.asarray([1, 0], np.float32), k=2)
    assert [r.qid for r in picked] == ["0", "2"]
    assert bank.top_similarity(np.asarray([1, 0], np.float32)) == 1.0
