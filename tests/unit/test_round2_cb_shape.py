"""Round 2 group D (docs/plans/2026-12-17-quality-latency-round2-plan.md): CypherBench answer
shape — sort-only columns (D1), names missing next to counts (D2), the given entity returned
as its own 'same ... as' answer (D3), and SUBMIT re-compiling a table's raw spec (D4)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.unit.test_agent_orchestrator import (
    _make_diamond_components,
    _make_two_clause_plan,
)
from witness_rag.agent.answer_shaper import drop_sort_key_column
from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.contracts.clauses import OperatorName, OutputMode
from witness_rag.memory.workspace import Workspace
from witness_rag.operators.registry import SubmitWitnessInput
from witness_rag.runtime.experiment import PhaseAConfig

_SORTED_Q = "What are the names of terrorist attacks in Pakistan, sorted by the number of deaths?"
_ROWS = [{"n0_name": "A", "n0_number_of_deaths": 3}, {"n0_name": "B", "n0_number_of_deaths": 1}]


def test_sort_only_column_is_dropped() -> None:
    cols, rows, note = drop_sort_key_column(
        _SORTED_Q, ["n0_name", "n0_number_of_deaths"], _ROWS, "n0.number_of_deaths")
    assert cols == ("n0_name",) and rows == ({"n0_name": "A"}, {"n0_name": "B"})
    assert note and "n0_number_of_deaths" in note


def test_sort_column_the_question_asks_for_is_kept() -> None:
    q = "What are the names and the number of deaths of attacks in Pakistan, sorted by deaths?"
    cols, _, note = drop_sort_key_column(
        q, ["n0_name", "n0_number_of_deaths"], _ROWS, "n0.number_of_deaths")
    assert cols == ("n0_name", "n0_number_of_deaths") and note is None


def test_no_sorting_phrase_or_no_sort_by_keeps_the_table() -> None:
    q = "What are the names of attacks in Pakistan with the most deaths?"
    cols, _, _ = drop_sort_key_column(q, ["n0_name", "n0_number_of_deaths"], _ROWS,
                                      "n0.number_of_deaths")
    assert len(cols) == 2
    cols, _, _ = drop_sort_key_column(_SORTED_Q, ["n0_name", "n0_number_of_deaths"], _ROWS, None)
    assert len(cols) == 2
    # The only column is never dropped.
    cols, _, _ = drop_sort_key_column(_SORTED_Q, ["n0_number_of_deaths"], _ROWS,
                                      "n0.number_of_deaths")
    assert cols == ("n0_number_of_deaths",)


def _verifier() -> Any:
    from witness_rag.witness.verifier import ClauseVerifier

    client, _, _, _ = _make_diamond_components()
    return ClauseVerifier(client.registry, answer_shape_checks=True)


def _cq(*, agg: bool = True, names: tuple[str, ...] = ()) -> Any:
    return SimpleNamespace(
        has_aggregation=agg, equality_bindings=tuple(("L", "name", n) for n in names))


def test_names_and_count_question_rejects_a_count_only_table() -> None:
    v = _verifier()
    q = "What are the names of weapons used in attacks in India, and how many attacks used each?"
    fb = v._answer_shape_rejection("REGIME_A", q, _cq(), [{"agg_value": 3}])
    assert fb is not None and fb.reason_code == "NAMES_NOT_RETURNED"
    assert v._answer_shape_rejection(
        "REGIME_A", q, _cq(), [{"n0_name": "gun", "agg_value": 3}]) is None
    assert v._answer_shape_rejection(
        "REGIME_A", "How many attacks happened in India?", _cq(), [{"agg_value": 3}]) is None


def test_same_as_question_rejects_the_given_entity_as_answer() -> None:
    v = _verifier()
    q = "What are the names of attacks that targeted the same target as the 2006 Madrid bombing?"
    given = _cq(agg=False, names=("2006 Madrid bombing",))
    fb = v._answer_shape_rejection(
        "REGIME_A", q, given, [{"attack_name": "2006 Madrid bombing", "date": "2006-12-30"}])
    assert fb is not None and fb.reason_code == "ANSWER_IS_GIVEN_ENTITY"
    assert v._answer_shape_rejection(
        "REGIME_A", q, given, [{"attack_name": "July 1979 Madrid bombings"}]) is None


def test_shape_checks_default_on_in_the_agent_only() -> None:
    from witness_rag.witness.verifier import ClauseVerifier

    client, _, _, _ = _make_diamond_components()
    assert ClauseVerifier(client.registry).answer_shape_checks is False
    # The verifier stays neutral; the agent turns the checks on by default since 2026-12-18.
    assert AgentBudgetConfig().answer_shape_checks is True
    assert AgentBudgetConfig().drop_sort_key is True
    f = PhaseAConfig.model_fields
    assert f["answer_shape_checks"].default is True and f["drop_sort_key"].default is True


def test_submit_of_a_table_ignores_the_copied_raw_spec() -> None:
    _, executor, _, snapshot_id = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    executor.output_mode = OutputMode.EXACT_TABLE
    plan = _make_two_clause_plan()
    spec = {
        "root_var": "person", "root_label": "Person",
        "root_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
        "hops": [{"src_var": "person", "rel_var": "r", "dst_var": "project",
                  "rel_type": "LEADS", "direction": "OUT", "dst_label": "Project"}],
        "target_var": "project", "return_fields": ["project.name"],
    }
    agg = executor.execute(OperatorName.AGGREGATE_PROJECT, spec,
                           Workspace(db_snapshot_id=snapshot_id), clause_plan=plan, max_steps=10)
    assert agg.ok and agg.output_handle is not None
    # A raw spec that does not compile on its own (COUNT grouped by the counted entity).
    bad = {**spec, "agg_fn": "COUNT", "agg_var": "person", "group_by": ["person.name"]}
    sub = executor.execute(
        OperatorName.SUBMIT_WITNESS,
        {"target_handle": agg.output_handle, "claimed_clause_ids": ["c1", "c2"],
         "compiled_plan_spec": bad},
        agg.workspace, clause_plan=plan, max_steps=10,
    )
    assert sub.ok, sub.error_message
    assert sub.submission_payload is not None
    assert sub.submission_payload.compiled_plan_spec is None
    assert any("compiled_plan_spec ignored" in n for n in sub.extra_notes)


def test_submit_drops_a_spec_without_root_label() -> None:
    # Round 2 B: models copied {'limit': 500} into compiled_plan_spec (12-14 STaRK runs / 300).
    ok = SubmitWitnessInput.model_validate(
        {"target_handle": "p_3", "claimed_clause_ids": ["c1"], "compiled_plan_spec": {"limit": 500}}
    )
    assert ok.compiled_plan_spec is None and ok.target_handle == "p_3"
    with pytest.raises(ValueError, match="requires target_handle"):
        SubmitWitnessInput.model_validate({"compiled_plan_spec": {"limit": 500}})
