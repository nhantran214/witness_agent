"""Round 2 flags (docs/plans/2026-12-17-quality-latency-round2-plan.md): auto_submit,
stall_stop_after, closure_top_k. All are off by default."""

from __future__ import annotations

from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _COMPILE_FIRST_SCRIPT,
    _REQ_TABLE,
    _anchor_alice_args,
    _make_diamond_components,
    _make_two_clause_plan,
    _RecordingAdapter,
    _tool_call_step,
)
from tests.unit.test_latency_group2 import _run
from tests.unit.test_quality_step1 import _ACTIVE_PROJECTS
from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.contracts.clauses import Clause, ClauseMode, ClausePlan, ClauseType
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.runtime.experiment import PhaseAConfig


def _compile_first(script: list[Any], **budget: Any) -> tuple[Any, _RecordingAdapter]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-r2"))
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, regime_a_compile_first=True, **budget),
    )
    return orch, rec


def _rows(res: Any) -> list[Any]:
    agg = res.artifact.clause_proofs.aggregate_results
    return list(agg.rows) if agg is not None else []


def test_round2_flags_are_on_by_default() -> None:
    b = AgentBudgetConfig()
    assert (b.auto_submit, b.stall_stop_after, b.closure_top_k) == (True, 2, 40)
    f = PhaseAConfig.model_fields
    assert (f["auto_submit"].default, f["stall_stop_after"].default,
            f["closure_top_k"].default) == (True, 2, 40)


def test_auto_submit_closes_a_verified_table_without_the_submit_turn() -> None:
    base, base_rec = _compile_first(list(_COMPILE_FIRST_SCRIPT))
    want = base.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())

    # Only the AGGREGATE_PROJECT turn is scripted: the model is never asked to submit.
    orch, rec = _compile_first(list(_COMPILE_FIRST_SCRIPT[:1]), auto_submit=True)
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())

    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE, (
        res.trace.error_diagnostics
    )
    assert len(rec.calls) == len(base_rec.calls) - 1
    assert "AUTO_SUBMIT: s_1" in res.trace.error_diagnostics
    # Same answer and the same why-provenance as the model's own submission.
    assert _rows(res) == _rows(want)
    assert {n.element_id for n in res.artifact.witness_subgraph.nodes} == {
        n.element_id for n in want.artifact.witness_subgraph.nodes
    }
    assert res.trace.verifier_rejections == 0


def test_rejected_auto_submit_is_silent_and_the_model_continues() -> None:
    # A HARD clause the table has no evidence for: the verifier rejects the auto submission.
    plan = ClausePlan(clauses=(
        *_make_two_clause_plan().clauses,
        Clause(clause_id="c3", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="Award", description="The award 'NoiseAward'"),
    ))
    base, base_rec = _compile_first(list(_COMPILE_FIRST_SCRIPT))
    want = base.run(_REQ_TABLE, clause_plan=plan)
    orch, rec = _compile_first(list(_COMPILE_FIRST_SCRIPT), auto_submit=True)
    res = orch.run(_REQ_TABLE, clause_plan=plan)

    assert any(d.startswith("AUTO_SUBMIT_REJECTED[") for d in res.trace.error_diagnostics)
    # The model's next turn sees exactly what it would have seen without auto_submit.
    assert len(rec.calls) >= 2
    assert rec.calls[1] == base_rec.calls[1]
    assert res.artifact.completion_status == want.artifact.completion_status
    # The model's own rejected SUBMIT counts; the silent auto one does not.
    rejected = sum(d.startswith("VERIFIER_REJECTED") for d in res.trace.error_diagnostics)
    assert res.trace.verifier_rejections == rejected


def test_auto_submit_does_not_apply_to_ranked_entities() -> None:
    res, _ = _run(_ACTIVE_PROJECTS, auto_submit=True)
    assert not any(d.startswith("AUTO_SUBMIT") for d in res.trace.error_diagnostics)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


_SAME_SEARCH = _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]))
_LOOPING = [
    {**_SAME_SEARCH, "tool_calls": [{**_SAME_SEARCH["tool_calls"][0], "id": f"t{i}"}]}
    for i in range(1, 7)
]


def test_stall_stop_ends_a_run_of_repeated_calls() -> None:
    full, _ = _run(list(_LOOPING), max_steps_override=6)
    stopped, _ = _run(list(_LOOPING), max_steps_override=6, stall_stop_after=2)
    assert full.steps_used == 6
    assert stopped.steps_used == 3  # 1 real search + 2 memoized repeats
    assert any(d.startswith("STALL_STOP") for d in stopped.trace.error_diagnostics)
    assert stopped.artifact.completion_status != CompletionStatus.VERIFIED_COMPLETE


def test_stall_stop_does_not_apply_to_exact_tables() -> None:
    # Regime A runs often repair a rejected table, so a stall there is not a reason to stop.
    looping = [
        {**_SAME_SEARCH, "tool_calls": [{**_SAME_SEARCH["tool_calls"][0], "id": f"t{i}"}]}
        for i in range(1, 7)
    ]
    orch, _ = _compile_first(looping, stall_stop_after=2)
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert not any(d.startswith("STALL_STOP") for d in res.trace.error_diagnostics)
    assert res.steps_used > 3


def test_stall_stop_resets_on_a_useful_step() -> None:
    res, _ = _run(list(_ACTIVE_PROJECTS), stall_stop_after=1)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert not any(d.startswith("STALL_STOP") for d in res.trace.error_diagnostics)


def test_closure_top_k_bounds_the_ranked_list() -> None:
    wide, _ = _run(list(_ACTIVE_PROJECTS), anchor_completion=True)
    narrow, _ = _run(list(_ACTIVE_PROJECTS), anchor_completion=True, closure_top_k=1)
    assert len(wide.artifact.ranked_candidates) > 1
    assert len(narrow.artifact.ranked_candidates) == 1


# Submits the anchor pool p_1 (only c1 evidenced) first, then the right pool.
_EARLY_SUBMIT = [
    _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="t1"),
    _tool_call_step(
        "SUBMIT_WITNESS", {"target_handle": "p_1", "claimed_clause_ids": ["c1"]}, call_id="t2",
    ),
    *_ACTIVE_PROJECTS[1:],
]


def test_close_after_rejection_closes_ranked_runs_at_the_first_missing_clause_rejection() -> None:
    full, _ = _run(list(_EARLY_SUBMIT))
    closed, calls = _run(list(_EARLY_SUBMIT), close_after_rejection=True)
    assert full.steps_used == 4
    assert closed.steps_used == 2 and len(calls) == 2
    assert any(d.startswith("CLOSE_AFTER_REJECTION") for d in closed.trace.error_diagnostics)
    # Hard clauses were found unmet with budget left: relaxed, not budget-exhausted.
    assert closed.artifact.completion_status == CompletionStatus.PARTIAL_RELAXED
    assert closed.artifact.clause_proofs.unverified_clauses
    assert closed.trace.final_artifact.ranked_candidates or closed.artifact.ranked_candidates


def test_close_after_rejection_defaults_on() -> None:
    assert AgentBudgetConfig().close_after_rejection is True
    assert PhaseAConfig.model_fields["close_after_rejection"].default is True
