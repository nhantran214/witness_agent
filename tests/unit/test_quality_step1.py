"""Quality step 1: anchor_completion (docs/quality_step1.md).

Before a RANKED_ENTITIES answer is ranked, the answer pool is completed with the answer-typed
1-hop neighbours of the pinned anchors (system TYPED_EXPAND, no LLM call) and the answer-typed
entries of the trajectory's other pools. Each added candidate keeps an honest clause mask and a
witness edge, ranks below the verified answers, and never counts as verified.
"""

from __future__ import annotations

from typing import Any

from tests.unit.test_agent_orchestrator import _anchor_alice_args, _tool_call_step
from tests.unit.test_latency_group2 import _run
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.runtime.experiment import PhaseAConfig

# The agent keeps only Alice's *active* projects (BridgeAlpha, BridgeBeta) and submits them;
# NoiseProj is also led by Alice but was filtered out.
_ACTIVE_PROJECTS = [
    _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="t1"),
    _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
         "target_label": "Project", "clause_ids": ["c2"],
         "target_filters": [{"prop": "status", "op": "=", "value": "Active"}]},
        call_id="t2",
    ),
    _tool_call_step(
        "SUBMIT_WITNESS", {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
        call_id="t3",
    ),
]


def _ranked(res: Any) -> list[Any]:
    return [c.domain_id for c in res.artifact.ranked_candidates]


def test_turned_off_keeps_only_the_submitted_pool() -> None:
    res, _ = _run(_ACTIVE_PROJECTS, anchor_completion=False)
    assert _ranked(res) == ["b1", "b2"]
    assert not any("ANCHOR_COMPLETION" in d for d in res.trace.error_diagnostics)


def test_anchor_neighbour_is_appended_with_an_honest_mask_and_witness_edge() -> None:
    base, _ = _run(_ACTIVE_PROJECTS)
    res, calls = _run(_ACTIVE_PROJECTS, anchor_completion=True)
    assert _ranked(res) == ["b1", "b2", "n3"]  # verified answers first, completion after
    added = res.artifact.ranked_candidates[2]
    assert added.clause_satisfaction_mask == {"c1": True, "c2": False}
    assert [e.rel_type for e in added.witness_slice.edges] == ["LEADS"]  # why-provenance
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert any(
        d.startswith("ANCHOR_COMPLETION: +1 candidate(s) of 1 found")
        for d in res.trace.error_diagnostics
    )
    assert res.llm_turns == base.llm_turns and len(calls) == len(_ACTIVE_PROJECTS)  # no LLM call
    assert res.steps_used == base.steps_used  # system expansions are not agent steps


def test_only_answer_typed_neighbours_are_added() -> None:
    # Alice also DIRECTED / ACTED_IN movies; the answer is a Project, so no Movie is added.
    res, _ = _run(_ACTIVE_PROJECTS, anchor_completion=True)
    assert all(c.domain_id not in ("m1", "m2") for c in res.artifact.ranked_candidates)


def test_answer_typed_nodes_of_other_pools_are_added_unverified() -> None:
    # The agent also looked up an award it did not submit (NoiseAward); Alice has no direct
    # edge to any award, so only that touched node is added, with every clause unmet.
    script = [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="t1"),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
             "target_label": "Project", "clause_ids": ["c2"]},
            call_id="t2",
        ),
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
             "target_label": "Award", "clause_ids": ["c2"]},
            call_id="t3",
        ),
        _tool_call_step(
            "ANCHOR_SEARCH",
            {"mode": "exact_prop", "labels": ["Award"],
             "prop_filters": [{"prop": "name", "op": "=", "value": "NoiseAward"}]},
            call_id="t4",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "p_3", "claimed_clause_ids": ["c1", "c2"]},
            call_id="t5",
        ),
    ]
    base, _ = _run(script, anchor_completion=False)
    res, _ = _run(script, anchor_completion=True)
    assert _ranked(res) == [*_ranked(base), "n4"]
    assert res.artifact.ranked_candidates[-1].clause_satisfaction_mask == {
        "c1": False, "c2": False}
    assert res.artifact.completion_status == base.artifact.completion_status


def test_anchor_completion_is_on_by_default() -> None:
    # Turned on 2026-12-17 after the STaRK val A/B (docs/quality_step1.md).
    from witness_rag.agent.orchestrator import AgentBudgetConfig

    assert PhaseAConfig.model_fields["anchor_completion"].default is True
    assert AgentBudgetConfig().anchor_completion is True


_ONLY_ALPHA = [
    _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="t1"),
    _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
         "target_label": "Project", "clause_ids": ["c2"],
         "target_filters": [{"prop": "name", "op": "=", "value": "BridgeAlpha"}]},
        call_id="t2",
    ),
    _tool_call_step(
        "SUBMIT_WITNESS", {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
        call_id="t3",
    ),
]


def test_completion_keeps_at_most_anchor_completion_max_candidates() -> None:
    """Closure ranks only the top 25 of its pool by (clause evidence, question similarity), so
    the cap keeps the best completion candidates by that key and drops the rest unranked."""
    full, _ = _run(_ONLY_ALPHA, anchor_completion=True)
    assert _ranked(full)[0] == "b1" and set(_ranked(full)[1:]) == {"b2", "n3"}
    capped, _ = _run(_ONLY_ALPHA, anchor_completion=True, anchor_completion_max=1)
    assert len(_ranked(capped)) == 2 and _ranked(capped)[0] == "b1"
    assert any(
        d.startswith("ANCHOR_COMPLETION: +1 candidate(s) of 2 found")
        for d in capped.trace.error_diagnostics
    )


def test_default_cap_is_the_closure_ranking_window() -> None:
    from witness_rag.agent.orchestrator import AgentBudgetConfig

    # 40 = closure_top_k since 2026-12-18 (round 2 B: both raised together).
    assert AgentBudgetConfig().anchor_completion_max == AgentBudgetConfig().closure_top_k == 40
    assert PhaseAConfig.model_fields["anchor_completion_max"].default == 40


def test_no_answer_labels_adds_nothing_and_keeps_the_four_tuple_shape() -> None:
    from types import SimpleNamespace

    from witness_rag.agent.orchestrator import WitnessAgentOrchestrator

    ws = SimpleNamespace(witness_ledger=None)
    plan = SimpleNamespace(clauses=())
    out = WitnessAgentOrchestrator._anchor_completion(
        SimpleNamespace(), ws, None, frozenset(), plan  # type: ignore[arg-type]
    )
    assert out == (ws, None, 0, 0)
