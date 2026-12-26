"""Latency group 5: pre_ground_anchors (docs/latency_group5.md).

In REGIME_B, an ANCHOR_ENTITY clause whose description contains a node name that appears
verbatim in the question is grounded by an exact-name ANCHOR_SEARCH before the first agent
turn, without an LLM call, so the agent does not spend a turn on it. The search is shown to the
model as an ordinary assistant tool-call turn plus its observation.
"""

from __future__ import annotations

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import _HAPPY_TOOL_SCRIPT, _make_two_clause_plan
from tests.unit.test_latency_group2 import _answer, _run
from witness_rag.contracts.clauses import Clause, ClauseMode, ClausePlan, ClauseType
from witness_rag.contracts.trace import OperatorName
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.runtime.experiment import PhaseAConfig


def test_named_anchor_is_grounded_before_the_first_turn() -> None:
    base, _ = _run(_HAPPY_TOOL_SCRIPT)
    # The agent no longer needs the script's ANCHOR_SEARCH: p_1 already exists.
    pre, calls = _run(_HAPPY_TOOL_SCRIPT[1:], pre_ground_anchors=True)
    assert pre.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert _answer(pre) == _answer(base)
    assert pre.llm_turns == base.llm_turns - 1
    assert pre.steps_used == base.steps_used  # the search still counts as a step
    first = pre.trace.steps[0]
    assert first.operator == OperatorName.ANCHOR_SEARCH
    assert first.arguments["mode"] == "exact_prop"
    assert first.arguments["clause_ids"] == ["c1"]
    assert first.output_handle == "p_1"
    assert "[PRE_GROUNDED]" in calls[0][1]["content"]
    assert any(d.startswith("PRE_GROUNDED: Alice -> p_1") for d in pre.trace.error_diagnostics)


def test_pre_grounded_search_is_shown_as_a_tool_call_turn() -> None:
    """The model must see a complete call (with clause_ids) to imitate, then its observation."""
    import json

    _, calls = _run(_HAPPY_TOOL_SCRIPT[1:], pre_ground_anchors=True)
    first_turn = calls[0]
    assert [m["role"] for m in first_turn] == ["system", "user", "assistant", "user"]
    assert "handle=p_1" not in first_turn[1]["content"]  # observation is not pasted in the prompt
    (call,) = first_turn[2]["tool_calls"]
    assert call["function"]["name"] == "ANCHOR_SEARCH"
    args = json.loads(call["function"]["arguments"])
    assert args["clause_ids"] == ["c1"] and args["mode"] == "exact_prop"
    assert "handle=p_1" in first_turn[3]["content"]


def test_off_by_default() -> None:
    res, calls = _run(_HAPPY_TOOL_SCRIPT)
    assert "[PRE_GROUNDED]" not in calls[0][1]["content"]
    assert not any(d.startswith("PRE_GROUNDED") for d in res.trace.error_diagnostics)
    assert res.trace.steps[0].arguments["k"] == 25  # the script's own search, not k=5


def _plan(description: str) -> ClausePlan:
    c1 = Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
                target_role="person", description=description)
    return ClausePlan(clauses=(c1, _make_two_clause_plan().clauses[1]))


def test_only_names_in_the_clause_description_are_grounded() -> None:
    from tests.unit.test_agent_orchestrator import _make_diamond_components
    from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
    from witness_rag.llm.adapter import DeterministicMockLLMAdapter

    client, executor, verifier, snapshot_id = _make_diamond_components()
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=[], model_id="m"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(pre_ground_anchors=True),
    )
    q = "Which award did projects led by Alice win?"
    hit = orch._pre_ground_searches(q, _plan("Person named Alice"))
    assert [(a["query_text"], a["labels"], a["clause_ids"]) for a in hit] == [
        ("Alice", ["Person"], ["c1"])]
    # Name in the question but not in the anchor clause's description: left to the agent.
    assert orch._pre_ground_searches(q, _plan("The person who leads the projects")) == []


def test_several_names_for_one_clause_are_left_to_the_agent() -> None:
    from tests.unit.test_agent_orchestrator import _make_diamond_components
    from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
    from witness_rag.llm.adapter import DeterministicMockLLMAdapter

    client, executor, verifier, snapshot_id = _make_diamond_components()
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=[], model_id="m"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(pre_ground_anchors=True),
    )
    q = "Projects led by Alice or NoiseOne?"
    plan = ClausePlan(clauses=(Clause(
        clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
        target_role="Person", description="Alice or NoiseOne, the project leads"),))
    linked = {m.value for m in orch._link_names(q)}
    assert {"Alice", "NoiseOne"} <= linked
    assert orch._pre_ground_searches(q, plan) == []


def test_two_clauses_with_one_name_share_one_search() -> None:
    from tests.unit.test_agent_orchestrator import _make_diamond_components
    from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
    from witness_rag.llm.adapter import DeterministicMockLLMAdapter

    client, executor, verifier, snapshot_id = _make_diamond_components()
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=[], model_id="m"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(pre_ground_anchors=True),
    )
    c = [Clause(clause_id=f"c{i}", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
                target_role="Person", description=f"Alice, view {i}") for i in (1, 2)]
    hit = orch._pre_ground_searches("Projects led by Alice?", ClausePlan(clauses=tuple(c)))
    assert len(hit) == 1 and hit[0]["clause_ids"] == ["c1", "c2"]


def test_phase_a_config_flag_defaults_on() -> None:
    # On by default since 2026-12-18 (round-2 final configuration; REGIME_B only).
    assert PhaseAConfig.model_fields["pre_ground_anchors"].default is True
