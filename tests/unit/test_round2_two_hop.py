"""Round 2 C1: anchor_completion_two_hop (docs/plans/2026-12-17-quality-latency-round2-plan.md).

With the flag, anchor completion also follows anchor -> X -> answer type, where X is a node
type the clause plan names. Each candidate found that way hangs off the anchor clause only
(honest mask) and its two edges join the collected witness graph (why-provenance).
"""

from __future__ import annotations

from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import _anchor_alice_args, _make_diamond_components
from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OperatorName,
)
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.memory.workspace import Workspace
from witness_rag.runtime.experiment import PhaseAConfig


def _plan(mid_role: str = "Project") -> ClausePlan:
    return ClausePlan(
        clauses=(
            Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
                   target_role="person", description="Person named Alice"),
            Clause(clause_id="c2", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
                   target_role=mid_role, description="Award won by a project Alice leads"),
        )
    )


def _complete(two_hop: bool, mid_role: str = "Project") -> tuple[Any, Any, Any]:
    """Pin Alice to c1, then complete an empty Award answer."""
    client, executor, verifier, snapshot_id = _make_diamond_components()
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=[], model_id="mock-c1"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(anchor_completion_two_hop=two_hop),
    )
    plan = _plan(mid_role)
    res = executor.execute(
        OperatorName.ANCHOR_SEARCH, _anchor_alice_args(clause_ids=["c1"]),
        Workspace(db_snapshot_id=snapshot_id), clause_plan=plan, max_steps=10,
    )
    assert res.ok and len(res.pinned_entities) == 1
    c1 = plan.clauses[0].model_copy(update={"pinned_entities": res.pinned_entities})
    plan = plan.model_copy(update={"clauses": (c1, plan.clauses[1])})
    out = orch._anchor_completion(res.workspace, None, frozenset({"Award"}), plan)
    return out, executor, plan


def test_two_hop_is_off_by_default() -> None:
    assert AgentBudgetConfig().anchor_completion_two_hop is False
    assert PhaseAConfig.model_fields["anchor_completion_two_hop"].default is False
    (_, pool, added, found), _, _ = _complete(two_hop=False)
    # Alice has no direct edge to an award, so 1-hop completion finds nothing.
    assert (pool, added, found) == (None, 0, 0)


def test_two_hop_adds_the_award_through_a_plan_named_project() -> None:
    (_, pool, added, found), executor, _ = _complete(two_hop=True)
    assert (added, found) == (1, 1)
    (entry,) = pool.entries
    assert entry.domain_id == "t1"  # TargetPrize, won by BridgeAlpha/BridgeBeta
    assert entry.clause_satisfaction_mask == {"c1": True, "c2": False}
    edges = executor.collected_edges
    # why-provenance: both hops of the witness path are collected (Alice -LEADS-> project
    # -WON-> TargetPrize).
    won_from = {e.src for e in edges if e.rel_type == "WON" and e.tgt == entry.element_id}
    assert won_from
    assert any(e.rel_type == "LEADS" and e.tgt in won_from for e in edges)


def test_two_hop_only_goes_through_types_the_plan_names() -> None:
    (_, pool, added, _), _, _ = _complete(two_hop=True, mid_role="Movie")
    assert (pool, added) == (None, 0)
