"""Output-only clause filtering for LLM ClausePlan decomposition and plan revisions.

Descriptions below are taken from live Qwen3-14B Phase-A traces (CypherBench terrorist_attack):
models turn "what to return" into HARD clauses that no operator can ever bind, so the run
ends in MISSING_HARD_CLAUSES / budget exhaustion.
"""

from __future__ import annotations

import json

import pytest

from witness_rag.agent.clause_planner import (
    ClausePlanningError,
    is_output_only_clause,
    parse_clause_plan,
)
from witness_rag.contracts.clauses import ClauseType

_OUTPUT_ONLY = [
    (ClauseType.AGGREGATION_ORDER, "Return the names of the retrieved terrorist attacks."),
    (ClauseType.AGGREGATION_ORDER, "Return the names and death tolls of the terrorist attacks."),
    (ClauseType.AGGREGATION_ORDER, "Final submission of the answer with the retrieved data"),
    (
        ClauseType.ATTRIBUTE_PREDICATE,
        "Re-identify correct property names for TerroristAttack nodes.",
    ),
    (ClauseType.ATTRIBUTE_PREDICATE, "Validate property names for TerroristAttack nodes"),
    (ClauseType.ATTRIBUTE_PREDICATE, "The answer must return the names of the terrorists."),
    (ClauseType.ATTRIBUTE_PREDICATE, "The name of the Target."),
    (
        ClauseType.ATTRIBUTE_PREDICATE,
        "The gender of the terrorists must be retrieved from the 'gender' property.",
    ),
    (
        ClauseType.ATTRIBUTE_PREDICATE,
        "Retrieve the countries of citizenship for the terrorists responsible for the attack.",
    ),
]

_REAL_CONSTRAINTS = [
    (ClauseType.ATTRIBUTE_PREDICATE, "The weapon used in the attack must be a shotgun."),
    (ClauseType.ATTRIBUTE_PREDICATE, "The terrorist attack resulted in exactly 50 injuries."),
    (ClauseType.ATTRIBUTE_PREDICATE, "Return attacks that happened after 2010."),
    (ClauseType.AGGREGATION_ORDER, "Count how many attacks employed each weapon."),
    (
        ClauseType.AGGREGATION_ORDER,
        "The number of terrorists involved in each attack must be counted and displayed.",
    ),
    (ClauseType.STRUCTURAL_REL, "Return the attacks that targeted the Georgia Guidestones."),
    (ClauseType.ANCHOR_ENTITY, "Show the Georgia Guidestones target."),
]


@pytest.mark.parametrize(("ctype", "description"), _OUTPUT_ONLY)
def test_output_only_clauses_are_detected(ctype: ClauseType, description: str) -> None:
    assert is_output_only_clause(ctype, description)


@pytest.mark.parametrize(("ctype", "description"), _REAL_CONSTRAINTS)
def test_real_constraints_are_kept(ctype: ClauseType, description: str) -> None:
    assert not is_output_only_clause(ctype, description)


def _plan(*clauses: tuple[str, str]) -> str:
    return json.dumps({"clauses": [
        {"type": t, "mode": "HARD", "target_role": "x", "description": d} for t, d in clauses
    ]})


def test_parse_clause_plan_drops_output_only_clauses_and_renumbers() -> None:
    plan = parse_clause_plan(_plan(
        ("ANCHOR_ENTITY", "The target is the Georgia Guidestones."),
        ("ATTRIBUTE_PREDICATE", "The answer must return the names of the attacks."),
        ("STRUCTURAL_REL", "The attack targets the Georgia Guidestones."),
    ))
    assert [c.clause_id for c in plan.clauses] == ["c1", "c2"]
    assert [c.type for c in plan.clauses] == [ClauseType.ANCHOR_ENTITY, ClauseType.STRUCTURAL_REL]


def test_parse_clause_plan_with_only_output_clauses_fails_closed() -> None:
    with pytest.raises(ClausePlanningError):
        parse_clause_plan(_plan(("AGGREGATION_ORDER", "Return the names of the attacks.")))


def test_plan_revisions_drop_output_only_additions() -> None:
    from witness_rag.agent.orchestrator import _without_redundant_additions
    from witness_rag.contracts.clauses import Clause, ClauseMode, ClausePlan, PlanRevision

    base = ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="Target", description="Georgia Guidestones"),
    ))

    def clause(cid: str, ctype: ClauseType, desc: str) -> Clause:
        return Clause(clause_id=cid, type=ctype, mode=ClauseMode.HARD, target_role="x",
                      description=desc)

    only_output = PlanRevision(reason="r", add_clauses=(
        clause("c2", ClauseType.AGGREGATION_ORDER, "Final submission of the answer"),
    ))
    assert _without_redundant_additions(base, only_output) is None

    mixed = PlanRevision(reason="r", add_clauses=(
        clause("c2", ClauseType.ATTRIBUTE_PREDICATE, "Validate property names for Target"),
        clause("c3", ClauseType.ATTRIBUTE_PREDICATE, "The attack must have more than 5 deaths"),
    ))
    kept = _without_redundant_additions(base, mixed)
    assert kept is not None
    assert [c.clause_id for c in kept.add_clauses] == ["c3"]
