"""Round 10 (docs/round10_notes.md §4-5): schema-grounded HARD/SOFT of LLM clause plans.

Qwen3-32B turned descriptive STaRK conditions into SEMANTIC_TEXT HARD / ATTRIBUTE_PREDICATE HARD
clauses (78 / 95 on 300 train questions vs 13 / 43 for Qwen3-14B) that the graph has no property to
prove, so its witnesses closed PARTIAL_RELAXED instead of VERIFIED_COMPLETE at equal hit@1.
P1 (`plan_semantic_soft`) and P2 (`plan_attr_schema_check`) make the boundary follow the schema.
"""

from __future__ import annotations

import json

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _HAPPY_TOOL_SCRIPT,
    _REQ_PLAN,
    _make_diamond_components,
    _RecordingAdapter,
)
from witness_rag.agent.clause_planner import normalize_plan_modes
from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OutputMode,
    RelationTripleProfile,
    SchemaProfile,
)
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.runtime.experiment import PhaseAConfig

_META = {"id": "STR", "name": "STR", "raw_node_type": "STR", "source": "STR", "type": "STR"}


def _registry(node_properties: dict[str, dict[str, str]]) -> SchemaSymbolRegistry:
    labels = tuple(node_properties)
    profile = SchemaProfile(
        node_labels=labels,
        relation_profiles=(
            RelationTripleProfile(
                src_label=labels[0], rel_type="REL", dst_label=labels[-1], edge_count=10,
                reciprocity=0.0, median_out_deg=1.0, p99_out_deg=2.0,
            ),
        ),
        label_mapping={x: x for x in labels},
        rel_mapping={"REL": "REL"},
        node_properties=node_properties,
    )
    return SchemaSymbolRegistry(profile, node_properties_by_label=node_properties)


def _stark() -> SchemaSymbolRegistry:
    """STaRK-PRIME's catalog: identity / provenance properties only."""
    return _registry({"disease": dict(_META), "drug": dict(_META), "gene_protein": dict(_META)})


def _typed() -> SchemaSymbolRegistry:
    """A CypherBench-like catalog: Player has domain attributes, Position has none."""
    return _registry({
        "Player": {"name": "STR", "height_cm": "FLOAT", "gender": "STR"},
        "Position": {"name": "STR"},
    })


def _plan(*clauses: tuple[ClauseType, ClauseMode, str]) -> ClausePlan:
    return ClausePlan(clauses=tuple(
        Clause(clause_id=f"c{i}", type=t, mode=m, target_role=role, description=f"clause {i}")
        for i, (t, m, role) in enumerate(clauses, start=1)
    ))


A, S, ATTR = ClauseType.ANCHOR_ENTITY, ClauseType.SEMANTIC_TEXT, ClauseType.ATTRIBUTE_PREDICATE
HARD, SOFT = ClauseMode.HARD, ClauseMode.SOFT
RANKED, TABLE = OutputMode.RANKED_ENTITIES, OutputMode.EXACT_TABLE


def _shape(plan: ClausePlan) -> list[tuple[ClauseType, ClauseMode]]:
    return [(c.type, c.mode) for c in plan.clauses]


def test_p1_semantic_text_hard_becomes_soft_for_ranked_answers() -> None:
    plan = _plan((A, HARD, "disease"), (S, HARD, "disease"), (S, SOFT, "disease"))
    out, notes = normalize_plan_modes(plan, output_mode=RANKED, schema_registry=_stark(),
                                      semantic_soft=True, attr_schema_check=False)
    assert _shape(out) == [(A, HARD), (S, SOFT), (S, SOFT)]
    assert [c.description for c in out.clauses] == [c.description for c in plan.clauses]
    assert notes == ["PLAN_NORMALIZED: c2 SEMANTIC_TEXT HARD->SOFT"]


def test_p2_attribute_predicate_without_a_filterable_property_becomes_semantic_soft() -> None:
    plan = _plan((A, HARD, "drug"), (ATTR, HARD, "drug"), (ATTR, HARD, "treatment"))
    out, notes = normalize_plan_modes(plan, output_mode=RANKED, schema_registry=_stark(),
                                      semantic_soft=False, attr_schema_check=True)
    assert _shape(out) == [(A, HARD), (S, SOFT), (S, SOFT)]
    # a role that is no label falls back to the whole graph, which has no filterable property
    assert notes == [
        "PLAN_NORMALIZED: c2 ATTRIBUTE_PREDICATE->SEMANTIC_TEXT SOFT "
        "(no filterable property on drug)",
        "PLAN_NORMALIZED: c3 ATTRIBUTE_PREDICATE->SEMANTIC_TEXT SOFT "
        "(no filterable property on any label)",
    ]


def test_p2_label_names_are_matched_like_stark_type_names() -> None:
    plan = _plan((ATTR, HARD, "Gene/Protein"))
    out, _ = normalize_plan_modes(plan, output_mode=RANKED, schema_registry=_stark(),
                                  semantic_soft=False, attr_schema_check=True)
    assert _shape(out) == [(S, SOFT)]


def test_p2_keeps_attribute_predicates_the_schema_can_check() -> None:
    plan = _plan((ATTR, HARD, "player"), (ATTR, HARD, "athlete"))
    out, notes = normalize_plan_modes(plan, output_mode=RANKED, schema_registry=_typed(),
                                      semantic_soft=False, attr_schema_check=True)
    # Player has height_cm; an unknown role in a graph with attributes is left to the agent
    assert out == plan and notes == []


def test_p2_a_label_without_attributes_in_a_typed_graph_is_downgraded() -> None:
    plan = _plan((ATTR, HARD, "Position"))
    out, _ = normalize_plan_modes(plan, output_mode=RANKED, schema_registry=_typed(),
                                  semantic_soft=False, attr_schema_check=True)
    assert _shape(out) == [(S, SOFT)]


def test_p2_without_a_property_catalog_changes_nothing() -> None:
    reg = SchemaSymbolRegistry(_stark().profile.model_copy(update={"node_properties": {}}))
    plan = _plan((ATTR, HARD, "drug"))
    out, notes = normalize_plan_modes(plan, output_mode=RANKED, schema_registry=reg,
                                      semantic_soft=False, attr_schema_check=True)
    assert out == plan and notes == []


def test_exact_table_plans_and_disabled_flags_are_left_alone() -> None:
    plan = _plan((S, HARD, "disease"), (ATTR, HARD, "drug"))
    for mode, p1, p2 in ((TABLE, True, True), (RANKED, False, False)):
        out, notes = normalize_plan_modes(plan, output_mode=mode, schema_registry=_stark(),
                                          semantic_soft=p1, attr_schema_check=p2)
        assert out == plan and notes == []


def test_flags_default_on() -> None:  # user OK 24/12
    for flag in ("plan_semantic_soft", "plan_attr_schema_check"):
        assert getattr(AgentBudgetConfig(), flag) is True
        assert PhaseAConfig.model_fields[flag].default is True
        assert getattr(legacy_budget(), flag) is False


_PLAN_JSON = json.dumps({"clauses": [
    {"clause_id": "c1", "type": "ANCHOR_ENTITY", "mode": "HARD",
     "target_role": "person", "description": "Person named Alice"},
    {"clause_id": "c2", "type": "STRUCTURAL_REL", "mode": "HARD",
     "target_role": "award", "description": "Award won by a project Alice leads"},
    {"clause_id": "c3", "type": "SEMANTIC_TEXT", "mode": "HARD",
     "target_role": "award", "description": "A prestigious award"},
]})


def _run(**flags: bool) -> object:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    orch = WitnessAgentOrchestrator(
        llm_adapter=_RecordingAdapter(
            DeterministicMockLLMAdapter(script=[_PLAN_JSON, *_HAPPY_TOOL_SCRIPT], model_id="m")
        ),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, clause_planning="llm", **flags),
    )
    return orch.run(_REQ_PLAN)


def test_orchestrator_applies_p1_to_the_llm_plan_and_notes_it() -> None:
    on = _run(plan_semantic_soft=True)
    assert on.trace.initial_plan.clauses[2].mode == ClauseMode.SOFT  # type: ignore[attr-defined]
    assert "PLAN_NORMALIZED: c3 SEMANTIC_TEXT HARD->SOFT" in on.trace.error_diagnostics  # type: ignore[attr-defined]
    off = _run()
    assert off.trace.initial_plan.clauses[2].mode == ClauseMode.HARD  # type: ignore[attr-defined]
    assert not any("PLAN_NORMALIZED" in d for d in off.trace.error_diagnostics)  # type: ignore[attr-defined]


def test_every_shared_flag_reaches_the_agent_budget() -> None:
    """run_phase_a passes each PhaseAConfig field the agent budget also has (incl. P1/P2)."""
    import inspect

    from witness_rag.runtime import experiment

    src = inspect.getsource(experiment.run_phase_a)
    shared = set(AgentBudgetConfig.model_fields) & set(PhaseAConfig.model_fields)
    assert {"plan_semantic_soft", "plan_attr_schema_check"} <= shared
    missing = sorted(n for n in shared if f"{n}=cfg.{n}" not in src)
    assert missing == []
