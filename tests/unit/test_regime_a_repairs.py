"""Deterministic Regime A (AGGREGATE_PROJECT) repairs observed in Phase-A CypherBench traces.

Each test mirrors one live Qwen3-14B failure on the terrorist_attack dev graph, replayed on the
diamond micro-fixture (Alice -LEADS-> BridgeAlpha/BridgeBeta/NoiseProj <-LEADS- NoiseOne;
BridgeAlpha/BridgeBeta -WON-> TargetPrize; Alice -ACTED_IN-> Starlight/Echoes).
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.test_agent_orchestrator import _make_diamond_components, _run_aggregate
from witness_rag.agent.clause_planner import is_output_only_clause
from witness_rag.compiler.ast_compiler import AggregatePlanSpec, PropertyFilter, TraversalHopSpec
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    EntityRef,
    OutputMode,
)


def _hop(src: str, rel: str, dst: str, rel_type: str, dst_label: str, **kw: Any) -> dict[str, Any]:
    return {"src_var": src, "rel_var": rel, "dst_var": dst, "rel_type": rel_type,
            "dst_label": dst_label, "direction": kw.pop("direction", "OUT"), **kw}


def _eq(value: str, prop: str = "name") -> list[dict[str, Any]]:
    return [{"prop": prop, "op": "=", "value": value}]


# --- 1. Hallucinated entity refs -------------------------------------------------------------

def test_hallucinated_root_entity_ref_becomes_a_name_filter() -> None:
    """Live: `root_entity_ref={'domain_id': 'name', 'canonical_name': 'Gilberto Cavallini'}`
    compiled to `n0.eid = 'name'` and silently returned 0 rows."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "root_entity_ref": {"label": "Person", "domain_id": "name", "element_id": "name",
                            "canonical_name": "Alice"},
        "hops": [_hop("p", "r", "proj", "LEADS", "Project")],
        "target_var": "proj", "return_fields": ["proj.name"],
    })
    assert res.ok
    assert sorted(r["proj_name"] for r in res.raw_rows) == ["BridgeAlpha", "BridgeBeta",
                                                            "NoiseProj"]
    assert any("ENTITY_REF_REPAIR" in n for n in res.extra_notes)


def test_hallucinated_hop_entity_ref_becomes_a_name_filter() -> None:
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [_hop("p", "r", "proj", "LEADS", "Project",
                      dst_entity_ref={"label": "Project", "domain_id": "12345",
                                      "element_id": "12345", "canonical_name": "NoiseProj"})],
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]


def test_real_entity_ref_is_kept() -> None:
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "root_entity_ref": {"label": "Person", "domain_id": "a1", "canonical_name": "Alice"},
        "hops": [_hop("p", "r", "proj", "LEADS", "Project")],
        "target_var": "proj", "return_fields": ["proj.name"],
    })
    assert res.ok and res.total_matched == 3
    assert not any("ENTITY_REF_REPAIR" in n for n in res.extra_notes)


# --- 2. Source handles that are not pools ---------------------------------------------------

@pytest.mark.parametrize("handle", ["s_0", "s_1", "p1"])
def test_aggregate_ignores_source_handle_that_is_not_an_existing_pool(handle: str) -> None:
    """Live: after a rejection the model re-ran the same AST with source_handle='s_1' (its own
    table) or 's_0' and burned every remaining step on UNKNOWN_HANDLE."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "root_filters": _eq("Alice"),
        "source_handle": handle,
        "hops": [_hop("p", "r", "proj", "LEADS", "Project")],
        "target_var": "proj", "return_fields": ["proj.name"],
    })
    assert res.ok and res.total_matched == 3
    assert any(handle in n and "ignored" in n for n in res.extra_notes)


# --- 3. Conflicting equalities on one variable mean either/or --------------------------------

def test_conflicting_equalities_on_one_variable_become_in() -> None:
    """`name = A AND name = B` can never match one node; the only satisfiable reading is IN."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [_hop("p", "r", "proj", "LEADS", "Project",
                      dst_filters=[*_eq("BridgeAlpha"), *_eq("NoiseProj")])],
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]
    assert any("FILTER_REPAIR" in n and "IN" in n for n in res.extra_notes)


# --- 4. Aggregation target / degenerate grouping ----------------------------------------------

def test_unbound_agg_var_aggregates_over_an_ungrouped_variable() -> None:
    """Live: `group_by=['n1.name'], agg_var='weapon_count'` fell back to the grouped n1, so
    every count was 1 instead of the number of related n2 nodes."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "root_filters": _eq("Alice"),
        "hops": [_hop("p", "r", "proj", "LEADS", "Project")],
        "target_var": "p", "group_by": ["p.name"],
        "agg_fn": "COUNT", "agg_var": "project_count", "agg_prop": "name",
    })
    assert res.ok
    assert res.raw_rows[0]["agg_value"] == 3


def test_aggregating_a_variable_grouped_by_its_own_identity_is_its_property() -> None:
    """Live: `group_by=['n2.name'], agg_fn=MIN(n2.number_of_deaths)` returns each row's own
    value. The compiler flags it; the executor returns that per-row value (an error message
    was recovered from in 1 of 11 live trajectories)."""
    from witness_rag.neo4j.schema_registry import SchemaRepairError

    spec = {
        "root_var": "p", "root_label": "Person", "root_filters": _eq("Alice"),
        "hops": [_hop("p", "r", "m", "ACTED_IN", "Movie")],
        "target_var": "m", "group_by": ["m.name"],
        "agg_fn": "MIN", "agg_var": "m", "agg_prop": "year",
    }
    _, executor, _, _ = _make_diamond_components()
    with pytest.raises(SchemaRepairError) as exc:
        executor.compiler.compile_aggregate_project(AggregatePlanSpec(**spec))
    assert exc.value.error_code == "DEGENERATE_AGGREGATION"
    res = _run_aggregate(spec)
    assert res.ok
    assert sorted(r["m_year"] for r in res.raw_rows) == [2022, 2024]
    assert any("AST_REPAIR" in n for n in res.extra_notes)


def test_count_of_identity_property_counts_nodes() -> None:
    """Live: COUNT_DISTINCT(weapon.name) = 43 while there are 44 weapons (two share a name)."""
    _, executor, _, _ = _make_diamond_components()
    compiled = executor.compiler.compile_aggregate_project(AggregatePlanSpec(
        root_var="p", root_label="Person", target_var="p",
        agg_fn="COUNT_DISTINCT", agg_prop="name",
    ))
    assert "count(DISTINCT p)" in compiled.cypher


# --- 5. Relationship uniqueness across mandatory hops -----------------------------------------

def test_same_as_pattern_excludes_the_anchor_through_relationship_uniqueness() -> None:
    """Gold Cypher writes 'people who lead the same project as X' as ONE MATCH pattern, so the
    two LEADS edges must differ and X itself is not an answer."""
    res = _run_aggregate({
        "root_var": "x", "root_label": "Person", "root_filters": _eq("NoiseOne"),
        "hops": [_hop("x", "r0", "proj", "LEADS", "Project"),
                 _hop("proj", "r1", "other", "LEADS", "Person", direction="IN")],
        "target_var": "other", "return_fields": ["other.name"],
    })
    assert res.ok
    assert [r["other_name"] for r in res.raw_rows] == ["Alice"]


def test_counted_hop_keeps_its_own_match_clause() -> None:
    """'count of projects each person leads' must count every LEADS edge, including the one
    used to select the person (gold uses a separate OPTIONAL MATCH)."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [_hop("p", "r0", "a", "LEADS", "Project", dst_filters=_eq("NoiseProj")),
                 _hop("p", "r1", "proj", "LEADS", "Project")],
        "target_var": "p", "group_by": ["p.name"],
        "agg_fn": "COUNT", "agg_var": "proj",
    })
    assert res.ok
    assert {r["p_name"]: r["agg_value"] for r in res.raw_rows} == {"Alice": 3, "NoiseOne": 1}


# --- 6. match_any: either/or over different relations ---------------------------------------

def test_match_any_unions_hops_from_the_root() -> None:
    """'people who either acted in Echoes or lead NoiseProj' (gold uses CALL { ... UNION ... })."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "match_any": True,
        "hops": [_hop("p", "r0", "m", "ACTED_IN", "Movie", dst_filters=_eq("Echoes")),
                 _hop("p", "r1", "proj", "LEADS", "Project", dst_filters=_eq("NoiseProj"))],
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]


def test_match_any_rejects_projection_from_a_hop_variable() -> None:
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "match_any": True,
        "hops": [_hop("p", "r0", "m", "ACTED_IN", "Movie", dst_filters=_eq("Echoes")),
                 _hop("p", "r1", "proj", "LEADS", "Project", dst_filters=_eq("NoiseProj"))],
        "target_var": "p", "return_fields": ["m.name"],
    })
    assert not res.ok


# --- 7. Verifier: equality filters bind pinned entities; output-only aggregation clauses ------

def test_pinned_entity_is_covered_by_an_equivalent_name_filter() -> None:
    """Live: after ANCHOR_SEARCH pinned 'St. Sebastian's Church', a correct AST that filtered
    `name = 'St. Sebastian's Church'` was rejected as having dropped the clause."""
    _, executor, verifier, _ = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    compiled = executor.compiler.compile_aggregate_project(AggregatePlanSpec(
        root_var="p", root_label="Person",
        hops=(TraversalHopSpec(src_var="p", rel_var="r", dst_var="proj", rel_type="LEADS",
                               dst_label="Project",
                               dst_filters=(PropertyFilter(prop="name", value="NoiseProj"),)),),
        target_var="p", return_fields=("p.name",),
    ))
    pinned = EntityRef(label="Project", domain_id="Project#n3", canonical_name="NoiseProj")
    plan = ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="Project", description="NoiseProj", pinned_entities=(pinned,)),
    ))
    missing, _ = verifier._check_clause_to_ast_coverage(plan, compiled)
    assert missing == ()

    other = EntityRef(label="Project", domain_id="Project#b1", canonical_name="BridgeAlpha")
    plan_other = ClausePlan(clauses=(plan.clauses[0].model_copy(
        update={"pinned_entities": (other,)}),))
    missing_other, _ = verifier._check_clause_to_ast_coverage(plan_other, compiled)
    assert missing_other == ("c1",)


@pytest.mark.parametrize("description", [
    "Names and death tolls of terrorist attacks that used both a machine gun and a grenade "
    "launcher.",
    "The names and locations of the attacks.",
    # Projections are DISTINCT already; 'unique' asks for no aggregation.
    "Unique genders of the terrorists.",
])
def test_aggregation_clause_without_aggregation_semantics_is_output_only(description: str) -> None:
    assert is_output_only_clause(ClauseType.AGGREGATION_ORDER, description)


@pytest.mark.parametrize("description", [
    "The attack resulted in the fewest injuries.",
    "Sort the attacks by number of injuries.",
    "The number of targets for each attack.",
    "Find the oldest terrorist.",
])
def test_real_aggregation_clauses_are_kept(description: str) -> None:
    assert not is_output_only_clause(ClauseType.AGGREGATION_ORDER, description)


# --- 8. Reverse AST -> question guard: unrequested aggregation ------------------------------

def _verify_count_table(question: str) -> str | None:
    from witness_rag.contracts.clauses import QueryRequest
    from witness_rag.memory.workspace import Workspace
    from witness_rag.operators.executor import WitnessSubmissionPayload

    _, executor, verifier, snapshot = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    plan = ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
               target_role="Project", description="Projects led by Alice"),
    ))
    res = executor.execute(
        "AGGREGATE_PROJECT",
        {"root_var": "p", "root_label": "Person", "root_filters": _eq("Alice"),
         "hops": [_hop("p", "r", "proj", "LEADS", "Project")], "target_var": "proj",
         "group_by": ["proj.status"], "agg_fn": "COUNT", "agg_var": "proj",
         "clause_ids": ["c1"]},
        Workspace(db_snapshot_id=snapshot), clause_plan=plan,
    )
    assert res.ok, res.error_message
    feedback = verifier.verify(
        request=QueryRequest(query_id="q", query=question, output_mode=OutputMode.EXACT_TABLE),
        clause_plan=plan,
        workspace=res.workspace,
        submission=WitnessSubmissionPayload(target_handle=res.output_handle),
        compiled_query=res.compiled_query,
        phase1_rows=res.raw_rows,
    )
    return feedback.reason_code


def test_aggregate_the_question_never_asks_for_is_rejected() -> None:
    """Live: 'What are the unique genders of terrorists ...' answered with gender + COUNT."""
    assert _verify_count_table("What are the statuses of projects Alice leads?") == (
        "UNREQUESTED_AGGREGATION"
    )


def test_requested_aggregate_passes_the_guard() -> None:
    assert _verify_count_table("How many projects does Alice lead per status?") != (
        "UNREQUESTED_AGGREGATION"
    )


def test_exact_duplicate_hop_is_merged_instead_of_requiring_a_second_edge() -> None:
    """Live: the model wrote `n1 -employs-> Weapon{name:'car bomb'}` twice (n2 and n3). In one
    MATCH clause the copies would need two distinct edges; they mean the same constraint."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "root_filters": _eq("NoiseOne"),
        "hops": [_hop("p", "r0", "a", "LEADS", "Project", dst_filters=_eq("NoiseProj")),
                 _hop("p", "r1", "b", "LEADS", "Project", dst_filters=_eq("NoiseProj"))],
        "target_var": "b", "return_fields": ["p.name", "b.name"],
    })
    assert res.ok
    assert [(r["p_name"], r["a_name"]) for r in res.raw_rows] == [("NoiseOne", "NoiseProj")]
    assert any("duplicate" in n for n in res.extra_notes)
