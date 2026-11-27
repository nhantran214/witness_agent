"""Schema-driven AST repairs (see `operators/ast_repair.py`), replayed on the diamond fixture.

Each case mirrors an iter10 AGGREGATE_PROJECT that failed with UNKNOWN_REL_TYPE,
UNKNOWN_LABEL, UNKNOWN_NODE_PROPERTY or DEGENERATE_AGGREGATION and was never recovered.
"""

from __future__ import annotations

from typing import Any

from tests.unit.test_agent_orchestrator import _run_aggregate


def _hop(src: str, dst: str, rel: str, label: str, **kw: Any) -> dict[str, Any]:
    return {"src_var": src, "rel_var": f"r_{dst}", "dst_var": dst, "rel_type": rel,
            "direction": kw.pop("direction", "OUT"), "dst_label": label, **kw}


def _eq(prop: str, value: Any) -> list[dict[str, Any]]:
    return [{"prop": prop, "op": "=", "value": value}]


def _repaired(res: Any) -> bool:
    return any("AST_REPAIR" in n for n in res.extra_notes)


def test_hop_named_after_a_property_reads_the_property() -> None:
    """Live: `(attack)-[:number_of_injuries]->(injuries)` returning injuries.number_of_injuries."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "root_filters": _eq("name", "Alice"),
        "hops": [_hop("p", "x", "role", "Role")],
        "target_var": "p", "return_fields": ["p.name", "x.role"],
    })
    assert res.ok, res.error_message
    assert res.raw_rows == ({"p_name": "Alice", "p_role": "Director"},)
    assert _repaired(res)


def test_attribute_hop_to_the_same_label_moves_its_filters_to_the_source() -> None:
    """Live: `(attack)-[:has]->(death_toll:TerroristAttack)` with a garbage filter."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [_hop("p", "d", "has", "Person", dst_filters=_eq("role", "Director")),
                 _hop("p", "proj", "LEADS", "Project")],
        "target_var": "p", "return_fields": ["p.name", "d.role"],
    })
    assert res.ok, res.error_message
    assert {r["p_name"] for r in res.raw_rows} == {"Alice"}


def test_filter_on_a_relationship_becomes_a_hop() -> None:
    """Live: root_filters [{'prop': 'occursIn', 'value': 'Canada'}]."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "root_filters": _eq("LEADS", "NoiseProj"),
        "target_var": "p", "return_fields": ["p.name"],
    })
    assert res.ok, res.error_message
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]
    assert _repaired(res)


def test_qualified_agg_prop_names_the_counted_variable() -> None:
    """Live: agg_var='weapon_count', agg_prop='n1.name', group_by=['n2.name']."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [_hop("p", "proj", "LEADS", "Project")],
        "group_by": ["p.name"], "agg_fn": "COUNT", "agg_var": "cnt", "agg_prop": "proj.name",
        "target_var": "p", "return_fields": ["p.name", "agg_value"],
    })
    assert res.ok, res.error_message
    assert {r["p_name"]: r["agg_value"] for r in res.raw_rows} == {"Alice": 3, "NoiseOne": 1}


def test_count_of_a_relationship_per_group_counts_an_optional_hop() -> None:
    """Live: 'how many terrorists were involved in each' -> COUNT agg_prop='perpetratedBy'
    grouped by attack.name; gold uses OPTIONAL MATCH, so zero counts stay."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "group_by": ["p.name"], "agg_fn": "COUNT", "agg_var": "n", "agg_prop": "LEADS",
        "target_var": "p", "return_fields": ["p.name", "agg_value"],
    })
    assert res.ok, res.error_message
    counts = {r["p_name"]: r["agg_value"] for r in res.raw_rows}
    assert counts["Alice"] == 3 and counts["NoiseOne"] == 1
    assert counts.get("NoiseTwo") == 0
    assert _repaired(res)


def test_count_of_an_anchored_endpoint_counts_an_unfiltered_twin_hop() -> None:
    """Live: 'attacks that used a shotgun, with the count of different weapons in each'."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person",
        "hops": [_hop("p", "proj", "LEADS", "Project", dst_filters=_eq("name", "NoiseProj"))],
        "group_by": ["p.name"], "agg_fn": "COUNT", "agg_var": "proj",
        "target_var": "p", "return_fields": ["p.name", "agg_value"],
    })
    assert res.ok, res.error_message
    assert {r["p_name"]: r["agg_value"] for r in res.raw_rows} == {"Alice": 3, "NoiseOne": 1}


def test_min_of_own_property_per_node_is_the_property_sorted() -> None:
    """Live: 'the attack ... with the fewest injuries' -> MIN(n0.injuries) group_by n0.name."""
    res = _run_aggregate({
        "root_var": "m", "root_label": "Movie",
        "group_by": ["m.name"], "agg_fn": "MIN", "agg_var": "m", "agg_prop": "year",
        "sort_by": "agg_value", "limit": 1,
        "target_var": "m", "return_fields": ["m.name", "agg_value"],
    })
    assert res.ok, res.error_message
    assert res.raw_rows == ({"m_name": "Echoes", "m_year": 2022},)


def test_count_of_a_named_entity_property_reads_the_property() -> None:
    """Live: 'How many people died in the 2011 Al Hillah bombing?' -> COUNT(number_of_deaths)
    over the one named attack (always 1); the asked value is the property itself."""
    res = _run_aggregate({
        "root_var": "m", "root_label": "Movie", "root_filters": _eq("name", "Starlight"),
        "agg_fn": "COUNT", "agg_var": "cnt", "agg_prop": "year",
        "target_var": "m", "return_fields": ["m.year"],
    })
    assert res.ok, res.error_message
    assert res.raw_rows == ({"m_year": 2024},)
    assert _repaired(res)


def test_count_through_a_shared_neighbour_excludes_the_anchor_itself() -> None:
    """Live: 'attacks that use the same weapons as the Bærum mosque shooting, and how many of
    those weapons' listed the Bærum shooting itself: the counted middle hop got its own
    MATCH, so the second hop could reuse the anchor's relationship."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Project", "root_filters": _eq("name", "BridgeAlpha"),
        "hops": [_hop("p", "a", "WON", "Award"),
                 _hop("a", "q", "WON", "Project", direction="IN")],
        "group_by": ["q.name"], "agg_fn": "COUNT", "agg_var": "shared",
        "target_var": "q", "return_fields": ["q.name", "agg_value"],
    })
    assert res.ok, res.error_message
    assert {r["q_name"]: r["agg_value"] for r in res.raw_rows} == {"BridgeBeta": 1}


def test_unbound_count_per_group_never_counts_the_named_anchor() -> None:
    """Live: 'attacks that used an automatic firearm, with the count of different weapons
    in each' -> agg_var unbound, target_var = the anchored weapon -> 1 per attack."""
    res = _run_aggregate({
        "root_var": "j", "root_label": "Project", "root_filters": _eq("name", "NoiseProj"),
        "hops": [_hop("j", "p", "LEADS", "Person", direction="IN"),
                 _hop("p", "k", "LEADS", "Project")],
        "group_by": ["p.name"], "agg_fn": "COUNT_DISTINCT", "agg_var": "count",
        "agg_prop": "name", "target_var": "j", "return_fields": ["p.name", "agg_value"],
    })
    assert res.ok, res.error_message
    assert {r["p_name"]: r["agg_value"] for r in res.raw_rows} == {"Alice": 3, "NoiseOne": 1}


def _run_with_question(question: str, args: dict[str, Any]) -> Any:
    from tests.unit.test_agent_orchestrator import (
        _make_diamond_components,
        _make_two_clause_plan,
    )
    from witness_rag.contracts.clauses import OperatorName, OutputMode
    from witness_rag.memory.workspace import Workspace

    _, executor, _, snapshot_id = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    executor.output_mode = OutputMode.EXACT_TABLE
    executor.question = question
    return executor.execute(
        OperatorName.AGGREGATE_PROJECT, args, Workspace(db_snapshot_id=snapshot_id),
        clause_plan=_make_two_clause_plan(), max_steps=10,
    )


_EITHER_OR_SPEC: dict[str, Any] = {
    "root_var": "p", "root_label": "Person",
    "hops": [_hop("p", "j", "LEADS", "Project", dst_filters=_eq("name", "NoiseProj")),
             _hop("p", "m", "ACTED_IN", "Movie", dst_filters=_eq("name", "Echoes"))],
    "target_var": "p", "return_fields": ["p.name"],
}


def test_either_or_over_two_relations_matches_any_branch() -> None:
    """Live: 'attacks that either took place in France or were carried out by X' was
    written as two filtered hops (AND) and returned one attack."""
    res = _run_with_question(
        "Which people either lead NoiseProj or acted in Echoes?", _EITHER_OR_SPEC
    )
    assert res.ok, res.error_message
    assert sorted(r["p_name"] for r in res.raw_rows) == ["Alice", "NoiseOne"]
    assert _repaired(res)


def test_and_over_two_relations_stays_a_conjunction() -> None:
    res = _run_with_question("Which people lead NoiseProj and acted in Echoes?",
                             _EITHER_OR_SPEC)
    assert res.ok, res.error_message
    assert [r["p_name"] for r in res.raw_rows] == ["Alice"]
