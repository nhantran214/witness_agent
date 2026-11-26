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
