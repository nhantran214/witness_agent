"""Per-group COUNT repairs from the CypherBench dev failure analysis (docs/cb_failure_analysis.md).

Live shape: 'names of the attacks in Germany and how many terrorists were involved in each'.
Gold: MATCH (n)-[:occursIn]->(:Country {name:'Germany'}) OPTIONAL MATCH (n)-[:perpetratedBy]->(m)
WITH n, count(DISTINCT m) RETURN n.name, num. Here: projects Alice leads, and how many awards
each won (BridgeAlpha 1, BridgeBeta 1, NoiseProj 0).
"""

from __future__ import annotations

from typing import Any

from tests.unit.test_agent_orchestrator import _run_aggregate


def _hop(src: str, dst: str, rel: str, label: str, **kw: Any) -> dict[str, Any]:
    return {"src_var": src, "rel_var": f"r_{dst}", "dst_var": dst, "rel_type": rel,
            "direction": kw.pop("direction", "OUT"), "dst_label": label, **kw}


_ALICE = [{"prop": "name", "op": "=", "value": "Alice"}]
_EXPECTED = {"BridgeAlpha": 1, "BridgeBeta": 1, "NoiseProj": 0}


def _projects_of_alice(**over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "root_var": "j", "root_label": "Project",
        "hops": [_hop("j", "p", "LEADS", "Person", direction="IN", dst_filters=_ALICE),
                 _hop("j", "a", "WON", "Award")],
        "group_by": ["j.name"], "agg_fn": "COUNT", "agg_var": "a",
        "target_var": "j", "return_fields": ["j.name", "agg_value"],
    }
    args.update(over)
    return args


def _counts(res: Any) -> dict[str, int]:
    assert res.ok, res.error_message
    return {r["j_name"]: r["agg_value"] for r in res.raw_rows}


def test_counted_leaf_per_group_keeps_zero_counts() -> None:
    res = _run_aggregate(_projects_of_alice())
    assert _counts(res) == _EXPECTED
    assert "OPTIONAL MATCH" in res.compiled_psjs_cypher


def test_filtered_counted_leaf_stays_mandatory() -> None:
    """A counted neighbour with its own filter is a constraint, not an optional count."""
    hops = [_hop("j", "p", "LEADS", "Person", direction="IN", dst_filters=_ALICE),
            _hop("j", "a", "WON", "Award",
                 dst_filters=[{"prop": "tier", "op": "=", "value": "Gold"}])]
    res = _run_aggregate(_projects_of_alice(hops=hops))
    assert _counts(res) == {"BridgeAlpha": 1, "BridgeBeta": 1}


def test_agg_prop_naming_a_variable_counts_that_variable() -> None:
    """Live: agg_var='terrorist_count' (alias), agg_prop='n2' -> counted Country instead."""
    res = _run_aggregate(_projects_of_alice(agg_var="award_count", agg_prop="a"))
    assert _counts(res) == _EXPECTED
    assert any("is a variable" in n for n in res.extra_notes)


def test_alias_names_the_counted_label_when_the_hop_is_missing() -> None:
    """Live: the Terrorist hop omitted, agg_var='count_terrorists', agg_prop='name'."""
    res = _run_aggregate(_projects_of_alice(
        hops=[_hop("j", "p", "LEADS", "Person", direction="IN", dst_filters=_ALICE)],
        agg_var="award_count", agg_prop="name",
    ))
    assert _counts(res) == _EXPECTED
    assert any("alias names Award" in n for n in res.extra_notes)


def test_returned_field_without_group_by_is_an_implicit_group_key() -> None:
    """Live: return_fields ['n0.name', 'attack_count'], group_by [] -> one total."""
    res = _run_aggregate(_projects_of_alice(group_by=[]))
    assert _counts(res) == _EXPECTED
    assert any("implicit grouping" in n for n in res.extra_notes)


def test_named_entity_next_to_a_count_is_not_grouped() -> None:
    """'How many projects does Alice lead?' returning p.name keeps one total."""
    res = _run_aggregate({
        "root_var": "p", "root_label": "Person", "root_filters": _ALICE,
        "hops": [_hop("p", "j", "LEADS", "Project")],
        "agg_fn": "COUNT", "agg_var": "j", "target_var": "p",
        "return_fields": ["p.name", "agg_value"],
    })
    assert res.ok, res.error_message
    assert [r["agg_value"] for r in res.raw_rows] == [3]
    assert not any("implicit grouping" in n for n in res.extra_notes)
