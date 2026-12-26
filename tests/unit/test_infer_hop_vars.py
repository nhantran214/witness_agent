"""Hops without `src_var` / `rel_var` / `dst_var` (docs/round11_notes.md §4).

gpt-oss-20b often leaves the variable names out. They are filled only when the graph schema allows
exactly one reading: `chain` when every hop starts where the previous one ended, `schema` also when
a hop can only start at an earlier node (a star around the root).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from tests.fixtures.budgets import legacy_budget
from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.contracts.clauses import RelationTripleProfile, SchemaProfile
from witness_rag.llm.hop_vars import fill_hop_vars
from witness_rag.llm.parser import ToolCallParseError, ToolCallParser
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.registry import OperatorRegistry
from witness_rag.runtime.experiment import PhaseAConfig

_TRIPLES = (("Player", "playsFor", "Club"), ("Club", "partOfLeague", "League"),
            ("Club", "hasHomeVenue", "Venue"), ("Person", "knows", "Person"))
_LABELS = ("Player", "Club", "League", "Venue", "Person")


def _registry() -> SchemaSymbolRegistry:
    return SchemaSymbolRegistry(SchemaProfile(
        node_labels=_LABELS,
        relation_profiles=tuple(
            RelationTripleProfile(src_label=s, rel_type=r, dst_label=d, edge_count=10,
                                  reciprocity=0.0, median_out_deg=1.0, p99_out_deg=2.0)
            for s, r, d in _TRIPLES),
        label_mapping={x: x for x in _LABELS},
        rel_mapping={r: r for _, r, _ in _TRIPLES},
    ))


def _hop(rel: str, label: str | None, **kw: Any) -> dict[str, Any]:
    return {"rel_type": rel, **({"dst_label": label} if label else {}), **kw}


def _plan(root: str, *hops: dict[str, Any], **kw: Any) -> dict[str, Any]:
    return {"root_label": root, "hops": list(hops), **kw}


def _fill(plan: dict[str, Any], mode: str = "chain") -> list[tuple[Any, Any, Any]]:
    out, _ = fill_hop_vars(plan, _registry(), mode=mode)
    return [(h.get("src_var"), h.get("rel_var"), h.get("dst_var")) for h in out["hops"]]


_NOTHING = (None, None, None)
_CHAIN = _plan("Player", _hop("playsFor", "Club"), _hop("partOfLeague", "League"))
_STAR = _plan("Club", _hop("playsFor", "Player"), _hop("partOfLeague", "League"))


def test_one_hop_starts_at_the_root() -> None:
    assert _fill(_plan("Player", _hop("playsFor", "Club"))) == [("n0", "r1", "n1")]
    assert _fill(_plan("Player", _hop("playsFor", "Club"), root_var="p")) == [("p", "r1", "n1")]


def test_a_chain_the_schema_confirms() -> None:
    assert _fill(_CHAIN) == [("n0", "r1", "n1"), ("n1", "r2", "n2")]


def test_a_star_is_never_read_as_a_chain() -> None:
    # (Player)-[partOfLeague]-(League) does not exist: hop 2 starts at the Club.
    assert _fill(_STAR) == [_NOTHING, _NOTHING]
    assert _fill(_STAR, "schema") == [("n0", "r1", "n1"), ("n0", "r2", "n2")]


@pytest.mark.parametrize("mode", ["chain", "schema"])
def test_two_possible_starts_are_rejected(mode: str) -> None:
    plan = _plan("Person", _hop("knows", "Person"), _hop("knows", "Person"))
    assert _fill(plan, mode) == [_NOTHING, _NOTHING]


@pytest.mark.parametrize("mode", ["chain", "schema"])
def test_no_possible_start_or_unknown_names_are_rejected(mode: str) -> None:
    for second in (_hop("knows", "Person"), _hop("noSuchRel", "League"),
                   _hop("partOfLeague", "NoSuchLabel")):
        assert _fill(_plan("Player", _hop("playsFor", "Club"), second), mode) == [_NOTHING] * 2


def test_direction_does_not_decide_the_start() -> None:
    """Models get the direction wrong and ast_repair fixes it later."""
    plan = _plan("Player", _hop("playsFor", "Club", direction="IN"),
                 _hop("partOfLeague", "League", direction="IN"))
    assert _fill(plan) == [("n0", "r1", "n1"), ("n1", "r2", "n2")]


def test_a_missing_label_is_read_from_the_schema() -> None:
    plan = _plan("Player", _hop("playsFor", None), _hop("partOfLeague", "League"))
    assert _fill(plan) == [("n0", "r1", "n1"), ("n1", "r2", "n2")]


def test_written_names_are_kept() -> None:
    plan = _plan("Player", _hop("playsFor", "Club", src_var="n0", dst_var="c"),
                 _hop("partOfLeague", "League", src_var="c", dst_var="l"), root_var="n0",
                 return_fields=["l.name"])
    assert _fill(plan) == [("n0", "r1", "c"), ("c", "r2", "l")]


def test_a_single_unbound_name_is_the_single_hop_end() -> None:
    plan = _plan("Club", _hop("playsFor", "Player"), root_var="c", target_var="p",
                 agg_var="p", agg_fn="COUNT", return_fields=["count"])
    assert _fill(plan) == [("c", "r1", "p")]


@pytest.mark.parametrize("refs", [
    {"return_fields": ["league.name"]},
    {"group_by": ["c.name"]},
    {"agg_var": "x"},
    {"sort_by": "c.name"},
    {"absence_constraints": [{"src_var": "x", "forbidden_rel": "hasHomeVenue"}]},
    {"return_fields": ["n3.name"]},
])
def test_an_unbound_name_on_a_longer_path_is_not_guessed(refs: dict[str, Any]) -> None:
    assert _fill({**_CHAIN, **refs}) == [_NOTHING, _NOTHING]


def test_positional_names_and_plain_aliases_are_fine() -> None:
    plan = {**_CHAIN, "return_fields": ["n2.name", "total"], "agg_var": "n1", "sort_by": "total",
            "target_var": "n2", "group_by": ["r1.start_year"]}
    assert _fill(plan) == [("n0", "r1", "n1"), ("n1", "r2", "n2")]


def test_a_generated_name_never_collides() -> None:
    assert _fill({**_CHAIN, "root_var": "n1"}) == [_NOTHING, _NOTHING]


def test_match_any_is_a_star() -> None:
    plan = {**_STAR, "match_any": True}
    assert _fill(plan) == [_NOTHING, _NOTHING]
    assert _fill(plan, "schema") == [("n0", "r1", "n1"), ("n0", "r2", "n2")]


@pytest.mark.parametrize("plan", [
    {}, {"root_label": "Club"}, {"root_label": "Club", "hops": "x"},
    {"root_label": "Club", "hops": [1]}, {"hops": [{"rel_type": "playsFor"}]},
    {"root_label": 3, "hops": [{"rel_type": "playsFor"}]},
    {"root_label": "Club", "hops": [{"dst_label": "Player"}]},
    {"root_label": "Club", "hops": [{"rel_type": ["playsFor"], "dst_label": {}}]},
    {"root_label": "Club", "root_var": 7, "hops": [{"rel_type": "playsFor"}]},
])
def test_malformed_plans_are_left_alone(plan: dict[str, Any]) -> None:
    before = copy.deepcopy(plan)
    assert fill_hop_vars(plan, _registry(), mode="schema") == (before, 0)


def _parser(mode: str) -> ToolCallParser:
    return ToolCallParser(OperatorRegistry(), endpoint_aliases=True, infer_hop_vars=mode,
                          schema_registry=_registry())


@pytest.mark.parametrize("nested", [None, "plan_spec"])
def test_parser_fills_after_renaming(nested: str | None) -> None:
    plan = _plan("Player", _hop("playsFor", None, target_label="Club"),
                 _hop("partOfLeague", None, target_label="League"))
    call = {"name": "AGGREGATE_PROJECT", "arguments": {nested: plan} if nested else plan}
    before = copy.deepcopy(call)
    parsed = _parser("chain").parse_tool_call(call)
    args = parsed.arguments[nested] if nested else parsed.arguments
    raw = parsed.raw_arguments[nested] if nested else parsed.raw_arguments
    assert [h["src_var"] for h in args["hops"]] == ["n0", "n1"]
    assert [h["dst_var"] for h in raw["hops"]] == ["n1", "n2"]  # shown to the model in history
    assert parsed.hop_vars_filled == 6
    assert call == before
    with pytest.raises(ToolCallParseError, match="src_var"):
        _parser("off").parse_tool_call(call)


def test_complete_calls_are_untouched_and_the_flag_is_off_by_default() -> None:
    plan = _plan("Player", _hop("playsFor", "Club", src_var="a", rel_var="b", dst_var="c"),
                 root_var="a")
    call = {"name": "AGGREGATE_PROJECT", "arguments": plan}
    assert _parser("schema").parse_tool_call(call) == _parser("off").parse_tool_call(call)
    assert AgentBudgetConfig().infer_hop_vars == "off" == legacy_budget().infer_hop_vars
    assert PhaseAConfig.model_fields["infer_hop_vars"].default == "off"


def test_the_agent_gives_its_parser_the_flag_and_the_schema() -> None:
    from tests.unit.test_latency_group4 import _HAPPY_TOOL_SCRIPT, _answer, _run

    off, _ = _run(_HAPPY_TOOL_SCRIPT)
    on, _ = _run(_HAPPY_TOOL_SCRIPT, infer_hop_vars="schema")
    assert _answer(on) == _answer(off)
