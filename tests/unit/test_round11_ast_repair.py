"""Round 11 `ast_repair_v5`: date literals, names on the wrong node type, the other end of 'same'.

The shapes come from the CypherBench dev replays described in docs/round11_notes.md §6.
"""

from __future__ import annotations

from typing import Any

from tests.unit.test_agent_orchestrator import _make_diamond_components
from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import OutputMode, RelationTripleProfile, SchemaProfile
from witness_rag.memory.workspace import Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.ast_repair_v5 import date_literals, relocate_name_filter, twin_answer
from witness_rag.operators.registry import OperatorName


def _registry(*extra: tuple[str, str, str]) -> SchemaSymbolRegistry:
    triples = (
        ("Player", "playsFor", "Club"), ("Club", "partOfLeague", "League"),
        ("Club", "locatedIn", "Country"), *extra,
    )
    labels = ("Player", "Club", "League", "Country")
    return SchemaSymbolRegistry(SchemaProfile(
        node_labels=labels,
        relation_profiles=tuple(
            RelationTripleProfile(src_label=s, rel_type=r, dst_label=d, edge_count=10,
                                  reciprocity=0.0, median_out_deg=1.0, p99_out_deg=2.0)
            for s, r, d in triples
        ),
        label_mapping={x: x for x in labels},
        rel_mapping={r: r for _, r, _ in triples},
        node_properties={
            "Player": {"name": "STR", "date_of_birth": "DATE", "height_cm": "FLOAT"},
            "Club": {"name": "STR", "inception_year": "INT"},
            "League": {"name": "STR"}, "Country": {"name": "STR"},
        },
        edge_properties={},
    ))


def _flt(prop: str, op: str, value: Any) -> PropertyFilter:
    return PropertyFilter(prop=prop, op=op, value=value)


def _name(value: str) -> PropertyFilter:
    return _flt("name", "=", value)


def _hop(src: str, dst: str, rel: str, label: str, *filters: PropertyFilter,
         direction: Any = "AUTO", rel_var: str | None = None) -> TraversalHopSpec:
    return TraversalHopSpec(src_var=src, rel_var=rel_var or f"r_{src}_{dst}", dst_var=dst,
                            rel_type=rel, dst_label=label, direction=direction,
                            dst_filters=filters)


# --- C1b: dates ----------------------------------------------------------------------------

def _born(op: str, value: Any, *, is_date: bool = False) -> list[tuple[str, Any, bool]]:
    flt = PropertyFilter(prop="date_of_birth", op=op, value=value, is_date=is_date)
    spec = AggregatePlanSpec(root_label="Player", root_filters=(flt,),
                             return_fields=("n0.name",))
    out, notes = date_literals(spec, _registry())
    assert bool(notes) == (out != spec)
    return [(f.op, f.value, f.is_date) for f in out.root_filters]


def test_full_date_string_is_compared_as_a_date() -> None:
    assert _born("=", "1990-05-01") == [("=", "1990-05-01", True)]
    assert _born("<", "1990-05-01") == [("<", "1990-05-01", True)]


def test_bare_year_becomes_the_matching_end_of_that_year() -> None:
    assert _born("=", 1990) == [(">=", "1990-01-01", True), ("<=", "1990-12-31", True)]
    assert _born(">", "1990") == [(">", "1990-12-31", True)]
    assert _born(">=", 1990) == [(">=", "1990-01-01", True)]
    assert _born("<", 1990) == [("<", "1990-01-01", True)]
    assert _born("<=", 1990) == [("<=", "1990-12-31", True)]


def test_other_values_on_a_date_property_stay() -> None:
    for op, value, is_date in (("=", "earliest", False), ("!=", 1990, False),
                               ("CONTAINS", "1990", False), ("=", "1990-05-01", True)):
        assert _born(op, value, is_date=is_date) == [(op, value, is_date)]


def test_dates_on_hops_are_fixed_and_other_property_types_are_not() -> None:
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_flt("inception_year", "=", 1990),),
        hops=(_hop("n0", "p", "playsFor", "Player", _flt("date_of_birth", ">", 1990)),),
        return_fields=("p.name",),
    )
    out, _ = date_literals(spec, _registry())
    assert out.root_filters == spec.root_filters
    assert [(f.op, f.value, f.is_date) for f in out.hops[0].dst_filters] == [
        (">", "1990-12-31", True)]
    assert "date(" in AstCypherCompiler(_registry()).compile_aggregate_project(out).cypher


# --- C1a: a name on the wrong node type ------------------------------------------------------

def _relocate(spec: AggregatePlanSpec, reg: SchemaSymbolRegistry | None = None, *,
              var: str = "n0", label: str = "League", value: str = "Serie A") -> Any:
    return relocate_name_filter(spec, reg or _registry(), var=var, flt=_name(value),
                                label=label, value=value)


def test_name_moves_to_the_unfiltered_neighbour_of_its_type() -> None:
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_name("Serie A"), _flt("inception_year", ">", 1900)),
        hops=(_hop("n0", "l", "partOfLeague", "League"),), return_fields=("n0.name",),
    )
    out, notes = _relocate(spec)
    assert out.root_filters == (_flt("inception_year", ">", 1900),)
    assert out.hops[0].dst_filters == (_name("Serie A"),) and len(out.hops) == 1 and notes


def test_name_already_on_the_right_node_is_dropped_from_the_wrong_one() -> None:
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_name("Serie A"),),
        hops=(_hop("n0", "l", "partOfLeague", "League", _name("Serie A")),),
        return_fields=("n0.name",),
    )
    out, notes = _relocate(spec)
    assert out.root_filters == () and out.hops == spec.hops and notes


def test_name_filter_is_removed_from_every_hop_that_binds_the_variable() -> None:
    spec = AggregatePlanSpec(
        root_label="Player",
        hops=(_hop("n0", "c", "playsFor", "Club", rel_var="r1"),
              _hop("n0", "c", "playsFor", "Club", _name("Serie A"), rel_var="r2")),
        return_fields=("n0.name",),
    )
    out, notes = _relocate(spec, var="c")
    assert notes and not any(h.dst_filters for h in out.hops[:2])
    assert out.hops[2].dst_label == "League"


def test_a_hop_is_added_when_one_relationship_links_the_two_types() -> None:
    spec = AggregatePlanSpec(root_label="Club", root_filters=(_name("Serie A"),),
                             return_fields=("n0.name",))
    out, notes = _relocate(spec)
    assert out.root_filters == () and notes
    (hop,) = out.hops
    assert (hop.src_var, hop.rel_type, hop.dst_label) == ("n0", "partOfLeague", "League")
    assert hop.dst_filters == (_name("Serie A"),)
    assert AstCypherCompiler(_registry()).compile_aggregate_project(out).cypher


def test_ambiguous_places_for_the_name_leave_the_query_alone() -> None:
    spec = AggregatePlanSpec(root_label="Club", root_filters=(_name("Serie A"),),
                             return_fields=("n0.name",))
    two_rels = _registry(("Club", "wonLeague", "League"))
    assert _relocate(spec, two_rels) == (spec, ())
    # Several types have the name: only a node that already carries it settles the question.
    assert relocate_name_filter(spec, _registry(), var="n0", flt=_name("Serie A"),
                                label="League", value="Serie A", unique=False) == (spec, ())
    # No relationship at all between the types.
    player = spec.model_copy(update={"root_label": "Player"})
    assert _relocate(player) == (player, ())
    # The only League node is what the question asks for.
    asked = spec.model_copy(update={
        "hops": (_hop("n0", "l", "partOfLeague", "League"),
                 _hop("n0", "l2", "partOfLeague", "League")),
    })
    assert _relocate(asked) == (asked, ())


# --- C2: the other end of 'same' -------------------------------------------------------------

_SAME = "Which clubs are in the same league as Inter?"


def test_answer_moves_to_the_unnamed_twin() -> None:
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_name("Inter"),),
        hops=(_hop("n0", "l", "partOfLeague", "League"),
              _hop("l", "c2", "partOfLeague", "Club", direction="IN")),
        return_fields=("n0.name", "n0.inception_year"), sort_by="n0.inception_year",
    )
    out, notes = twin_answer(spec, _registry(), "clubs of the league of Inter")
    assert out.return_fields == ("c2.name", "c2.inception_year") and notes
    assert out.sort_by == "c2.inception_year" and out.root_filters == (_name("Inter"),)


def test_twin_is_added_and_takes_the_other_conditions() -> None:
    founded = _flt("inception_year", "<", 1950)
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_name("Inter"), founded),
        hops=(_hop("n0", "l", "partOfLeague", "League", direction="OUT"),),
        return_fields=("n0.name",),
    )
    out, notes = twin_answer(spec, _registry(), _SAME)
    assert notes and out.root_filters == (_name("Inter"),)
    hop = out.hops[1]
    assert (hop.src_var, hop.rel_type, hop.direction, hop.dst_label) == (
        "l", "partOfLeague", "IN", "Club")
    assert hop.dst_filters == (founded,) and out.return_fields == (f"{hop.dst_var}.name",)
    assert AstCypherCompiler(_registry()).compile_aggregate_project(out).cypher


def test_other_properties_of_the_named_node_need_a_same_cue() -> None:
    spec = AggregatePlanSpec(
        root_label="Club", root_filters=(_name("Inter"),),
        hops=(_hop("n0", "l", "partOfLeague", "League"),),
        return_fields=("n0.inception_year",),
    )
    reg = _registry()
    assert twin_answer(spec, reg, "When was the league club Inter founded?") == (spec, ())
    assert twin_answer(spec, reg, "When were clubs in the same league as Inter founded?")[1]


def test_one_variable_for_both_ends_is_split() -> None:
    spec = AggregatePlanSpec(
        root_label="Club",
        hops=(_hop("n0", "p", "playsFor", "Player"),
              _hop("p", "n0", "playsFor", "Club", _name("Inter"))),
        return_fields=("n0.name",),
    )
    out, notes = twin_answer(spec, _registry(), "Which clubs share a player with Inter?")
    assert notes and out.return_fields == ("n0.name",)
    assert out.hops[1].dst_var not in ("n0", "p")
    assert out.hops[1].dst_filters == (_name("Inter"),)


def test_queries_that_read_another_node_or_no_name_are_left_alone() -> None:
    hops = (_hop("n0", "l", "partOfLeague", "League"),)
    for spec in (
        AggregatePlanSpec(root_label="Club", root_filters=(_name("Inter"),), hops=hops,
                          return_fields=("l.name",)),
        AggregatePlanSpec(root_label="Club", root_filters=(_name("Inter"),), hops=hops,
                          return_fields=("n0.name", "l.name")),
        AggregatePlanSpec(
            root_label="Club", root_filters=(_name("Inter"),),
            hops=(_hop("n0", "l", "partOfLeague", "League", _name("Serie A")),),
            return_fields=("n0.name", "l.name")),
        AggregatePlanSpec(root_label="Club", hops=hops, return_fields=("n0.name",)),
        AggregatePlanSpec(root_label="Club", root_filters=(_name("Inter"),),
                          return_fields=("n0.name",)),
    ):
        assert twin_answer(spec, _registry(), _SAME) == (spec, ())


def test_counting_the_other_end_does_not_count_the_named_node() -> None:
    """Live: 'How many targets are there for attacks that also targeted X?' gave 3, not 2. The
    compiler gives a counted leaf its own MATCH, where the pattern may walk back to X."""
    spec = AggregatePlanSpec(
        root_label="League",
        hops=(_hop("n0", "c", "partOfLeague", "Club", _name("Inter")),),
        agg_fn="COUNT_DISTINCT", agg_var="c",
    )
    out, _ = twin_answer(spec, _registry(), "How many clubs share a league with Inter?")
    assert out.agg_var == out.hops[1].dst_var
    assert out.hops[1].dst_filters == (_flt("name", "!=", "Inter"),)
    # Two hops of one MATCH never reuse a relationship, so a listed twin needs no condition
    # (another club that happens to be called Inter stays in the answer).
    listed = spec.model_copy(update={"agg_fn": None, "agg_var": None,
                                     "return_fields": ("c.name",)})
    out, _ = twin_answer(listed, _registry(), _SAME)
    assert out.hops[1].dst_filters == ()


# --- Executor --------------------------------------------------------------------------------

def _run(args: dict[str, Any], question: str, *, v5: bool = True) -> Any:
    _, executor, _, snap = _make_diamond_components(output_mode=OutputMode.EXACT_TABLE)
    executor.ast_repair_v5 = v5
    executor.question = question
    calls: list[str] = []
    run = executor.client.execute_compiled

    def spy(compiled: Any, **kw: Any) -> Any:
        if compiled.compilation_mode.startswith("REGIME_A"):
            calls.append(compiled.cypher)
        return run(compiled, **kw)

    executor.client.execute_compiled = spy
    res = executor.execute(OperatorName.AGGREGATE_PROJECT, args, Workspace(db_snapshot_id=snap))
    assert res.ok, res
    return res, calls


def _args(name: str) -> dict[str, Any]:
    """'What does `name` lead?', with the person's name written on the project."""
    return {
        "root_label": "Person",
        "hops": [{"src_var": "n0", "rel_var": "r0", "dst_var": "p", "rel_type": "LEADS",
                  "dst_label": "Project",
                  "dst_filters": [{"prop": "name", "op": "=", "value": name}]}],
        "return_fields": ["p.name"],
    }


def test_executor_moves_the_name_only_when_the_query_was_empty_and_the_flag_is_on() -> None:
    res, calls = _run(_args("Alice"), "What does Alice lead?")
    assert sorted(v for r in res.raw_rows for v in r.values()) == [
        "BridgeAlpha", "BridgeBeta", "NoiseProj"]
    assert any("[AST_REPAIR]" in n for n in res.extra_notes) and len(calls) == 2
    assert not any("ZERO_ROW_DIAGNOSIS" in n for n in res.extra_notes)
    assert res.data["empty_certificate"] is None
    off, _ = _run(_args("Alice"), "What does Alice lead?", v5=False)
    assert off.raw_rows == () and any("ZERO_ROW_DIAGNOSIS" in n for n in off.extra_notes)


def test_executor_keeps_the_diagnosis_when_the_moved_name_matches_nothing() -> None:
    # NoiseTwo is a Person who leads nothing.
    res, _ = _run(_args("NoiseTwo"), "What does NoiseTwo lead?")
    assert res.raw_rows == ()
    assert any("ZERO_ROW_DIAGNOSIS" in n for n in res.extra_notes)
    assert not any("[AST_REPAIR]" in n for n in res.extra_notes)
    assert res.plan_spec.hops[0].dst_filters[0].value == "NoiseTwo"


def test_executor_returns_the_other_end_and_keeps_the_original_when_there_is_none() -> None:
    def projects(name: str) -> dict[str, Any]:
        return {
            "root_label": "Project",
            "root_filters": [{"prop": "name", "op": "=", "value": name}],
            "hops": [{"src_var": "n0", "rel_var": "r0", "dst_var": "a", "rel_type": "WON",
                      "dst_label": "Award"}],
            "return_fields": ["n0.name"],
        }

    res, calls = _run(projects("BridgeAlpha"), "Which projects won the same award as BridgeAlpha?")
    assert "BridgeBeta" in {v for r in res.raw_rows for v in r.values()} and len(calls) == 2
    assert res.plan_spec.return_fields != ("n0.name",)
    assert any("[AST_REPAIR]" in n for n in res.extra_notes)
    off, _ = _run(projects("BridgeAlpha"), "Which projects won the same award?", v5=False)
    assert [tuple(r.values()) for r in off.raw_rows] == [("BridgeAlpha",)]
