"""The stand-alone checker accepts real proofs and rejects every tampered one (paper spec 4.3)."""

from __future__ import annotations

import ast
import itertools
import random
from pathlib import Path
from typing import Any

import pytest

from witness_rag.contracts.graph_elements import WitnessEdge, WitnessNode
from witness_rag.contracts.proof import (
    Aggregate,
    AnswerProof,
    ColumnPredicate,
    Comparison,
    Derivation,
    EdgePattern,
    ExecutedQuery,
    MatchGroup,
    OutputColumn,
    PatternTest,
    Predicate,
    RowMembers,
    SortKey,
)
from witness_rag.witness import checker
from witness_rag.witness.checker import (
    check_answer,
    check_certificates,
    check_in_graph,
    check_proof,
)


def node(eid: str, label: str, **props: Any) -> WitnessNode:
    return WitnessNode(domain_id=eid, element_id=eid, labels=(label,), projected_props=props)


def edge(eid: str, src: str, rel: str, tgt: str, **props: Any) -> WitnessEdge:
    return WitnessEdge(edge_id=eid, src=src, tgt=tgt, rel_type=rel, projected_props=props)


ACTED = EdgePattern(
    src="m", rel="r", tgt="p", rel_type="hasCast", direction="OUT", tgt_label="Person"
)
MOVIES_OF_ANN = ExecutedQuery(
    groups=(
        MatchGroup(
            node_labels={"m": "Movie"},
            edges=(ACTED,),
            where=(
                Predicate(var="p", prop="name", op="=", value="Ann"),
                Predicate(var="r", prop="year", op=">=", value=2000),
            ),
        ),
    ),
    columns=(OutputColumn(name="m_name", var="m", prop="name"),),
    distinct="value",
)
PROOF = AnswerProof(
    query=MOVIES_OF_ANN,
    rows=({"m_name": "Up"}, {"m_name": "Heat"}),
    nodes=(node("a", "Person", name="Ann"), node("m1", "Movie", name="Up"),
           node("m2", "Movie", name="Heat")),
    edges=(edge("e1", "m1", "hasCast", "a", year=2001), edge("e2", "m2", "hasCast", "a",
                                                             year=2010)),
    derivations=(
        Derivation(row=0, bindings={"m": "m1", "r": "e1", "p": "a"}),
        Derivation(row=1, bindings={"m": "m2", "r": "e2", "p": "a"}),
    ),
    minimal=True,
)


def with_edge(proof: AnswerProof, eid: str, **update: Any) -> AnswerProof:
    edges = tuple(e.model_copy(update=update) if e.edge_id == eid else e for e in proof.edges)
    return proof.model_copy(update={"edges": edges})


def with_node(proof: AnswerProof, eid: str, **update: Any) -> AnswerProof:
    nodes = tuple(n.model_copy(update=update) if n.element_id == eid else n for n in proof.nodes)
    return proof.model_copy(update={"nodes": nodes})


def test_accepts_a_real_proof() -> None:
    report = check_proof(PROOF)
    assert report.ok and report.proven_rows == (0, 1)
    assert report.obligations == () and report.errors == ()


TAMPERED = {
    "edge removed": PROOF.model_copy(update={"edges": PROOF.edges[1:]}),
    "node removed": PROOF.model_copy(update={"nodes": PROOF.nodes[1:]}),
    "other relation": with_edge(PROOF, "e1", rel_type="directedBy"),
    "edge reversed": with_edge(PROOF, "e1", src="a", tgt="m1"),
    "edge property below the bound": with_edge(PROOF, "e1", projected_props={"year": 1999}),
    "edge property not recorded": with_edge(PROOF, "e1", projected_props={}),
    "edge property missing in the graph": with_edge(PROOF, "e1", projected_props={"year": None}),
    "other label": with_node(PROOF, "m1", labels=("Series",)),
    "other target label": with_node(PROOF, "a", labels=("Dog",)),
    "other name": with_node(PROOF, "a", projected_props={"name": "Bob"}),
    "output changed": with_node(PROOF, "m1", projected_props={"name": "Down"}),
    "row changed": PROOF.model_copy(update={"rows": ({"m_name": "Down"}, PROOF.rows[1])}),
    "binding of another row": PROOF.model_copy(
        update={"derivations": (PROOF.derivations[0].model_copy(update={"row": 1}),
                                PROOF.derivations[1])}
    ),
    "unbound variable": PROOF.model_copy(
        update={"derivations": (Derivation(row=0, bindings={"m": "m1", "r": "e1"}),
                                PROOF.derivations[1])}
    ),
    "variable the query does not have": PROOF.model_copy(
        update={"derivations": (Derivation(row=0, bindings={**PROOF.derivations[0].bindings,
                                                            "z": "a"}), PROOF.derivations[1])}
    ),
    "column the query does not return": PROOF.model_copy(
        update={"rows": ({"m_name": "Up", "year": 2001}, PROOF.rows[1])}),
    "alternative the query does not have": PROOF.model_copy(
        update={"derivations": (PROOF.derivations[0].model_copy(update={"branch": (0, "e1", "a")}),
                                PROOF.derivations[1])}),
    "unused node added": PROOF.model_copy(
        update={"nodes": (*PROOF.nodes, node("x", "Movie", name="Alien"))}
    ),
    "unused edge added": PROOF.model_copy(
        update={"edges": (*PROOF.edges, edge("e9", "m1", "hasCast", "a", year=2001))}
    ),
    "same id twice": PROOF.model_copy(update={"nodes": (*PROOF.nodes, PROOF.nodes[0])}),
    "row without derivation": PROOF.model_copy(update={"derivations": PROOF.derivations[:1],
                                                       "nodes": PROOF.nodes[:2],
                                                       "edges": PROOF.edges[:1]}),
}


@pytest.mark.parametrize("name", TAMPERED)
def test_rejects_tampering(name: str) -> None:
    assert not check_proof(TAMPERED[name]).ok


def test_witness_of_another_question_is_rejected() -> None:
    other = MOVIES_OF_ANN.model_copy(update={"groups": (MatchGroup(
        node_labels={"m": "Movie"},
        edges=(ACTED.model_copy(update={"rel_type": "directedBy"}),),
        where=(Predicate(var="p", prop="name", op="=", value="Ann"),)),)})
    report = check_proof(PROOF.model_copy(update={"query": other}))
    assert not report.ok and report.proven_rows == ()


def test_a_declared_gap_is_partial_not_an_error() -> None:
    proof = TAMPERED["row without derivation"].model_copy(update={"gaps": ("time limit",)})
    report = check_proof(proof)
    assert report.errors == () and report.proven_rows == (0,) and not report.ok


def test_edges_are_not_reused_inside_one_match_but_may_be_across_matches() -> None:
    co = EdgePattern(src="p", rel="r2", tgt="m2", rel_type="hasCast", direction="IN",
                     tgt_label="Movie")
    first = MatchGroup(node_labels={"m": "Movie"}, edges=(ACTED,))
    column = (OutputColumn(name="m2_name", var="m2", prop="name"),)
    proof = AnswerProof(
        query=ExecutedQuery(groups=(first.model_copy(update={"edges": (ACTED, co)}),),
                            columns=column, distinct="value"),
        rows=({"m2_name": "Up"},), nodes=PROOF.nodes[:2], edges=PROOF.edges[:1],
        derivations=(Derivation(row=0, bindings={"m": "m1", "r": "e1", "p": "a", "r2": "e1",
                                                 "m2": "m1"}),),
    )
    assert not check_proof(proof).ok
    two = ExecutedQuery(groups=(first, MatchGroup(edges=(co,))), columns=column, distinct="value")
    assert check_proof(proof.model_copy(update={"query": two})).ok


@pytest.mark.parametrize(("op", "value", "stored", "expected"), [
    ("=", 5, 5.0, True), ("=", "5", 5, False), ("=", True, 1, False), ("!=", "a", "b", True),
    ("!=", "a", None, False), ("!=", "5", 5, True), ("<", 3, 2, True), ("<", 3, "2", False),
    ("IN", ["a", "b"], "b", True), ("IN", ["a"], "b", False), ("IN", [1], True, False),
    ("CONTAINS", "AN", "Ann", True), ("STARTS_WITH", "an", "Ann", True),
    ("ENDS_WITH", "x", "Ann", False), ("CONTAINS", "bus", ["Rail", "Bus stop"], True),
    ("CONTAINS", "[a, 1, true]", ["a", 1, True], True), ("CONTAINS", "e7", 12345678.9, True),
    ("STARTS_WITH", "1.0E20", 1e20, True), ("STARTS_WITH", "2.0", 2.0, True),
    ("ANY_IN_LIST", ["x", "y"], ["y"], True),
    ("ANY_IN_LIST", ["x"], ["y"], False), ("IS_NULL", None, None, True),
    ("IS_NULL", None, 1, False), ("IS_NOT_NULL", None, 1, True), ("SOUNDS_LIKE", 1, 1, False),
    ("=", None, None, False),
])
def test_predicates_follow_cypher(op: str, value: Any, stored: Any, expected: bool) -> None:
    assert checker.holds(Predicate(var="n", prop="x", op=op, value=value), stored) is expected


def test_or_null_accepts_a_missing_value() -> None:
    pred = Predicate(var="r", prop="end", op=">=", value=2000, or_null=True)
    assert checker.holds(pred, None) and not checker.holds(pred, 1990)


COUNT = ExecutedQuery(
    groups=(MatchGroup(node_labels={"m": "Movie"}, edges=(ACTED,)),),
    columns=(OutputColumn(name="p_name", var="p", prop="name"),),
    aggregate=Aggregate(fn="COUNT", name="n", var="m", distinct=True),
)


def count_proof(value: int, total: int, **update: Any) -> AnswerProof:
    return PROOF.model_copy(update={
        "query": COUNT, "rows": ({"p_name": "Ann", "n": value},),
        "derivations": tuple(d.model_copy(update={"row": 0}) for d in PROOF.derivations),
        "members": (RowMembers(row=0, total=total, recorded=2),), **update})


def test_count_is_recomputed_from_its_members() -> None:
    report = check_proof(count_proof(2, 2))
    assert report.ok and report.obligations == ("AGGREGATE_COMPLETE",)
    assert not check_proof(count_proof(3, 2)).ok
    # A member that is not recorded is always visible in the report.
    assert check_proof(count_proof(3, 3)).truncated_rows == (0,)


def test_a_truncated_count_is_accepted_as_a_lower_bound_only() -> None:
    report = check_proof(count_proof(7, 7))
    assert report.errors == () and report.truncated_rows == (0,)
    assert not check_proof(count_proof(1, 1)).ok
    assert not check_proof(count_proof(8, 7)).ok


def test_the_same_member_twice_is_rejected() -> None:
    proof = count_proof(2, 2, derivations=(
        Derivation(row=0, bindings={"m": "m1", "r": "e1", "p": "a"}),
        Derivation(row=0, bindings={"m": "m1", "r": "e1", "p": "a"})),
        nodes=PROOF.nodes[:2], edges=PROOF.edges[:1])
    assert not check_proof(proof).ok


@pytest.mark.parametrize(("fn", "value"), [("SUM", 7), ("AVG", 3.5), ("MIN", 3), ("MAX", 4),
                                           ("COLLECT", [4, 3])])
def test_numeric_aggregates(fn: str, value: Any) -> None:
    query = COUNT.model_copy(update={"columns": (), "aggregate": Aggregate(
        fn=fn, name="v", var="m", prop="len")})
    nodes = (PROOF.nodes[0], node("m1", "Movie", len=3), node("m2", "Movie", len=4))
    proof = count_proof(0, 2, query=query, nodes=nodes, rows=({"v": value},))
    assert check_proof(proof).ok
    assert not check_proof(proof.model_copy(update={"rows": ({"v": 99},)})).ok


def test_non_monotone_parts_become_obligations() -> None:
    absent = PatternTest(edge=EdgePattern(src="m", rel="rf", tgt="f", rel_type="hasAward",
                                          direction="OUT"))
    query = MOVIES_OF_ANN.model_copy(update={
        "absent": (absent,), "sort": SortKey(var="m", prop="name"), "limit": 2})
    report = check_proof(PROOF.model_copy(update={"query": query}))
    assert report.ok and set(report.obligations) == {"ABSENCE", "TOP_K"}


def test_empty_optional_match_is_an_obligation_and_never_half_bound() -> None:
    query = ExecutedQuery(
        groups=(MatchGroup(node_labels={"m": "Movie"}),
                MatchGroup(edges=(ACTED,), optional=True)),
        columns=(OutputColumn(name="m_name", var="m", prop="name"),
                 OutputColumn(name="p_name", var="p", prop="name")), distinct="value")
    proof = AnswerProof(query=query, rows=({"m_name": "Up", "p_name": None},),
                        nodes=(PROOF.nodes[1],),
                        derivations=(Derivation(row=0, bindings={"m": "m1", "r": None,
                                                                 "p": None}),))
    report = check_proof(proof)
    assert report.ok and report.obligations == ("EMPTY_OPTIONAL",)
    half = proof.model_copy(update={"nodes": PROOF.nodes[:2], "derivations": (
        Derivation(row=0, bindings={"m": "m1", "r": None, "p": "a"}),)})
    assert not check_proof(half).ok


def test_one_true_alternative_is_enough() -> None:
    query = ExecutedQuery(
        groups=(MatchGroup(node_labels={"m": "Movie"}),),
        any_of=(PatternTest(edge=ACTED.model_copy(update={"rel_type": "directedBy"})),
                PatternTest(edge=ACTED, where=(Predicate(var="p", prop="name", op="=",
                                                         value="Ann"),))),
        columns=(OutputColumn(name="m_name", var="m", prop="name"),), distinct="value")
    proof = AnswerProof(query=query, rows=({"m_name": "Up"},), nodes=PROOF.nodes[:2],
                        edges=PROOF.edges[:1],
                        derivations=(Derivation(row=0, bindings={"m": "m1"},
                                                branch=(1, "e1", "a")),))
    assert check_proof(proof).ok
    for branch in (None, (0, "e1", "a"), (5, "e1", "a"), (1, "e1", "m1")):
        bad = Derivation(row=0, bindings={"m": "m1"}, branch=branch)
        assert not check_proof(proof.model_copy(update={"derivations": (bad,)})).ok


def test_a_missing_alternative_is_noticed_without_leftover_elements() -> None:
    query = ExecutedQuery(
        groups=(MatchGroup(node_labels={"m": "Movie"}),), any_of=(PatternTest(edge=ACTED),),
        columns=(OutputColumn(name="m_name", var="m", prop="name"),), distinct="value")
    proof = AnswerProof(query=query, rows=({"m_name": "Up"},), nodes=(PROOF.nodes[1],),
                        derivations=(Derivation(row=0, bindings={"m": "m1"}),))
    assert not check_proof(proof).ok


def test_unordered_pairs_are_counted_in_one_order() -> None:
    query = ExecutedQuery(
        groups=(MatchGroup(node_labels={"m": "Movie"}, edges=(ACTED,), id_less=(("m", "p"),)),),
        columns=(OutputColumn(name="m_name", var="m", prop="name"),), distinct="value")
    assert not check_proof(PROOF.model_copy(update={"query": query})).ok  # "a" < "m1"
    swapped = query.model_copy(update={"groups": (query.groups[0].model_copy(
        update={"id_less": (("p", "m"),)}),)})
    bare = tuple(e.model_copy(update={"projected_props": {}}) for e in PROOF.edges)
    assert check_proof(PROOF.model_copy(update={"query": swapped, "edges": bare})).ok


def test_given_node_sets_are_respected() -> None:
    query = ExecutedQuery(
        groups=(MatchGroup(node_labels={"m": "Movie"}, id_in={"m": ("m1",)}),),
        columns=(OutputColumn(name="m_name", var="m", prop="name"),), distinct="value")
    proof = AnswerProof(query=query, rows=({"m_name": "Up"},), nodes=(PROOF.nodes[1],),
                        derivations=(Derivation(row=0, bindings={"m": "m1"}),))
    assert check_proof(proof).ok
    other = query.model_copy(update={"groups": (query.groups[0].model_copy(
        update={"id_in": {"m": ("m2",)}}),)})
    assert not check_proof(proof.model_copy(update={"query": other})).ok


def test_rows_with_equal_values_need_different_nodes() -> None:
    query = ExecutedQuery(groups=(MatchGroup(node_labels={"m": "Movie"}),),
                          columns=(OutputColumn(name="m_name", var="m", prop="name"),),
                          distinct="node", row_vars=("m",))
    twins = (node("m1", "Movie", name="Up"), node("m2", "Movie", name="Up"))
    rows = ({"m_name": "Up"}, {"m_name": "Up"})
    good = AnswerProof(query=query, rows=rows, nodes=twins, derivations=(
        Derivation(row=0, bindings={"m": "m1"}), Derivation(row=1, bindings={"m": "m2"})))
    assert check_proof(good).ok
    same = good.model_copy(update={"nodes": twins[:1], "derivations": (
        Derivation(row=0, bindings={"m": "m1"}), Derivation(row=1, bindings={"m": "m1"}))})
    assert not check_proof(same).ok


@pytest.mark.parametrize(("op", "answer"), [("GREATER", "B"), ("LESS", "A"), ("DIFFERENCE", -2),
                                            ("EQUAL", False)])
def test_comparison_of_two_named_nodes(op: str, answer: Any) -> None:
    proof = AnswerProof(
        query=ExecutedQuery(compare=Comparison(label="City", names=("A", "B"), prop="x", op=op)),
        rows=({"answer": answer},),
        nodes=(node("c1", "City", name="A", x=1), node("c2", "City", name="B", x=3)),
        derivations=(Derivation(row=0, bindings={"a": "c1", "b": "c2"}),))
    assert check_proof(proof).ok
    changed = 3 if op == "EQUAL" else 5
    assert not check_proof(with_node(proof, "c1", projected_props={"name": "A", "x": changed})).ok


def test_unwound_value_must_be_an_item() -> None:
    query = ExecutedQuery(groups=(MatchGroup(node_labels={"m": "Movie"}),), unwind=("m", "genres"),
                          columns=(OutputColumn(name="unwind_item", var="unwind_item"),),
                          distinct="value")
    proof = AnswerProof(query=query, rows=({"unwind_item": "war"},),
                        nodes=(node("m1", "Movie", genres=["war", "love"]),),
                        derivations=(Derivation(row=0, bindings={"m": "m1"},
                                                unwind_value="war"),))
    assert check_proof(proof).ok
    assert not check_proof(with_node(proof, "m1", projected_props={"genres": ["love"]})).ok


def test_having_is_checked_on_the_row() -> None:
    query = COUNT.model_copy(update={"having": (ColumnPredicate(column="n", op=">", value=1),)})
    assert check_proof(count_proof(2, 2, query=query)).ok
    strict = COUNT.model_copy(update={"having": (ColumnPredicate(column="n", op=">", value=2),)})
    assert not check_proof(count_proof(2, 2, query=strict)).ok


def test_answer_rows_must_be_projections_of_the_proven_rows() -> None:
    assert check_answer(PROOF, [{"m_name": "Heat"}]) == ()
    assert check_answer(PROOF, [{"m_name": "Alien"}])
    lists = PROOF.model_copy(update={"rows": ({"g": ["war", "love"]},)})
    assert check_answer(lists, [{"g": "love"}]) == ()


def test_an_empty_answer_does_not_follow_from_a_query_with_rows() -> None:
    assert check_answer(PROOF, [])
    assert check_answer(PROOF.model_copy(update={"rows": ()}), []) == ()


def limited(limit: int, *names: str, cut: bool | None = None, **query: Any) -> AnswerProof:
    """A proof with the given film names as rows; only its query and rows matter here."""
    return PROOF.model_copy(update={
        "query": MOVIES_OF_ANN.model_copy(update={"limit": limit, **query}),
        "rows": tuple({"m_name": n} for n in names), "limit_cut": cut})


def test_an_unsorted_limit_that_cut_the_result_is_reported() -> None:
    def cut(proof: AnswerProof) -> bool:
        return check_proof(proof).cut

    assert cut(limited(2, "Up", "Heat")) and cut(limited(2, "Up", "Heat", cut=True))
    assert not cut(limited(2, "Up", "Heat", cut=False))
    assert not cut(limited(3, "Up", "Heat"))  # fewer rows than allowed: nothing was cut
    assert not cut(limited(2, "Up", "Heat", sort=SortKey(var="m", prop="name")))
    assert "LIMIT_SLACK" in check_proof(limited(2, "Up", "Heat", cut=False)).obligations
    total = COUNT.model_copy(update={"columns": (), "limit": 1})
    assert not cut(count_proof(2, 2, query=total, rows=({"n": 2},)))  # always one row


def certificates(proof: AnswerProof, *full: tuple[str, Any]) -> tuple[str, ...]:
    """Level 3 on a graph where the query without LIMIT returns `full` (name, sort key)."""
    def fetch(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        limit = params[cypher.rsplit("LIMIT $", 1)[1]] if "LIMIT" in cypher else None
        # A database may return any of the rows that tie at the cut: here, the last ones.
        rows = [{"m_name": n, **({"__sort": k} if "__sort" in cypher else {})} for n, k in full]
        return rows if limit is None or limit >= len(rows) else rows[-limit:]

    return check_certificates(proof, fetch)


def test_level_3_checks_a_limit_against_the_whole_result() -> None:
    rows = (("Up", 9), ("Heat", 9), ("Alien", 5))
    assert certificates(limited(1, "Up"), *rows) == ()
    assert certificates(limited(1, "Jaws"), *rows)  # not a result of the query at all
    assert certificates(limited(1, "Up", cut=False), *rows)  # the limit did cut
    assert certificates(limited(1, "Up", cut=False), rows[0]) == ()
    assert certificates(limited(2, "Up", "Up"), *rows)


def test_level_3_accepts_only_ties_at_the_cut_of_a_sorted_limit() -> None:
    top = SortKey(var="m", prop="score")
    rows = (("Up", 9), ("Heat", 7), ("Jaws", 7), ("Alien", 5))
    for good in (("Up", "Heat"), ("Up", "Jaws")):
        assert certificates(limited(2, *good, sort=top), *rows) == ()
    for bad in (("Heat", "Jaws"), ("Up", "Alien")):
        assert certificates(limited(2, *bad, sort=top), *rows)


def test_level_3_compares_an_aggregate_exactly_even_with_a_limit() -> None:
    query = COUNT.model_copy(update={"columns": (), "limit": 1})
    proof = count_proof(60, 60, query=query, rows=({"n": 60},))
    assert check_certificates(proof, lambda *_: [{"n": 60}]) == ()
    assert check_certificates(proof, lambda *_: [{"n": 65}])


def test_graph_check_finds_invented_and_altered_elements() -> None:
    def graph(proof: AnswerProof) -> Any:
        stored = {n.element_id: n for n in PROOF.nodes}
        rels = {e.edge_id: e for e in PROOF.edges}

        def fetch(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
            if "startNode" in cypher:
                return [{"id": i, "src": rels[i].src, "tgt": rels[i].tgt,
                         "rel_type": rels[i].rel_type, "props": rels[i].projected_props}
                        for i in params["ids"] if i in rels]
            return [{"id": i, "labels": list(stored[i].labels),
                     "props": stored[i].projected_props} for i in params["ids"] if i in stored]

        return check_in_graph(proof, fetch)

    assert graph(PROOF) == ()
    # A missing property is recorded as null, and the graph has no such key.
    assert graph(with_node(PROOF, "a", projected_props={"name": "Ann", "born": None})) == ()
    for name in ("other relation", "edge reversed", "other label", "other name",
                 "edge property below the bound", "unused node added", "unused edge added"):
        assert graph(TAMPERED[name]), name


def test_checker_does_not_import_the_code_it_checks() -> None:
    tree = ast.parse(Path(checker.__file__).read_text())
    modules = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    ours = {m for m in modules if m.startswith("witness_rag")}
    assert ours <= {"witness_rag.contracts.proof", "witness_rag.contracts.graph_elements"}
    assert not {m for m in modules if m.split(".")[0] in ("neo4j", "openai", "torch")}


def _random_case(rng: random.Random) -> tuple[ExecutedQuery, list[WitnessNode],
                                              list[WitnessEdge]]:
    nodes = [node(f"n{i}", rng.choice("AAB"), v=rng.randint(0, 2)) for i in range(3)]
    edges = [edge(f"e{i}", rng.choice(nodes).element_id, rng.choice("RRRS"),
                  rng.choice(nodes).element_id) for i in range(4)]
    hops = tuple(EdgePattern(src=f"x{i}", rel=f"r{i}", tgt=f"x{i + 1}", rel_type=rng.choice("RRRS"),
                             direction=rng.choice(("OUT", "IN", "BOTH", "BOTH")),
                             tgt_label=rng.choice(("A", "B", None, None))) for i in range(2))
    root = {"x0": rng.choice("AAB")}
    where = (Predicate(var="x1", prop="v", op=rng.choice(("<", ">=", "=")), value=1),)
    groups = ((MatchGroup(node_labels=root, edges=hops, where=where),) if rng.random() < 0.5
              else (MatchGroup(node_labels=root, edges=hops[:1], where=where),
                    MatchGroup(edges=hops[1:])))
    columns = (OutputColumn(name="v", var="x2", prop="v"),)
    return ExecutedQuery(groups=groups, columns=columns, distinct="value"), nodes, edges


def _brute_force(query: ExecutedQuery, nodes: list[WitnessNode], edges: list[WitnessEdge]
                 ) -> dict[int, set[tuple[frozenset[str], frozenset[str]]]]:
    """Output value -> (nodes, edges) of every match, by trying every assignment."""
    by_id = {n.element_id: n for n in nodes}
    hops = [h for g in query.groups for h in g.edges]
    found: dict[int, set[tuple[frozenset[str], frozenset[str]]]] = {}
    for es in itertools.product(edges, repeat=2):
        if len(query.groups) == 1 and es[0].edge_id == es[1].edge_id:
            continue
        for flips in itertools.product((False, True), repeat=2):
            path: list[str] = []
            for hop, e, flip in zip(hops, es, flips, strict=True):
                src, tgt = (e.tgt, e.src) if flip else (e.src, e.tgt)
                if (e.rel_type != hop.rel_type or (hop.direction == "OUT" and flip)
                        or (hop.direction == "IN" and not flip) or (path and path[-1] != src)
                        or (hop.tgt_label and hop.tgt_label not in by_id[tgt].labels)):
                    break
                path = [*path, tgt] if path else [src, tgt]
            if len(path) != 3 or query.groups[0].node_labels["x0"] not in by_id[path[0]].labels:
                continue
            pred, mid = query.groups[0].where[0], by_id[path[1]].projected_props["v"]
            if not {"<": mid < 1, ">=": mid >= 1, "=": mid == 1}[pred.op]:
                continue
            found.setdefault(by_id[path[2]].projected_props["v"], set()).add(
                (frozenset(path), frozenset(e.edge_id for e in es)))
    return found


def test_checker_agrees_with_brute_force_on_random_graphs() -> None:
    rng = random.Random(11)
    accepted = 0
    for _ in range(130):
        query, nodes, edges = _random_case(rng)
        truth = _brute_force(query, nodes, edges)
        ids = [n.element_id for n in nodes]
        for value in range(3):
            ok_sets = set()
            for xs in itertools.product(ids, repeat=3):
                for r0, r1 in itertools.product([e.edge_id for e in edges], repeat=2):
                    b = {"x0": xs[0], "x1": xs[1], "x2": xs[2], "r0": r0, "r1": r1}
                    proof = AnswerProof(
                        query=query, rows=({"v": value},),
                        nodes=tuple(n for n in nodes if n.element_id in xs),
                        edges=tuple(e for e in edges if e.edge_id in (r0, r1)),
                        derivations=(Derivation(row=0, bindings=b),))
                    if check_proof(proof).ok:
                        ok_sets.add((frozenset(xs), frozenset((r0, r1))))
            assert ok_sets == truth.get(value, set())
            accepted += len(ok_sets)
    assert accepted > 50, accepted
