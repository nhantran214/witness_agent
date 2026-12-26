"""Clause cover, clause matching, evidence levels and the public check command (spec 4.4-4.6)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    OutputMode,
)
from witness_rag.contracts.graph_elements import WitnessEdge, WitnessNode
from witness_rag.contracts.proof import (
    Aggregate,
    AnswerCover,
    ClauseSupport,
    EdgePattern,
    EvidenceLevel,
    ExecutedQuery,
    MatchGroup,
    Predicate,
    SortKey,
)
from witness_rag.contracts.trace import Phase1RegimeBPool
from witness_rag.contracts.witness import (
    CompletionStatus,
    MinimalityAudit,
    RankedCandidate,
    Regime,
    WitnessArtifact,
)
from witness_rag.witness.answer_cover import build_answer_cover
from witness_rag.witness.checker import check_cover, removable_edges
from witness_rag.witness.evidence_level import with_evidence_level
from witness_rag.witness.question_match import match_question

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_artifact  # noqa: E402


def clause(cid: str, ctype: ClauseType, text: str = "", mode: ClauseMode = ClauseMode.HARD
           ) -> Clause:
    return Clause(clause_id=cid, type=ctype, mode=mode, target_role="Person", description=text,
                  status=ClauseStatus.GROUNDED)


ANCHOR, REL = ClauseType.ANCHOR_ENTITY, ClauseType.STRUCTURAL_REL


def edge(eid: str, src: str, tgt: str, rel: str = "R") -> WitnessEdge:
    return WitnessEdge(edge_id=eid, src=src, tgt=tgt, rel_type=rel)


def pool(edges: tuple[WitnessEdge, ...], anchors: dict[str, tuple[str, ...]]
         ) -> Phase1RegimeBPool:
    ids = {i for e in edges for i in (e.src, e.tgt)} | {"x"}
    return Phase1RegimeBPool(
        pool_nodes=tuple(WitnessNode(domain_id=i, element_id=i) for i in sorted(ids)),
        pool_edges=edges, anchor_clause_nodes=anchors)


def top(eid: str = "x", **mask: bool) -> RankedCandidate:
    return RankedCandidate(domain_id=eid, element_id=eid, score=1.0, rank=1,
                           clause_satisfaction_mask=mask)


def cover_of(edges: tuple[WitnessEdge, ...], **anchors: tuple[str, ...]) -> AnswerCover:
    plan = ClausePlan(clauses=(clause("c1", ANCHOR), clause("c2", ANCHOR), clause("c3", REL)))
    return build_answer_cover(top(c1=True, c2=True, c3=True), plan, pool(edges, anchors), None)


def artifact(cover: AnswerCover | None) -> WitnessArtifact:
    return WitnessArtifact(
        trace_id="t", db_snapshot_id="s", output_mode=OutputMode.RANKED_ENTITIES,
        regime=Regime.REGIME_B, completion_status=CompletionStatus.VERIFIED_COMPLETE,
        ranked_candidates=(top(),), answer_cover=cover,
        minimality_audit=MinimalityAudit(passed=True, trace_nodes=0, witness_nodes=0,
                                         compression_ratio=0.0))


def level(cover: AnswerCover | None) -> EvidenceLevel | None:
    return with_evidence_level(artifact(cover)).evidence_level


def test_every_clause_that_names_a_node_needs_its_own_path() -> None:
    both = (edge("e1", "x", "a"), edge("e2", "b", "m"), edge("e3", "m", "x"),
            edge("e9", "a", "z"))
    cover = cover_of(both, c1=("a",), c2=("b",))
    assert [(c.status, c.path) for c in cover.clauses] == [
        ("PATH", ("e1",)), ("PATH", ("e3", "e2")), ("UNANCHORED", ())]
    assert {e.edge_id for e in cover.edges} == {"e1", "e2", "e3"}  # nothing beyond the paths
    assert check_cover(cover) == () and level(cover) == EvidenceLevel.COVERED
    assert level(cover_of(both[:1], c1=("a",), c2=("b",))) == EvidenceLevel.PARTIAL
    assert level(cover_of(both[3:], c1=("a",), c2=("b",))) == EvidenceLevel.NONE


def test_the_answer_being_the_named_node_is_not_evidence() -> None:
    cover = cover_of((edge("e1", "x", "a"),), c1=("x",))
    assert [c.status for c in cover.clauses] == ["SELF", "UNANCHORED", "UNANCHORED"]
    assert level(cover) == EvidenceLevel.NONE


def test_text_only_answers_are_told_apart() -> None:
    assert level(cover_of(())) == EvidenceLevel.TEXT_ONLY
    assert level(None) == EvidenceLevel.NONE


def test_covered_needs_every_hard_clause_resolved_to_one_node() -> None:
    edges = (edge("e1", "x", "a"), edge("e2", "b", "x"))

    def levels(*clauses: Clause, **anchors: tuple[str, ...]) -> EvidenceLevel | None:
        return level(build_answer_cover(top(), ClausePlan(clauses=clauses),
                                        pool(edges, anchors), None))

    one, two = clause("c1", ANCHOR), clause("c2", ANCHOR)
    assert levels(one, two, c1=("a",), c2=("b",)) == EvidenceLevel.COVERED
    # The search gave several nodes for the name: which one the question means is open.
    assert levels(one, two, c1=("a", "z"), c2=("b",)) == EvidenceLevel.PARTIAL
    # A name that was never found in the graph.
    assert levels(one, two, c1=("a",)) == EvidenceLevel.PARTIAL
    # A path cannot show absence or an order.
    for kind in (ClauseType.NEGATION_ABSENCE, ClauseType.AGGREGATION_ORDER):
        assert levels(one, clause("c2", kind), c1=("a",)) == EvidenceLevel.PARTIAL
        assert levels(clause("c2", kind)) == EvidenceLevel.TEXT_ONLY
        soft = clause("c2", kind, mode=ClauseMode.SOFT)
        assert levels(one, soft, c1=("a",)) == EvidenceLevel.COVERED
    assert levels(one, clause("c2", REL), c1=("a",)) == EvidenceLevel.COVERED


def test_the_cover_records_what_it_leaves_open() -> None:
    edges = (edge("e1", "x", "a"),)
    named = pool(edges, {"c1": ("a", "z")}).model_copy(update={"pool_nodes": tuple(
        WitnessNode(domain_id=i, element_id=i, projected_props={"name": n})
        for i, n in (("a", "Aspirin"), ("x", "Pain")))})
    plan = ClausePlan(clauses=(clause("c1", ANCHOR), clause("c2", ClauseType.NEGATION_ABSENCE)))
    for question, said in (("What does aspirin treat?", True), ("What do aspirins do?", False)):
        first, second = build_answer_cover(top(), plan, named, None, question).clauses
        assert (first.candidates, first.in_question) == (2, said)
        assert (second.status, second.in_question) == ("UNCHECKED", None)


def test_edges_a_cover_could_do_without_are_found() -> None:
    assert removable_edges(GOOD) == ()
    # x, m and a form a triangle, so any one of its edges can go; the edge to b cannot.
    paths = {"c1": ("a", ("e1",)), "c2": ("m", ("e2",)), "c3": ("a", ("e2", "e3")),
             "c4": ("b", ("e4",))}
    way = AnswerCover(
        answer="x",
        edges=(edge("e1", "x", "a"), edge("e2", "x", "m"), edge("e3", "m", "a"),
               edge("e4", "b", "x")),
        clauses=tuple(ClauseSupport(clause_id=c, status="PATH", anchor=a, path=p)
                      for c, (a, p) in paths.items()))
    assert removable_edges(way) == ("e1", "e2", "e3")


def test_a_path_has_at_most_three_edges() -> None:
    chain = tuple(edge(f"e{i}", a, b) for i, (a, b) in enumerate(
        [("x", "p"), ("p", "q"), ("q", "a"), ("a", "b")]))
    cover = cover_of(chain, c1=("a",), c2=("b",))
    assert [c.status for c in cover.clauses[:2]] == ["PATH", "MISSING"]


GOOD = cover_of((edge("e1", "x", "a"), edge("e2", "b", "x")), c1=("a",), c2=("b",))


@pytest.mark.parametrize("update", [
    {"edges": GOOD.edges[1:]}, {"nodes": GOOD.nodes[1:]}, {"answer": "a"},
    {"edges": (edge("e1", "x", "z"), GOOD.edges[1])},
    {"edges": (*GOOD.edges, edge("e7", "a", "b"))},
    {"clauses": (GOOD.clauses[0].model_copy(update={"anchor": "b"}), *GOOD.clauses[1:])},
    {"clauses": (GOOD.clauses[0].model_copy(update={"path": ()}), *GOOD.clauses[1:])},
    {"clauses": (GOOD.clauses[0].model_copy(update={"path": ("e1", "e1"), "anchor": "x"}),
                 *GOOD.clauses[1:])},
    {"clauses": (GOOD.clauses[0].model_copy(update={"path": (), "anchor": "x"}),
                 GOOD.clauses[1]), "edges": GOOD.edges[1:], "nodes": GOOD.nodes[1:]},
    {"clauses": (GOOD.clauses[0].model_copy(update={"status": "MISSING"}), *GOOD.clauses[1:])},
])
def test_tampered_covers_are_rejected(update: dict[str, Any]) -> None:
    assert check_cover(GOOD) == ()
    bad = GOOD.model_copy(update=update)
    assert check_cover(bad) and level(bad) == EvidenceLevel.NONE


def test_a_credited_clause_without_a_seen_path_is_read_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only along relation types the agent used, and only for clauses the ranking credited."""
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    alice, movie = client.element_id_for("a1"), client.element_id_for("m1")
    link = next(e for e in client.out_edges[alice] if e.rel_type == "DIRECTED")
    asked: list[str] = []
    real = client.execute_read_safe

    def read(cypher: str, params: Any = None, **kw: Any) -> Any:
        if "$goals" not in cypher:
            return real(cypher, params, **kw)
        asked.append(cypher)
        found = real("UNWIND $ids AS id MATCH ()-[r]->()", {"ids": []})
        found.rows.append({"gid": alice, "path": [link.edge_id]})
        return found

    monkeypatch.setattr(client, "execute_read_safe", read)
    plan = ClausePlan(clauses=(clause("c1", ANCHOR),))
    seen = pool((edge("e", "u", "v", "DIRECTED"),), {"c1": (alice,)})
    cover = build_answer_cover(top(movie, c1=True), plan, seen, client)
    assert [(c.status, c.source) for c in cover.clauses] == [("PATH", "READ")]
    assert (cover.edges[0].src, cover.edges[0].tgt) == (alice, movie)  # as stored, not as walked
    assert len(asked) == 1 and "[r1:`DIRECTED`]" in asked[0]
    assert check_cover(cover) == ()
    for mask, seen_pool in (({"c1": False}, seen), ({"c1": True}, pool((), {"c1": (alice,)}))):
        missing = build_answer_cover(top(movie, **mask), plan, seen_pool, client)
        assert missing.clauses[0].status == "MISSING" and len(asked) == 1


QUERY = ExecutedQuery(groups=(MatchGroup(
    node_labels={"m": "Movie"},
    edges=(EdgePattern(src="m", rel="r", tgt="p", rel_type="hasCast", direction="OUT",
                       tgt_label="Person"),),
    where=(Predicate(var="p", prop="name", op="=", value="Ann Lee"),
           Predicate(var="m", prop="year", op=">", value=1990))),))
QUESTION = "Which movies after 1990 have Ann Lee in the cast?"


def test_clauses_take_one_part_each() -> None:
    plan = ClausePlan(clauses=(
        clause("a", ANCHOR, "Ann Lee"), clause("r", REL, "movie has cast"),
        clause("y", ClauseType.ATTRIBUTE_PREDICATE, "after 1990"),
        clause("s", REL, "soft", ClauseMode.SOFT)))
    match = match_question(QUERY, plan, QUESTION, lambda a, b: 2)
    assert {c.clause_id: c.part for c in match.clauses} == {
        "a": "p.name = 'Ann Lee'", "r": "(m)-[hasCast]-(p)", "y": "m.year > 1990"}
    assert match.complete and [c.relation_ambiguous for c in match.clauses] == [False, True, False]
    two = ClausePlan(clauses=(clause("r1", REL), clause("r2", REL)))
    assert [c.part is None for c in match_question(QUERY, two, QUESTION).clauses] == [False, True]


def test_missing_kinds_are_unmatched() -> None:
    plan = ClausePlan(clauses=(clause("n", ClauseType.NEGATION_ABSENCE),
                               clause("o", ClauseType.AGGREGATION_ORDER)))
    assert all(c.part is None for c in match_question(QUERY, plan, QUESTION).clauses)
    rich = QUERY.model_copy(update={
        "aggregate": Aggregate(fn="COUNT", name="n", var="m"), "sort": SortKey(column="n"),
        "groups": (*QUERY.groups, MatchGroup(node_labels={"q": "Movie"}, where=(
            Predicate(var="q", prop="end", op="IS_NULL"),)))})
    assert match_question(rich, plan, QUESTION).complete


def test_literals_are_compared_in_both_directions() -> None:
    plan = ClausePlan(clauses=(clause("a", ANCHOR, "Ann Lee"),))
    match = match_question(QUERY, plan, 'Which 3 movies have "Bo Li" in the cast?')
    assert match.unused_literals == ("Bo Li", "3")
    assert match.foreign_constants == ("Ann Lee", "1990")
    assert match.clauses[0].part is None and not match.complete
    # A word inside another word is not a mention.
    assert match_question(QUERY, plan, "Did Joann Leeds act after 1990?").foreign_constants == (
        "Ann Lee",)


def test_the_check_command(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                           monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.jsonl"

    def run(cover: AnswerCover) -> int:
        record = json.loads(with_evidence_level(artifact(cover)).to_jsonl())
        path.write_text(json.dumps({"request": {"query_id": "q1"}, "final_artifact": record}))
        monkeypatch.setattr(sys, "argv", ["check_artifact.py", str(path)])
        return check_artifact.main()

    assert run(GOOD) == 0
    assert "1 artifacts, 0 fail a check; COVERED 1" in capsys.readouterr().out
    assert run(GOOD.model_copy(update={"edges": GOOD.edges[1:]})) == 1
    assert "q1: NONE\n  FAIL level 1" in capsys.readouterr().out
