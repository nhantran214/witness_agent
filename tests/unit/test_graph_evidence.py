"""Round 11 graph evidence (docs/superpowers/specs/2026-12-24-round11-graph-evidence-design.md §4).

G1 re-sorts the ranker's first K candidates by how many node names of the question each one is
directly connected to. The rule reads the question and the graph only, never the LLM.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _anchor_alice_args,
    _make_diamond_components,
    _tool_call_step,
)
from tests.unit.test_quality_step1 import _ACTIVE_PROJECTS
from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.contracts.graph_evidence import GraphCandidate, GraphLink
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.contracts.witness import (
    CompletionStatus,
    EvidenceEdge,
    RankedCandidate,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.runtime.experiment import PhaseAConfig
from witness_rag.witness import graph_evidence
from witness_rag.witness.graph_evidence import (
    GraphEvidenceReranker,
    MentionIndex,
    rerank_by_evidence,
)

# ---------------------------------------------------------------------------
# Names of the question
# ---------------------------------------------------------------------------


def _index(*names: str) -> MentionIndex:
    return MentionIndex.from_rows((f"e{i}", n) for i, n in enumerate(names))


@pytest.mark.parametrize(
    ("names", "question", "expected"),
    [
        (("lung", "lung cancer"), "Which gene causes lung cancer?", {"e1": "lung cancer"}),
        (("bronchodilator",), "Which bronchodilators are safe?", {"e0": "bronchodilator"}),
        (("diabetes",), "Is it diabetes?", {"e0": "diabetes"}),
        (("beta-carotene",), "What contains beta carotene?", {"e0": "beta carotene"}),
        (("beta carotene",), "What contains Beta-Carotene?", {"e0": "beta carotene"}),
        (("was", "p53"), "What was p53?", {"e1": "p53"}),
        (("EGFR", "egfr"), "What binds EGFR?", {"e0": "egfr", "e1": "egfr"}),
        (("aspirin",), "Nothing here", {}),
        ((), "aspirin", {}),
        (("aspirin",), "", {}),
    ],
)
def test_find_names(names: tuple[str, ...], question: str, expected: dict[str, str]) -> None:
    assert _index(*names).find(question) == expected


def test_non_text_and_very_short_names_are_ignored() -> None:
    index = MentionIndex.from_rows([("a", None), ("b", 12), ("c", "p5"), ("d", "--")])  # type: ignore[list-item]
    assert index.find("p5 12 --") == {}


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------


def _cands(n: int) -> tuple[RankedCandidate, ...]:
    return tuple(
        RankedCandidate(domain_id=f"d{i}", element_id=f"c{i}", score=1.0 / i, rank=i, tier2_rank=i)
        for i in range(1, n + 1)
    )


def _edge(mention: str, node: str = "m", edge: str = "r") -> EvidenceEdge:
    return EvidenceEdge(mention=mention, mention_element_id=node, rel_type="R", edge_id=edge)


def _ids(ranked: tuple[RankedCandidate, ...]) -> list[str]:
    return [c.element_id for c in ranked]


def test_more_names_win_and_ranks_are_renumbered() -> None:
    out = rerank_by_evidence(
        _cands(4), {"c1": [_edge("x")], "c3": [_edge("x"), _edge("y")]}, k=5
    )
    assert _ids(out) == ["c3", "c1", "c2", "c4"]
    assert [c.rank for c in out] == [1, 2, 3, 4]
    assert out[0].tier2_rank == 3  # the LLM's own order stays readable


def test_ties_keep_the_llm_order_and_the_input_is_returned_unchanged() -> None:
    ranked = _cands(3)
    assert rerank_by_evidence(ranked, {c: [_edge("x")] for c in ("c1", "c2", "c3")}, k=5) == ranked
    assert rerank_by_evidence(ranked, {}, k=5) == ranked
    assert rerank_by_evidence((), {}, k=5) == ()


def test_several_edges_or_nodes_of_one_name_count_once() -> None:
    evidence = {"c2": [_edge("egfr", "gene", "r1"), _edge("egfr", "disease", "r2")],
                "c1": [_edge("egfr", "gene", "r3")]}
    assert _ids(rerank_by_evidence(_cands(2), evidence, k=5)) == ["c1", "c2"]


def test_candidates_after_k_never_move() -> None:
    evidence = {"c6": [_edge("x"), _edge("y")], "c5": [_edge("x")]}
    assert _ids(rerank_by_evidence(_cands(7), evidence, k=5)) == [
        "c5", "c1", "c2", "c3", "c4", "c6", "c7"]


def test_reranker_ignores_the_candidate_itself_and_asks_once_for_the_head() -> None:
    calls: list[tuple[list[str], list[str]]] = []

    def edges(left: Any, right: Any, *, limit: int) -> list[tuple[str, str, str, str]]:
        calls.append((list(left), list(right)))
        assert limit == len(left) * len(right)
        return [("c2", "c2", "SELF", "r0"), ("c1", "m", "R", "r1")]

    rerank = GraphEvidenceReranker({"c2": "aspirin", "m": "asthma"}, edges, k=2)
    assert _ids(rerank(_cands(3))) == ["c1", "c2", "c3"]
    assert calls == [(["c1", "c2"], ["c2", "m"])]
    assert [e.mention for e in rerank.evidence_for("c1")] == ["asthma"]
    assert rerank.evidence_for("c2") == ()
    assert rerank.note is None


def test_reranker_without_names_asks_nothing() -> None:
    def edges(*_: Any, **__: Any) -> Any:
        raise AssertionError("no query expected")

    ranked = _cands(3)
    assert GraphEvidenceReranker({}, edges, k=5)(ranked) == ranked
    assert GraphEvidenceReranker({"m": "x"}, edges, k=5)(()) == ()


# ---------------------------------------------------------------------------
# Inside the agent
# ---------------------------------------------------------------------------

_ALL_PROJECTS = [
    _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"]), call_id="t1"),
    _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
         "target_label": "Project", "clause_ids": ["c2"]},
        call_id="t2",
    ),
    _tool_call_step(
        "SUBMIT_WITNESS", {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
        call_id="t3",
    ),
]
# NoiseProj (n3) is led by Alice and NoiseOne; the Bridge projects only by Alice.
_QUESTION = "Which project is led by both Alice and NoiseOne?"


def _run(script: list[Any], question: str = _QUESTION, *, client_patch: Any = None,
         **budget: Any) -> tuple[Any, Any]:
    from tests.unit.test_agent_orchestrator import _make_two_clause_plan

    client, executor, verifier, snapshot_id = _make_diamond_components()
    if client_patch is not None:
        client_patch(client)
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-g1"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(**{"max_steps": 10, "anchor_completion": False, **budget}),
    )
    req = QueryRequest(query_id="q", query=question, output_mode=OutputMode.RANKED_ENTITIES)
    return orch.run(req, clause_plan=_make_two_clause_plan()), client


def _domain_ids(res: Any) -> list[Any]:
    return [c.domain_id for c in res.artifact.ranked_candidates]


def _dump(res: Any) -> dict[str, Any]:
    return res.artifact.model_dump(mode="json")  # type: ignore[no-any-return]


def test_better_connected_answer_moves_first_with_its_own_witness() -> None:
    base, _ = _run(_ALL_PROJECTS)
    res, client = _run(_ALL_PROJECTS, graph_evidence_rerank=5)
    assert _domain_ids(base) == ["b1", "b2", "n3"]
    assert _domain_ids(res) == ["n3", "b1", "b2"]
    top = res.artifact.ranked_candidates[0]
    assert res.artifact.witness_subgraph == top.witness_slice
    assert top.element_id in {n.element_id for n in res.artifact.witness_subgraph.nodes}
    assert res.artifact.minimality_audit.passed
    # It was in the verified submission, so the answer keeps its status.
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    evidence = res.artifact.graph_evidence
    assert {(e.mention, e.mention_element_id, e.rel_type) for e in evidence} == {
        ("alice", client.element_id_for("a1"), "LEADS"),
        ("noiseone", client.element_id_for("n1"), "LEADS"),
    }
    for e in evidence:  # every evidence edge exists and touches the answer
        edge = client.edges_by_id[e.edge_id]
        assert {edge.src_eid, edge.dst_eid} == {top.element_id, e.mention_element_id}
    assert "GRAPH_EVIDENCE: rank 3 -> 1 (2 names)" in res.trace.error_diagnostics
    assert res.llm_turns == base.llm_turns


def test_flag_off_changes_nothing() -> None:
    res, _ = _run(_ALL_PROJECTS)
    assert res.artifact.graph_evidence == ()
    assert not any("GRAPH_EVIDENCE" in d for d in res.trace.error_diagnostics)


def test_no_name_in_the_question_keeps_the_artifact() -> None:
    base, _ = _run(_ALL_PROJECTS, "Which one?")
    res, _ = _run(_ALL_PROJECTS, "Which one?", graph_evidence_rerank=5)
    assert _dump(res) == _dump(base)


def test_unchanged_top_still_shows_its_evidence() -> None:
    res, _ = _run(_ALL_PROJECTS, "Which project of Alice?", graph_evidence_rerank=5)
    assert _domain_ids(res) == ["b1", "b2", "n3"]
    assert [e.mention for e in res.artifact.graph_evidence] == ["alice"]
    assert not any(d.startswith("GRAPH_EVIDENCE: rank") for d in res.trace.error_diagnostics)


@pytest.mark.parametrize("method", ["edges_between", "name_index"])
def test_a_failed_read_keeps_the_order_and_leaves_a_note(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graph_evidence, "_INDEXES", {})  # the name index is cached per snapshot

    def patch(client: Any) -> None:
        def boom(*_: Any, **__: Any) -> Any:
            raise RuntimeError("bolt down")

        setattr(client, method, boom)

    base, _ = _run(_ALL_PROJECTS)
    res, _ = _run(_ALL_PROJECTS, client_patch=patch, graph_evidence_rerank=5)
    assert _dump(res) == _dump(base)
    assert any(d.startswith("GRAPH_EVIDENCE_ERROR: RuntimeError")
               for d in res.trace.error_diagnostics)


def test_a_top_outside_the_submitted_pool_is_reported_as_relaxed() -> None:
    # The agent submits only the active projects; NoiseProj joins through anchor_completion.
    res, _ = _run(_ACTIVE_PROJECTS, anchor_completion=True, graph_evidence_rerank=5)
    assert _domain_ids(res)[0] == "n3"
    assert res.artifact.completion_status == CompletionStatus.PARTIAL_RELAXED
    assert res.artifact.clause_proofs.unverified_clauses
    assert len(res.artifact.graph_evidence) == 2


def test_fallback_answers_are_sorted_too() -> None:
    # No SUBMIT_WITNESS before the step budget runs out: the fallback closure ranks the pool.
    base, _ = _run(_ALL_PROJECTS[:2], max_steps=2)
    res, _ = _run(_ALL_PROJECTS[:2], max_steps=2, graph_evidence_rerank=5)
    assert base.artifact.completion_status == CompletionStatus.PARTIAL_BUDGET_EXHAUSTED
    assert res.artifact.completion_status == base.artifact.completion_status
    assert _domain_ids(base)[0] == "b1" and _domain_ids(res)[0] == "n3"
    assert {e.mention for e in res.artifact.graph_evidence} == {"alice", "noiseone"}


# ---------------------------------------------------------------------------
# G2: one candidate found through the graph
# ---------------------------------------------------------------------------

_G2 = {"graph_evidence_rerank": 5, "graph_evidence_candidates": True}


def test_unique_node_with_more_names_becomes_first_as_a_relaxed_answer() -> None:
    # The agent submits only BridgeAlpha and BridgeBeta; NoiseProj has both names of the question.
    base, _ = _run(_ACTIVE_PROJECTS)
    res, client = _run(_ACTIVE_PROJECTS, **_G2)
    assert _domain_ids(base) == ["b1", "b2"] and _domain_ids(res) == ["n3", "b1", "b2"]
    top = res.artifact.ranked_candidates[0]
    assert [c.rank for c in res.artifact.ranked_candidates] == [1, 2, 3]
    assert top.clause_satisfaction_mask == {"c1": False, "c2": False}
    assert res.artifact.completion_status == CompletionStatus.PARTIAL_RELAXED
    assert set(res.artifact.clause_proofs.unverified_clauses) == {"c1", "c2"}
    assert res.artifact.clause_proofs.positive_bindings == ()  # it proves no clause
    witness = res.artifact.witness_subgraph
    assert {n.domain_id for n in witness.nodes} == {"n3", "a1", "n1"}
    assert witness == top.witness_slice and len(witness.edges) == 2
    for e in witness.edges:
        real = client.edges_by_id[e.edge_id]
        assert (e.src, e.tgt, e.rel_type) == (real.src_eid, real.dst_eid, real.rel_type)
    assert res.artifact.minimality_audit.passed
    assert {e.mention for e in res.artifact.graph_evidence} == {"alice", "noiseone"}
    assert "GRAPH_CANDIDATE: +1 node ranks first (2 names)" in res.trace.error_diagnostics
    assert res.llm_turns == base.llm_turns


@pytest.mark.parametrize(
    "question",
    [
        "Which project of Alice?",  # one name only
        "Which project of Alice won the TargetPrize?",  # the first answer has both names
    ],
)
def test_no_candidate_is_added_without_a_strictly_better_node(question: str) -> None:
    g1, _ = _run(_ACTIVE_PROJECTS, question, graph_evidence_rerank=5)
    g2, _ = _run(_ACTIVE_PROJECTS, question, **_G2)
    assert _dump(g2) == _dump(g1)


def _g2_reranker(rows: list[Any], *, edges: list[Any] | None = None) -> GraphEvidenceReranker:
    return GraphEvidenceReranker(
        {"m1": "alice", "m2": "bob"}, lambda *_, **__: edges or [], k=5,
        common_neighbours=lambda *_, **__: rows,
    )


def _hit(eid: str, *mentions: tuple[str, str]) -> GraphCandidate:
    return GraphCandidate(
        node=WitnessNode(domain_id=eid, element_id=eid, labels=("Project",)),
        links=tuple(
            GraphLink(
                mention=name,
                node=WitnessNode(domain_id=nid, element_id=nid, labels=("Person",)),
                edge=WitnessEdge(edge_id=f"{nid}-{eid}", src=nid, tgt=eid, rel_type="LEADS"),
            )
            for nid, name in mentions
        ),
    )


def _labelled(n: int) -> tuple[RankedCandidate, ...]:
    return tuple(
        c.model_copy(update={"witness_slice": WitnessSubgraph(nodes=(
            WitnessNode(domain_id=c.domain_id, element_id=c.element_id, labels=("Project",)),))})
        for c in _cands(n)
    )


_BOTH = (("m1", "alice"), ("m2", "bob"))


def test_two_equally_connected_nodes_change_nothing() -> None:
    rerank = _g2_reranker([_hit("x", *_BOTH), _hit("y", *_BOTH)])
    assert _ids(rerank(_labelled(2))) == ["c1", "c2"]


def test_a_ranked_node_moves_up_with_its_own_witness_instead_of_being_added() -> None:
    ranked = _labelled(7)
    out = _g2_reranker([_hit("c7", *_BOTH)])(ranked)
    assert _ids(out) == ["c7", "c1", "c2", "c3", "c4", "c5", "c6"]
    assert out[0].witness_slice == ranked[6].witness_slice


def test_a_name_with_two_nodes_needs_one_edge_in_the_witness_but_shows_both() -> None:
    rerank = _g2_reranker([_hit("x", ("m1", "alice"), ("m1b", "alice"), ("m2", "bob"))])
    top = rerank(_labelled(1))[0]
    assert [e.edge_id for e in top.witness_slice.edges] == ["m1-x", "m2-x"]
    assert len(rerank.evidence_for("x")) == 3


def test_failed_candidate_search_keeps_the_g1_order() -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("bolt down")

    rerank = GraphEvidenceReranker(
        {"m1": "alice", "m2": "bob"}, lambda *_, **__: [("c2", "m1", "R", "e")], k=5,
        common_neighbours=boom,
    )
    assert _ids(rerank(_labelled(2))) == ["c2", "c1"]
    assert "GRAPH_EVIDENCE_ERROR: RuntimeError" in (rerank.note or "")


def test_fixture_search_skips_hubs_and_other_labels() -> None:
    client, *_ = _make_diamond_components()
    names = {client.element_id_for("a1"): "alice", client.element_id_for("n1"): "noiseone"}
    found = client.common_neighbours(names, ("Project",), hub_cap=5000)
    assert [c.node.domain_id for c in found] == ["n3"]
    assert client.common_neighbours(names, ("Project",), hub_cap=2) == []  # Alice has 5 neighbours
    assert client.common_neighbours(names, ("Movie",), hub_cap=5000) == []


def test_candidates_need_the_rerank_flag() -> None:
    with pytest.raises(ValueError, match="graph_evidence_rerank"):
        AgentBudgetConfig(graph_evidence_rerank=0, graph_evidence_candidates=True)


def test_flags_default_on_for_rankings() -> None:
    """On since 2026-12-24: passed every pre-registered gate on four LLMs (round11_notes §5)."""
    for flag, on, off in (("graph_evidence_rerank", 5, 0),
                          ("graph_evidence_candidates", True, False)):
        assert getattr(AgentBudgetConfig(), flag) == on
        assert PhaseAConfig.model_fields[flag].default == on
        assert getattr(legacy_budget(), flag) == off
