"""Port of the ARK agent (Polonuer et al., 2026): tools, answer list, vote fusion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.unit.test_stark_protocol import _docs
from witness_rag.baselines.ark_agent import (
    ArkAgentBaseline,
    ArkGraph,
    build_ark_graph,
    fuse_by_votes,
)
from witness_rag.baselines.stark_protocol import StarkProtocolIndex, build_protocol_index
from witness_rag.contracts.clauses import OutputMode, QueryRequest
from witness_rag.llm.adapter import LLMResponse, TokenAccounting
from witness_rag.vector.faiss_mmap import DeterministicHashEmbedder


@pytest.fixture()
def graph(tmp_path: Path) -> ArkGraph:
    build_protocol_index(_docs(), tmp_path / "idx", embedder=DeterministicHashEmbedder(dim=16))
    build_ark_graph(_docs(), tmp_path / "ark")
    return ArkGraph(tmp_path / "ark", StarkProtocolIndex(tmp_path / "idx"))


def _calls(*calls: tuple[str, dict[str, Any]]) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=tuple(
            {"id": f"c{i}", "type": "function",
             "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)
        ),
        usage=TokenAccounting(prompt_tokens=10, completion_tokens=5),
        model_id="mock",
        finish_reason="tool_calls",
    )


class _LLM:
    """Replies per trajectory; repeats the last one."""

    model_id = "mock"

    def __init__(self, *scripts: list[LLMResponse]) -> None:
        self.scripts = scripts
        self.seen: list[dict[str, Any]] = []
        self.turn = [0] * len(scripts)

    def generate(self, messages: Any, **kw: Any) -> LLMResponse:
        t = kw["trajectory_idx"]
        self.seen.append({"messages": [dict(m) for m in messages], **kw})
        script = self.scripts[t]
        resp = script[min(self.turn[t], len(script) - 1)]
        self.turn[t] += 1
        return resp


def _req() -> QueryRequest:
    return QueryRequest(query_id="q", query="Which gene does aspirin target?",
                        output_mode=OutputMode.RANKED_ENTITIES)


def test_neighbourhood_is_ranked_by_the_query_and_filtered(graph: ArkGraph) -> None:
    everything = graph.neighborhood(0, query=None, node_type=None, edge_type=None, k=20)
    assert {h.idx for h in everything} == {1, 2, 3}
    ranked = graph.neighborhood(0, query="PTGS2", node_type=None, edge_type=None, k=20)
    assert ranked[0].idx == 2
    typed = graph.neighborhood(0, query=None, node_type="disease", edge_type=None, k=20)
    assert [h.idx for h in typed] == [3]
    by_edge = graph.neighborhood(0, query=None, node_type=None, edge_type="target", k=20)
    assert {h.idx for h in by_edge} == {1, 2}
    assert len(graph.neighborhood(0, query=None, node_type=None, edge_type=None, k=1)) == 1


def test_answers_keep_the_order_they_were_added_and_survive_the_step_limit(
    graph: ArkGraph,
) -> None:
    add = _calls(("add_to_answer", {"answer_nodes": [{"node_index": 2, "reasoning": "x"},
                                                     {"node_index": 1, "reasoning": "y"}]}))
    look = _calls(("search_in_graph", {"query": "aspirin"}))
    llm = _LLM([look, add, add, look])
    agent = ArkAgentBaseline(llm, graph, db_snapshot_id="s", max_steps=5, temperature=0.7)
    res = agent.run(_req(), n_agents=1)
    assert res.ranked_candidates == (2, 1)
    assert res.steps_used == 5
    assert {c["temperature"] for c in llm.seen} == {0.7}


def test_unknown_nodes_are_refused_and_finish_ends_the_run(graph: ArkGraph) -> None:
    llm = _LLM([
        _calls(("add_to_answer", {"answer_nodes": [{"node_index": 99}, {"node_index": 3}]})),
        _calls(("finish", {})),
    ])
    res = ArkAgentBaseline(llm, graph, db_snapshot_id="s").run(_req(), n_agents=1)
    assert res.ranked_candidates == (3,)
    assert res.steps_used == 2


def test_votes_come_first_then_the_earliest_position() -> None:
    assert fuse_by_votes([[5, 7, 1], [9, 7], [7, 5]]) == (7, 5, 9, 1)
    assert fuse_by_votes([[], [4]]) == (4,)


def test_three_agents_run_and_are_fused(graph: ArkGraph) -> None:
    def script(*ids: int) -> list[LLMResponse]:
        return [_calls(("add_to_answer", {"answer_nodes": [{"node_index": i} for i in ids]}),
                       ("finish", {}))]
    llm = _LLM(script(1), script(3, 2), script(2))
    res = ArkAgentBaseline(llm, graph, db_snapshot_id="s").run(_req(), n_agents=3)
    assert res.ranked_candidates == (2, 1, 3)
    assert res.n_trajectories == 3 and res.steps_used == 3
    assert res.metadata["agent_answers"] == [[1], [3, 2], [2]]


def test_old_tool_results_are_dropped_when_the_prompt_is_too_long(graph: ArkGraph) -> None:
    look = _calls(("search_in_graph", {"query": "aspirin pain PTGS1", "size": 4}))
    llm = _LLM([look])
    agent = ArkAgentBaseline(
        llm, graph, db_snapshot_id="s", max_steps=12,
        token_counter=lambda t: len(t.split()), max_prompt_tokens=1700,
    )
    agent.run(_req(), n_agents=1)
    last = llm.seen[-1]["messages"]
    assert any("omitted" in str(m["content"]) for m in last if m["role"] == "tool")
    assert "omitted" not in str(last[-1]["content"])


def test_graph_files_round_trip(graph: ArkGraph) -> None:
    assert graph.name(1) == "PTGS1" and graph.node_type(1) == "gene/protein"
    assert graph.node_types == ("disease", "drug", "gene/protein")
    assert graph.edge_types == ("indication", "ppi", "target")
    assert isinstance(graph.indptr, np.ndarray)
