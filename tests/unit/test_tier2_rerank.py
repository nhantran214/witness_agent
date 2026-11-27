"""Tier-2 WitnessRank reads like a reranker: short keys, names, relations and descriptions.

The original prompt was a JSON dump keyed by 40-character element ids, with only the
projected `name`/`id` props of each witness: STaRK questions are decided by node text
('marked by enlarged liver and spleen ...'), which never reached the reranker.
"""

from __future__ import annotations

import json
from typing import Any

from tests.unit.test_agent_orchestrator import (
    _anchor_alice_args,
    _make_diamond_components,
    _make_two_clause_plan,
    _tool_call_step,
)
from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.contracts.witness import (
    RankedCandidate,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.llm.adapter import CachedListwiseRerankerBackend, DeterministicMockLLMAdapter
from witness_rag.witness.witness_rank import build_listwise_rerank_prompt


def _cand(did: str, name: str, rank: int) -> RankedCandidate:
    anchor = WitnessNode(domain_id="g1", element_id="4:s:g1", labels=("gene",),
                         projected_props={"name": "APOA1"})
    node = WitnessNode(domain_id=did, element_id=f"4:s:{did}", labels=("disease",),
                       projected_props={"name": name})
    return RankedCandidate(
        domain_id=did, element_id=f"4:s:{did}", score=1.0 / rank, rank=rank,
        witness_slice=WitnessSubgraph(
            nodes=(anchor, node),
            edges=(WitnessEdge(edge_id=f"5:s:{did}", src="4:s:g1", tgt=f"4:s:{did}",
                               rel_type="ASSOCIATED_WITH"),),
        ),
        clause_satisfaction_mask={"c1": True}, tier1_score=1.0 / rank,
    )


_CANDS = (_cand("d1", "pediatric hepatocellular carcinoma", 1), _cand("d2", "Tangier disease", 2))
_DESC = {"4:s:d2": "Tangier disease: severe reduction of HDL, enlarged orange tonsils"}


def test_prompt_shows_short_keys_names_relations_and_descriptions() -> None:
    prompt, _, packed = build_listwise_rerank_prompt(
        query="Which APOA1 disease causes orange tonsils?", candidates=_CANDS,
        descriptions=_DESC,
    )
    assert packed == ("4:s:d1", "4:s:d2")
    assert "[1]" in prompt and "[2]" in prompt
    assert "Tangier disease" in prompt and "enlarged orange tonsils" in prompt
    assert "APOA1 -[ASSOCIATED_WITH]->" in prompt
    assert '"ranking"' in prompt
    # Graph text stays fenced as untrusted data; element ids are not shown to the model.
    assert "<untrusted_graph_data>" in prompt and "4:s:d2" not in prompt


def _backend(reply: dict[str, Any]) -> tuple[CachedListwiseRerankerBackend,
                                             DeterministicMockLLMAdapter]:
    llm = DeterministicMockLLMAdapter(script=[{"content": json.dumps(reply)}], model_id="m")
    return CachedListwiseRerankerBackend(llm, db_snapshot_id="s"), llm


def test_backend_maps_ranking_keys_back_to_element_ids() -> None:
    backend, _ = _backend({"ranking": [2, 1]})
    verdict = backend.rerank_listwise(query="q", prompt="p",
                                      candidate_element_ids=("4:s:d1", "4:s:d2"),
                                      prompt_hash="h")
    assert verdict.ranked_element_ids == ("4:s:d2", "4:s:d1")


def test_backend_still_accepts_element_ids() -> None:
    backend, _ = _backend({"ranked_element_ids": ["4:s:d2"]})
    verdict = backend.rerank_listwise(query="q", prompt="p",
                                      candidate_element_ids=("4:s:d1", "4:s:d2"),
                                      prompt_hash="h")
    assert verdict.ranked_element_ids == ("4:s:d2", "4:s:d1")


def test_orchestrator_rerank_prompt_carries_node_descriptions() -> None:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    script = [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"])),
        _tool_call_step("TYPED_EXPAND", {"source_handle": "p_1", "rel_type": "LEADS",
                                         "direction": "OUT", "target_label": "Project",
                                         "clause_ids": ["c2"]}, call_id="call_2"),
        _tool_call_step("SUBMIT_WITNESS", {"target_handle": "p_2",
                                           "claimed_clause_ids": ["c1", "c2"]},
                        call_id="call_3"),
    ]
    backend, rerank_llm = _backend({"ranking": [2, 1, 3]})
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-agent"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=AgentBudgetConfig(max_steps=6, witness_rerank_mode="llm_listwise"),
        tier2_reranker=backend,
    )
    res = orch.run(QueryRequest(query_id="q", query="Which cancelled project does Alice lead?",
                                output_mode=OutputMode.RANKED_ENTITIES),
                   clause_plan=_make_two_clause_plan())
    prompt = rerank_llm.calls[0]["messages"][-1]["content"]
    assert "Cancelled project" in prompt and "BridgeBeta also connects Alice" in prompt
    assert len(res.artifact.ranked_candidates) == 3
