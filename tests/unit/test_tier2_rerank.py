"""Tier-2 WitnessRank reads like a reranker: short keys, names, relations and descriptions.

The original prompt was a JSON dump keyed by 40-character element ids, with only the
projected `name`/`id` props of each witness: STaRK questions are decided by node text
('marked by enlarged liver and spleen ...'), which never reached the reranker.
"""

from __future__ import annotations

import json
from typing import Any

from tests.fixtures.budgets import legacy_budget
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


def _rerank(reply: dict[str, Any], n: int = 3) -> tuple[str, ...]:
    backend, _ = _backend(reply)
    eids = tuple(f"4:s:d{i}" for i in range(1, n + 1))
    return backend.rerank_listwise(query="q", prompt="p", candidate_element_ids=eids,
                                   prompt_hash="h").ranked_element_ids


def test_candidate_numbers_under_ranked_element_ids_are_read_as_keys() -> None:
    # The system message names `ranked_element_ids` while the prompt shows only [1..M]; models
    # that follow the system message (Qwen3-32B, Llama-3.1-8B) answer with candidate numbers.
    # These used to be dropped, silently keeping the Tier-1 order.
    assert _rerank({"ranked_element_ids": [3, 1, 2], "rationales": {"3": "x"}}) == (
        "4:s:d3", "4:s:d1", "4:s:d2")
    assert _rerank({"ranked_element_ids": ["2", "[3]"]}) == ("4:s:d2", "4:s:d3", "4:s:d1")


def test_unmappable_ids_still_fall_back_to_tier1_order() -> None:
    assert _rerank({"ranked_element_ids": ["Tangier disease", 0, 9]}) == (
        "4:s:d1", "4:s:d2", "4:s:d3")
    # A real element id wins over a number; duplicates are dropped.
    assert _rerank({"ranked_element_ids": ["4:s:d2", 2, 3]}) == ("4:s:d2", "4:s:d3", "4:s:d1")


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
        budget=legacy_budget(max_steps=6, witness_rerank_mode="llm_listwise"),
        tier2_reranker=backend,
    )
    res = orch.run(QueryRequest(query_id="q", query="Which cancelled project does Alice lead?",
                                output_mode=OutputMode.RANKED_ENTITIES),
                   clause_plan=_make_two_clause_plan())
    prompt = rerank_llm.calls[0]["messages"][-1]["content"]
    assert "Cancelled project" in prompt and "BridgeBeta also connects Alice" in prompt
    assert len(res.artifact.ranked_candidates) == 3


def test_system_message_asks_for_the_prompts_numbers_only() -> None:
    # The old system message asked for `ranked_element_ids` plus optional rationales while the
    # prompt asks for {"ranking": [numbers]}; some calls then wrote long explanations
    # (p90 latency 8.3 s vs 2.1 s on a 300-call STaRK val replay, same rankings).
    backend, llm = _backend({"ranking": [1]})
    backend.rerank_listwise(query="q", prompt="p", candidate_element_ids=("4:s:d1",),
                            prompt_hash="h")
    system = llm.calls[0]["messages"][0]["content"]
    assert '"ranking"' in system
    assert "rationale" not in system and "ranked_element_ids" not in system


def _diamond_rerank(budget: AgentBudgetConfig) -> tuple[str, Any]:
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
    backend, rerank_llm = _backend({"ranking": [1]})
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-agent"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=budget, tier2_reranker=backend,
    )
    res = orch.run(QueryRequest(query_id="q", query="Which cancelled project does Alice lead?",
                                output_mode=OutputMode.RANKED_ENTITIES),
                   clause_plan=_make_two_clause_plan())
    return rerank_llm.calls[0]["messages"][-1]["content"], res


def test_tier2_top_m_sets_how_many_candidates_the_reranker_sees() -> None:
    prompt, res = _diamond_rerank(
        legacy_budget(max_steps=6, witness_rerank_mode="llm_listwise", tier2_top_m=2))
    assert "[1]" in prompt and "[2]" in prompt and "[3]" not in prompt
    # Candidates past the window keep their Tier-1 place below the reranked ones.
    assert len(res.artifact.ranked_candidates) == 3
    prompt, _ = _diamond_rerank(
        legacy_budget(max_steps=6, witness_rerank_mode="llm_listwise", tier2_top_m=15))
    assert "[3]" in prompt


def test_tier2_top_m_defaults_to_the_closure_ranked_list() -> None:
    # 25 = the closure's ranked list, set 2026-12-17 (docs/quality_step1.md); 40 (= closure_top_k)
    # with the 8192-token prompt since 2026-12-21 (docs/round6_notes.md §8.1).
    from witness_rag.runtime.experiment import PhaseAConfig

    assert AgentBudgetConfig().tier2_top_m == 40
    assert PhaseAConfig.model_fields["tier2_top_m"].default == 40
    assert AgentBudgetConfig().tier2_top_m == AgentBudgetConfig().closure_top_k


def test_clause_evidence_lists_the_conditions_a_witness_does_not_meet() -> None:
    partial = _cand("d3", "Some other disease", 3).model_copy(
        update={"clause_satisfaction_mask": {"c1": True, "c2": False}})
    full = _CANDS[0].model_copy(update={"clause_satisfaction_mask": {"c1": True, "c2": True}})
    descs = {"c1": "linked to APOA1", "c2": "causes orange tonsils"}
    prompt, _, _ = build_listwise_rerank_prompt(
        query="q", candidates=(full, partial), clause_descriptions=descs)
    blocks = prompt.split("\n[")[1:]  # [0] is the header
    assert "graph evidence: meets every condition" in blocks[0]
    assert "graph evidence: not shown to meet: " in blocks[1]
    assert "causes orange tonsils" in blocks[1] and "linked to APOA1" not in blocks[1]
    plain, _, _ = build_listwise_rerank_prompt(query="q", candidates=(full, partial))
    assert "graph evidence" not in plain


def test_tier2_clause_evidence_flag_reaches_the_prompt() -> None:
    off, _ = _diamond_rerank(legacy_budget(max_steps=6, witness_rerank_mode="llm_listwise"))
    on, _ = _diamond_rerank(legacy_budget(
        max_steps=6, witness_rerank_mode="llm_listwise", tier2_clause_evidence=True))
    assert "graph evidence" not in off and "graph evidence" in on
