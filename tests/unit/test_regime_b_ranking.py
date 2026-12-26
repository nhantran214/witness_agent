"""Regime B ranking: every final candidate is scored against the question, and an empty answer
in RANKED_ENTITIES degrades to a relaxed ranking instead of an empty list.

STaRK-PRIME val iter16: only 19/100 trajectories called SCORE_SEMANTIC, so most final pools
tied on score and were ordered by domain_id; 37/100 queries ended empty although every STaRK
question has an answer, and gold sat in an intermediate pool in 17 of them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _anchor_alice_args,
    _make_diamond_components,
    _tool_call_step,
)
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    DomainId,
)
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter

# Question similarity of the three projects Alice leads (b1, b2, n3).
_SCORES: dict[DomainId, float] = {"b1": 0.10, "b2": 0.50, "n3": 0.90}


class _FixedEmbedder:
    model_id = "fixed"
    dim = 4

    def encode(self, texts: list[str], *, is_query: bool = False,
               batch_size: int = 64) -> NDArray[np.float32]:
        del is_query, batch_size
        return np.ones((len(texts), self.dim), dtype=np.float32)


class _FixedVectorStore:
    def __init__(self, scores: dict[DomainId, float]) -> None:
        self.scores = scores
        self.calls: list[list[DomainId]] = []

    def score_candidates(self, query_vector: Any, domain_ids: list[DomainId],
                         **_: Any) -> dict[DomainId, float]:
        self.calls.append(list(domain_ids))
        return {d: self.scores.get(d, 0.0) for d in domain_ids}


def _plan(*extra: Clause) -> ClausePlan:
    return ClausePlan(clauses=(
        Clause(clause_id="c1", type=ClauseType.ANCHOR_ENTITY, mode=ClauseMode.HARD,
               target_role="person", description="Person named Alice"),
        Clause(clause_id="c2", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
               target_role="project", description="Projects led by Alice"),
        *extra,
    ))


def _orchestrator(script: list[Any], **budget: Any) -> tuple[WitnessAgentOrchestrator,
                                                              _FixedVectorStore]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    store = _FixedVectorStore(_SCORES)
    executor.vector_store = store  # type: ignore[assignment]
    executor.embedder = _FixedEmbedder()  # type: ignore[assignment]
    orch = WitnessAgentOrchestrator(
        llm_adapter=DeterministicMockLLMAdapter(script=script, model_id="mock-rank"),
        executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id, budget=legacy_budget(max_steps=10, **budget),
    )
    return orch, store


_EXPAND_PROJECTS = _tool_call_step(
    "TYPED_EXPAND",
    {"source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT",
     "target_label": "Project", "clause_ids": ["c2"]},
    call_id="call_2",
)


def _req(query: str) -> QueryRequest:
    return QueryRequest(query_id="q", query=query, output_mode=OutputMode.RANKED_ENTITIES)


def _ranked_ids(res: Any) -> list[DomainId]:
    return [c.domain_id for c in res.artifact.ranked_candidates]


def _verified_script() -> list[Any]:
    return [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"])),
        _EXPAND_PROJECTS,
        _tool_call_step("SUBMIT_WITNESS", {"target_handle": "p_2",
                                           "claimed_clause_ids": ["c1", "c2"]},
                        call_id="call_3"),
    ]


def test_final_pool_is_ranked_by_question_similarity() -> None:
    orch, store = _orchestrator(_verified_script(), question_rank_scoring=True)
    res = orch.run(_req("Which project led by Alice was cancelled?"), clause_plan=_plan())
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert _ranked_ids(res) == ["n3", "b2", "b1"]
    assert store.calls, "the closure must score the final pool against the question"


def test_without_question_scoring_ties_keep_the_old_order() -> None:
    orch, store = _orchestrator(_verified_script())
    res = orch.run(_req("Which project led by Alice was cancelled?"), clause_plan=_plan())
    assert _ranked_ids(res)[0] == "b1"
    assert store.calls == []


def _empty_script() -> list[Any]:
    return [
        _tool_call_step("ANCHOR_SEARCH", _anchor_alice_args(clause_ids=["c1"])),
        _EXPAND_PROJECTS,
        _tool_call_step(
            "TYPED_EXPAND",
            {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
             "target_label": "Award", "clause_ids": ["c3"],
             "target_filters": [{"prop": "tier", "op": "=", "value": "Platinum"}]},
            call_id="call_3",
        ),
        _tool_call_step("SUBMIT_WITNESS", {"target_handle": "p_3", "empty_verified": True,
                                           "claimed_clause_ids": ["c1", "c2", "c3"]},
                        call_id="call_4"),
    ]


_PLATINUM = Clause(clause_id="c3", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
                   target_role="project", description="Projects that won a Platinum award")


def test_empty_ranked_answer_degrades_to_a_relaxed_ranking() -> None:
    orch, _ = _orchestrator(_empty_script(), question_rank_scoring=True,
                            relaxed_empty_ranking=True)
    res = orch.run(_req("Which project led by Alice won a Platinum award?"),
                   clause_plan=_plan(_PLATINUM))
    art = res.artifact
    assert art.completion_status == CompletionStatus.PARTIAL_RELAXED
    # Candidates come from the non-anchor pools (never the pinned anchor Alice).
    assert _ranked_ids(res) == ["n3", "b2", "b1"]
    assert "c3" in art.clause_proofs.unverified_clauses
    assert all(c.clause_satisfaction_mask.get("c3") is False for c in art.ranked_candidates)
    assert all(c.clause_satisfaction_mask.get("c2") is True for c in art.ranked_candidates)


def test_relaxed_ranking_prefers_candidates_satisfying_more_clauses() -> None:
    """At equal question similarity, projects that also meet c4 outrank the one that does not
    (Tier-1 coverage; offline on iter16, support-first and similarity-first orders tied)."""
    script = _empty_script()
    # Second pool for c3: the projects that won anything (b1, b2), then an empty award filter.
    script[2] = _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_2", "rel_type": "WON", "direction": "OUT",
         "target_label": "Award", "clause_ids": ["c4"]},
        call_id="call_3",
    )
    script[3] = _tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_3", "rel_type": "WON", "direction": "IN",
         "target_label": "Project", "clause_ids": ["c4"]},
        call_id="call_4",
    )
    script.append(_tool_call_step(
        "TYPED_EXPAND",
        {"source_handle": "p_4", "rel_type": "WON", "direction": "OUT", "target_label": "Award",
         "clause_ids": ["c3"],
         "target_filters": [{"prop": "tier", "op": "=", "value": "Platinum"}]},
        call_id="call_5",
    ))
    script.append(_tool_call_step("SUBMIT_WITNESS", {
        "target_handle": "p_5", "empty_verified": True,
        "claimed_clause_ids": ["c1", "c2", "c3", "c4"]}, call_id="call_6"))
    won = Clause(clause_id="c4", type=ClauseType.STRUCTURAL_REL, mode=ClauseMode.HARD,
                 target_role="project", description="Projects that won an award")
    orch, store = _orchestrator(script, question_rank_scoring=True, relaxed_empty_ranking=True)
    store.scores = {"b1": 0.5, "b2": 0.5, "n3": 0.5}
    res = orch.run(_req("Which award-winning project led by Alice won a Platinum award?"),
                   clause_plan=_plan(won, _PLATINUM))
    assert res.artifact.completion_status == CompletionStatus.PARTIAL_RELAXED
    ids = _ranked_ids(res)
    assert ids.index("b1") < ids.index("n3") and ids.index("b2") < ids.index("n3"), ids


def test_relaxation_is_off_by_default() -> None:
    orch, _ = _orchestrator(_empty_script())
    res = orch.run(_req("Which project led by Alice won a Platinum award?"),
                   clause_plan=_plan(_PLATINUM))
    assert res.artifact.completion_status == CompletionStatus.EMPTY_VERIFIED
    assert res.artifact.ranked_candidates == ()
