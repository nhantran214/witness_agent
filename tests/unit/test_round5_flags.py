"""Round 5 flags (docs/round4_notes.md §7-8): question_search_k and tier2_focus_top, both off."""

from __future__ import annotations

from typing import Any

from tests.fixtures.budgets import legacy_budget
from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.contracts.trace import WitnessRankTier2Verdict
from witness_rag.contracts.witness import RankedCandidate, WitnessNode, WitnessSubgraph
from witness_rag.llm.adapter import TokenAccounting
from witness_rag.runtime.experiment import PhaseAConfig
from witness_rag.witness.regime_b import _reserve_window_slots
from witness_rag.witness.witness_rank import (
    WitnessRankConfig,
    apply_tier2_listwise_rerank,
    build_listwise_rerank_prompt,
)


def _cand(i: int) -> RankedCandidate:
    eid = f"e{i}"
    node = WitnessNode(
        element_id=eid, domain_id=i, labels=("disease",), projected_props={"name": f"n{i}"}
    )
    return RankedCandidate(
        domain_id=i,
        element_id=eid,
        score=1.0 - i / 100,
        rank=i,
        witness_slice=WitnessSubgraph(nodes=(node,)),
        clause_satisfaction_mask={},
        tier1_score=1.0 - i / 100,
    )


class _Backend:
    """Listwise backend answering a fixed number order per call."""

    model_id = "mock"

    def __init__(self, *orders: list[int]) -> None:
        self.orders = list(orders)
        self.prompts: list[str] = []
        self.last_usage: TokenAccounting | None = None
        self.last_verdict: WitnessRankTier2Verdict | None = None

    def rerank_listwise(
        self,
        *,
        query: str,
        prompt: str,
        candidate_element_ids: tuple[str, ...],
        prompt_hash: str,
    ) -> WitnessRankTier2Verdict:
        self.prompts.append(prompt)
        order = self.orders.pop(0)
        ids = tuple(candidate_element_ids[k - 1] for k in order)
        ids += tuple(e for e in candidate_element_ids if e not in ids)
        self.last_usage = TokenAccounting(prompt_tokens=100, completion_tokens=10)
        self.last_verdict = WitnessRankTier2Verdict(
            model_id="mock",
            prompt_hash=prompt_hash,
            ranked_element_ids=ids,
            prompt_tokens=100,
            completion_tokens=10,
        )
        return self.last_verdict


def test_round5_flags_default_off() -> None:
    assert AgentBudgetConfig().question_search_k == 0
    assert AgentBudgetConfig().tier2_focus_top == 0
    assert PhaseAConfig.model_fields["question_search_k"].default == 0
    assert PhaseAConfig.model_fields["tier2_focus_top"].default == 0
    assert WitnessRankConfig().focus_top == 0


def test_reserved_candidates_take_the_last_window_slots() -> None:
    ranked = [_cand(i) for i in range(1, 9)]  # e1..e8; e6, e8 reserved; window of 4
    out = _reserve_window_slots(ranked, {"e8": 0, "e6": 1}, 4)
    assert [c.element_id for c in out] == ["e1", "e2", "e8", "e6", "e3", "e4", "e5", "e7"]
    assert [c.rank for c in out] == list(range(1, 9))
    # Already inside the window: unchanged.
    same = _reserve_window_slots(ranked, {"e2": 0}, 4)
    assert [c.element_id for c in same] == [c.element_id for c in ranked]


def test_focus_pass_reorders_the_top_and_records_the_combined_order() -> None:
    cands = [_cand(i) for i in range(1, 7)]
    desc = {c.element_id: "x" * 1400 for c in cands}
    backend = _Backend([2, 1, 3, 4, 5, 6], [3, 1, 2])
    cfg = WitnessRankConfig(top_m=6, focus_top=3)
    out, verdict = apply_tier2_listwise_rerank(
        query="q",
        tier1_candidates=cands,
        backend=backend,
        config=cfg,
        describe=lambda eids: {e: desc[e] for e in eids},
    )
    # Listwise: e2 e1 e3 e4 e5 e6; focus over (e2, e1, e3) answers [3, 1, 2] -> e3 e2 e1.
    assert [c.element_id for c in out] == ["e3", "e2", "e1", "e4", "e5", "e6"]
    assert [c.rank for c in out] == list(range(1, 7))
    assert verdict.ranked_element_ids == ("e3", "e2", "e1", "e4", "e5", "e6")
    assert verdict.prompt_tokens == 200 and verdict.completion_tokens == 20
    assert backend.last_usage is not None and backend.last_usage.prompt_tokens == 200
    assert backend.last_verdict == verdict
    # The focus prompt shows the full description; the listwise one a clipped one.
    assert "x" * 1400 in backend.prompts[1] and "x" * 1400 not in backend.prompts[0]
    assert "strongest few" in backend.prompts[1]
    # 0-LLM replay of the recorded verdict reproduces the order without a backend.
    replay, _ = apply_tier2_listwise_rerank(
        query="q",
        tier1_candidates=cands,
        replayed_verdict=verdict,
        config=cfg,
    )
    assert [c.element_id for c in replay] == [c.element_id for c in out]


def test_focus_off_makes_one_call() -> None:
    cands = [_cand(i) for i in range(1, 5)]
    backend = _Backend([2, 1, 3, 4])
    out, _ = apply_tier2_listwise_rerank(
        query="q",
        tier1_candidates=cands,
        backend=backend,
        config=WitnessRankConfig(top_m=4),
    )
    assert len(backend.prompts) == 1
    assert [c.element_id for c in out] == ["e2", "e1", "e3", "e4"]


def test_focus_prompt_header() -> None:
    prompt, _, packed = build_listwise_rerank_prompt(
        query="q", candidates=[_cand(1), _cand(2)], top_m=2, focus=True
    )
    assert packed == ("e1", "e2") and "every detail" in prompt


def _run_b(**budget: Any) -> Any:
    from tests.unit.test_round3_flags import _run_auto_b

    return _run_auto_b(frozenset({"Award"}), **budget)


def test_question_search_adds_candidates_without_evidence() -> None:
    base, _ = _run_b()
    res, calls = _run_b(question_search_k=5)
    assert res.artifact is not None and base.artifact is not None
    # No extra LLM turn: the search is a system call.
    assert len([c for c in calls if c.get("tools")]) == len(
        [c for c in _run_b()[1] if c.get("tools")]
    )
    added = [d for d in res.trace.error_diagnostics if d.startswith("QUESTION_SEARCH")]
    base_ids = {c.element_id for c in base.artifact.ranked_candidates}
    new = [c for c in res.artifact.ranked_candidates if c.element_id not in base_ids]
    assert added == ["QUESTION_SEARCH: +1 candidate(s)"]
    assert len(new) == 1 and not any(new[0].clause_satisfaction_mask.values())
    # The verified answer still ranks first and stays VERIFIED_COMPLETE.
    assert (
        res.artifact.ranked_candidates[0].element_id
        == base.artifact.ranked_candidates[0].element_id
    )
    assert res.artifact.completion_status == base.artifact.completion_status
    assert legacy_budget().question_search_k == 0
