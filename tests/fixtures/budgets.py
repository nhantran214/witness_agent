"""Agent budgets for unit tests.

Since 2026-12-18 the AgentBudgetConfig / PhaseAConfig defaults are the round-2 final configuration
(docs/plans/2026-12-17-quality-latency-round2-plan.md). Most orchestrator unit tests script a fake
LLM turn by turn around one mechanism; `legacy_budget()` gives them the pre-2026-12-18 defaults so
an unrelated feature (auto_submit closing a run early, the answer-type call, the Tier-2 rerank call,
...) does not consume or reorder their scripted turns. Tests of a feature turn it on explicitly.
"""

from __future__ import annotations

from typing import Any

from witness_rag.agent.orchestrator import AgentBudgetConfig

LEGACY_BUDGET_FIELDS: dict[str, Any] = {
    "clause_planning": "default",
    "regime_a_compile_first": False,
    "mention_grounding": False,
    "answer_shaping": False,
    "question_rank_scoring": False,
    "relaxed_empty_ranking": False,
    "max_total_tokens": 32000,
    "answer_type_guard": False,
    "witness_rerank_mode": "deterministic",
    "prefetch_answer_type": False,
    "inline_spot_check": False,
    "json_repair": False,
    "endpoint_aliases": False,
    "infer_hop_vars": "off",
    "clean_history": False,
    "terse_submit": False,
    "pre_ground_anchors": False,
    "anchor_completion_max": 25,
    "closure_top_k": 25,
    "tier2_clause_evidence": False,
    "auto_submit": False,
    "stall_stop_after": 0,
    "close_after_rejection": False,
    "drop_sort_key": False,
    "answer_shape_checks": False,
    "distinct_by_node": False,
    "auto_submit_b": False,
    "ast_repair_v2": False,
    "superlative_one": False,
    "schema_path_hints": False,
    "ast_repair_v3": False,
    "ast_repair_v4": False,
    "ast_repair_v5": False,
    "tier2_top_m": 25,
    "tier2_max_prompt_tokens": 4000,
    "plan_semantic_soft": False,
    "plan_attr_schema_check": False,
    "graph_evidence_rerank": 0,
    "graph_evidence_candidates": False,
}


def legacy_budget(**overrides: Any) -> AgentBudgetConfig:
    """AgentBudgetConfig with the pre-2026-12-18 defaults, then `overrides`."""
    return AgentBudgetConfig(**{**LEGACY_BUDGET_FIELDS, **overrides})
