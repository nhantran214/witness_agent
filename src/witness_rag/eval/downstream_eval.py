"""Frozen downstream AnswerGenerator evaluator for R15 context-variant comparison.

Connects `AnswerGenerator` (`src/witness_rag/generator/reader.py`) across
`minimal_witness`, `coarse_witness`, `pcst`, and `full_trace` contexts to measure:
- Exact answer recovery accuracy (STaRK `answer_ids` or CypherBench `EX`).
- Mean `context_tokens` and `% token reduction` vs `full_trace`.
- Exact paired McNemar test, paired non-inferiority check, paired randomization test
  on context token reduction, and Holm-Bonferroni adjustment.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId, OutputMode, QueryRequest
from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.contracts.witness import WitnessArtifact
from witness_rag.eval.stats import (
    HolmBonferroniEntry,
    McNemarResult,
    NonInferiorityResult,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    non_inferiority_check,
    paired_randomization_test,
    wilson_ci_95,
)
from witness_rag.generator.reader import (
    AnswerGenerator,
    AnswerOutput,
    ContextVariant,
    FullTraceContext,
)
from witness_rag.ingest.parity_gate import canonicalize_ex_rows

DEFAULT_CONTEXT_VARIANTS: tuple[ContextVariant, ...] = (
    "minimal_witness",
    "coarse_witness",
    "pcst",
    "full_trace",
)


class DownstreamEvalItem(BaseModel):
    """Single query evaluated across context variants with a frozen AnswerGenerator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: QueryRequest
    contexts: dict[ContextVariant, WitnessArtifact | FullTraceContext]
    gold_answer_ids: tuple[DomainId, ...] = Field(default=())
    gold_rows: tuple[dict[str, Any], ...] = Field(default=())
    candidate_ids: tuple[DomainId, ...] | None = None


class DownstreamQueryResult(BaseModel):
    """Per-query, per-variant downstream reader evaluation outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(min_length=1)
    variant: ContextVariant
    correct: bool
    context_tokens: int = Field(default=0, ge=0)
    was_truncated: bool = False
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    failed: bool = False
    failure_reason: str | None = None


class DownstreamVariantSummary(BaseModel):
    """Aggregated R15 metrics for one context variant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: ContextVariant
    total_queries: int = Field(ge=0)
    correct_queries: int = Field(ge=0)
    failed_queries: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    accuracy_ci95: tuple[float, float, float]
    mean_context_tokens: float = Field(ge=0.0)
    token_reduction_pct_vs_full_trace: float = 0.0
    truncation_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mean_latency_ms: float = Field(default=0.0, ge=0.0)
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    mcnemar_vs_full_trace: McNemarResult | None = None
    non_inferiority_vs_full_trace: NonInferiorityResult | None = None
    token_reduction_p_value: float | None = Field(default=None, ge=0.0, le=1.0)


class DownstreamEvalReport(BaseModel):
    """Full R15 downstream reader comparison report across context variants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    db_snapshot_id: str = ""
    model_id: str = ""
    variants: dict[ContextVariant, DownstreamVariantSummary] = Field(default_factory=dict)
    holm_bonferroni_accuracy: dict[str, HolmBonferroniEntry] = Field(default_factory=dict)
    per_query: tuple[DownstreamQueryResult, ...] = Field(default=())

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a secret-sanitized dictionary suitable for JSON/CSV persistence (R14)."""
        sanitized = sanitize_object(self.model_dump(mode="json"))
        assert isinstance(sanitized, dict)
        return sanitized


def _normalize_domain_id(val: DomainId) -> DomainId:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return str(val).strip()


def _check_answer_recovery(
    item: DownstreamEvalItem,
    output: AnswerOutput,
) -> bool:
    """Check exact answer recovery for STaRK (`answer_ids`) or CypherBench (`EX`)."""
    if item.request.output_mode == OutputMode.EXACT_TABLE:
        return canonicalize_ex_rows(output.extracted_rows) == canonicalize_ex_rows(item.gold_rows)

    gold_set = {_normalize_domain_id(aid) for aid in item.gold_answer_ids}
    if not gold_set:
        return False

    cand_set = (
        {_normalize_domain_id(cid) for cid in item.candidate_ids}
        if item.candidate_ids is not None
        else None
    )
    dedup_preds: list[DomainId] = []
    seen: set[DomainId] = set()
    for raw_pid in output.extracted_answer_ids:
        pid = _normalize_domain_id(raw_pid)
        if cand_set is not None and pid not in cand_set:
            continue
        if pid not in seen:
            seen.add(pid)
            dedup_preds.append(pid)

    return bool(dedup_preds) and dedup_preds[0] in gold_set


def evaluate_downstream_reader(
    items: Sequence[DownstreamEvalItem],
    answer_generator: AnswerGenerator,
    *,
    variants: Sequence[ContextVariant] = DEFAULT_CONTEXT_VARIANTS,
    non_inferiority_margin: float = 0.02,
    seed: int = 0,
    randomization_resamples: int = 10_000,
    randomization_seed: int = 42,
) -> DownstreamEvalReport:
    """Evaluate frozen `AnswerGenerator` across context variants for R15."""
    by_variant: dict[ContextVariant, list[DownstreamQueryResult]] = {
        v: [] for v in variants
    }
    all_results: list[DownstreamQueryResult] = []
    observed_model_id = ""
    observed_snapshot_id = answer_generator.db_snapshot_id

    for item in items:
        for variant in variants:
            if variant not in item.contexts:
                continue
            ctx = item.contexts[variant]
            if not observed_snapshot_id and ctx.db_snapshot_id:
                observed_snapshot_id = ctx.db_snapshot_id
            try:
                out = answer_generator.generate(
                    item.request,
                    ctx,
                    variant=variant,
                    seed=seed,
                )
                if not observed_model_id:
                    observed_model_id = out.model_id
                is_correct = _check_answer_recovery(item, out)
                qres = DownstreamQueryResult(
                    query_id=item.request.query_id,
                    variant=variant,
                    correct=is_correct,
                    context_tokens=out.context_tokens,
                    was_truncated=out.was_truncated,
                    prompt_tokens=out.prompt_tokens,
                    completion_tokens=out.completion_tokens,
                    latency_ms=out.latency_ms,
                    failed=False,
                    failure_reason=None,
                )
            except Exception as exc:
                qres = DownstreamQueryResult(
                    query_id=item.request.query_id,
                    variant=variant,
                    correct=False,
                    context_tokens=0,
                    was_truncated=False,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0.0,
                    failed=True,
                    failure_reason=type(exc).__name__,
                )
            by_variant[variant].append(qres)
            all_results.append(qres)

    full_results = by_variant.get("full_trace", [])
    full_by_qid = {r.query_id: r for r in full_results}
    full_mean_tokens = (
        float(np.mean([r.context_tokens for r in full_results])) if full_results else 0.0
    )

    summaries: dict[ContextVariant, DownstreamVariantSummary] = {}
    mcnemar_pvals: dict[str, float] = {}

    for variant in variants:
        v_results = by_variant[variant]
        total = len(v_results)
        if total == 0:
            summaries[variant] = DownstreamVariantSummary(
                variant=variant,
                total_queries=0,
                correct_queries=0,
                failed_queries=0,
                accuracy=0.0,
                accuracy_ci95=(0.0, 0.0, 0.0),
                mean_context_tokens=0.0,
                token_reduction_pct_vs_full_trace=0.0,
                truncation_rate=0.0,
                mean_latency_ms=0.0,
                failure_breakdown={},
            )
            continue

        correct_count = sum(1 for r in v_results if r.correct)
        failed_count = sum(1 for r in v_results if r.failed)
        mean_tokens = float(np.mean([r.context_tokens for r in v_results]))
        trunc_rate = float(np.mean([1.0 if r.was_truncated else 0.0 for r in v_results]))
        mean_lat = float(np.mean([r.latency_ms for r in v_results]))

        breakdown: dict[str, int] = {}
        for r in v_results:
            if r.failed:
                key = r.failure_reason or "READER_ERROR"
                breakdown[key] = breakdown.get(key, 0) + 1

        token_red_pct = (
            ((full_mean_tokens - mean_tokens) / full_mean_tokens) * 100.0
            if full_mean_tokens > 0.0
            else 0.0
        )

        mcnemar_res: McNemarResult | None = None
        non_inf_res: NonInferiorityResult | None = None
        tok_pval: float | None = None

        if variant != "full_trace" and full_by_qid:
            paired_v_correct: list[bool] = []
            paired_full_correct: list[bool] = []
            paired_v_tokens: list[float] = []
            paired_full_tokens: list[float] = []
            for r in v_results:
                if r.query_id in full_by_qid:
                    fr = full_by_qid[r.query_id]
                    paired_v_correct.append(r.correct)
                    paired_full_correct.append(fr.correct)
                    paired_v_tokens.append(float(r.context_tokens))
                    paired_full_tokens.append(float(fr.context_tokens))

            if paired_v_correct:
                mcnemar_res = exact_mcnemar_test(paired_v_correct, paired_full_correct)
                non_inf_res = non_inferiority_check(
                    paired_v_correct,
                    paired_full_correct,
                    margin=non_inferiority_margin,
                )
                tok_rand = paired_randomization_test(
                    paired_full_tokens,
                    paired_v_tokens,
                    n_resamples=randomization_resamples,
                    seed=randomization_seed,
                )
                tok_pval = tok_rand.p_value
                mcnemar_pvals[f"{variant}_vs_full_trace"] = mcnemar_res.p_value

        summaries[variant] = DownstreamVariantSummary(
            variant=variant,
            total_queries=total,
            correct_queries=correct_count,
            failed_queries=failed_count,
            accuracy=correct_count / float(total),
            accuracy_ci95=wilson_ci_95(correct_count, total),
            mean_context_tokens=mean_tokens,
            token_reduction_pct_vs_full_trace=token_red_pct,
            truncation_rate=trunc_rate,
            mean_latency_ms=mean_lat,
            failure_breakdown=dict(sorted(breakdown.items())),
            mcnemar_vs_full_trace=mcnemar_res,
            non_inferiority_vs_full_trace=non_inf_res,
            token_reduction_p_value=tok_pval,
        )

    holm_adj = holm_bonferroni_adjust(mcnemar_pvals) if mcnemar_pvals else {}

    return DownstreamEvalReport(
        db_snapshot_id=observed_snapshot_id,
        model_id=observed_model_id,
        variants=summaries,
        holm_bonferroni_accuracy=holm_adj,
        per_query=tuple(all_results),
    )
