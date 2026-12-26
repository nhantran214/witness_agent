"""Pure-NumPy STaRK evaluator matching official `snap-stanford/stark` metrics (R11).

Computes `Hit@1`, `Hit@3`, `Hit@5`, `Recall@20`, and `MRR`:
- Filters strictly to `candidate_ids` when supplied.
- Deduplicates predictions preserving first-occurrence ranking order.
- Assigns `0.0` to failed/empty queries while preserving them in the denominator (R11).
- Reports an auditable `failure_breakdown` by failure reason / completion status.
"""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId
from witness_rag.contracts.witness import CompletionStatus, WitnessArtifact
from witness_rag.eval.stats import wilson_ci_95
from witness_rag.voting.consensus import ERROR_TIER_STATUSES


class StarkPredictionItem(BaseModel):
    """Single STaRK query prediction paired with ground-truth `answer_ids`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(min_length=1)
    predicted_ids: tuple[DomainId, ...] = Field(default=())
    answer_ids: tuple[DomainId, ...] = Field(default=())
    completion_status: CompletionStatus = Field(default=CompletionStatus.VERIFIED_COMPLETE)
    failed: bool = False
    failure_reason: str | None = None


class StarkQueryScore(BaseModel):
    """Per-query STaRK evaluation scores (for paired statistical tests)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(min_length=1)
    hit_at_1: float = Field(ge=0.0, le=1.0)
    hit_at_3: float = Field(ge=0.0, le=1.0)
    hit_at_5: float = Field(ge=0.0, le=1.0)
    recall_at_20: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    num_predictions: int = Field(ge=0)
    num_answers: int = Field(ge=0)
    first_hit_rank: int | None = Field(default=None, ge=1)
    failed: bool = False
    failure_reason: str | None = None


class StarkEvalSummary(BaseModel):
    """Aggregate STaRK benchmark evaluation report with Wilson 95% CIs and failure breakdown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_queries: int = Field(ge=0)
    failed_queries: int = Field(ge=0)
    hit_at_1: float = Field(ge=0.0, le=1.0)
    hit_at_3: float = Field(ge=0.0, le=1.0)
    hit_at_5: float = Field(ge=0.0, le=1.0)
    recall_at_20: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    hit_at_1_ci95: tuple[float, float, float]
    hit_at_5_ci95: tuple[float, float, float]
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    per_query: tuple[StarkQueryScore, ...] = Field(default=())


def _normalize_id(val: DomainId) -> DomainId:
    """Normalize integer-like string IDs consistently without losing string IDs."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return str(val).strip()


def stark_item_from_artifact(
    query_id: str,
    artifact: WitnessArtifact,
    answer_ids: Sequence[DomainId],
) -> StarkPredictionItem:
    """Build a `StarkPredictionItem` from a `WitnessArtifact`."""
    is_failed = artifact.completion_status in ERROR_TIER_STATUSES
    return StarkPredictionItem(
        query_id=query_id,
        predicted_ids=tuple(c.domain_id for c in artifact.ranked_candidates),
        answer_ids=tuple(answer_ids),
        completion_status=artifact.completion_status,
        failed=is_failed,
        failure_reason=artifact.completion_status.value if is_failed else None,
    )


_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def score_stark_query(
    query_id: str,
    predicted_ids: Sequence[DomainId],
    answer_ids: Sequence[DomainId],
    *,
    candidate_ids: AbstractSet[DomainId] | None = None,
    failed: bool = False,
    completion_status: CompletionStatus | None = None,
    failure_reason: str | None = None,
) -> StarkQueryScore:
    """Score a single STaRK query in pure NumPy matching `snap-stanford/stark`."""
    eff_failed = failed
    eff_reason = failure_reason
    if completion_status is not None and completion_status in ERROR_TIER_STATUSES:
        eff_failed = True
        eff_reason = eff_reason or completion_status.value
    elif eff_failed and not eff_reason:
        eff_reason = completion_status.value if completion_status is not None else "FAILED"

    gt_unique = list(dict.fromkeys(_normalize_id(aid) for aid in answer_ids))
    if candidate_ids is not None:
        norm_cands: set[DomainId] = {_normalize_id(cid) for cid in candidate_ids}
    else:
        norm_cands = set()

    if eff_failed or not gt_unique:
        return StarkQueryScore(
            query_id=query_id,
            hit_at_1=0.0,
            hit_at_3=0.0,
            hit_at_5=0.0,
            recall_at_20=0.0,
            mrr=0.0,
            num_predictions=0,
            num_answers=len(gt_unique),
            first_hit_rank=None,
            failed=eff_failed,
            failure_reason=eff_reason,
        )

    # Filter strictly to candidate_ids (if provided) and deduplicate preserving first order.
    dedup_preds: list[DomainId] = []
    seen: set[DomainId] = set()
    for raw_pid in predicted_ids:
        pid = _normalize_id(raw_pid)
        if candidate_ids is not None and pid not in norm_cands:
            continue
        if pid not in seen:
            seen.add(pid)
            dedup_preds.append(pid)

    if not dedup_preds:
        return StarkQueryScore(
            query_id=query_id,
            hit_at_1=0.0,
            hit_at_3=0.0,
            hit_at_5=0.0,
            recall_at_20=0.0,
            mrr=0.0,
            num_predictions=0,
            num_answers=len(gt_unique),
            first_hit_rank=None,
            failed=False,
            failure_reason=eff_reason,
        )

    # An id outside int64 (e.g. a model inventing a 20-digit number) cannot be a node id: the
    # string comparison below keeps its rank position and scores it as a miss.
    all_int = all(
        isinstance(x, int) and _INT64_MIN <= x <= _INT64_MAX for x in dedup_preds
    ) and all(isinstance(x, int) for x in gt_unique)
    if all_int:
        preds_arr = np.asarray(dedup_preds, dtype=np.int64)
        gt_arr = np.asarray(gt_unique, dtype=np.int64)
    else:
        preds_arr = np.asarray([str(x) for x in dedup_preds], dtype=object)
        gt_arr = np.asarray([str(x) for x in gt_unique], dtype=object)

    matches = np.isin(preds_arr, gt_arr)
    hit1 = 1.0 if bool(np.any(matches[:1])) else 0.0
    hit3 = 1.0 if bool(np.any(matches[:3])) else 0.0
    hit5 = 1.0 if bool(np.any(matches[:5])) else 0.0
    recall20 = float(np.sum(matches[:20])) / float(len(gt_unique))

    hit_indices = np.flatnonzero(matches)
    if hit_indices.size > 0:
        first_rank = int(hit_indices[0]) + 1
        mrr = 1.0 / float(first_rank)
    else:
        first_rank = None
        mrr = 0.0

    return StarkQueryScore(
        query_id=query_id,
        hit_at_1=hit1,
        hit_at_3=hit3,
        hit_at_5=hit5,
        recall_at_20=recall20,
        mrr=mrr,
        num_predictions=len(dedup_preds),
        num_answers=len(gt_unique),
        first_hit_rank=first_rank,
        failed=False,
        failure_reason=None,
    )


def evaluate_stark_predictions(
    items: Sequence[StarkPredictionItem],
    *,
    candidate_ids: AbstractSet[DomainId] | None = None,
) -> StarkEvalSummary:
    """Evaluate a batch of STaRK predictions keeping failed queries in the denominator (R11)."""
    if not items:
        return StarkEvalSummary(
            total_queries=0,
            failed_queries=0,
            hit_at_1=0.0,
            hit_at_3=0.0,
            hit_at_5=0.0,
            recall_at_20=0.0,
            mrr=0.0,
            hit_at_1_ci95=(0.0, 0.0, 0.0),
            hit_at_5_ci95=(0.0, 0.0, 0.0),
            failure_breakdown={},
            per_query=(),
        )

    scores: list[StarkQueryScore] = []
    failure_breakdown: dict[str, int] = {}
    for item in items:
        qscore = score_stark_query(
            query_id=item.query_id,
            predicted_ids=item.predicted_ids,
            answer_ids=item.answer_ids,
            candidate_ids=candidate_ids,
            failed=item.failed,
            completion_status=item.completion_status,
            failure_reason=item.failure_reason,
        )
        scores.append(qscore)
        if qscore.failed:
            key = qscore.failure_reason or item.completion_status.value
            failure_breakdown[key] = failure_breakdown.get(key, 0) + 1

    hit1_arr = np.asarray([s.hit_at_1 for s in scores], dtype=np.float64)
    hit3_arr = np.asarray([s.hit_at_3 for s in scores], dtype=np.float64)
    hit5_arr = np.asarray([s.hit_at_5 for s in scores], dtype=np.float64)
    rec20_arr = np.asarray([s.recall_at_20 for s in scores], dtype=np.float64)
    mrr_arr = np.asarray([s.mrr for s in scores], dtype=np.float64)

    total = len(scores)
    failed_count = sum(1 for s in scores if s.failed)
    hit1_successes = int(np.sum(hit1_arr >= 0.5))
    hit5_successes = int(np.sum(hit5_arr >= 0.5))

    return StarkEvalSummary(
        total_queries=total,
        failed_queries=failed_count,
        hit_at_1=float(np.mean(hit1_arr)),
        hit_at_3=float(np.mean(hit3_arr)),
        hit_at_5=float(np.mean(hit5_arr)),
        recall_at_20=float(np.mean(rec20_arr)),
        mrr=float(np.mean(mrr_arr)),
        hit_at_1_ci95=wilson_ci_95(hit1_successes, total),
        hit_at_5_ci95=wilson_ci_95(hit5_successes, total),
        failure_breakdown=dict(sorted(failure_breakdown.items())),
        per_query=tuple(scores),
    )
