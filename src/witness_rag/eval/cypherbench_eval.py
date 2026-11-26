"""CypherBench evaluator for EX, official PSJS, Fine-Grained Witness F1/Jaccard & minimality (R11).

- Reuses `canonicalize_ex_rows` from `parity_gate.py` for column-permutation-invariant EX.
- Computes official PSJS node `elementId` Jaccard.
- Computes Fine-Grained Witness F1 and Jaccard over `(nodes, edges, referenced_properties)`
  on `fine_grained_eligible=True` queries using precomputed `GoldReferenceRecord` (0 Neo4j!).
- Tracks trace-to-witness `compression_ratio` and class-specific `minimality_audit` pass rates
  broken down `by_clause_class`.
- Retains failed queries in the denominator with `0.0` and reports `failure_breakdown`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.witness import (
    CompletionStatus,
    MinimalityAudit,
    WitnessArtifact,
)
from witness_rag.eval.gold_provenance import GoldReferenceRecord
from witness_rag.eval.stats import wilson_ci_95
from witness_rag.ingest.parity_gate import canonicalize_ex_rows
from witness_rag.voting.consensus import ERROR_TIER_STATUSES, extract_artifact_rows
from witness_rag.witness.minimality_audit import DEFAULT_IDENTITY_PROPS


class CypherBenchPredictionItem(BaseModel):
    """Single CypherBench prediction paired with optional WitnessArtifact and PSJS nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str = Field(min_length=1)
    artifact: WitnessArtifact | None = None
    predicted_rows: tuple[dict[str, Any], ...] | None = None
    predicted_psjs_node_ids: tuple[str, ...] | None = None
    completion_status: CompletionStatus | None = None
    failed: bool = False
    failure_reason: str | None = None


class CypherBenchQueryScore(BaseModel):
    """Per-query CypherBench evaluation scores (for paired statistical tests)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str = Field(min_length=1)
    ex_match: bool
    ex_score: float = Field(ge=0.0, le=1.0)
    psjs: float = Field(ge=0.0, le=1.0)
    fine_grained_eligible: bool
    fine_grained_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    fine_grained_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    fine_grained_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    fine_grained_jaccard: float | None = Field(default=None, ge=0.0, le=1.0)
    compression_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    witness_nodes: int = Field(default=0, ge=0)
    witness_edges: int = Field(default=0, ge=0)
    minimality_passed: bool = False
    clause_class_passed: dict[str, bool | None] = Field(default_factory=dict)
    failed: bool = False
    failure_reason: str | None = None


class ClauseClassPassSummary(BaseModel):
    """Aggregated minimality audit pass summary for one semantic clause class."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checked_queries: int = Field(default=0, ge=0)
    passed_queries: int = Field(default=0, ge=0)
    pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)


class CypherBenchEvalSummary(BaseModel):
    """Aggregate CypherBench benchmark evaluation report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_queries: int = Field(ge=0)
    failed_queries: int = Field(ge=0)
    ex: float = Field(ge=0.0, le=1.0)
    ex_ci95: tuple[float, float, float]
    psjs: float = Field(ge=0.0, le=1.0)
    fine_grained_eligible_count: int = Field(ge=0)
    fine_grained_coverage_rate: float = Field(ge=0.0, le=1.0)
    fine_grained_f1: float = Field(ge=0.0, le=1.0)
    fine_grained_jaccard: float = Field(ge=0.0, le=1.0)
    mean_compression_ratio: float = Field(ge=0.0, le=1.0)
    minimality_pass_rate: float = Field(ge=0.0, le=1.0)
    minimality_by_clause_class: dict[str, ClauseClassPassSummary] = Field(default_factory=dict)
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    per_query: tuple[CypherBenchQueryScore, ...] = Field(default=())


def _jaccard_sets(
    pred: AbstractSet[Any],
    gold: AbstractSet[Any],
    *,
    empty_both_value: float,
) -> float:
    if not pred and not gold:
        return empty_both_value
    if not pred or not gold:
        return 0.0
    inter = len(pred & gold)
    union = len(pred | gold)
    return float(inter) / float(union) if union > 0 else 0.0


def _extract_predicted_fine_grained_elements(
    artifact: WitnessArtifact,
    gold_ref: GoldReferenceRecord,
) -> set[tuple[str, ...]]:
    """Extract `(node, eid)`, `(edge, eid)`, and `(prop, label, prop_name)` elements from W*."""
    elements: set[tuple[str, ...]] = set()
    for node in artifact.witness_subgraph.nodes:
        elements.add(("node", node.element_id))
    for edge in artifact.witness_subgraph.edges:
        elements.add(("edge", edge.edge_id))

    bound_props = {
        prop
        for binding in artifact.clause_proofs.positive_bindings
        for prop in binding.referenced_props
    }
    gold_prop_pairs = set(gold_ref.gold_referenced_properties)

    for node in artifact.witness_subgraph.nodes:
        labels = node.labels if node.labels else ("Node",)
        for prop_key in node.projected_props:
            matched_labels = [lbl for lbl in labels if (lbl, prop_key) in gold_prop_pairs]
            is_gold_prop = bool(matched_labels)
            if (
                prop_key in bound_props
                or is_gold_prop
                or prop_key not in DEFAULT_IDENTITY_PROPS
            ):
                if matched_labels:
                    for lbl in matched_labels:
                        elements.add(("prop", lbl, prop_key))
                else:
                    elements.add(("prop", labels[0], prop_key))

    for edge in artifact.witness_subgraph.edges:
        for prop_key in edge.projected_props:
            elements.add(("prop", edge.rel_type, prop_key))

    return elements


def _extract_gold_fine_grained_elements(gold_ref: GoldReferenceRecord) -> set[tuple[str, ...]]:
    elements: set[tuple[str, ...]] = set()
    for nid in gold_ref.gold_nodes:
        elements.add(("node", nid))
    for eid in gold_ref.gold_edges:
        elements.add(("edge", eid))
    for owner, prop in gold_ref.gold_referenced_properties:
        elements.add(("prop", owner, prop))
    return elements


def _extract_clause_class_flags(
    audit: MinimalityAudit | None,
) -> dict[str, bool | None]:
    if audit is None:
        return {
            "monotone_positive": None,
            "non_monotone_cert": None,
            "soft_semantic": None,
        }
    report = audit.by_clause_class
    return {
        "monotone_positive": (
            report.monotone_positive.passed if report.monotone_positive.checked_count > 0 else None
        ),
        "non_monotone_cert": (
            report.non_monotone_cert.passed if report.non_monotone_cert.checked_count > 0 else None
        ),
        "soft_semantic": (
            report.soft_semantic.passed if report.soft_semantic.checked_count > 0 else None
        ),
    }


def score_cypherbench_query(
    gold_ref: GoldReferenceRecord,
    *,
    artifact: WitnessArtifact | None = None,
    predicted_rows: Sequence[Mapping[str, Any]] | None = None,
    predicted_psjs_node_ids: Sequence[str] | None = None,
    completion_status: CompletionStatus | None = None,
    failed: bool = False,
    failure_reason: str | None = None,
) -> CypherBenchQueryScore:
    """Score one CypherBench query against a precomputed `GoldReferenceRecord` (0 Neo4j)."""
    eff_status = (
        completion_status
        if completion_status is not None
        else (artifact.completion_status if artifact is not None else None)
    )
    eff_failed = failed
    eff_reason = failure_reason
    if eff_status is not None and eff_status in ERROR_TIER_STATUSES:
        eff_failed = True
        eff_reason = eff_reason or eff_status.value
    elif artifact is None and predicted_rows is None and predicted_psjs_node_ids is None:
        eff_failed = True
        eff_reason = eff_reason or "MISSING_PREDICTION"
    elif eff_failed and not eff_reason:
        eff_reason = eff_status.value if eff_status is not None else "FAILED"

    if eff_failed:
        return CypherBenchQueryScore(
            qid=gold_ref.qid,
            ex_match=False,
            ex_score=0.0,
            psjs=0.0,
            fine_grained_eligible=gold_ref.fine_grained_eligible,
            fine_grained_precision=0.0 if gold_ref.fine_grained_eligible else None,
            fine_grained_recall=0.0 if gold_ref.fine_grained_eligible else None,
            fine_grained_f1=0.0 if gold_ref.fine_grained_eligible else None,
            fine_grained_jaccard=0.0 if gold_ref.fine_grained_eligible else None,
            compression_ratio=0.0,
            witness_nodes=0,
            witness_edges=0,
            minimality_passed=False,
            clause_class_passed=_extract_clause_class_flags(None),
            failed=True,
            failure_reason=eff_reason,
        )

    # 1. Column-permutation-invariant EX match via canonicalize_ex_rows.
    if predicted_rows is not None:
        actual_rows: Sequence[Mapping[str, Any]] = predicted_rows
    elif artifact is not None:
        actual_rows = extract_artifact_rows(artifact)
    else:
        actual_rows = ()

    ex_match = canonicalize_ex_rows(actual_rows) == canonicalize_ex_rows(gold_ref.ex_rows)
    ex_score = 1.0 if ex_match else 0.0

    # 2. Official PSJS (node elementId Jaccard).
    if predicted_psjs_node_ids is not None:
        pred_ps_set = {str(n) for n in predicted_psjs_node_ids if n}
    elif artifact is not None:
        pred_ps_set = set(artifact.witness_subgraph.node_element_ids())
    else:
        pred_ps_set = set()
    gold_ps_set = set(gold_ref.psjs_node_ids)
    psjs_score = _jaccard_sets(
        pred_ps_set,
        gold_ps_set,
        empty_both_value=1.0 if ex_match else 0.0,
    )

    # 3. Fine-Grained Witness F1 & Jaccard on fine_grained_eligible=True subset.
    fg_prec: float | None = None
    fg_rec: float | None = None
    fg_f1: float | None = None
    fg_jacc: float | None = None
    if gold_ref.fine_grained_eligible:
        gold_elems = _extract_gold_fine_grained_elements(gold_ref)
        pred_elems = (
            _extract_predicted_fine_grained_elements(artifact, gold_ref)
            if artifact is not None
            else {("node", nid) for nid in pred_ps_set}
        )
        if not gold_elems and not pred_elems:
            fg_prec = 1.0 if ex_match else 0.0
            fg_rec = 1.0 if ex_match else 0.0
            fg_f1 = 1.0 if ex_match else 0.0
            fg_jacc = 1.0 if ex_match else 0.0
        elif not gold_elems or not pred_elems:
            fg_prec = 0.0
            fg_rec = 0.0
            fg_f1 = 0.0
            fg_jacc = 0.0
        else:
            inter = len(pred_elems & gold_elems)
            union = len(pred_elems | gold_elems)
            fg_prec = float(inter) / float(len(pred_elems))
            fg_rec = float(inter) / float(len(gold_elems))
            fg_f1 = (
                (2.0 * fg_prec * fg_rec) / (fg_prec + fg_rec)
                if (fg_prec + fg_rec) > 0.0
                else 0.0
            )
            fg_jacc = float(inter) / float(union) if union > 0 else 0.0

    # 4. Compression & class-specific minimality audit.
    audit = artifact.minimality_audit if artifact is not None else None
    comp_ratio = audit.compression_ratio if audit is not None else 0.0
    min_passed = audit.passed if audit is not None else False
    w_nodes = len(artifact.witness_subgraph.nodes) if artifact is not None else 0
    w_edges = len(artifact.witness_subgraph.edges) if artifact is not None else 0

    return CypherBenchQueryScore(
        qid=gold_ref.qid,
        ex_match=ex_match,
        ex_score=ex_score,
        psjs=psjs_score,
        fine_grained_eligible=gold_ref.fine_grained_eligible,
        fine_grained_precision=fg_prec,
        fine_grained_recall=fg_rec,
        fine_grained_f1=fg_f1,
        fine_grained_jaccard=fg_jacc,
        compression_ratio=comp_ratio,
        witness_nodes=w_nodes,
        witness_edges=w_edges,
        minimality_passed=min_passed,
        clause_class_passed=_extract_clause_class_flags(audit),
        failed=False,
        failure_reason=None,
    )


def evaluate_cypherbench(
    predictions: Sequence[CypherBenchPredictionItem],
    gold_references: Mapping[str, GoldReferenceRecord],
) -> CypherBenchEvalSummary:
    """Evaluate a batch of CypherBench predictions against precomputed gold references."""
    if not predictions:
        return CypherBenchEvalSummary(
            total_queries=0,
            failed_queries=0,
            ex=0.0,
            ex_ci95=(0.0, 0.0, 0.0),
            psjs=0.0,
            fine_grained_eligible_count=0,
            fine_grained_coverage_rate=0.0,
            fine_grained_f1=0.0,
            fine_grained_jaccard=0.0,
            mean_compression_ratio=0.0,
            minimality_pass_rate=0.0,
            minimality_by_clause_class={},
            failure_breakdown={},
            per_query=(),
        )

    scores: list[CypherBenchQueryScore] = []
    failure_breakdown: dict[str, int] = {}

    for pred in predictions:
        if pred.qid not in gold_references:
            raise KeyError(f"Missing GoldReferenceRecord for qid='{pred.qid}'")
        gold_ref = gold_references[pred.qid]
        qscore = score_cypherbench_query(
            gold_ref,
            artifact=pred.artifact,
            predicted_rows=pred.predicted_rows,
            predicted_psjs_node_ids=pred.predicted_psjs_node_ids,
            completion_status=pred.completion_status,
            failed=pred.failed,
            failure_reason=pred.failure_reason,
        )
        scores.append(qscore)
        if qscore.failed:
            reason = qscore.failure_reason or "FAILED"
            failure_breakdown[reason] = failure_breakdown.get(reason, 0) + 1

    total = len(scores)
    failed_count = sum(1 for s in scores if s.failed)
    ex_arr = np.asarray([s.ex_score for s in scores], dtype=np.float64)
    psjs_arr = np.asarray([s.psjs for s in scores], dtype=np.float64)
    comp_arr = np.asarray([s.compression_ratio for s in scores], dtype=np.float64)
    min_arr = np.asarray([1.0 if s.minimality_passed else 0.0 for s in scores], dtype=np.float64)

    fg_scores = [s for s in scores if s.fine_grained_eligible]
    fg_count = len(fg_scores)
    if fg_count > 0:
        fg_f1_mean = float(
            np.mean(
                [
                    s.fine_grained_f1 if s.fine_grained_f1 is not None else 0.0
                    for s in fg_scores
                ]
            )
        )
        fg_jacc_mean = float(
            np.mean(
                [
                    s.fine_grained_jaccard if s.fine_grained_jaccard is not None else 0.0
                    for s in fg_scores
                ]
            )
        )
    else:
        fg_f1_mean = 0.0
        fg_jacc_mean = 0.0

    # Clause-class minimality pass breakdown.
    class_keys = ("monotone_positive", "non_monotone_cert", "soft_semantic")
    by_class: dict[str, ClauseClassPassSummary] = {}
    for ckey in class_keys:
        checked_q = 0
        passed_q = 0
        for s in scores:
            flag = s.clause_class_passed.get(ckey)
            if flag is not None:
                checked_q += 1
                if flag:
                    passed_q += 1
        pass_rate = (passed_q / float(checked_q)) if checked_q > 0 else 1.0
        by_class[ckey] = ClauseClassPassSummary(
            checked_queries=checked_q,
            passed_queries=passed_q,
            pass_rate=pass_rate,
        )

    ex_successes = int(np.sum(ex_arr >= 0.5))
    return CypherBenchEvalSummary(
        total_queries=total,
        failed_queries=failed_count,
        ex=float(np.mean(ex_arr)),
        ex_ci95=wilson_ci_95(ex_successes, total),
        psjs=float(np.mean(psjs_arr)),
        fine_grained_eligible_count=fg_count,
        fine_grained_coverage_rate=fg_count / float(total),
        fine_grained_f1=fg_f1_mean,
        fine_grained_jaccard=fg_jacc_mean,
        mean_compression_ratio=float(np.mean(comp_arr)),
        minimality_pass_rate=float(np.mean(min_arr)),
        minimality_by_clause_class=by_class,
        failure_breakdown=dict(sorted(failure_breakdown.items())),
        per_query=tuple(scores),
    )
