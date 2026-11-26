"""Public exports for Unit 5: Witness Closure, Verifier, WitnessRank, Audit & PCST."""

from witness_rag.witness.minimality_audit import (
    DEFAULT_IDENTITY_PROPS,
    ClassAuditResult,
    ClauseAuditClass,
    MinimalityAuditReport,
    PositiveSatisfier,
    SoftScoreEvaluator,
    audit_witness_minimality,
    compute_compression_metrics,
)
from witness_rag.witness.pcst_baseline import build_pcst_witness
from witness_rag.witness.regime_a import (
    Phase1RegimeAPayload,
    RegimeAPhase1Extractor,
    RowDerivation,
    close_regime_a_offline,
)
from witness_rag.witness.regime_b import (
    Phase1RegimeBPayload,
    WitnessClosureMode,
    close_regime_b_offline,
)
from witness_rag.witness.verifier import (
    ClauseVerifier,
    RegimeName,
    VerificationFeedback,
    compute_compiled_query_hash,
    route_regime,
)
from witness_rag.witness.witness_rank import (
    ListwiseRerankerBackend,
    Tier1ScoreBreakdown,
    WitnessRankConfig,
    apply_tier2_listwise_rerank,
    build_listwise_rerank_prompt,
    compute_multi_field_similarity,
    compute_parsimony_cost,
    compute_structural_coverage,
    rank_candidates_tier1,
    serialize_witness_for_rerank,
)

__all__ = [
    "DEFAULT_IDENTITY_PROPS",
    "ClassAuditResult",
    "ClauseAuditClass",
    "ClauseVerifier",
    "ListwiseRerankerBackend",
    "MinimalityAuditReport",
    "Phase1RegimeAPayload",
    "Phase1RegimeBPayload",
    "PositiveSatisfier",
    "RegimeAPhase1Extractor",
    "RegimeName",
    "RowDerivation",
    "SoftScoreEvaluator",
    "Tier1ScoreBreakdown",
    "VerificationFeedback",
    "WitnessClosureMode",
    "WitnessRankConfig",
    "apply_tier2_listwise_rerank",
    "audit_witness_minimality",
    "build_listwise_rerank_prompt",
    "build_pcst_witness",
    "close_regime_a_offline",
    "close_regime_b_offline",
    "compute_compiled_query_hash",
    "compute_compression_metrics",
    "compute_multi_field_similarity",
    "compute_parsimony_cost",
    "compute_structural_coverage",
    "rank_candidates_tier1",
    "route_regime",
    "serialize_witness_for_rerank",
]
