"""Self-contained RetrievalTrace contracts for deterministic 0-LLM/0-Neo4j replay (R10, R12)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import (
    ClausePlan,
    DomainId,
    EntityRef,
    OperatorName,
    OutputMode,
    PlanRevision,
    QueryRequest,
)
from witness_rag.contracts.sanitizer import sanitize_value
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    AggregateResult,
    CompletionStatus,
    Regime,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
)


class TokenUsage(BaseModel):
    """Per-category token accounting required by R12."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    embedding_tokens: int = Field(default=0, ge=0)

    def total_llm_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.thinking_tokens


class LatencyBreakdown(BaseModel):
    """Component latency accounting (milliseconds) required by R12."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    llm_ms: float = Field(default=0.0, ge=0.0)
    db_ms: float = Field(default=0.0, ge=0.0)
    vector_ms: float = Field(default=0.0, ge=0.0)
    witness_close_ms: float = Field(default=0.0, ge=0.0)
    witness_rank_ms: float = Field(default=0.0, ge=0.0)


class CacheMetadata(BaseModel):
    """Deterministic cache provenance attached to every trajectory (KTD6, R12)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cache_mode: Literal["read_write", "read_only", "record_only"] = "read_write"
    model_id: str = Field(min_length=1)
    seed: int = 0
    trajectory_idx: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    prompt_prefix_hash: str = Field(default="")


class OperatorStepRecord(BaseModel):
    """Single step in the online operator execution trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int = Field(ge=0)
    operator: OperatorName
    arguments: dict[str, Any] = Field(default_factory=dict)
    plan_revision: PlanRevision | None = None
    output_handle: str | None = None
    parent_handles: tuple[str, ...] = Field(default=())
    pinned_entities: tuple[EntityRef, ...] = Field(default=())
    observation_summary: str = ""
    observation_tokens: int = Field(default=0, ge=0)
    memoized: bool = False
    repeated_noop_warning: bool = False
    hub_explosion_warning: bool = False
    error_code: str | None = None
    db_latency_ms: float = Field(default=0.0, ge=0.0)


class RowDerivation(BaseModel):
    """Compact Ganepola-style why-provenance derivation for a single output row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    row_index: int = Field(ge=0)
    output_row: dict[str, Any] = Field(default_factory=dict)
    node_element_ids: tuple[str, ...] = Field(default=())
    edge_ids: tuple[str, ...] = Field(default=())
    clause_ids: tuple[str, ...] = Field(default=())


class Phase1RegimeABindings(BaseModel):
    """Captured Neo4j Phase 1 bindings enabling pure-Python Regime A Phase 2 replay (KTD5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    compiled_psjs_cypher: str = ""
    psjs_fallback_mode: bool = False
    distinct_semantics: bool = True
    raw_rows: tuple[dict[str, Any], ...] = Field(default=())
    captured_nodes: tuple[WitnessNode, ...] = Field(default=())
    captured_edges: tuple[WitnessEdge, ...] = Field(default=())
    clause_node_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    clause_edge_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    clause_prop_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    aggregate_result: AggregateResult | None = None
    # Per-row derivations (why-provenance per output row). Kept so that offline replay rebuilds
    # the same witness as the run; traces written before 2026-12-18 lack it (replay then falls
    # back to the clause maps).
    row_derivations: tuple[RowDerivation, ...] = Field(default=())


class CandidateEvidenceRecord(BaseModel):
    """Phase 1 per-candidate multi-field and structural evidence for Regime B replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: DomainId
    element_id: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(default=())
    is_candidate: bool | None = None
    identity_score: float = 0.0
    context_score: float = 0.0
    structural_score: float = 0.0
    clause_scores: dict[str, float] = Field(default_factory=dict)
    clause_satisfaction_mask: dict[str, bool] = Field(default_factory=dict)
    supporting_node_ids: tuple[str, ...] = Field(default=())
    supporting_edge_ids: tuple[str, ...] = Field(default=())


class Phase1RegimeBPool(BaseModel):
    """Bounded candidate subgraph G_pool captured during Phase 1 for 0-DB Regime B replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pool_nodes: tuple[WitnessNode, ...] = Field(default=())
    pool_edges: tuple[WitnessEdge, ...] = Field(default=())
    candidates: tuple[CandidateEvidenceRecord, ...] = Field(default=())
    clause_prop_map: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    soft_thresholds: dict[str, float] = Field(default_factory=dict)
    # Every Phase-2 input must be persisted, otherwise 0-DB replay silently diverges (R10).
    anchor_clause_nodes: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    soft_required_nodes: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    edge_costs: dict[str, float] = Field(default_factory=dict)
    edge_relevance: dict[str, float] = Field(default_factory=dict)
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    trace_node_ids: tuple[str, ...] = Field(default=())
    trace_edge_ids: tuple[str, ...] = Field(default=())


class WitnessRankTier2Verdict(BaseModel):
    """Persisted online LLM listwise WitnessRank verdict for 0-LLM replay (KTD5, R10)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    ranked_element_ids: tuple[str, ...] = Field(default=())
    rationales: dict[str, str] = Field(default_factory=dict)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class ProvenanceDagSnapshot(BaseModel):
    """Serializable snapshot of the ProvenanceDAG stored inside RetrievalTrace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodes: tuple[dict[str, Any], ...] = Field(default=())
    edges: tuple[tuple[str, str], ...] = Field(default=())
    pinned_entities: tuple[EntityRef, ...] = Field(default=())
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    touched_element_ids: tuple[str, ...] = Field(default=())
    touched_domain_ids: tuple[DomainId, ...] = Field(default=())


class RetrievalTrace(BaseModel):
    """Complete self-contained trajectory record persisted to JSONL (R10, R12, R14)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str = Field(min_length=1)
    db_snapshot_id: str = Field(min_length=1)
    request: QueryRequest
    output_mode: OutputMode
    regime: Regime
    completion_status: CompletionStatus
    initial_plan: ClausePlan
    final_plan: ClausePlan
    steps: tuple[OperatorStepRecord, ...] = Field(default=())
    provenance_dag: ProvenanceDagSnapshot = Field(default_factory=ProvenanceDagSnapshot)
    phase1_regime_a: Phase1RegimeABindings | None = None
    phase1_regime_b: Phase1RegimeBPool | None = None
    witness_rank_tier2: WitnessRankTier2Verdict | None = None
    final_artifact: WitnessArtifact | None = None
    cache_metadata: CacheMetadata
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    verifier_rejections: int = Field(default=0, ge=0)
    spot_check_triggered: bool = False
    error_diagnostics: tuple[str, ...] = Field(default=())
    # Round 8: CypherBench train qids of the AST exemplars shown in the first user turn.
    exemplar_qids: tuple[str, ...] = Field(default=())

    def to_safe_dict(
        self,
        *,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Serialize to a sanitized JSON-safe dict with zero credential leakage (R14)."""
        raw = self.model_dump(mode="json")
        sanitized = sanitize_value(raw, extra_secrets=extra_secrets)
        assert isinstance(sanitized, dict)
        return sanitized

    def to_jsonl(self, *, extra_secrets: tuple[str, ...] = ()) -> str:
        """Serialize to a single sanitized JSONL line."""
        return json.dumps(
            self.to_safe_dict(extra_secrets=extra_secrets),
            ensure_ascii=False,
            sort_keys=True,
        )

    @classmethod
    def from_jsonl(cls, line: str) -> RetrievalTrace:
        """Deserialize a RetrievalTrace from a JSONL line."""
        return cls.model_validate_json(line)
