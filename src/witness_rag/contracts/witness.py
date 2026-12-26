"""Immutable WitnessArtifact, clause proofs, and class-specific minimality contracts (R7, R8)."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from witness_rag.contracts.clauses import DomainId, OutputMode
from witness_rag.contracts.graph_elements import WitnessEdge as WitnessEdge
from witness_rag.contracts.graph_elements import WitnessNode as WitnessNode
from witness_rag.contracts.proof import AnswerCover, AnswerProof, EvidenceLevel, QuestionMatch
from witness_rag.contracts.sanitizer import sanitize_value


class Regime(StrEnum):
    """Deterministic witness closure regime selected from output_mode + ClausePlan."""

    REGIME_A = "REGIME_A"
    REGIME_B = "REGIME_B"


class CompletionStatus(StrEnum):
    """Exhaustive termination status taxonomy for every retrieval run (R7)."""

    VERIFIED_COMPLETE = "VERIFIED_COMPLETE"
    EMPTY_VERIFIED = "EMPTY_VERIFIED"
    PARTIAL_BUDGET_EXHAUSTED = "PARTIAL_BUDGET_EXHAUSTED"
    # RANKED_ENTITIES: no candidate satisfies every hard clause; candidates from the
    # trajectory's pools are ranked by the clauses they do satisfy and question similarity.
    PARTIAL_RELAXED = "PARTIAL_RELAXED"
    TIMEOUT_FALLBACK = "TIMEOUT_FALLBACK"
    EMPTY_FAILED = "EMPTY_FAILED"
    LLM_PARSE_FAILURE = "LLM_PARSE_FAILURE"


class WitnessSubgraph(BaseModel):
    """Minimal projected subgraph W* returned alongside WitnessArtifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodes: tuple[WitnessNode, ...] = Field(default=())
    edges: tuple[WitnessEdge, ...] = Field(default=())
    witness_truncated: bool = False
    group_cardinality: int | None = Field(default=None, ge=0)

    def node_element_ids(self) -> frozenset[str]:
        return frozenset(n.element_id for n in self.nodes)

    def edge_ids(self) -> frozenset[str]:
        return frozenset(e.edge_id for e in self.edges)


class PositiveBinding(BaseModel):
    """Minimal positive derivation binding a clause to nodes, edges, and projected properties."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(min_length=1)
    node_element_ids: tuple[str, ...] = Field(default=())
    edge_ids: tuple[str, ...] = Field(default=())
    referenced_props: tuple[str, ...] = Field(default=())


class AbsenceCertificate(BaseModel):
    """Non-monotone witness proving NOT EXISTS / OPTIONAL MATCH ... IS NULL (KTD5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(min_length=1)
    subject_element_id: str = Field(min_length=1)
    subject_domain_id: DomainId
    forbidden_rel: str = Field(min_length=1)
    direction: str = Field(min_length=1)
    forbidden_target_label: str | None = None
    verified_absent: bool = True
    checked_candidate_count: int = Field(default=0, ge=0)


class OptimalityCertificate(BaseModel):
    """Non-monotone witness proving ARGMAX / ORDER BY ... LIMIT k optimality (KTD5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(min_length=1)
    sort_by: str = Field(min_length=1)
    sort_dir: str = Field(min_length=1)
    winner_element_ids: tuple[str, ...] = Field(default=())
    winner_value: Any = None
    runner_up_value: Any = None
    total_compared: int = Field(ge=0)


class GroupWitness(BaseModel):
    """Bounded witness sample with exact cardinality for COUNT / AVG / GROUP BY (KTD5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(min_length=1)
    group_key: dict[str, Any] = Field(default_factory=dict)
    agg_fn: str = Field(min_length=1)
    agg_value: Any
    exact_cardinality: int = Field(ge=0)
    sampled_member_element_ids: tuple[str, ...] = Field(default=())
    truncated: bool = False


class AggregateResult(BaseModel):
    """Deterministic tabular/scalar answer produced by Regime A AGGREGATE_PROJECT."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    columns: tuple[str, ...] = Field(default=())
    rows: tuple[dict[str, Any], ...] = Field(default=())
    group_witnesses: tuple[GroupWitness, ...] = Field(default=())
    optimality_certificates: tuple[OptimalityCertificate, ...] = Field(default=())


class ClauseProofs(BaseModel):
    """Structured per-clause proof records covering monotone and non-monotone operators."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    positive_bindings: tuple[PositiveBinding, ...] = Field(default=())
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    aggregate_results: AggregateResult | None = None
    unverified_clauses: tuple[str, ...] = Field(default=())


class RankedCandidate(BaseModel):
    """Single ranked candidate in Regime B paired with its minimal witness slice W*(a)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: DomainId
    element_id: str = Field(min_length=1)
    score: float
    rank: int = Field(ge=1)
    witness_slice: WitnessSubgraph = Field(default_factory=WitnessSubgraph)
    clause_satisfaction_mask: dict[str, bool] = Field(default_factory=dict)
    tier1_score: float | None = None
    tier2_rank: int | None = None


class EvidenceEdge(BaseModel):
    """One edge between the first answer and a node that the question names (round 11 G1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mention: str = Field(min_length=1)
    mention_element_id: str = Field(min_length=1)
    rel_type: str = Field(min_length=1)
    edge_id: str = Field(min_length=1)


class ClauseClassAuditDetail(BaseModel):
    """Audit outcome for one semantic clause class (monotone, non-monotone, or soft)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checked_count: int = Field(default=0, ge=0)
    passed_count: int = Field(default=0, ge=0)
    passed: bool = True
    failures: tuple[str, ...] = Field(default=())


class ClauseClassMinimalityReport(BaseModel):
    """Class-specific minimality audit breakdown required by KTD5 & U5."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    monotone_positive: ClauseClassAuditDetail = Field(
        default_factory=ClauseClassAuditDetail
    )
    non_monotone_cert: ClauseClassAuditDetail = Field(
        default_factory=ClauseClassAuditDetail
    )
    soft_semantic: ClauseClassAuditDetail = Field(
        default_factory=ClauseClassAuditDetail
    )


class MinimalityAudit(BaseModel):
    """Automated sufficiency, class-specific minimality, and trace-compression report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    by_clause_class: ClauseClassMinimalityReport = Field(
        default_factory=ClauseClassMinimalityReport
    )
    trace_nodes: int = Field(ge=0)
    witness_nodes: int = Field(ge=0)
    compression_ratio: float = Field(ge=0.0, le=1.0)


class WitnessArtifact(BaseModel):
    """Canonical typed output of the Hybrid LPG Retrieval + WitnessClose engine (R7)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trace_id: str = Field(min_length=1)
    db_snapshot_id: str = Field(min_length=1)
    output_mode: OutputMode
    regime: Regime
    completion_status: CompletionStatus
    compiled_psjs_cypher: str | None = None
    psjs_fallback_mode: bool = False
    witness_subgraph: WitnessSubgraph = Field(default_factory=WitnessSubgraph)
    clause_proofs: ClauseProofs = Field(default_factory=ClauseProofs)
    ranked_candidates: tuple[RankedCandidate, ...] = Field(default=())
    minimality_audit: MinimalityAudit
    # Why the first ranked answer was preferred by graph evidence; not part of the minimal
    # witness, so the minimality audit does not cover it.
    graph_evidence: tuple[EvidenceEdge, ...] = Field(default=())
    # EXACT_TABLE: the executed query with a derivation per row (`witness.checker` re-checks it).
    answer_proof: AnswerProof | None = None
    # RANKED_ENTITIES: how the first answer is connected to what the question names.
    answer_cover: AnswerCover | None = None
    # EXACT_TABLE: which part of the executed query stands for which clause.
    question_match: QuestionMatch | None = None
    evidence_level: EvidenceLevel | None = None

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> WitnessArtifact:
        if (
            self.completion_status
            in (CompletionStatus.PARTIAL_BUDGET_EXHAUSTED, CompletionStatus.PARTIAL_RELAXED)
            and not self.clause_proofs.unverified_clauses
        ):
            raise ValueError(
                f"{self.completion_status} artifacts must record at least one unverified_clause"
            )
        return self

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict passed through the centralized secret sanitizer."""
        raw = self.model_dump(mode="json")
        sanitized = sanitize_value(raw)
        assert isinstance(sanitized, dict)
        return sanitized

    def to_jsonl(self) -> str:
        """Serialize to a single sanitized JSONL line."""
        return json.dumps(self.to_safe_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_jsonl(cls, line: str) -> WitnessArtifact:
        """Deserialize a WitnessArtifact from a JSONL line."""
        return cls.model_validate_json(line)
