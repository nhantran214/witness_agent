"""Immutable request, schema profile, operator, and clause-plan contracts (R2, R4, R8, KTD4)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DomainId = str | int


class OutputMode(StrEnum):
    """Caller-supplied output contract; never guessed by the LLM (R8)."""

    RANKED_ENTITIES = "RANKED_ENTITIES"
    EXACT_TABLE = "EXACT_TABLE"


class WitnessRerankMode(StrEnum):
    """WitnessRank execution tier for Regime B candidate scoring."""

    TIER1_DETERMINISTIC = "tier1_deterministic"
    LLM_LISTWISE = "llm_listwise"
    DISABLED = "disabled"


class OperatorName(StrEnum):
    """Exact 11 explicit CISC operators in the Hybrid LPG Retrieval Algebra (R4, KTD4)."""

    SCHEMA_INSPECT = "SCHEMA_INSPECT"
    SAMPLE_VALUES = "SAMPLE_VALUES"
    ANCHOR_SEARCH = "ANCHOR_SEARCH"
    TYPED_EXPAND = "TYPED_EXPAND"
    PATTERN_INTERSECT = "PATTERN_INTERSECT"
    SET_COMBINE = "SET_COMBINE"
    CHECK_ABSENCE = "CHECK_ABSENCE"
    AGGREGATE_PROJECT = "AGGREGATE_PROJECT"
    INSPECT_NODES = "INSPECT_NODES"
    SCORE_SEMANTIC = "SCORE_SEMANTIC"
    SUBMIT_WITNESS = "SUBMIT_WITNESS"


ALL_OPERATORS: tuple[OperatorName, ...] = tuple(OperatorName)


class BudgetConfig(BaseModel):
    """Hard execution budget enforced by the agent orchestrator (F2, U6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(default=10, ge=1, le=30)
    max_verifier_rejections: int = Field(default=2, ge=0, le=5)
    max_plan_revisions: int = Field(default=3, ge=0, le=10)
    max_parse_retries: int = Field(default=2, ge=0, le=5)
    max_nodes_touched: int = Field(default=5000, ge=50)
    max_total_tokens: int = Field(default=48000, ge=1000)
    obs_token_cap: int = Field(default=2000, ge=256)
    max_witness_nodes: int = Field(default=50, ge=5)
    max_branch_expand: int = Field(default=500, ge=10)


class QueryRequest(BaseModel):
    """Top-level immutable retrieval request issued by a caller or evaluator (R8)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    output_mode: OutputMode
    budget_config: BudgetConfig = Field(default_factory=BudgetConfig)
    enabled_operators: tuple[OperatorName, ...] = Field(default=ALL_OPERATORS)
    witness_rerank_mode: WitnessRerankMode = Field(
        default=WitnessRerankMode.LLM_LISTWISE
    )
    n_trajectories: int = Field(default=1, ge=1, le=5)

    @field_validator("enabled_operators")
    @classmethod
    def _validate_enabled_operators(
        cls, value: tuple[OperatorName, ...]
    ) -> tuple[OperatorName, ...]:
        if not value:
            raise ValueError("enabled_operators must not be empty")
        if OperatorName.SUBMIT_WITNESS not in value:
            raise ValueError("SUBMIT_WITNESS must remain enabled")
        # Preserve deterministic ordering without duplicates.
        return tuple(dict.fromkeys(value))


class EntityRef(BaseModel):
    """Pinned canonical entity reference stored in ProvenanceDAG for PSJS compilation (KTD4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    domain_id: DomainId
    canonical_name: str | None = None
    element_id: str | None = None


class ClauseType(StrEnum):
    """Semantic categories of decomposed query clauses."""

    ANCHOR_ENTITY = "ANCHOR_ENTITY"
    STRUCTURAL_REL = "STRUCTURAL_REL"
    ATTRIBUTE_PREDICATE = "ATTRIBUTE_PREDICATE"
    NEGATION_ABSENCE = "NEGATION_ABSENCE"
    AGGREGATION_ORDER = "AGGREGATION_ORDER"
    SEMANTIC_TEXT = "SEMANTIC_TEXT"


class ClauseMode(StrEnum):
    """Hard structural/logical verification vs soft textual/semantic ranking."""

    HARD = "HARD"
    SOFT = "SOFT"


class ClauseStatus(StrEnum):
    """Grounding lifecycle state of an individual clause."""

    PENDING = "PENDING"
    GROUNDED = "GROUNDED"
    UNVERIFIED = "UNVERIFIED"


class Clause(BaseModel):
    """Single verifiable clause in a query's ClausePlan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(min_length=1)
    type: ClauseType
    mode: ClauseMode
    target_role: str = Field(min_length=1)
    description: str = Field(default="")
    status: ClauseStatus = Field(default=ClauseStatus.PENDING)
    bound_handle: str | None = None
    pinned_entities: tuple[EntityRef, ...] = Field(default=())


class ClauseUpdate(BaseModel):
    """Targeted update applied to an existing clause during REVISE_PLAN."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str = Field(min_length=1)
    target_role: str | None = None
    description: str | None = None
    status: ClauseStatus | None = None
    mode: ClauseMode | None = None
    bound_handle: str | None = None
    pinned_entities: tuple[EntityRef, ...] | None = None


class PlanRevision(BaseModel):
    """Optional plan refinement attached to an operator call (0 extra steps; no HARD->SOFT)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(min_length=1)
    add_clauses: tuple[Clause, ...] = Field(default=())
    update_clauses: tuple[ClauseUpdate, ...] = Field(default=())


class ClausePlan(BaseModel):
    """Immutable query decomposition plan supporting monotonic revisions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clauses: tuple[Clause, ...] = Field(min_length=1)
    revision_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _unique_clause_ids(self) -> ClausePlan:
        ids = [c.clause_id for c in self.clauses]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate clause_id entries in ClausePlan")
        return self

    def has_soft_clauses(self) -> bool:
        """Return True if any clause in the plan is SOFT."""
        return any(c.mode == ClauseMode.SOFT for c in self.clauses)

    def hard_clauses(self) -> tuple[Clause, ...]:
        """Return all HARD clauses in deterministic order."""
        return tuple(c for c in self.clauses if c.mode == ClauseMode.HARD)

    def ungrounded_hard_clauses(self) -> tuple[Clause, ...]:
        """Return HARD clauses not yet in GROUNDED status."""
        return tuple(
            c
            for c in self.clauses
            if c.mode == ClauseMode.HARD and c.status != ClauseStatus.GROUNDED
        )

    def get_clause(self, clause_id: str) -> Clause:
        """Look up a clause by ID or raise KeyError."""
        for c in self.clauses:
            if c.clause_id == clause_id:
                return c
        raise KeyError(f"Unknown clause_id: {clause_id}")

    def mark_grounded(
        self,
        clause_id: str,
        *,
        bound_handle: str | None = None,
        pinned_entities: tuple[EntityRef, ...] | None = None,
    ) -> ClausePlan:
        """Return a new ClausePlan with the specified clause marked GROUNDED."""
        found = False
        updated: list[Clause] = []
        for c in self.clauses:
            if c.clause_id == clause_id:
                found = True
                updated.append(
                    c.model_copy(
                        update={
                            "status": ClauseStatus.GROUNDED,
                            "bound_handle": (
                                bound_handle if bound_handle is not None else c.bound_handle
                            ),
                            "pinned_entities": (
                                pinned_entities
                                if pinned_entities is not None
                                else c.pinned_entities
                            ),
                        }
                    )
                )
            else:
                updated.append(c)
        if not found:
            raise KeyError(f"Unknown clause_id: {clause_id}")
        return ClausePlan(clauses=tuple(updated), revision_count=self.revision_count)

    def apply_revision(self, revision: PlanRevision) -> ClausePlan:
        """Apply a PlanRevision while strictly forbidding HARD -> SOFT downgrades."""
        by_id: dict[str, Clause] = {c.clause_id: c for c in self.clauses}
        order: list[str] = [c.clause_id for c in self.clauses]

        for upd in revision.update_clauses:
            if upd.clause_id not in by_id:
                raise ValueError(
                    f"Cannot update unknown clause_id '{upd.clause_id}' in plan_revision"
                )
            existing = by_id[upd.clause_id]
            if existing.mode == ClauseMode.HARD and upd.mode == ClauseMode.SOFT:
                raise ValueError(
                    f"Forbidden HARD -> SOFT downgrade on clause '{upd.clause_id}'"
                )
            patch: dict[str, object] = {}
            if upd.target_role is not None:
                patch["target_role"] = upd.target_role
            if upd.description is not None:
                patch["description"] = upd.description
            if upd.status is not None:
                patch["status"] = upd.status
            if upd.mode is not None:
                patch["mode"] = upd.mode
            if upd.bound_handle is not None:
                patch["bound_handle"] = upd.bound_handle
            if upd.pinned_entities is not None:
                patch["pinned_entities"] = upd.pinned_entities
            by_id[upd.clause_id] = existing.model_copy(update=patch)

        for added in revision.add_clauses:
            if added.clause_id in by_id:
                raise ValueError(
                    f"Duplicate clause_id '{added.clause_id}' in plan_revision.add_clauses"
                )
            by_id[added.clause_id] = added
            order.append(added.clause_id)

        return ClausePlan(
            clauses=tuple(by_id[cid] for cid in order),
            revision_count=self.revision_count + 1,
        )


class RelationTripleProfile(BaseModel):
    """Offline storage statistics per (src_label, rel_type, dst_label) triple (SchemaProfiler)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    src_label: str = Field(min_length=1)
    rel_type: str = Field(min_length=1)
    dst_label: str = Field(min_length=1)
    edge_count: int = Field(ge=0)
    reciprocity: float = Field(ge=0.0, le=1.0)
    median_out_deg: float = Field(ge=0.0)
    p99_out_deg: float = Field(ge=0.0)
    is_many_to_one: bool = False
    has_self_loops: bool = False


class SchemaProfile(BaseModel):
    """Immutable graph storage profile persisted inside manifest.json (R2, KTD4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_labels: tuple[str, ...] = Field(default=())
    node_counts: dict[str, int] = Field(default_factory=dict)
    relation_profiles: tuple[RelationTripleProfile, ...] = Field(default=())
    enum_samples: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description="Mapping '<Label>.<prop>' -> top-3 representative values.",
    )
    label_mapping: dict[str, str] = Field(
        default_factory=dict,
        description="Bijective mapping original raw label -> SNAKE_CASE Neo4j label.",
    )
    rel_mapping: dict[str, str] = Field(
        default_factory=dict,
        description="Bijective mapping original raw relation -> SNAKE_CASE Neo4j rel type.",
    )
    node_properties: dict[str, dict[str, str]] = Field(
        default_factory=dict,
        description="Property catalog: Neo4j label -> {property: type}.",
    )
    edge_properties: dict[str, dict[str, str]] = Field(
        default_factory=dict,
        description="Property catalog: Neo4j relationship type -> {property: type}.",
    )


class GraphManifest(BaseModel):
    """Sealed 7-field manifest locked alongside each read-only Neo4j volume (R2, U2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    db_snapshot_id: str = Field(min_length=1)
    db_uuid: str = Field(min_length=1)
    schema_hash: str = Field(min_length=1)
    embedding_model_id: str = Field(min_length=1)
    embedding_dim: int = Field(ge=1)
    dataset_commit_sha: str = Field(min_length=1)
    schema_profile: SchemaProfile
    domain_id_property: Literal["node_idx", "eid"] = "eid"
