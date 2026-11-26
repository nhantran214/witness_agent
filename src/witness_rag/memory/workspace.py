"""Immutable step-indexed WorkingMemory: CandidatePool, handles, WitnessLedger, and StateDigest."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import (
    ClausePlan,
    ClauseStatus,
    DomainId,
    EntityRef,
    OperatorName,
)
from witness_rag.contracts.witness import AbsenceCertificate, GroupWitness, OptimalityCertificate
from witness_rag.memory.provenance_dag import ProvenanceDAG


class PoolEntry(BaseModel):
    """Single entity entry stored inside an immutable CandidatePool (R2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: DomainId
    element_id: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(default=())
    display_name: str = ""
    score: float = 0.0
    is_candidate: bool | None = None
    clause_satisfaction_mask: dict[str, bool] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CandidatePool(BaseModel):
    """Immutable entity pool bound to a PoolHandle (p_k)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str = Field(pattern=r"^p_[1-9]\d*$")
    created_at_step: int = Field(ge=0)
    source_operator: OperatorName
    entries: tuple[PoolEntry, ...] = Field(default=())
    total_matched: int = Field(default=0, ge=0)
    truncated: bool = False
    observed_degree: int | None = Field(default=None, ge=0)
    labels_present: tuple[str, ...] = Field(default=())

    def domain_ids(self) -> tuple[DomainId, ...]:
        return tuple(e.domain_id for e in self.entries)

    def element_ids(self) -> tuple[str, ...]:
        return tuple(e.element_id for e in self.entries)

    def size(self) -> int:
        return len(self.entries)


class ScalarOrTableResult(BaseModel):
    """Immutable scalar or tabular result bound to a ScalarOrTableHandle (s_k)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str = Field(pattern=r"^s_[1-9]\d*$")
    created_at_step: int = Field(ge=0)
    source_operator: OperatorName
    columns: tuple[str, ...] = Field(default=())
    rows: tuple[dict[str, Any], ...] = Field(default=())
    scalar_value: Any = None
    distinct_entity: bool = True
    group_witnesses: tuple[GroupWitness, ...] = Field(default=())
    optimality_certificates: tuple[OptimalityCertificate, ...] = Field(default=())


class WitnessLedger(BaseModel):
    """Immutable ledger tracking clause groundings and non-monotone certificates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_bindings: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description="Mapping clause_id -> bound handles (p_k / s_k).",
    )
    pinned_entities: tuple[EntityRef, ...] = Field(default=())
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    group_witnesses: tuple[GroupWitness, ...] = Field(default=())
    optimality_certificates: tuple[OptimalityCertificate, ...] = Field(default=())

    def bind_clause(self, clause_id: str, handle: str) -> WitnessLedger:
        existing = self.clause_bindings.get(clause_id, ())
        updated_handles = existing if handle in existing else (*existing, handle)
        new_map = dict(self.clause_bindings)
        new_map[clause_id] = updated_handles
        return self.model_copy(update={"clause_bindings": new_map})

    def add_pinned_entities(self, refs: tuple[EntityRef, ...]) -> WitnessLedger:
        if not refs:
            return self
        seen = {(r.label, r.domain_id) for r in self.pinned_entities}
        merged = list(self.pinned_entities)
        for ref in refs:
            key = (ref.label, ref.domain_id)
            if key not in seen:
                seen.add(key)
                merged.append(ref)
        return self.model_copy(update={"pinned_entities": tuple(merged)})

    def add_absence_certificates(
        self, certs: tuple[AbsenceCertificate, ...]
    ) -> WitnessLedger:
        if not certs:
            return self
        return self.model_copy(
            update={"absence_certificates": (*self.absence_certificates, *certs)}
        )

    def add_aggregate_certificates(
        self,
        *,
        group_witnesses: tuple[GroupWitness, ...] = (),
        optimality_certificates: tuple[OptimalityCertificate, ...] = (),
    ) -> WitnessLedger:
        return self.model_copy(
            update={
                "group_witnesses": (*self.group_witnesses, *group_witnesses),
                "optimality_certificates": (
                    *self.optimality_certificates,
                    *optimality_certificates,
                ),
            }
        )


class PoolDigest(BaseModel):
    """Compact summary of an active CandidatePool included in StateDigest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str
    size: int
    total_matched: int
    truncated: bool
    labels_present: tuple[str, ...] = Field(default=())
    top_preview: tuple[str, ...] = Field(default=())


class TableDigest(BaseModel):
    """Compact summary of a ScalarOrTableResult included in StateDigest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str
    columns: tuple[str, ...]
    row_count: int
    scalar_value: Any = None


class StateDigest(BaseModel):
    """Compact, token-bounded working-memory digest emitted after every step (U1, U4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int = Field(ge=0)
    steps_remaining: int = Field(ge=0)
    pools: tuple[PoolDigest, ...] = Field(default=())
    tables: tuple[TableDigest, ...] = Field(default=())
    pinned_entity_count: int = Field(default=0, ge=0)
    clause_statuses: dict[str, ClauseStatus] = Field(default_factory=dict)
    nodes_touched: int = Field(default=0, ge=0)


class Workspace(BaseModel):
    """Immutable step-indexed working memory shared across operators and WitnessClose (U1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    db_snapshot_id: str = Field(min_length=1)
    step_index: int = Field(default=0, ge=0)
    pools: dict[str, CandidatePool] = Field(default_factory=dict)
    tables: dict[str, ScalarOrTableResult] = Field(default_factory=dict)
    provenance_dag: ProvenanceDAG = Field(default_factory=ProvenanceDAG)
    witness_ledger: WitnessLedger = Field(default_factory=WitnessLedger)
    next_pool_seq: int = Field(default=1, ge=1)
    next_table_seq: int = Field(default=1, ge=1)

    def allocate_pool(
        self,
        *,
        operator: OperatorName,
        entries: tuple[PoolEntry, ...],
        parent_handles: tuple[str, ...] = (),
        arguments: dict[str, Any] | None = None,
        total_matched: int | None = None,
        truncated: bool = False,
        observed_degree: int | None = None,
        pinned_entities: tuple[EntityRef, ...] = (),
        absence_certificates: tuple[AbsenceCertificate, ...] = (),
        bound_clause_ids: tuple[str, ...] = (),
    ) -> tuple[Workspace, str]:
        """Immutably allocate a new PoolHandle (`p_k`) and append to ProvenanceDAG."""
        handle = f"p_{self.next_pool_seq}"
        next_step = self.step_index + 1
        labels_present = tuple(
            dict.fromkeys(label for entry in entries for label in entry.labels)
        )
        pool = CandidatePool(
            handle=handle,
            created_at_step=next_step,
            source_operator=operator,
            entries=entries,
            total_matched=len(entries) if total_matched is None else total_matched,
            truncated=truncated,
            observed_degree=observed_degree,
            labels_present=labels_present,
        )
        new_pools = dict(self.pools)
        new_pools[handle] = pool

        new_dag = self.provenance_dag.append(
            step_index=next_step,
            operator=operator,
            output_handle=handle,
            parent_handles=parent_handles,
            arguments=arguments,
            pinned_entities=pinned_entities,
            touched_element_ids=pool.element_ids(),
            touched_domain_ids=pool.domain_ids(),
            absence_certificates=absence_certificates,
        )

        new_ledger = self.witness_ledger.add_pinned_entities(
            pinned_entities
        ).add_absence_certificates(absence_certificates)
        for cid in bound_clause_ids:
            new_ledger = new_ledger.bind_clause(cid, handle)

        new_ws = Workspace(
            db_snapshot_id=self.db_snapshot_id,
            step_index=next_step,
            pools=new_pools,
            tables=self.tables,
            provenance_dag=new_dag,
            witness_ledger=new_ledger,
            next_pool_seq=self.next_pool_seq + 1,
            next_table_seq=self.next_table_seq,
        )
        return new_ws, handle

    def allocate_table(
        self,
        *,
        operator: OperatorName,
        columns: tuple[str, ...],
        rows: tuple[dict[str, Any], ...],
        parent_handles: tuple[str, ...] = (),
        arguments: dict[str, Any] | None = None,
        scalar_value: Any = None,
        distinct_entity: bool = True,
        group_witnesses: tuple[GroupWitness, ...] = (),
        optimality_certificates: tuple[OptimalityCertificate, ...] = (),
        bound_clause_ids: tuple[str, ...] = (),
    ) -> tuple[Workspace, str]:
        """Immutably allocate a new ScalarOrTableHandle (`s_k`) and append to ProvenanceDAG."""
        handle = f"s_{self.next_table_seq}"
        next_step = self.step_index + 1
        table = ScalarOrTableResult(
            handle=handle,
            created_at_step=next_step,
            source_operator=operator,
            columns=columns,
            rows=rows,
            scalar_value=scalar_value,
            distinct_entity=distinct_entity,
            group_witnesses=group_witnesses,
            optimality_certificates=optimality_certificates,
        )
        new_tables = dict(self.tables)
        new_tables[handle] = table

        new_dag = self.provenance_dag.append(
            step_index=next_step,
            operator=operator,
            output_handle=handle,
            parent_handles=parent_handles,
            arguments=arguments,
        )

        new_ledger = self.witness_ledger.add_aggregate_certificates(
            group_witnesses=group_witnesses,
            optimality_certificates=optimality_certificates,
        )
        for cid in bound_clause_ids:
            new_ledger = new_ledger.bind_clause(cid, handle)

        new_ws = Workspace(
            db_snapshot_id=self.db_snapshot_id,
            step_index=next_step,
            pools=self.pools,
            tables=new_tables,
            provenance_dag=new_dag,
            witness_ledger=new_ledger,
            next_pool_seq=self.next_pool_seq,
            next_table_seq=self.next_table_seq + 1,
        )
        return new_ws, handle

    def record_inspection(
        self,
        *,
        operator: OperatorName,
        parent_handles: tuple[str, ...] = (),
        arguments: dict[str, Any] | None = None,
        touched_element_ids: tuple[str, ...] = (),
        touched_domain_ids: tuple[DomainId, ...] = (),
    ) -> Workspace:
        """Record a handle-less inspection step (SCHEMA_INSPECT, SAMPLE_VALUES, INSPECT_NODES)."""
        next_step = self.step_index + 1
        new_dag = self.provenance_dag.append(
            step_index=next_step,
            operator=operator,
            output_handle=None,
            parent_handles=parent_handles,
            arguments=arguments,
            touched_element_ids=touched_element_ids,
            touched_domain_ids=touched_domain_ids,
        )
        return self.model_copy(
            update={"step_index": next_step, "provenance_dag": new_dag}
        )

    def get_pool(self, handle: str) -> CandidatePool:
        if handle not in self.pools:
            raise KeyError(f"Unknown PoolHandle: '{handle}'")
        return self.pools[handle]

    def get_table(self, handle: str) -> ScalarOrTableResult:
        if handle not in self.tables:
            raise KeyError(f"Unknown ScalarOrTableHandle: '{handle}'")
        return self.tables[handle]

    def has_handle(self, handle: str) -> bool:
        return handle in self.pools or handle in self.tables

    def build_state_digest(
        self,
        *,
        clause_plan: ClausePlan,
        max_steps: int,
        preview_limit: int = 3,
    ) -> StateDigest:
        """Produce a compact StateDigest for the agent's next observation."""
        pool_digests = tuple(
            PoolDigest(
                handle=pool.handle,
                size=pool.size(),
                total_matched=pool.total_matched,
                truncated=pool.truncated,
                labels_present=pool.labels_present,
                top_preview=tuple(
                    e.display_name or str(e.domain_id)
                    for e in pool.entries[:preview_limit]
                ),
            )
            for pool in self.pools.values()
        )
        table_digests = tuple(
            TableDigest(
                handle=tbl.handle,
                columns=tbl.columns,
                row_count=len(tbl.rows),
                scalar_value=tbl.scalar_value,
            )
            for tbl in self.tables.values()
        )
        clause_statuses = {c.clause_id: c.status for c in clause_plan.clauses}
        return StateDigest(
            step_index=self.step_index,
            steps_remaining=max(0, max_steps - self.step_index),
            pools=pool_digests,
            tables=table_digests,
            pinned_entity_count=len(self.witness_ledger.pinned_entities),
            clause_statuses=clause_statuses,
            nodes_touched=len(self.provenance_dag.all_touched_element_ids()),
        )
