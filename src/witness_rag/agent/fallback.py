"""FallbackWitnessSelector and shared Phase-1 payload builders (U6, AE4)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from witness_rag.compiler.ast_compiler import CompiledQuery
from witness_rag.contracts.clauses import (
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    DomainId,
    OperatorName,
    OutputMode,
    WitnessRerankMode,
)
from witness_rag.contracts.trace import (
    CandidateEvidenceRecord,
    Phase1RegimeABindings,
    Phase1RegimeBPool,
    WitnessRankTier2Verdict,
)
from witness_rag.contracts.witness import (
    ClauseProofs,
    CompletionStatus,
    RankedCandidate,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
)
from witness_rag.memory.workspace import CandidatePool, ScalarOrTableResult, Workspace
from witness_rag.witness.minimality_audit import (
    MinimalityAuditReport,
    audit_witness_minimality,
)
from witness_rag.witness.regime_a import (
    Phase1RegimeAPayload,
    RowDerivation,
    close_regime_a_offline,
    row_derivation_edge_sets,
)
from witness_rag.witness.regime_b import (
    Phase1RegimeBPayload,
    close_regime_b_offline_with_audit,
)
from witness_rag.witness.verifier import RegimeName
from witness_rag.witness.witness_rank import ListwiseRerankerBackend, WitnessRankConfig

_REGIME_B_OP_PRIORITY: dict[OperatorName, int] = {
    OperatorName.SCORE_SEMANTIC: 6,
    OperatorName.CHECK_ABSENCE: 5,
    OperatorName.PATTERN_INTERSECT: 4,
    OperatorName.SET_COMBINE: 3,
    OperatorName.TYPED_EXPAND: 2,
    OperatorName.ANCHOR_SEARCH: 1,
}


@dataclass(frozen=True)
class FallbackCloseResult:
    """Complete fallback witness artifact, audit report, and Phase-1 replay bindings."""

    artifact: WitnessArtifact
    audit_report: MinimalityAuditReport
    selected_handle: str | None
    phase1_regime_a: Phase1RegimeABindings | None = None
    phase1_regime_b: Phase1RegimeBPool | None = None
    tier2_verdict: WitnessRankTier2Verdict | None = None


def compute_unverified_hard_clauses(
    clause_plan: ClausePlan,
    workspace: Workspace,
    *,
    compiled_query: CompiledQuery | None = None,
) -> tuple[str, ...]:
    """Identify HARD clauses in `clause_plan` lacking verifiable proof in `workspace`."""
    missing: list[str] = []
    for clause in clause_plan.hard_clauses():
        if clause.status == ClauseStatus.GROUNDED:
            continue
        if clause.clause_id in workspace.witness_ledger.clause_bindings:
            continue
        if clause.type == ClauseType.NEGATION_ABSENCE and any(
            c.clause_id == clause.clause_id
            for c in workspace.witness_ledger.absence_certificates
        ):
            continue
        if clause.type == ClauseType.AGGREGATION_ORDER and (
            any(
                gw.clause_id == clause.clause_id
                for gw in workspace.witness_ledger.group_witnesses
            )
            or any(
                oc.clause_id == clause.clause_id
                for oc in workspace.witness_ledger.optimality_certificates
            )
        ):
            continue
        if compiled_query is not None and clause.clause_id in compiled_query.bound_clause_ids:
            continue
        missing.append(clause.clause_id)
    return tuple(missing)


def _shortest_path_edges_to_anchors(
    target_eid: str,
    anchor_eids: frozenset[str],
    edges: Sequence[WitnessEdge],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Find a deterministic shortest undirected path from target_eid to any anchor_eid."""
    if not anchor_eids or target_eid in anchor_eids:
        return (target_eid,), ()

    adj: dict[str, list[tuple[str, WitnessEdge]]] = {}
    for edge in sorted(edges, key=lambda e: (e.src, e.rel_type, e.tgt, e.edge_id)):
        adj.setdefault(edge.src, []).append((edge.tgt, edge))
        adj.setdefault(edge.tgt, []).append((edge.src, edge))

    visited: set[str] = {target_eid}
    parent: dict[str, tuple[str, WitnessEdge]] = {}
    queue: deque[str] = deque([target_eid])
    reached: str | None = None

    while queue:
        cur = queue.popleft()
        if cur in anchor_eids:
            reached = cur
            break
        for nxt, edge in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = (cur, edge)
                queue.append(nxt)

    if reached is None:
        return (target_eid,), ()

    path_nodes: list[str] = [reached]
    path_edges: list[str] = []
    cur_node = reached
    while cur_node != target_eid:
        prev_node, edge = parent[cur_node]
        path_edges.append(edge.edge_id)
        path_nodes.append(prev_node)
        cur_node = prev_node
    return tuple(dict.fromkeys(path_nodes)), tuple(dict.fromkeys(path_edges))


def build_phase1_regime_b_payload(
    *,
    pool: CandidatePool | None,
    workspace: Workspace,
    clause_plan: ClausePlan,
    collected_nodes: Sequence[WitnessNode],
    collected_edges: Sequence[WitnessEdge],
    question_scores: Mapping[DomainId, float] | None = None,
) -> Phase1RegimeBPayload:
    """Construct a self-contained Phase1RegimeBPayload from Workspace + collected G_pool.

    `question_scores` (similarity of each candidate to the whole question) become the
    identity/context evidence of the candidates they cover; without them a pool that never
    went through SCORE_SEMANTIC carries no similarity signal and ties on Tier-1.
    """
    nodes_by_eid: dict[str, WitnessNode] = {n.element_id: n for n in collected_nodes}
    edges_by_eid: dict[str, WitnessEdge] = {e.edge_id: e for e in collected_edges}

    candidates: list[CandidateEvidenceRecord] = []
    pool_eids: set[str] = set()
    if pool is not None:
        for entry in pool.entries:
            pool_eids.add(entry.element_id)
            if entry.element_id not in nodes_by_eid:
                nodes_by_eid[entry.element_id] = WitnessNode(
                    domain_id=entry.domain_id,
                    element_id=entry.element_id,
                    labels=entry.labels,
                    projected_props={"name": entry.display_name} if entry.display_name else {},
                    is_candidate=entry.is_candidate,
                )

    # Infer anchor_clause_nodes from ClausePlan pinned_entities and Workspace WitnessLedger.
    eid_by_did = {str(n.domain_id): n.element_id for n in nodes_by_eid.values()}
    anchor_clause_nodes: dict[str, tuple[str, ...]] = {}
    for clause in clause_plan.clauses:
        if not clause.pinned_entities:
            continue
        resolved: list[str] = []
        for ref in clause.pinned_entities:
            if ref.element_id and ref.element_id in nodes_by_eid:
                resolved.append(ref.element_id)
            elif str(ref.domain_id) in eid_by_did:
                resolved.append(eid_by_did[str(ref.domain_id)])
        if resolved:
            anchor_clause_nodes[clause.clause_id] = tuple(dict.fromkeys(resolved))

    if not anchor_clause_nodes and workspace.witness_ledger.pinned_entities:
        pinned_eids: list[str] = []
        for ref in workspace.witness_ledger.pinned_entities:
            eid_cand = ref.element_id or eid_by_did.get(str(ref.domain_id))
            if eid_cand and eid_cand in nodes_by_eid and eid_cand not in pool_eids:
                pinned_eids.append(eid_cand)
        if pinned_eids:
            anchor_cid = next(
                (
                    c.clause_id
                    for c in clause_plan.clauses
                    if c.type in (ClauseType.ANCHOR_ENTITY, ClauseType.STRUCTURAL_REL)
                ),
                clause_plan.clauses[0].clause_id,
            )
            anchor_clause_nodes[anchor_cid] = tuple(dict.fromkeys(pinned_eids))

    # Fall back to earliest ANCHOR_SEARCH pool entries if still empty and distinct from target pool.
    if not anchor_clause_nodes:
        for p_handle, p_obj in workspace.pools.items():
            if pool is not None and p_handle == pool.handle:
                continue
            if p_obj.source_operator == OperatorName.ANCHOR_SEARCH and p_obj.entries:
                cand_anchors = [
                    e.element_id
                    for e in p_obj.entries[:3]
                    if e.element_id in nodes_by_eid and e.element_id not in pool_eids
                ]
                if cand_anchors:
                    anchor_cid = next(
                        (
                            c.clause_id
                            for c in clause_plan.clauses
                            if c.type in (ClauseType.ANCHOR_ENTITY, ClauseType.STRUCTURAL_REL)
                        ),
                        clause_plan.clauses[0].clause_id,
                    )
                    anchor_clause_nodes[anchor_cid] = tuple(dict.fromkeys(cand_anchors))
                    break

    all_anchor_eids = frozenset(
        eid for eids in anchor_clause_nodes.values() for eid in eids
    )
    grounded_hard_ids = {
        c.clause_id
        for c in clause_plan.hard_clauses()
        if c.status == ClauseStatus.GROUNDED
        or c.clause_id in workspace.witness_ledger.clause_bindings
    }
    soft_clause_ids = tuple(
        c.clause_id for c in clause_plan.clauses if c.mode == ClauseMode.SOFT
    )

    if pool is not None:
        all_edges_list = list(edges_by_eid.values())
        for entry in pool.entries:
            mask = dict(entry.clause_satisfaction_mask)
            for cid in grounded_hard_ids:
                mask.setdefault(cid, True)

            sem_score = float(entry.metadata.get("semantic_score", 0.0))
            id_score = float(entry.metadata.get("identity_score", entry.score))
            ctx_score = float(entry.metadata.get("context_score", sem_score))
            if question_scores is not None and entry.domain_id in question_scores:
                id_score = ctx_score = float(question_scores[entry.domain_id])
            struct_score = float(entry.score)

            clause_scores: dict[str, float] = {}
            if sem_score > 0.0 and soft_clause_ids:
                for scid in soft_clause_ids:
                    clause_scores[scid] = sem_score

            sup_nodes, sup_edges = _shortest_path_edges_to_anchors(
                entry.element_id, all_anchor_eids, all_edges_list
            )
            candidates.append(
                CandidateEvidenceRecord(
                    domain_id=entry.domain_id,
                    element_id=entry.element_id,
                    labels=entry.labels,
                    is_candidate=entry.is_candidate,
                    identity_score=id_score,
                    context_score=ctx_score,
                    structural_score=struct_score,
                    clause_scores=clause_scores,
                    clause_satisfaction_mask=mask,
                    supporting_node_ids=sup_nodes,
                    supporting_edge_ids=sup_edges,
                )
            )

    trace_node_ids = tuple(
        dict.fromkeys(
            [
                *workspace.provenance_dag.all_touched_element_ids(),
                *nodes_by_eid.keys(),
            ]
        )
    )
    return Phase1RegimeBPayload(
        pool_nodes=tuple(nodes_by_eid.values()),
        pool_edges=tuple(edges_by_eid.values()),
        candidates=tuple(candidates),
        anchor_clause_nodes=anchor_clause_nodes,
        absence_certificates=workspace.witness_ledger.absence_certificates,
        trace_node_ids=trace_node_ids,
        trace_edge_ids=tuple(edges_by_eid.keys()),
    )


def build_phase1_regime_a_payload_from_workspace(
    *,
    table: ScalarOrTableResult | None,
    pool: CandidatePool | None,
    workspace: Workspace,
    clause_plan: ClausePlan,
    collected_nodes: Sequence[WitnessNode],
    collected_edges: Sequence[WitnessEdge],
    compiled_query: CompiledQuery | None = None,
    max_witness_nodes: int = 50,
    pool_projection: Mapping[str, Mapping[str, Any]] | None = None,
    projection_columns: tuple[str, ...] = (),
) -> Phase1RegimeAPayload:
    """Build a pure-Python Phase1RegimeAPayload from existing Workspace tables/pools (0 Neo4j).

    For a submitted pool, `pool_projection` (element_id -> {column: value}, fetched in Phase 1)
    with `projection_columns` defines the output columns; otherwise rows are (domain_id, name).
    """
    nodes_by_eid: dict[str, WitnessNode] = {n.element_id: n for n in collected_nodes}
    edges_by_eid: dict[str, WitnessEdge] = {e.edge_id: e for e in collected_edges}

    exact_rows: tuple[dict[str, Any], ...] = ()
    columns: tuple[str, ...] = ()
    derivations: list[RowDerivation] = []
    group_witnesses = workspace.witness_ledger.group_witnesses
    opt_certs = workspace.witness_ledger.optimality_certificates

    anchor_eids = frozenset(
        ref.element_id
        for ref in workspace.witness_ledger.pinned_entities
        if ref.element_id and ref.element_id in nodes_by_eid
    )

    if table is not None:
        exact_rows = table.rows
        columns = table.columns or (tuple(exact_rows[0].keys()) if exact_rows else ())
        if table.group_witnesses:
            group_witnesses = table.group_witnesses
        if table.optimality_certificates:
            opt_certs = table.optimality_certificates
        for idx, row in enumerate(exact_rows):
            derivations.append(
                RowDerivation(
                    row_index=idx,
                    output_row=dict(row),
                    node_element_ids=(),
                    edge_ids=(),
                )
            )
    elif pool is not None:
        columns = projection_columns if pool_projection is not None else ("domain_id", "name")
        rows_list: list[dict[str, Any]] = []
        all_edges = list(edges_by_eid.values())
        for idx, entry in enumerate(pool.entries):
            if entry.element_id not in nodes_by_eid:
                nodes_by_eid[entry.element_id] = WitnessNode(
                    domain_id=entry.domain_id,
                    element_id=entry.element_id,
                    labels=entry.labels,
                    projected_props={"name": entry.display_name} if entry.display_name else {},
                    is_candidate=entry.is_candidate,
                )
            if pool_projection is not None:
                props = pool_projection.get(entry.element_id, {})
                row = {col: props.get(col) for col in columns}
            else:
                row = {"domain_id": entry.domain_id, "name": entry.display_name}
            rows_list.append(row)
            p_nodes, p_edges = _shortest_path_edges_to_anchors(
                entry.element_id, anchor_eids, all_edges
            )
            derivations.append(
                RowDerivation(
                    row_index=idx,
                    output_row=row,
                    node_element_ids=p_nodes,
                    edge_ids=p_edges,
                )
            )
        exact_rows = tuple(rows_list)

    trace_node_ids = tuple(
        dict.fromkeys(
            [
                *workspace.provenance_dag.all_touched_element_ids(),
                *nodes_by_eid.keys(),
            ]
        )
    )
    return Phase1RegimeAPayload(
        compiled_psjs_cypher=compiled_query.cypher if compiled_query is not None else "",
        params=dict(compiled_query.params) if compiled_query is not None else {},
        psjs_fallback_mode=(
            compiled_query.psjs_fallback_mode if compiled_query is not None else False
        ),
        uses_distinct=compiled_query.uses_distinct if compiled_query is not None else True,
        exact_rows=exact_rows,
        columns=columns,
        derivations=tuple(derivations),
        captured_nodes=tuple(nodes_by_eid.values()),
        captured_edges=tuple(edges_by_eid.values()),
        group_witnesses=group_witnesses,
        optimality_certificates=opt_certs,
        absence_certificates=workspace.witness_ledger.absence_certificates,
        trace_node_ids=trace_node_ids,
        trace_edge_ids=tuple(edges_by_eid.keys()),
        max_witness_nodes=max_witness_nodes,
    )


def _with_status_and_unverified(
    artifact: WitnessArtifact,
    *,
    status: CompletionStatus,
    unverified_clauses: tuple[str, ...],
) -> WitnessArtifact:
    """Atomically construct WitnessArtifact with updated completion_status & unverified_clauses."""
    updated_proofs: ClauseProofs = artifact.clause_proofs.model_copy(
        update={"unverified_clauses": unverified_clauses}
    )
    return WitnessArtifact(
        trace_id=artifact.trace_id,
        db_snapshot_id=artifact.db_snapshot_id,
        output_mode=artifact.output_mode,
        regime=artifact.regime,
        completion_status=status,
        compiled_psjs_cypher=artifact.compiled_psjs_cypher,
        psjs_fallback_mode=artifact.psjs_fallback_mode,
        witness_subgraph=artifact.witness_subgraph,
        clause_proofs=updated_proofs,
        ranked_candidates=artifact.ranked_candidates,
        minimality_audit=artifact.minimality_audit,
    )


class FallbackWitnessSelector:
    """Graceful-degradation witness selector for budget exhaustion, timeout, or parse failure."""

    def select_best_pool(self, workspace: Workspace) -> CandidatePool | None:
        """Select the best non-empty CandidatePool preferring latest intersection/expansion pool."""
        non_empty = [p for p in workspace.pools.values() if p.size() > 0]
        if not non_empty:
            return None
        return max(
            non_empty,
            key=lambda p: (
                _REGIME_B_OP_PRIORITY.get(p.source_operator, 0),
                p.created_at_step,
                p.handle,
            ),
        )

    def select_best_table(self, workspace: Workspace) -> ScalarOrTableResult | None:
        """Select the latest non-empty ScalarOrTableResult from Workspace."""
        non_empty = [t for t in workspace.tables.values() if len(t.rows) > 0]
        if not non_empty:
            return None
        return max(non_empty, key=lambda t: (t.created_at_step, t.handle))

    def select_and_close(
        self,
        *,
        trace_id: str,
        db_snapshot_id: str,
        output_mode: OutputMode,
        regime: RegimeName,
        clause_plan: ClausePlan,
        workspace: Workspace,
        collected_nodes: Sequence[WitnessNode],
        collected_edges: Sequence[WitnessEdge],
        failure_status: CompletionStatus,
        compiled_query: CompiledQuery | None = None,
        max_witness_nodes: int = 50,
        rerank_mode: WitnessRerankMode = WitnessRerankMode.TIER1_DETERMINISTIC,
        query: str = "",
        tier2_backend: ListwiseRerankerBackend | None = None,
        question_scorer: Callable[[Sequence[DomainId]], Mapping[DomainId, float]] | None = None,
        tier2_describe: Callable[[Sequence[str]], Mapping[str, str]] | None = None,
        pool_override: CandidatePool | None = None,
        rank_config: WitnessRankConfig | None = None,
        closure_top_k: int = 25,
        post_rank: (
            Callable[[tuple[RankedCandidate, ...]], tuple[RankedCandidate, ...]] | None
        ) = None,
    ) -> FallbackCloseResult:
        """Select best available handle, run offline Phase 2 closure, and emit valid artifact.

        `pool_override` (Regime B) replaces the selected pool, e.g. by one of the asked-for type.
        """
        best_table = self.select_best_table(workspace) if regime == "REGIME_A" else None
        best_pool = (
            pool_override if pool_override is not None else self.select_best_pool(workspace)
        )
        selected_handle = (
            best_table.handle
            if best_table is not None
            else (best_pool.handle if best_pool is not None else None)
        )

        unverified = compute_unverified_hard_clauses(
            clause_plan, workspace, compiled_query=compiled_query
        )
        eff_status = failure_status

        has_any_evidence = (
            best_table is not None
            or best_pool is not None
            or bool(workspace.witness_ledger.absence_certificates)
        )
        partial = (CompletionStatus.PARTIAL_BUDGET_EXHAUSTED, CompletionStatus.PARTIAL_RELAXED)
        if not has_any_evidence and eff_status in partial:
            eff_status = CompletionStatus.EMPTY_FAILED

        # Enforce WitnessArtifact invariant: PARTIAL_* statuses need >=1 unverified clause.
        if eff_status in partial and not unverified:
            hard_ids = tuple(c.clause_id for c in clause_plan.hard_clauses())
            unverified = hard_ids if hard_ids else ("submission_unverified",)

        if regime == "REGIME_A":
            phase1_a = build_phase1_regime_a_payload_from_workspace(
                table=best_table,
                pool=None if best_table is not None else best_pool,
                workspace=workspace,
                clause_plan=clause_plan,
                collected_nodes=collected_nodes,
                collected_edges=collected_edges,
                compiled_query=compiled_query,
                max_witness_nodes=max_witness_nodes,
            )
            base_artifact = close_regime_a_offline(
                trace_id=trace_id,
                db_snapshot_id=db_snapshot_id,
                clause_plan=clause_plan,
                phase1=phase1_a,
                max_witness_nodes=max_witness_nodes,
                completion_status=CompletionStatus.EMPTY_VERIFIED,
            )
            final_artifact = _with_status_and_unverified(
                base_artifact,
                status=eff_status,
                unverified_clauses=unverified,
            )
            audit_report = audit_witness_minimality(
                witness_subgraph=final_artifact.witness_subgraph,
                clause_plan=clause_plan,
                clause_proofs=final_artifact.clause_proofs,
                trace_nodes=final_artifact.minimality_audit.trace_nodes,
                trace_edges=max(
                    len(phase1_a.trace_edge_ids),
                    len(final_artifact.witness_subgraph.edges),
                ),
                max_witness_nodes=max_witness_nodes,
                allow_multiple_derivations=(
                    not phase1_a.uses_distinct or bool(phase1_a.group_witnesses)
                ),
                row_derivation_edge_sets=row_derivation_edge_sets(phase1_a),
            )
            return FallbackCloseResult(
                artifact=final_artifact,
                audit_report=audit_report,
                selected_handle=selected_handle,
                phase1_regime_a=phase1_a.to_trace_bindings(),
                phase1_regime_b=None,
            )

        # REGIME_B fallback
        phase1_b = build_phase1_regime_b_payload(
            pool=best_pool,
            workspace=workspace,
            clause_plan=clause_plan,
            collected_nodes=collected_nodes,
            collected_edges=collected_edges,
            question_scores=(
                question_scorer(best_pool.domain_ids())
                if question_scorer is not None and best_pool is not None
                else None
            ),
        )
        base_artifact, audit_report = close_regime_b_offline_with_audit(
            trace_id=trace_id,
            db_snapshot_id=db_snapshot_id,
            clause_plan=clause_plan,
            phase1=phase1_b,
            rerank_mode=rerank_mode,
            query=query,
            tier2_backend=tier2_backend,
            completion_status=CompletionStatus.EMPTY_VERIFIED,
            tier2_describe=tier2_describe,
            rank_config=rank_config,
            top_k=closure_top_k,
            post_rank=post_rank,
        )
        final_artifact = _with_status_and_unverified(
            base_artifact,
            status=eff_status,
            unverified_clauses=unverified,
        )
        # Spec-based audit computed by the closure itself (never re-audit W* without it).
        tier2_verdict: WitnessRankTier2Verdict | None = None
        if tier2_backend is not None and hasattr(tier2_backend, "last_verdict"):
            tier2_verdict = getattr(tier2_backend, "last_verdict", None)

        return FallbackCloseResult(
            artifact=final_artifact,
            audit_report=audit_report,
            selected_handle=selected_handle,
            phase1_regime_a=None,
            phase1_regime_b=phase1_b.to_trace_pool(),
            tier2_verdict=tier2_verdict,
        )
