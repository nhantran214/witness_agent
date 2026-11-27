"""Zero-LLM, Zero-Neo4j Offline Ablation Replay Engine (R10, R12, R14).

Reads persisted `RetrievalTrace` records (+ optional `GoldReferenceRecord` map), enforces
strict `db_snapshot_id` parity and Phase-1 binding completeness, blocks all network and Neo4j
Bolt driver calls via `NetworkIsolationGuard`, and deterministically replays Phase 2 of
`WitnessClose` + Tier-1 `WitnessRank` across all 4 ablation variants:
    - `full_trace`
    - `pcst`
    - `coarse`
    - `fine_grained`
"""

from __future__ import annotations

import csv
import json
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

import neo4j
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import (
    ClauseMode,
    ClauseStatus,
    ClauseType,
    DomainId,
    OutputMode,
    WitnessRerankMode,
)
from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.contracts.trace import RetrievalTrace
from witness_rag.contracts.witness import (
    ClauseProofs,
    CompletionStatus,
    PositiveBinding,
    Regime,
    WitnessArtifact,
    WitnessSubgraph,
)
from witness_rag.eval.cypherbench_eval import (
    ClauseClassPassSummary,
    CypherBenchEvalSummary,
    CypherBenchPredictionItem,
    evaluate_cypherbench,
)
from witness_rag.eval.gold_provenance import GoldReferenceRecord
from witness_rag.eval.stark_eval import (
    StarkEvalSummary,
    evaluate_stark_predictions,
    stark_item_from_artifact,
)
from witness_rag.eval.stats import (
    HolmBonferroniEntry,
    McNemarResult,
    RandomizationResult,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    paired_randomization_test,
)
from witness_rag.operators.observation import count_tokens
from witness_rag.witness.minimality_audit import audit_witness_minimality
from witness_rag.witness.pcst_baseline import build_pcst_witness
from witness_rag.witness.regime_a import close_regime_a_offline
from witness_rag.witness.regime_b import (
    Phase1RegimeBPayload,
    close_regime_b_offline,
)
from witness_rag.witness.witness_rank import WitnessRankConfig, rank_candidates_tier1

AblationVariant = Literal["full_trace", "pcst", "coarse", "fine_grained"]

ALL_ABLATION_VARIANTS: tuple[AblationVariant, ...] = (
    "full_trace",
    "pcst",
    "coarse",
    "fine_grained",
)


class OfflineReplayError(RuntimeError):
    """Raised when offline replay inputs are missing Phase-1 bindings or mismatched."""


class OfflineReplayNetworkError(RuntimeError):
    """Raised when any code attempts socket or Neo4j Bolt network I/O during offline replay."""


class NetworkIsolationGuard:
    """Context manager blocking `socket.create_connection` and `neo4j.GraphDatabase.driver`."""

    _lock = threading.RLock()

    def __init__(self) -> None:
        self._orig_create_connection: Any = None
        self._orig_neo4j_driver: Any = None
        self._orig_async_driver: Any = None
        self._active = False

    def __enter__(self) -> NetworkIsolationGuard:
        self._lock.acquire()
        try:
            self._orig_create_connection = socket.create_connection
            self._orig_neo4j_driver = neo4j.GraphDatabase.__dict__.get("driver")
            self._orig_async_driver = neo4j.AsyncGraphDatabase.__dict__.get("driver")

            def _blocked_create_connection(*args: Any, **kwargs: Any) -> Any:
                raise OfflineReplayNetworkError(
                    "Blocked socket.create_connection during zero-network offline replay (R10)."
                )

            def _blocked_neo4j_driver(*args: Any, **kwargs: Any) -> Any:
                raise OfflineReplayNetworkError(
                    "Blocked neo4j.GraphDatabase.driver during zero-Neo4j offline replay (R10)."
                )

            socket.create_connection = _blocked_create_connection
            neo4j.GraphDatabase.driver = staticmethod(  # type: ignore[method-assign]
                _blocked_neo4j_driver
            )
            if self._orig_async_driver is not None:
                neo4j.AsyncGraphDatabase.driver = staticmethod(  # type: ignore[method-assign]
                    _blocked_neo4j_driver
                )
            self._active = True
            return self
        except Exception:
            self._lock.release()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            if self._active:
                socket.create_connection = self._orig_create_connection
                if self._orig_neo4j_driver is not None:
                    neo4j.GraphDatabase.driver = (  # type: ignore[method-assign]
                        self._orig_neo4j_driver
                    )
                if self._orig_async_driver is not None:
                    neo4j.AsyncGraphDatabase.driver = (  # type: ignore[method-assign]
                        self._orig_async_driver
                    )
                self._active = False
        finally:
            self._lock.release()


class VariantReplaySummary(BaseModel):
    """Per-ablation-variant metrics produced during zero-LLM, zero-Neo4j offline replay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: AblationVariant
    total_traces: int = Field(ge=0)
    mean_witness_nodes: float = Field(ge=0.0)
    mean_witness_edges: float = Field(ge=0.0)
    mean_compression_ratio: float = Field(ge=0.0, le=1.0)
    mean_context_tokens: float = Field(ge=0.0)
    minimality_pass_rate: float = Field(ge=0.0, le=1.0)
    minimality_by_clause_class: dict[str, ClauseClassPassSummary] = Field(default_factory=dict)
    replay_latency_ms: float = Field(default=0.0, ge=0.0)
    stark_summary: StarkEvalSummary | None = None
    cypherbench_summary: CypherBenchEvalSummary | None = None


class PairwiseStatComparison(BaseModel):
    """Paired statistical comparison of `fine_grained` against one ablation baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_variant: AblationVariant
    metric_name: str
    randomization: RandomizationResult | None = None
    mcnemar: McNemarResult | None = None


class OfflineReplayReport(BaseModel):
    """Complete sanitized report emitted by the 0-LLM, 0-Neo4j Offline Replay Engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    db_snapshot_id: str
    total_traces: int = Field(ge=0)
    variants: dict[AblationVariant, VariantReplaySummary] = Field(default_factory=dict)
    pairwise_comparisons: dict[str, PairwiseStatComparison] = Field(default_factory=dict)
    holm_bonferroni: dict[str, HolmBonferroniEntry] = Field(default_factory=dict)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize to a sanitized JSON-safe dict (R14)."""
        sanitized = sanitize_object(self.model_dump(mode="json"))
        assert isinstance(sanitized, dict)
        return sanitized


def load_retrieval_traces_jsonl(path: Path) -> list[RetrievalTrace]:
    """Load persisted `RetrievalTrace` records from a JSONL file."""
    if not path.exists():
        raise OfflineReplayError(f"RetrievalTrace JSONL file not found: {path}")
    traces: list[RetrievalTrace] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        traces.append(RetrievalTrace.from_jsonl(line))
    return traces


def _estimate_artifact_context_tokens(artifact: WitnessArtifact) -> int:
    """Deterministic token estimate of an artifact's serialized witness payload."""
    payload = {
        "nodes": [
            {
                "id": n.domain_id,
                "labels": list(n.labels),
                "props": n.projected_props,
            }
            for n in artifact.witness_subgraph.nodes
        ],
        "edges": [
            {
                "src": e.src,
                "rel": e.rel_type,
                "tgt": e.tgt,
                "props": e.projected_props,
            }
            for e in artifact.witness_subgraph.edges
        ],
    }
    return count_tokens(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str))


def _replay_regime_a_variant(
    trace: RetrievalTrace,
    variant: AblationVariant,
    *,
    max_witness_nodes: int = 50,
) -> WitnessArtifact:
    """Deterministically replay Phase 2 for a Regime A trace under one ablation variant."""
    bindings = trace.phase1_regime_a
    if bindings is None:
        raise OfflineReplayError(
            f"Trace '{trace.trace_id}' (REGIME_A) is missing phase1_regime_a bindings."
        )

    fine_artifact = close_regime_a_offline(
        trace_id=trace.trace_id,
        db_snapshot_id=trace.db_snapshot_id,
        clause_plan=trace.final_plan,
        phase1=bindings,
        max_witness_nodes=max_witness_nodes,
        completion_status=trace.completion_status,
    )
    if variant == "fine_grained":
        return fine_artifact

    captured_nodes_by_eid = {n.element_id: n for n in bindings.captured_nodes}
    captured_edges_by_eid = {e.edge_id: e for e in bindings.captured_edges}
    trace_node_count = max(
        len(captured_nodes_by_eid),
        len(trace.provenance_dag.touched_element_ids),
    )
    trace_edge_count = len(captured_edges_by_eid)

    if variant == "coarse":
        # Minimal witness topology WITHOUT slim property projection pi_{S(Phi)}.
        coarse_nodes = tuple(
            captured_nodes_by_eid.get(n.element_id, n)
            for n in fine_artifact.witness_subgraph.nodes
        )
        coarse_edges = tuple(
            captured_edges_by_eid.get(e.edge_id, e)
            for e in fine_artifact.witness_subgraph.edges
        )
        sub = WitnessSubgraph(
            nodes=coarse_nodes,
            edges=coarse_edges,
            witness_truncated=fine_artifact.witness_subgraph.witness_truncated,
            group_cardinality=fine_artifact.witness_subgraph.group_cardinality,
        )
        audit = audit_witness_minimality(
            witness_subgraph=sub,
            clause_plan=trace.final_plan,
            clause_proofs=fine_artifact.clause_proofs,
            trace_nodes=trace_node_count,
            trace_edges=trace_edge_count,
            max_witness_nodes=max_witness_nodes,
            allow_multiple_derivations=(not bindings.distinct_semantics),
            allow_unreferenced_props=False,
        )
        return fine_artifact.model_copy(
            update={
                "witness_subgraph": sub,
                "minimality_audit": audit.to_contract_audit(),
            }
        )

    if variant == "full_trace":
        sub = WitnessSubgraph(
            nodes=bindings.captured_nodes,
            edges=bindings.captured_edges,
            witness_truncated=fine_artifact.witness_subgraph.witness_truncated,
            group_cardinality=fine_artifact.witness_subgraph.group_cardinality,
        )
        audit = audit_witness_minimality(
            witness_subgraph=sub,
            clause_plan=trace.final_plan,
            clause_proofs=fine_artifact.clause_proofs,
            trace_nodes=trace_node_count,
            trace_edges=trace_edge_count,
            max_witness_nodes=max_witness_nodes,
            allow_multiple_derivations=False,
            allow_unreferenced_props=False,
        )
        return fine_artifact.model_copy(
            update={
                "witness_subgraph": sub,
                "minimality_audit": audit.to_contract_audit(),
            }
        )

    # variant == "pcst": Prize-Collecting Steiner Tree baseline over captured trace graph.
    prizes: dict[str, float] = {}
    for eids in bindings.clause_node_map.values():
        for nid in eids:
            prizes[nid] = prizes.get(nid, 0.0) + 1.0
    for cert in bindings.absence_certificates:
        prizes[cert.subject_element_id] = prizes.get(cert.subject_element_id, 0.0) + 1.0
    if bindings.aggregate_result is not None:
        for gw in bindings.aggregate_result.group_witnesses:
            for nid in gw.sampled_member_element_ids:
                prizes[nid] = prizes.get(nid, 0.0) + 0.75
        for oc in bindings.aggregate_result.optimality_certificates:
            for nid in oc.winner_element_ids:
                prizes[nid] = prizes.get(nid, 0.0) + 1.0
    if not prizes:
        for n in fine_artifact.witness_subgraph.nodes:
            prizes[n.element_id] = 1.0

    pcst_sub = build_pcst_witness(
        nodes=bindings.captured_nodes,
        edges=bindings.captured_edges,
        node_prizes=prizes,
    )
    pcst_sub = pcst_sub.model_copy(
        update={
            "witness_truncated": fine_artifact.witness_subgraph.witness_truncated,
            "group_cardinality": fine_artifact.witness_subgraph.group_cardinality,
        }
    )
    audit = audit_witness_minimality(
        witness_subgraph=pcst_sub,
        clause_plan=trace.final_plan,
        clause_proofs=fine_artifact.clause_proofs,
        trace_nodes=trace_node_count,
        trace_edges=trace_edge_count,
        max_witness_nodes=max_witness_nodes,
        allow_multiple_derivations=(not bindings.distinct_semantics),
        allow_unreferenced_props=False,
    )
    return fine_artifact.model_copy(
        update={
            "witness_subgraph": pcst_sub,
            "minimality_audit": audit.to_contract_audit(),
        }
    )


def _replay_regime_b_pcst(
    trace: RetrievalTrace,
    *,
    top_k: int = 25,
    rank_config: WitnessRankConfig | None = None,
) -> WitnessArtifact:
    """Deterministically replay a Regime B trace using PCST witness extraction + Tier-1 rank."""
    pool = trace.phase1_regime_b
    if pool is None:
        raise OfflineReplayError(
            f"Trace '{trace.trace_id}' (REGIME_B) is missing phase1_regime_b pool."
        )

    ordered_candidates = sorted(
        pool.candidates,
        key=lambda c: (
            -float(c.structural_score),
            -float(c.identity_score),
            -float(c.context_score),
            str(c.domain_id),
            c.element_id,
        ),
    )[:top_k]

    # Collect pinned anchor element IDs from final_plan.
    anchor_eids: set[str] = set()
    eid_by_did = {str(n.domain_id): n.element_id for n in pool.pool_nodes}
    for clause in trace.final_plan.clauses:
        for ref in clause.pinned_entities:
            if ref.element_id:
                anchor_eids.add(ref.element_id)
            elif str(ref.domain_id) in eid_by_did:
                anchor_eids.add(eid_by_did[str(ref.domain_id)])

    witness_slices: dict[str, WitnessSubgraph] = {}
    for cand in ordered_candidates:
        prizes: dict[str, float] = {cand.element_id: 2.0}
        for aid in anchor_eids:
            prizes[aid] = max(prizes.get(aid, 0.0), 1.5)
        for sid in cand.supporting_node_ids:
            prizes[sid] = max(prizes.get(sid, 0.0), 0.8)
        witness_slices[cand.element_id] = build_pcst_witness(
            nodes=pool.pool_nodes,
            edges=pool.pool_edges,
            node_prizes=prizes,
            root_element_id=cand.element_id,
        )

    ranked, _ = rank_candidates_tier1(
        candidates=ordered_candidates,
        witness_slices=witness_slices,
        clause_plan=trace.final_plan,
        config=rank_config,
    )
    overall_witness = ranked[0].witness_slice if ranked else WitnessSubgraph()

    pos_clauses = [
        c
        for c in trace.final_plan.clauses
        if c.mode == ClauseMode.HARD
        and c.type
        in (
            ClauseType.ANCHOR_ENTITY,
            ClauseType.STRUCTURAL_REL,
            ClauseType.ATTRIBUTE_PREDICATE,
        )
    ]
    w_nids = tuple(n.element_id for n in overall_witness.nodes)
    w_eids = tuple(e.edge_id for e in overall_witness.edges)
    positive_bindings = tuple(
        PositiveBinding(
            clause_id=c.clause_id,
            node_element_ids=w_nids,
            edge_ids=w_eids,
            referenced_props=tuple(
                sorted(
                    p
                    for p in pool.clause_prop_map.get(c.clause_id, ())
                    if any(p in n.projected_props for n in overall_witness.nodes)
                    or any(p in e.projected_props for e in overall_witness.edges)
                )
            ),
        )
        for c in pos_clauses
        if (w_nids or w_eids)
    )
    clause_proofs = ClauseProofs(
        positive_bindings=positive_bindings,
        absence_certificates=trace.provenance_dag.absence_certificates,
    )

    trace_node_count = max(
        len(pool.pool_nodes),
        len(trace.provenance_dag.touched_element_ids),
        len(overall_witness.nodes),
    )
    trace_edge_count = max(len(pool.pool_edges), len(overall_witness.edges))
    audit = audit_witness_minimality(
        witness_subgraph=overall_witness,
        clause_plan=trace.final_plan,
        clause_proofs=clause_proofs,
        ranked_candidates=ranked,
        phase1_pool=pool,
        trace_nodes=trace_node_count,
        trace_edges=trace_edge_count,
        anchor_element_ids=frozenset(anchor_eids),
        allow_unreferenced_props=False,
    )
    final_proofs = clause_proofs
    if (
        trace.completion_status
        in (CompletionStatus.PARTIAL_BUDGET_EXHAUSTED, CompletionStatus.PARTIAL_RELAXED)
        and not final_proofs.unverified_clauses
    ):
        unverified = tuple(
            c.clause_id
            for c in trace.final_plan.clauses
            if c.status != ClauseStatus.GROUNDED
        ) or (trace.final_plan.clauses[0].clause_id,)
        final_proofs = final_proofs.model_copy(update={"unverified_clauses": unverified})

    return WitnessArtifact(
        trace_id=trace.trace_id,
        db_snapshot_id=trace.db_snapshot_id,
        output_mode=OutputMode.RANKED_ENTITIES,
        regime=Regime.REGIME_B,
        completion_status=trace.completion_status,
        witness_subgraph=overall_witness,
        clause_proofs=final_proofs,
        ranked_candidates=ranked,
        minimality_audit=audit.to_contract_audit(),
    )


def _replay_regime_b_variant(
    trace: RetrievalTrace,
    variant: AblationVariant,
    *,
    top_k: int = 25,
    rank_config: WitnessRankConfig | None = None,
) -> WitnessArtifact:
    """Deterministically replay Phase 2 + Tier-1 WitnessRank for a Regime B trace."""
    pool = trace.phase1_regime_b
    if pool is None:
        raise OfflineReplayError(
            f"Trace '{trace.trace_id}' (REGIME_B) is missing phase1_regime_b pool."
        )
    if variant == "pcst":
        return _replay_regime_b_pcst(trace, top_k=top_k, rank_config=rank_config)

    payload = Phase1RegimeBPayload.from_trace_pool(
        pool,
        absence_certificates=trace.provenance_dag.absence_certificates,
    )
    return close_regime_b_offline(
        trace_id=trace.trace_id,
        db_snapshot_id=trace.db_snapshot_id,
        clause_plan=trace.final_plan,
        phase1=payload,
        mode=variant,
        top_k=top_k,
        rank_config=rank_config,
        rerank_mode=WitnessRerankMode.TIER1_DETERMINISTIC,
        query=trace.request.query,
        completion_status=trace.completion_status,
    )


def _aggregate_clause_class_minimality(
    artifacts: Sequence[WitnessArtifact],
) -> dict[str, ClauseClassPassSummary]:
    keys = ("monotone_positive", "non_monotone_cert", "soft_semantic")
    out: dict[str, ClauseClassPassSummary] = {}
    for key in keys:
        checked = 0
        passed = 0
        for art in artifacts:
            detail = getattr(art.minimality_audit.by_clause_class, key)
            if detail.checked_count > 0:
                checked += 1
                if detail.passed:
                    passed += 1
        out[key] = ClauseClassPassSummary(
            checked_queries=checked,
            passed_queries=passed,
            pass_rate=(passed / float(checked)) if checked > 0 else 1.0,
        )
    return out


def replay_offline_ablations(
    traces: Sequence[RetrievalTrace],
    *,
    expected_db_snapshot_id: str | None = None,
    gold_references: Mapping[str, GoldReferenceRecord] | None = None,
    stark_answers_by_qid: Mapping[str, Sequence[DomainId]] | None = None,
    stark_candidate_ids: AbstractSet[DomainId] | None = None,
    variants: Sequence[AblationVariant] = ALL_ABLATION_VARIANTS,
    max_witness_nodes: int = 50,
    top_k: int = 25,
    rank_config: WitnessRankConfig | None = None,
    randomization_resamples: int = 10_000,
    randomization_seed: int = 42,
) -> OfflineReplayReport:
    """Replay Phase 2 WitnessClose + Tier-1 WitnessRank across all 4 ablation variants (R10)."""
    if not traces:
        return OfflineReplayReport(
            db_snapshot_id=expected_db_snapshot_id or "",
            total_traces=0,
            variants={},
            pairwise_comparisons={},
            holm_bonferroni={},
        )

    # 1. Strict db_snapshot_id parity and Phase-1 binding validation.
    snapshot_ids = {t.db_snapshot_id for t in traces}
    if len(snapshot_ids) > 1:
        raise OfflineReplayError(
            f"Mixed db_snapshot_id values across RetrievalTraces: {sorted(snapshot_ids)}"
        )
    resolved_snapshot_id = next(iter(snapshot_ids))
    if expected_db_snapshot_id is not None and resolved_snapshot_id != expected_db_snapshot_id:
        raise OfflineReplayError(
            f"RetrievalTrace db_snapshot_id '{resolved_snapshot_id}' does not match "
            f"expected '{expected_db_snapshot_id}'."
        )

    if gold_references is not None:
        for qid, gref in gold_references.items():
            if gref.db_snapshot_id != resolved_snapshot_id:
                raise OfflineReplayError(
                    f"GoldReferenceRecord '{qid}' db_snapshot_id '{gref.db_snapshot_id}' "
                    f"does not match trace db_snapshot_id '{resolved_snapshot_id}'."
                )

    for trace in traces:
        if trace.regime == Regime.REGIME_A and trace.phase1_regime_a is None:
            raise OfflineReplayError(
                f"Trace '{trace.trace_id}' (REGIME_A) missing required phase1_regime_a bindings."
            )
        if trace.regime == Regime.REGIME_B and trace.phase1_regime_b is None:
            raise OfflineReplayError(
                f"Trace '{trace.trace_id}' (REGIME_B) missing required phase1_regime_b pool."
            )

    # 2. Run ALL replay computation strictly inside NetworkIsolationGuard (0 network, 0 Neo4j).
    artifacts_by_variant: dict[AblationVariant, list[WitnessArtifact]] = {}
    latencies_by_variant: dict[AblationVariant, float] = {}
    context_tokens_by_variant: dict[AblationVariant, list[int]] = {}

    with NetworkIsolationGuard():
        for variant in variants:
            t0 = time.perf_counter()
            replayed: list[WitnessArtifact] = []
            tok_counts: list[int] = []
            for trace in traces:
                if trace.regime == Regime.REGIME_A:
                    art = _replay_regime_a_variant(
                        trace,
                        variant,
                        max_witness_nodes=max_witness_nodes,
                    )
                else:
                    art = _replay_regime_b_variant(
                        trace,
                        variant,
                        top_k=top_k,
                        rank_config=rank_config,
                    )
                replayed.append(art)
                tok_counts.append(_estimate_artifact_context_tokens(art))
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            artifacts_by_variant[variant] = replayed
            latencies_by_variant[variant] = elapsed_ms
            context_tokens_by_variant[variant] = tok_counts

        variant_summaries: dict[AblationVariant, VariantReplaySummary] = {}
        for variant in variants:
            replayed = artifacts_by_variant[variant]
            tok_counts = context_tokens_by_variant[variant]
            w_nodes = [len(a.witness_subgraph.nodes) for a in replayed]
            w_edges = [len(a.witness_subgraph.edges) for a in replayed]
            comps = [a.minimality_audit.compression_ratio for a in replayed]
            min_pass = [1.0 if a.minimality_audit.passed else 0.0 for a in replayed]

            stark_sum: StarkEvalSummary | None = None
            if stark_answers_by_qid is not None:
                stark_items = [
                    stark_item_from_artifact(
                        t.request.query_id,
                        art,
                        stark_answers_by_qid[t.request.query_id],
                    )
                    for t, art in zip(traces, replayed, strict=True)
                    if t.request.query_id in stark_answers_by_qid
                ]
                if stark_items:
                    stark_sum = evaluate_stark_predictions(
                        stark_items,
                        candidate_ids=stark_candidate_ids,
                    )

            cb_sum: CypherBenchEvalSummary | None = None
            if gold_references is not None:
                cb_items = [
                    CypherBenchPredictionItem(
                        qid=t.request.query_id,
                        artifact=art,
                        completion_status=art.completion_status,
                    )
                    for t, art in zip(traces, replayed, strict=True)
                    if t.request.query_id in gold_references
                ]
                if cb_items:
                    cb_sum = evaluate_cypherbench(cb_items, gold_references)

            variant_summaries[variant] = VariantReplaySummary(
                variant=variant,
                total_traces=len(replayed),
                mean_witness_nodes=float(np.mean(w_nodes)),
                mean_witness_edges=float(np.mean(w_edges)),
                mean_compression_ratio=float(np.mean(comps)),
                mean_context_tokens=float(np.mean(tok_counts)),
                minimality_pass_rate=float(np.mean(min_pass)),
                minimality_by_clause_class=_aggregate_clause_class_minimality(replayed),
                replay_latency_ms=latencies_by_variant[variant],
                stark_summary=stark_sum,
                cypherbench_summary=cb_sum,
            )

        # 3. Pairwise statistical comparisons + Holm-Bonferroni across baselines vs fine_grained.
        pairwise: dict[str, PairwiseStatComparison] = {}
        pvals_for_holm: dict[str, float] = {}
        if "fine_grained" in variant_summaries:
            fg_arts = artifacts_by_variant["fine_grained"]
            fg_sum = variant_summaries["fine_grained"]
            fg_comps = [a.minimality_audit.compression_ratio for a in fg_arts]

            for base_var in variants:
                if base_var == "fine_grained":
                    continue
                base_arts = artifacts_by_variant[base_var]
                base_sum = variant_summaries[base_var]

                # Compression ratio randomization test.
                base_comps = [a.minimality_audit.compression_ratio for a in base_arts]
                comp_key = f"compression_ratio:fine_grained_vs_{base_var}"
                comp_rand = paired_randomization_test(
                    fg_comps,
                    base_comps,
                    n_resamples=randomization_resamples,
                    seed=randomization_seed,
                )
                pairwise[comp_key] = PairwiseStatComparison(
                    baseline_variant=base_var,
                    metric_name="compression_ratio",
                    randomization=comp_rand,
                )
                pvals_for_holm[comp_key] = comp_rand.p_value

                # Fine-Grained Witness F1 comparison when CypherBench gold refs exist.
                if (
                    fg_sum.cypherbench_summary is not None
                    and base_sum.cypherbench_summary is not None
                ):
                    fg_cb = fg_sum.cypherbench_summary.per_query
                    base_cb = base_sum.cypherbench_summary.per_query
                    fg_f1s = [
                        q.fine_grained_f1
                        for q in fg_cb
                        if q.fine_grained_eligible and q.fine_grained_f1 is not None
                    ]
                    base_f1s = [
                        q.fine_grained_f1
                        for q in base_cb
                        if q.fine_grained_eligible and q.fine_grained_f1 is not None
                    ]
                    if fg_f1s and len(fg_f1s) == len(base_f1s):
                        f1_key = f"fine_grained_f1:fine_grained_vs_{base_var}"
                        f1_rand = paired_randomization_test(
                            fg_f1s,
                            base_f1s,
                            n_resamples=randomization_resamples,
                            seed=randomization_seed,
                        )
                        pairwise[f1_key] = PairwiseStatComparison(
                            baseline_variant=base_var,
                            metric_name="fine_grained_f1",
                            randomization=f1_rand,
                        )
                        pvals_for_holm[f1_key] = f1_rand.p_value

                    ex_key = f"ex:fine_grained_vs_{base_var}"
                    ex_mcn = exact_mcnemar_test(
                        [q.ex_match for q in fg_cb],
                        [q.ex_match for q in base_cb],
                    )
                    pairwise[ex_key] = PairwiseStatComparison(
                        baseline_variant=base_var,
                        metric_name="ex",
                        mcnemar=ex_mcn,
                    )
                    pvals_for_holm[ex_key] = ex_mcn.p_value

                # STaRK Hit@1 / MRR comparison when STaRK answers exist.
                if fg_sum.stark_summary is not None and base_sum.stark_summary is not None:
                    fg_sq = fg_sum.stark_summary.per_query
                    base_sq = base_sum.stark_summary.per_query
                    mrr_key = f"mrr:fine_grained_vs_{base_var}"
                    mrr_rand = paired_randomization_test(
                        [q.mrr for q in fg_sq],
                        [q.mrr for q in base_sq],
                        n_resamples=randomization_resamples,
                        seed=randomization_seed,
                    )
                    pairwise[mrr_key] = PairwiseStatComparison(
                        baseline_variant=base_var,
                        metric_name="mrr",
                        randomization=mrr_rand,
                    )
                    pvals_for_holm[mrr_key] = mrr_rand.p_value

                    h1_key = f"hit_at_1:fine_grained_vs_{base_var}"
                    h1_mcn = exact_mcnemar_test(
                        [q.hit_at_1 >= 0.5 for q in fg_sq],
                        [q.hit_at_1 >= 0.5 for q in base_sq],
                    )
                    pairwise[h1_key] = PairwiseStatComparison(
                        baseline_variant=base_var,
                        metric_name="hit_at_1",
                        mcnemar=h1_mcn,
                    )
                    pvals_for_holm[h1_key] = h1_mcn.p_value

        holm = holm_bonferroni_adjust(pvals_for_holm) if pvals_for_holm else {}

    return OfflineReplayReport(
        db_snapshot_id=resolved_snapshot_id,
        total_traces=len(traces),
        variants=variant_summaries,
        pairwise_comparisons=pairwise,
        holm_bonferroni=holm,
    )


def export_replay_report_json(report: OfflineReplayReport, path: Path) -> None:
    """Write a secret-sanitized JSON summary of `OfflineReplayReport` (R14)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = report.to_safe_dict()
    path.write_text(
        json.dumps(safe_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_replay_report_csv(report: OfflineReplayReport, path: Path) -> None:
    """Write a secret-sanitized CSV table summarizing all replayed ablation variants (R14)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "db_snapshot_id",
        "variant",
        "total_traces",
        "mean_witness_nodes",
        "mean_witness_edges",
        "mean_compression_ratio",
        "mean_context_tokens",
        "minimality_pass_rate",
        "replay_latency_ms",
        "ex",
        "psjs",
        "fine_grained_f1",
        "fine_grained_jaccard",
        "hit_at_1",
        "hit_at_5",
        "recall_at_20",
        "mrr",
    ]
    rows: list[dict[str, Any]] = []
    for variant, summary in report.variants.items():
        cb = summary.cypherbench_summary
        st = summary.stark_summary
        raw_row: dict[str, Any] = {
            "db_snapshot_id": report.db_snapshot_id,
            "variant": variant,
            "total_traces": summary.total_traces,
            "mean_witness_nodes": round(summary.mean_witness_nodes, 4),
            "mean_witness_edges": round(summary.mean_witness_edges, 4),
            "mean_compression_ratio": round(summary.mean_compression_ratio, 6),
            "mean_context_tokens": round(summary.mean_context_tokens, 2),
            "minimality_pass_rate": round(summary.minimality_pass_rate, 6),
            "replay_latency_ms": round(summary.replay_latency_ms, 3),
            "ex": round(cb.ex, 6) if cb is not None else "",
            "psjs": round(cb.psjs, 6) if cb is not None else "",
            "fine_grained_f1": round(cb.fine_grained_f1, 6) if cb is not None else "",
            "fine_grained_jaccard": round(cb.fine_grained_jaccard, 6) if cb is not None else "",
            "hit_at_1": round(st.hit_at_1, 6) if st is not None else "",
            "hit_at_5": round(st.hit_at_5, 6) if st is not None else "",
            "recall_at_20": round(st.recall_at_20, 6) if st is not None else "",
            "mrr": round(st.mrr, 6) if st is not None else "",
        }
        sanitized_row = sanitize_object(raw_row)
        assert isinstance(sanitized_row, dict)
        rows.append(sanitized_row)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
