"""Unit tests for Unit 5: Verifier, Regime A/B Witness Closure, WitnessRank, PCST, MinimalityAudit.

Covers:
  - AE2: Diamond symmetric 2-path redundancy + 4 noise nodes -> strictly 1 minimal branch (|E|=2),
    minimality audit passes on MONOTONIC_POSITIVE & REGIME_B_SOFT, compression_ratio > 0 and
    size_reduction_factor > 1.0, plus comparison across fine_grained / coarse / full_trace / PCST.
  - AE3: Negation AbsenceCertificate, large aggregation (70>50) truncation & OptimalityCertificate,
    union_components disconnected multi-component witness.
  - Bit-identical 0-Neo4j offline replay for both Regime A and Regime B (including permuted inputs).
  - ClauseVerifier: deterministic R8 routing, HARD clause checking, empty_verified gating,
    rejection budget (max_rejections=2), 0-LLM Clause-to-AST coverage check, and Conditional
    1-Row Witness Spot-Check handshake with Phase-1 row cache reuse.
  - MinimalityAudit negative tests across all 3 clause classes.
  - WitnessRank Tier 1 (deterministic) + Tier 2 (listwise mock + 0-LLM trace replay) & PCST.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import (
    build_diamond_symmetric_fixture,
    build_large_aggregation_fixture,
    build_negation_absence_fixture,
    build_union_components_fixture,
)
from witness_rag.compiler.ast_compiler import (
    AbsenceConstraintSpec,
    AggregatePlanSpec,
    AstCypherCompiler,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    EntityRef,
    OperatorName,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.trace import (
    CacheMetadata,
    CandidateEvidenceRecord,
    RetrievalTrace,
    WitnessRankTier2Verdict,
)
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    AggregateResult,
    ClauseProofs,
    CompletionStatus,
    GroupWitness,
    OptimalityCertificate,
    PositiveBinding,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.memory.workspace import PoolEntry, Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import WitnessSubmissionPayload
from witness_rag.witness.minimality_audit import (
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
from witness_rag.witness.regime_b import Phase1RegimeBPayload, close_regime_b_offline
from witness_rag.witness.verifier import (
    ClauseVerifier,
    compute_compiled_query_hash,
    route_regime,
)
from witness_rag.witness.witness_rank import (
    WitnessRankConfig,
    apply_tier2_listwise_rerank,
    build_listwise_rerank_prompt,
    rank_candidates_tier1,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_diamond_regime_b_payload() -> tuple[
    QueryRequest, ClausePlan, Phase1RegimeBPayload, dict[str, str], str
]:
    """Build a Regime B Phase-1 payload on diamond_symmetric with 2 paths + 4 noise nodes."""
    fx = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
    eid = client.element_id_for

    pool_nodes = tuple(
        WitnessNode(
            element_id=mnode.element_id,
            domain_id=mnode.domain_id,
            labels=mnode.labels,
            projected_props=dict(mnode.props),
        )
        for mnode in client.nodes_by_eid.values()
    )
    pool_edges = tuple(
        WitnessEdge(
            edge_id=me.edge_id,
            src=me.src_eid,
            tgt=me.dst_eid,
            rel_type=me.rel_type,
            projected_props=dict(me.props),
        )
        for me in client.edges_by_id.values()
    )

    request = QueryRequest(
        query_id="ae2-diamond",
        query="Which person leads an active project that won the Gold award TargetPrize?",
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    plan = ClausePlan(
        clauses=(
            Clause(
                clause_id="c_leads_won",
                type=ClauseType.STRUCTURAL_REL,
                mode=ClauseMode.HARD,
                target_role="Person",
                description="Person leads a Project that won TargetPrize",
                status=ClauseStatus.GROUNDED,
                pinned_entities=(
                    EntityRef(
                        label="Award",
                        domain_id="t1",
                        canonical_name="TargetPrize",
                        element_id=eid("t1"),
                    ),
                ),
            ),
            Clause(
                clause_id="c_soft_scifi",
                type=ClauseType.SEMANTIC_TEXT,
                mode=ClauseMode.SOFT,
                target_role="Person",
                description="Person associated with sci-fi or LabAlpha",
                status=ClauseStatus.GROUNDED,
            ),
        ),
    )

    cand_a1 = CandidateEvidenceRecord(
        domain_id="a1",
        element_id=eid("a1"),
        labels=("Person",),
        identity_score=0.90,
        context_score=0.86,
        structural_score=1.0,
        clause_scores={"c_soft_scifi": 0.92},
        clause_satisfaction_mask={"c_leads_won": True, "c_soft_scifi": True},
        supporting_node_ids=(eid("a1"), eid("b1"), eid("b2"), eid("t1")),
    )
    cand_n1 = CandidateEvidenceRecord(
        domain_id="n1",
        element_id=eid("n1"),
        labels=("Person",),
        identity_score=0.10,
        context_score=0.12,
        structural_score=0.0,
        clause_scores={"c_soft_scifi": 0.10},
        clause_satisfaction_mask={"c_leads_won": False, "c_soft_scifi": False},
        supporting_node_ids=(eid("n1"), eid("n3")),
    )

    payload = Phase1RegimeBPayload(
        pool_nodes=pool_nodes,
        pool_edges=pool_edges,
        candidates=(cand_a1, cand_n1),
        clause_prop_map={"c_leads_won": ("name", "tier"), "c_soft_scifi": ("name",)},
        soft_thresholds={"c_soft_scifi": 0.50},
        anchor_clause_nodes={"c_leads_won": (eid("t1"),)},
        soft_required_nodes={"c_soft_scifi": (eid("a1"),)},
        trace_node_ids=tuple(n.element_id for n in pool_nodes),
        trace_edge_ids=tuple(e.edge_id for e in pool_edges),
    )
    eid_map = {str(mnode.domain_id): mnode.element_id for mnode in client.nodes_by_eid.values()}
    return request, plan, payload, eid_map, fx.manifest.db_snapshot_id


# ---------------------------------------------------------------------------
# 1. AE2: Diamond Symmetric Minimal 1-Branch Witness & Compression
# ---------------------------------------------------------------------------
class TestAE2DiamondMinimalWitness:
    def test_diamond_fine_grained_picks_strictly_one_branch_and_passes_audit(self) -> None:
        request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
        artifact = close_regime_b_offline(
            trace_id="trace-ae2-diamond",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            max_hops=2,
            query=request.query,
        )

        assert artifact.regime == "REGIME_B"
        assert artifact.ranked_candidates[0].domain_id == "a1"

        ws = artifact.witness_subgraph
        # Strictly 1 minimal branch: a1 -> b1 -> t1 (2 edges, 3 nodes; b2 + 4 noise nodes pruned)
        assert len(ws.edges) == 2
        assert len(ws.nodes) == 3
        kept_dids = {str(n.domain_id) for n in ws.nodes}
        assert kept_dids == {"a1", "b1", "t1"}
        assert "b2" not in kept_dids
        for noise in ("n1", "n2", "n3", "n4"):
            assert noise not in kept_dids

        # Slim property projection pi_{S(Phi)} stripped unreferenced props like context_text
        for wnode in ws.nodes:
            assert "context_text" not in wnode.projected_props
            assert "identity_text" not in wnode.projected_props

        # Compression ratio > 0 and size_reduction_factor (= trace_nodes / witness_nodes) > 1.0
        assert artifact.minimality_audit.compression_ratio > 0.0
        comp_ratio, size_reduction = compute_compression_metrics(
            trace_nodes=len(payload.pool_nodes),
            witness_nodes=len(ws.nodes),
        )
        assert comp_ratio == pytest.approx(artifact.minimality_audit.compression_ratio)
        assert size_reduction > 1.0

        # Class-specific minimality audit passes BOTH MONOTONIC_POSITIVE & REGIME_B_SOFT
        assert artifact.minimality_audit.passed is True
        report = audit_witness_minimality(
            witness_subgraph=ws,
            clause_plan=plan,
            clause_proofs=artifact.clause_proofs,
            ranked_candidates=artifact.ranked_candidates,
            phase1_pool=payload.to_trace_pool(),
            trace_nodes=len(payload.pool_nodes),
            trace_edges=len(payload.pool_edges),
            anchor_element_ids=frozenset({eid_map["t1"]}),
        )
        assert report.passed is True
        assert report.by_clause_class["MONOTONIC_POSITIVE"].passed is True
        assert report.by_clause_class["REGIME_B_SOFT"].passed is True
        assert report.violations == ()

    def test_regime_b_modes_fine_coarse_full_trace_compression_order(self) -> None:
        request, plan, payload, _, snap_id = _make_diamond_regime_b_payload()
        fine = close_regime_b_offline(
            trace_id="t-fine",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            query=request.query,
        )
        coarse = close_regime_b_offline(
            trace_id="t-coarse",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="coarse",
            top_k=1,
            query=request.query,
        )
        full = close_regime_b_offline(
            trace_id="t-full",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="full_trace",
            top_k=1,
            query=request.query,
        )

        assert len(fine.witness_subgraph.edges) == 2
        assert len(coarse.witness_subgraph.edges) <= len(full.witness_subgraph.edges)
        assert len(full.witness_subgraph.nodes) == len(payload.pool_nodes)
        # Fine-grained projects only clause-referenced properties while coarse retains full props
        fine_prop_count = sum(len(n.projected_props) for n in fine.witness_subgraph.nodes)
        coarse_prop_count = sum(len(n.projected_props) for n in coarse.witness_subgraph.nodes)
        assert fine_prop_count < coarse_prop_count

    def test_regime_b_large_local_graph_uses_igraph_steiner_fallback(self) -> None:
        request, plan, payload, _, snap_id = _make_diamond_regime_b_payload()
        # Force branch-and-bound threshold below local graph size so igraph Steiner fallback runs.
        artifact = close_regime_b_offline(
            trace_id="t-steiner",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            exact_node_limit=2,
            query=request.query,
        )
        assert len(artifact.witness_subgraph.edges) == 2
        assert artifact.minimality_audit.passed is True


# ---------------------------------------------------------------------------
# 2. AE3: Negation Absence, Large Aggregation Truncation, Union Components
# ---------------------------------------------------------------------------
class TestAE3CertificatesAndNonMonotonic:
    def test_negation_absence_emits_valid_certificate_and_passes_audit(self) -> None:
        fx = build_negation_absence_fixture()
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        extractor = RegimeAPhase1Extractor(client, registry, compiler)

        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_treats",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="Drug TREATS Hypertension",
                    status=ClauseStatus.GROUNDED,
                ),
                Clause(
                    clause_id="c_no_sev",
                    type=ClauseType.NEGATION_ABSENCE,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="Drug does NOT cause SevereToxicity",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )
        spec = AggregatePlanSpec(
            root_var="d",
            root_label="Drug",
            hops=(
                TraversalHopSpec(
                    src_var="d",
                    rel_var="r_t",
                    dst_var="dis",
                    rel_type="TREATS",
                    dst_label="Disease",
                    dst_filters=(PropertyFilter(prop="name", op="=", value="Hypertension"),),
                ),
            ),
            absence_constraints=(
                AbsenceConstraintSpec(
                    clause_id="c_no_sev",
                    src_var="d",
                    forbidden_rel="CAUSES",
                    src_label="Drug",
                    forbidden_target_label="SideEffect",
                    forbidden_target_entity_ref=EntityRef(
                        label="SideEffect",
                        domain_id="se_severe",
                        canonical_name="SevereToxicity",
                        element_id=client.element_id_for("se_severe"),
                    ),
                ),
            ),
            return_fields=("d.eid", "d.name"),
            distinct_entity=True,
            bound_clause_ids=("c_treats", "c_no_sev"),
        )
        compiled = compiler.compile_aggregate_project(spec)
        payload = extractor.extract(compiled_query=compiled, clause_plan=plan, plan_spec=spec)
        artifact = close_regime_a_offline(
            trace_id="trace-ae3-neg",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            clause_plan=plan,
            phase1=payload,
        )

        agg = artifact.clause_proofs.aggregate_results
        assert agg is not None
        returned_ids = {r["d_eid"] for r in agg.rows}
        assert returned_ids == {"d1", "d3"}
        certs = artifact.clause_proofs.absence_certificates
        assert len(certs) == 2
        assert {c.subject_domain_id for c in certs} == {"d1", "d3"}
        assert all(c.clause_id == "c_no_sev" and c.forbidden_rel == "CAUSES" for c in certs)
        assert artifact.minimality_audit.passed is True
        assert artifact.compiled_psjs_cypher == compiled.cypher

    def test_large_aggregation_truncates_safely_with_optimality_certificate(self) -> None:
        fx = build_large_aggregation_fixture(n_members=120)
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        extractor = RegimeAPhase1Extractor(client, registry, compiler, max_witness_nodes=50)

        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_pub",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Venue",
                    description="Paper PUBLISHED_IN Venue",
                    status=ClauseStatus.GROUNDED,
                ),
                Clause(
                    clause_id="c_argmax",
                    type=ClauseType.AGGREGATION_ORDER,
                    mode=ClauseMode.HARD,
                    target_role="Venue",
                    description="COUNT(Paper) per Venue ORDER BY DESC LIMIT 1",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )
        spec = AggregatePlanSpec(
            root_var="p",
            root_label="Paper",
            hops=(
                TraversalHopSpec(
                    src_var="p",
                    rel_var="r_pub",
                    dst_var="v",
                    rel_type="PUBLISHED_IN",
                    dst_label="Venue",
                ),
            ),
            group_by=("v.eid",),
            agg_fn="COUNT",
            agg_var="p",
            agg_alias="paper_count",
            sort_by="paper_count",
            sort_dir="DESC",
            limit=1,
            bound_clause_ids=("c_pub", "c_argmax"),
        )
        compiled = compiler.compile_aggregate_project(spec)
        payload = extractor.extract(compiled_query=compiled, clause_plan=plan, plan_spec=spec)
        artifact = close_regime_a_offline(
            trace_id="trace-ae3-agg",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            clause_plan=plan,
            phase1=payload,
            max_witness_nodes=50,
        )

        # Exact COUNT == 70, winner == v_top
        agg_res = artifact.clause_proofs.aggregate_results
        assert agg_res is not None
        assert agg_res.rows == ({"v_eid": "v_top", "paper_count": 70},)
        assert artifact.witness_subgraph.witness_truncated is True
        assert artifact.witness_subgraph.group_cardinality == 70

        assert len(agg_res.group_witnesses) == 1
        gw = agg_res.group_witnesses[0]
        assert gw.exact_cardinality == 70
        assert gw.truncated is True
        assert len(gw.sampled_member_element_ids) == 50
        assert len(set(gw.sampled_member_element_ids)) == 50

        # Valid OptimalityCertificate for ARGMAX
        assert len(agg_res.optimality_certificates) == 1
        opt = agg_res.optimality_certificates[0]
        assert opt.sort_dir == "DESC"
        assert opt.winner_value == 70
        assert opt.runner_up_value == 35
        assert opt.total_compared == 3
        assert opt.winner_element_ids == (client.element_id_for("v_top"),)
        assert artifact.minimality_audit.passed is True

    def test_union_components_preserves_disconnected_multicomponent_witness(self) -> None:
        fx = build_union_components_fixture()
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        eid = client.element_id_for

        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_authored",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Researcher",
                    description="Researcher AUTHORED Paper",
                    status=ClauseStatus.GROUNDED,
                ),
                Clause(
                    clause_id="c_filed",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Inventor",
                    description="Inventor FILED Patent",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )
        all_nodes = tuple(
            WitnessNode(
                element_id=n.element_id,
                domain_id=n.domain_id,
                labels=n.labels,
                projected_props=dict(n.props),
            )
            for n in client.nodes_by_eid.values()
        )
        all_edges = tuple(
            WitnessEdge(edge_id=e.edge_id, src=e.src_eid, tgt=e.dst_eid, rel_type=e.rel_type)
            for e in client.edges_by_id.values()
        )
        edge_authored = next(e.edge_id for e in all_edges if e.rel_type == "AUTHORED")
        edge_filed = next(e.edge_id for e in all_edges if e.rel_type == "FILED")

        payload = Phase1RegimeAPayload(
            compiled_psjs_cypher="/* multi-stage fallback UNION */",
            psjs_fallback_mode=True,
            uses_distinct=True,
            exact_rows=(
                {"creator": "r1", "work": "p1"},
                {"creator": "i1", "work": "pat1"},
            ),
            columns=("creator", "work"),
            derivations=(
                RowDerivation(
                    row_index=0,
                    output_row={"creator": "r1", "work": "p1"},
                    node_element_ids=(eid("r1"), eid("p1")),
                    edge_ids=(edge_authored,),
                    clause_ids=("c_authored",),
                ),
                RowDerivation(
                    row_index=1,
                    output_row={"creator": "i1", "work": "pat1"},
                    node_element_ids=(eid("i1"), eid("pat1")),
                    edge_ids=(edge_filed,),
                    clause_ids=("c_filed",),
                ),
            ),
            captured_nodes=all_nodes,
            captured_edges=all_edges,
            clause_node_map={
                "c_authored": (eid("r1"), eid("p1")),
                "c_filed": (eid("i1"), eid("pat1")),
            },
            clause_edge_map={
                "c_authored": (edge_authored,),
                "c_filed": (edge_filed,),
            },
            clause_prop_map={"c_authored": ("name",), "c_filed": ("name",)},
            trace_node_ids=tuple(n.element_id for n in all_nodes),
            trace_edge_ids=tuple(e.edge_id for e in all_edges),
        )

        artifact = close_regime_a_offline(
            trace_id="trace-ae3-union",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            clause_plan=plan,
            phase1=payload,
        )
        assert artifact.psjs_fallback_mode is True
        assert {str(n.domain_id) for n in artifact.witness_subgraph.nodes} == {
            "r1",
            "p1",
            "i1",
            "pat1",
        }
        assert len(artifact.witness_subgraph.edges) == 2
        assert artifact.minimality_audit.passed is True


# ---------------------------------------------------------------------------
# 3. Bit-Identical 0-Neo4j Offline Replay & DISTINCT vs Bag Semantics
# ---------------------------------------------------------------------------
class TestOfflineReplayBitIdentity:
    def test_regime_a_distinct_vs_bag_and_bit_identical_replay(self) -> None:
        fx = build_diamond_symmetric_fixture()
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        eid = client.element_id_for

        nodes = tuple(
            WitnessNode(
                element_id=n.element_id,
                domain_id=n.domain_id,
                labels=n.labels,
                projected_props=dict(n.props),
            )
            for n in client.nodes_by_eid.values()
        )
        edges = tuple(
            WitnessEdge(edge_id=e.edge_id, src=e.src_eid, tgt=e.dst_eid, rel_type=e.rel_type)
            for e in client.edges_by_id.values()
        )
        e_a1_b1 = next(e.edge_id for e in edges if e.src == eid("a1") and e.tgt == eid("b1"))
        e_b1_t1 = next(e.edge_id for e in edges if e.src == eid("b1") and e.tgt == eid("t1"))
        e_a1_b2 = next(e.edge_id for e in edges if e.src == eid("a1") and e.tgt == eid("b2"))
        e_b2_t1 = next(e.edge_id for e in edges if e.src == eid("b2") and e.tgt == eid("t1"))

        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c1",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Award",
                    description="Alice -> Project -> Award",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )

        drv1 = RowDerivation(
            row_index=0,
            output_row={"award": "t1"},
            node_element_ids=(eid("a1"), eid("b1"), eid("t1")),
            edge_ids=(e_a1_b1, e_b1_t1),
            clause_ids=("c1",),
        )
        drv2 = RowDerivation(
            row_index=1,
            output_row={"award": "t1"},
            node_element_ids=(eid("a1"), eid("b2"), eid("t1")),
            edge_ids=(e_a1_b2, e_b2_t1),
            clause_ids=("c1",),
        )

        cypher = (
            "MATCH (a:`Person`)-[:`LEADS`]->(b:`Project`)-[:`WON`]->(t:`Award`) "
            "RETURN DISTINCT t.`eid` AS award"
        )
        p_distinct_1 = Phase1RegimeAPayload(
            compiled_psjs_cypher=cypher,
            uses_distinct=True,
            exact_rows=({"award": "t1"},),
            columns=("award",),
            derivations=(drv1, drv2),
            captured_nodes=nodes,
            captured_edges=edges,
            clause_prop_map={"c1": ("name",)},
            trace_node_ids=tuple(n.element_id for n in nodes),
            trace_edge_ids=tuple(e.edge_id for e in edges),
        )
        p_distinct_2 = Phase1RegimeAPayload(
            compiled_psjs_cypher=cypher,
            uses_distinct=True,
            exact_rows=({"award": "t1"},),
            columns=("award",),
            derivations=(drv2, drv1),
            captured_nodes=tuple(reversed(nodes)),
            captured_edges=tuple(reversed(edges)),
            clause_prop_map={"c1": ("name",)},
            trace_node_ids=tuple(reversed([n.element_id for n in nodes])),
            trace_edge_ids=tuple(reversed([e.edge_id for e in edges])),
        )

        art1 = close_regime_a_offline(
            trace_id="t-rep-a",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            clause_plan=plan,
            phase1=p_distinct_1,
        )
        art2 = close_regime_a_offline(
            trace_id="t-rep-a",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            clause_plan=plan,
            phase1=p_distinct_2,
        )
        assert art1.model_dump_json() == art2.model_dump_json()
        assert len(art1.witness_subgraph.edges) == 2
        assert {str(n.domain_id) for n in art1.witness_subgraph.nodes} == {"a1", "b1", "t1"}
        assert art1.minimality_audit.passed is True

        # Bag semantics (uses_distinct=False): preserves BOTH derivations (4 edges)!
        p_bag = p_distinct_1.model_copy(update={"uses_distinct": False})
        art_bag = close_regime_a_offline(
            trace_id="t-rep-bag",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            clause_plan=plan,
            phase1=p_bag,
        )
        assert len(art_bag.witness_subgraph.edges) == 4
        assert {str(n.domain_id) for n in art_bag.witness_subgraph.nodes} == {
            "a1",
            "b1",
            "b2",
            "t1",
        }

    def test_regime_b_bit_identical_0_neo4j_replay_under_pool_permutation(self) -> None:
        request, plan, payload, _, snap_id = _make_diamond_regime_b_payload()
        trace = RetrievalTrace(
            trace_id="trace-replay-b",
            db_snapshot_id=snap_id,
            request=request,
            output_mode=OutputMode.RANKED_ENTITIES,
            regime="REGIME_B",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_b=payload.to_trace_pool(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded_trace = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded_trace.phase1_regime_b is not None

        # Same Phase-1 content (every persisted field), only the container order differs.
        orig_pool = reloaded_trace.phase1_regime_b
        permuted_pool = orig_pool.model_copy(
            update={
                "pool_nodes": tuple(reversed(orig_pool.pool_nodes)),
                "pool_edges": tuple(reversed(orig_pool.pool_edges)),
                "candidates": tuple(reversed(orig_pool.candidates)),
                "trace_node_ids": tuple(reversed(orig_pool.trace_node_ids)),
                "trace_edge_ids": tuple(reversed(orig_pool.trace_edge_ids)),
            }
        )

        art_a = close_regime_b_offline(
            trace_id="trace-replay-b",
            db_snapshot_id=snap_id,
            clause_plan=reloaded_trace.final_plan,
            phase1=reloaded_trace.phase1_regime_b,
            query=request.query,
        )
        art_b = close_regime_b_offline(
            trace_id="trace-replay-b",
            db_snapshot_id=snap_id,
            clause_plan=reloaded_trace.final_plan,
            phase1=permuted_pool,
            query=request.query,
        )
        assert art_a.model_dump_json() == art_b.model_dump_json()


# ---------------------------------------------------------------------------
# 4. ClauseVerifier Guardrails, Routing, Rejection Budget & Spot-Check Handshake
# ---------------------------------------------------------------------------
class TestClauseVerifier:
    def test_deterministic_routing_ignores_llm_claims(self) -> None:
        plan_hard = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c1",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Movie",
                ),
            )
        )
        req_a = QueryRequest(
            query_id="r-a", query="Count movies", output_mode=OutputMode.EXACT_TABLE
        )
        assert route_regime(req_a, plan_hard) == "REGIME_A"

        req_b = QueryRequest(
            query_id="r-b", query="Recommend movies", output_mode=OutputMode.RANKED_ENTITIES
        )
        assert route_regime(req_b, plan_hard) == "REGIME_B"

    def test_rejects_missing_hard_clause_and_empty_handle_within_budget(self) -> None:
        fx = build_diamond_symmetric_fixture()
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        verifier = ClauseVerifier(registry, max_rejections=2)

        ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
        ws, h_empty = ws.allocate_pool(
            operator=OperatorName.ANCHOR_SEARCH,
            entries=(),
        )
        ws, h_nonempty = ws.allocate_pool(
            operator=OperatorName.ANCHOR_SEARCH,
            entries=(PoolEntry(domain_id="a1", element_id="4:x:0", labels=("Person",)),),
        )

        req = QueryRequest(
            query_id="v-1", query="Find person", output_mode=OutputMode.RANKED_ENTITIES
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_hard_1",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Person",
                    description="Required edge",
                ),
            )
        )

        # 1) Empty handle with empty_verified=False -> rejected (1/2)
        fb1 = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_empty, empty_verified=False),
        )
        assert fb1.accepted is False
        assert fb1.reason_code == "EMPTY_TARGET_HANDLE"
        assert verifier.rejections_used == 1

        # 2) Non-empty handle, missing HARD clause evidence -> rejected (2/2)
        fb2 = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_nonempty, empty_verified=False),
        )
        assert fb2.accepted is False
        assert fb2.reason_code == "MISSING_HARD_CLAUSES"
        assert fb2.missing_hard_clause_ids == ("c_hard_1",)
        assert verifier.rejections_used == 2
        assert verifier.budget_exhausted is True

        # 3) A 3rd invalid submission hits MAX_REJECTIONS_EXCEEDED
        fb3 = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_nonempty, empty_verified=False),
        )
        assert fb3.accepted is False
        assert fb3.reason_code == "MAX_REJECTIONS_EXCEEDED"

    def test_empty_verified_requires_executed_step(self) -> None:
        fx = build_diamond_symmetric_fixture()
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        verifier = ClauseVerifier(registry, max_rejections=2)
        req = QueryRequest(
            query_id="v-empty", query="Any match?", output_mode=OutputMode.RANKED_ENTITIES
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c1",
                    type=ClauseType.NEGATION_ABSENCE,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                ),
            )
        )

        # Fresh workspace with zero executed retrieval steps -> rejected
        ws_empty = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
        fb_fail = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws_empty,
            submission=WitnessSubmissionPayload(empty_verified=True),
        )
        assert fb_fail.accepted is False
        assert fb_fail.reason_code == "EMPTY_UNVERIFIED_NO_EXECUTION"

        # After executing CHECK_ABSENCE -> accepted
        ws_exec, h_abs = ws_empty.allocate_pool(
            operator=OperatorName.CHECK_ABSENCE,
            entries=(),
            bound_clause_ids=("c1",),
        )
        fb_ok = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws_exec,
            submission=WitnessSubmissionPayload(target_handle=h_abs, empty_verified=True),
        )
        assert fb_ok.accepted is True
        assert fb_ok.reason_code == "EMPTY_VERIFIED_ACCEPTED"

    def test_clause_to_ast_coverage_rejects_dropped_entity_and_negation(self) -> None:
        fx = build_negation_absence_fixture()
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        verifier = ClauseVerifier(registry, max_rejections=3)

        ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
        ws, h_tbl = ws.allocate_table(
            operator=OperatorName.AGGREGATE_PROJECT,
            columns=("d_eid",),
            rows=({"d_eid": "d1"},),
            bound_clause_ids=("c_treats", "c_no_tox"),
        )

        req = QueryRequest(
            query_id="v-ast",
            query="Drugs treating Hypertension without SevereToxicity",
            output_mode=OutputMode.EXACT_TABLE,
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_treats",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="TREATS Hypertension",
                    status=ClauseStatus.GROUNDED,
                    pinned_entities=(
                        EntityRef(label="Disease", domain_id="dis1", canonical_name="Hypertension"),
                    ),
                ),
                Clause(
                    clause_id="c_no_tox",
                    type=ClauseType.NEGATION_ABSENCE,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="NOT CAUSES SevereToxicity",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )

        # CompiledQuery DROPPED pinned entity dis1 AND dropped absence_constraints!
        bad_compiled = compiler.compile_aggregate_project(
            AggregatePlanSpec(
                root_var="d",
                root_label="Drug",
                hops=(
                    TraversalHopSpec(
                        src_var="d",
                        rel_var="r",
                        dst_var="dis",
                        rel_type="TREATS",
                        dst_label="Disease",
                    ),
                ),
                return_fields=("d.eid",),
                bound_clause_ids=("c_treats",),
            )
        )
        fb = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_tbl),
            compiled_query=bad_compiled,
            phase1_rows=({"d_eid": "d1"},),
        )
        assert fb.accepted is False
        assert fb.reason_code == "CLAUSE_TO_AST_COVERAGE_FAILED"
        assert "c_no_tox" in fb.missing_hard_clause_ids
        assert any("Disease:dis1" in h for h in fb.repair_hints)

    def test_conditional_1_row_spot_check_on_multi_rel_pair_and_cached_handshake(self) -> None:
        fx = build_diamond_symmetric_fixture()
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        verifier = ClauseVerifier(registry, client=client, max_rejections=2)

        assert registry.is_multi_rel_pair("Person", "Movie") is True

        ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
        ws, h_m = ws.allocate_pool(
            operator=OperatorName.TYPED_EXPAND,
            entries=(
                PoolEntry(
                    domain_id="m1",
                    element_id=client.element_id_for("m1"),
                    labels=("Movie",),
                ),
            ),
            bound_clause_ids=("c_dir",),
        )

        req = QueryRequest(
            query_id="v-spot",
            query="Which movies did Alice direct?",
            output_mode=OutputMode.EXACT_TABLE,
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_dir",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Movie",
                    description="Alice DIRECTED Movie",
                    status=ClauseStatus.GROUNDED,
                ),
            )
        )
        compiled = compiler.compile_aggregate_project(
            AggregatePlanSpec(
                root_var="p",
                root_label="Person",
                root_filters=(PropertyFilter(prop="eid", op="=", value="a1"),),
                hops=(
                    TraversalHopSpec(
                        src_var="p",
                        rel_var="r",
                        dst_var="m",
                        rel_type="DIRECTED",
                        dst_label="Movie",
                    ),
                ),
                return_fields=("m.eid", "m.name"),
                bound_clause_ids=("c_dir",),
            )
        )
        expected_hash = compute_compiled_query_hash(compiled)

        # First submission WITHOUT ack hash -> executes once, caches rows, requests spot-check!
        q_before = client.query_count
        fb1 = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_m),
            compiled_query=compiled,
        )
        assert client.query_count == q_before + 1
        assert fb1.accepted is False
        assert fb1.reason_code == "SPOT_CHECK_REQUIRED"
        assert fb1.spot_check_required is True
        assert fb1.spot_check_hash == expected_hash
        assert fb1.spot_check_sample is not None
        assert "<untrusted_graph_data>" in fb1.spot_check_sample["sample_row"]
        assert "Starlight" in fb1.spot_check_sample["sample_row"]
        assert "multi_rel_pair:Person-Movie" in fb1.spot_check_sample["triggers"]
        assert fb1.cached_phase1_rows == ({"m_eid": "m1", "m_name": "Starlight"},)

        # Resubmission WITH matching spot_check_ack_hash accepts & reuses cached rows (0 queries!)
        q_mid = client.query_count
        fb2 = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(
                target_handle=h_m,
                spot_check_ack_hash=expected_hash,
            ),
            compiled_query=compiled,
        )
        assert client.query_count == q_mid  # Zero re-execution!
        assert fb2.accepted is True
        assert fb2.reason_code == "SPOT_CHECK_CONFIRMED"
        assert fb2.cached_phase1_rows == ({"m_eid": "m1", "m_name": "Starlight"},)

    def test_spot_check_triggers_on_reciprocity_and_count_ceiling(self) -> None:
        fx = build_diamond_symmetric_fixture()
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        verifier = ClauseVerifier(registry, count_ceiling=100, max_rejections=3)

        ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
        ws, h_tbl = ws.allocate_table(
            operator=OperatorName.AGGREGATE_PROJECT,
            columns=("pair_count",),
            rows=({"pair_count": 250},),
            bound_clause_ids=("c_cnt",),
        )

        req = QueryRequest(
            query_id="v-rec", query="Count allied studios", output_mode=OutputMode.EXACT_TABLE
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_cnt",
                    type=ClauseType.AGGREGATION_ORDER,
                    mode=ClauseMode.HARD,
                    target_role="Studio",
                    description="Count allied studio pairs",
                    status=ClauseStatus.GROUNDED,
                ),
            )
        )
        compiled = compiler.compile_aggregate_project(
            AggregatePlanSpec(
                root_var="s1",
                root_label="Studio",
                hops=(
                    TraversalHopSpec(
                        src_var="s1",
                        rel_var="r",
                        dst_var="s2",
                        rel_type="ALLIED_WITH",
                        dst_label="Studio",
                    ),
                ),
                agg_fn="COUNT",
                agg_var="s2",
                agg_alias="pair_count",
                bound_clause_ids=("c_cnt",),
            )
        )
        # Simulate a compiled query where reciprocity was applied WITHOUT symmetry breaking.
        risky_compiled = replace(
            compiled, reciprocity_applied=True, symmetry_breaking_applied=False
        )
        fb = verifier.verify(
            request=req,
            clause_plan=plan,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_tbl),
            compiled_query=risky_compiled,
            phase1_rows=({"pair_count": 250},),
        )
        assert fb.accepted is False
        assert fb.spot_check_required is True
        assert fb.spot_check_sample is not None
        triggers = fb.spot_check_sample["triggers"]
        assert any("count_exceeds_ceiling" in t for t in triggers)
        assert "reciprocity_without_symmetry_breaking" in triggers


# ---------------------------------------------------------------------------
# 5. MinimalityAudit Negative Tests (All 3 Clause Classes)
# ---------------------------------------------------------------------------
class TestMinimalityAuditNegative:
    def test_redundant_edge_in_monotonic_witness_fails_audit(self) -> None:
        request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
        artifact = close_regime_b_offline(
            trace_id="t-neg-edge",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            query=request.query,
        )
        assert artifact.minimality_audit.passed is True

        # Inject 1 redundant noise edge (a1 -> n3) into the monotonic witness!
        noise_edge = WitnessEdge(
            edge_id="e_injected_redundant",
            src=eid_map["a1"],
            tgt=eid_map["n3"],
            rel_type="LEADS",
        )
        noise_node = WitnessNode(
            element_id=eid_map["n3"],
            domain_id="n3",
            labels=("Project",),
            projected_props={"eid": "n3"},
        )
        polluted_ws = artifact.witness_subgraph.model_copy(
            update={
                "nodes": (*artifact.witness_subgraph.nodes, noise_node),
                "edges": (*artifact.witness_subgraph.edges, noise_edge),
            }
        )
        report = audit_witness_minimality(
            witness_subgraph=polluted_ws,
            clause_plan=plan,
            clause_proofs=artifact.clause_proofs,
        )
        assert report.passed is False
        assert report.by_clause_class["MONOTONIC_POSITIVE"].passed is False
        assert any("redundant edge" in v for v in report.violations)

    def test_unreferenced_non_identity_property_fails_monotonic_audit(self) -> None:
        request, plan, payload, _, snap_id = _make_diamond_regime_b_payload()
        artifact = close_regime_b_offline(
            trace_id="t-neg-prop",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            query=request.query,
        )
        n0 = artifact.witness_subgraph.nodes[0]
        polluted_node = n0.model_copy(
            update={"projected_props": {**n0.projected_props, "leaked_unreferenced_prop": "noise"}}
        )
        polluted_ws = artifact.witness_subgraph.model_copy(
            update={"nodes": (polluted_node, *artifact.witness_subgraph.nodes[1:])}
        )
        report = audit_witness_minimality(
            witness_subgraph=polluted_ws,
            clause_plan=plan,
            clause_proofs=artifact.clause_proofs,
        )
        assert report.passed is False
        assert report.by_clause_class["MONOTONIC_POSITIVE"].passed is False
        assert any("non-identity unreferenced property" in v for v in report.violations)

    def test_duplicate_absence_certificate_fails_audit(self) -> None:
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_abs",
                    type=ClauseType.NEGATION_ABSENCE,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="No severe toxicity",
                ),
            )
        )
        cert = AbsenceCertificate(
            clause_id="c_abs",
            subject_element_id="4:x:0",
            subject_domain_id="d1",
            forbidden_rel="CAUSES",
            direction="OUT",
            forbidden_target_label="SideEffect",
            verified_absent=True,
        )
        report = audit_witness_minimality(
            witness_subgraph=WitnessSubgraph(),
            clause_plan=plan,
            clause_proofs=ClauseProofs(absence_certificates=(cert, cert)),
        )
        assert report.passed is False
        assert report.by_clause_class["NON_MONOTONIC_CERTIFICATE"].passed is False
        assert any("duplicate AbsenceCertificate" in v for v in report.violations)

    def test_group_witness_truncation_inconsistency_fails_audit(self) -> None:
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_cnt",
                    type=ClauseType.AGGREGATION_ORDER,
                    mode=ClauseMode.HARD,
                    target_role="Venue",
                    description="Count papers",
                ),
            )
        )
        bad_gw = GroupWitness(
            clause_id="c_cnt",
            group_key={"v_eid": "v_top"},
            agg_fn="COUNT",
            agg_value=70,
            exact_cardinality=70,
            sampled_member_element_ids=tuple(f"4:p:{i}" for i in range(50)),
            truncated=False,  # INCONSISTENT: 70 > max_witness_nodes=50!
        )
        report = audit_witness_minimality(
            witness_subgraph=WitnessSubgraph(witness_truncated=False, group_cardinality=70),
            clause_plan=plan,
            clause_proofs=ClauseProofs(
                aggregate_results=AggregateResult(group_witnesses=(bad_gw,))
            ),
            max_witness_nodes=50,
        )
        assert report.passed is False
        assert any("witness_truncated inconsistency" in v for v in report.violations)

    def test_optimality_certificate_wrong_ordering_fails_audit(self) -> None:
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_max",
                    type=ClauseType.AGGREGATION_ORDER,
                    mode=ClauseMode.HARD,
                    target_role="Venue",
                    description="Max count",
                ),
            )
        )
        bad_opt = OptimalityCertificate(
            clause_id="c_max",
            sort_by="paper_count",
            sort_dir="DESC",
            winner_element_ids=("4:v:0",),
            winner_value=30,
            runner_up_value=70,  # INVALID for DESC!
            total_compared=2,
        )
        report = audit_witness_minimality(
            witness_subgraph=WitnessSubgraph(),
            clause_plan=plan,
            clause_proofs=ClauseProofs(
                aggregate_results=AggregateResult(optimality_certificates=(bad_opt,))
            ),
        )
        assert report.passed is False
        assert any("DESC ordering violated" in v for v in report.violations)

    def test_soft_clause_score_dropped_below_threshold_fails_regime_b_audit(self) -> None:
        request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
        artifact = close_regime_b_offline(
            trace_id="t-neg-soft",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            query=request.query,
        )

        # Custom evaluator returns 0.20 < threshold 0.50 -> MUST FAIL!
        def _broken_soft_eval(
            ws: WitnessSubgraph, cand: CandidateEvidenceRecord, clause_id: str
        ) -> float:
            del ws, cand, clause_id
            return 0.20

        report = audit_witness_minimality(
            witness_subgraph=artifact.witness_subgraph,
            clause_plan=plan,
            clause_proofs=artifact.clause_proofs,
            ranked_candidates=artifact.ranked_candidates,
            phase1_pool=payload.to_trace_pool(),
            soft_score_evaluator=_broken_soft_eval,
            anchor_element_ids=frozenset({eid_map["t1"]}),
        )
        assert report.passed is False
        assert report.by_clause_class["REGIME_B_SOFT"].passed is False
        assert any("dropped below Phase-1 threshold" in v for v in report.violations)

    def test_redundant_non_contributing_edge_in_regime_b_fails_audit(self) -> None:
        request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
        artifact = close_regime_b_offline(
            trace_id="t-neg-soft-edge",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            mode="fine_grained",
            top_k=1,
            query=request.query,
        )
        extra_edge = WitnessEdge(
            edge_id="e_extra_soft_noise",
            src=eid_map["a1"],
            tgt=eid_map["n3"],
            rel_type="LEADS",
        )
        extra_node = WitnessNode(
            element_id=eid_map["n3"],
            domain_id="n3",
            labels=("Project",),
            projected_props={"eid": "n3"},
        )
        c0 = artifact.ranked_candidates[0]
        polluted_slice = c0.witness_slice.model_copy(
            update={
                "nodes": (*c0.witness_slice.nodes, extra_node),
                "edges": (*c0.witness_slice.edges, extra_edge),
            }
        )
        polluted_cand = c0.model_copy(update={"witness_slice": polluted_slice})
        report = audit_witness_minimality(
            witness_subgraph=polluted_slice,
            clause_plan=plan,
            clause_proofs=artifact.clause_proofs,
            ranked_candidates=(polluted_cand,),
            phase1_pool=payload.to_trace_pool(),
            anchor_element_ids=frozenset({eid_map["t1"]}),
        )
        assert report.passed is False
        assert report.by_clause_class["REGIME_B_SOFT"].passed is False


# ---------------------------------------------------------------------------
# 6. WitnessRank (Tier 1 + Tier 2 + 0-LLM Replay) & PCST Baseline
# ---------------------------------------------------------------------------
class _MockListwiseBackend:
    """Deterministic mock backend implementing ListwiseRerankerBackend."""

    def __init__(self, reverse_order: bool = True) -> None:
        self.model_id: str = "mock-listwise-v1"
        self.reverse_order = reverse_order
        self.calls: int = 0
        self.last_prompt: str = ""

    def rerank_listwise(
        self,
        *,
        query: str,
        prompt: str,
        candidate_element_ids: Sequence[str],
        prompt_hash: str,
    ) -> WitnessRankTier2Verdict:
        del query
        self.calls += 1
        self.last_prompt = prompt
        ordered = (
            tuple(reversed(candidate_element_ids))
            if self.reverse_order
            else tuple(candidate_element_ids)
        )
        return WitnessRankTier2Verdict(
            model_id=self.model_id,
            prompt_hash=prompt_hash,
            ranked_element_ids=ordered,
            rationales={eid: "mock-test" for eid in ordered},
            prompt_tokens=120,
            completion_tokens=20,
        )


class TestWitnessRankAndPCST:
    def test_tier1_deterministic_and_tier2_live_plus_0_llm_replay(self) -> None:
        request, plan, payload, eid_map, _ = _make_diamond_regime_b_payload()
        ws_a1 = WitnessSubgraph(
            nodes=(
                WitnessNode(
                    element_id=eid_map["a1"],
                    domain_id="a1",
                    labels=("Person",),
                    projected_props={"name": "Alice"},
                ),
                WitnessNode(
                    element_id=eid_map["b1"],
                    domain_id="b1",
                    labels=("Project",),
                    projected_props={"name": "BridgeAlpha"},
                ),
                WitnessNode(
                    element_id=eid_map["t1"],
                    domain_id="t1",
                    labels=("Award",),
                    projected_props={"name": "TargetPrize"},
                ),
            ),
            edges=(
                WitnessEdge(edge_id="e1", src=eid_map["a1"], tgt=eid_map["b1"], rel_type="LEADS"),
                WitnessEdge(edge_id="e2", src=eid_map["b1"], tgt=eid_map["t1"], rel_type="WON"),
            ),
        )
        ws_n1 = WitnessSubgraph(
            nodes=(
                WitnessNode(
                    element_id=eid_map["n1"],
                    domain_id="n1",
                    labels=("Person",),
                    projected_props={"name": "NoiseOne"},
                ),
            ),
            edges=(),
        )
        witness_map = {eid_map["a1"]: ws_a1, eid_map["n1"]: ws_n1}

        # Tier 1 is bit-identical regardless of input candidate ordering.
        ranked1, bd1 = rank_candidates_tier1(
            candidates=payload.candidates,
            witness_slices=witness_map,
            clause_plan=plan,
            config=WitnessRankConfig(),
        )
        ranked2, _ = rank_candidates_tier1(
            candidates=tuple(reversed(payload.candidates)),
            witness_slices=witness_map,
            clause_plan=plan,
            config=WitnessRankConfig(),
        )
        assert [c.model_dump_json() for c in ranked1] == [c.model_dump_json() for c in ranked2]
        assert ranked1[0].domain_id == "a1"
        assert bd1[0].cov_struct > bd1[1].cov_struct

        # Tier 2 prompt wraps untrusted graph data safely.
        prompt, prompt_hash, packed_eids = build_listwise_rerank_prompt(
            query=request.query,
            candidates=ranked1,
        )
        assert "<untrusted_graph_data>" in prompt
        assert "</untrusted_graph_data>" in prompt
        assert len(prompt_hash) == 64
        assert packed_eids == (eid_map["a1"], eid_map["n1"])

        # Tier 2 live call invokes backend once and records verdict.
        backend = _MockListwiseBackend(reverse_order=True)
        reranked_live, verdict = apply_tier2_listwise_rerank(
            query=request.query,
            tier1_candidates=ranked1,
            backend=backend,
        )
        assert backend.calls == 1
        assert reranked_live[0].domain_id == "n1"
        assert reranked_live[1].domain_id == "a1"

        # Tier 2 replay from RetrievalTrace verdict uses ZERO LLM calls!
        reranked_replay, verdict_replay = apply_tier2_listwise_rerank(
            query=request.query,
            tier1_candidates=ranked1,
            backend=backend,
            replayed_verdict=verdict,
        )
        assert backend.calls == 1  # Still 1: 0 extra LLM calls!
        assert verdict_replay == verdict
        assert [c.domain_id for c in reranked_replay] == [c.domain_id for c in reranked_live]

    def test_pcst_baseline_prunes_noise_and_is_bit_identical(self) -> None:
        _, _, payload, eid_map, _ = _make_diamond_regime_b_payload()
        prizes = {
            eid_map["a1"]: 5.0,
            eid_map["t1"]: 5.0,
            eid_map["b1"]: 0.2,
            eid_map["b2"]: 0.2,
        }
        ws1 = build_pcst_witness(
            nodes=payload.pool_nodes,
            edges=payload.pool_edges,
            node_prizes=prizes,
            root_element_id=eid_map["a1"],
            default_edge_cost=1.0,
        )
        ws2 = build_pcst_witness(
            nodes=tuple(reversed(payload.pool_nodes)),
            edges=tuple(reversed(payload.pool_edges)),
            node_prizes=prizes,
            root_element_id=eid_map["a1"],
            default_edge_cost=1.0,
        )
        assert ws1.model_dump_json() == ws2.model_dump_json()
        kept = {str(n.domain_id) for n in ws1.nodes}
        # Connected minimal tree from a1 to t1: strictly 1 bridge, 0 noise nodes!
        assert {"a1", "t1"}.issubset(kept)
        assert len(ws1.edges) == 2
        assert len(ws1.nodes) == 3
        for noise in ("n1", "n2", "n3", "n4"):
            assert noise not in kept


class TestRegimeBTraceRoundTripIsLossless:
    """R10 / AE2: replay from the persisted RetrievalTrace must equal the *live* closure."""

    def test_live_vs_replayed_from_trace_jsonl_bit_identical(self) -> None:
        request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
        # Non-default costs/relevance so a lossy trace would change the chosen branch.
        e_ids = sorted(e.edge_id for e in payload.pool_edges)
        payload = payload.model_copy(
            update={
                "edge_costs": {eid: 1.0 + 0.1 * i for i, eid in enumerate(e_ids)},
                "edge_relevance": {eid: 0.5 for eid in e_ids},
            }
        )
        live = close_regime_b_offline(
            trace_id="t-rt",
            db_snapshot_id=snap_id,
            clause_plan=plan,
            phase1=payload,
            top_k=1,
            query=request.query,
        )

        trace = RetrievalTrace(
            trace_id="t-rt",
            db_snapshot_id=snap_id,
            request=request,
            output_mode=OutputMode.RANKED_ENTITIES,
            regime="REGIME_B",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_b=payload.to_trace_pool(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded.phase1_regime_b is not None
        restored = Phase1RegimeBPayload.from_trace_pool(reloaded.phase1_regime_b)
        assert restored == payload

        replayed = close_regime_b_offline(
            trace_id="t-rt",
            db_snapshot_id=snap_id,
            clause_plan=reloaded.final_plan,
            phase1=restored,
            top_k=1,
            query=request.query,
        )
        assert replayed.model_dump_json() == live.model_dump_json()


class TestSpecBasedMinimalityAudit:
    """The audit must verify W* against the clause specification, not against bindings that
    the closure derived from W* itself (which makes every check pass by construction)."""

    @staticmethod
    def _chain_with_pendant() -> tuple[WitnessSubgraph, ClausePlan]:
        def node(eid: str) -> WitnessNode:
            return WitnessNode(domain_id=eid, element_id=eid, labels=("X",))

        nodes = tuple(node(n) for n in ("a", "b", "t", "noise"))
        edges = (
            WitnessEdge(edge_id="e_ab", src="a", tgt="b", rel_type="R"),
            WitnessEdge(edge_id="e_bt", src="b", tgt="t", rel_type="R"),
            WitnessEdge(edge_id="e_bn", src="b", tgt="noise", rel_type="R"),  # redundant pendant
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c1",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="X",
                    description="a reaches t",
                    status=ClauseStatus.GROUNDED,
                ),
            )
        )
        return WitnessSubgraph(nodes=nodes, edges=edges), plan

    def test_self_derived_bindings_hide_redundant_edge_but_spec_catches_it(self) -> None:
        w, plan = self._chain_with_pendant()
        # Production-style tautological binding: every witness node/edge bound to the clause.
        proofs = ClauseProofs(
            positive_bindings=(
                PositiveBinding(
                    clause_id="c1",
                    node_element_ids=tuple(n.element_id for n in w.nodes),
                    edge_ids=tuple(e.edge_id for e in w.edges),
                ),
            )
        )
        lenient = audit_witness_minimality(
            witness_subgraph=w, clause_plan=plan, clause_proofs=proofs
        )
        assert lenient.passed  # documents why bindings alone cannot be the oracle

        strict = audit_witness_minimality(
            witness_subgraph=w,
            clause_plan=plan,
            clause_proofs=proofs,
            witness_root="a",
            required_terminal_groups={"c1": frozenset({"t"})},
        )
        assert not strict.passed
        assert any("e_bn" in v for v in strict.violations)

        # Insufficiency: the required terminal is not reachable at all.
        broken = w.model_copy(update={"edges": (w.edges[0], w.edges[2])})
        insufficient = audit_witness_minimality(
            witness_subgraph=broken,
            clause_plan=plan,
            witness_root="a",
            required_terminal_groups={"c1": frozenset({"t"})},
        )
        assert not insufficient.passed
        assert any("c1" in v and "disconnected" in v for v in insufficient.violations)

        # The genuinely minimal chain passes.
        minimal = w.model_copy(
            update={"nodes": w.nodes[:3], "edges": w.edges[:2]}
        )
        ok = audit_witness_minimality(
            witness_subgraph=minimal,
            clause_plan=plan,
            witness_root="a",
            required_terminal_groups={"c1": frozenset({"t"})},
        )
        assert ok.passed, ok.violations

    def test_closure_audit_is_independent_of_the_pruner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If leave-one-out pruning is broken, the artifact's own audit must fail (AE2)."""
        import witness_rag.witness.regime_b as rb

        request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
        # Clause c_leads_won is satisfied by reaching either anchor t1 or b2.
        payload = payload.model_copy(
            update={"anchor_clause_nodes": {"c_leads_won": (eid_map["t1"], eid_map["b2"])}}
        )
        good = close_regime_b_offline(
            trace_id="t", db_snapshot_id=snap_id, clause_plan=plan, phase1=payload,
            top_k=1, query=request.query,
        )
        assert good.minimality_audit.passed

        def _no_prune(**kwargs: object) -> tuple[set[str], set[str]]:
            sel = set(kwargs["selected_edge_ids"])  # type: ignore[arg-type]
            edges_by_eid = kwargs["edges_by_eid"]
            nodes = {kwargs["root_eid"]}  # type: ignore[arg-type]
            for eid in sel:
                e = edges_by_eid[eid]  # type: ignore[index]
                nodes |= {e.src, e.tgt}
            return nodes, sel  # type: ignore[return-value]

        def _path_plus_pendant(**kwargs: object) -> set[str]:
            """Path a1->b1->t1 plus a redundant acyclic branch a1->b2 ending at another anchor:
            no cycle and no non-anchor leaf, so only a spec-based leave-one-out can catch it."""
            local_nodes = kwargs["local_nodes"]
            did = {eid: str(n.domain_id) for eid, n in local_nodes.items()}  # type: ignore[attr-defined]
            wanted = {("a1", "b1"), ("b1", "t1"), ("a1", "b2")}
            return {
                e.edge_id
                for e in kwargs["local_edges"]  # type: ignore[attr-defined]
                if (did.get(e.src), did.get(e.tgt)) in wanted
            }

        monkeypatch.setattr(rb, "_leave_one_out_prune", _no_prune)
        monkeypatch.setattr(rb, "_solve_exact_branch_and_bound", _path_plus_pendant)
        bad = close_regime_b_offline(
            trace_id="t", db_snapshot_id=snap_id, clause_plan=plan, phase1=payload,
            top_k=1, query=request.query,
        )
        assert len(bad.witness_subgraph.edges) > len(good.witness_subgraph.edges)
        assert not bad.minimality_audit.passed


def test_close_regime_b_with_audit_returns_the_spec_based_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callers (orchestrator / fallback) must get the closure's spec-based report instead of
    re-auditing W* without the specification (which would mask non-minimal witnesses)."""
    import witness_rag.witness.regime_b as rb

    request, plan, payload, eid_map, snap_id = _make_diamond_regime_b_payload()
    payload = payload.model_copy(
        update={"anchor_clause_nodes": {"c_leads_won": (eid_map["t1"], eid_map["b2"])}}
    )

    def _no_prune(**kwargs: object) -> tuple[set[str], set[str]]:
        sel = set(kwargs["selected_edge_ids"])  # type: ignore[arg-type]
        nodes = {kwargs["root_eid"]}
        for eid in sel:
            e = kwargs["edges_by_eid"][eid]  # type: ignore[index]
            nodes |= {e.src, e.tgt}
        return nodes, sel  # type: ignore[return-value]

    def _redundant(**kwargs: object) -> set[str]:
        did = {k: str(n.domain_id) for k, n in kwargs["local_nodes"].items()}  # type: ignore[attr-defined]
        wanted = {("a1", "b1"), ("b1", "t1"), ("a1", "b2")}
        return {
            e.edge_id
            for e in kwargs["local_edges"]  # type: ignore[attr-defined]
            if (did.get(e.src), did.get(e.tgt)) in wanted
        }

    monkeypatch.setattr(rb, "_leave_one_out_prune", _no_prune)
    monkeypatch.setattr(rb, "_solve_exact_branch_and_bound", _redundant)
    artifact, report = rb.close_regime_b_offline_with_audit(
        trace_id="t", db_snapshot_id=snap_id, clause_plan=plan, phase1=payload,
        top_k=1, query=request.query,
    )
    assert report.passed is False
    assert report.passed == artifact.minimality_audit.passed
    assert any("leave-one-out" in v for v in report.violations)
