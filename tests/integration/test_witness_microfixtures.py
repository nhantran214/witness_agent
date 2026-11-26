"""End-to-end integration tests across ALL 6 shared micro-LPG fixtures (Unit 5).

Exercises the complete KTD5 pipeline:
  Phase 1 (InMemoryMicroGraphClient + ClauseVerifier + RegimeAPhase1Extractor / Regime B Pool)
    -> RetrievalTrace JSONL serialization
    -> Offline Phase 2 (0 Neo4j, pure Python)
    -> Class-specific MinimalityAudit
    -> Byte-for-byte identical 0-Neo4j offline replay

Fixtures covered:
  1. diamond_symmetric  (Regime A multi-rel spot-check + Regime B minimal 1-branch closure)
  2. hub_intersection   (Regime B multi-anchor intersection + WitnessRank ordering)
  3. negation_absence   (Regime A NOT EXISTS + AbsenceCertificate + EX=100%)
  4. large_aggregation  (Regime A COUNT/ARGMAX 70>50 truncation + OptimalityCertificate)
  5. union_components   (Regime A psjs_fallback_mode=True disconnected 2-component witness)
  6. typed_multiedge    (Regime A LIST_STR + DATE + FLOAT parallel-edge filter + EX=100%)
"""

from __future__ import annotations

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import build_all_micro_fixtures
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
    Phase1RegimeBPool,
    RetrievalTrace,
)
from witness_rag.contracts.witness import CompletionStatus, WitnessEdge, WitnessNode
from witness_rag.memory.workspace import PoolEntry, Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import WitnessSubmissionPayload
from witness_rag.witness.pcst_baseline import build_pcst_witness
from witness_rag.witness.regime_a import (
    Phase1RegimeAPayload,
    RegimeAPhase1Extractor,
    RowDerivation,
    close_regime_a_offline,
)
from witness_rag.witness.regime_b import Phase1RegimeBPayload, close_regime_b_offline
from witness_rag.witness.verifier import ClauseVerifier


class TestAllSixMicroFixturesEndToEnd:
    """End-to-end verification across all 6 shared micro-LPG fixtures."""

    def test_fixture_1_diamond_symmetric_regime_a_and_b(self) -> None:
        fx = build_all_micro_fixtures(hub_degree=200)["diamond_symmetric"]
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        verifier = ClauseVerifier(registry, client=client, max_rejections=2)
        extractor = RegimeAPhase1Extractor(client, registry, compiler)

        # --- Regime A: multi-rel pair (Person, Movie) via DIRECTED ---
        alice_ref = EntityRef(
            label="Person",
            domain_id="a1",
            canonical_name="Alice",
            element_id=client.element_id_for("a1"),
        )
        req_a = QueryRequest(
            query_id="int-fx1-a",
            query="Which movie did Alice direct?",
            output_mode=OutputMode.EXACT_TABLE,
        )
        plan_a = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_dir",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Movie",
                    description="Alice DIRECTED Movie",
                    status=ClauseStatus.GROUNDED,
                    pinned_entities=(alice_ref,),
                ),
            ),
        )
        spec_a = AggregatePlanSpec(
            root_var="p",
            root_label="Person",
            root_entity_ref=alice_ref,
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
            distinct_entity=True,
            bound_clause_ids=("c_dir",),
        )
        compiled_a = compiler.compile_aggregate_project(spec_a)
        ws = Workspace(db_snapshot_id=fx.manifest.db_snapshot_id)
        ws, h_m = ws.allocate_pool(
            operator=OperatorName.TYPED_EXPAND,
            entries=(
                PoolEntry(
                    domain_id="m1", element_id=client.element_id_for("m1"), labels=("Movie",)
                ),
            ),
            bound_clause_ids=("c_dir",),
        )

        fb1 = verifier.verify(
            request=req_a,
            clause_plan=plan_a,
            workspace=ws,
            submission=WitnessSubmissionPayload(target_handle=h_m),
            compiled_query=compiled_a,
        )
        assert fb1.spot_check_required is True and fb1.spot_check_hash is not None
        fb2 = verifier.verify(
            request=req_a,
            clause_plan=plan_a,
            workspace=ws,
            submission=WitnessSubmissionPayload(
                target_handle=h_m, spot_check_ack_hash=fb1.spot_check_hash
            ),
            compiled_query=compiled_a,
        )
        assert fb2.accepted is True

        payload_a = extractor.extract(
            compiled_query=compiled_a,
            clause_plan=plan_a,
            plan_spec=spec_a,
            cached_rows=fb2.cached_phase1_rows,
        )
        trace_a = RetrievalTrace(
            trace_id="trace-fx1-a",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req_a,
            output_mode=OutputMode.EXACT_TABLE,
            regime="REGIME_A",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan_a,
            final_plan=plan_a,
            phase1_regime_a=payload_a.to_trace_bindings(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        # 0-Neo4j Offline Replay from serialized RetrievalTrace JSONL
        reloaded_a = RetrievalTrace.from_jsonl(trace_a.to_jsonl())
        assert reloaded_a.phase1_regime_a is not None
        art_a1 = close_regime_a_offline(
            trace_id=reloaded_a.trace_id,
            db_snapshot_id=reloaded_a.db_snapshot_id,
            clause_plan=reloaded_a.final_plan,
            phase1=reloaded_a.phase1_regime_a,
        )
        art_a2 = close_regime_a_offline(
            trace_id=reloaded_a.trace_id,
            db_snapshot_id=reloaded_a.db_snapshot_id,
            clause_plan=reloaded_a.final_plan,
            phase1=reloaded_a.phase1_regime_a,
        )
        assert art_a1.model_dump_json() == art_a2.model_dump_json()
        assert art_a1.clause_proofs.aggregate_results is not None
        assert art_a1.clause_proofs.aggregate_results.rows == (
            {"m_eid": "m1", "m_name": "Starlight"},
        )
        assert art_a1.compiled_psjs_cypher == compiled_a.cypher
        assert art_a1.minimality_audit.passed is True

        # --- Regime B: diamond 2-path redundancy -> 1 minimal branch + PCST ---
        eid = client.element_id_for
        pool_nodes = tuple(
            WitnessNode(
                element_id=n.element_id,
                domain_id=n.domain_id,
                labels=n.labels,
                projected_props=dict(n.props),
            )
            for n in client.nodes_by_eid.values()
        )
        pool_edges = tuple(
            WitnessEdge(edge_id=e.edge_id, src=e.src_eid, tgt=e.dst_eid, rel_type=e.rel_type)
            for e in client.edges_by_id.values()
        )
        req_b = QueryRequest(
            query_id="int-fx1-b",
            query="Which person leads a project winning TargetPrize?",
            output_mode=OutputMode.RANKED_ENTITIES,
        )
        plan_b = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_win",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Person",
                    description="LEADS -> WON TargetPrize",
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
            ),
        )
        pool_b = Phase1RegimeBPool(
            pool_nodes=pool_nodes,
            pool_edges=pool_edges,
            candidates=(
                CandidateEvidenceRecord(
                    domain_id="a1",
                    element_id=eid("a1"),
                    labels=("Person",),
                    identity_score=0.90,
                    context_score=0.90,
                    structural_score=1.0,
                    clause_satisfaction_mask={"c_win": True},
                ),
            ),
            clause_prop_map={"c_win": ("name",)},
        )
        trace_b = RetrievalTrace(
            trace_id="trace-fx1-b",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req_b,
            output_mode=OutputMode.RANKED_ENTITIES,
            regime="REGIME_B",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan_b,
            final_plan=plan_b,
            phase1_regime_b=pool_b,
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded_b = RetrievalTrace.from_jsonl(trace_b.to_jsonl())
        assert reloaded_b.phase1_regime_b is not None
        art_b1 = close_regime_b_offline(
            trace_id=reloaded_b.trace_id,
            db_snapshot_id=reloaded_b.db_snapshot_id,
            clause_plan=reloaded_b.final_plan,
            phase1=reloaded_b.phase1_regime_b,
            query=req_b.query,
        )
        art_b2 = close_regime_b_offline(
            trace_id=reloaded_b.trace_id,
            db_snapshot_id=reloaded_b.db_snapshot_id,
            clause_plan=reloaded_b.final_plan,
            phase1=reloaded_b.phase1_regime_b,
            query=req_b.query,
        )
        assert art_b1.model_dump_json() == art_b2.model_dump_json()
        assert len(art_b1.witness_subgraph.edges) == 2
        assert art_b1.minimality_audit.passed is True

        pcst_ws = build_pcst_witness(
            nodes=pool_nodes,
            edges=pool_edges,
            node_prizes={eid("a1"): 5.0, eid("t1"): 5.0},
            root_element_id=eid("a1"),
        )
        assert len(pcst_ws.edges) == 2

    def test_fixture_2_hub_intersection_regime_b_ranking_and_minimal_witness(self) -> None:
        fx = build_all_micro_fixtures(hub_degree=200)["hub_intersection"]
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        eid = client.element_id_for

        # Bounded Phase-1 pool around 3 anchors + 2 intersection targets + distractors
        keep_dids = {"hub_a", "low_b", "rare_c", "item_0", "item_1", "item_2", "only_b_0"}
        keep_eids = {eid(d) for d in keep_dids}
        pool_nodes = tuple(
            WitnessNode(
                element_id=n.element_id,
                domain_id=n.domain_id,
                labels=n.labels,
                projected_props=dict(n.props),
            )
            for n in client.nodes_by_eid.values()
            if n.element_id in keep_eids
        )
        pool_edges = tuple(
            WitnessEdge(edge_id=e.edge_id, src=e.src_eid, tgt=e.dst_eid, rel_type=e.rel_type)
            for e in client.edges_by_id.values()
            if e.src_eid in keep_eids and e.dst_eid in keep_eids
        )

        req = QueryRequest(
            query_id="int-fx2",
            query="Find items linked to MegaHubAnchor, RareAnchorB, and preferably SoftAnchorC.",
            output_mode=OutputMode.RANKED_ENTITIES,
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_hub",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Item",
                    description="Linked to hub_a",
                    status=ClauseStatus.GROUNDED,
                    pinned_entities=(
                        EntityRef(label="Anchor", domain_id="hub_a", element_id=eid("hub_a")),
                    ),
                ),
                Clause(
                    clause_id="c_low",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Item",
                    description="Linked to low_b",
                    status=ClauseStatus.GROUNDED,
                    pinned_entities=(
                        EntityRef(label="Anchor", domain_id="low_b", element_id=eid("low_b")),
                    ),
                ),
                Clause(
                    clause_id="c_rare",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.SOFT,
                    target_role="Item",
                    description="Linked to rare_c",
                    status=ClauseStatus.GROUNDED,
                    pinned_entities=(
                        EntityRef(label="Anchor", domain_id="rare_c", element_id=eid("rare_c")),
                    ),
                ),
            ),
        )
        pool = Phase1RegimeBPool(
            pool_nodes=pool_nodes,
            pool_edges=pool_edges,
            candidates=(
                CandidateEvidenceRecord(
                    domain_id="item_1",
                    element_id=eid("item_1"),
                    labels=("Item",),
                    identity_score=0.80,
                    context_score=0.80,
                    structural_score=2.0 / 3.0,
                    clause_scores={"c_rare": 0.0},
                    clause_satisfaction_mask={"c_hub": True, "c_low": True, "c_rare": False},
                ),
                CandidateEvidenceRecord(
                    domain_id="item_0",
                    element_id=eid("item_0"),
                    labels=("Item",),
                    identity_score=0.80,
                    context_score=0.80,
                    structural_score=1.0,
                    clause_scores={"c_rare": 1.0},
                    clause_satisfaction_mask={"c_hub": True, "c_low": True, "c_rare": True},
                ),
            ),
            clause_prop_map={"c_hub": ("name",), "c_low": ("name",)},
            soft_thresholds={"c_rare": 0.5},
        )
        trace = RetrievalTrace(
            trace_id="trace-fx2",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req,
            output_mode=OutputMode.RANKED_ENTITIES,
            regime="REGIME_B",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_b=pool,
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded.phase1_regime_b is not None

        payload = Phase1RegimeBPayload.from_trace_pool(reloaded.phase1_regime_b)
        art1 = close_regime_b_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=payload,
            top_k=2,
            query=req.query,
        )
        art2 = close_regime_b_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=payload,
            top_k=2,
            query=req.query,
        )
        assert art1.model_dump_json() == art2.model_dump_json()
        # item_0 matches 3/3 clauses so WitnessRank ranks it strictly above item_1 (2/3)
        assert [c.domain_id for c in art1.ranked_candidates] == ["item_0", "item_1"]
        kept_dids = {str(n.domain_id) for n in art1.witness_subgraph.nodes}
        assert "item_2" not in kept_dids
        assert "only_b_0" not in kept_dids
        assert {"item_0", "hub_a", "low_b"}.issubset(kept_dids)
        assert art1.minimality_audit.passed is True

    def test_fixture_3_negation_absence_end_to_end(self) -> None:
        fx = build_all_micro_fixtures(hub_degree=200)["negation_absence"]
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        extractor = RegimeAPhase1Extractor(client, registry, compiler)

        req = QueryRequest(
            query_id="int-fx3",
            query="Which drugs treat Hypertension and cause NO side effects at all?",
            output_mode=OutputMode.EXACT_TABLE,
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_tr",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="Drug TREATS Hypertension",
                    status=ClauseStatus.GROUNDED,
                ),
                Clause(
                    clause_id="c_no_se",
                    type=ClauseType.NEGATION_ABSENCE,
                    mode=ClauseMode.HARD,
                    target_role="Drug",
                    description="NOT EXISTS CAUSES SideEffect",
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
                    rel_var="rt",
                    dst_var="dis",
                    rel_type="TREATS",
                    dst_label="Disease",
                    dst_filters=(PropertyFilter(prop="name", op="=", value="Hypertension"),),
                ),
            ),
            absence_constraints=(
                AbsenceConstraintSpec(
                    clause_id="c_no_se",
                    src_var="d",
                    forbidden_rel="CAUSES",
                    src_label="Drug",
                    forbidden_target_label="SideEffect",
                ),
            ),
            return_fields=("d.eid", "d.name"),
            distinct_entity=True,
            bound_clause_ids=("c_tr", "c_no_se"),
        )
        compiled = compiler.compile_aggregate_project(spec)
        payload = extractor.extract(compiled_query=compiled, clause_plan=plan, plan_spec=spec)

        trace = RetrievalTrace(
            trace_id="trace-fx3",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req,
            output_mode=OutputMode.EXACT_TABLE,
            regime="REGIME_A",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_a=payload.to_trace_bindings(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded.phase1_regime_a is not None
        art1 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
        )
        art2 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
        )
        assert art1.model_dump_json() == art2.model_dump_json()
        assert art1.clause_proofs.aggregate_results is not None
        assert art1.clause_proofs.aggregate_results.rows == ({"d_eid": "d1", "d_name": "SafeCure"},)
        assert len(art1.clause_proofs.absence_certificates) == 1
        assert art1.clause_proofs.absence_certificates[0].verified_absent is True
        assert art1.compiled_psjs_cypher == compiled.cypher
        assert art1.minimality_audit.passed is True

    def test_fixture_4_large_aggregation_end_to_end(self) -> None:
        fx = build_all_micro_fixtures(hub_degree=200)["large_aggregation"]
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        extractor = RegimeAPhase1Extractor(client, registry, compiler, max_witness_nodes=50)

        req = QueryRequest(
            query_id="int-fx4",
            query="Find the venue with the highest number of published papers.",
            output_mode=OutputMode.EXACT_TABLE,
        )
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
                    clause_id="c_top",
                    type=ClauseType.AGGREGATION_ORDER,
                    mode=ClauseMode.HARD,
                    target_role="Venue",
                    description="COUNT(Paper) ORDER BY DESC LIMIT 1",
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
                    rel_var="rp",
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
            bound_clause_ids=("c_pub", "c_top"),
        )
        compiled = compiler.compile_aggregate_project(spec)
        payload = extractor.extract(compiled_query=compiled, clause_plan=plan, plan_spec=spec)

        trace = RetrievalTrace(
            trace_id="trace-fx4",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req,
            output_mode=OutputMode.EXACT_TABLE,
            regime="REGIME_A",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_a=payload.to_trace_bindings(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded.phase1_regime_a is not None
        art1 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
            max_witness_nodes=50,
        )
        art2 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
            max_witness_nodes=50,
        )
        assert art1.model_dump_json() == art2.model_dump_json()
        assert art1.clause_proofs.aggregate_results is not None
        assert art1.clause_proofs.aggregate_results.rows == (
            {"v_eid": "v_top", "paper_count": 70},
        )
        assert art1.witness_subgraph.witness_truncated is True
        assert art1.witness_subgraph.group_cardinality == 70
        assert art1.clause_proofs.aggregate_results.optimality_certificates[0].winner_value == 70
        assert (
            art1.clause_proofs.aggregate_results.optimality_certificates[0].runner_up_value == 35
        )
        assert art1.compiled_psjs_cypher == compiled.cypher
        assert art1.minimality_audit.passed is True

    def test_fixture_5_union_components_fallback_end_to_end(self) -> None:
        fx = build_all_micro_fixtures(hub_degree=200)["union_components"]
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)

        spec1 = AggregatePlanSpec(
            root_var="r",
            root_label="Researcher",
            hops=(
                TraversalHopSpec(
                    src_var="r", rel_var="e1", dst_var="p", rel_type="AUTHORED", dst_label="Paper"
                ),
            ),
            return_fields=("r.eid", "p.eid"),
            distinct_entity=True,
            bound_clause_ids=("c_u1",),
        )
        spec2 = AggregatePlanSpec(
            root_var="i",
            root_label="Inventor",
            hops=(
                TraversalHopSpec(
                    src_var="i",
                    rel_var="e2",
                    dst_var="pat",
                    rel_type="FILED",
                    dst_label="Patent",
                ),
            ),
            return_fields=("i.eid", "pat.eid"),
            distinct_entity=True,
            bound_clause_ids=("c_u2",),
        )
        c1 = compiler.compile_aggregate_project(spec1)
        c2 = compiler.compile_aggregate_project(spec2)
        assert client.execute_compiled(c1).rows == [{"r_eid": "r1", "p_eid": "p1"}]
        assert client.execute_compiled(c2).rows == [{"i_eid": "i1", "pat_eid": "pat1"}]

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
        e_auth = next(e.edge_id for e in edges if e.rel_type == "AUTHORED")
        e_filed = next(e.edge_id for e in edges if e.rel_type == "FILED")

        req = QueryRequest(
            query_id="int-fx5",
            query="Union of Researcher-Paper and Inventor-Patent pairs.",
            output_mode=OutputMode.EXACT_TABLE,
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_u1",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Researcher",
                    description="Researcher AUTHORED Paper",
                    status=ClauseStatus.GROUNDED,
                ),
                Clause(
                    clause_id="c_u2",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Inventor",
                    description="Inventor FILED Patent",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )
        payload = Phase1RegimeAPayload(
            compiled_psjs_cypher=f"{c1.cypher} /* UNION */ {c2.cypher}",
            psjs_fallback_mode=True,
            uses_distinct=True,
            exact_rows=(
                {"creator": "r1", "artifact": "p1"},
                {"creator": "i1", "artifact": "pat1"},
            ),
            columns=("creator", "artifact"),
            derivations=(
                RowDerivation(
                    row_index=0,
                    output_row={"creator": "r1", "artifact": "p1"},
                    node_element_ids=(eid("r1"), eid("p1")),
                    edge_ids=(e_auth,),
                    clause_ids=("c_u1",),
                ),
                RowDerivation(
                    row_index=1,
                    output_row={"creator": "i1", "artifact": "pat1"},
                    node_element_ids=(eid("i1"), eid("pat1")),
                    edge_ids=(e_filed,),
                    clause_ids=("c_u2",),
                ),
            ),
            captured_nodes=nodes,
            captured_edges=edges,
            clause_node_map={"c_u1": (eid("r1"), eid("p1")), "c_u2": (eid("i1"), eid("pat1"))},
            clause_edge_map={"c_u1": (e_auth,), "c_u2": (e_filed,)},
            clause_prop_map={"c_u1": ("name",), "c_u2": ("name",)},
            trace_node_ids=tuple(n.element_id for n in nodes),
            trace_edge_ids=tuple(e.edge_id for e in edges),
        )
        trace = RetrievalTrace(
            trace_id="trace-fx5",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req,
            output_mode=OutputMode.EXACT_TABLE,
            regime="REGIME_A",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_a=payload.to_trace_bindings(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded.phase1_regime_a is not None
        art1 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
        )
        art2 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
        )
        assert art1.model_dump_json() == art2.model_dump_json()
        assert art1.psjs_fallback_mode is True
        assert len(art1.witness_subgraph.nodes) == 4
        assert len(art1.witness_subgraph.edges) == 2
        assert art1.minimality_audit.passed is True

    def test_fixture_6_typed_multiedge_end_to_end(self) -> None:
        fx = build_all_micro_fixtures(hub_degree=200)["typed_multiedge"]
        client = InMemoryMicroGraphClient(fx.graph, fx.manifest)
        registry = SchemaSymbolRegistry.from_manifest(fx.manifest)
        compiler = AstCypherCompiler(registry)
        extractor = RegimeAPhase1Extractor(client, registry, compiler)

        req = QueryRequest(
            query_id="int-fx6",
            query=(
                "Which gene discovered after 1990 with tumor suppressor tag "
                "strongly interacts (weight > 0.8) with another gene?"
            ),
            output_mode=OutputMode.EXACT_TABLE,
        )
        plan = ClausePlan(
            clauses=(
                Clause(
                    clause_id="c_attr",
                    type=ClauseType.ATTRIBUTE_PREDICATE,
                    mode=ClauseMode.HARD,
                    target_role="Gene",
                    description="Gene discovered_date > 1990-01-01 and tag tumor suppressor",
                    status=ClauseStatus.GROUNDED,
                ),
                Clause(
                    clause_id="c_int",
                    type=ClauseType.STRUCTURAL_REL,
                    mode=ClauseMode.HARD,
                    target_role="Gene",
                    description="INTERACTS_WITH weight > 0.8",
                    status=ClauseStatus.GROUNDED,
                ),
            ),
        )
        spec = AggregatePlanSpec(
            root_var="g1",
            root_label="Gene",
            root_filters=(
                PropertyFilter(prop="discovered_date", op=">", value="1990-01-01", is_date=True),
                PropertyFilter(prop="tags", op="ANY_IN_LIST", value=['tumor, "suppressor"']),
            ),
            hops=(
                TraversalHopSpec(
                    src_var="g1",
                    rel_var="r",
                    dst_var="g2",
                    rel_type="INTERACTS_WITH",
                    dst_label="Gene",
                    edge_filters=(PropertyFilter(prop="weight", op=">", value=0.8),),
                ),
            ),
            return_fields=("g1.eid", "g2.eid", "r.evidence"),
            distinct_entity=True,
            bound_clause_ids=("c_attr", "c_int"),
        )
        compiled = compiler.compile_aggregate_project(spec)
        payload = extractor.extract(compiled_query=compiled, clause_plan=plan, plan_spec=spec)

        trace = RetrievalTrace(
            trace_id="trace-fx6",
            db_snapshot_id=fx.manifest.db_snapshot_id,
            request=req,
            output_mode=OutputMode.EXACT_TABLE,
            regime="REGIME_A",
            completion_status=CompletionStatus.VERIFIED_COMPLETE,
            initial_plan=plan,
            final_plan=plan,
            phase1_regime_a=payload.to_trace_bindings(),
            cache_metadata=CacheMetadata(model_id="offline-test"),
        )
        reloaded = RetrievalTrace.from_jsonl(trace.to_jsonl())
        assert reloaded.phase1_regime_a is not None
        art1 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
        )
        art2 = close_regime_a_offline(
            trace_id=reloaded.trace_id,
            db_snapshot_id=reloaded.db_snapshot_id,
            clause_plan=reloaded.final_plan,
            phase1=reloaded.phase1_regime_a,
        )
        assert art1.model_dump_json() == art2.model_dump_json()
        assert art1.clause_proofs.aggregate_results is not None
        assert art1.clause_proofs.aggregate_results.rows == (
            {"g1_eid": "g1", "g2_eid": "g2", "r_evidence": "experimental"},
        )
        # Strictly 1 parallel edge kept (the weight=0.91 experimental edge, not the 0.62 edge!)
        assert len(art1.witness_subgraph.edges) == 1
        assert art1.compiled_psjs_cypher == compiled.cypher
        assert art1.minimality_audit.passed is True
