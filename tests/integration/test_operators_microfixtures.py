"""Integration tests for U4: Multi-operator chains on MicroFixtures, RRF modes, and Sidecar."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
from tests.fixtures.micro_lpg import (
    build_diamond_symmetric_fixture,
    build_hub_intersection_fixture,
    build_negation_absence_fixture,
    build_typed_multiedge_fixture,
)
from witness_rag.compiler.ast_compiler import (
    AbsenceConstraintSpec,
    AggregatePlanSpec,
    AstCypherCompiler,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import EntityRef, GraphManifest, OperatorName, OutputMode
from witness_rag.infra.container_manager import (
    Neo4jContainerManager,
    load_profiles_config,
    seal_manifest,
)
from witness_rag.ingest.csv_exporter import (
    NormalizedGraph,
    NormalizedNode,
    export_to_neo4j_csv,
)
from witness_rag.ingest.schema_profiler import compute_schema_hash, profile_normalized_graph
from witness_rag.ingest.stark_loader import ReviewSidecarStore
from witness_rag.memory.workspace import Workspace
from witness_rag.neo4j.client import ReadOnlyNeo4jClient
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators import OperatorExecutor
from witness_rag.vector.faiss_mmap import DiskBackedFaissVectorStore


def test_microfixture_chain_diamond_symmetric() -> None:
    """Diamond fixture: ANCHOR_SEARCH -> TYPED_EXPAND -> PATTERN_INTERSECT -> AGGREGATE_PROJECT."""
    dia = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(dia.graph, dia.manifest)
    registry = SchemaSymbolRegistry.from_manifest(dia.manifest)
    executor = OperatorExecutor(
        client=client,
        registry=registry,
        compiler=AstCypherCompiler(registry),
        output_mode=OutputMode.EXACT_TABLE,
    )
    ws = Workspace(db_snapshot_id=dia.manifest.db_snapshot_id)

    # 1. Anchor Alice
    r1 = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {"query_text": "Alice", "mode": "bm25", "field_scope": "identity", "labels": ("Person",)},
        ws,
    )
    assert r1.ok and r1.output_handle == "p_1"
    assert r1.workspace.get_pool("p_1").domain_ids() == ("a1",)

    # 2. Expand LEADS -> bridges b1, b2 (plus noise n3)
    r2 = executor.execute(
        OperatorName.TYPED_EXPAND,
        {"source_handle": "p_1", "rel_type": "LEADS", "target_label": "Project"},
        r1.workspace,
    )
    assert r2.ok and r2.output_handle == "p_2"
    assert {"b1", "b2", "n3"} == set(r2.workspace.get_pool("p_2").domain_ids())

    # 3. Expand WON -> TargetPrize t1
    r3 = executor.execute(
        OperatorName.TYPED_EXPAND,
        {
            "source_handle": "p_2",
            "rel_type": "WON",
            "target_label": "Award",
            "target_filters": (PropertyFilter(prop="tier", op="=", value="Gold"),),
        },
        r2.workspace,
    )
    assert r3.ok and r3.workspace.get_pool(r3.output_handle or "").domain_ids() == ("t1",)

    # 4. AGGREGATE_PROJECT: distinct Award count from Alice via 2-hop diamond == 1 (not 2!).
    r4 = executor.execute(
        OperatorName.AGGREGATE_PROJECT,
        {
            "plan_spec": AggregatePlanSpec(
                root_var="p",
                root_label="Person",
                root_entity_ref=EntityRef(label="Person", domain_id="a1"),
                hops=(
                    TraversalHopSpec(
                        src_var="p",
                        rel_var="r1",
                        dst_var="pr",
                        rel_type="LEADS",
                        dst_label="Project",
                    ),
                    TraversalHopSpec(
                        src_var="pr", rel_var="r2", dst_var="aw", rel_type="WON", dst_label="Award"
                    ),
                ),
                target_var="aw",
                agg_fn="COUNT_DISTINCT",
                agg_var="aw",
                agg_alias="gold_awards",
                distinct_entity=True,
            )
        },
        r3.workspace,
    )
    assert r4.ok and r4.output_handle == "s_1"
    assert r4.workspace.get_table("s_1").scalar_value == 1


def test_microfixture_chain_hub_intersection_hard_vs_soft() -> None:
    """Hub fixture: hub_explosion_warning + EXACT_TABLE (hard) vs RANKED_ENTITIES (soft)."""
    hub = build_hub_intersection_fixture(hub_degree=550)
    client = InMemoryMicroGraphClient(hub.graph, hub.manifest)
    registry = SchemaSymbolRegistry.from_manifest(hub.manifest)
    compiler = AstCypherCompiler(registry)

    # Hard mode (EXACT_TABLE): 2-anchor intersection finds exactly {item_0, item_1}.
    exec_hard = OperatorExecutor(
        client=client,
        registry=registry,
        compiler=compiler,
        output_mode=OutputMode.EXACT_TABLE,
        hub_degree_warning_threshold=500,
    )
    ws = Workspace(db_snapshot_id=hub.manifest.db_snapshot_id)

    r_hub_exp = exec_hard.execute(
        OperatorName.TYPED_EXPAND,
        {
            "source_entity_ref": EntityRef(label="Anchor", domain_id="hub_a"),
            "rel_type": "LINKED_TO",
            "target_label": "Item",
            "limit": 20,
        },
        ws,
    )
    assert r_hub_exp.ok and r_hub_exp.hub_explosion_warning is True
    assert r_hub_exp.observed_degree == 550

    r_hard = exec_hard.execute(
        OperatorName.PATTERN_INTERSECT,
        {
            "target_label": "Item",
            "constraints": [
                {
                    "clause_id": "c_hub",
                    "anchor_entity_ref": {"label": "Anchor", "domain_id": "hub_a"},
                    "rel_type": "LINKED_TO",
                },
                {
                    "clause_id": "c_low",
                    "anchor_entity_ref": {"label": "Anchor", "domain_id": "low_b"},
                    "rel_type": "LINKED_TO",
                },
            ],
        },
        r_hub_exp.workspace,
    )
    assert r_hard.ok and r_hard.output_handle == "p_2"
    assert r_hard.data["soft_relaxation_used"] is False
    assert set(r_hard.workspace.get_pool("p_2").domain_ids()) == {"item_0", "item_1"}
    # Verify hub-avoidant ordering: $p_0 MUST be low_b, NOT hub_a!
    assert r_hard.compiled_query is not None
    assert r_hard.compiled_query.params["p_0"] == "low_b"

    # Soft mode (RANKED_ENTITIES): 3-anchor intersection returns item_0 (3/3) and item_1 (2/3)!
    exec_soft = OperatorExecutor(
        client=client,
        registry=registry,
        compiler=compiler,
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    ws_b = Workspace(db_snapshot_id=hub.manifest.db_snapshot_id)
    r_soft = exec_soft.execute(
        OperatorName.PATTERN_INTERSECT,
        {
            "target_label": "Item",
            "constraints": [
                {
                    "clause_id": "c_hub",
                    "anchor_entity_ref": {"label": "Anchor", "domain_id": "hub_a"},
                    "rel_type": "LINKED_TO",
                },
                {
                    "clause_id": "c_low",
                    "anchor_entity_ref": {"label": "Anchor", "domain_id": "low_b"},
                    "rel_type": "LINKED_TO",
                },
                {
                    "clause_id": "c_rare",
                    "anchor_entity_ref": {"label": "Anchor", "domain_id": "rare_c"},
                    "rel_type": "LINKED_TO",
                },
            ],
        },
        ws_b,
    )
    assert r_soft.ok and r_soft.data["soft_relaxation_used"] is True
    pool_soft = r_soft.workspace.get_pool(r_soft.output_handle or "")
    assert pool_soft.domain_ids() == ("item_0", "item_1")
    assert pool_soft.entries[0].metadata["matched_count"] == 3
    assert pool_soft.entries[1].metadata["matched_count"] == 2
    assert pool_soft.entries[1].clause_satisfaction_mask == {
        "c_hub": True,
        "c_low": True,
        "c_rare": False,
    }


def test_microfixture_chain_negation_absence_and_typed_multiedge() -> None:
    """Full chain ANCHOR_SEARCH -> TYPED_EXPAND -> CHECK_ABSENCE -> AGGREGATE_PROJECT."""
    neg = build_negation_absence_fixture()
    client = InMemoryMicroGraphClient(neg.graph, neg.manifest)
    registry = SchemaSymbolRegistry.from_manifest(neg.manifest)
    executor = OperatorExecutor(
        client=client,
        registry=registry,
        compiler=AstCypherCompiler(registry),
        output_mode=OutputMode.EXACT_TABLE,
    )
    ws = Workspace(db_snapshot_id=neg.manifest.db_snapshot_id)

    # 1. ANCHOR_SEARCH for Hypertension
    r1 = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {
            "query_text": "Hypertension",
            "mode": "bm25",
            "field_scope": "identity",
            "labels": ("Disease",),
        },
        ws,
    )
    assert r1.ok and r1.workspace.get_pool(r1.output_handle or "").domain_ids() == ("dis1",)

    # 2. TYPED_EXPAND (Disease <-[:TREATS]- Drug)
    r2 = executor.execute(
        OperatorName.TYPED_EXPAND,
        {"source_handle": r1.output_handle, "rel_type": "TREATS", "target_label": "Drug"},
        r1.workspace,
    )
    assert r2.ok and set(r2.workspace.get_pool(r2.output_handle or "").domain_ids()) == {
        "d1",
        "d2",
        "d3",
    }

    # 3. CHECK_ABSENCE excluding SevereToxicity -> yields d1, d3 with AbsenceCertificates
    r3 = executor.execute(
        OperatorName.CHECK_ABSENCE,
        {
            "source_handle": r2.output_handle,
            "forbidden_rel": "CAUSES",
            "forbidden_target_entity_ref": {"label": "SideEffect", "domain_id": "se_severe"},
            "clause_id": "c_no_severe",
        },
        r2.workspace,
    )
    assert r3.ok
    assert set(r3.workspace.get_pool(r3.output_handle or "").domain_ids()) == {"d1", "d3"}
    assert len(r3.absence_certificates) == 2
    assert all(c.verified_absent for c in r3.absence_certificates)

    # 4. AGGREGATE_PROJECT PSJS plan with NOT EXISTS matching same safe drugs
    r4 = executor.execute(
        OperatorName.AGGREGATE_PROJECT,
        {
            "plan_spec": AggregatePlanSpec(
                root_var="d",
                root_label="Drug",
                hops=(
                    TraversalHopSpec(
                        src_var="d",
                        rel_var="r_t",
                        dst_var="dis",
                        rel_type="TREATS",
                        dst_label="Disease",
                        dst_entity_ref=EntityRef(label="Disease", domain_id="dis1"),
                    ),
                ),
                absence_constraints=(
                    AbsenceConstraintSpec(
                        clause_id="c_no_severe",
                        src_var="d",
                        forbidden_rel="CAUSES",
                        forbidden_target_entity_ref=EntityRef(
                            label="SideEffect", domain_id="se_severe"
                        ),
                    ),
                ),
                target_var="d",
                agg_fn="COUNT_DISTINCT",
                agg_var="d",
                agg_alias="safe_drug_count",
            )
        },
        r3.workspace,
    )
    assert r4.ok and r4.psjs_fallback_mode is False
    assert r4.workspace.get_table(r4.output_handle or "").scalar_value == 2

    # Typed multiedge fixture: Lucene special char BRCA1/2 + edge filter + UNWIND + HAVING fallback.
    typed = build_typed_multiedge_fixture()
    t_client = InMemoryMicroGraphClient(typed.graph, typed.manifest)
    t_reg = SchemaSymbolRegistry.from_manifest(typed.manifest)
    t_exec = OperatorExecutor(
        client=t_client,
        registry=t_reg,
        compiler=AstCypherCompiler(t_reg),
        output_mode=OutputMode.EXACT_TABLE,
    )
    tws = Workspace(db_snapshot_id=typed.manifest.db_snapshot_id)

    tr1 = t_exec.execute(
        OperatorName.ANCHOR_SEARCH,
        {"query_text": "BRCA1/2", "mode": "bm25", "field_scope": "identity", "labels": ("Gene",)},
        tws,
    )
    assert tr1.ok and tr1.workspace.get_pool(tr1.output_handle or "").domain_ids() == ("g1",)

    tr2 = t_exec.execute(
        OperatorName.TYPED_EXPAND,
        {
            "source_handle": tr1.output_handle,
            "rel_type": "INTERACTS_WITH",
            "target_label": "Gene",
            "edge_filters": (PropertyFilter(prop="weight", op=">=", value=0.8),),
        },
        tr1.workspace,
    )
    assert tr2.ok and tr2.workspace.get_pool(tr2.output_handle or "").domain_ids() == ("g2",)
    assert len(tr2.captured_edges) == 1

    tr3 = t_exec.execute(
        OperatorName.AGGREGATE_PROJECT,
        {
            "plan_spec": AggregatePlanSpec(
                root_var="g",
                root_label="Gene",
                root_filters=(
                    PropertyFilter(
                        prop="discovered_date", op=">=", value="1990-01-01", is_date=True
                    ),
                ),
                target_var="g",
                unwind_prop="tags",
                group_by=("unwind_item",),
                agg_fn="COUNT",
                agg_var="g",
                agg_alias="tag_cnt",
                having_filters=(PropertyFilter(prop="tag_cnt", op=">=", value=1),),
            )
        },
        tr2.workspace,
    )
    assert tr3.ok and tr3.psjs_fallback_mode is True
    tags_found = {r["unwind_item"] for r in tr3.raw_rows}
    assert tags_found == {"DNA repair", 'tumor, "suppressor"', "C++"}


class _SemanticContrastEmbedder:
    """Controlled embedder mapping domain concepts onto orthogonal semantic axes."""

    @property
    def model_id(self) -> str:
        return "semantic-contrast-test"

    @property
    def dim(self) -> int:
        return 8

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 64,
    ) -> NDArray[np.float32]:
        del is_query, batch_size
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            # Axis 0: cardiac / heart semantic concept
            if any(k in low for k in ("cardiac", "myocardial", "heart", "coronary")):
                out[i, 0] += 1.0
            # Axis 1: exact brand code X900
            if "x900" in low:
                out[i, 1] += 1.0
            # Axis 2: unrelated noise
            if any(k in low for k in ("garden", "botanical")):
                out[i, 2] += 1.0
            if np.linalg.norm(out[i]) == 0.0:
                out[i, 7] = 1.0
            else:
                out[i] /= float(np.linalg.norm(out[i]))
        return out


def test_anchor_search_contrasts_bm25_dense_and_hybrid_rrf(tmp_path: Path) -> None:
    """Contrast bm25, dense, and hybrid_rrf verifying Field-Aware RRF lexical + semantic merge."""
    nodes = [
        # Exact keyword match ONLY (no cardiac/heart words -> BM25 hits, dense misses cardiac axis)
        NormalizedNode(
            "n_lex",
            ("Device",),
            {"name": "Monitor-X900"},
            identity_text="Monitor-X900",
            context_text="Precision telemetry device model X900",
        ),
        # Semantic match ONLY (uses 'myocardial coronary' synonym, no literal 'heart' or 'X900')
        NormalizedNode(
            "n_sem",
            ("Device",),
            {"name": "CardioPulse Pro"},
            identity_text="CardioPulse Pro",
            context_text="Myocardial coronary rhythm diagnostic sensor",
        ),
        # Both lexical + semantic match (should win hybrid_rrf!)
        NormalizedNode(
            "n_both",
            ("Device",),
            {"name": "HeartGuard X900"},
            identity_text="HeartGuard X900",
            context_text="Cardiac heart monitoring unit X900",
        ),
        # Unrelated distractor
        NormalizedNode(
            "n_noise",
            ("Device",),
            {"name": "GardenTimer"},
            identity_text="GardenTimer",
            context_text="Botanical garden irrigation timer",
        ),
    ]
    graph = NormalizedGraph(
        name="rrf_contrast",
        benchmark="synthetic",
        domain_id_property="eid",
        dataset_commit_sha="v1",
        nodes=nodes,
        edges=[],
        label_mapping={"Device": "Device"},
        rel_mapping={},
    )
    profile = profile_normalized_graph(graph)
    embedder = _SemanticContrastEmbedder()
    manifest = GraphManifest(
        db_snapshot_id="snap-rrf",
        db_uuid="uuid-rrf",
        schema_hash=compute_schema_hash(profile),
        embedding_model_id=embedder.model_id,
        embedding_dim=embedder.dim,
        dataset_commit_sha="v1",
        schema_profile=profile,
        domain_id_property="eid",
    )
    client = InMemoryMicroGraphClient(graph, manifest)
    vec_store = DiskBackedFaissVectorStore.build_from_texts(
        tmp_path / "vec_rrf",
        db_snapshot_id=manifest.db_snapshot_id,
        embedder=embedder,
        domain_ids=[n.domain_id for n in nodes],
        labels_list=[n.labels for n in nodes],
        identity_texts=[n.identity_text for n in nodes],
        context_texts=[n.context_text for n in nodes],
        element_ids=[client.element_id_for(n.domain_id) for n in nodes],
    )
    registry = SchemaSymbolRegistry.from_manifest(manifest)
    executor = OperatorExecutor(
        client=client,
        registry=registry,
        compiler=AstCypherCompiler(registry),
        vector_store=vec_store,
        embedder=embedder,
        output_mode=OutputMode.RANKED_ENTITIES,
    )
    ws = Workspace(db_snapshot_id=manifest.db_snapshot_id)

    # Query mentions literal "heart" and "X900" (NOT "myocardial"/"coronary").
    query = "heart X900"

    r_bm25 = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {"query_text": query, "mode": "bm25", "field_scope": "both", "labels": ("Device",), "k": 3},
        ws,
    )
    bm25_ids = r_bm25.workspace.get_pool(r_bm25.output_handle or "").domain_ids()
    # BM25 finds lexical matches n_both & n_lex, misses pure-synonym n_sem!
    assert "n_lex" in bm25_ids and "n_both" in bm25_ids
    assert "n_sem" not in bm25_ids

    r_dense = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {
            "query_text": query,
            "mode": "dense",
            "field_scope": "both",
            "labels": ("Device",),
            "k": 3,
        },
        ws,
    )
    dense_ids = r_dense.workspace.get_pool(r_dense.output_handle or "").domain_ids()
    # Dense captures semantic synonym n_sem and n_both!
    assert "n_sem" in dense_ids and "n_both" in dense_ids

    r_hybrid = executor.execute(
        OperatorName.ANCHOR_SEARCH,
        {
            "query_text": query,
            "mode": "hybrid_rrf",
            "field_scope": "both",
            "labels": ("Device",),
            "k": 3,
        },
        ws,
    )
    hybrid_ids = r_hybrid.workspace.get_pool(r_hybrid.output_handle or "").domain_ids()
    # Hybrid Field-Aware RRF ranks n_both #1 and brings BOTH n_lex and n_sem into top-3!
    assert hybrid_ids[0] == "n_both"
    assert set(hybrid_ids) == {"n_both", "n_lex", "n_sem"}

    vec_store.close()


def test_inspect_nodes_retrieves_full_review_from_sidecar(tmp_path: Path) -> None:
    """Verify STaRK-AMAZON ReviewSidecarStore full review retrieval + snippet extraction."""
    nodes = [
        NormalizedNode(
            domain_id=1001,
            labels=("product",),
            properties={"title": "TrailPack 40L", "brand": "PeakGear"},
            identity_text="TrailPack 40L | PeakGear",
            context_text="Bounded context summary without full customer reviews.",
        )
    ]
    graph = NormalizedGraph(
        name="stark_amazon_mini",
        benchmark="stark",
        domain_id_property="node_idx",
        dataset_commit_sha="v1",
        nodes=nodes,
        edges=[],
        label_mapping={"product": "product"},
        rel_mapping={},
    )
    profile = profile_normalized_graph(graph)
    manifest = GraphManifest(
        db_snapshot_id="snap-amazon-mini",
        db_uuid="uuid-amazon",
        schema_hash=compute_schema_hash(profile),
        embedding_model_id="test",
        embedding_dim=32,
        dataset_commit_sha="v1",
        schema_profile=profile,
        domain_id_property="node_idx",
    )

    full_review_blob = (
        ("Standard shipping arrived quickly. " * 25)
        + "Verified buyer review: The sternum strap buckle is ultralight anodized aluminum "
        + "and stayed completely dry during a 6-hour alpine rainstorm! "
        + ("Would recommend to hikers. " * 25)
    )
    sidecar = ReviewSidecarStore.create(tmp_path / "reviews.sqlite", [(1001, full_review_blob)])
    try:
        client = InMemoryMicroGraphClient(graph, manifest)
        registry = SchemaSymbolRegistry.from_manifest(manifest)
        executor = OperatorExecutor(
            client=client,
            registry=registry,
            compiler=AstCypherCompiler(registry),
            review_sidecar=sidecar,
        )
        ws = Workspace(db_snapshot_id=manifest.db_snapshot_id)

        res = executor.execute(
            OperatorName.INSPECT_NODES,
            {
                "element_ids": (client.element_id_for(1001),),
                "query_terms": ("anodized", "alpine", "rainstorm"),
                "max_snippet_chars": 220,
            },
            ws,
        )
        assert res.ok is True
        inspected = res.data["nodes"][0]
        assert "sidecar_snippet" in inspected
        snippet = inspected["sidecar_snippet"]
        assert len(snippet) <= 220
        assert "anodized" in snippet.lower()
        assert "rainstorm" in snippet.lower()
        assert "<untrusted_graph_data>" in res.observation_text
    finally:
        sidecar.close()


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WITNESS_LIVE_DOCKER") != "1",
    reason="Set WITNESS_LIVE_DOCKER=1 and NEO4J_AUTH to run live Neo4j operator test.",
)
def test_live_neo4j_operator_executor_negation_chain(tmp_path: Path) -> None:
    """Optional live Neo4j Docker verification of OperatorExecutor chain on negation_absence."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")
    profile = cfg.get_profile("micro_lpg")
    neg = build_negation_absence_fixture()
    csv_res = export_to_neo4j_csv(neg.graph, tmp_path / "csv")

    with Neo4jContainerManager(
        compose_file=repo_root / "docker" / "docker-compose.neo4j.yaml",
        profiles_config=cfg,
    ) as mgr:
        mgr.run_bulk_import(profile, csv_res)
        mgr.start_write_mode(profile, import_dir=csv_res.output_dir)
        wdriver = mgr.wait_for_bolt()
        try:
            mgr.create_constraints_and_indexes(
                wdriver,
                labels=neg.schema_profile.node_labels,
                domain_id_property="eid",
            )
            db_uuid = mgr.fetch_db_uuid(wdriver)
        finally:
            wdriver.close()

        manifest = neg.manifest.model_copy(update={"db_uuid": db_uuid})
        mpath = seal_manifest(tmp_path / "manifest.json", manifest)
        rdriver, sealed = mgr.start_serve_mode("micro_lpg", mpath)
        client = ReadOnlyNeo4jClient(rdriver, sealed)
        try:
            executor = OperatorExecutor(
                client=client,
                registry=client.registry,
                compiler=client.compiler,
                output_mode=OutputMode.EXACT_TABLE,
            )
            ws = Workspace(db_snapshot_id=sealed.db_snapshot_id)
            r1 = executor.execute(
                OperatorName.ANCHOR_SEARCH,
                {
                    "query_text": "Hypertension",
                    "mode": "bm25",
                    "field_scope": "identity",
                    "labels": ("Disease",),
                },
                ws,
            )
            assert r1.ok and r1.output_handle == "p_1"
            r2 = executor.execute(
                OperatorName.TYPED_EXPAND,
                {"source_handle": "p_1", "rel_type": "TREATS", "target_label": "Drug"},
                r1.workspace,
            )
            assert r2.ok and r2.output_handle == "p_2"
            r3 = executor.execute(
                OperatorName.CHECK_ABSENCE,
                {
                    "source_handle": "p_2",
                    "forbidden_rel": "CAUSES",
                    "forbidden_target_entity_ref": {
                        "label": "SideEffect",
                        "domain_id": "se_severe",
                    },
                    "clause_id": "c_no_severe",
                },
                r2.workspace,
            )
            assert r3.ok
            assert set(r3.workspace.get_pool(r3.output_handle or "").domain_ids()) == {"d1", "d3"}
            assert len(r3.absence_certificates) == 2
        finally:
            client.close()
