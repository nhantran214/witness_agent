"""Unit tests for U3: Micro-LPG fixtures, SchemaRegistry, AstCypherCompiler, and Sandbox."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.micro_lpg import (
    build_all_micro_fixtures,
    build_diamond_symmetric_fixture,
    build_hub_intersection_fixture,
    build_negation_absence_fixture,
    build_typed_multiedge_fixture,
)
from witness_rag.compiler.ast_compiler import (
    AbsenceConstraintSpec,
    AggregatePlanSpec,
    AstCypherCompiler,
    IntersectionConstraint,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.compiler.sandbox import (
    CypherSandbox,
    ExplainPlanNode,
    ExplainSummary,
    SandboxViolationError,
    escape_lucene_query,
)
from witness_rag.contracts.clauses import (
    EntityRef,
    RelationTripleProfile,
    SchemaProfile,
)
from witness_rag.infra.container_manager import ManifestVerificationError
from witness_rag.neo4j.client import ReadOnlyNeo4jClient, verify_vector_store_manifest
from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry
from witness_rag.vector.faiss_mmap import (
    DeterministicHashEmbedder,
    DiskBackedFaissVectorStore,
    Qwen3Embedder,
)


def test_six_shared_micro_lpg_fixtures_invariants() -> None:
    fixtures = build_all_micro_fixtures(hub_degree=200)
    assert set(fixtures.keys()) == {
        "diamond_symmetric",
        "hub_intersection",
        "negation_absence",
        "large_aggregation",
        "union_components",
        "typed_multiedge",
    }

    # (a) Diamond + symmetric rho=1.0 + multi-rel pair
    dia = fixtures["diamond_symmetric"]
    reg_dia = SchemaSymbolRegistry.from_manifest(dia.manifest)
    assert reg_dia.is_multi_rel_pair("Person", "Movie") is True
    allied = reg_dia.triples_for_rel("ALLIED_WITH", src_label="Studio", dst_label="Studio")[0]
    assert allied.reciprocity == pytest.approx(1.0)

    # (b) Hub fixture verifies AE1 scale capability (50,000-edge hub builds cleanly)
    hub_50k = build_hub_intersection_fixture(hub_degree=50_000)
    assert len(hub_50k.graph.edges) == 50_006
    assert hub_50k.expectations["exact_2_anchor_targets"] == ("item_0", "item_1")

    # (d) Large aggregation exceeds max_witness_nodes=50
    agg = fixtures["large_aggregation"]
    assert agg.expectations["v_top_count"] == 70


def test_schema_registry_reciprocity_and_repair_suggestions() -> None:
    dia = build_diamond_symmetric_fixture()
    reg = SchemaSymbolRegistry.from_manifest(
        dia.manifest,
        node_properties_by_label={"Person": {"name", "role"}, "Movie": {"name", "genre", "year"}},
    )

    # Unknown label triggers SchemaRepairError with close suggestion.
    with pytest.raises(SchemaRepairError) as exc_info:
        reg.resolve_label("Persn")
    assert exc_info.value.error_code == "UNKNOWN_LABEL"
    assert "Person" in exc_info.value.suggestions

    # Unknown property triggers SchemaRepairError.
    with pytest.raises(SchemaRepairError) as prop_err:
        reg.resolve_property("genr", label="Movie")
    assert "genre" in prop_err.value.suggestions

    # High reciprocity (rho >= 0.999) forces single-direction OUT.
    dec_sym = reg.infer_direction(
        "ALLIED_WITH", src_label="Studio", dst_label="Studio", requested="AUTO"
    )
    assert dec_sym.reciprocity_mode == "FORCE_OUT"
    assert dec_sym.direction == "OUT"
    assert dec_sym.is_same_label_symmetric is True

    # Near-symmetric (0.95 <= rho < 0.999) uses UNDIRECTED_DISTINCT.
    near_profile = SchemaProfile(
        node_labels=("Person",),
        node_counts={"Person": 10},
        relation_profiles=(
            RelationTripleProfile(
                src_label="Person",
                rel_type="COLLAB",
                dst_label="Person",
                edge_count=100,
                reciprocity=0.97,
                median_out_deg=2.0,
                p99_out_deg=5.0,
            ),
            RelationTripleProfile(
                src_label="Person",
                rel_type="PARENT_OF",
                dst_label="Person",
                edge_count=50,
                reciprocity=0.0,
                median_out_deg=1.0,
                p99_out_deg=3.0,
            ),
        ),
    )
    near_reg = SchemaSymbolRegistry(near_profile)
    dec_near = near_reg.infer_direction(
        "COLLAB", src_label="Person", dst_label="Person", requested="AUTO"
    )
    assert dec_near.reciprocity_mode == "UNDIRECTED_DISTINCT"
    assert dec_near.direction == "BOTH"

    # Same-label asymmetric relation with AUTO enables server-side reverse probe.
    dec_asym = near_reg.infer_direction(
        "PARENT_OF", src_label="Person", dst_label="Person", requested="AUTO"
    )
    assert dec_asym.needs_reverse_probe is True
    assert dec_asym.direction == "OUT"

    # Static SchemaSummary is deterministic (prefix-cache safe).
    s1 = reg.render_schema_summary()
    s2 = reg.render_schema_summary()
    assert s1 == s2
    assert "ALLIED_WITH" in s1 and "symmetric rho=1.000" in s1


def test_sandbox_layer1_static_and_lucene_escaping_ae5() -> None:
    sandbox = CypherSandbox(max_hops_cap=3)

    # AE5: Lucene special characters escaped cleanly.
    assert escape_lucene_query("BRCA1/2") == r"BRCA1\/2"
    assert escape_lucene_query("IL-6") == r"IL\-6"
    assert escape_lucene_query('10"') == r"10\""
    assert escape_lucene_query("C++") == r"C\+\+"
    assert escape_lucene_query("A && B NOT C") == r"A \&& B not C"

    # Forbidden writes, DDL, LOAD CSV, unsafe CALL procedures, unbounded paths MUST fail.
    forbidden_queries = [
        ("STATIC_WRITE", "MATCH (n:Person) DELETE n"),
        ("STATIC_WRITE", "MERGE (n:Person {name: 'Evil'}) RETURN n"),
        ("STATIC_WRITE", "LOAD CSV FROM 'http://evil.local/x.csv' AS row RETURN row"),
        (
            "STATIC_PROCEDURE",
            "CALL apoc.cypher.doIt('MATCH (n) DELETE n', {}) YIELD value RETURN value",
        ),
        ("STATIC_PROCEDURE", "CALL apoc.cypher.run('RETURN 1', {}) YIELD value RETURN value"),
        ("STATIC_PROCEDURE", "CALL apoc.load.json('http://evil.local') YIELD value RETURN value"),
        ("STATIC_PROCEDURE", "CALL dbms.listConfig() YIELD name RETURN name"),
        # Paren-less standalone procedure calls are valid Cypher and must be caught too.
        ("STATIC_PROCEDURE", "CALL dbms.listConfig YIELD name RETURN name"),
        ("STATIC_PROCEDURE", "CALL dbms.components"),
        ("STATIC_PROCEDURE", "CALL `dbms`.`listConfig` YIELD name RETURN name"),
        ("STATIC_PROCEDURE", "CALL dbms . listConfig ( ) YIELD name RETURN name"),
        ("STATIC_UNBOUNDED_PATH", "MATCH (a:Person)-[:KNOWS*]-(b:Person) RETURN b"),
        ("STATIC_UNBOUNDED_PATH", "MATCH (a:Person)-[:KNOWS*1..]-(b:Person) RETURN b"),
        ("STATIC_UNBOUNDED_PATH", "MATCH (a:Person)-[:KNOWS*1..5]-(b:Person) RETURN b"),
        (
            "STATIC_UNBOUNDED_PATH",
            "MATCH (a:Person) ((:Person)-[:KNOWS]->(:Person))+ (b:Person) RETURN b",
        ),
        ("STATIC_SYNTAX", "MATCH (n:Person) RETURN n; MATCH (m:Person) RETURN m"),
    ]
    for expected_layer, bad_q in forbidden_queries:
        with pytest.raises(SandboxViolationError) as exc_info:
            sandbox.validate_static(bad_q)
        assert exc_info.value.layer == expected_layer, f"Failed on query: {bad_q}"

    # Legitimate read-only queries (CALL { UNION }, allowlisted fulltext, [*1..3]) pass.
    allowed_queries = [
        "MATCH (a:Person)-[:KNOWS*1..3]->(b:Person) WHERE a.eid = $p_0 RETURN b.eid",
        (
            "CALL db.index.fulltext.queryNodes('ft_identity', $p_0) "
            "YIELD node, score RETURN node, score"
        ),
        (
            "CALL { MATCH (a:Anchor)-[:LINKED_TO]->(t:Item) RETURN t LIMIT 10 "
            "UNION MATCH (b:Anchor)-[:LINKED_TO]->(t:Item) RETURN t LIMIT 10 } RETURN t"
        ),
        # Scoped subquery forms `CALL (x) { ... }` and `CALL () { ... }` are not procedures.
        "MATCH (a:Person) CALL (a) { MATCH (a)-[:KNOWS]->(b:Person) RETURN b } RETURN b",
        "CALL () { MATCH (a:Person) RETURN a LIMIT 1 } RETURN a",
        # Write keyword inside quoted string literal must not false-positive.
        "MATCH (n:Person) WHERE n.name = 'DELETE MERGE' RETURN n.eid",
    ]
    for ok_q in allowed_queries:
        sandbox.validate_static(ok_q)


def test_sandbox_layer2_explain_plan_guards() -> None:
    sandbox = CypherSandbox(cartesian_single_entity_max_rows=4.0)

    # Non-read query_type rejected.
    with pytest.raises(SandboxViolationError) as e_write:
        sandbox.validate_explain_summary(ExplainSummary(query_type="w"))
    assert e_write.value.layer == "EXPLAIN_WRITE"

    # GQLSTATUS 03N91 rejected.
    with pytest.raises(SandboxViolationError) as e_unb:
        sandbox.validate_explain_summary(ExplainSummary(query_type="r", gql_statuses=("03N91",)))
    assert e_unb.value.layer == "EXPLAIN_UNBOUNDED"

    # AllNodesScan rejected.
    with pytest.raises(SandboxViolationError) as e_scan:
        sandbox.validate_explain_summary(
            ExplainSummary(
                query_type="r",
                plan=ExplainPlanNode(
                    "ProduceResults", 10.0, (ExplainPlanNode("AllNodesScan", 1000.0),)
                ),
            )
        )
    assert e_scan.value.layer == "EXPLAIN_ALL_NODES_SCAN"

    # Large CartesianProduct rejected.
    with pytest.raises(SandboxViolationError) as e_cart:
        sandbox.validate_explain_summary(
            ExplainSummary(
                query_type="r",
                plan=ExplainPlanNode("CartesianProduct", 50000.0),
                gql_statuses=("03N90",),
            )
        )
    assert e_cart.value.layer == "EXPLAIN_CARTESIAN"

    # Single-entity CartesianProduct (EstimatedRows <= 4) ALLOWED (R5 / U3).
    sandbox.validate_explain_summary(
        ExplainSummary(
            query_type="r",
            plan=ExplainPlanNode("CartesianProduct", 2.0),
            gql_statuses=("03N90",),
        )
    )

    # NodeByElementIdSeek passes cleanly.
    sandbox.validate_explain_summary(
        ExplainSummary(
            query_type="r",
            plan=ExplainPlanNode(
                "ProduceResults", 5.0, (ExplainPlanNode("NodeByElementIdSeek", 5.0),)
            ),
        )
    )


def test_compiler_hub_pattern_intersect_and_soft_hard_pigeonhole_ae1() -> None:
    hub = build_hub_intersection_fixture(hub_degree=200)
    reg = SchemaSymbolRegistry.from_manifest(hub.manifest)
    compiler = AstCypherCompiler(reg)
    sandbox = CypherSandbox()

    c_hub = IntersectionConstraint(
        clause_id="c_hub",
        anchor_entity_ref=EntityRef(
            label="Anchor", domain_id="hub_a", canonical_name="MegaHubAnchor"
        ),
        rel_type="LINKED_TO",
        anchor_degree=50_000,
    )
    c_low = IntersectionConstraint(
        clause_id="c_low",
        anchor_entity_ref=EntityRef(
            label="Anchor", domain_id="low_b", canonical_name="RareAnchorB"
        ),
        rel_type="LINKED_TO",
        anchor_degree=5,
    )
    c_rare = IntersectionConstraint(
        clause_id="c_rare",
        anchor_entity_ref=EntityRef(
            label="Anchor", domain_id="rare_c", canonical_name="SoftAnchorC"
        ),
        rel_type="LINKED_TO",
        anchor_degree=1,
    )

    # Hard mode: MUST seed from c_low (degree 5) and put c_hub (degree 50,000) inside EXISTS!
    hard_q = compiler.compile_pattern_intersect(
        [c_hub, c_low],
        target_label="Item",
        allow_soft_relaxation=False,
        k=10,
    )
    sandbox.validate_static(hard_q.cypher)
    assert "EXISTS {" in hard_q.cypher
    # First parameter $p_0 MUST be the selective anchor "low_b", NOT "hub_a"!
    assert hard_q.params["p_0"] == "low_b"
    assert "hub_a" in hard_q.params.values()

    # Soft-Hard Pigeonhole mode for m=2 with huge hub: skips hub branch completely!
    soft_2 = compiler.compile_pattern_intersect(
        [c_hub, c_low],
        target_label="Item",
        allow_soft_relaxation=True,
        k=10,
        max_branch_expand=500,
    )
    sandbox.validate_static(soft_2.cypher)
    assert soft_2.soft_relaxation_used is True
    assert "UNION" not in soft_2.cypher  # Hub branch skipped for m=2!
    assert "matched_count" in soft_2.cypher and "clause_mask" in soft_2.cypher

    # Soft-Hard Pigeonhole for m=3: seeds ONLY from the 2 lowest-degree anchors {c_rare, c_low}!
    soft_3 = compiler.compile_pattern_intersect(
        [c_hub, c_low, c_rare],
        target_label="Item",
        allow_soft_relaxation=True,
        k=10,
        max_branch_expand=500,
    )
    sandbox.validate_static(soft_3.cypher)
    assert "UNION" in soft_3.cypher
    assert soft_3.cypher.count("UNION") == 1  # Strictly 2 seed branches, never 3!
    assert soft_3.params["p_0"] == 500  # branch cap
    assert soft_3.params["p_1"] == "rare_c"  # lowest degree (1)
    assert soft_3.params["p_2"] == "low_b"  # 2nd lowest degree (5)


def test_compiler_regime_a_psjs_reciprocity_unwind_and_fallback() -> None:
    dia = build_diamond_symmetric_fixture()
    reg_dia = SchemaSymbolRegistry.from_manifest(dia.manifest)
    comp_dia = AstCypherCompiler(reg_dia)
    sandbox = CypherSandbox()

    # 1. Unanchored symmetric pair COUNT inserts `elementId(s1) < elementId(s2)` symmetry breaking!
    sym_count = comp_dia.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="s1",
            root_label="Studio",
            hops=(
                TraversalHopSpec(
                    src_var="s1",
                    rel_var="r0",
                    dst_var="s2",
                    rel_type="ALLIED_WITH",
                    dst_label="Studio",
                ),
            ),
            target_var="s1",
            agg_fn="COUNT",
            agg_var="r0",
            agg_alias="pair_count",
        )
    )
    sandbox.validate_static(sym_count.cypher)
    assert sym_count.compilation_mode == "REGIME_A_PSJS"
    assert sym_count.psjs_fallback_mode is False
    assert sym_count.symmetry_breaking_applied is True
    assert "elementId(s1) < elementId(s2)" in sym_count.cypher
    # Verify ALL MATCH/WHERE come BEFORE RETURN (no premature WITH ... AS ... breaking PSJS!).
    assert " WITH " not in sym_count.cypher

    # 2. Pinned EntityRef + NOT EXISTS produces clean PSJS Cypher.
    neg = build_negation_absence_fixture()
    comp_neg = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(neg.manifest))
    neg_q = comp_neg.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="d",
            root_label="Drug",
            hops=(
                TraversalHopSpec(
                    src_var="d",
                    rel_var="r_t",
                    dst_var="dis",
                    rel_type="TREATS",
                    dst_label="Disease",
                    dst_entity_ref=EntityRef(
                        label="Disease", domain_id="dis1", canonical_name="Hypertension"
                    ),
                ),
            ),
            absence_constraints=(
                AbsenceConstraintSpec(
                    clause_id="c_no_tox",
                    src_var="d",
                    forbidden_rel="CAUSES",
                    forbidden_target_label="SideEffect",
                    forbidden_target_entity_ref=EntityRef(
                        label="SideEffect", domain_id="se_severe"
                    ),
                ),
            ),
            target_var="d",
            return_fields=("d.name",),
        )
    )
    sandbox.validate_static(neg_q.cypher)
    assert neg_q.psjs_fallback_mode is False
    assert neg_q.has_negation is True
    assert "NOT EXISTS {" in neg_q.cypher
    assert len(neg_q.active_entity_refs) == 2

    # 3. HAVING triggers explicit psjs_fallback_mode=True + LIST[STR] UNWIND works cleanly.
    typed = build_typed_multiedge_fixture()
    comp_typed = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(typed.manifest))
    having_q = comp_typed.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="g",
            root_label="Gene",
            root_filters=(
                PropertyFilter(prop="discovered_date", op=">=", value="1990-01-01", is_date=True),
            ),
            target_var="g",
            unwind_prop="tags",
            group_by=("unwind_item",),
            agg_fn="COUNT",
            agg_var="g",
            agg_alias="tag_cnt",
            having_filters=(PropertyFilter(prop="tag_cnt", op=">=", value=1),),
        )
    )
    sandbox.validate_static(having_q.cypher)
    assert having_q.psjs_fallback_mode is True
    assert having_q.compilation_mode == "REGIME_A_FALLBACK"
    assert "UNWIND g.`tags` AS unwind_item" in having_q.cypher
    assert "date($p_0)" in having_q.cypher


def test_compiler_regime_a_optional_hop_does_not_capture_mandatory_predicates() -> None:
    """Root anchor and NOT EXISTS predicates must filter rows, not the OPTIONAL MATCH.

    Cypher binds a WHERE to the immediately preceding (OPTIONAL) MATCH. If the root anchor
    predicate trails an OPTIONAL MATCH, it only nulls out the optional part and every Drug
    row survives -> executing-yet-wrong-rows.
    """
    neg = build_negation_absence_fixture()
    comp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(neg.manifest))
    q = comp.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="d",
            root_label="Drug",
            root_entity_ref=EntityRef(label="Drug", domain_id="drug_a"),
            hops=(
                TraversalHopSpec(
                    src_var="d",
                    rel_var="r_t",
                    dst_var="dis",
                    rel_type="TREATS",
                    dst_label="Disease",
                    optional=True,
                    dst_filters=(PropertyFilter(prop="name", op="=", value="Hypertension"),),
                ),
            ),
            absence_constraints=(
                AbsenceConstraintSpec(
                    src_var="d", forbidden_rel="CAUSES", forbidden_target_label="SideEffect"
                ),
            ),
            target_var="d",
            return_fields=("d.name",),
        )
    )
    CypherSandbox().validate_static(q.cypher)
    opt_idx = q.cypher.index("OPTIONAL MATCH")
    mandatory_part, optional_part = q.cypher[:opt_idx], q.cypher[opt_idx:]
    # Root anchor + negation constrain the mandatory MATCH.
    assert "d.`eid` = $" in mandatory_part or "d.eid = $" in mandatory_part.replace("`", "")
    assert "NOT EXISTS {" in mandatory_part
    # Optional hop's own filter stays attached to the OPTIONAL MATCH.
    assert "dis.`name`" in optional_part.split("RETURN")[0]
    assert "NOT EXISTS {" not in optional_part


def test_vector_manifest_verification_and_online_cpu_enforcement(tmp_path: Path) -> None:
    dia = build_diamond_symmetric_fixture()
    embedder = DeterministicHashEmbedder(dim=32)
    store = DiskBackedFaissVectorStore.build_from_texts(
        tmp_path / "vec",
        db_snapshot_id=dia.manifest.db_snapshot_id,
        embedder=embedder,
        domain_ids=[n.domain_id for n in dia.graph.nodes],
        labels_list=[n.labels for n in dia.graph.nodes],
        identity_texts=[n.identity_text for n in dia.graph.nodes],
        context_texts=[n.context_text for n in dia.graph.nodes],
        element_ids=[f"4:dia:{i}" for i in range(len(dia.graph.nodes))],
    )
    verify_vector_store_manifest(store, dia.manifest, embedder=embedder)

    # Wrong embedding_model_id in manifest MUST be rejected.
    bad_manifest = dia.manifest.model_copy(update={"embedding_model_id": "different-model"})
    with pytest.raises(ManifestVerificationError, match="embedding_model_id"):
        verify_vector_store_manifest(store, bad_manifest)

    # Online Qwen3Embedder on CUDA MUST be rejected (0 VRAM rule per KTD2).
    qwen_manifest = dia.manifest.model_copy(
        update={"embedding_model_id": "Qwen/Qwen3-Embedding-0.6B", "embedding_dim": 1024}
    )

    class _FakeQwenStore:
        db_snapshot_id = qwen_manifest.db_snapshot_id
        embedding_model_id = "Qwen/Qwen3-Embedding-0.6B"
        embedding_dim = 1024

        def search(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def score_candidates(self, *args: Any, **kwargs: Any) -> dict[Any, float]:
            return {}

        def lookup_element(self, _did: Any) -> tuple[str | None, tuple[str, ...]] | None:
            return None

        def close(self) -> None:
            return None

    with pytest.raises(ValueError, match="CPU"):
        verify_vector_store_manifest(
            _FakeQwenStore(),
            qwen_manifest,
            embedder=Qwen3Embedder(device="cuda"),
        )
    # An explicit opt-in (e.g. a 48 GB card) lifts the CPU-only rule; the identity checks stay.
    verify_vector_store_manifest(
        _FakeQwenStore(),
        qwen_manifest,
        embedder=Qwen3Embedder(device="cuda"),
        allow_gpu_embedder=True,
    )
    store.close()


def test_readonly_client_reverse_probe_and_sandbox_enforcement() -> None:
    # Build a same-label asymmetric graph schema so TYPED_EXPAND sets needs_reverse_probe=True.
    profile = SchemaProfile(
        node_labels=("Person",),
        node_counts={"Person": 2},
        relation_profiles=(
            RelationTripleProfile(
                src_label="Person",
                rel_type="MENTORS",
                dst_label="Person",
                edge_count=1,
                reciprocity=0.0,
                median_out_deg=1.0,
                p99_out_deg=1.0,
            ),
        ),
    )
    from witness_rag.contracts.clauses import GraphManifest
    from witness_rag.ingest.schema_profiler import compute_schema_hash

    manifest = GraphManifest(
        db_snapshot_id="snap-rev",
        db_uuid="uuid-rev",
        schema_hash=compute_schema_hash(profile),
        embedding_model_id="deterministic-hash-test",
        embedding_dim=32,
        dataset_commit_sha="v1",
        schema_profile=profile,
        domain_id_property="eid",
    )

    class _FakeSummary:
        query_type = "r"
        plan = ExplainPlanNode("ProduceResults", 2.0, (ExplainPlanNode("NodeIndexSeek", 2.0),))
        gql_status_objects: tuple[Any, ...] = ()
        notifications: tuple[Any, ...] = ()

    executed: list[str] = []

    class _FakeTx:
        def run(self, cypher: str, _params: Mapping[str, Any]) -> Any:
            executed.append(cypher)

            class _Rec:
                def __init__(self, row: dict[str, Any]) -> None:
                    self.row = row

                def data(self) -> dict[str, Any]:
                    return self.row

            class _Res:
                def data(self) -> list[dict[str, Any]]:
                    # Forward arrow returns 0 rows; reverse arrow returns the match!
                    if "<-[r:`MENTORS`]-" in cypher:
                        return [{"element_id": "4:p:1", "domain_id": "p1", "labels": ["Person"]}]
                    if "ManyRows" in cypher:
                        return [{"i": i} for i in range(7)]
                    return []

                def __iter__(self) -> Any:  # the driver's Result streams records
                    return iter([_Rec(r) for r in self.data()])

            return _Res()

    class _FakeSession:
        def __enter__(self) -> _FakeSession:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute_read(self, fn: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            return fn(_FakeTx())

    class _FakeDriver:
        def execute_query(self, *_args: Any, **_kwargs: Any) -> tuple[list[Any], Any, list[str]]:
            return ([], _FakeSummary(), [])

        def session(self, **_kwargs: Any) -> _FakeSession:
            return _FakeSession()

        def close(self) -> None:
            return None

    client = ReadOnlyNeo4jClient(
        _FakeDriver(),  # type: ignore[arg-type]
        manifest,
        verify_live_manifest=False,
    )
    compiled = client.compiler.compile_typed_expand(
        rel_type="MENTORS",
        source_entity_ref=EntityRef(label="Person", domain_id="p2"),
        target_label="Person",
        direction="AUTO",
    )
    assert compiled.needs_reverse_probe is True
    res = client.execute_compiled(compiled)
    assert res.used_reverse_probe is True
    assert len(res.rows) == 1
    assert res.rows[0]["domain_id"] == "p1"
    assert len(executed) == 2

    # Round 6 §9: a read materializes at most max_result_rows rows and says it was cut.
    client.max_result_rows = 5
    capped = client.execute_read_safe("MATCH (n:ManyRows) RETURN n.i AS i")
    assert [r["i"] for r in capped.rows] == [0, 1, 2, 3, 4] and capped.row_cap_hit
    client.max_result_rows = 7
    assert not client.execute_read_safe("MATCH (n:ManyRows) RETURN n.i AS i").row_cap_hit

    # Sandbox still blocks direct write attempts on execute_read_safe.
    with pytest.raises(SandboxViolationError) as exc_info:
        client.execute_read_safe("MATCH (n:Person) DELETE n")
    assert exc_info.value.layer == "STATIC_WRITE"


def _assert_element_id_seed(cypher: str, var: str) -> None:
    """Seeds must use per-row equality, which always plans as NodeByElementIdSeek.

    On small graphs Neo4j's cost planner turns `WHERE elementId(n) IN $list` into
    AllNodesScan + Filter (observed live on 2026.10.2), which the sandbox then rejects.
    `UNWIND $list AS x MATCH (n) WHERE elementId(n) = x` seeks regardless of graph size.
    """
    assert f"elementId({var}) IN" not in cypher, cypher
    assert re.search(rf"UNWIND \$p_\d+ AS {var}_seed_eid ", cypher), cypher
    assert f"elementId({var}) = {var}_seed_eid" in cypher, cypher


def test_compiler_element_id_seeds_never_use_in_list() -> None:
    neg = build_negation_absence_fixture()
    comp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(neg.manifest))
    sandbox = CypherSandbox()
    eids = ["4:x:1", "4:x:2", "4:x:2"]

    hydrate = comp.compile_node_hydrate_by_element_ids(eids)
    _assert_element_id_seed(hydrate.cypher, "n")
    # Duplicate ids must not duplicate rows.
    assert list(hydrate.params.values())[0] == ["4:x:1", "4:x:2"]

    expand = comp.compile_typed_expand(
        source_element_ids=eids, source_label="Disease", rel_type="TREATS", target_label="Drug"
    )
    _assert_element_id_seed(expand.cypher, "src")

    absence = comp.compile_check_absence(
        source_element_ids=eids,
        source_label="Drug",
        forbidden_rel="CAUSES",
        forbidden_target_label="SideEffect",
    )
    _assert_element_id_seed(absence.cypher, "n")
    assert "NOT EXISTS {" in absence.cypher

    hub = build_hub_intersection_fixture(hub_degree=20)
    hcomp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(hub.manifest))
    constraints = [
        IntersectionConstraint(
            anchor_element_ids=("4:h:1",), anchor_label="Anchor", rel_type="LINKED_TO",
            anchor_degree=3,
        ),
        IntersectionConstraint(
            anchor_element_ids=("4:h:2",), anchor_label="Anchor", rel_type="LINKED_TO",
            anchor_degree=9,
        ),
    ]
    hard = hcomp.compile_pattern_intersect(
        constraints, target_label="Item", allow_soft_relaxation=False
    )
    _assert_element_id_seed(hard.cypher.split("EXISTS")[0], "a0")
    soft = hcomp.compile_pattern_intersect(
        constraints, target_label="Item", allow_soft_relaxation=True
    )
    seed_part = soft.cypher.split("WITH DISTINCT")[0]
    _assert_element_id_seed(seed_part, "sa_0")
    _assert_element_id_seed(seed_part, "sa_1")

    regime_a = comp.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="d",
            root_label="Drug",
            root_element_ids=tuple(eids),
            target_var="d",
            return_fields=("d.name",),
        )
    )
    _assert_element_id_seed(regime_a.cypher, "d")

    for q in (hydrate, expand, absence, hard, soft, regime_a):
        sandbox.validate_static(q.cypher)


def test_neo4j_values_are_made_json_safe_at_the_client_boundary() -> None:
    """Driver rows carry neo4j.time types; traces/artifacts must stay JSON-serializable."""
    import json

    import neo4j.time

    from witness_rag.neo4j.client import to_json_safe

    row = {
        "d": neo4j.time.Date(2008, 11, 26),
        "dt": neo4j.time.DateTime(2020, 1, 2, 3, 4, 5),
        "nested": [{"when": neo4j.time.Date(1999, 1, 1)}, 3, "x", None, 1.5, True],
    }
    safe = to_json_safe(row)
    assert safe["d"] == "2008-11-26"
    assert safe["dt"].startswith("2020-01-02T03:04:05")
    assert safe["nested"][0]["when"] == "1999-01-01"
    assert safe["nested"][1:] == [3, "x", None, 1.5, True]
    json.dumps(safe)


def test_property_filter_inequality_aliases_compile_to_cypher_inequality() -> None:
    """Models write `<>` or `!=`; Neo4j only accepts `<>`, so both must compile to `<>`."""
    assert PropertyFilter(prop="name", op="<>", value="x").op == "!="  # type: ignore[arg-type]
    assert PropertyFilter(prop="name", op="==", value="x").op == "="  # type: ignore[arg-type]
    neg = build_negation_absence_fixture()
    comp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(neg.manifest))
    q = comp.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="d",
            root_label="Drug",
            root_filters=(PropertyFilter(prop="name", op="!=", value="SafeCure"),),
            target_var="d",
            return_fields=("d.name",),
        )
    )
    assert "!=" not in q.cypher
    assert re.search(r"d\.`?name`? <> \$p_\d+", q.cypher)


def test_aggregate_unbound_names_resolve_to_target_properties() -> None:
    """Bare property names and alias-like agg_var values must never reach Cypher unbound.

    Observed live: `group_by=["name"]` -> `RETURN name, ...` and `agg_var="injury_count"`
    -> `count(DISTINCT injury_count.number_of_injuries)`, both `Variable not defined`.
    """
    neg = build_negation_absence_fixture()
    comp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(neg.manifest))
    q = comp.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="d",
            root_label="Drug",
            hops=(
                TraversalHopSpec(
                    src_var="d", rel_var="r0", dst_var="s", rel_type="CAUSES",
                    dst_label="SideEffect",
                ),
            ),
            target_var="d",
            group_by=("name",),
            agg_fn="COUNT",
            agg_var="side_effect_count",
            agg_prop="severity",
            agg_alias="side_effect_count",
            sort_by="side_effect_count",
        )
    )
    ret = q.cypher.split("RETURN", 1)[1]
    assert re.search(r"d\.`?name`? AS `?name`?", ret)
    # The alias-like agg_var falls back to the ungrouped node that has the property.
    assert re.search(r"count\(DISTINCT s\.`?severity`?\)", ret)
    assert "side_effect_count." not in q.cypher
    assert "ORDER BY `side_effect_count`" in q.cypher or "ORDER BY side_effect_count" in q.cypher

    plain = comp.compile_aggregate_project(
        AggregatePlanSpec(root_var="d", root_label="Drug", target_var="d",
                          return_fields=("name", "d"))
    )
    plain_ret = plain.cypher.split("RETURN", 1)[1]
    assert re.search(r"d\.`?name`? AS `?name`?", plain_ret)
    assert re.search(r", d$", plain_ret.strip())  # bound variables stay as-is


def test_operator_limits_above_cap_are_clamped_not_rejected() -> None:
    """A too-large `limit` is a harmless over-ask; rejecting it burns a whole agent step."""
    from witness_rag.operators.registry import InspectNodesInput, TypedExpandInput

    assert TypedExpandInput(source_handle="p_1", rel_type="R", limit=1000).limit == 500
    assert InspectNodesInput(handle="p_1", limit=500).limit == 50
    with pytest.raises(ValueError):
        TypedExpandInput(source_handle="p_1", rel_type="R", limit=0)


def test_aggregate_unbound_target_var_falls_back_to_last_bound_node() -> None:
    """Observed live: root_var='attack' with the default target_var='n0' -> `n0` undefined."""
    neg = build_negation_absence_fixture()
    comp = AstCypherCompiler(SchemaSymbolRegistry.from_manifest(neg.manifest))
    hop = TraversalHopSpec(
        src_var="drug", rel_var="causes", dst_var="effect", rel_type="CAUSES",
        dst_label="SideEffect",
    )
    q = comp.compile_aggregate_project(
        AggregatePlanSpec(
            root_var="drug", root_label="Drug", hops=(hop,),
            group_by=("drug.name",), agg_fn="COUNT", agg_var="effect_count", agg_prop="name",
        )
    )
    assert "n0" not in q.cypher
    # Counting an identity property counts the entities themselves.
    assert "count(DISTINCT effect)" in q.cypher

    no_hops = comp.compile_aggregate_project(
        AggregatePlanSpec(root_var="drug", root_label="Drug", return_fields=("name",))
    )
    assert "n0" not in no_hops.cypher
    assert re.search(r"drug\.`?name`? AS `?name`?", no_hops.cypher)

