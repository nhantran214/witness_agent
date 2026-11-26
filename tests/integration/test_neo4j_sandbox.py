"""Integration tests for U3: End-to-end Compiler + 4-Layer Sandbox + Vector Hydrate + AE1 Hub."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.micro_lpg import (
    build_diamond_symmetric_fixture,
    build_hub_intersection_fixture,
)
from witness_rag.compiler.ast_compiler import IntersectionConstraint
from witness_rag.compiler.sandbox import ExplainPlanNode, ExplainSummary
from witness_rag.contracts.clauses import EntityRef
from witness_rag.infra.container_manager import (
    Neo4jContainerManager,
    load_profiles_config,
    seal_manifest,
)
from witness_rag.ingest.csv_exporter import export_to_neo4j_csv
from witness_rag.neo4j.client import ReadOnlyNeo4jClient
from witness_rag.vector.faiss_mmap import DeterministicHashEmbedder, DiskBackedFaissVectorStore
from witness_rag.vector.protocol import VectorChannel


def test_vector_to_node_by_element_id_seek_integration(tmp_path: Path) -> None:
    """Verify label-free VectorStore search hydrates via NodeByElementIdSeek (no AllNodesScan)."""
    dia = build_diamond_symmetric_fixture()
    embedder = DeterministicHashEmbedder(dim=32)
    elem_map = {n.domain_id: f"4:dia:{i}" for i, n in enumerate(dia.graph.nodes)}

    vec_dir = tmp_path / "vec_dia"
    built = DiskBackedFaissVectorStore.build_from_texts(
        vec_dir,
        db_snapshot_id=dia.manifest.db_snapshot_id,
        embedder=embedder,
        domain_ids=[n.domain_id for n in dia.graph.nodes],
        labels_list=[n.labels for n in dia.graph.nodes],
        identity_texts=[n.identity_text for n in dia.graph.nodes],
        context_texts=[n.context_text for n in dia.graph.nodes],
        element_ids=[elem_map[n.domain_id] for n in dia.graph.nodes],
    )
    built.close()

    by_eid = {elem_map[n.domain_id]: n for n in dia.graph.nodes}

    class _MockSummary:
        query_type = "r"
        plan = ExplainPlanNode(
            "ProduceResults",
            3.0,
            (ExplainPlanNode("NodeByElementIdSeek", 3.0),),
        )
        gql_status_objects: tuple[Any, ...] = ()
        notifications: tuple[Any, ...] = ()

    class _MockTx:
        def run(self, _cypher: str, params: Mapping[str, Any]) -> Any:
            eids = params.get("p_0", [])

            class _Res:
                def data(self) -> list[dict[str, Any]]:
                    return [
                        {
                            "element_id": eid,
                            "domain_id": by_eid[eid].domain_id,
                            "labels": list(by_eid[eid].labels),
                            "props": dict(by_eid[eid].properties),
                        }
                        for eid in eids
                        if eid in by_eid
                    ]

            return _Res()

    class _MockSession:
        def __enter__(self) -> _MockSession:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute_read(self, fn: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            return fn(_MockTx())

    class _MockDriver:
        def execute_query(self, *_args: Any, **_kwargs: Any) -> tuple[list[Any], Any, list[str]]:
            return ([], _MockSummary(), [])

        def session(self, **_kwargs: Any) -> _MockSession:
            return _MockSession()

        def close(self) -> None:
            return None

    client = ReadOnlyNeo4jClient(
        _MockDriver(),  # type: ignore[arg-type]
        dia.manifest,
        verify_live_manifest=False,
    )
    vs = client.open_vector_store(vec_dir, embedder=embedder)
    qvec = embedder.encode(["Starlight sci-fi"], is_query=True)[0]
    hits = vs.search(qvec, channel=VectorChannel.BOTH, top_k=3)
    eids = [h.element_id for h in hits if h.element_id is not None]
    assert len(eids) == 3

    hydrated = client.hydrate_nodes_by_element_ids(eids, fields=("name",))
    assert hydrated.explain_summary is not None
    assert "UNWIND $p_0 AS n_seed_eid" in hydrated.executed_cypher
    assert "elementId(n) = n_seed_eid" in hydrated.executed_cypher
    assert any(r["domain_id"] == "m1" for r in hydrated.rows)
    vs.close()


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WITNESS_LIVE_DOCKER") != "1",
    reason="Set WITNESS_LIVE_DOCKER=1 and NEO4J_AUTH to run live Neo4j AE1 hub sandbox test.",
)
def test_live_neo4j_ae1_hub_50k_pattern_intersect(tmp_path: Path) -> None:
    """AE1 live integration: 50,000-edge hub PATTERN_INTERSECT executes without CartesianProduct."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")
    profile = cfg.get_profile("micro_lpg")

    hub = build_hub_intersection_fixture(hub_degree=50_000)
    csv_res = export_to_neo4j_csv(hub.graph, tmp_path / "csv")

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
                labels=hub.schema_profile.node_labels,
                domain_id_property="eid",
            )
            db_uuid = mgr.fetch_db_uuid(wdriver)
        finally:
            wdriver.close()

        manifest = hub.manifest.model_copy(update={"db_uuid": db_uuid})
        mpath = seal_manifest(tmp_path / "manifest.json", manifest)
        rdriver, sealed = mgr.start_serve_mode("micro_lpg", mpath)
        client = ReadOnlyNeo4jClient(rdriver, sealed)
        try:
            compiled = client.compiler.compile_pattern_intersect(
                [
                    IntersectionConstraint(
                        anchor_entity_ref=EntityRef(label="Anchor", domain_id="hub_a"),
                        rel_type="LINKED_TO",
                        anchor_degree=50_000,
                    ),
                    IntersectionConstraint(
                        anchor_entity_ref=EntityRef(label="Anchor", domain_id="low_b"),
                        rel_type="LINKED_TO",
                        anchor_degree=5,
                    ),
                ],
                target_label="Item",
                allow_soft_relaxation=False,
                k=10,
            )
            result = client.execute_compiled(compiled)
            assert isinstance(result.explain_summary, ExplainSummary)
            got_ids = sorted(str(r["domain_id"]) for r in result.rows)
            assert got_ids == ["item_0", "item_1"]
        finally:
            client.close()
