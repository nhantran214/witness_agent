"""Integration tests for U2 end-to-end ingestion, sealing, and two-phase lifecycle."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from witness_rag.contracts.clauses import GraphManifest
from witness_rag.infra.container_manager import (
    Neo4jContainerManager,
    load_manifest,
    load_profiles_config,
    seal_manifest,
)
from witness_rag.ingest.csv_exporter import export_to_neo4j_csv
from witness_rag.ingest.cypherbench_loader import load_cypherbench_simplekg
from witness_rag.ingest.schema_profiler import compute_schema_hash, profile_normalized_graph
from witness_rag.vector.faiss_mmap import DeterministicHashEmbedder, DiskBackedFaissVectorStore
from witness_rag.vector.protocol import VectorChannel


def test_end_to_end_offline_ingest_and_seal_pipeline(tmp_path: Path) -> None:
    """Verify full F1 pipeline (load -> profile -> CSV -> vector -> seal -> serve-guard)."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")
    profile = cfg.get_profile("cypherbench_terrorist_attack")

    kg_path = tmp_path / "terrorist_attack.json"
    kg_path.write_text(
        json.dumps(
            {
                "entities": [
                    {
                        "eid": "a1",
                        "label": "Attack",
                        "name": "Alpha",
                        "properties": {
                            "date": "2020-02-02",
                            "tags": ["bomb", "north"],
                        },
                    },
                    {
                        "eid": "o1",
                        "label": "Organization",
                        "name": "GroupX",
                        "properties": {"region": "North"},
                    },
                    {
                        "eid": "o2",
                        "label": "Organization",
                        "name": "GroupY",
                        "properties": {"region": "South"},
                    },
                ],
                "relations": [
                    {"rid": "0", "subj_id": "a1", "obj_id": "o1", "label": "PERPETRATED_BY"},
                    {"rid": "1", "subj_id": "o1", "obj_id": "o2", "label": "ALLIED_WITH"},
                    {"rid": "2", "subj_id": "o2", "obj_id": "o1", "label": "ALLIED_WITH"},
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_cypherbench_simplekg(
        "terrorist_attack",
        kg_path,
        dataset_commit_sha="pinned-commit-001",
    )
    schema_profile = profile_normalized_graph(loaded.graph)
    schema_hash = compute_schema_hash(schema_profile)
    csv_res = export_to_neo4j_csv(loaded.graph, tmp_path / "csv")
    assert csv_res.node_count == 3
    assert csv_res.edge_count == 3

    embedder = DeterministicHashEmbedder(dim=32)
    snapshot_id = f"cb-ta-{schema_hash[:12]}"
    vec_store = DiskBackedFaissVectorStore.build_from_texts(
        tmp_path / "vector",
        db_snapshot_id=snapshot_id,
        embedder=embedder,
        domain_ids=[n.domain_id for n in loaded.graph.nodes],
        labels_list=[n.labels for n in loaded.graph.nodes],
        identity_texts=[n.identity_text for n in loaded.graph.nodes],
        context_texts=[n.context_text for n in loaded.graph.nodes],
    )
    vec_store.bind_neo4j_element_ids(
        [
            ("a1", "4:ta:1", ("Attack",)),
            ("o1", "4:ta:2", ("Organization",)),
            ("o2", "4:ta:3", ("Organization",)),
        ]
    )

    # Simulate bulk import + write mode invocation via deterministic runner.
    commands: list[list[str]] = []

    def _runner(
        cmd: list[str], env: dict[str, str] | None, check: bool
    ) -> subprocess.CompletedProcess[str]:
        del env, check
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with Neo4jContainerManager(
        compose_file=repo_root / "docker" / "docker-compose.neo4j.yaml",
        profiles_config=cfg,
        command_runner=_runner,
        env={"NEO4J_AUTH": "neo4j/TestOnlyPass123!"},
    ) as mgr:
        mgr.run_bulk_import(profile, csv_res)
        mgr.start_write_mode(profile, import_dir=csv_res.output_dir)

    assert any("neo4j-admin" in " ".join(c) for c in commands)
    assert any("neo4j-ingest" in " ".join(c) for c in commands)
    assert commands[-1][:2] == ["docker", "rm"]

    manifest = GraphManifest(
        db_snapshot_id=snapshot_id,
        db_uuid="store-ta-001",
        schema_hash=schema_hash,
        embedding_model_id=embedder.model_id,
        embedding_dim=embedder.dim,
        dataset_commit_sha="pinned-commit-001",
        schema_profile=schema_profile,
        domain_id_property="eid",
    )
    mpath = seal_manifest(tmp_path / "manifest.json", manifest)
    reloaded = load_manifest(mpath)
    assert reloaded.db_snapshot_id == snapshot_id

    # Verify vector store reopens read-only and serves hydrated hits.
    vec_store.close()
    reopened = DiskBackedFaissVectorStore(tmp_path / "vector", expected_db_snapshot_id=snapshot_id)
    qvec = embedder.encode(["GroupX North"], is_query=True)[0]
    hits = reopened.search(
        qvec, channel=VectorChannel.BOTH, top_k=2, allowed_labels={"Organization"}
    )
    assert hits[0].domain_id == "o1"
    assert hits[0].element_id == "4:ta:2"
    reopened.close()


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WITNESS_LIVE_DOCKER") != "1",
    reason="Set WITNESS_LIVE_DOCKER=1 and NEO4J_AUTH to run live Docker Neo4j 2026.10.2 test.",
)
def test_live_docker_neo4j_two_phase_smoke(tmp_path: Path) -> None:
    """Optional live Docker verification: bulk import -> write mode -> read-only write canary."""
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_profiles_config(repo_root / "configs" / "neo4j_profiles.yaml")
    profile = cfg.get_profile("micro_lpg")

    kg_path = tmp_path / "micro.json"
    kg_path.write_text(
        json.dumps(
            {
                "entities": [
                    {"eid": "n1", "label": "Entity", "name": "Alpha", "properties": {}},
                    {"eid": "n2", "label": "Entity", "name": "Beta", "properties": {}},
                ],
                "relations": [
                    {"rid": "0", "subj_id": "n1", "obj_id": "n2", "label": "LINKED_TO"}
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_cypherbench_simplekg("micro_lpg", kg_path, dataset_commit_sha="smoke")
    schema_profile = profile_normalized_graph(loaded.graph)
    csv_res = export_to_neo4j_csv(loaded.graph, tmp_path / "csv")

    with Neo4jContainerManager(
        compose_file=repo_root / "docker" / "docker-compose.neo4j.yaml",
        profiles_config=cfg,
    ) as mgr:
        mgr.build_image()
        mgr.run_bulk_import(profile, csv_res)
        mgr.start_write_mode(profile, import_dir=csv_res.output_dir)
        driver = mgr.wait_for_bolt()
        try:
            mgr.create_constraints_and_indexes(
                driver,
                labels=schema_profile.node_labels,
                domain_id_property="eid",
            )
            db_uuid = mgr.fetch_db_uuid(driver)
        finally:
            driver.close()

        manifest = GraphManifest(
            db_snapshot_id="micro-live-smoke",
            db_uuid=db_uuid,
            schema_hash=compute_schema_hash(schema_profile),
            embedding_model_id="deterministic-hash-test",
            embedding_dim=32,
            dataset_commit_sha="smoke",
            schema_profile=schema_profile,
            domain_id_property="eid",
        )
        mpath = seal_manifest(tmp_path / "manifest.json", manifest)
        serve_driver, _ = mgr.start_serve_mode("micro_lpg", mpath)
        serve_driver.close()
