"""Open a sealed graph volume as a read-only, fully wired live session (Neo4j + vectors)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from witness_rag.infra.container_manager import Neo4jContainerManager, load_profiles_config
from witness_rag.ingest.stark_loader import ReviewSidecarStore
from witness_rag.neo4j.client import ReadOnlyNeo4jClient
from witness_rag.runtime.live_runner import GraphComponents
from witness_rag.vector.faiss_mmap import Qwen3Embedder

SIDECAR_FILENAME = "review_sidecar.sqlite"


@contextmanager
def open_live_graph(
    graph_profile: str,
    artifacts_dir: Path,
    *,
    profiles_path: Path = Path("configs/neo4j_profiles.yaml"),
    compose_file: Path = Path("docker/docker-compose.neo4j.yaml"),
    allow_test_eval: bool = False,
    embedder_device: str = "cpu",
) -> Iterator[GraphComponents]:
    """Boot the read-only container for `graph_profile` and yield agent-ready components.

    Uses the artifacts written by `scripts/ingest_graph.py` (manifest.json, vector/, optional
    review sidecar). The query embedder runs on CPU so the GPU stays free for vLLM (KTD2),
    unless `embedder_device` explicitly asks for a GPU.
    The container is stopped gracefully on exit.
    """
    profiles = load_profiles_config(profiles_path)
    with Neo4jContainerManager(compose_file=compose_file, profiles_config=profiles) as mgr:
        driver, manifest = mgr.start_serve_mode(
            graph_profile, artifacts_dir / "manifest.json", allow_test_eval=allow_test_eval
        )
        client = ReadOnlyNeo4jClient(driver, manifest)
        embedder = Qwen3Embedder(
            model_id=manifest.embedding_model_id,
            device=embedder_device,
            dim=manifest.embedding_dim,
        )
        vector_store = client.open_vector_store(
            artifacts_dir / "vector", embedder=embedder,
            allow_gpu_embedder=embedder_device != "cpu",
        )
        sidecar_path = artifacts_dir / SIDECAR_FILENAME
        sidecar = ReviewSidecarStore(sidecar_path) if sidecar_path.exists() else None
        try:
            yield GraphComponents(
                client=client,
                registry=client.registry,
                compiler=client.compiler,
                db_snapshot_id=manifest.db_snapshot_id,
                vector_store=vector_store,
                embedder=embedder,
                review_sidecar=sidecar,
            )
        finally:
            vector_store.close()
            if sidecar is not None:
                sidecar.close()
            driver.close()
