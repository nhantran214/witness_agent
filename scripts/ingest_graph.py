#!/usr/bin/env python3
"""CLI for F1: Benchmark Ingestion, Multi-Field Vector Sidecar, Parity Gate, and Volume Sealing."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import neo4j

from witness_rag.contracts.clauses import GraphManifest
from witness_rag.infra.container_manager import (
    Neo4jContainerManager,
    load_profiles_config,
    seal_manifest,
)
from witness_rag.ingest.csv_exporter import NormalizedGraph, export_to_neo4j_csv
from witness_rag.ingest.cypherbench_loader import (
    CypherBenchLoadedDataset,
    load_cypherbench_simplekg,
)
from witness_rag.ingest.parity_gate import (
    run_cypherbench_blind_test_parity,
    run_cypherbench_dev_parity,
    run_stark_sanity_gate,
)
from witness_rag.ingest.schema_profiler import compute_schema_hash, profile_normalized_graph
from witness_rag.ingest.stark_loader import (
    StarkDatasetName,
    StarkLoadedDataset,
    load_stark_from_dir,
)
from witness_rag.vector.faiss_mmap import (
    DeterministicHashEmbedder,
    DiskBackedFaissVectorStore,
    Qwen3Embedder,
)
from witness_rag.vector.protocol import Embedder


class _Neo4jReadAdapter:
    """Thin ReadQueryExecutor adapter backed by a Neo4j Bolt driver."""

    def __init__(self, driver: neo4j.Driver) -> None:
        self._driver = driver

    def run_read(
        self, cypher: str, params: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with self._driver.session(
            database="neo4j", default_access_mode=neo4j.READ_ACCESS
        ) as session:
            return session.run(cypher, dict(params or {})).data()


def _make_snapshot_id(graph_name: str, schema_hash: str, commit_sha: str) -> str:
    seed = f"{graph_name}:{schema_hash}:{commit_sha}:{uuid.uuid4().hex[:8]}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"{graph_name}-{digest}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest a STaRK or CypherBench graph into a sealed Neo4j volume (F1)."
    )
    parser.add_argument(
        "--graph",
        required=True,
        help="Profile name (e.g. stark_prime, cypherbench_terrorist_attack)",
    )
    parser.add_argument(
        "--profiles",
        type=Path,
        default=Path("configs/neo4j_profiles.yaml"),
        help="Path to neo4j_profiles.yaml",
    )
    parser.add_argument(
        "--compose-file",
        type=Path,
        default=Path("docker/docker-compose.neo4j.yaml"),
        help="Path to docker-compose.neo4j.yaml",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Local dataset directory or SimpleKG JSON path",
    )
    parser.add_argument(
        "--schema-json",
        type=Path,
        default=None,
        help="Optional CypherBench schema JSON",
    )
    parser.add_argument(
        "--qa-path",
        type=Path,
        default=None,
        help="Optional QA CSV dir (STaRK) or JSON/JSONL (CypherBench)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        required=True,
        help="Output directory for CSVs, vector sidecar, and manifest.json",
    )
    parser.add_argument(
        "--commit-sha",
        default="local",
        help="Pinned HuggingFace dataset commit SHA",
    )
    parser.add_argument(
        "--max-parity-failures",
        type=int,
        default=0,
        help="Test graphs: seal even if up to N gold queries re-execute to a different result "
        "than the released answer (logged; methods are scored against the released answer).",
    )
    parser.add_argument("--embedder", choices=("qwen3", "hash_test"), default="qwen3")
    parser.add_argument("--embed-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--skip-docker",
        action="store_true",
        help="Export CSVs, SchemaProfile, and vector index without running Docker",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profiles_cfg = load_profiles_config(args.profiles)
    profile = profiles_cfg.get_profile(args.graph)

    out_dir: Path = args.artifacts_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / "csv"
    vec_dir = out_dir / "vector"
    manifest_path = out_dir / "manifest.json"

    stark_bundle: StarkLoadedDataset | None = None
    cb_bundle: CypherBenchLoadedDataset | None = None
    graph: NormalizedGraph

    if profile.benchmark == "stark":
        ds_name_raw = profile.dataset_name or args.graph.removeprefix("stark_")
        if ds_name_raw not in ("prime", "amazon", "mag"):
            raise ValueError(f"Unsupported STaRK dataset: {ds_name_raw}")
        ds_name: StarkDatasetName = ds_name_raw  # type: ignore[assignment]
        stark_bundle = load_stark_from_dir(
            ds_name,
            args.input_dir,
            dataset_commit_sha=args.commit_sha,
            qa_dir=args.qa_path,
            sidecar_db_path=out_dir / "review_sidecar.sqlite",
        )
        graph = stark_bundle.graph
    elif profile.benchmark == "cypherbench":
        ds_name_cb = profile.dataset_name or args.graph.removeprefix("cypherbench_")
        if args.qa_path is None:
            # The gold-query parity gate is mandatory before sealing a CypherBench volume.
            raise SystemExit(
                "CypherBench ingestion requires --qa-path (HF train.json/test.json) "
                "so the gold-query parity gate can run before sealing."
            )
        q_paths = {"eval": args.qa_path}
        cb_bundle = load_cypherbench_simplekg(
            ds_name_cb,
            args.input_dir,
            dataset_commit_sha=args.commit_sha,
            schema_json_path=args.schema_json,
            questions_paths=q_paths,
        )
        if not cb_bundle.questions:
            raise SystemExit(
                f"No gold questions for graph {ds_name_cb!r} in --qa-path; "
                "refusing to seal without the parity gate."
            )
        graph = cb_bundle.graph
    else:
        raise ValueError(f"Unsupported benchmark type: {profile.benchmark}")

    # 1. Offline SchemaProfiler + RFC-4180 CSV export.
    schema_profile = profile_normalized_graph(graph)
    schema_hash = compute_schema_hash(schema_profile)
    export_res = export_to_neo4j_csv(graph, csv_dir)

    snapshot_id = _make_snapshot_id(args.graph, schema_hash, args.commit_sha)

    # 2. Build disk-backed float16 multi-field vector store.
    embedder: Embedder
    if args.embedder == "hash_test":
        embedder = DeterministicHashEmbedder(dim=64)
    else:
        embedder = Qwen3Embedder(
            model_id=profiles_cfg.embedding.default_model_id,
            device=args.embed_device,
            dim=profiles_cfg.embedding.default_dim,
        )

    vec_store = DiskBackedFaissVectorStore.build_from_texts(
        vec_dir,
        db_snapshot_id=snapshot_id,
        embedder=embedder,
        domain_ids=[n.domain_id for n in graph.nodes],
        labels_list=[n.labels for n in graph.nodes],
        identity_texts=[n.identity_text for n in graph.nodes],
        context_texts=[n.context_text for n in graph.nodes],
    )

    db_uuid = f"offline-{snapshot_id}"
    if not args.skip_docker:
        with Neo4jContainerManager(
            compose_file=args.compose_file,
            profiles_config=profiles_cfg,
        ) as mgr:
            mgr.run_bulk_import(profile, export_res)
            mgr.start_write_mode(profile, import_dir=csv_dir)
            driver = mgr.wait_for_bolt()
            try:
                mgr.create_constraints_and_indexes(
                    driver,
                    labels=schema_profile.node_labels,
                    domain_id_property=graph.domain_id_property,
                )
                db_uuid = mgr.fetch_db_uuid(driver)
                mappings = mgr.fetch_element_id_mappings(
                    driver, domain_id_property=graph.domain_id_property
                )
                vec_store.bind_neo4j_element_ids(mappings)

                executor = _Neo4jReadAdapter(driver)
                if cb_bundle is not None:
                    if profile.is_test_graph:
                        report = run_cypherbench_blind_test_parity(
                            args.graph, cb_bundle.questions, executor
                        )
                        print(report.to_safe_json())
                        if not report.passed_gate:
                            if report.failed > args.max_parity_failures:
                                return 2
                            print(
                                f"PARITY TOLERANCE: sealing with {report.failed} gold "
                                f"mismatch(es) <= --max-parity-failures "
                                f"{args.max_parity_failures}"
                            )
                    else:
                        dev_report = run_cypherbench_dev_parity(
                            args.graph, cb_bundle.questions, executor
                        )
                        print(
                            json.dumps(
                                {
                                    "graph": dev_report.graph_name,
                                    "total": dev_report.total,
                                    "passed": dev_report.passed,
                                    "failed": dev_report.failed,
                                    "tie_equivalent": dev_report.tie_equivalent,
                                    "failure_breakdown": dev_report.failure_breakdown(),
                                    "passed_gate": dev_report.passed_gate,
                                },
                                indent=2,
                            )
                        )
                        # Dev graph only: show a few concrete failures for diagnosis.
                        for fail in dev_report.failures[:10]:
                            print(f"  [{fail.error_type}] {fail.qid}: {fail.detail[:300]}")
                        # Dev graph: list every failing qid so evaluation slices can exclude
                        # questions whose released answer this graph does not reproduce.
                        (out_dir / "parity_failed_qids.txt").write_text(
                            "".join(f"{f.qid}\n" for f in dev_report.failures),
                            encoding="utf-8",
                        )
                        if not dev_report.passed_gate:
                            if dev_report.failed > args.max_parity_failures:
                                return 2
                            print(
                                f"PARITY TOLERANCE (dev): sealing with {dev_report.failed} gold "
                                f"mismatch(es) <= --max-parity-failures "
                                f"{args.max_parity_failures}; qids in parity_failed_qids.txt"
                            )
                elif stark_bundle is not None and stark_bundle.qa_records:
                    all_qa = [r for recs in stark_bundle.qa_records.values() for r in recs]
                    sanity = run_stark_sanity_gate(
                        args.graph, all_qa, executor, vector_store=vec_store
                    )
                    print(
                        json.dumps(
                            {
                                "graph": sanity.graph_name,
                                "unique_answers": sanity.total_unique_answer_ids,
                                "found_candidates": sanity.found_candidate_answer_ids,
                                "vector_matched": sanity.vector_element_id_matched,
                                "vector_checked": sanity.vector_checked,
                                "fulltext_identity_ok": sanity.fulltext_identity_ok,
                                "fulltext_context_ok": sanity.fulltext_context_ok,
                                "passed_gate": sanity.passed_gate,
                            },
                            indent=2,
                        )
                    )
                    if not sanity.passed_gate:
                        return 2
            finally:
                driver.close()

    vec_store.close()

    # 3. Seal immutable 7-field manifest.json.
    manifest = GraphManifest(
        db_snapshot_id=snapshot_id,
        db_uuid=db_uuid,
        schema_hash=schema_hash,
        embedding_model_id=embedder.model_id,
        embedding_dim=embedder.dim,
        dataset_commit_sha=args.commit_sha,
        schema_profile=schema_profile,
        domain_id_property=graph.domain_id_property,
    )
    seal_manifest(manifest_path, manifest)
    print(f"Sealed volume manifest: {manifest_path} (db_snapshot_id={snapshot_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
