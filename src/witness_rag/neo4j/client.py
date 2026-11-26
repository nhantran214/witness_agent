"""Read-only Neo4j Bolt adapter enforcing manifest parity, 4-layer sandbox, and CPU vectors."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import neo4j

from witness_rag.compiler.ast_compiler import AstCypherCompiler, CompiledQuery
from witness_rag.compiler.sandbox import (
    CypherSandbox,
    ExplainSummary,
    parse_neo4j_plan,
)
from witness_rag.contracts.clauses import GraphManifest
from witness_rag.infra.container_manager import (
    ManifestVerificationError,
    Neo4jContainerManager,
    load_manifest,
)
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.vector.faiss_mmap import DiskBackedFaissVectorStore, Qwen3Embedder
from witness_rag.vector.protocol import Embedder, VectorStore


@dataclass(frozen=True)
class QueryExecutionResult:
    """Structured result returned by ReadOnlyNeo4jClient after 4-layer sandbox execution."""

    rows: list[dict[str, Any]]
    elapsed_ms: float
    used_reverse_probe: bool = False
    executed_cypher: str = ""
    explain_summary: ExplainSummary | None = None


def verify_vector_store_manifest(
    vector_store: VectorStore,
    manifest: GraphManifest,
    *,
    embedder: Embedder | None = None,
) -> None:
    """Validate VectorStore + online Embedder strictly match sealed manifest.json (KTD2)."""
    if vector_store.db_snapshot_id != manifest.db_snapshot_id:
        raise ManifestVerificationError(
            f"VectorStore db_snapshot_id '{vector_store.db_snapshot_id}' "
            f"!= manifest '{manifest.db_snapshot_id}'"
        )
    if vector_store.embedding_model_id != manifest.embedding_model_id:
        raise ManifestVerificationError(
            f"VectorStore embedding_model_id '{vector_store.embedding_model_id}' "
            f"!= manifest '{manifest.embedding_model_id}'"
        )
    if vector_store.embedding_dim != manifest.embedding_dim:
        raise ManifestVerificationError(
            f"VectorStore embedding_dim {vector_store.embedding_dim} "
            f"!= manifest {manifest.embedding_dim}"
        )
    if embedder is not None:
        if embedder.model_id != manifest.embedding_model_id:
            raise ManifestVerificationError(
                f"Embedder model_id '{embedder.model_id}' "
                f"!= manifest '{manifest.embedding_model_id}'"
            )
        if embedder.dim != manifest.embedding_dim:
            raise ManifestVerificationError(
                f"Embedder dim {embedder.dim} != manifest {manifest.embedding_dim}"
            )
        if isinstance(embedder, Qwen3Embedder) and embedder.device != "cpu":
            raise ValueError(
                "Online Qwen3Embedder MUST run on CPU (0 VRAM per KTD2); "
                f"got device='{embedder.device}'."
            )


def to_json_safe(value: Any) -> Any:
    """Convert driver values (neo4j.time.*, nested lists/maps) to plain JSON-safe Python.

    Temporal values become ISO-8601 strings, the same representation CypherBench uses in
    `answer_json`, so EX comparisons are unaffected.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Mapping):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_json_safe(v) for v in value]
    iso = getattr(value, "iso_format", None)
    if callable(iso):
        return iso()
    return str(value)


class ReadOnlyNeo4jClient:
    """Read-only Bolt client locked to RoutingControl.READ, manifest parity, and 4-layer guard."""

    def __init__(
        self,
        driver: neo4j.Driver,
        manifest: GraphManifest,
        *,
        database: str = "neo4j",
        sandbox: CypherSandbox | None = None,
        default_timeout_s: float = 15.0,
        verify_live_manifest: bool = True,
    ) -> None:
        self._driver = driver
        self.manifest = manifest
        self.database = database
        self.sandbox = sandbox or CypherSandbox()
        self.default_timeout_s = default_timeout_s
        self.registry = SchemaSymbolRegistry.from_manifest(manifest)
        self.compiler = AstCypherCompiler(self.registry)

        if verify_live_manifest:
            Neo4jContainerManager.verify_manifest_live(self._driver, self.manifest)

    @classmethod
    def connect(
        cls,
        *,
        bolt_uri: str,
        auth: tuple[str, str],
        manifest_path: Path,
        database: str = "neo4j",
        sandbox: CypherSandbox | None = None,
        default_timeout_s: float = 15.0,
        verify_live_manifest: bool = True,
    ) -> ReadOnlyNeo4jClient:
        manifest = load_manifest(manifest_path)
        driver = neo4j.GraphDatabase.driver(bolt_uri, auth=auth)
        driver.verify_connectivity()
        return cls(
            driver,
            manifest,
            database=database,
            sandbox=sandbox,
            default_timeout_s=default_timeout_s,
            verify_live_manifest=verify_live_manifest,
        )

    def open_vector_store(
        self,
        vector_dir: Path,
        *,
        embedder: Embedder | None = None,
        nprobe: int = 16,
    ) -> DiskBackedFaissVectorStore:
        """Open disk-backed float16 VectorStore in read-only mode verified against manifest.json."""
        store = DiskBackedFaissVectorStore(
            vector_dir,
            expected_db_snapshot_id=self.manifest.db_snapshot_id,
            nprobe=nprobe,
        )
        try:
            verify_vector_store_manifest(store, self.manifest, embedder=embedder)
        except Exception:
            store.close()
            raise
        return store

    def explain(self, cypher: str, params: Mapping[str, Any] | None = None) -> ExplainSummary:
        """Run EXPLAIN on Neo4j in READ routing mode and return normalized ExplainSummary."""
        explain_query = (
            cypher if cypher.lstrip().upper().startswith("EXPLAIN ") else f"EXPLAIN {cypher}"
        )
        try:
            _, summary, _ = self._driver.execute_query(
                explain_query,
                parameters_=dict(params or {}),
                database_=self.database,
                routing_=neo4j.RoutingControl.READ,
            )
        except Exception as exc:
            raise self.sandbox.classify_runtime_error(exc) from exc

        gql_statuses = tuple(
            str(getattr(obj, "gql_status", ""))
            for obj in (getattr(summary, "gql_status_objects", None) or ())
            if getattr(obj, "gql_status", None)
        )
        notif_codes = tuple(
            str(n.get("code", ""))
            for n in (getattr(summary, "notifications", None) or ())
            if isinstance(n, Mapping) and n.get("code")
        )
        return ExplainSummary(
            query_type=str(getattr(summary, "query_type", "")),
            plan=parse_neo4j_plan(getattr(summary, "plan", None)),
            gql_statuses=gql_statuses,
            notification_codes=notif_codes,
        )

    def execute_read_safe(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> QueryExecutionResult:
        """Execute a read-only Cypher query strictly gated by all 4 sandbox layers."""
        explain_summary = self.sandbox.validate_and_explain(cypher, params, self)
        t0 = time.perf_counter()
        eff_timeout = timeout_s if timeout_s is not None else self.default_timeout_s

        @neo4j.unit_of_work(timeout=eff_timeout)
        def _tx_fn(tx: neo4j.ManagedTransaction) -> list[dict[str, Any]]:
            return [to_json_safe(r) for r in tx.run(cypher, dict(params or {})).data()]

        try:
            with self._driver.session(
                database=self.database,
                default_access_mode=neo4j.READ_ACCESS,
            ) as session:
                rows = session.execute_read(_tx_fn)
        except Exception as exc:
            raise self.sandbox.classify_runtime_error(exc) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return QueryExecutionResult(
            rows=rows,
            elapsed_ms=elapsed_ms,
            used_reverse_probe=False,
            executed_cypher=cypher,
            explain_summary=explain_summary,
        )

    def execute_compiled(
        self,
        compiled: CompiledQuery,
        *,
        timeout_s: float | None = None,
    ) -> QueryExecutionResult:
        """Execute a CompiledQuery with automatic 0-LLM server-side reverse probe when needed."""
        res = self.execute_read_safe(compiled.cypher, compiled.params, timeout_s=timeout_s)
        if not res.rows and compiled.needs_reverse_probe and compiled.reverse_cypher:
            rev_res = self.execute_read_safe(
                compiled.reverse_cypher, compiled.params, timeout_s=timeout_s
            )
            return QueryExecutionResult(
                rows=rev_res.rows,
                elapsed_ms=res.elapsed_ms + rev_res.elapsed_ms,
                used_reverse_probe=True,
                executed_cypher=compiled.reverse_cypher,
                explain_summary=rev_res.explain_summary,
            )
        return res

    def hydrate_nodes_by_element_ids(
        self,
        element_ids: Sequence[str],
        *,
        fields: Sequence[str] | None = None,
        timeout_s: float | None = None,
    ) -> QueryExecutionResult:
        """Hydrate nodes from VectorStore element_ids via NodeByElementIdSeek (KTD2)."""
        if not element_ids:
            return QueryExecutionResult(rows=[], elapsed_ms=0.0)
        compiled = self.compiler.compile_node_hydrate_by_element_ids(element_ids, fields=fields)
        return self.execute_compiled(compiled, timeout_s=timeout_s)

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> ReadOnlyNeo4jClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
