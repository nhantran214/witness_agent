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
from witness_rag.contracts.graph_evidence import GraphCandidate, GraphLink
from witness_rag.contracts.witness import WitnessEdge, WitnessNode
from witness_rag.infra.container_manager import (
    ManifestVerificationError,
    Neo4jContainerManager,
    load_manifest,
)
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry, escape_cypher_identifier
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
    # True when the result was cut at ReadOnlyNeo4jClient.max_result_rows.
    row_cap_hit: bool = False


# Rows one read query may materialize in this process. A model AST without a LIMIT over a
# multi-million-node graph once streamed enough rows to take 37 GB of RAM (round6 §9); the
# largest legitimate result seen in any run was 122,228 rows.
MAX_RESULT_ROWS = 200_000


def verify_vector_store_manifest(
    vector_store: VectorStore,
    manifest: GraphManifest,
    *,
    embedder: Embedder | None = None,
    allow_gpu_embedder: bool = False,
) -> None:
    """Validate VectorStore + online Embedder strictly match sealed manifest.json (KTD2).

    The online embedder stays on CPU (0 VRAM, KTD2) unless the caller explicitly opts in,
    e.g. on a 48 GB card where vLLM leaves room for the 0.6B embedder.
    """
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
        if (
            isinstance(embedder, Qwen3Embedder)
            and embedder.device != "cpu"
            and not allow_gpu_embedder
        ):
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
        self.max_result_rows = MAX_RESULT_ROWS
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
        allow_gpu_embedder: bool = False,
    ) -> DiskBackedFaissVectorStore:
        """Open disk-backed float16 VectorStore in read-only mode verified against manifest.json."""
        store = DiskBackedFaissVectorStore(
            vector_dir,
            expected_db_snapshot_id=self.manifest.db_snapshot_id,
            nprobe=nprobe,
        )
        try:
            verify_vector_store_manifest(
                store, self.manifest, embedder=embedder, allow_gpu_embedder=allow_gpu_embedder
            )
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
        max_rows: int | None = None,
        retry: bool = True,
    ) -> QueryExecutionResult:
        """Execute a read-only Cypher query strictly gated by all 4 sandbox layers.

        `max_rows` replaces the read cap for fixed internal queries that carry their own LIMIT
        (the mention linker's name index); model ASTs keep `max_result_rows`. `retry=False`
        gives up at the first error: the driver otherwise repeats a query that ran out of
        memory for up to 30 seconds.
        """
        explain_summary = self.sandbox.validate_and_explain(cypher, params, self)
        t0 = time.perf_counter()
        eff_timeout = timeout_s if timeout_s is not None else self.default_timeout_s

        cap = self.max_result_rows if max_rows is None else max_rows

        def _read(
            tx: neo4j.ManagedTransaction | neo4j.Transaction,
        ) -> tuple[list[dict[str, Any]], bool]:
            # Stream record by record and stop at the cap (`.data()` would materialize all).
            out: list[dict[str, Any]] = []
            for record in tx.run(cypher, dict(params or {})):
                if len(out) >= cap:
                    return out, True
                out.append(to_json_safe(record.data()))
            return out, False

        @neo4j.unit_of_work(timeout=eff_timeout)
        def _tx_fn(tx: neo4j.ManagedTransaction) -> tuple[list[dict[str, Any]], bool]:
            return _read(tx)

        try:
            with self._driver.session(
                database=self.database,
                default_access_mode=neo4j.READ_ACCESS,
            ) as session:
                if retry:
                    rows, cap_hit = session.execute_read(_tx_fn)
                else:
                    with session.begin_transaction(timeout=eff_timeout) as tx:
                        rows, cap_hit = _read(tx)
        except Exception as exc:
            raise self.sandbox.classify_runtime_error(exc) from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return QueryExecutionResult(
            rows=rows,
            elapsed_ms=elapsed_ms,
            used_reverse_probe=False,
            executed_cypher=cypher,
            explain_summary=explain_summary,
            row_cap_hit=cap_hit,
        )

    def execute_unrestricted(self, cypher: str, *, timeout_s: float) -> QueryExecutionResult:
        """Run a baseline's query as its paper did: no plan rules, only the engine's read mode.

        The row cap stays, because this process has to hold the rows.
        """
        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        cap_hit = False
        with self._driver.session(
            database=self.database, default_access_mode=neo4j.READ_ACCESS
        ) as session, session.begin_transaction(timeout=timeout_s) as tx:
            for record in tx.run(cypher):
                if cap_hit := len(rows) >= self.max_result_rows:
                    break
                rows.append(to_json_safe(record.data()))
        return QueryExecutionResult(
            rows=rows, elapsed_ms=(time.perf_counter() - t0) * 1000.0, used_reverse_probe=False,
            executed_cypher=cypher, row_cap_hit=cap_hit,
        )

    def execute_compiled(
        self,
        compiled: CompiledQuery,
        *,
        timeout_s: float | None = None,
        max_rows: int | None = None,
    ) -> QueryExecutionResult:
        """Execute a CompiledQuery with automatic 0-LLM server-side reverse probe when needed."""
        res = self.execute_read_safe(
            compiled.cypher, compiled.params, timeout_s=timeout_s, max_rows=max_rows
        )
        if not res.rows and compiled.needs_reverse_probe and compiled.reverse_cypher:
            rev_res = self.execute_read_safe(
                compiled.reverse_cypher, compiled.params, timeout_s=timeout_s, max_rows=max_rows
            )
            return QueryExecutionResult(
                rows=rev_res.rows,
                elapsed_ms=res.elapsed_ms + rev_res.elapsed_ms,
                used_reverse_probe=True,
                executed_cypher=compiled.reverse_cypher,
                explain_summary=rev_res.explain_summary,
                row_cap_hit=rev_res.row_cap_hit,
            )
        return res

    def name_index(self, labels: Sequence[str]) -> list[tuple[str, str, Any, str]]:
        """(name, element_id, domain_id, label) of every named node of `labels` (Round 6
        gazetteer). A fixed internal read query per label, not model input, so it runs on a
        READ session without the operator sandbox (whose row/scan guards target model ASTs)."""
        did = escape_cypher_identifier(self.manifest.domain_id_property)
        out: list[tuple[str, str, Any, str]] = []
        with self._driver.session(
            database=self.database, default_access_mode=neo4j.READ_ACCESS
        ) as session:
            for label in labels:
                cypher = (
                    f"MATCH (n:{escape_cypher_identifier(label)}) WHERE n.name IS NOT NULL "
                    f"RETURN n.name AS name, elementId(n) AS eid, n.{did} AS did"
                )
                for rec in session.run(cypher):
                    out.append((rec["name"], rec["eid"], rec["did"], label))
        return out

    def edges_between(
        self, left: Sequence[str], right: Sequence[str], *, limit: int
    ) -> list[tuple[str, str, str, str]]:
        """(left id, right id, rel type, edge id): one edge per connected pair, any direction.

        A fixed internal read query (round 11 graph evidence), not model input, so it runs on a
        READ session without the operator sandbox. Both ends are bound by id, so a high-degree
        node costs one pair check, not an expansion.
        """
        cypher = (
            "UNWIND $left AS lid MATCH (a) WHERE elementId(a) = lid "
            "UNWIND $right AS rid MATCH (b) WHERE elementId(b) = rid "
            "MATCH (a)-[r]-(b) "
            "WITH lid, rid, r ORDER BY type(r), elementId(r) "
            "WITH lid, rid, head(collect(r)) AS r "
            "RETURN lid, rid, type(r) AS rel_type, elementId(r) AS edge_id "
            "ORDER BY lid, rid LIMIT $limit"
        )
        query = neo4j.Query(cypher, timeout=self.default_timeout_s)
        with self._driver.session(
            database=self.database, default_access_mode=neo4j.READ_ACCESS
        ) as session:
            result = session.run(query, left=list(left), right=list(right), limit=limit)
            return [(r["lid"], r["rid"], r["rel_type"], r["edge_id"]) for r in result]

    def common_neighbours(
        self, mentions: Mapping[str, str], labels: Sequence[str], *, hub_cap: int
    ) -> list[GraphCandidate]:
        """The two nodes of `labels` connected to the most names (at least two), best first.

        `mentions` maps element id -> name. Named nodes with more than `hub_cap` distinct
        neighbours are skipped. A fixed internal read query, like `edges_between`; two rows are
        enough for the caller to see whether the best node is unique.
        """
        did = escape_cypher_identifier(self.manifest.domain_id_property)
        label_expr = "".join(f":{escape_cypher_identifier(lb)}" for lb in labels)
        cypher = (
            "UNWIND $mentions AS x MATCH (m) WHERE elementId(m) = x.id "
            "WITH m, x WHERE COUNT { MATCH (m)--(o) RETURN DISTINCT o } <= $hub_cap "
            f"MATCH (m)-[r]-(y{label_expr}) WHERE y <> m "
            "WITH y, m, x, r ORDER BY type(r), elementId(r) "
            "WITH y, m, x, head(collect(r)) AS r "
            "WITH y, m, x, r ORDER BY elementId(m) "
            "WITH y, count(DISTINCT x.name) AS n, collect({mention: x.name, "
            f"id: elementId(m), did: m.{did}, name: m.name, labels: labels(m), "
            "edge: elementId(r), rel: type(r), src: elementId(startNode(r)), "
            "tgt: elementId(endNode(r))}) AS links WHERE n >= 2 "
            f"RETURN elementId(y) AS id, y.{did} AS did, y.name AS name, labels(y) AS labels, "
            "links ORDER BY n DESC, id LIMIT 2"
        )

        def node(rec: Mapping[str, Any]) -> WitnessNode:
            return WitnessNode(
                domain_id=rec["did"],
                element_id=rec["id"],
                labels=tuple(rec["labels"]),
                projected_props={} if rec["name"] is None else {"name": rec["name"]},
            )

        query = neo4j.Query(cypher, timeout=self.default_timeout_s)
        params: dict[str, Any] = {
            "mentions": [{"id": i, "name": n} for i, n in mentions.items()],
            "hub_cap": hub_cap,
        }
        with self._driver.session(
            database=self.database, default_access_mode=neo4j.READ_ACCESS
        ) as session:
            return [
                GraphCandidate(
                    node=node(rec),
                    links=tuple(
                        GraphLink(
                            mention=ln["mention"],
                            node=node(ln),
                            edge=WitnessEdge(
                                edge_id=ln["edge"], src=ln["src"], tgt=ln["tgt"],
                                rel_type=ln["rel"],
                            ),
                        )
                        for ln in rec["links"]
                    ),
                )
                for rec in session.run(query, params)
            ]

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
