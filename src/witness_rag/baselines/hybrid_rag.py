"""Pure BM25 + dense vector Field-Aware RRF baseline without graph traversal (R13, U7)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.compiler.ast_compiler import AstCypherCompiler
from witness_rag.contracts.clauses import DomainId, OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import GraphQueryClient
from witness_rag.operators.observation import (
    count_tokens,
    sanitize_node_properties,
    wrap_untrusted_graph_data,
)
from witness_rag.vector.protocol import Embedder, VectorChannel, VectorHit, VectorStore

_DEFAULT_EMBEDDING_BACKEND_TAG = "Qwen/Qwen3-Embedding-0.6B"
# Retrieval channels fused by RRF; a single channel gives the plain BM25 / VSS baselines.
ALL_CHANNELS = ("bm25_identity", "bm25_context", "dense_identity", "dense_context")


def _extract_display_name(props: Mapping[str, Any], domain_id: DomainId) -> str:
    for key in ("name", "title", "canonical_name", "label", "identity_text"):
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:200]
    return str(domain_id)


class HybridRAGBaseline:
    """Zero-traversal BM25 + dense vector Field-Aware RRF baseline sharing core infra (R13)."""

    def __init__(
        self,
        *,
        client: GraphQueryClient,
        schema_registry: SchemaSymbolRegistry,
        db_snapshot_id: str,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        compiler: AstCypherCompiler | None = None,
        embedding_backend_tag: str = _DEFAULT_EMBEDDING_BACKEND_TAG,
        top_k: int = 25,
        rrf_k: float = 60.0,
        identity_weight: float = 0.6,
        context_weight: float = 0.4,
        baseline_name: str = "hybrid_rag",
        channels: tuple[str, ...] = ALL_CHANNELS,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if rrf_k <= 0.0:
            raise ValueError(f"rrf_k must be > 0, got {rrf_k}")
        self.client = client
        self.schema_registry = schema_registry
        self.db_snapshot_id = db_snapshot_id
        self.vector_store = vector_store
        self.embedder = embedder
        self.compiler = compiler or AstCypherCompiler(schema_registry)
        self.embedding_backend_tag = embedding_backend_tag
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.identity_weight = identity_weight
        self.context_weight = context_weight
        self.baseline_name = baseline_name
        unknown = set(channels) - set(ALL_CHANNELS)
        if not channels or unknown:
            raise ValueError(f"channels must be a non-empty subset of {ALL_CHANNELS}")
        self.channels = tuple(channels)

    def run(
        self,
        request: QueryRequest,
        *,
        allowed_labels: Sequence[str] | None = None,
        top_k: int | None = None,
    ) -> BaselineRunResult:
        """Execute Field-Aware RRF across BM25 and dense vector channels (0 graph hops)."""
        eff_k = top_k if top_k is not None else self.top_k
        fetch_k = max(eff_k * 2, eff_k + 10)
        norm_labels = (
            tuple(self.schema_registry.resolve_label(lbl) for lbl in allowed_labels)
            if allowed_labels
            else None
        )

        db_calls = 0
        db_latency_ms = 0.0
        vector_latency_ms = 0.0
        embedding_tokens = 0
        channels_used: list[str] = []

        candidates_meta: dict[str, dict[str, Any]] = {}
        channel_ranks: dict[str, dict[str, int]] = {}

        def _register(
            *,
            channel: str,
            rank: int,
            element_id: str | None,
            domain_id: DomainId,
            labels: Sequence[str],
            props: Mapping[str, Any] | None = None,
        ) -> None:
            key = element_id or f"did:{domain_id}"
            meta = candidates_meta.setdefault(
                key,
                {
                    "element_id": element_id,
                    "domain_id": domain_id,
                    "labels": tuple(str(lbl) for lbl in labels),
                    "props": dict(props) if props else None,
                },
            )
            if element_id and not meta["element_id"]:
                meta["element_id"] = element_id
            if labels and not meta["labels"]:
                meta["labels"] = tuple(str(lbl) for lbl in labels)
            if props and meta["props"] is None:
                meta["props"] = dict(props)
            channel_ranks.setdefault(key, {})[channel] = rank

        # 1. BM25 fulltext channels (ft_identity + ft_context) via shared AstCypherCompiler.
        bm25_channels: tuple[Literal["identity", "context"], ...] = ("identity", "context")
        for ch in bm25_channels:
            if f"bm25_{ch}" not in self.channels:
                continue
            compiled = self.compiler.compile_fulltext_search(
                request.query,
                channel=ch,
                labels=norm_labels,
                limit=fetch_k,
            )
            qres = self.client.execute_compiled(compiled)
            db_calls += 1
            db_latency_ms += qres.elapsed_ms
            ch_name = f"bm25_{ch}"
            channels_used.append(ch_name)
            for rank_i, row in enumerate(qres.rows, start=1):
                _register(
                    channel=ch_name,
                    rank=rank_i,
                    element_id=str(row["element_id"]) if row.get("element_id") else None,
                    domain_id=row["domain_id"],
                    labels=row.get("labels", ()),
                    props=row.get("props") if isinstance(row.get("props"), Mapping) else None,
                )

        # 2. Dense vector channels (identity + context) via shared VectorStore & Embedder.
        dense_wanted = any(c.startswith("dense_") for c in self.channels)
        if dense_wanted and self.vector_store is not None and self.embedder is not None:
            t0 = time.perf_counter()
            embedding_tokens = count_tokens(request.query)
            qvec = self.embedder.encode([request.query], is_query=True)[0]
            allowed_lbl_set = set(norm_labels) if norm_labels else None
            for ch_name, vch in (
                ("dense_identity", VectorChannel.IDENTITY),
                ("dense_context", VectorChannel.CONTEXT),
            ):
                if ch_name not in self.channels:
                    continue
                hits: list[VectorHit] = self.vector_store.search(
                    qvec,
                    channel=vch,
                    top_k=fetch_k,
                    allowed_labels=allowed_lbl_set,
                )
                channels_used.append(ch_name)
                for rank_i, hit in enumerate(hits, start=1):
                    eid = hit.element_id
                    if eid is None:
                        looked = self.vector_store.lookup_element(hit.domain_id)
                        if looked is not None:
                            eid = looked[0]
                    _register(
                        channel=ch_name,
                        rank=rank_i,
                        element_id=eid,
                        domain_id=hit.domain_id,
                        labels=hit.labels,
                    )
            vector_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # 3. Field-Aware RRF fusion across all active channels.
        channel_weights: dict[str, float] = {
            "bm25_identity": self.identity_weight,
            "bm25_context": self.context_weight,
            "dense_identity": self.identity_weight,
            "dense_context": self.context_weight,
        }
        scored: list[tuple[float, str]] = []
        for key in candidates_meta:
            ranks = channel_ranks.get(key, {})
            rrf_score = sum(
                channel_weights.get(ch, 0.5) / (self.rrf_k + float(r)) for ch, r in ranks.items()
            )
            scored.append((round(rrf_score, 6), key))

        scored.sort(key=lambda pair: (-pair[0], str(candidates_meta[pair[1]]["domain_id"])))
        top_scored = scored[:eff_k]

        # 4. Hydrate top candidates and format prompt-injection-safe previews.
        hydrate_eids = [
            str(candidates_meta[k]["element_id"])
            for _, k in top_scored
            if candidates_meta[k]["element_id"] and candidates_meta[k]["props"] is None
        ]
        hydrated_by_eid: dict[str, dict[str, Any]] = {}
        if hydrate_eids:
            hres = self.client.hydrate_nodes_by_element_ids(hydrate_eids)
            db_calls += 1
            db_latency_ms += hres.elapsed_ms
            for row in hres.rows:
                eid = str(row.get("element_id", ""))
                if eid:
                    hydrated_by_eid[eid] = dict(row)

        ranked_ids: list[DomainId] = []
        exact_rows: list[dict[str, Any]] = []
        previews: list[str] = []
        seen_dids: set[DomainId] = set()

        for score_val, key in top_scored:
            meta = candidates_meta[key]
            did: DomainId = meta["domain_id"]
            if did in seen_dids:
                continue
            seen_dids.add(did)
            ranked_ids.append(did)

            eid = str(meta["element_id"] or "")
            raw_props = dict(meta["props"]) if meta["props"] else {}
            if eid in hydrated_by_eid and isinstance(hydrated_by_eid[eid].get("props"), Mapping):
                raw_props = dict(hydrated_by_eid[eid]["props"])
            clean_props = sanitize_node_properties(raw_props, max_list_len=128)
            disp = _extract_display_name(clean_props, did)
            previews.append(
                f"id={did} score={score_val:.4f} name={wrap_untrusted_graph_data(disp)}"
            )
            if request.output_mode == OutputMode.EXACT_TABLE:
                exact_rows.append({"domain_id": did, "name": disp, "score": score_val})

        status = (
            CompletionStatus.VERIFIED_COMPLETE
            if ranked_ids
            else CompletionStatus.EMPTY_VERIFIED
        )

        return BaselineRunResult(
            baseline_name=self.baseline_name,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=status,
            ranked_candidates=tuple(ranked_ids),
            exact_rows=tuple(exact_rows),
            generated_cypher=None,
            witness_artifact=None,
            prompt_tokens=0,
            completion_tokens=0,
            thinking_tokens=0,
            embedding_tokens=embedding_tokens,
            db_calls=db_calls,
            steps_used=1,
            n_trajectories=1,
            llm_latency_ms=0.0,
            db_latency_ms=round(db_latency_ms, 3),
            metadata={
                "embedding_backend_tag": self.embedding_backend_tag,
                "channels_used": channels_used,
                "vector_latency_ms": vector_latency_ms,
                "context_previews": previews[:15],
                "graph_traversal_hops": 0,
            },
        )
