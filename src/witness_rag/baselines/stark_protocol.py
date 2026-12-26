"""STaRK-protocol BM25 / VSS retrieval baselines (published-protocol reproductions).

The STaRK paper's retrieval baselines index one *document* per candidate node, built by the
SKB's `get_doc_info` (stark_qa 1.1.0, `stark_qa/skb/prime.py`):

- BM25 (`stark_qa.models.BM25`): `bm25s` over `get_doc_info(idx)` (name, type, source and
  details; no relations), default `bm25s.tokenize` / `bm25s.BM25()` settings.
- VSS (`stark_qa.models.VSS`): dot product between the query embedding and embeddings of
  `get_doc_info(idx, add_rel=True, compact=True)` (the released ada-002 `doc/` embeddings).
  ada-002 truncates at 8,191 tokens; we embed with Qwen3-Embedding truncated at 8,192 tokens.

Candidates are every PRIME node (`candidate_types` = all node types). The graph's own
fulltext / vector sidecar (identity + 1,500-char context windows, used by the witness agent)
is left untouched: these indexes live in a separate directory.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from witness_rag.baselines.common import BaselineRunResult
from witness_rag.contracts.clauses import DomainId, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.vector.protocol import Embedder

ProtocolMethod = Literal["bm25", "vss", "hybrid_rag"]

GENE_PROTEIN_TEXT_EXPLAIN = {
    "name": "gene name",
    "type_of_gene": "gene types",
    "alias": "other gene names",
    "other_names": "extended other gene names",
    "genomic_pos": "genomic position",
    "generif": "PubMed text",
    "interpro": "protein family and classification information",
    "summary": "protein summary text",
}

BM25_DIRNAME = "bm25"
EMB_FILENAME = "doc_emb.npy"
IDS_FILENAME = "candidate_ids.npy"
META_FILENAME = "meta.json"


def clean_dict(
    dictionary: Mapping[Any, Any], remove_values: Sequence[str] = ("", "nan")
) -> dict[Any, Any]:
    """`stark_qa.tools.process_text.clean_dict`: drop '' / 'nan' values recursively."""
    out: dict[Any, Any] = {}
    for k, v in dictionary.items():
        if isinstance(v, dict):
            out[k] = clean_dict(v, remove_values)
        elif str(v) in remove_values:
            continue
        else:
            out[k] = v
    return out


def compact_text(text: str) -> str:
    """`stark_qa.tools.process_text.compact_text`."""
    text = text.replace("\n", ". ").replace("\r", "")
    text = text.replace("- ", "")
    text = text.replace(": .", ":").replace(":.", ":")
    text = re.sub(r"\s{2,}", " ", text)
    return text.replace(".. ", ". ")


class StarkPrimeDocuments:
    """Port of `PrimeSKB.get_doc_info` / `get_rel_info` over the processed PRIME files."""

    def __init__(
        self,
        node_info: Mapping[int, Mapping[str, Any]],
        node_types: NDArray[np.int64],
        node_type_dict: Mapping[int, str],
        edge_index: NDArray[np.int64],
        edge_types: NDArray[np.int64],
        edge_type_dict: Mapping[int, str],
    ) -> None:
        self.node_info = {int(k): clean_dict(v) for k, v in node_info.items()}
        self.node_types = np.asarray(node_types, dtype=np.int64)
        self.node_type_dict = {int(k): str(v) for k, v in node_type_dict.items()}
        self.edge_type_dict = {int(k): str(v) for k, v in edge_type_dict.items()}
        n = len(self.node_types)
        src = np.asarray(edge_index[0], dtype=np.int64)
        dst = np.asarray(edge_index[1], dtype=np.int64)
        et = np.asarray(edge_types, dtype=np.int64)
        # SKB only symmetrizes a directed edge_index; the released PRIME graph is undirected.
        fwd = np.unique(src * n + dst)
        if not np.array_equal(fwd, np.unique(dst * n + src)):
            raise ValueError("PRIME edge_index is expected to be undirected, as released")
        # sparse_adj_by_type[t][idx].coalesce().indices(): unique neighbors sorted by id.
        order = np.lexsort((dst, src, et))
        self._et, self._src, self._dst = et[order], src[order], dst[order]
        self._n = n

    @classmethod
    def from_processed_dir(cls, processed_dir: Path) -> StarkPrimeDocuments:
        from witness_rag.ingest.stark_loader import safe_load_pickle, safe_load_tensor

        return cls(
            node_info=safe_load_pickle(processed_dir / "node_info.pkl"),
            node_types=safe_load_tensor(processed_dir / "node_types.pt").numpy(),
            node_type_dict=safe_load_pickle(processed_dir / "node_type_dict.pkl"),
            edge_index=safe_load_tensor(processed_dir / "edge_index.pt").numpy(),
            edge_types=safe_load_tensor(processed_dir / "edge_types.pt").numpy(),
            edge_type_dict=safe_load_pickle(processed_dir / "edge_type_dict.pkl"),
        )

    @property
    def candidate_ids(self) -> list[int]:
        """Every node: PRIME's `candidate_types` are all node types (sorted ids)."""
        return list(range(self._n))

    def node_type(self, idx: int) -> str:
        return self.node_type_dict[int(self.node_types[idx])]

    def neighbors(self, idx: int, edge_type_id: int) -> NDArray[np.int64]:
        lo = np.searchsorted(self._et, edge_type_id, side="left")
        hi = np.searchsorted(self._et, edge_type_id, side="right")
        src = self._src[lo:hi]
        a = lo + np.searchsorted(src, idx, side="left")
        b = lo + np.searchsorted(src, idx, side="right")
        out: NDArray[np.int64] = np.unique(self._dst[a:b])
        return out

    def get_rel_info(self, idx: int) -> str:
        doc = ""
        for edge_t_id, edge_t in self.edge_type_dict.items():
            node_ids = self.neighbors(idx, edge_t_id)
            if len(node_ids) == 0:
                continue
            doc += f"\n  {edge_t.replace(' ', '_')}: " + "{"
            types = self.node_types[node_ids]
            # Same iteration as stark_qa: a set (its order depends on insertion for collisions).
            for node_type in set(types.tolist()):
                doc += f"{self.node_type_dict[node_type]}: "
                names = [
                    str(self.node_info[int(i)].get("name")) for i in node_ids[types == node_type]
                ]
                doc += "(" + ", ".join(names) + "),"
            doc += "}"
        return "- relations:" + doc if doc else doc

    def get_doc_info(self, idx: int, *, add_rel: bool = False, compact: bool = False) -> str:
        info = self.node_info[int(idx)]
        node_type = info.get("type")
        doc = f"- name: {info.get('name')}\n- type: {node_type}\n- source: {info.get('source')}\n"
        feature_text = "- details:\n"
        feature_cnt = 0
        for key, value in (info.get("details") or {}).items():
            if str(value) in ("", "nan") or key.startswith("_") or "_id" in key:
                continue
            if node_type == "gene/protein" and key in GENE_PROTEIN_TEXT_EXPLAIN:
                if "interpro" in key:
                    if isinstance(value, dict):
                        value = [value]
                    value = [v["desc"] for v in value]
                if "generif" in key:
                    value = "; ".join([v["text"] for v in value])
                    value = " ".join(value.split(" ")[:50000])
                if "genomic_pos" in key and isinstance(value, list):
                    value = value[0]
                feature_text += f"  - {key} ({GENE_PROTEIN_TEXT_EXPLAIN[key]}): {value}\n"
            else:
                feature_text += f"  - {key}: {value}\n"
            feature_cnt += 1
        if feature_cnt:
            doc += feature_text
        if add_rel:
            doc += self.get_rel_info(idx)
        return compact_text(doc) if compact else doc


def build_protocol_index(
    docs: StarkPrimeDocuments,
    out_dir: Path,
    *,
    embedder: Embedder,
    batch_size: int = 8,
    meta: Mapping[str, Any] | None = None,
) -> None:
    """Write candidate ids, the BM25 index and the VSS document embeddings to `out_dir`."""
    import bm25s

    out_dir.mkdir(parents=True, exist_ok=True)
    ids = docs.candidate_ids
    np.save(out_dir / IDS_FILENAME, np.asarray(ids, dtype=np.int64))

    bm25_corpus = [docs.get_doc_info(i) for i in ids]
    retriever = bm25s.BM25(corpus=bm25_corpus)
    retriever.index(bm25s.tokenize(bm25_corpus))
    retriever.save(str(out_dir / BM25_DIRNAME))
    del bm25_corpus, retriever

    vss_corpus = [docs.get_doc_info(i, add_rel=True, compact=True) for i in ids]
    # Longest documents first keeps padding (and peak memory) per batch small.
    order = sorted(range(len(ids)), key=lambda j: -len(vss_corpus[j]))
    emb = np.zeros((len(ids), embedder.dim), dtype=np.float16)
    for s in range(0, len(order), batch_size):
        rows = order[s : s + batch_size]
        vecs = embedder.encode([vss_corpus[j] for j in rows], batch_size=batch_size)
        emb[rows] = vecs.astype(np.float16)
    np.save(out_dir / EMB_FILENAME, emb)
    (out_dir / META_FILENAME).write_text(
        json.dumps(
            {
                "n_candidates": len(ids),
                "embedding_model_id": embedder.model_id,
                "bm25_doc": "get_doc_info(idx)",
                "vss_doc": "get_doc_info(idx, add_rel=True, compact=True)",
                **dict(meta or {}),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


class StarkProtocolIndex:
    """Loaded BM25 index + document embeddings; read-only and safe to share across threads."""

    def __init__(self, index_dir: Path) -> None:
        import bm25s

        self.index_dir = index_dir
        self.meta = json.loads((index_dir / META_FILENAME).read_text(encoding="utf-8"))
        self.candidate_ids = np.load(index_dir / IDS_FILENAME)
        self.bm25 = bm25s.BM25.load(str(index_dir / BM25_DIRNAME))
        # Stored float16; float32 in memory (~0.5 GB for PRIME) so the scan uses BLAS.
        self.doc_emb = np.load(index_dir / EMB_FILENAME).astype(np.float32)

    def bm25_top(self, query: str, k: int) -> list[tuple[int, float]]:
        import bm25s

        tokens = bm25s.tokenize(query, show_progress=False)
        k = min(k, len(self.candidate_ids))
        results, scores = self.bm25.retrieve(tokens, k=k, show_progress=False, n_threads=1)
        return [
            (int(self.candidate_ids[p]), float(s))
            for p, s in zip(results[0].tolist(), scores[0].tolist(), strict=True)
        ]

    def vss_top(self, query_vec: NDArray[np.float32], k: int) -> list[tuple[int, float]]:
        sims = self.doc_emb @ np.asarray(query_vec, dtype=np.float32)
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.lexsort((top, -sims[top]))]
        return [(int(self.candidate_ids[p]), float(sims[p])) for p in top]


class StarkProtocolRetriever:
    """BM25, VSS or their RRF fusion over the STaRK-protocol documents (no LLM, no graph)."""

    def __init__(
        self,
        *,
        index: StarkProtocolIndex,
        method: ProtocolMethod,
        db_snapshot_id: str,
        embedder: Embedder | None = None,
        vector_store: Any = None,
        top_k: int = 100,
        rrf_k: float = 60.0,
    ) -> None:
        if method != "bm25" and embedder is None:
            raise ValueError(f"{method} needs a query embedder")
        self.index = index
        self.method = method
        self.db_snapshot_id = db_snapshot_id
        self.embedder = embedder
        # Exposed for StarkLLMRerankerBaseline, which hydrates candidate documents by id.
        self.vector_store = vector_store
        self.top_k = top_k
        self.rrf_k = rrf_k

    def run(self, request: QueryRequest, *, top_k: int | None = None) -> BaselineRunResult:
        k = top_k if top_k is not None else self.top_k
        fetch = max(k, 100) if self.method == "hybrid_rag" else k
        ranked: list[int]
        if self.method == "bm25":
            ranked = [i for i, _ in self.index.bm25_top(request.query, k)]
        else:
            assert self.embedder is not None
            qvec = self.embedder.encode([request.query], is_query=True)[0]
            dense = self.index.vss_top(qvec, fetch)
            if self.method == "vss":
                ranked = [i for i, _ in dense]
            else:
                fused: dict[int, float] = {}
                for hits in (self.index.bm25_top(request.query, fetch), dense):
                    for rank, (i, _) in enumerate(hits, start=1):
                        fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
                ranked = [i for i, _ in sorted(fused.items(), key=lambda p: (-p[1], p[0]))][:k]
        return BaselineRunResult(
            baseline_name=self.method,
            query_id=request.query_id,
            db_snapshot_id=self.db_snapshot_id,
            output_mode=request.output_mode,
            completion_status=(
                CompletionStatus.VERIFIED_COMPLETE if ranked else CompletionStatus.EMPTY_VERIFIED
            ),
            ranked_candidates=tuple[DomainId, ...](ranked),
            steps_used=1,
            metadata={"protocol": "stark", "index_dir": str(self.index.index_dir)},
        )
