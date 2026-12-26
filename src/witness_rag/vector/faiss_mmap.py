"""Disk-backed float16 multi-field FAISS/memmap VectorStore and element_id sidecar (KTD2, U2).

Never uses heap-loaded IndexScalarQuantizer(QT_fp16) + IO_FLAG_MMAP.
Instead, for large graphs (N >= ivf_threshold), builds:
  - faiss.IndexIVFScalarQuantizer(QT_fp16) backed by OnDiskInvertedLists (mmap read-only)
  - paired np.memmap float16 matrix for O(|C|) candidate scoring (SCORE_SEMANTIC / WitnessRank)
For small graphs (N < ivf_threshold), uses pure chunked np.memmap float16 exact search on disk
with O(chunk_size) heap memory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

from witness_rag.contracts.clauses import DomainId
from witness_rag.vector.protocol import Embedder, VectorChannel, VectorHit

_CHDIR_LOCK = threading.Lock()


def _l2_normalize(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.asarray(arr / safe_norms, dtype=np.float32)


def _encode_domain_id(domain_id: DomainId) -> tuple[str, str]:
    """Encode domain_id with type tag so int and str keys never collide in SQLite."""
    if isinstance(domain_id, bool):
        raise TypeError("bool is not a valid DomainId")
    if isinstance(domain_id, int):
        return ("i", str(domain_id))
    return ("s", domain_id)


def _decode_domain_id(kind: str, raw: str) -> DomainId:
    return int(raw) if kind == "i" else raw


class DeterministicHashEmbedder:
    """Zero-download deterministic L2-normalized embedder for unit/integration tests."""

    def __init__(self, dim: int = 64, model_id: str = "deterministic-hash-test") -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self._dim = dim
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 64,
    ) -> NDArray[np.float32]:
        del is_query, batch_size
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = [tok for tok in text.lower().split() if tok]
            if not tokens:
                out[row_idx, 0] = 1.0
                continue
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self._dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                out[row_idx, bucket] += sign
        return _l2_normalize(out)


class Qwen3Embedder:
    """Lazy-loaded Qwen3-Embedding-0.6B wrapper enforcing CPU online (0 VRAM) per KTD2."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        device: str = "cpu",
        dim: int = 1024,
        max_seq_length: int | None = None,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._dim = dim
        self._max_seq_length = max_seq_length or self.MAX_SEQ_LENGTH
        self._model: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def device(self) -> str:
        return self._device

    # Indexed texts are bounded (identity <= 512 chars, context window <= 1500 chars), so 512
    # tokens loses nothing while the model default (32k) makes batches OOM a 16 GiB GPU.
    # Long-document indexes (STaRK-protocol VSS) pass `max_seq_length` explicitly.
    MAX_SEQ_LENGTH = 512

    def _load(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            kwargs: dict[str, Any] = {}
            if self._device.startswith("cuda"):
                kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
            model = SentenceTransformer(self._model_id, device=self._device, **kwargs)
            model.max_seq_length = self._max_seq_length
            self._model = model
        return self._model

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 64,
    ) -> NDArray[np.float32]:
        model = self._load()
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if is_query:
            kwargs["prompt_name"] = "query"
        try:
            vecs = model.encode(texts, **kwargs)
        except (TypeError, ValueError):
            kwargs.pop("prompt_name", None)
            vecs = model.encode(texts, **kwargs)
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))


class ElementIdSidecar:
    """SQLite disk-backed mapping domain_id <-> (row_idx, element_id, labels) pinned to snapshot."""

    def __init__(self, db_path: Path, *, read_only: bool = True) -> None:
        self.db_path = db_path
        if read_only:
            uri = f"file:{db_path.as_posix()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self._conn = sqlite3.connect(db_path.as_posix(), check_same_thread=False)
        self._conn.execute("PRAGMA query_only = ON" if read_only else "PRAGMA journal_mode = WAL")

    @classmethod
    def create(
        cls,
        db_path: Path,
        *,
        db_snapshot_id: str,
        rows: Iterable[tuple[int, DomainId, str | None, tuple[str, ...]]],
    ) -> ElementIdSidecar:
        """Build a fresh SQLite sidecar mapping row_idx <-> (domain_id, element_id, labels)."""
        if db_path.exists():
            db_path.unlink()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path.as_posix())
        try:
            conn.executescript(
                """
                PRAGMA synchronous = OFF;
                PRAGMA journal_mode = OFF;
                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE nodes (
                    row_idx INTEGER PRIMARY KEY,
                    id_kind TEXT NOT NULL,
                    domain_id_str TEXT NOT NULL,
                    element_id TEXT,
                    labels_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                ("db_snapshot_id", db_snapshot_id),
            )
            batch: list[tuple[int, str, str, str | None, str]] = []
            for row_idx, domain_id, element_id, labels in rows:
                kind, raw = _encode_domain_id(domain_id)
                batch.append((row_idx, kind, raw, element_id, json.dumps(list(labels))))
                if len(batch) >= 10000:
                    conn.executemany(
                        "INSERT INTO nodes VALUES (?, ?, ?, ?, ?)",
                        batch,
                    )
                    batch.clear()
            if batch:
                conn.executemany("INSERT INTO nodes VALUES (?, ?, ?, ?, ?)", batch)
            conn.execute("CREATE UNIQUE INDEX idx_nodes_domain ON nodes (id_kind, domain_id_str)")
            conn.commit()
        finally:
            conn.close()
        return cls(db_path, read_only=True)

    @property
    def db_snapshot_id(self) -> str:
        cur = self._conn.execute("SELECT value FROM meta WHERE key = 'db_snapshot_id'")
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Missing db_snapshot_id in sidecar {self.db_path}")
        return str(row[0])

    def lookup_by_domain_id(
        self, domain_id: DomainId
    ) -> tuple[int, str | None, tuple[str, ...]] | None:
        kind, raw = _encode_domain_id(domain_id)
        cur = self._conn.execute(
            "SELECT row_idx, element_id, labels_json FROM nodes "
            "WHERE id_kind = ? AND domain_id_str = ?",
            (kind, raw),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return (int(row[0]), row[1], tuple(json.loads(row[2])))

    def lookup_by_row_indices(
        self, row_indices: Sequence[int]
    ) -> dict[int, tuple[DomainId, str | None, tuple[str, ...]]]:
        if not row_indices:
            return {}
        unique = list(dict.fromkeys(int(i) for i in row_indices if i >= 0))
        result: dict[int, tuple[DomainId, str | None, tuple[str, ...]]] = {}
        # Chunk below SQLite max variable limit (999).
        for start in range(0, len(unique), 500):
            chunk = unique[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            cur = self._conn.execute(
                f"SELECT row_idx, id_kind, domain_id_str, element_id, labels_json "
                f"FROM nodes WHERE row_idx IN ({placeholders})",
                chunk,
            )
            for row_idx, kind, raw, element_id, labels_json in cur.fetchall():
                result[int(row_idx)] = (
                    _decode_domain_id(str(kind), str(raw)),
                    element_id,
                    tuple(json.loads(labels_json)),
                )
        return result

    def update_element_ids(self, updates: Iterable[tuple[DomainId, str, tuple[str, ...]]]) -> int:
        """Bind live Neo4j element_ids after bulk import into a writable sidecar."""
        self.close()
        conn = sqlite3.connect(self.db_path.as_posix())
        updated = 0
        try:
            batch: list[tuple[str, str, str, str]] = []
            for domain_id, element_id, labels in updates:
                kind, raw = _encode_domain_id(domain_id)
                batch.append((element_id, json.dumps(list(labels)), kind, raw))
                if len(batch) >= 10000:
                    conn.executemany(
                        "UPDATE nodes SET element_id = ?, labels_json = ? "
                        "WHERE id_kind = ? AND domain_id_str = ?",
                        batch,
                    )
                    updated += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(
                    "UPDATE nodes SET element_id = ?, labels_json = ? "
                    "WHERE id_kind = ? AND domain_id_str = ?",
                    batch,
                )
                updated += len(batch)
            conn.commit()
        finally:
            conn.close()
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.execute("PRAGMA query_only = ON")
        return updated

    def close(self) -> None:
        self._conn.close()


class DiskBackedFaissVectorStore:
    """Two-channel (identity + context) disk-backed float16 vector store (KTD2).

    - Uses OnDiskInvertedLists + IndexIVFScalarQuantizer(QT_fp16) when N >= ivf_threshold.
    - Uses exact chunked np.memmap float16 scan when N < ivf_threshold.
    - Always keeps paired float16 np.memmap files for exact O(|C|) candidate scoring.
    """

    META_FILENAME = "meta.json"
    SIDECAR_FILENAME = "element_map.sqlite"

    def __init__(
        self,
        index_dir: Path,
        *,
        expected_db_snapshot_id: str | None = None,
        nprobe: int = 16,
    ) -> None:
        self.index_dir = index_dir.resolve()
        meta_path = self.index_dir / self.META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(f"Vector store metadata not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._db_snapshot_id = str(meta["db_snapshot_id"])
        self._embedding_model_id = str(meta["embedding_model_id"])
        self._embedding_dim = int(meta["embedding_dim"])
        self._num_vectors = int(meta["num_vectors"])
        self._backend_mode = str(meta["backend_mode"])
        self._nprobe = nprobe

        if expected_db_snapshot_id is not None and self._db_snapshot_id != expected_db_snapshot_id:
            raise ValueError(
                f"VectorStore snapshot mismatch: store={self._db_snapshot_id}, "
                f"expected={expected_db_snapshot_id}"
            )

        self._sidecar = ElementIdSidecar(self.index_dir / self.SIDECAR_FILENAME, read_only=True)
        if self._sidecar.db_snapshot_id != self._db_snapshot_id:
            self._sidecar.close()
            raise ValueError(
                "ElementIdSidecar db_snapshot_id does not match vector store meta.json"
            )

        self._memmaps: dict[VectorChannel, np.memmap[Any, Any]] = {}
        self._ivf_indexes: dict[VectorChannel, Any] = {}
        for channel in (VectorChannel.IDENTITY, VectorChannel.CONTEXT):
            mm_path = self.index_dir / f"{channel.value}.f16.mmap"
            if mm_path.exists() and self._num_vectors > 0:
                self._memmaps[channel] = np.memmap(
                    mm_path,
                    dtype=np.float16,
                    mode="r",
                    shape=(self._num_vectors, self._embedding_dim),
                )
            if self._backend_mode == "ivf_sqfp16_ondisk":
                idx_path = self.index_dir / f"{channel.value}.ivf.faiss"
                if idx_path.exists():
                    loaded = self._read_ondisk_faiss(idx_path)
                    loaded.nprobe = min(self._nprobe, int(loaded.nlist))
                    self._ivf_indexes[channel] = loaded

    @classmethod
    def _read_ondisk_faiss(cls, idx_path: Path) -> Any:
        """Open OnDiskInvertedLists index relative to index_dir for full directory portability."""
        with _CHDIR_LOCK:
            prev = os.getcwd()
            os.chdir(idx_path.parent)
            try:
                return faiss.read_index(idx_path.name, faiss.IO_FLAG_READ_ONLY)
            finally:
                os.chdir(prev)

    @classmethod
    def build(
        cls,
        index_dir: Path,
        *,
        db_snapshot_id: str,
        embedding_model_id: str,
        domain_ids: Sequence[DomainId],
        labels_list: Sequence[tuple[str, ...]],
        identity_vectors: NDArray[np.float32],
        context_vectors: NDArray[np.float32],
        element_ids: Sequence[str | None] | None = None,
        ivf_threshold: int = 4096,
        nlist: int | None = None,
        nprobe: int = 16,
    ) -> DiskBackedFaissVectorStore:
        """Build a 2-channel disk-backed float16 vector store and SQLite element_id sidecar."""
        num = len(domain_ids)
        if len(labels_list) != num:
            raise ValueError("labels_list length must match domain_ids length")
        if element_ids is not None and len(element_ids) != num:
            raise ValueError("element_ids length must match domain_ids length")

        id_vecs = _l2_normalize(np.asarray(identity_vectors, dtype=np.float32))
        ctx_vecs = _l2_normalize(np.asarray(context_vectors, dtype=np.float32))
        if id_vecs.shape != ctx_vecs.shape or id_vecs.ndim != 2 or id_vecs.shape[0] != num:
            raise ValueError(
                f"Expected both vector matrices of shape ({num}, dim); "
                f"got {id_vecs.shape} and {ctx_vecs.shape}"
            )
        dim = int(id_vecs.shape[1])

        index_dir = index_dir.resolve()
        index_dir.mkdir(parents=True, exist_ok=True)

        use_ivf = num >= ivf_threshold
        backend_mode = "ivf_sqfp16_ondisk" if use_ivf else "memmap_fp16_exact"

        # 1. Write float16 memmap matrices for both channels (O(1) candidate lookup + exact small).
        for channel, vecs in (
            (VectorChannel.IDENTITY, id_vecs),
            (VectorChannel.CONTEXT, ctx_vecs),
        ):
            mm_path = index_dir / f"{channel.value}.f16.mmap"
            mm = np.memmap(mm_path, dtype=np.float16, mode="w+", shape=(num, dim))
            if num > 0:
                mm[:] = vecs.astype(np.float16)
                mm.flush()
            del mm

            if use_ivf:
                cls._build_ondisk_ivf_channel(
                    index_dir=index_dir,
                    channel_name=channel.value,
                    vectors=vecs,
                    dim=dim,
                    nlist=nlist,
                )

        # 2. Build SQLite element_id sidecar pinned to db_snapshot_id.
        el_ids = element_ids if element_ids is not None else [None] * num
        sidecar = ElementIdSidecar.create(
            index_dir / cls.SIDECAR_FILENAME,
            db_snapshot_id=db_snapshot_id,
            rows=((i, domain_ids[i], el_ids[i], labels_list[i]) for i in range(num)),
        )
        sidecar.close()

        # 3. Write immutable store metadata.
        meta = {
            "db_snapshot_id": db_snapshot_id,
            "embedding_model_id": embedding_model_id,
            "embedding_dim": dim,
            "num_vectors": num,
            "backend_mode": backend_mode,
            "channels": [VectorChannel.IDENTITY.value, VectorChannel.CONTEXT.value],
        }
        (index_dir / cls.META_FILENAME).write_text(
            json.dumps(meta, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return cls(index_dir, expected_db_snapshot_id=db_snapshot_id, nprobe=nprobe)

    @classmethod
    def build_from_texts(
        cls,
        index_dir: Path,
        *,
        db_snapshot_id: str,
        embedder: Embedder,
        domain_ids: Sequence[DomainId],
        labels_list: Sequence[tuple[str, ...]],
        identity_texts: Sequence[str],
        context_texts: Sequence[str],
        element_ids: Sequence[str | None] | None = None,
        batch_size: int = 128,
        ivf_threshold: int = 4096,
    ) -> DiskBackedFaissVectorStore:
        """Encode identity and context texts via Embedder and build disk-backed store."""
        id_vecs = embedder.encode(list(identity_texts), is_query=False, batch_size=batch_size)
        ctx_vecs = embedder.encode(list(context_texts), is_query=False, batch_size=batch_size)
        return cls.build(
            index_dir,
            db_snapshot_id=db_snapshot_id,
            embedding_model_id=embedder.model_id,
            domain_ids=domain_ids,
            labels_list=labels_list,
            identity_vectors=id_vecs,
            context_vectors=ctx_vecs,
            element_ids=element_ids,
            ivf_threshold=ivf_threshold,
        )

    @classmethod
    def _build_ondisk_ivf_channel(
        cls,
        *,
        index_dir: Path,
        channel_name: str,
        vectors: NDArray[np.float32],
        dim: int,
        nlist: int | None = None,
    ) -> None:
        from faiss.contrib.ondisk import merge_ondisk

        num = int(vectors.shape[0])
        chosen_nlist = nlist if nlist is not None else max(8, min(4096, int(math.sqrt(num))))
        # Ensure at least 39 training points per centroid per FAISS recommendation.
        chosen_nlist = max(4, min(chosen_nlist, max(4, num // 39)))

        quantizer = faiss.IndexFlatIP(dim)
        ivf = faiss.IndexIVFScalarQuantizer(
            quantizer,
            dim,
            chosen_nlist,
            faiss.ScalarQuantizer.QT_fp16,
            faiss.METRIC_INNER_PRODUCT,
        )
        train_size = min(num, max(chosen_nlist * 64, 4096))
        if train_size < num:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(num, size=train_size, replace=False)
            ivf.train(np.ascontiguousarray(vectors[sample_idx], dtype=np.float32))
        else:
            ivf.train(np.ascontiguousarray(vectors, dtype=np.float32))

        trained_name = f"{channel_name}.trained.tmp.faiss"
        shard_name = f"{channel_name}.shard.tmp.faiss"
        ivfdata_name = f"{channel_name}.ivfdata"
        final_name = f"{channel_name}.ivf.faiss"

        with _CHDIR_LOCK:
            prev = os.getcwd()
            os.chdir(index_dir)
            try:
                faiss.write_index(ivf, trained_name)
                ivf.add_with_ids(
                    np.ascontiguousarray(vectors, dtype=np.float32),
                    np.arange(num, dtype=np.int64),
                )
                faiss.write_index(ivf, shard_name)
                del ivf

                trained = faiss.read_index(trained_name)
                merge_ondisk(trained, [shard_name], ivfdata_name)
                faiss.write_index(trained, final_name)
                del trained
            finally:
                for tmp in (trained_name, shard_name):
                    tmp_path = index_dir / tmp
                    if tmp_path.exists():
                        tmp_path.unlink()
                os.chdir(prev)

    @property
    def db_snapshot_id(self) -> str:
        return self._db_snapshot_id

    @property
    def embedding_model_id(self) -> str:
        return self._embedding_model_id

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def backend_mode(self) -> str:
        return self._backend_mode

    @property
    def num_vectors(self) -> int:
        return self._num_vectors

    def lookup_element(self, domain_id: DomainId) -> tuple[str | None, tuple[str, ...]] | None:
        found = self._sidecar.lookup_by_domain_id(domain_id)
        if found is None:
            return None
        _, element_id, labels = found
        return (element_id, labels)

    def bind_neo4j_element_ids(
        self, updates: Iterable[tuple[DomainId, str, tuple[str, ...]]]
    ) -> int:
        """Bind Neo4j elementId values into the sidecar during U2 write-phase finalization."""
        return self._sidecar.update_element_ids(updates)

    def _search_single_channel_raw(
        self,
        qvec: NDArray[np.float32],
        channel: VectorChannel,
        fetch_k: int,
    ) -> list[tuple[int, float]]:
        if self._num_vectors == 0 or fetch_k <= 0:
            return []
        k = min(fetch_k, self._num_vectors)
        if channel in self._ivf_indexes:
            idx = self._ivf_indexes[channel]
            scores, row_ids = idx.search(qvec.reshape(1, -1), k)
            out: list[tuple[int, float]] = []
            for row_id, score in zip(row_ids[0].tolist(), scores[0].tolist(), strict=True):
                if row_id >= 0:
                    out.append((int(row_id), float(score)))
            return out

        # Chunked exact float16 memmap scan: O(chunk_size) heap memory.
        mm = self._memmaps[channel]
        chunk_size = 16384
        best_scores = np.empty((0,), dtype=np.float32)
        best_ids = np.empty((0,), dtype=np.int64)
        for start in range(0, self._num_vectors, chunk_size):
            end = min(start + chunk_size, self._num_vectors)
            block = np.asarray(mm[start:end], dtype=np.float32)
            sims = block @ qvec
            local_k = min(k, sims.shape[0])
            if local_k < sims.shape[0]:
                part = np.argpartition(sims, -local_k)[-local_k:]
                cand_scores = sims[part]
                cand_ids = (part + start).astype(np.int64)
            else:
                cand_scores = sims
                cand_ids = np.arange(start, end, dtype=np.int64)

            if best_scores.size == 0:
                best_scores = cand_scores
                best_ids = cand_ids
            else:
                merged_scores = np.concatenate([best_scores, cand_scores])
                merged_ids = np.concatenate([best_ids, cand_ids])
                if merged_scores.size > k:
                    top_idx = np.argpartition(merged_scores, -k)[-k:]
                    best_scores = merged_scores[top_idx]
                    best_ids = merged_ids[top_idx]
                else:
                    best_scores = merged_scores
                    best_ids = merged_ids

        order = np.argsort(-best_scores)
        return [(int(best_ids[i]), float(best_scores[i])) for i in order.tolist()]

    def _filter_and_hydrate(
        self,
        raw_pairs: list[tuple[int, float]],
        *,
        channel: VectorChannel,
        top_k: int,
        allowed_labels: set[str] | None,
        allowed_domain_ids: set[DomainId] | None,
    ) -> list[VectorHit]:
        meta_map = self._sidecar.lookup_by_row_indices([r for r, _ in raw_pairs])
        hits: list[VectorHit] = []
        for row_idx, score in raw_pairs:
            entry = meta_map.get(row_idx)
            if entry is None:
                continue
            domain_id, element_id, labels = entry
            if allowed_domain_ids is not None and domain_id not in allowed_domain_ids:
                continue
            if allowed_labels is not None and not any(lbl in allowed_labels for lbl in labels):
                continue
            hits.append(
                VectorHit(
                    domain_id=domain_id,
                    element_id=element_id,
                    labels=labels,
                    score=score,
                    channel=channel,
                    rank=len(hits) + 1,
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def search(
        self,
        query_vector: NDArray[np.float32],
        *,
        channel: VectorChannel = VectorChannel.BOTH,
        top_k: int = 25,
        allowed_labels: set[str] | None = None,
        allowed_domain_ids: set[DomainId] | None = None,
        identity_weight: float = 0.6,
        context_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> list[VectorHit]:
        qvec = _l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(-1))
        if qvec.shape[0] != self._embedding_dim:
            raise ValueError(f"Query vector dim {qvec.shape[0]} != store dim {self._embedding_dim}")
        if self._num_vectors == 0 or top_k <= 0:
            return []

        oversample = 5 if (allowed_labels or allowed_domain_ids) else 1
        fetch_k = min(self._num_vectors, max(top_k * oversample, top_k + 32))

        if channel in (VectorChannel.IDENTITY, VectorChannel.CONTEXT):
            raw = self._search_single_channel_raw(qvec, channel, fetch_k)
            return self._filter_and_hydrate(
                raw,
                channel=channel,
                top_k=top_k,
                allowed_labels=allowed_labels,
                allowed_domain_ids=allowed_domain_ids,
            )

        # Field-Aware Reciprocal Rank Fusion over identity + context channels (KTD2).
        id_raw = self._search_single_channel_raw(qvec, VectorChannel.IDENTITY, fetch_k)
        ctx_raw = self._search_single_channel_raw(qvec, VectorChannel.CONTEXT, fetch_k)

        rrf_scores: dict[int, float] = {}
        for rank_idx, (row_idx, _) in enumerate(id_raw, start=1):
            rrf_scores[row_idx] = rrf_scores.get(row_idx, 0.0) + identity_weight / (
                rrf_k + rank_idx
            )
        for rank_idx, (row_idx, _) in enumerate(ctx_raw, start=1):
            rrf_scores[row_idx] = rrf_scores.get(row_idx, 0.0) + context_weight / (rrf_k + rank_idx)

        fused = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return self._filter_and_hydrate(
            fused,
            channel=VectorChannel.BOTH,
            top_k=top_k,
            allowed_labels=allowed_labels,
            allowed_domain_ids=allowed_domain_ids,
        )

    def score_candidates(
        self,
        query_vector: NDArray[np.float32],
        domain_ids: list[DomainId],
        *,
        channel: VectorChannel = VectorChannel.BOTH,
        identity_weight: float = 0.6,
        context_weight: float = 0.4,
    ) -> dict[DomainId, float]:
        """Exact O(|domain_ids|) candidate scoring via disk-backed float16 memmap."""
        qvec = _l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(-1))
        if qvec.shape[0] != self._embedding_dim:
            raise ValueError(f"Query vector dim {qvec.shape[0]} != store dim {self._embedding_dim}")
        scores: dict[DomainId, float] = {}
        row_pairs: list[tuple[DomainId, int]] = []
        for did in domain_ids:
            found = self._sidecar.lookup_by_domain_id(did)
            if found is not None:
                row_pairs.append((did, found[0]))
        if not row_pairs:
            return scores

        row_indices = [r for _, r in row_pairs]
        if channel == VectorChannel.IDENTITY:
            mat = np.asarray(self._memmaps[VectorChannel.IDENTITY][row_indices], dtype=np.float32)
            vals = (mat @ qvec).tolist()
        elif channel == VectorChannel.CONTEXT:
            mat = np.asarray(self._memmaps[VectorChannel.CONTEXT][row_indices], dtype=np.float32)
            vals = (mat @ qvec).tolist()
        else:
            w_sum = identity_weight + context_weight
            iw = identity_weight / w_sum if w_sum > 0 else 0.5
            cw = context_weight / w_sum if w_sum > 0 else 0.5
            id_mat = np.asarray(
                self._memmaps[VectorChannel.IDENTITY][row_indices], dtype=np.float32
            )
            ctx_mat = np.asarray(
                self._memmaps[VectorChannel.CONTEXT][row_indices], dtype=np.float32
            )
            vals = (iw * (id_mat @ qvec) + cw * (ctx_mat @ qvec)).tolist()

        for (did, _), val in zip(row_pairs, vals, strict=True):
            scores[did] = float(val)
        return scores

    def close(self) -> None:
        self._sidecar.close()
        self._memmaps.clear()
        self._ivf_indexes.clear()
