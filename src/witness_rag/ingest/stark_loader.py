"""Direct Python 3.13 STaRK loader (zero stark-qa dependency, hardened deserialization) (KTD3).

- Loads .pt tensors strictly via torch.load(..., weights_only=True).
- Loads .pkl metadata via RestrictedUnpickler + optional SHA-256 verification.
- Keys every node by immutable `node_idx` (prevents STaRK-PRIME duplicate `id` issue #28).
- Keeps full Amazon review/description text in a zlib-compressed SQLite sidecar for INSPECT_NODES
  while indexing a single bounded window per node in `context_channel` (1:1 row parity).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import pickle
import sqlite3
import zipfile
import zlib
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from witness_rag.ingest.csv_exporter import (
    NormalizedEdge,
    NormalizedGraph,
    NormalizedNode,
    PropertyType,
    SymbolBijection,
    infer_property_type,
)

StarkDatasetName = Literal["prime", "amazon", "mag"]

DEFAULT_CANDIDATE_RAW_TYPES: dict[StarkDatasetName, frozenset[str]] = {
    "amazon": frozenset({"product"}),
    "mag": frozenset({"paper"}),
    "prime": frozenset(
        {
            "disease",
            "drug",
            "gene/protein",
            "effect/phenotype",
            "anatomy",
            "biological_process",
            "molecular_function",
            "cellular_component",
            "pathway",
            "exposure",
        }
    ),
}

_SAFE_PICKLE_GLOBALS: dict[tuple[str, str], Any] = {
    ("builtins", "dict"): dict,
    ("builtins", "list"): list,
    ("builtins", "tuple"): tuple,
    ("builtins", "set"): set,
    ("builtins", "frozenset"): frozenset,
    ("builtins", "str"): str,
    ("builtins", "int"): int,
    ("builtins", "float"): float,
    ("builtins", "bool"): bool,
    ("builtins", "bytes"): bytes,
    ("builtins", "bytearray"): bytearray,
    ("builtins", "slice"): slice,
    ("builtins", "complex"): complex,
    ("collections", "OrderedDict"): OrderedDict,
    ("collections", "defaultdict"): defaultdict,
    ("numpy", "dtype"): np.dtype,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
    ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
}


class UnsafePickleError(RuntimeError):
    """Raised when a pickle payload attempts to resolve an unapproved global callable."""


class RestrictedUnpickler(pickle.Unpickler):
    """Hardened unpickler restricting deserialization to passive data containers (KTD3)."""

    def find_class(self, module: str, name: str) -> Any:
        key = (module, name)
        if key in _SAFE_PICKLE_GLOBALS:
            return _SAFE_PICKLE_GLOBALS[key]
        raise UnsafePickleError(f"Blocked unapproved pickle global: {module}.{name}")


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def safe_load_pickle(path: Path, *, expected_sha256: str | None = None) -> Any:
    """Verify optional SHA-256 digest and deserialize pickle via RestrictedUnpickler."""
    if expected_sha256 is not None:
        actual = compute_file_sha256(path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: expected={expected_sha256}, actual={actual}"
            )
    raw = path.read_bytes()
    return RestrictedUnpickler(io.BytesIO(raw)).load()


def safe_load_tensor(path: Path) -> torch.Tensor:
    """Load a PyTorch tensor file strictly with weights_only=True (KTD3)."""
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor in {path}, got {type(loaded).__name__}")
    return loaded


class ReviewSidecarStore:
    """Zlib-compressed SQLite sidecar holding full node text/reviews keyed by node_idx (KTD2)."""

    def __init__(self, db_path: Path, *, read_only: bool = True) -> None:
        self.db_path = db_path
        if read_only:
            uri = f"file:{db_path.as_posix()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.execute("PRAGMA query_only = ON")
        else:
            self._conn = sqlite3.connect(db_path.as_posix(), check_same_thread=False)

    @classmethod
    def create(
        cls,
        db_path: Path,
        entries: Iterable[tuple[int, str]],
        *,
        compression_level: int = 6,
    ) -> ReviewSidecarStore:
        if db_path.exists():
            db_path.unlink()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path.as_posix())
        try:
            conn.executescript(
                """
                PRAGMA synchronous = OFF;
                PRAGMA journal_mode = OFF;
                CREATE TABLE full_texts (
                    node_idx INTEGER PRIMARY KEY,
                    payload_zlib BLOB NOT NULL
                );
                """
            )
            batch: list[tuple[int, bytes]] = []
            for node_idx, text in entries:
                if not text:
                    continue
                compressed = zlib.compress(text.encode("utf-8"), level=compression_level)
                batch.append((int(node_idx), compressed))
                if len(batch) >= 5000:
                    conn.executemany("INSERT INTO full_texts VALUES (?, ?)", batch)
                    batch.clear()
            if batch:
                conn.executemany("INSERT INTO full_texts VALUES (?, ?)", batch)
            conn.commit()
        finally:
            conn.close()
        return cls(db_path, read_only=True)

    def get_text(self, node_idx: int) -> str | None:
        cur = self._conn.execute(
            "SELECT payload_zlib FROM full_texts WHERE node_idx = ?", (int(node_idx),)
        )
        row = cur.fetchone()
        if row is None:
            return None
        return zlib.decompress(row[0]).decode("utf-8")

    def close(self) -> None:
        self._conn.close()


@dataclass(frozen=True)
class StarkQARecord:
    """Single STaRK question/answer evaluation item."""

    query_id: str
    query: str
    answer_ids: tuple[int, ...]
    split: str


@dataclass
class StarkLoadedDataset:
    """Bundle returned by STaRK loader containing normalized graph, QA splits, and sidecar path."""

    graph: NormalizedGraph
    qa_records: dict[str, list[StarkQARecord]]
    review_sidecar_path: Path | None


# Keys in PRIME `details` that are lookup bookkeeping (mygene/mondo API echoes), not content.
_DETAIL_SKIP_KEYS = frozenset({"query", "_id", "_score", "_version"})
_ALIAS_KEYS = ("alias", "aliases", "synonyms")
# Descriptive fields first so the bounded context window keeps them; codes/ids come last.
_DETAIL_PRIORITY = (
    "description",
    "summary",
    "definition",
    "mondo_definition",
    "umls_description",
    "orphanet_definition",
    "indication",
    "mechanism_of_action",
    "pharmacodynamics",
    "mayo_symptoms",
    "mayo_causes",
    "mayo_risk_factors",
)


def _detail_sort_key(key: Any) -> tuple[int, str]:
    k = str(key)
    return (_DETAIL_PRIORITY.index(k) if k in _DETAIL_PRIORITY else len(_DETAIL_PRIORITY), k)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str | list | tuple | dict) and not value:
        return True
    return isinstance(value, str) and value.strip().lower() in ("nan", "none", "null")


def _flatten_details(details: Mapping[str, Any], *, prefix: str = "", depth: int = 0) -> list[str]:
    """Flatten a nested `details` dict into deterministic `key: value` lines."""
    lines: list[str] = []
    for raw_k in sorted(details, key=_detail_sort_key):
        key = str(raw_k)
        if key in _DETAIL_SKIP_KEYS or key.startswith("_"):
            continue
        val = details[raw_k]
        if _is_missing(val):
            continue
        full_key = f"{prefix}{key}"
        if isinstance(val, Mapping):
            if depth < 2:
                lines.extend(_flatten_details(val, prefix=f"{full_key}.", depth=depth + 1))
            continue
        if isinstance(val, list | tuple):
            items = [
                str(x).strip()
                for x in val
                if not _is_missing(x) and not isinstance(x, Mapping | list | tuple)
            ]
            if items:
                lines.append(f"{full_key}: {', '.join(items)}")
            continue
        lines.append(f"{full_key}: {str(val).strip()}")
    return lines


def _detail_aliases(info: Mapping[str, Any], limit: int = 10) -> list[str]:
    details = info.get("details")
    if not isinstance(details, Mapping):
        return []
    out: list[str] = []
    for key in _ALIAS_KEYS:
        val = details.get(key)
        if isinstance(val, str) and not _is_missing(val):
            out.append(val.strip())
        elif isinstance(val, list | tuple):
            out.extend(str(x).strip() for x in val if not _is_missing(x))
    return list(dict.fromkeys(out))[:limit]


def _extract_identity_and_context(
    info: Mapping[str, Any],
    *,
    raw_label: str,
    max_context_chars: int = 1500,
) -> tuple[str, str, str]:
    """Return (identity_text, bounded_context_text, full_text) for a STaRK node."""
    identity_parts: list[str] = []
    for key in ("name", "title", "brand", "category", "source", "asin"):
        val = info.get(key)
        if isinstance(val, str) and val.strip():
            identity_parts.append(val.strip())
        elif isinstance(val, list) and val:
            joined = ", ".join(str(x).strip() for x in val[:5] if x)
            if joined:
                identity_parts.append(joined)
    aliases = _detail_aliases(info)
    if aliases:
        identity_parts.append(", ".join(aliases))
    if not identity_parts:
        identity_parts.append(raw_label)
    identity_text = " | ".join(identity_parts)[:512]

    full_parts: list[str] = []
    for key in ("summary", "description", "abstract", "details", "feature"):
        val = info.get(key)
        if isinstance(val, str) and val.strip():
            full_parts.append(f"{key}: {val.strip()}")
        elif isinstance(val, list) and val:
            full_parts.append(f"{key}: " + " ".join(str(x).strip() for x in val if x))
        elif isinstance(val, dict) and val:
            full_parts.extend(_flatten_details(val))

    reviews = info.get("review")
    if isinstance(reviews, list) and reviews:
        rev_texts: list[str] = []
        for rev in reviews:
            if isinstance(rev, dict):
                summary = str(rev.get("summary", "")).strip()
                body = str(rev.get("reviewText", "")).strip()
                combined = f"{summary}: {body}".strip(": ")
                if combined:
                    rev_texts.append(combined)
            elif isinstance(rev, str) and rev.strip():
                rev_texts.append(rev.strip())
        if rev_texts:
            full_parts.append("reviews: " + " || ".join(rev_texts))
    elif isinstance(reviews, str) and reviews.strip():
        full_parts.append(f"reviews: {reviews.strip()}")

    full_text = "\n".join(full_parts) if full_parts else identity_text
    # Single fixed window per node preserves 1:1 domain_id -> (element_id, labels) (KTD2).
    if len(full_text) <= max_context_chars:
        context_text = full_text
    else:
        head = max_context_chars * 2 // 3
        tail = max_context_chars - head - 5
        context_text = (
            f"{full_text[:head]} ... {full_text[-tail:]}" if tail > 0 else full_text[:head]
        )
    return identity_text, context_text, full_text


def _extract_scalar_properties(
    info: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, PropertyType]]:
    """Keep compact typed scalar/list properties for Neo4j while offloading huge review blobs."""
    props: dict[str, Any] = {}
    ptypes: dict[str, PropertyType] = {}
    skip_keys = {"review", "reviews"}
    for raw_k, val in info.items():
        if raw_k in skip_keys or val is None:
            continue
        k = str(raw_k).strip()
        if not k or isinstance(val, dict):
            continue
        if isinstance(val, str):
            # Truncate narrative blobs on Neo4j node; full copy lives in ReviewSidecarStore.
            props[k] = val[:4000]
            ptypes[k] = infer_property_type(props[k])
        elif isinstance(val, bool | int | float):
            props[k] = val
            ptypes[k] = infer_property_type(val)
        elif isinstance(val, list) and all(isinstance(x, str | int | float) for x in val):
            str_list = [str(x)[:512] for x in val[:100]]
            props[k] = str_list
            ptypes[k] = PropertyType.LIST_STR
    return props, ptypes


def load_stark_qa_csv(qa_csv_path: Path, *, split: str = "all") -> list[StarkQARecord]:
    """Load STaRK QA CSV using Python's standard csv reader (zero stark-qa dependency)."""
    records: list[StarkQARecord] = []
    with qa_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            qid = str(row.get("id", idx))
            query = str(row.get("query", "")).strip()
            raw_ans = str(row.get("answer_ids", "[]")).strip()
            ans_ids: list[int] = []
            if raw_ans:
                try:
                    parsed = json.loads(raw_ans)
                    if isinstance(parsed, list):
                        ans_ids = [int(x) for x in parsed]
                except json.JSONDecodeError:
                    cleaned = raw_ans.strip("[]")
                    ans_ids = [int(tok.strip()) for tok in cleaned.split(",") if tok.strip()]
            records.append(
                StarkQARecord(
                    query_id=qid,
                    query=query,
                    answer_ids=tuple(ans_ids),
                    split=split,
                )
            )
    return records


HUMAN_EVAL_SPLIT = "human_generated_eval"


def load_stark_qa_splits(qa_root: Path) -> dict[str, list[StarkQARecord]]:
    """Load QA with the official HF layout of `snap-stanford/stark`.

    `qa/<ds>/stark_qa/stark_qa.csv` holds every synthesized question and
    `qa/<ds>/split/<split>.index` lists the ids of each split (train/val/test/test-0.1).
    Human-generated questions restart ids at 0, so they are namespaced as `human:<id>`.
    """
    all_csv = qa_root / "stark_qa" / "stark_qa.csv"
    split_dir = qa_root / "split"
    if not all_csv.is_file() or not split_dir.is_dir():
        raise ValueError(
            f"{qa_root}: expected HF STaRK layout with stark_qa/stark_qa.csv and split/*.index"
        )
    by_id = {r.query_id: r for r in load_stark_qa_csv(all_csv)}
    splits: dict[str, list[StarkQARecord]] = {}
    for index_file in sorted(split_dir.glob("*.index")):
        split_name = index_file.name.removesuffix(".index")
        ids = index_file.read_text(encoding="utf-8").split()
        missing = [qid for qid in ids if qid not in by_id]
        if missing:
            raise ValueError(
                f"{index_file.name}: {len(missing)} ids not in stark_qa.csv, e.g. {missing[:5]}"
            )
        splits[split_name] = [replace(by_id[qid], split=split_name) for qid in ids]

    human_csv = qa_root / "stark_qa" / "stark_qa_human_generated_eval.csv"
    if human_csv.is_file():
        splits[HUMAN_EVAL_SPLIT] = [
            replace(r, query_id=f"human:{r.query_id}")
            for r in load_stark_qa_csv(human_csv, split=HUMAN_EVAL_SPLIT)
        ]
    return splits


def load_stark_from_dir(
    dataset_name: StarkDatasetName,
    processed_dir: Path,
    *,
    dataset_commit_sha: str,
    qa_dir: Path | None = None,
    sidecar_db_path: Path | None = None,
    max_context_chars: int = 1500,
    expected_sha256: Mapping[str, str] | None = None,
    candidate_raw_types: frozenset[str] | None = None,
) -> StarkLoadedDataset:
    """Load and normalize a STaRK processed directory into NormalizedGraph + ReviewSidecarStore."""
    expected = expected_sha256 or {}
    edge_index = safe_load_tensor(processed_dir / "edge_index.pt")
    node_types = safe_load_tensor(processed_dir / "node_types.pt")
    edge_types = safe_load_tensor(processed_dir / "edge_types.pt")

    node_info: dict[int, dict[str, Any]] = safe_load_pickle(
        processed_dir / "node_info.pkl",
        expected_sha256=expected.get("node_info.pkl"),
    )
    node_type_dict: dict[int, str] = safe_load_pickle(
        processed_dir / "node_type_dict.pkl",
        expected_sha256=expected.get("node_type_dict.pkl"),
    )
    edge_type_dict: dict[int, str] = safe_load_pickle(
        processed_dir / "edge_type_dict.pkl",
        expected_sha256=expected.get("edge_type_dict.pkl"),
    )

    label_bijection = SymbolBijection(uppercase=False)
    rel_bijection = SymbolBijection(uppercase=True)
    cand_types = (
        candidate_raw_types
        if candidate_raw_types is not None
        else DEFAULT_CANDIDATE_RAW_TYPES[dataset_name]
    )

    num_nodes = int(node_types.shape[0])
    nodes: list[NormalizedNode] = []
    full_text_entries: list[tuple[int, str]] = []

    node_type_list = node_types.tolist()
    for node_idx in range(num_nodes):
        raw_label = str(node_type_dict[int(node_type_list[node_idx])])
        norm_label = label_bijection.normalize(raw_label)
        info = node_info.get(node_idx, {})
        identity_text, context_text, full_text = _extract_identity_and_context(
            info, raw_label=raw_label, max_context_chars=max_context_chars
        )
        props, ptypes = _extract_scalar_properties(info)
        props["raw_node_type"] = raw_label
        ptypes["raw_node_type"] = PropertyType.STR

        is_cand = raw_label in cand_types
        nodes.append(
            NormalizedNode(
                domain_id=node_idx,
                labels=(norm_label,),
                properties=props,
                property_types=ptypes,
                identity_text=identity_text,
                context_text=context_text,
                is_candidate=is_cand,
            )
        )
        full_text_entries.append((node_idx, full_text))

    edges: list[NormalizedEdge] = []
    if edge_index.numel() > 0:
        srcs = edge_index[0].tolist()
        dsts = edge_index[1].tolist()
        etypes = edge_types.tolist()
        for src, dst, et in zip(srcs, dsts, etypes, strict=True):
            raw_rel = str(edge_type_dict[int(et)])
            norm_rel = rel_bijection.normalize(raw_rel)
            edges.append(
                NormalizedEdge(
                    src_id=int(src),
                    dst_id=int(dst),
                    rel_type=norm_rel,
                )
            )

    built_sidecar: Path | None = None
    if sidecar_db_path is not None:
        store = ReviewSidecarStore.create(sidecar_db_path, full_text_entries)
        store.close()
        built_sidecar = sidecar_db_path

    qa_records: dict[str, list[StarkQARecord]] = (
        load_stark_qa_splits(qa_dir) if qa_dir is not None else {}
    )

    graph = NormalizedGraph(
        name=f"stark_{dataset_name}",
        benchmark="stark",
        domain_id_property="node_idx",
        dataset_commit_sha=dataset_commit_sha,
        nodes=nodes,
        edges=edges,
        label_mapping=label_bijection.raw_to_norm,
        rel_mapping=rel_bijection.raw_to_norm,
        metadata={
            "dataset_name": dataset_name,
            "max_context_chars": max_context_chars,
            "review_sidecar_path": str(built_sidecar) if built_sidecar else None,
        },
    )
    return StarkLoadedDataset(
        graph=graph,
        qa_records=qa_records,
        review_sidecar_path=built_sidecar,
    )


def evaluate_context_retention(
    qa_records: Sequence[StarkQARecord],
    context_by_node: Mapping[int, str],
    sidecar: ReviewSidecarStore,
) -> dict[str, float | int]:
    """Measure query-term recall retained in bounded context_channel vs full sidecar on val."""
    total_answers = 0
    retained_answers = 0
    for rec in qa_records:
        q_tokens = {tok.lower() for tok in rec.query.split() if len(tok) >= 4}
        if not q_tokens:
            continue
        for aid in rec.answer_ids:
            full_txt = (sidecar.get_text(aid) or "").lower()
            ctx_txt = context_by_node.get(aid, "").lower()
            full_hits = {t for t in q_tokens if t in full_txt}
            if not full_hits:
                continue
            total_answers += 1
            ctx_hits = {t for t in full_hits if t in ctx_txt}
            if ctx_hits:
                retained_answers += 1
    rate = (retained_answers / total_answers) if total_answers > 0 else 1.0
    return {
        "evaluated_answers": total_answers,
        "retained_answers": retained_answers,
        "retention_rate": round(rate, 4),
    }


def download_stark_dataset(
    dataset_name: StarkDatasetName,
    target_dir: Path,
    *,
    commit_sha: str,
    repo_id: str = "snap-stanford/stark",
) -> tuple[Path, Path]:
    """Download and unzip processed.zip + qa/ from HuggingFace pinned to commit_sha (KTD3)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=f"skb/{dataset_name}/processed.zip",
            revision=commit_sha,
            local_dir=target_dir.as_posix(),
        )
    )
    processed_dir = target_dir / "processed" / dataset_name
    processed_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Guard against ZipSlip path traversal.
        for member in zf.infolist():
            dest = (processed_dir / member.filename).resolve()
            if not str(dest).startswith(str(processed_dir.resolve())):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(processed_dir)

    qa_root = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=commit_sha,
            allow_patterns=[f"qa/{dataset_name}/*"],
            local_dir=target_dir.as_posix(),
        )
    )
    return processed_dir, qa_root / "qa" / dataset_name
