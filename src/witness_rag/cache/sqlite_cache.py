"""Deterministic SQLite LLM response cache with WAL mode and R14 secret sanitization (U6, KTD6)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.sanitizer import sanitize_object, sanitize_text

CacheMode = Literal["read_write", "read_only", "record_only"]


class CacheKey(BaseModel):
    """Deterministic cache key isolating model, prompt/ops, params, seed, trajectory, snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    params_hash: str = Field(min_length=1)
    seed: int = 0
    trajectory_idx: int = Field(default=0, ge=0)
    db_snapshot_id: str = Field(default="")

    def digest(self) -> str:
        """Compute canonical SHA-256 hex key over all 6 isolating dimensions."""
        canonical = json.dumps(
            {
                "model_id": self.model_id,
                "prompt_hash": self.prompt_hash,
                "params_hash": self.params_hash,
                "seed": self.seed,
                "trajectory_idx": self.trajectory_idx,
                "db_snapshot_id": self.db_snapshot_id,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CachedRecord(BaseModel):
    """Sanitized cached LLM response and metadata entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cache_key_hash: str = Field(min_length=1)
    key: CacheKey
    response: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class DeterministicSQLiteCache:
    """Thread-safe WAL SQLite cache enforcing R12 record_only semantics and R14 sanitization."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        mode: CacheMode = "read_write",
    ) -> None:
        self._db_path_str = str(db_path)
        self.mode: CacheMode = mode
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

        if self._db_path_str != ":memory:":
            Path(self._db_path_str).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self._db_path_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_database()

    def _configure_database(self) -> None:
        with self._lock:
            if self._db_path_str != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key_hash TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    trajectory_idx INTEGER NOT NULL,
                    db_snapshot_id TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_llm_cache_lookup
                ON llm_cache (model_id, db_snapshot_id, trajectory_idx)
                """
            )
            self._conn.commit()

    @property
    def db_path(self) -> str:
        return self._db_path_str

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def reset_stats(self) -> None:
        with self._lock:
            self._hits = 0
            self._misses = 0

    def get(
        self,
        key: CacheKey,
        *,
        mode: CacheMode | None = None,
    ) -> CachedRecord | None:
        """Fetch a cached record; bypasses reads completely in `record_only` mode (R12)."""
        eff_mode = mode if mode is not None else self.mode
        if eff_mode == "record_only":
            with self._lock:
                self._misses += 1
            return None

        key_hash = key.digest()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT cache_key_hash, model_id, prompt_hash, params_hash, seed,
                       trajectory_idx, db_snapshot_id, response_json, metadata_json, created_at
                FROM llm_cache
                WHERE cache_key_hash = ?
                """,
                (key_hash,),
            ).fetchone()
            if row is None:
                self._misses += 1
                return None
            self._hits += 1

        response_obj = json.loads(str(row["response_json"]))
        metadata_obj = json.loads(str(row["metadata_json"]))
        if not isinstance(response_obj, dict):
            response_obj = {"value": response_obj}
        if not isinstance(metadata_obj, dict):
            metadata_obj = {"value": metadata_obj}

        stored_key = CacheKey(
            model_id=str(row["model_id"]),
            prompt_hash=str(row["prompt_hash"]),
            params_hash=str(row["params_hash"]),
            seed=int(row["seed"]),
            trajectory_idx=int(row["trajectory_idx"]),
            db_snapshot_id=str(row["db_snapshot_id"]),
        )
        return CachedRecord(
            cache_key_hash=str(row["cache_key_hash"]),
            key=stored_key,
            response=response_obj,
            metadata=metadata_obj,
            created_at=float(row["created_at"]),
        )

    def put(
        self,
        key: CacheKey,
        response: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
        *,
        mode: CacheMode | None = None,
        extra_secrets: Sequence[str] = (),
    ) -> CachedRecord:
        """Sanitize and persist a response + metadata payload into SQLite (R14)."""
        eff_mode = mode if mode is not None else self.mode
        key_hash = key.digest()
        now = time.time()

        sanitized_resp_raw = sanitize_object(dict(response), extra_secrets=extra_secrets)
        sanitized_meta_raw = sanitize_object(
            dict(metadata) if metadata is not None else {},
            extra_secrets=extra_secrets,
        )
        sanitized_resp: dict[str, Any] = (
            sanitized_resp_raw
            if isinstance(sanitized_resp_raw, dict)
            else {"value": sanitized_resp_raw}
        )
        sanitized_meta: dict[str, Any] = (
            sanitized_meta_raw
            if isinstance(sanitized_meta_raw, dict)
            else {"value": sanitized_meta_raw}
        )

        # Secondary belt-and-suspenders text pass over serialized JSON before disk write.
        response_json = sanitize_text(
            json.dumps(sanitized_resp, ensure_ascii=False, sort_keys=True, default=str),
            extra_secrets=extra_secrets,
        )
        metadata_json = sanitize_text(
            json.dumps(sanitized_meta, ensure_ascii=False, sort_keys=True, default=str),
            extra_secrets=extra_secrets,
        )
        persisted_resp = json.loads(response_json)
        persisted_meta = json.loads(metadata_json)

        record = CachedRecord(
            cache_key_hash=key_hash,
            key=key,
            response=persisted_resp,
            metadata=persisted_meta,
            created_at=now,
        )

        if eff_mode == "read_only":
            return record

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key_hash,
                    model_id,
                    prompt_hash,
                    params_hash,
                    seed,
                    trajectory_idx,
                    db_snapshot_id,
                    response_json,
                    metadata_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_hash,
                    key.model_id,
                    key.prompt_hash,
                    key.params_hash,
                    key.seed,
                    key.trajectory_idx,
                    key.db_snapshot_id,
                    response_json,
                    metadata_json,
                    now,
                ),
            )
            self._conn.commit()
        return record

    def count(self) -> int:
        """Return total number of cached entries currently stored in SQLite."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM llm_cache").fetchone()
            return int(row["cnt"]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> DeterministicSQLiteCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
