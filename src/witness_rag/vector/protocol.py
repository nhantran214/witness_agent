"""Minimal VectorStore and Embedder protocols for multi-field float16 retrieval (KTD2, R2)."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId


class VectorChannel(StrEnum):
    """Distinct retrieval channels separating identity cues from long context (KTD2)."""

    IDENTITY = "identity"
    CONTEXT = "context"
    BOTH = "both"


class VectorHit(BaseModel):
    """Single vector search result mapped back to immutable domain_id and Neo4j element_id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: DomainId
    element_id: str | None = None
    labels: tuple[str, ...] = Field(default=())
    score: float
    channel: VectorChannel
    rank: int = Field(ge=1)


@runtime_checkable
class Embedder(Protocol):
    """Thin text-to-vector encoder protocol (CPU online, GPU ingest-only)."""

    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 64,
    ) -> NDArray[np.float32]:
        """Encode texts into L2-normalized float32 embeddings of shape (N, dim)."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """Read-only disk-backed multi-field vector store interface consumed by U3/U4."""

    @property
    def db_snapshot_id(self) -> str: ...

    @property
    def embedding_model_id(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def search(
        self,
        query_vector: NDArray[np.float32],
        *,
        channel: VectorChannel = VectorChannel.BOTH,
        top_k: int = 25,
        allowed_labels: set[str] | None = None,
        allowed_domain_ids: set[DomainId] | None = None,
    ) -> list[VectorHit]:
        """Search identity, context, or multi-field RRF fused channels."""
        ...

    def score_candidates(
        self,
        query_vector: NDArray[np.float32],
        domain_ids: list[DomainId],
        *,
        channel: VectorChannel = VectorChannel.BOTH,
        identity_weight: float = 0.6,
        context_weight: float = 0.4,
    ) -> dict[DomainId, float]:
        """Compute exact float16 cosine similarity for a bounded candidate set."""
        ...

    def lookup_element(self, domain_id: DomainId) -> tuple[str | None, tuple[str, ...]] | None:
        """Look up (element_id, labels) for a domain_id from the snapshot-pinned sidecar."""
        ...

    def close(self) -> None:
        """Release file descriptors and SQLite connections."""
        ...
