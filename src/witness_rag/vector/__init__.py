"""Disk-backed multi-field float16 vector store and element_id sidecar (KTD2)."""

from witness_rag.vector.faiss_mmap import (
    DeterministicHashEmbedder,
    DiskBackedFaissVectorStore,
    ElementIdSidecar,
    Qwen3Embedder,
)
from witness_rag.vector.protocol import Embedder, VectorChannel, VectorHit, VectorStore

__all__ = [
    "DeterministicHashEmbedder",
    "DiskBackedFaissVectorStore",
    "ElementIdSidecar",
    "Embedder",
    "Qwen3Embedder",
    "VectorChannel",
    "VectorHit",
    "VectorStore",
]
