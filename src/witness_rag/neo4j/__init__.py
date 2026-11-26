"""Read-only Neo4j Bolt adapter and bijective storage-aware SchemaSymbolRegistry (U3)."""

from typing import TYPE_CHECKING, Any

from witness_rag.neo4j.schema_registry import (
    DirectionDecision,
    ReciprocityMode,
    ResolvedDirection,
    SchemaRepairError,
    SchemaSymbolRegistry,
    escape_cypher_identifier,
)

if TYPE_CHECKING:
    from witness_rag.neo4j.client import (
        QueryExecutionResult,
        ReadOnlyNeo4jClient,
        verify_vector_store_manifest,
    )

__all__ = [
    "DirectionDecision",
    "QueryExecutionResult",
    "ReadOnlyNeo4jClient",
    "ReciprocityMode",
    "ResolvedDirection",
    "SchemaRepairError",
    "SchemaSymbolRegistry",
    "escape_cypher_identifier",
    "verify_vector_store_manifest",
]


def __getattr__(name: str) -> Any:
    if name in ("QueryExecutionResult", "ReadOnlyNeo4jClient", "verify_vector_store_manifest"):
        from witness_rag.neo4j import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
