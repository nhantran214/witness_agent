"""Nodes and edges as a witness records them."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId


class WitnessNode(BaseModel):
    """Fine-grained projected node inside a minimal witness subgraph (R2, R7)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    domain_id: DomainId
    element_id: str = Field(min_length=1)
    labels: tuple[str, ...] = Field(default=())
    projected_props: dict[str, Any] = Field(default_factory=dict)
    is_candidate: bool | None = None


class WitnessEdge(BaseModel):
    """Fine-grained projected directed edge inside a minimal witness subgraph."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    edge_id: str = Field(min_length=1)
    src: str = Field(min_length=1, description="Source node element_id")
    tgt: str = Field(min_length=1, description="Target node element_id")
    rel_type: str = Field(min_length=1)
    projected_props: dict[str, Any] = Field(default_factory=dict)
