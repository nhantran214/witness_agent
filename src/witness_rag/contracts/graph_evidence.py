"""Rows of the graph-candidate lookup (round 11 G2), shared by the Neo4j client and the ranker."""

from __future__ import annotations

from dataclasses import dataclass

from witness_rag.contracts.witness import WitnessEdge, WitnessNode


@dataclass(frozen=True)
class GraphLink:
    """An edge from a graph candidate to a node that the question names."""

    mention: str
    node: WitnessNode
    edge: WitnessEdge


@dataclass(frozen=True)
class GraphCandidate:
    """A node connected to at least two names of the question, one link per named node."""

    node: WitnessNode
    links: tuple[GraphLink, ...]

    def names(self) -> int:
        return len({ln.mention for ln in self.links})
