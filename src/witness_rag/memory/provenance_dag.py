"""Immutable ProvenanceDAG tracking operator derivations, pinned EntityRefs, and certificates."""

from __future__ import annotations

from collections import deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.contracts.clauses import DomainId, EntityRef, OperatorName
from witness_rag.contracts.trace import ProvenanceDagSnapshot
from witness_rag.contracts.witness import AbsenceCertificate


class ProvenanceNode(BaseModel):
    """Single immutable derivation node in the ProvenanceDAG."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    step_index: int = Field(ge=0)
    operator: OperatorName
    output_handle: str | None = None
    parent_handles: tuple[str, ...] = Field(default=())
    arguments: dict[str, Any] = Field(default_factory=dict)
    pinned_entities: tuple[EntityRef, ...] = Field(default=())
    touched_element_ids: tuple[str, ...] = Field(default=())
    touched_domain_ids: tuple[DomainId, ...] = Field(default=())
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())


class ProvenanceDAG(BaseModel):
    """Append-only immutable DAG of operator executions and symbolic provenance (U1, KTD4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodes: tuple[ProvenanceNode, ...] = Field(default=())
    handle_to_node_id: dict[str, str] = Field(default_factory=dict)
    edges: tuple[tuple[str, str], ...] = Field(
        default=(),
        description="Directed dependency edges (parent_node_id, child_node_id).",
    )

    def append(
        self,
        *,
        step_index: int,
        operator: OperatorName,
        output_handle: str | None = None,
        parent_handles: tuple[str, ...] = (),
        arguments: dict[str, Any] | None = None,
        pinned_entities: tuple[EntityRef, ...] = (),
        touched_element_ids: tuple[str, ...] = (),
        touched_domain_ids: tuple[DomainId, ...] = (),
        absence_certificates: tuple[AbsenceCertificate, ...] = (),
    ) -> ProvenanceDAG:
        """Return a new ProvenanceDAG with an appended derivation node."""
        node_id = f"op_{len(self.nodes) + 1}"
        new_edges: list[tuple[str, str]] = list(self.edges)
        for parent_handle in parent_handles:
            parent_node_id = self.handle_to_node_id.get(parent_handle)
            if parent_node_id is None:
                raise KeyError(
                    f"Unknown parent handle '{parent_handle}' referenced by {operator}"
                )
            edge = (parent_node_id, node_id)
            if edge not in new_edges:
                new_edges.append(edge)

        node = ProvenanceNode(
            node_id=node_id,
            step_index=step_index,
            operator=operator,
            output_handle=output_handle,
            parent_handles=parent_handles,
            arguments=dict(arguments) if arguments else {},
            pinned_entities=pinned_entities,
            touched_element_ids=tuple(dict.fromkeys(touched_element_ids)),
            touched_domain_ids=tuple(dict.fromkeys(touched_domain_ids)),
            absence_certificates=absence_certificates,
        )

        new_handle_map = dict(self.handle_to_node_id)
        if output_handle is not None:
            if output_handle in new_handle_map:
                raise ValueError(f"Duplicate handle '{output_handle}' in ProvenanceDAG")
            new_handle_map[output_handle] = node_id

        return ProvenanceDAG(
            nodes=(*self.nodes, node),
            handle_to_node_id=new_handle_map,
            edges=tuple(new_edges),
        )

    def lineage_for_handle(self, handle: str) -> tuple[ProvenanceNode, ...]:
        """Return the minimal ancestor slice (topological order) producing `handle`."""
        target_id = self.handle_to_node_id.get(handle)
        if target_id is None:
            raise KeyError(f"Unknown handle '{handle}' in ProvenanceDAG")

        parents_by_child: dict[str, list[str]] = {}
        for parent_id, child_id in self.edges:
            parents_by_child.setdefault(child_id, []).append(parent_id)

        visited: set[str] = {target_id}
        queue: deque[str] = deque([target_id])
        while queue:
            current = queue.popleft()
            for parent_id in parents_by_child.get(current, ()):
                if parent_id not in visited:
                    visited.add(parent_id)
                    queue.append(parent_id)

        return tuple(n for n in self.nodes if n.node_id in visited)

    def all_pinned_entities(self) -> tuple[EntityRef, ...]:
        """Return deduplicated pinned EntityRefs across the DAG in discovery order."""
        seen: set[tuple[str, DomainId]] = set()
        result: list[EntityRef] = []
        for node in self.nodes:
            for ref in node.pinned_entities:
                key = (ref.label, ref.domain_id)
                if key not in seen:
                    seen.add(key)
                    result.append(ref)
        return tuple(result)

    def all_absence_certificates(self) -> tuple[AbsenceCertificate, ...]:
        """Return all recorded AbsenceCertificates in execution order."""
        certs: list[AbsenceCertificate] = []
        for node in self.nodes:
            certs.extend(node.absence_certificates)
        return tuple(certs)

    def all_touched_element_ids(self) -> tuple[str, ...]:
        """Return deduplicated Neo4j element_ids touched across the trajectory."""
        seen: dict[str, None] = {}
        for node in self.nodes:
            for eid in node.touched_element_ids:
                seen[eid] = None
        return tuple(seen.keys())

    def all_touched_domain_ids(self) -> tuple[DomainId, ...]:
        """Return deduplicated immutable domain IDs touched across the trajectory."""
        seen: dict[DomainId, None] = {}
        for node in self.nodes:
            for did in node.touched_domain_ids:
                seen[did] = None
        return tuple(seen.keys())

    def to_snapshot(self) -> ProvenanceDagSnapshot:
        """Convert to a self-contained ProvenanceDagSnapshot for RetrievalTrace JSONL."""
        return ProvenanceDagSnapshot(
            nodes=tuple(n.model_dump(mode="json") for n in self.nodes),
            edges=self.edges,
            pinned_entities=self.all_pinned_entities(),
            absence_certificates=self.all_absence_certificates(),
            touched_element_ids=self.all_touched_element_ids(),
            touched_domain_ids=self.all_touched_domain_ids(),
        )
