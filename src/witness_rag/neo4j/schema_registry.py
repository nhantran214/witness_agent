"""Bijective SchemaSymbolRegistry with storage-aware reciprocity rho(Src, r, Dst) (R2, KTD4)."""

from __future__ import annotations

import difflib
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from witness_rag.contracts.clauses import (
    GraphManifest,
    RelationTripleProfile,
    SchemaProfile,
)

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ReciprocityMode = Literal["DIRECTED", "FORCE_OUT", "UNDIRECTED_DISTINCT"]
ResolvedDirection = Literal["OUT", "IN", "BOTH"]


class SchemaRepairError(ValueError):
    """Structured schema validation error returning actionable repair suggestions to the agent."""

    def __init__(
        self,
        *,
        error_code: str,
        invalid_symbol: str,
        message: str,
        suggestions: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.invalid_symbol = invalid_symbol
        self.suggestions = suggestions

    def to_feedback_dict(self) -> dict[str, object]:
        return {
            "error_code": self.error_code,
            "invalid_symbol": self.invalid_symbol,
            "message": str(self),
            "suggestions": list(self.suggestions),
        }


@dataclass(frozen=True)
class DirectionDecision:
    """Resolved traversal direction and reciprocity-safe compilation strategy."""

    direction: ResolvedDirection
    reciprocity_mode: ReciprocityMode
    max_reciprocity: float
    needs_reverse_probe: bool = False
    is_same_label_symmetric: bool = False
    note: str = ""


def escape_cypher_identifier(symbol: str) -> str:
    """Backtick-escape a validated Cypher label/rel/property identifier."""
    if not symbol or "\x00" in symbol:
        raise SchemaRepairError(
            error_code="INVALID_IDENTIFIER",
            invalid_symbol=symbol,
            message=f"Invalid empty or NUL Cypher identifier: {symbol!r}",
        )
    escaped = symbol.replace("`", "``")
    return f"`{escaped}`"


class SchemaSymbolRegistry:
    """Storage-aware schema symbol registry backed by manifest.json SchemaProfile (KTD4)."""

    HIGH_RECIPROCITY_FORCE_OUT = 0.999
    NEAR_RECIPROCITY_DISTINCT = 0.95

    def __init__(
        self,
        schema_profile: SchemaProfile,
        *,
        domain_id_property: Literal["node_idx", "eid"] = "eid",
        node_properties_by_label: Mapping[str, Iterable[str]] | None = None,
        rel_properties_by_type: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self.profile = schema_profile
        # Ablation (AgentBudgetConfig.reciprocity_lock).
        self.reciprocity_lock = True
        self.domain_id_property = domain_id_property

        self._valid_labels: frozenset[str] = frozenset(schema_profile.node_labels)
        self._raw_to_label: dict[str, str] = dict(schema_profile.label_mapping)
        self._label_to_raw: dict[str, str] = {v: k for k, v in schema_profile.label_mapping.items()}

        rel_set = {rp.rel_type for rp in schema_profile.relation_profiles}
        rel_set.update(schema_profile.rel_mapping.values())
        self._valid_rels: frozenset[str] = frozenset(rel_set)
        self._raw_to_rel: dict[str, str] = dict(schema_profile.rel_mapping)
        self._rel_to_raw: dict[str, str] = {v: k for k, v in schema_profile.rel_mapping.items()}

        # Index relation triples for O(1) lookup.
        self._triples_by_rel: dict[str, list[RelationTripleProfile]] = defaultdict(list)
        self._rels_between_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
        for rp in schema_profile.relation_profiles:
            self._triples_by_rel[rp.rel_type].append(rp)
            pair = (min(rp.src_label, rp.dst_label), max(rp.src_label, rp.dst_label))
            self._rels_between_pair[pair].add(rp.rel_type)

        self._node_props: dict[str, frozenset[str]] = {
            lbl: frozenset(props) for lbl, props in (node_properties_by_label or {}).items()
        }
        self._rel_props: dict[str, frozenset[str]] = {
            rel: frozenset(props) for rel, props in (rel_properties_by_type or {}).items()
        }

    @classmethod
    def from_manifest(
        cls,
        manifest: GraphManifest,
        *,
        node_properties_by_label: Mapping[str, Iterable[str]] | None = None,
        rel_properties_by_type: Mapping[str, Iterable[str]] | None = None,
    ) -> SchemaSymbolRegistry:
        profile = manifest.schema_profile
        # Default to the catalog recorded at ingest so unknown properties get repair hints.
        return cls(
            profile,
            domain_id_property=manifest.domain_id_property,
            node_properties_by_label=(
                node_properties_by_label
                if node_properties_by_label is not None
                else (profile.node_properties or None)
            ),
            rel_properties_by_type=(
                rel_properties_by_type
                if rel_properties_by_type is not None
                else (profile.edge_properties or None)
            ),
        )

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(sorted(self._valid_labels))

    @property
    def rel_types(self) -> tuple[str, ...]:
        return tuple(sorted(self._valid_rels))

    def resolve_label(self, name: str) -> str:
        """Resolve a normalized or raw label name; raise SchemaRepairError with suggestions."""
        if name in self._valid_labels:
            return name
        if name in self._raw_to_label and self._raw_to_label[name] in self._valid_labels:
            return self._raw_to_label[name]
        # Case-insensitive fallback before erroring.
        lower = name.lower()
        for valid in self._valid_labels:
            if valid.lower() == lower:
                return valid
        candidates = sorted(self._valid_labels | set(self._raw_to_label.keys()))
        suggestions = tuple(difflib.get_close_matches(name, candidates, n=3, cutoff=0.4))
        raise SchemaRepairError(
            error_code="UNKNOWN_LABEL",
            invalid_symbol=name,
            message=f"Unknown node label '{name}'. Valid labels: {sorted(self._valid_labels)[:10]}",
            suggestions=suggestions,
        )

    def resolve_rel(self, name: str) -> str:
        """Resolve a normalized or raw relationship type; raise SchemaRepairError if unknown."""
        if name in self._valid_rels:
            return name
        if name in self._raw_to_rel and self._raw_to_rel[name] in self._valid_rels:
            return self._raw_to_rel[name]
        upper = name.upper()
        for valid in self._valid_rels:
            if valid.upper() == upper:
                return valid
        candidates = sorted(self._valid_rels | set(self._raw_to_rel.keys()))
        suggestions = tuple(difflib.get_close_matches(name, candidates, n=3, cutoff=0.4))
        owners = sorted(lbl for lbl, props in self._node_props.items() if name in props)
        if owners:
            raise SchemaRepairError(
                error_code="UNKNOWN_REL_TYPE",
                invalid_symbol=name,
                message=(
                    f"'{name}' is a node property of {owners}, not a relationship type. "
                    "Read it with INSPECT_NODES fields, filter on it with prop/target filters, "
                    "or return it via SUBMIT_WITNESS answer_fields."
                ),
                suggestions=suggestions,
            )
        raise SchemaRepairError(
            error_code="UNKNOWN_REL_TYPE",
            invalid_symbol=name,
            message=(
                f"Unknown relationship type '{name}'. Valid types: {sorted(self._valid_rels)[:10]}"
            ),
            suggestions=suggestions,
        )

    def node_properties(self, label: str) -> tuple[str, ...]:
        """Sorted property names of `label` nodes (empty when no catalog is loaded)."""
        return tuple(sorted(self._node_props.get(label, frozenset())))

    def node_property_type(self, label: str, prop: str) -> str | None:
        """Ingest-profiled type of `label.prop` ('STR', 'INT', 'LIST_STR', ...), or None."""
        types = self.profile.node_properties.get(label) or {}
        return types.get(prop) if isinstance(types, dict) else None

    def label_has_property(self, label: str, prop: str) -> bool | None:
        """Whether `label` nodes carry `prop`; None when no property catalog is loaded."""
        if not self._node_props:
            return None
        return prop in self._node_props.get(label, frozenset())

    def rel_has_property(self, rel_type: str, prop: str) -> bool | None:
        """Whether `rel_type` edges carry `prop`; None when no property catalog is loaded.

        The profiler writes node and edge catalogs together and omits edge types without
        properties, so with a node catalog loaded an absent edge type has no properties.
        """
        if not self._node_props and not self._rel_props:
            return None
        return prop in self._rel_props.get(rel_type, frozenset())

    def resolve_property(
        self,
        prop: str,
        *,
        label: str | None = None,
        rel_type: str | None = None,
    ) -> str:
        """Validate property identifier syntax and optionally check known schema catalog."""
        if not _SAFE_IDENTIFIER_RE.match(prop):
            raise SchemaRepairError(
                error_code="INVALID_PROPERTY_NAME",
                invalid_symbol=prop,
                message=f"Unsafe or malformed property name '{prop}'.",
            )
        if label is not None and label in self._node_props:
            allowed = self._node_props[label] | {
                self.domain_id_property,
                "identity_text",
                "context_text",
                "is_candidate",
            }
            if prop not in allowed:
                suggestions = tuple(
                    difflib.get_close_matches(prop, sorted(allowed), n=3, cutoff=0.4)
                )
                raise SchemaRepairError(
                    error_code="UNKNOWN_NODE_PROPERTY",
                    invalid_symbol=prop,
                    message=f"Property '{prop}' does not exist on label '{label}'.",
                    suggestions=suggestions,
                )
        if rel_type is not None and rel_type in self._rel_props:
            allowed_r = self._rel_props[rel_type]
            if prop not in allowed_r:
                suggestions = tuple(
                    difflib.get_close_matches(prop, sorted(allowed_r), n=3, cutoff=0.4)
                )
                raise SchemaRepairError(
                    error_code="UNKNOWN_REL_PROPERTY",
                    invalid_symbol=prop,
                    message=f"Property '{prop}' does not exist on relationship '{rel_type}'.",
                    suggestions=suggestions,
                )
        return prop

    def triples_for_rel(
        self,
        rel_type: str,
        *,
        src_label: str | None = None,
        dst_label: str | None = None,
    ) -> list[RelationTripleProfile]:
        norm_rel = self.resolve_rel(rel_type)
        norm_src = self.resolve_label(src_label) if src_label else None
        norm_dst = self.resolve_label(dst_label) if dst_label else None
        out: list[RelationTripleProfile] = []
        for rp in self._triples_by_rel.get(norm_rel, ()):
            if norm_src is not None and rp.src_label != norm_src:
                continue
            if norm_dst is not None and rp.dst_label != norm_dst:
                continue
            out.append(rp)
        return out

    def is_multi_rel_pair(self, label_a: str, label_b: str) -> bool:
        """Return True iff >= 2 distinct relationship types connect (label_a, label_b)."""
        a = self.resolve_label(label_a)
        b = self.resolve_label(label_b)
        pair = (min(a, b), max(a, b))
        return len(self._rels_between_pair.get(pair, set())) >= 2

    def estimate_fanout(
        self,
        rel_type: str,
        *,
        src_label: str | None = None,
        dst_label: str | None = None,
    ) -> float:
        """Return estimated average/median fanout for ordering PATTERN_INTERSECT anchors."""
        triples = self.triples_for_rel(rel_type, src_label=src_label, dst_label=dst_label)
        if not triples:
            return 1e9
        return max(t.p99_out_deg for t in triples)

    def infer_direction(
        self,
        rel_type: str,
        *,
        src_label: str | None = None,
        dst_label: str | None = None,
        requested: Literal["AUTO", "OUT", "IN", "BOTH"] = "AUTO",
    ) -> DirectionDecision:
        """Determine storage-aware edge direction & reciprocity handling (KTD4, Theorem 1).

        Rules:
        - If a unique schema direction matches (src)-[r]->(dst) or (src)<-[r]-(dst), lock it.
        - If max reciprocity rho >= 0.999: FORCE_OUT single directed edge `(a)-[r]->(b)` to
          prevent symmetric double-counting on anchored traversals.
        - If 0.95 <= rho < 0.999: UNDIRECTED_DISTINCT (`(a)-[r]-(b)` with DISTINCT) so rare
          asymmetric edges are preserved while preventing double-counting.
        - If same-label asymmetric (rho < 0.95) and requested == 'AUTO': emit OUT with
          `needs_reverse_probe=True` so execution probes IN server-side (0 LLM turns) on 0 rows.
        """
        norm_rel = self.resolve_rel(rel_type)
        norm_src = self.resolve_label(src_label) if src_label else None
        norm_dst = self.resolve_label(dst_label) if dst_label else None

        forward = self.triples_for_rel(norm_rel, src_label=norm_src, dst_label=norm_dst)
        reverse = self.triples_for_rel(norm_rel, src_label=norm_dst, dst_label=norm_src)

        all_matching = forward + [r for r in reverse if r not in forward]
        max_rho = max((t.reciprocity for t in all_matching), default=0.0)
        same_label = (
            norm_src is not None and norm_dst is not None and norm_src == norm_dst
        ) or any(t.src_label == t.dst_label for t in all_matching)

        # Explicit user-specified direction (OUT or IN) unless contradicted by schema.
        if requested == "OUT":
            if not forward and reverse:
                return DirectionDecision(
                    direction="IN",
                    reciprocity_mode="DIRECTED",
                    max_reciprocity=max_rho,
                    note=f"Schema auto-corrected invalid OUT to valid IN for {norm_rel}.",
                )
            return DirectionDecision(
                direction="OUT",
                reciprocity_mode="DIRECTED",
                max_reciprocity=max_rho,
            )

        if requested == "IN":
            if not reverse and forward:
                return DirectionDecision(
                    direction="OUT",
                    reciprocity_mode="DIRECTED",
                    max_reciprocity=max_rho,
                    note=f"Schema auto-corrected invalid IN to valid OUT for {norm_rel}.",
                )
            return DirectionDecision(
                direction="IN",
                reciprocity_mode="DIRECTED",
                max_reciprocity=max_rho,
            )

        if not self.reciprocity_lock and max_rho >= self.NEAR_RECIPROCITY_DISTINCT:
            return DirectionDecision(
                direction="BOTH", reciprocity_mode="DIRECTED", max_reciprocity=max_rho,
                is_same_label_symmetric=same_label, note="Reciprocity lock disabled.",
            )

        # AUTO or BOTH: apply reciprocity protection first!
        if max_rho >= self.HIGH_RECIPROCITY_FORCE_OUT:
            return DirectionDecision(
                direction="OUT",
                reciprocity_mode="FORCE_OUT",
                max_reciprocity=max_rho,
                is_same_label_symmetric=same_label,
                note=(
                    f"rho={max_rho:.4f} >= 0.999: forced single-direction OUT "
                    "to avoid double-counting."
                ),
            )
        if max_rho >= self.NEAR_RECIPROCITY_DISTINCT:
            return DirectionDecision(
                direction="BOTH",
                reciprocity_mode="UNDIRECTED_DISTINCT",
                max_reciprocity=max_rho,
                is_same_label_symmetric=same_label,
                note=f"0.95 <= rho={max_rho:.4f} < 0.999: undirected with DISTINCT.",
            )

        # Unique schema direction locking when non-symmetric.
        if forward and not reverse:
            return DirectionDecision(
                direction="OUT",
                reciprocity_mode="DIRECTED",
                max_reciprocity=max_rho,
                note="Locked unique forward schema direction.",
            )
        if reverse and not forward:
            return DirectionDecision(
                direction="IN",
                reciprocity_mode="DIRECTED",
                max_reciprocity=max_rho,
                note="Locked unique reverse schema direction.",
            )

        if requested == "BOTH":
            return DirectionDecision(
                direction="BOTH",
                reciprocity_mode="UNDIRECTED_DISTINCT",
                max_reciprocity=max_rho,
            )

        # AUTO on same-label / bidirectional asymmetric rel: OUT + server-side reverse probe.
        return DirectionDecision(
            direction="OUT",
            reciprocity_mode="DIRECTED",
            max_reciprocity=max_rho,
            needs_reverse_probe=True,
            note="Ambiguous asymmetric direction: primary OUT with server-side reverse probe.",
        )

    def render_schema_summary(self, *, max_triples: int = 80) -> str:
        """Render a static deterministic SchemaSummary for prefix-cached system prompts (KTD6)."""
        lines: list[str] = [
            f"Graph Schema Summary (domain_id_property={self.domain_id_property}):",
            "Node Labels:",
        ]
        for lbl in self.labels:
            cnt = self.profile.node_counts.get(lbl, 0)
            props = sorted(self._node_props.get(lbl, ()))
            types = self.profile.node_properties.get(lbl, {})
            # Annotate non-string types (DATE/INT/LIST_STR...) so filters use the right literal.
            shown = [p if types.get(p, "STR") == "STR" else f"{p}:{types[p]}" for p in props[:20]]
            prop_str = f" props=[{', '.join(shown)}]" if shown else ""
            lines.append(f"  - {lbl} (count={cnt}){prop_str}")

        lines.append("Directed Relationship Triples:")
        for rp in self.profile.relation_profiles[:max_triples]:
            flags: list[str] = []
            if rp.reciprocity >= self.HIGH_RECIPROCITY_FORCE_OUT:
                flags.append(f"symmetric rho={rp.reciprocity:.3f}")
            elif rp.reciprocity >= self.NEAR_RECIPROCITY_DISTINCT:
                flags.append(f"near-symmetric rho={rp.reciprocity:.3f}")
            if rp.is_many_to_one:
                flags.append("N:1")
            if rp.has_self_loops:
                flags.append("self-loops")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(
                f"  - ({rp.src_label})-[:{rp.rel_type}]->({rp.dst_label}) "
                f"edges={rp.edge_count} med_deg={rp.median_out_deg} "
                f"p99_deg={rp.p99_out_deg}{flag_str}"
            )

        if self.profile.enum_samples:
            lines.append("Representative Enum Values (top-3):")
            for key, vals in sorted(self.profile.enum_samples.items()):
                lines.append(f"  - {key}: {list(vals)}")

        return "\n".join(lines)
