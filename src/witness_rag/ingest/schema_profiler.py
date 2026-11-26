"""Offline edge-array SchemaProfiler computing reciprocity rho(Src, r, Dst) & fan-out (KTD4, U2).

Runs strictly offline over normalized node/edge arrays during ingestion (never scans 39.8M
edges via Cypher on Neo4j) and persists SchemaProfile + schema_hash into manifest.json.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from witness_rag.contracts.clauses import (
    DomainId,
    RelationTripleProfile,
    SchemaProfile,
)
from witness_rag.ingest.csv_exporter import NormalizedGraph, PropertyType, infer_property_type

_EXCLUDED_ENUM_PROPS = frozenset(
    {"node_idx", "eid", "id", "identity_text", "context_text", "description", "abstract", "review"}
)


def compute_schema_hash(profile: SchemaProfile) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical SchemaProfile JSON."""
    canonical = json.dumps(
        profile.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def profile_normalized_graph(
    graph: NormalizedGraph,
    *,
    enum_min_distinct: int = 2,
    enum_max_distinct: int = 50,
    enum_max_value_len: int = 64,
    enum_top_k: int = 3,
) -> SchemaProfile:
    """Compute exact SchemaProfile directly from normalized node and edge arrays."""
    node_counts: Counter[str] = Counter()
    labels_by_id: dict[DomainId, tuple[str, ...]] = {}

    # Track categorical string property values per (label, prop_name).
    prop_value_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    prop_overflow: set[tuple[str, str]] = set()

    for node in graph.nodes:
        labels_by_id[node.domain_id] = node.labels
        for lbl in node.labels:
            node_counts[lbl] += 1
        for pname, pval in node.properties.items():
            if pname in _EXCLUDED_ENUM_PROPS or not isinstance(pval, str):
                continue
            ptype = node.property_types.get(pname)
            if ptype not in (None, PropertyType.STR):
                continue
            cleaned = pval.strip()
            if not cleaned:
                continue
            for lbl in node.labels:
                key = (lbl, pname)
                if key in prop_overflow:
                    continue
                if len(cleaned) > enum_max_value_len:
                    prop_overflow.add(key)
                    prop_value_counts.pop(key, None)
                    continue
                ctr = prop_value_counts[key]
                ctr[cleaned] += 1
                if len(ctr) > enum_max_distinct:
                    prop_overflow.add(key)
                    prop_value_counts.pop(key, None)

    # First pass over edges: index directed pairs per rel_type for O(1) reciprocity lookup,
    # and aggregate per-(src_label, rel_type, dst_label) statistics.
    pairs_by_rel: dict[str, set[tuple[DomainId, DomainId]]] = defaultdict(set)
    for edge in graph.edges:
        pairs_by_rel[edge.rel_type].add((edge.src_id, edge.dst_id))

    triple_edge_counts: Counter[tuple[str, str, str]] = Counter()
    triple_non_self_counts: Counter[tuple[str, str, str]] = Counter()
    triple_reciprocal_counts: Counter[tuple[str, str, str]] = Counter()
    triple_has_self_loops: dict[tuple[str, str, str], bool] = defaultdict(bool)
    triple_out_degrees: dict[tuple[str, str, str], Counter[DomainId]] = defaultdict(Counter)

    for edge in graph.edges:
        src_labels = labels_by_id.get(edge.src_id)
        dst_labels = labels_by_id.get(edge.dst_id)
        if not src_labels or not dst_labels:
            continue
        is_self = edge.src_id == edge.dst_id
        has_reverse = (not is_self) and ((edge.dst_id, edge.src_id) in pairs_by_rel[edge.rel_type])
        for sl in src_labels:
            for dl in dst_labels:
                triple = (sl, edge.rel_type, dl)
                triple_edge_counts[triple] += 1
                triple_out_degrees[triple][edge.src_id] += 1
                if is_self:
                    triple_has_self_loops[triple] = True
                else:
                    triple_non_self_counts[triple] += 1
                    if has_reverse:
                        triple_reciprocal_counts[triple] += 1

    relation_profiles: list[RelationTripleProfile] = []
    for triple in sorted(triple_edge_counts.keys()):
        sl, rtype, dl = triple
        ecount = triple_edge_counts[triple]
        non_self = triple_non_self_counts[triple]
        recip = (triple_reciprocal_counts[triple] / non_self) if non_self > 0 else 0.0
        # Clamp numerical precision cleanly into [0.0, 1.0].
        recip = max(0.0, min(1.0, float(recip)))

        out_degs: Sequence[int] = list(triple_out_degrees[triple].values())
        if out_degs:
            arr = np.asarray(out_degs, dtype=np.float64)
            median_deg = float(np.median(arr))
            p99_deg = float(np.percentile(arr, 99))
            max_deg = int(np.max(arr))
        else:
            median_deg = 0.0
            p99_deg = 0.0
            max_deg = 0

        relation_profiles.append(
            RelationTripleProfile(
                src_label=sl,
                rel_type=rtype,
                dst_label=dl,
                edge_count=ecount,
                reciprocity=round(recip, 6),
                median_out_deg=round(median_deg, 4),
                p99_out_deg=round(p99_deg, 4),
                is_many_to_one=(ecount > 0 and max_deg <= 1),
                has_self_loops=bool(triple_has_self_loops[triple]),
            )
        )

    enum_samples: dict[str, tuple[str, ...]] = {}
    for (lbl, pname), ctr in sorted(prop_value_counts.items()):
        if enum_min_distinct <= len(ctr) <= enum_max_distinct:
            top_vals = tuple(
                val
                for val, _ in sorted(ctr.items(), key=lambda kv: (-kv[1], kv[0]))[:enum_top_k]
            )
            enum_samples[f"{lbl}.{pname}"] = top_vals

    node_properties: dict[str, dict[str, str]] = defaultdict(dict)
    for node in graph.nodes:
        for pname, pval in node.properties.items():
            ptype = node.property_types.get(pname) or infer_property_type(pval)
            for lbl in node.labels:
                node_properties[lbl].setdefault(pname, ptype.value)
    edge_properties: dict[str, dict[str, str]] = defaultdict(dict)
    for edge in graph.edges:
        for pname, pval in edge.properties.items():
            ptype = edge.property_types.get(pname) or infer_property_type(pval)
            edge_properties[edge.rel_type].setdefault(pname, ptype.value)

    sorted_labels = tuple(sorted(node_counts.keys()))
    return SchemaProfile(
        node_labels=sorted_labels,
        node_counts={k: int(node_counts[k]) for k in sorted_labels},
        relation_profiles=tuple(relation_profiles),
        enum_samples=enum_samples,
        label_mapping=dict(sorted(graph.label_mapping.items())),
        rel_mapping=dict(sorted(graph.rel_mapping.items())),
        node_properties={k: dict(sorted(v.items())) for k, v in sorted(node_properties.items())},
        edge_properties={k: dict(sorted(v.items())) for k, v in sorted(edge_properties.items())},
    )
