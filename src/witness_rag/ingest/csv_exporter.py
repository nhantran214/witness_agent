"""Normalized LPG intermediate representation and RFC-4180 Neo4j bulk CSV exporter (R1, KTD3)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from witness_rag.contracts.clauses import DomainId

ARRAY_DELIMITER = "\x1f"
_NON_ALNUM_RE = re.compile(r"[^0-9A-Za-z]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class PropertyType(StrEnum):
    """Supported Neo4j bulk-import property types (R1, KTD3)."""

    STR = "STR"
    INT = "INT"
    FLOAT = "FLOAT"
    DATE = "DATE"
    BOOL = "BOOL"
    LIST_STR = "LIST_STR"


_NEO4J_TYPE_SUFFIX: dict[PropertyType, str] = {
    PropertyType.STR: "string",
    PropertyType.INT: "long",
    PropertyType.FLOAT: "double",
    PropertyType.DATE: "date",
    PropertyType.BOOL: "boolean",
    PropertyType.LIST_STR: "string[]",
}


class SymbolBijection:
    """Bijective normalizer mapping arbitrary raw labels/relations to valid Neo4j symbols."""

    def __init__(self, *, uppercase: bool = False) -> None:
        self._uppercase = uppercase
        self._raw_to_norm: dict[str, str] = {}
        self._norm_to_raw: dict[str, str] = {}

    def normalize(self, raw: str) -> str:
        if raw in self._raw_to_norm:
            return self._raw_to_norm[raw]
        s = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", raw.strip())
        s = _NON_ALNUM_RE.sub("_", s).strip("_")
        if not s:
            s = "UNKNOWN"
        if s[0].isdigit():
            s = f"N_{s}"
        candidate = s.upper() if self._uppercase else s.lower()
        base = candidate
        suffix = 2
        while candidate in self._norm_to_raw and self._norm_to_raw[candidate] != raw:
            candidate = f"{base}_{suffix}"
            suffix += 1
        self._raw_to_norm[raw] = candidate
        self._norm_to_raw[candidate] = raw
        return candidate

    @property
    def raw_to_norm(self) -> dict[str, str]:
        return dict(self._raw_to_norm)

    @property
    def norm_to_raw(self) -> dict[str, str]:
        return dict(self._norm_to_raw)


@dataclass(slots=True)
class NormalizedNode:
    """Canonical in-memory node ready for CSV export, SchemaProfiler, and vector indexing."""

    domain_id: DomainId
    labels: tuple[str, ...]
    properties: dict[str, Any] = field(default_factory=dict)
    property_types: dict[str, PropertyType] = field(default_factory=dict)
    identity_text: str = ""
    context_text: str = ""
    is_candidate: bool | None = None


@dataclass(slots=True)
class NormalizedEdge:
    """Canonical directed edge ready for CSV export and offline SchemaProfiler."""

    src_id: DomainId
    dst_id: DomainId
    rel_type: str
    properties: dict[str, Any] = field(default_factory=dict)
    property_types: dict[str, PropertyType] = field(default_factory=dict)


@dataclass
class NormalizedGraph:
    """Complete normalized property graph prepared for bulk import and sealing."""

    name: str
    benchmark: Literal["stark", "cypherbench", "synthetic"]
    domain_id_property: Literal["node_idx", "eid"]
    dataset_commit_sha: str
    nodes: list[NormalizedNode]
    edges: list[NormalizedEdge]
    label_mapping: dict[str, str] = field(default_factory=dict)
    rel_mapping: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CsvExportResult:
    """Manifest of RFC-4180 CSV files generated for neo4j-admin database import full."""

    output_dir: Path
    node_csv_files: tuple[Path, ...]
    rel_csv_files: tuple[Path, ...]
    manifest_path: Path
    node_count: int
    edge_count: int

    def neo4j_admin_args(
        self, *, database: str = "neo4j", import_mount: str = "/import"
    ) -> list[str]:
        """Build exact neo4j-admin database import full arguments (--bad-tolerance=0)."""
        args = [
            "neo4j-admin",
            "database",
            "import",
            "full",
            # Positional database MUST precede `--nodes`/`--relationships`: those options take
            # 1..* values, so a trailing database name would be parsed as one more CSV path.
            database,
            "--overwrite-destination=true",
            "--bad-tolerance=0",
            "--multiline-fields=true",
            f"--array-delimiter={ARRAY_DELIMITER}",
        ]
        for nf in self.node_csv_files:
            args.append(f"--nodes={import_mount}/{nf.name}")
        for rf in self.rel_csv_files:
            args.append(f"--relationships={import_mount}/{rf.name}")
        return args


def infer_property_type(value: Any) -> PropertyType:
    """Infer Neo4j PropertyType from a Python scalar or string list."""
    if isinstance(value, bool):
        return PropertyType.BOOL
    if isinstance(value, int):
        return PropertyType.INT
    if isinstance(value, float):
        return PropertyType.FLOAT
    if isinstance(value, list | tuple):
        return PropertyType.LIST_STR
    if isinstance(value, str) and _ISO_DATE_RE.match(value):
        return PropertyType.DATE
    return PropertyType.STR


def _clean_str(text: str) -> str:
    return text.replace("\x00", "").replace(ARRAY_DELIMITER, " ")


def format_csv_cell(value: Any, prop_type: PropertyType) -> str:
    """Serialize a typed property value to a Neo4j bulk-import RFC-4180 CSV cell."""
    if value is None:
        return ""
    if prop_type == PropertyType.BOOL:
        return "true" if bool(value) else "false"
    if prop_type == PropertyType.INT:
        return str(int(value))
    if prop_type == PropertyType.FLOAT:
        return repr(float(value))
    if prop_type == PropertyType.DATE:
        s = str(value).strip()
        if not _ISO_DATE_RE.match(s):
            raise ValueError(f"Invalid ISO DATE value for Neo4j import: {s!r}")
        return s
    if prop_type == PropertyType.LIST_STR:
        items = value if isinstance(value, list | tuple) else [value]
        cleaned = [_clean_str(str(item)) for item in items if item is not None]
        return ARRAY_DELIMITER.join(cleaned)
    return _clean_str(str(value))


def export_to_neo4j_csv(graph: NormalizedGraph, output_dir: Path) -> CsvExportResult:
    """Export NormalizedGraph to typed RFC-4180 CSV files for neo4j-admin bulk import."""
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    id_prop = graph.domain_id_property
    id_is_int = id_prop == "node_idx"
    id_header = f"{id_prop}:ID(Node)" if not id_is_int else f"{id_prop}:ID(Node)"
    # Note: Neo4j bulk import stores ID as string by default unless typed; we also store
    # typed domain_id property when integer IDs are required for exact integer equality.
    include_typed_int_id = id_is_int

    # Group nodes by label signature so each file has a clean, minimal property header.
    node_groups: dict[tuple[str, ...], list[NormalizedNode]] = {}
    for node in graph.nodes:
        key = tuple(sorted(node.labels))
        node_groups.setdefault(key, []).append(node)

    node_csv_files: list[Path] = []
    for group_idx, (label_key, group_nodes) in enumerate(sorted(node_groups.items())):
        # Collect unified property schema across nodes in this label group.
        prop_types: dict[str, PropertyType] = {}
        for n in group_nodes:
            for pname, pval in n.properties.items():
                if pname in (id_prop, "identity_text", "context_text", "is_candidate"):
                    continue
                inferred = n.property_types.get(pname) or infer_property_type(pval)
                prev = prop_types.get(pname)
                if prev is None:
                    prop_types[pname] = inferred
                elif prev != inferred:
                    # Widening hierarchy: INT + FLOAT -> FLOAT; otherwise STR.
                    if {prev, inferred} == {PropertyType.INT, PropertyType.FLOAT}:
                        prop_types[pname] = PropertyType.FLOAT
                    elif PropertyType.LIST_STR in (prev, inferred):
                        prop_types[pname] = PropertyType.LIST_STR
                    else:
                        prop_types[pname] = PropertyType.STR

        sorted_props = sorted(prop_types.keys())
        has_candidate_flag = any(n.is_candidate is not None for n in group_nodes)

        safe_tag = "_".join(label_key)[:40] or "unlabeled"
        csv_path = out / f"nodes_{group_idx:03d}_{safe_tag}.csv"

        headers: list[str] = [id_header]
        if include_typed_int_id:
            # Explicit typed integer column so Cypher `n.node_idx = 42` matches integer literals.
            headers = [":ID(Node)", f"{id_prop}:long"]
        headers.append("identity_text:string")
        headers.append("context_text:string")
        if has_candidate_flag:
            headers.append("is_candidate:boolean")
        for pname in sorted_props:
            headers.append(f"{pname}:{_NEO4J_TYPE_SUFFIX[prop_types[pname]]}")
        headers.append(":LABEL")

        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            writer.writerow(headers)
            for n in group_nodes:
                row: list[str] = [str(n.domain_id)]
                if include_typed_int_id:
                    row.append(str(int(n.domain_id)))
                row.append(_clean_str(n.identity_text))
                row.append(_clean_str(n.context_text))
                if has_candidate_flag:
                    row.append("true" if n.is_candidate else "false")
                for pname in sorted_props:
                    pval = n.properties.get(pname)
                    row.append(format_csv_cell(pval, prop_types[pname]))
                row.append(ARRAY_DELIMITER.join(n.labels))
                writer.writerow(row)
        node_csv_files.append(csv_path)

    # Group edges by relationship type.
    edge_groups: dict[str, list[NormalizedEdge]] = {}
    for edge in graph.edges:
        edge_groups.setdefault(edge.rel_type, []).append(edge)

    rel_csv_files: list[Path] = []
    for group_idx, (rel_type, group_edges) in enumerate(sorted(edge_groups.items())):
        prop_types = {}
        for e in group_edges:
            for pname, pval in e.properties.items():
                inferred = e.property_types.get(pname) or infer_property_type(pval)
                prev = prop_types.get(pname)
                if prev is None:
                    prop_types[pname] = inferred
                elif prev != inferred:
                    if {prev, inferred} == {PropertyType.INT, PropertyType.FLOAT}:
                        prop_types[pname] = PropertyType.FLOAT
                    else:
                        prop_types[pname] = PropertyType.STR

        sorted_props = sorted(prop_types.keys())
        csv_path = out / f"rels_{group_idx:03d}_{rel_type[:40]}.csv"
        headers = [":START_ID(Node)", ":END_ID(Node)"]
        for pname in sorted_props:
            headers.append(f"{pname}:{_NEO4J_TYPE_SUFFIX[prop_types[pname]]}")
        headers.append(":TYPE")

        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            writer.writerow(headers)
            for e in group_edges:
                row = [str(e.src_id), str(e.dst_id)]
                for pname in sorted_props:
                    row.append(format_csv_cell(e.properties.get(pname), prop_types[pname]))
                row.append(e.rel_type)
                writer.writerow(row)
        rel_csv_files.append(csv_path)

    manifest_path = out / "import_manifest.json"
    result = CsvExportResult(
        output_dir=out,
        node_csv_files=tuple(node_csv_files),
        rel_csv_files=tuple(rel_csv_files),
        manifest_path=manifest_path,
        node_count=len(graph.nodes),
        edge_count=len(graph.edges),
    )
    manifest_payload = {
        "graph_name": graph.name,
        "benchmark": graph.benchmark,
        "domain_id_property": graph.domain_id_property,
        "dataset_commit_sha": graph.dataset_commit_sha,
        "node_count": result.node_count,
        "edge_count": result.edge_count,
        "array_delimiter_hex": ARRAY_DELIMITER.encode("ascii").hex(),
        "node_csv_files": [p.name for p in node_csv_files],
        "rel_csv_files": [p.name for p in rel_csv_files],
        "neo4j_admin_args": result.neo4j_admin_args(),
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result
