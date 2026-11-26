"""Direct CypherBench SimpleKG loader preserving STR/INT/FLOAT/DATE/LIST[STR] types (R1, KTD3)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from witness_rag.ingest.csv_exporter import (
    NormalizedEdge,
    NormalizedGraph,
    NormalizedNode,
    PropertyType,
    SymbolBijection,
    infer_property_type,
)

_SCHEMA_TYPE_MAP: dict[str, PropertyType] = {
    "STR": PropertyType.STR,
    "STRING": PropertyType.STR,
    "INT": PropertyType.INT,
    "INTEGER": PropertyType.INT,
    "LONG": PropertyType.INT,
    "FLOAT": PropertyType.FLOAT,
    "DOUBLE": PropertyType.FLOAT,
    "DATE": PropertyType.DATE,
    "BOOL": PropertyType.BOOL,
    "BOOLEAN": PropertyType.BOOL,
    "LIST[STR]": PropertyType.LIST_STR,
    "LIST<STRING>": PropertyType.LIST_STR,
}


@dataclass(frozen=True)
class CypherBenchQuestion:
    """Single CypherBench natural-language + gold Cypher evaluation item."""

    qid: str
    graph_name: str
    question: str
    gold_cypher: str
    split: str
    match_category: str = ""
    return_category: str = ""
    # Gold execution result shipped with the HF dataset (`answer_json`): one list per row,
    # dates serialized as ISO `YYYY-MM-DD`. This is the parity reference for ingestion.
    answer_json: str | None = None
    answer_rows: tuple[tuple[Any, ...], ...] | None = None


@dataclass
class CypherBenchLoadedDataset:
    """Normalized SimpleKG graph plus parsed schema and benchmark QA records."""

    graph: NormalizedGraph
    questions: list[CypherBenchQuestion]
    split_counts: dict[str, int]


def _parse_schema_property_types(
    schema_json: Mapping[str, Any] | None,
) -> tuple[dict[str, dict[str, PropertyType]], dict[str, dict[str, PropertyType]]]:
    """Extract declared node and edge property types from CypherBench schemas/*.json."""
    node_types: dict[str, dict[str, PropertyType]] = {}
    edge_types: dict[str, dict[str, PropertyType]] = {}
    if not schema_json:
        return node_types, edge_types

    # Official HF layout: {"entities": [{"label", "properties": {name: type}}], "relations": [...]}
    for ent in schema_json.get("entities") or []:
        if isinstance(ent, dict) and isinstance(ent.get("properties"), dict):
            node_types[str(ent["label"])] = {
                str(k): _schema_type(v) for k, v in ent["properties"].items()
            }
    for rel in schema_json.get("relations") or []:
        if isinstance(rel, dict) and isinstance(rel.get("properties"), dict):
            edge_types.setdefault(str(rel["label"]), {}).update(
                {str(k): _schema_type(v) for k, v in rel["properties"].items()}
            )

    raw_nodes = schema_json.get("node_props") or schema_json.get("nodes") or {}
    if isinstance(raw_nodes, dict):
        for label, props in raw_nodes.items():
            if isinstance(props, dict):
                node_types[str(label)] = {
                    str(k): _SCHEMA_TYPE_MAP.get(str(v).upper(), PropertyType.STR)
                    for k, v in props.items()
                }
            elif isinstance(props, list):
                parsed: dict[str, PropertyType] = {}
                for item in props:
                    if isinstance(item, dict) and "property" in item:
                        parsed[str(item["property"])] = _SCHEMA_TYPE_MAP.get(
                            str(item.get("type", "STR")).upper(), PropertyType.STR
                        )
                node_types[str(label)] = parsed

    raw_rels = schema_json.get("rel_props") or schema_json.get("relationships") or {}
    if isinstance(raw_rels, dict):
        for rtype, props in raw_rels.items():
            if isinstance(props, dict):
                edge_types[str(rtype)] = {
                    str(k): _SCHEMA_TYPE_MAP.get(str(v).upper(), PropertyType.STR)
                    for k, v in props.items()
                }
            elif isinstance(props, list):
                parsed = {}
                for item in props:
                    if isinstance(item, dict) and "property" in item:
                        parsed[str(item["property"])] = _SCHEMA_TYPE_MAP.get(
                            str(item.get("type", "STR")).upper(), PropertyType.STR
                        )
                edge_types[str(rtype)] = parsed

    return node_types, edge_types


def _schema_type(raw: Any) -> PropertyType:
    key = str(raw).strip().upper()
    if key not in _SCHEMA_TYPE_MAP:
        raise ValueError(f"Unsupported CypherBench schema property type: {raw!r}")
    return _SCHEMA_TYPE_MAP[key]


# Top-level SimpleKG entity fields stored as node properties (official loader keeps them: the
# official `neo4j_connector.get_schema` excludes eid/description/aliases/provenance, i.e. they
# exist on nodes). Empty lists / nulls are not stored.
_ENTITY_TOP_LEVEL_FIELDS: dict[str, PropertyType] = {
    "name": PropertyType.STR,
    "aliases": PropertyType.LIST_STR,
    "description": PropertyType.STR,
    "provenance": PropertyType.LIST_STR,
}


def _coerce_typed_value(value: Any, ptype: PropertyType) -> Any:
    if value is None:
        return None
    if ptype == PropertyType.BOOL:
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return bool(value)
    if ptype == PropertyType.INT:
        return int(value)
    if ptype == PropertyType.FLOAT:
        return float(value)
    if ptype == PropertyType.DATE:
        return str(value).strip()[:10]
    if ptype == PropertyType.LIST_STR:
        if isinstance(value, list | tuple):
            return [str(x) for x in value if x is not None]
        return [str(value)]
    return str(value)


def _build_node_texts(label: str, eid: str, props: Mapping[str, Any]) -> tuple[str, str]:
    id_parts: list[str] = []
    for key in ("name", "title", "full_name", "label", "alias", "aliases"):
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            id_parts.append(val.strip())
        elif isinstance(val, list) and val:
            id_parts.append(", ".join(str(x) for x in val[:5]))
    if not id_parts:
        id_parts.append(f"{label} {eid}")
    identity_text = " | ".join(id_parts)[:512]

    ctx_parts = [f"type={label}"]
    for k, v in sorted(props.items()):
        if v is None:
            continue
        if isinstance(v, list):
            ctx_parts.append(f"{k}={', '.join(str(x) for x in v[:15])}")
        else:
            ctx_parts.append(f"{k}={v}")
    context_text = "; ".join(ctx_parts)[:1500]
    return identity_text, context_text


def load_cypherbench_questions(
    path: Path,
    *,
    graph_filter: str | None = None,
    default_split: str = "dev",
) -> list[CypherBenchQuestion]:
    """Load CypherBench question items from a JSON array or JSONL file."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if raw_text.startswith("["):
        items = json.loads(raw_text)
    else:
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    questions: list[CypherBenchQuestion] = []
    for idx, item in enumerate(items):
        gname = str(item.get("graph", item.get("domain", graph_filter or "")))
        if graph_filter is not None and gname and gname != graph_filter:
            continue
        template = item.get("from_template") if isinstance(item.get("from_template"), dict) else {}
        answer_json = item.get("answer_json")
        answer_rows: tuple[tuple[Any, ...], ...] | None = None
        if isinstance(answer_json, str):
            decoded = json.loads(answer_json)
            if not isinstance(decoded, list) or not all(isinstance(r, list) for r in decoded):
                raise ValueError(f"answer_json of {item.get('qid')!r} is not a list of rows")
            answer_rows = tuple(tuple(r) for r in decoded)
        questions.append(
            CypherBenchQuestion(
                qid=str(item.get("qid", item.get("id", f"{gname}_{idx}"))),
                graph_name=gname or (graph_filter or ""),
                question=str(item.get("nl_question", item.get("question", ""))).strip(),
                gold_cypher=str(item.get("gold_cypher", item.get("cypher", ""))).strip(),
                split=str(item.get("split", default_split)),
                match_category=str(
                    item.get("match_category", template.get("match_category", ""))
                ),
                return_category=str(
                    item.get("return_category", template.get("return_pattern_id", ""))
                ),
                answer_json=answer_json if isinstance(answer_json, str) else None,
                answer_rows=answer_rows,
            )
        )
    return questions


def load_cypherbench_simplekg(
    dataset_name: str,
    kg_json_path: Path,
    *,
    dataset_commit_sha: str,
    schema_json_path: Path | None = None,
    questions_paths: Mapping[str, Path] | None = None,
    preserve_raw_symbols: bool = True,
) -> CypherBenchLoadedDataset:
    """Load a CypherBench SimpleKG JSON into NormalizedGraph preserving all types (R1, KTD3).

    Note: CypherBench labels/relationships are already valid Cypher identifiers used verbatim in
    gold Cypher queries; `preserve_raw_symbols=True` keeps them exact for 100% EX parity!
    """
    kg_data = json.loads(kg_json_path.read_text(encoding="utf-8"))
    schema_data = (
        json.loads(schema_json_path.read_text(encoding="utf-8"))
        if schema_json_path is not None and schema_json_path.exists()
        else None
    )
    schema_node_types, schema_edge_types = _parse_schema_property_types(schema_data)

    label_bijection = SymbolBijection(uppercase=False)
    rel_bijection = SymbolBijection(uppercase=True)

    if not isinstance(kg_data, dict) or not isinstance(kg_data.get("entities"), list):
        raise ValueError(
            f"{kg_json_path.name}: not a CypherBench SimpleKG file "
            "(expected top-level 'entities' and 'relations' lists)."
        )

    nodes: list[NormalizedNode] = []
    seen_eids: set[str] = set()
    for raw_node in kg_data["entities"]:
        eid = str(raw_node["eid"])
        if eid in seen_eids:
            # Silently dropping would corrupt parity; the dataset should never contain these.
            raise ValueError(f"Duplicate entity eid in {kg_json_path.name}: {eid!r}")
        seen_eids.add(eid)

        raw_labels = raw_node.get("labels")
        if raw_labels is None:
            single_lbl = raw_node.get("label", "Entity")
            raw_labels = [single_lbl] if isinstance(single_lbl, str) else list(single_lbl)
        labels_out: list[str] = []
        for rl in raw_labels:
            rl_str = str(rl)
            if preserve_raw_symbols:
                label_bijection._raw_to_norm[rl_str] = rl_str
                labels_out.append(rl_str)
            else:
                labels_out.append(label_bijection.normalize(rl_str))

        raw_props = dict(raw_node.get("properties") or {})
        primary_raw_label = str(raw_labels[0]) if raw_labels else "Entity"
        declared = dict(schema_node_types.get(primary_raw_label, {}))
        for field, ftype in _ENTITY_TOP_LEVEL_FIELDS.items():
            value = raw_node.get(field)
            if value is None or value == []:
                continue
            if field in raw_props:
                raise ValueError(f"Entity {eid!r} defines {field!r} twice (top-level + properties)")
            raw_props[field] = value
            declared.setdefault(field, ftype)

        typed_props: dict[str, Any] = {}
        prop_types: dict[str, PropertyType] = {}
        for k, v in raw_props.items():
            if k == "eid" or v is None or v == []:
                continue
            ptype = declared.get(k) or infer_property_type(v)
            typed_props[k] = _coerce_typed_value(v, ptype)
            prop_types[k] = ptype

        id_txt, ctx_txt = _build_node_texts(labels_out[0], eid, typed_props)
        nodes.append(
            NormalizedNode(
                domain_id=eid,
                labels=tuple(labels_out),
                properties=typed_props,
                property_types=prop_types,
                identity_text=id_txt,
                context_text=ctx_txt,
                is_candidate=None,
            )
        )

    edges: list[NormalizedEdge] = []
    for raw_edge in kg_data.get("relations") or []:
        src = str(raw_edge["subj_id"])
        dst = str(raw_edge["obj_id"])
        if src not in seen_eids or dst not in seen_eids:
            raise ValueError(
                f"Relation {raw_edge.get('rid')!r} references unknown entity ({src!r} -> {dst!r})"
            )
        raw_rel = str(raw_edge["label"])
        if preserve_raw_symbols:
            rel_bijection._raw_to_norm[raw_rel] = raw_rel
            norm_rel = raw_rel
        else:
            norm_rel = rel_bijection.normalize(raw_rel)

        raw_props = dict(raw_edge.get("properties") or {})
        declared = schema_edge_types.get(raw_rel, {})
        typed_props = {}
        prop_types = {}
        for k, v in raw_props.items():
            if v is None or v == []:
                continue
            ptype = declared.get(k) or infer_property_type(v)
            typed_props[k] = _coerce_typed_value(v, ptype)
            prop_types[k] = ptype

        edges.append(
            NormalizedEdge(
                src_id=src,
                dst_id=dst,
                rel_type=norm_rel,
                properties=typed_props,
                property_types=prop_types,
            )
        )

    questions: list[CypherBenchQuestion] = []
    split_counts: dict[str, int] = {}
    if questions_paths:
        for split_name, qpath in sorted(questions_paths.items()):
            loaded = load_cypherbench_questions(
                qpath, graph_filter=dataset_name, default_split=split_name
            )
            questions.extend(loaded)
            split_counts[split_name] = len(loaded)

    graph = NormalizedGraph(
        name=f"cypherbench_{dataset_name}",
        benchmark="cypherbench",
        domain_id_property="eid",
        dataset_commit_sha=dataset_commit_sha,
        nodes=nodes,
        edges=edges,
        label_mapping=label_bijection.raw_to_norm,
        rel_mapping=rel_bijection.raw_to_norm,
        metadata={
            "dataset_name": dataset_name,
            "split_counts": split_counts,
            "preserve_raw_symbols": preserve_raw_symbols,
        },
    )
    return CypherBenchLoadedDataset(
        graph=graph,
        questions=questions,
        split_counts=split_counts,
    )


def download_cypherbench_dataset(
    target_dir: Path,
    *,
    commit_sha: str,
    repo_id: str = "megagonlabs/cypherbench",
) -> Path:
    """Download CypherBench artifacts from HuggingFace pinned to commit_sha."""
    from huggingface_hub import snapshot_download

    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=commit_sha,
            local_dir=target_dir.as_posix(),
        )
    )
