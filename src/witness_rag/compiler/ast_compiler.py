"""Reciprocity-safe AST-to-Cypher compiler with Soft-Hard PATTERN_INTERSECT and PSJS (KTD4, U3).

Zero LLM string interpolation: all literal values bind strictly to `$p_i` parameters, while all
labels, relationship types, and property keys are validated through SchemaSymbolRegistry.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from witness_rag.compiler.sandbox import escape_lucene_query
from witness_rag.contracts.clauses import DomainId, EntityRef
from witness_rag.contracts.proof import (
    Aggregate,
    ColumnPredicate,
    Comparison,
    EdgePattern,
    ExecutedQuery,
    MatchGroup,
    OutputColumn,
    PatternTest,
    Predicate,
    SortKey,
)
from witness_rag.neo4j.schema_registry import (
    DirectionDecision,
    SchemaRepairError,
    SchemaSymbolRegistry,
    escape_cypher_identifier,
)

FilterOp = Literal[
    "=",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "IN",
    "CONTAINS",
    "STARTS_WITH",
    "ENDS_WITH",
    "IS_NULL",
    "IS_NOT_NULL",
    "ANY_IN_LIST",
]
# Common spellings models emit for the canonical operators.
_FILTER_OP_ALIASES = {"<>": "!=", "==": "=", "STARTSWITH": "STARTS_WITH",
                      "ENDSWITH": "ENDS_WITH"}
# Cypher spelling of each comparison operator (Neo4j rejects `!=`).
_CYPHER_COMPARISON = {"!=": "<>"}

DirectionArg = Literal["AUTO", "OUT", "IN", "BOTH"]
AggFn = Literal["COUNT", "COUNT_DISTINCT", "AVG", "SUM", "MIN", "MAX", "COLLECT"]


class PropertyFilter(BaseModel):
    """Typed parameterized property predicate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prop: str = Field(min_length=1)
    op: FilterOp = "="
    value: Any = None
    is_date: bool = False
    # Round 6 (ast_repair_v3): also true when the property is missing (`(r.end_year >= $p OR
    # r.end_year IS NULL)`, an interval still open). Set only by repairs: hidden from the tool
    # schema and from dumps, so model prompts and recorded arguments are unchanged.
    or_null: SkipJsonSchema[bool] = Field(default=False, exclude=True)

    @field_validator("op", mode="before")
    @classmethod
    def _normalize_op_alias(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip().upper().replace(" ", "_")
            return _FILTER_OP_ALIASES.get(v, v)
        return v


class IntersectionConstraint(BaseModel):
    """Single anchor constraint for PATTERN_INTERSECT (EntityRef or PoolHandle IDs)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str | None = None
    anchor_entity_ref: EntityRef | None = None
    anchor_element_ids: tuple[str, ...] = Field(default=())
    anchor_domain_ids: tuple[DomainId, ...] = Field(default=())
    anchor_label: str | None = None
    rel_type: str = Field(min_length=1)
    direction: DirectionArg = "AUTO"
    edge_filters: tuple[PropertyFilter, ...] = Field(default=())
    anchor_degree: int | None = Field(default=None, ge=0)


class TraversalHopSpec(BaseModel):
    """Single hop in a Regime A PSJS single-query AST plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    src_var: str = Field(min_length=1)
    rel_var: str = Field(min_length=1)
    dst_var: str = Field(min_length=1)
    rel_type: str = Field(min_length=1)
    direction: DirectionArg = "AUTO"
    src_label: str | None = None
    dst_label: str | None = None
    optional: bool = False
    edge_filters: tuple[PropertyFilter, ...] = Field(default=())
    dst_filters: tuple[PropertyFilter, ...] = Field(default=())
    dst_entity_ref: EntityRef | None = None


class AbsenceConstraintSpec(BaseModel):
    """Negation (`NOT EXISTS`) clause attached to a Regime A PSJS AST plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str | None = None
    src_var: str = Field(min_length=1)
    forbidden_rel: str = Field(min_length=1)
    direction: DirectionArg = "AUTO"
    src_label: str | None = None
    forbidden_target_label: str | None = None
    forbidden_target_entity_ref: EntityRef | None = None
    forbidden_target_element_ids: tuple[str, ...] = Field(default=())
    edge_filters: tuple[PropertyFilter, ...] = Field(default=())


CompareOp = Literal["GREATER", "LESS", "DIFFERENCE", "EQUAL"]


# 'Which had more deaths, A or B' (GREATER: the name of the larger), 'which is shorter' (LESS),
# 'how many more deaths in A than B' / 'difference in P between A and B' (DIFFERENCE: A.P - B.P),
# 'do A and B have the same P' (EQUAL: true/false). Two named root_label nodes in question order.
# No docstring: it would be copied into the tool schema (COMPILE_FIRST_GUIDANCE explains it).
class CompareSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    names: tuple[str, ...] = Field(min_length=2, max_length=2)
    prop: str = Field(min_length=1)
    op: CompareOp


class AggregatePlanSpec(BaseModel):
    """Structured Regime A / AGGREGATE_PROJECT AST specification for PSJS-safe compilation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    root_var: str = "n0"
    root_label: str = Field(min_length=1)
    root_entity_ref: EntityRef | None = None
    root_element_ids: tuple[str, ...] = Field(default=())
    root_filters: tuple[PropertyFilter, ...] = Field(default=())
    hops: tuple[TraversalHopSpec, ...] = Field(default=())
    absence_constraints: tuple[AbsenceConstraintSpec, ...] = Field(default=())
    target_var: str = "n0"
    unwind_prop: str | None = None
    group_by: tuple[str, ...] = Field(default=())
    agg_fn: AggFn | None = None
    agg_var: str | None = None
    agg_prop: str | None = None
    agg_alias: str = "agg_value"
    return_fields: tuple[str, ...] = Field(default=())
    having_filters: tuple[PropertyFilter, ...] = Field(default=())
    sort_by: str | None = None
    sort_dir: Literal["ASC", "DESC"] = "DESC"
    limit: int | None = Field(default=None, ge=1, le=5000)
    distinct_entity: bool = True
    # With distinct_entity and no aggregate: "value" = one row per distinct projected value
    # (RETURN DISTINCT n.name); "node" = one row per distinct projected node (WITH DISTINCT n
    # RETURN n.name), so two paintings both named "Landscape" are two rows (round 3 Q4).
    distinct_rows: Literal["value", "node"] = "value"
    is_union_plan: bool = False
    # Hops from the root are alternatives ('either A or B' over different relations): the root
    # qualifies when ANY hop pattern exists. Only root properties can be projected.
    match_any: bool = False
    chained_aggregations: bool = False
    # Two named root-label nodes compared on one property (root_filters/hops/agg unused).
    compare: CompareSpec | None = None
    bound_clause_ids: tuple[str, ...] = Field(default=())


def element_id_seed(var: str, label_part: str, p_eids: str) -> str:
    """Seed `var` from an element-id list so the planner always uses NodeByElementIdSeek.

    `MATCH (n) WHERE elementId(n) IN $list` is costed like any filter: on small graphs Neo4j
    plans it as AllNodesScan + Filter (observed on 2026.10.2), which the sandbox rejects.
    Per-row equality after `UNWIND` is always planned as a seek, independent of graph size.
    """
    seed = f"{var}_seed_eid"
    return f"UNWIND {p_eids} AS {seed} MATCH ({var}{label_part}) WHERE elementId({var}) = {seed}"


def unique_ids(ids: Sequence[str]) -> list[str]:
    """De-duplicate ids preserving order (UNWIND would otherwise duplicate rows)."""
    return list(dict.fromkeys(ids))


def _empty_group(labels: dict[str, str], *, optional: bool = False) -> dict[str, Any]:
    """Fields of a `MatchGroup` still being filled."""
    return {"node_labels": labels, "edges": [], "where": [], "id_in": {}, "id_less": [],
            "optional": optional}


@dataclass(frozen=True)
class CompiledQuery:
    """Parameterized Cypher output plus storage-aware metadata for executor & verifier."""

    cypher: str
    params: dict[str, Any]
    compilation_mode: Literal["ONLINE", "REGIME_A_PSJS", "REGIME_A_FALLBACK"]
    reciprocity_applied: bool = False
    symmetry_breaking_applied: bool = False
    needs_reverse_probe: bool = False
    reverse_cypher: str | None = None
    psjs_fallback_mode: bool = False
    soft_relaxation_used: bool = False
    uses_distinct: bool = False
    warnings: tuple[str, ...] = ()
    active_entity_refs: tuple[EntityRef, ...] = ()
    active_rel_types: tuple[str, ...] = ()
    bound_clause_ids: tuple[str, ...] = ()
    active_label_pairs: tuple[tuple[str, str], ...] = ()
    has_negation: bool = False
    has_aggregation: bool = False
    has_attribute_filter: bool = False
    # A filter on a descriptive property (not name / domain id): only these can carry a
    # number, date or category literal from the question.
    has_value_filter: bool = False
    # (label, property, value) of every node equality / IN filter; an entity named by such a
    # filter is bound exactly like an EntityRef.
    equality_bindings: tuple[tuple[str, str, Any], ...] = ()
    # AGGREGATE_PROJECT: the resolved query (recorded in the artifact), the text of its MATCH /
    # WHERE / UNWIND part, and the pattern and WHERE of each `match_any` alternative. The
    # witness is read back with exactly this text (`witness.answer_proof`).
    query: ExecutedQuery | None = None
    match_text: str = ""
    alternative_texts: tuple[tuple[str, str], ...] = ()
    # What the executor changed in the model's plan before this query ran.
    repairs: tuple[str, ...] = ()


class _ParamBuilder:
    """Deterministic parameter allocator ensuring zero literal interpolation."""

    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._idx = 0

    def add(self, value: Any) -> str:
        name = f"p_{self._idx}"
        self._idx += 1
        self._params[name] = value
        return f"${name}"

    @property
    def params(self) -> dict[str, Any]:
        return dict(self._params)


def _format_rel_pattern(
    rel_var: str,
    rel_type: str,
    direction: Literal["OUT", "IN", "BOTH"],
    *,
    max_hops: int = 1,
) -> str:
    esc_rel = escape_cypher_identifier(rel_type)
    hop_suffix = f"*1..{max_hops}" if max_hops > 1 else ""
    var_part = rel_var if max_hops == 1 else ""
    inner = f"[{var_part}:{esc_rel}{hop_suffix}]"
    if direction == "OUT":
        return f"-{inner}->"
    if direction == "IN":
        return f"<-{inner}-"
    return f"-{inner}-"


class AstCypherCompiler:
    """Reciprocity-safe, PSJS-aware parameterized AST-to-Cypher compiler (KTD4, Theorem 1)."""

    def __init__(
        self,
        registry: SchemaSymbolRegistry,
        *,
        fulltext_syntax: Literal["procedure", "cypher25_search"] = "procedure",
    ) -> None:
        self.registry = registry
        self.fulltext_syntax = fulltext_syntax

    @property
    def domain_id_prop(self) -> str:
        return self.registry.domain_id_property

    def _compile_filter(
        self,
        var: str,
        flt: PropertyFilter,
        pb: _ParamBuilder,
        *,
        label: str | None = None,
        rel_type: str | None = None,
    ) -> str:
        prop_name = self.registry.resolve_property(flt.prop, label=label, rel_type=rel_type)
        lhs = f"{var}.{escape_cypher_identifier(prop_name)}"
        if flt.op == "IS_NULL":
            return f"{lhs} IS NULL"
        if flt.op == "IS_NOT_NULL":
            return f"{lhs} IS NOT NULL"
        pval = pb.add(flt.value)
        rhs = f"date({pval})" if flt.is_date else pval
        if flt.op == "CONTAINS":
            return f"toLower(toString({lhs})) CONTAINS toLower({pval})"
        if flt.op == "STARTS_WITH":
            return f"toLower(toString({lhs})) STARTS WITH toLower({pval})"
        if flt.op == "ENDS_WITH":
            return f"toLower(toString({lhs})) ENDS WITH toLower({pval})"
        if flt.op == "ANY_IN_LIST":
            return f"ANY(x IN {lhs} WHERE x IN {pval})"
        if flt.op == "IN":
            expr = f"{lhs} IN {pval}"
        else:
            expr = f"{lhs} {_CYPHER_COMPARISON.get(flt.op, flt.op)} {rhs}"
        return f"({expr} OR {lhs} IS NULL)" if flt.or_null else expr

    def _predicates(
        self, var: str, filters: Sequence[PropertyFilter], *, label: str | None = None,
        rel_type: str | None = None,
    ) -> tuple[Predicate, ...]:
        """`filters` as recorded in an ExecutedQuery (same resolution as `_compile_filter`)."""
        return tuple(
            Predicate(
                var=var,
                prop=self.registry.resolve_property(f.prop, label=label, rel_type=rel_type),
                op=f.op, value=f.value, is_date=f.is_date, or_null=f.or_null,
            )
            for f in filters
        )

    def compile_node_hydrate_by_element_ids(
        self,
        element_ids: Sequence[str],
        *,
        fields: Sequence[str] | None = None,
    ) -> CompiledQuery:
        """Hydrate nodes strictly via NodeByElementIdSeek (NEVER AllNodesScan) (KTD2)."""
        pb = _ParamBuilder()
        p_eids = pb.add(unique_ids(element_ids))
        did_col = escape_cypher_identifier(self.domain_id_prop)
        if fields:
            valid_fields = [self.registry.resolve_property(f) for f in fields]
            proj = ", ".join(
                f"{escape_cypher_identifier(f)}: n.{escape_cypher_identifier(f)}"
                for f in valid_fields
            )
            props_expr = f"{{{proj}}}"
        else:
            props_expr = "properties(n)"
        cypher = (
            f"{element_id_seed('n', '', p_eids)} "
            f"RETURN elementId(n) AS element_id, n.{did_col} AS domain_id, "
            f"labels(n) AS labels, {props_expr} AS props"
        )
        return CompiledQuery(
            cypher=cypher,
            params=pb.params,
            compilation_mode="ONLINE",
        )

    def compile_fulltext_search(
        self,
        query_text: str,
        *,
        channel: Literal["identity", "context"] = "identity",
        labels: Sequence[str] | None = None,
        prop_filters: Sequence[PropertyFilter] = (),
        limit: int = 25,
    ) -> CompiledQuery:
        """Compile Lucene-escaped fulltext search on ft_identity or ft_context (AE5)."""
        pb = _ParamBuilder()
        escaped_q = escape_lucene_query(query_text)
        p_query = pb.add(escaped_q)
        p_limit = pb.add(max(1, int(limit)))
        index_name = "ft_identity" if channel == "identity" else "ft_context"
        did_col = escape_cypher_identifier(self.domain_id_prop)

        where_parts: list[str] = []
        norm_labels: list[str] = []
        if labels:
            norm_labels = [self.registry.resolve_label(lbl) for lbl in labels]
            label_checks = " OR ".join(f"n:{escape_cypher_identifier(lbl)}" for lbl in norm_labels)
            where_parts.append(f"({label_checks})")

        single_lbl = norm_labels[0] if len(norm_labels) == 1 else None
        for flt in prop_filters:
            where_parts.append(self._compile_filter("n", flt, pb, label=single_lbl))

        where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""

        if self.fulltext_syntax == "cypher25_search":
            # Cypher 25 native SEARCH syntax (opt-in when verified on 2026.10.2).
            cypher = (
                f"MATCH (n) SEARCH n IN FULLTEXT INDEX {index_name} FOR {p_query} SCORE AS score"
                f"{where_clause} "
                f"RETURN elementId(n) AS element_id, n.{did_col} AS domain_id, "
                f"labels(n) AS labels, score ORDER BY score DESC LIMIT {p_limit}"
            )
        else:
            cypher = (
                f"CALL db.index.fulltext.queryNodes('{index_name}', {p_query}) "
                f"YIELD node AS n, score{where_clause} "
                f"RETURN elementId(n) AS element_id, n.{did_col} AS domain_id, "
                f"labels(n) AS labels, score ORDER BY score DESC LIMIT {p_limit}"
            )
        return CompiledQuery(
            cypher=cypher,
            params=pb.params,
            compilation_mode="ONLINE",
            has_attribute_filter=bool(prop_filters),
        )

    def compile_exact_prop_search(
        self,
        label: str,
        prop_filters: Sequence[PropertyFilter],
        *,
        limit: int = 25,
    ) -> CompiledQuery:
        """Compile label-scoped exact property lookup (never AllNodesScan)."""
        norm_label = self.registry.resolve_label(label)
        pb = _ParamBuilder()
        did_col = escape_cypher_identifier(self.domain_id_prop)
        where_parts = [self._compile_filter("n", flt, pb, label=norm_label) for flt in prop_filters]
        p_limit = pb.add(max(1, int(limit)))
        where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        cypher = (
            f"MATCH (n:{escape_cypher_identifier(norm_label)}){where_clause} "
            f"RETURN elementId(n) AS element_id, n.{did_col} AS domain_id, "
            f"labels(n) AS labels, 1.0 AS score LIMIT {p_limit}"
        )
        return CompiledQuery(
            cypher=cypher,
            params=pb.params,
            compilation_mode="ONLINE",
            has_attribute_filter=bool(prop_filters),
        )

    def compile_sample_values(
        self,
        label: str,
        prop: str,
        *,
        prefix: str | None = None,
        limit: int = 20,
    ) -> CompiledQuery:
        """Compile SAMPLE_VALUES operator."""
        norm_label = self.registry.resolve_label(label)
        norm_prop = self.registry.resolve_property(prop, label=norm_label)
        pb = _ParamBuilder()
        esc_lbl = escape_cypher_identifier(norm_label)
        esc_prop = escape_cypher_identifier(norm_prop)
        where_parts = [f"n.{esc_prop} IS NOT NULL"]
        if prefix:
            p_pre = pb.add(prefix)
            where_parts.append(f"toLower(toString(n.{esc_prop})) STARTS WITH toLower({p_pre})")
        p_limit = pb.add(max(1, int(limit)))
        cypher = (
            f"MATCH (n:{esc_lbl}) WHERE {' AND '.join(where_parts)} "
            f"RETURN n.{esc_prop} AS value, count(*) AS freq "
            f"ORDER BY freq DESC, value ASC LIMIT {p_limit}"
        )
        return CompiledQuery(cypher=cypher, params=pb.params, compilation_mode="ONLINE")

    def compile_label_examples(self, label: str, *, limit: int = 3) -> CompiledQuery:
        """Names of the best-connected nodes of `label` (examples of what the label holds)."""
        norm_label = self.registry.resolve_label(label)
        norm_prop = self.registry.resolve_property("name", label=norm_label)
        pb = _ParamBuilder()
        esc_lbl = escape_cypher_identifier(norm_label)
        esc_prop = escape_cypher_identifier(norm_prop)
        p_limit = pb.add(max(1, int(limit)))
        cypher = (
            f"MATCH (n:{esc_lbl}) WHERE n.{esc_prop} IS NOT NULL "
            f"WITH n, COUNT {{ (n)--() }} AS degree_rank "
            f"ORDER BY degree_rank DESC, n.{esc_prop} ASC LIMIT {p_limit} "
            f"RETURN n.{esc_prop} AS example_name"
        )
        return CompiledQuery(cypher=cypher, params=pb.params, compilation_mode="ONLINE")

    def compile_neighbor_summary(self, element_id: str, *, per_relation: int = 10) -> CompiledQuery:
        """One node's relations grouped by (type, direction): first neighbour names and counts.

        Used to render a candidate's document with its relations, as STaRK's `get_doc_info(
        node_id, add_rel=True)` does for the official LLM reranker baseline.
        """
        pb = _ParamBuilder()
        p_eids = pb.add([element_id])
        p_k = pb.add(max(1, int(per_relation)))
        cypher = (
            f"{element_id_seed('n', '', p_eids)} "
            f"MATCH (n)-[r]-(m) "
            f"WITH type(r) AS rel_type, startNode(r) = n AS outgoing, "
            f"coalesce(m.name, m.title) AS nm ORDER BY nm "
            f"WITH rel_type, outgoing, collect(nm)[..{p_k}] AS names, count(*) AS total "
            f"RETURN rel_type, outgoing, names AS nbr_names, total AS nbr_total "
            f"ORDER BY rel_type, outgoing DESC"
        )
        return CompiledQuery(cypher=cypher, params=pb.params, compilation_mode="ONLINE")

    def compile_typed_expand(
        self,
        *,
        rel_type: str,
        source_entity_ref: EntityRef | None = None,
        source_element_ids: Sequence[str] = (),
        source_label: str | None = None,
        target_label: str | None = None,
        direction: DirectionArg = "AUTO",
        max_hops: int = 1,
        edge_filters: Sequence[PropertyFilter] = (),
        target_filters: Sequence[PropertyFilter] = (),
        limit: int = 25,
    ) -> CompiledQuery:
        """Compile TYPED_EXPAND with reciprocity protection and server-side reverse probe (KTD4)."""
        if max_hops < 1 or max_hops > 3:
            raise ValueError(f"max_hops must be in 1..3, got {max_hops}")
        norm_rel = self.registry.resolve_rel(rel_type)
        eff_src_label = (
            self.registry.resolve_label(source_entity_ref.label)
            if source_entity_ref is not None
            else (self.registry.resolve_label(source_label) if source_label else None)
        )
        norm_tgt_label = self.registry.resolve_label(target_label) if target_label else None

        decision: DirectionDecision = self.registry.infer_direction(
            norm_rel,
            src_label=eff_src_label,
            dst_label=norm_tgt_label,
            requested=direction,
        )

        def _emit_for_dir(resolved_dir: Literal["OUT", "IN", "BOTH"], pb: _ParamBuilder) -> str:
            did_col = escape_cypher_identifier(self.domain_id_prop)
            src_lbl_part = f":{escape_cypher_identifier(eff_src_label)}" if eff_src_label else ""
            tgt_lbl_part = f":{escape_cypher_identifier(norm_tgt_label)}" if norm_tgt_label else ""
            rel_pat = _format_rel_pattern("r", norm_rel, resolved_dir, max_hops=max_hops)

            where_parts: list[str] = []
            seed_prefix = ""
            if source_entity_ref is not None:
                p_did = pb.add(source_entity_ref.domain_id)
                where_parts.append(f"src.{did_col} = {p_did}")
            elif source_element_ids:
                p_eids = pb.add(unique_ids(source_element_ids))
                seed_prefix = element_id_seed("src", src_lbl_part, p_eids) + " "
            else:
                raise ValueError(
                    "compile_typed_expand requires source_entity_ref or source_element_ids"
                )

            if max_hops == 1:
                for ef in edge_filters:
                    where_parts.append(self._compile_filter("r", ef, pb, rel_type=norm_rel))
            for tf in target_filters:
                where_parts.append(self._compile_filter("tgt", tf, pb, label=norm_tgt_label))

            p_limit = pb.add(max(1, int(limit)))
            distinct_kw = (
                "DISTINCT "
                if decision.reciprocity_mode == "UNDIRECTED_DISTINCT" or max_hops > 1
                else ""
            )
            edge_id_expr = "elementId(r)" if max_hops == 1 else "null"
            src_pat = "(src)" if seed_prefix else f"(src{src_lbl_part})"
            where_str = f"WHERE {' AND '.join(where_parts)} " if where_parts else ""
            return (
                f"{seed_prefix}MATCH {src_pat}{rel_pat}(tgt{tgt_lbl_part}) "
                f"{where_str}"
                f"RETURN {distinct_kw}elementId(tgt) AS element_id, tgt.{did_col} AS domain_id, "
                f"labels(tgt) AS labels, elementId(src) AS src_element_id, "
                f"src.{did_col} AS src_domain_id, {edge_id_expr} AS edge_id "
                f"LIMIT {p_limit}"
            )

        pb_main = _ParamBuilder()
        cypher_main = _emit_for_dir(decision.direction, pb_main)

        reverse_cypher: str | None = None
        if decision.needs_reverse_probe:
            pb_rev = _ParamBuilder()
            rev_dir: Literal["OUT", "IN"] = "IN" if decision.direction == "OUT" else "OUT"
            reverse_cypher = _emit_for_dir(rev_dir, pb_rev)

        warnings = (decision.note,) if decision.note else ()
        label_pairs = ((eff_src_label, norm_tgt_label),) if eff_src_label and norm_tgt_label else ()
        return CompiledQuery(
            cypher=cypher_main,
            params=pb_main.params,
            compilation_mode="ONLINE",
            reciprocity_applied=decision.reciprocity_mode in ("FORCE_OUT", "UNDIRECTED_DISTINCT"),
            needs_reverse_probe=decision.needs_reverse_probe,
            reverse_cypher=reverse_cypher,
            uses_distinct=(decision.reciprocity_mode == "UNDIRECTED_DISTINCT" or max_hops > 1),
            warnings=warnings,
            active_entity_refs=(source_entity_ref,) if source_entity_ref else (),
            active_rel_types=(norm_rel,),
            active_label_pairs=label_pairs,
            has_attribute_filter=bool(edge_filters or target_filters),
        )

    def _anchor_seed_clause(
        self,
        var: str,
        constraint: IntersectionConstraint,
        pb: _ParamBuilder,
    ) -> tuple[str, str, list[str], str | None]:
        """Like `_anchor_match_clause` but for the *driving* anchor of a query.

        Returns `(seed_prefix, pattern, conds, label)`; element-id anchors become an
        UNWIND equality seed (see `element_id_seed`) instead of an `IN` filter.
        """
        if constraint.anchor_entity_ref is None and constraint.anchor_element_ids:
            eff_label = (
                self.registry.resolve_label(constraint.anchor_label)
                if constraint.anchor_label is not None
                else None
            )
            lbl_part = f":{escape_cypher_identifier(eff_label)}" if eff_label else ""
            p_eids = pb.add(unique_ids(constraint.anchor_element_ids))
            return element_id_seed(var, lbl_part, p_eids) + " ", f"({var})", [], eff_label
        pat, conds, lbl = self._anchor_match_clause(var, constraint, pb)
        return "", pat, conds, lbl

    def _anchor_match_clause(
        self,
        var: str,
        constraint: IntersectionConstraint,
        pb: _ParamBuilder,
    ) -> tuple[str, list[str], str | None]:
        did_col = escape_cypher_identifier(self.domain_id_prop)
        eff_label: str | None = None
        if constraint.anchor_entity_ref is not None:
            eff_label = self.registry.resolve_label(constraint.anchor_entity_ref.label)
        elif constraint.anchor_label is not None:
            eff_label = self.registry.resolve_label(constraint.anchor_label)

        lbl_part = f":{escape_cypher_identifier(eff_label)}" if eff_label else ""
        conds: list[str] = []
        if constraint.anchor_entity_ref is not None:
            p_did = pb.add(constraint.anchor_entity_ref.domain_id)
            conds.append(f"{var}.{did_col} = {p_did}")
        elif constraint.anchor_element_ids:
            p_eids = pb.add(list(constraint.anchor_element_ids))
            conds.append(f"elementId({var}) IN {p_eids}")
        elif constraint.anchor_domain_ids:
            p_dids = pb.add(list(constraint.anchor_domain_ids))
            conds.append(f"{var}.{did_col} IN {p_dids}")
        else:
            raise ValueError(
                "IntersectionConstraint requires anchor_entity_ref, "
                "anchor_element_ids, or anchor_domain_ids"
            )
        return f"({var}{lbl_part})", conds, eff_label

    def compile_pattern_intersect(
        self,
        constraints: Sequence[IntersectionConstraint],
        *,
        target_label: str,
        prop_filters: Sequence[PropertyFilter] = (),
        allow_soft_relaxation: bool = False,
        k: int = 25,
        max_branch_expand: int = 500,
    ) -> CompiledQuery:
        """Compile server-side multi-anchor PATTERN_INTERSECT (Theorem 1, AE1, Upgrade 2).

        - Orders constraints by ascending degree/fanout so the lowest-degree anchor always seeds.
        - Hard mode: semi-join `EXISTS { MATCH ... }` avoids CartesianProduct (O(min deg * k)).
        - Soft-Hard Pigeonhole mode: seeds ONLY from the 2 lowest-degree anchors with hard
          `max_branch_expand` cap (skipping hub branch when m=2), scoring exact m/m and (m-1)/m
          with a per-constraint coverage mask.
        """
        if not (2 <= len(constraints) <= 4):
            raise ValueError(f"PATTERN_INTERSECT requires 2..4 constraints, got {len(constraints)}")

        norm_target = self.registry.resolve_label(target_label)
        esc_target = escape_cypher_identifier(norm_target)
        did_col = escape_cypher_identifier(self.domain_id_prop)

        # Rank constraints by ascending expected fanout (Theorem 1 hub protection).
        indexed: list[tuple[float, int, IntersectionConstraint]] = []
        for orig_idx, c in enumerate(constraints):
            norm_rel = self.registry.resolve_rel(c.rel_type)
            src_lbl = (
                c.anchor_entity_ref.label if c.anchor_entity_ref is not None else c.anchor_label
            )
            est_deg = (
                float(c.anchor_degree)
                if c.anchor_degree is not None
                else self.registry.estimate_fanout(
                    norm_rel, src_label=src_lbl, dst_label=norm_target
                )
            )
            indexed.append((est_deg, orig_idx, c))
        indexed.sort(key=lambda tup: (tup[0], tup[1]))

        pb = _ParamBuilder()
        reciprocity_applied = False
        active_refs: list[EntityRef] = []
        active_rels: list[str] = []
        bound_clauses: list[str] = []
        label_pairs: list[tuple[str, str]] = []

        for _, _, c in indexed:
            if c.anchor_entity_ref is not None:
                active_refs.append(c.anchor_entity_ref)
            nr = self.registry.resolve_rel(c.rel_type)
            active_rels.append(nr)
            if c.clause_id:
                bound_clauses.append(c.clause_id)
            al = c.anchor_entity_ref.label if c.anchor_entity_ref else c.anchor_label
            if al:
                label_pairs.append((self.registry.resolve_label(al), norm_target))

        def _constraint_exists_expr(orig_idx: int, c: IntersectionConstraint) -> str:
            nonlocal reciprocity_applied
            nr = self.registry.resolve_rel(c.rel_type)
            avar = f"a_{orig_idx}"
            rvar = f"r_{orig_idx}"
            a_pat, a_conds, a_lbl = self._anchor_match_clause(avar, c, pb)
            dec = self.registry.infer_direction(
                nr, src_label=a_lbl, dst_label=norm_target, requested=c.direction
            )
            if dec.reciprocity_mode in ("FORCE_OUT", "UNDIRECTED_DISTINCT"):
                reciprocity_applied = True
            r_pat = _format_rel_pattern(rvar, nr, dec.direction)
            for ef in c.edge_filters:
                a_conds.append(self._compile_filter(rvar, ef, pb, rel_type=nr))
            return f"EXISTS {{ MATCH {a_pat}{r_pat}(t) WHERE {' AND '.join(a_conds)} }}"

        if not allow_soft_relaxation:
            # Hard m/m semi-join seeded strictly from lowest-degree anchor `indexed[0]`.
            _, idx0, c0 = indexed[0]
            nr0 = self.registry.resolve_rel(c0.rel_type)
            a0_seed, a0_pat, where_parts, a0_lbl = self._anchor_seed_clause("a0", c0, pb)
            dec0 = self.registry.infer_direction(
                nr0, src_label=a0_lbl, dst_label=norm_target, requested=c0.direction
            )
            if dec0.reciprocity_mode in ("FORCE_OUT", "UNDIRECTED_DISTINCT"):
                reciprocity_applied = True
            r0_pat = _format_rel_pattern("r0", nr0, dec0.direction)
            for ef in c0.edge_filters:
                where_parts.append(self._compile_filter("r0", ef, pb, rel_type=nr0))
            for tf in prop_filters:
                where_parts.append(self._compile_filter("t", tf, pb, label=norm_target))

            for _, orig_i, ci in indexed[1:]:
                where_parts.append(_constraint_exists_expr(orig_i, ci))

            m = len(constraints)
            p_k = pb.add(max(1, int(k)))
            full_mask = "[" + ", ".join("1" for _ in range(m)) + "]"
            where_str = f"WHERE {' AND '.join(where_parts)} " if where_parts else ""
            cypher = (
                f"{a0_seed}MATCH {a0_pat}{r0_pat}(t:{esc_target}) "
                f"{where_str}"
                f"RETURN DISTINCT elementId(t) AS element_id, t.{did_col} AS domain_id, "
                f"labels(t) AS labels, {m} AS matched_count, {full_mask} AS clause_mask "
                f"LIMIT {p_k}"
            )
            return CompiledQuery(
                cypher=cypher,
                params=pb.params,
                compilation_mode="ONLINE",
                reciprocity_applied=reciprocity_applied,
                soft_relaxation_used=False,
                uses_distinct=True,
                active_entity_refs=tuple(active_refs),
                active_rel_types=tuple(dict.fromkeys(active_rels)),
                bound_clause_ids=tuple(bound_clauses),
                active_label_pairs=tuple(dict.fromkeys(label_pairs)),
                has_attribute_filter=bool(prop_filters or any(c.edge_filters for c in constraints)),
            )

        # Soft-Hard Pigeonhole (m-1)/m relaxation seeded from at most the 2 lowest-degree anchors.
        m = len(constraints)
        seed_branches: list[tuple[float, int, IntersectionConstraint]] = [indexed[0]]
        if len(indexed) >= 2:
            deg1, idx1, c1 = indexed[1]
            # For m=2, never expand a massive hub second branch beyond max_branch_expand!
            if not (m == 2 and deg1 > float(max_branch_expand)):
                seed_branches.append((deg1, idx1, c1))

        p_branch_cap = pb.add(max(10, int(max_branch_expand)))
        union_parts: list[str] = []
        for b_num, (_, _, bc) in enumerate(seed_branches):
            bnr = self.registry.resolve_rel(bc.rel_type)
            b_seed, ba_pat, b_conds, ba_lbl = self._anchor_seed_clause(f"sa_{b_num}", bc, pb)
            bdec = self.registry.infer_direction(
                bnr, src_label=ba_lbl, dst_label=norm_target, requested=bc.direction
            )
            if bdec.reciprocity_mode in ("FORCE_OUT", "UNDIRECTED_DISTINCT"):
                reciprocity_applied = True
            br_pat = _format_rel_pattern(f"sr_{b_num}", bnr, bdec.direction)
            for ef in bc.edge_filters:
                b_conds.append(self._compile_filter(f"sr_{b_num}", ef, pb, rel_type=bnr))
            for tf in prop_filters:
                b_conds.append(self._compile_filter("t", tf, pb, label=norm_target))
            b_where = f"WHERE {' AND '.join(b_conds)} " if b_conds else ""
            union_parts.append(
                f"{b_seed}MATCH {ba_pat}{br_pat}(t:{esc_target}) "
                f"{b_where}"
                f"RETURN DISTINCT t LIMIT {p_branch_cap}"
            )

        seed_subquery = (
            f"CALL {{ {' UNION '.join(union_parts)} }}"
            if len(union_parts) > 1
            else f"CALL {{ {union_parts[0]} }}"
        )

        # Score exact coverage mask in original constraint order.
        mask_exprs = [
            f"CASE WHEN {_constraint_exists_expr(orig_i, c)} THEN 1 ELSE 0 END"
            for orig_i, c in enumerate(constraints)
        ]
        mask_list_expr = "[" + ", ".join(mask_exprs) + "]"
        sum_expr = " + ".join(mask_exprs)
        p_min_match = pb.add(max(1, m - 1))
        p_k = pb.add(max(1, int(k)))

        cypher = (
            f"{seed_subquery} "
            f"WITH DISTINCT t, {mask_list_expr} AS clause_mask, ({sum_expr}) AS matched_count "
            f"WHERE matched_count >= {p_min_match} "
            f"RETURN elementId(t) AS element_id, t.{did_col} AS domain_id, "
            f"labels(t) AS labels, matched_count, clause_mask "
            f"ORDER BY matched_count DESC, domain_id ASC LIMIT {p_k}"
        )
        return CompiledQuery(
            cypher=cypher,
            params=pb.params,
            compilation_mode="ONLINE",
            reciprocity_applied=reciprocity_applied,
            soft_relaxation_used=True,
            uses_distinct=True,
            active_entity_refs=tuple(active_refs),
            active_rel_types=tuple(dict.fromkeys(active_rels)),
            bound_clause_ids=tuple(bound_clauses),
            active_label_pairs=tuple(dict.fromkeys(label_pairs)),
            has_attribute_filter=bool(prop_filters or any(c.edge_filters for c in constraints)),
        )

    def compile_check_absence(
        self,
        *,
        source_entity_ref: EntityRef | None = None,
        source_element_ids: Sequence[str] = (),
        source_label: str | None = None,
        forbidden_rel: str,
        direction: DirectionArg = "AUTO",
        forbidden_target_label: str | None = None,
        forbidden_target_entity_ref: EntityRef | None = None,
        forbidden_target_element_ids: Sequence[str] = (),
        edge_filters: Sequence[PropertyFilter] = (),
        limit: int = 200,
    ) -> CompiledQuery:
        """Compile CHECK_ABSENCE using `NOT EXISTS { MATCH ... }` (AE3)."""
        norm_rel = self.registry.resolve_rel(forbidden_rel)
        eff_src_lbl = (
            self.registry.resolve_label(source_entity_ref.label)
            if source_entity_ref is not None
            else (self.registry.resolve_label(source_label) if source_label else None)
        )
        eff_tgt_lbl = (
            self.registry.resolve_label(forbidden_target_entity_ref.label)
            if forbidden_target_entity_ref is not None
            else (
                self.registry.resolve_label(forbidden_target_label)
                if forbidden_target_label
                else None
            )
        )
        dec = self.registry.infer_direction(
            norm_rel, src_label=eff_src_lbl, dst_label=eff_tgt_lbl, requested=direction
        )

        pb = _ParamBuilder()
        did_col = escape_cypher_identifier(self.domain_id_prop)
        src_lbl_part = f":{escape_cypher_identifier(eff_src_lbl)}" if eff_src_lbl else ""
        tgt_lbl_part = f":{escape_cypher_identifier(eff_tgt_lbl)}" if eff_tgt_lbl else ""

        outer_where: list[str] = []
        match_head = f"MATCH (n{src_lbl_part}) WHERE "
        if source_entity_ref is not None:
            outer_where.append(f"n.{did_col} = {pb.add(source_entity_ref.domain_id)}")
        elif source_element_ids:
            seed = element_id_seed("n", src_lbl_part, pb.add(unique_ids(source_element_ids)))
            match_head = f"{seed} AND "
        else:
            raise ValueError(
                "compile_check_absence requires source_entity_ref or source_element_ids"
            )

        inner_where: list[str] = []
        if forbidden_target_entity_ref is not None:
            inner_where.append(f"f.{did_col} = {pb.add(forbidden_target_entity_ref.domain_id)}")
        elif forbidden_target_element_ids:
            inner_where.append(f"elementId(f) IN {pb.add(list(forbidden_target_element_ids))}")
        for ef in edge_filters:
            inner_where.append(self._compile_filter("rf", ef, pb, rel_type=norm_rel))

        r_pat = _format_rel_pattern("rf", norm_rel, dec.direction)
        inner_where_str = f" WHERE {' AND '.join(inner_where)}" if inner_where else ""
        outer_where.append(f"NOT EXISTS {{ MATCH (n){r_pat}(f{tgt_lbl_part}){inner_where_str} }}")
        p_limit = pb.add(max(1, int(limit)))

        cypher = (
            f"{match_head}{' AND '.join(outer_where)} "
            f"RETURN elementId(n) AS element_id, n.{did_col} AS domain_id, labels(n) AS labels "
            f"LIMIT {p_limit}"
        )
        refs = tuple(r for r in (source_entity_ref, forbidden_target_entity_ref) if r is not None)
        return CompiledQuery(
            cypher=cypher,
            params=pb.params,
            compilation_mode="ONLINE",
            reciprocity_applied=dec.reciprocity_mode in ("FORCE_OUT", "UNDIRECTED_DISTINCT"),
            active_entity_refs=refs,
            active_rel_types=(norm_rel,),
            has_negation=True,
            has_attribute_filter=bool(edge_filters),
        )

    def compile_aggregate_project(self, spec: AggregatePlanSpec) -> CompiledQuery:
        """Compile Regime A PSJS-compatible single-query Cypher (with fallback detection) (KTD4).

        Guarantees:
        - All MATCH / OPTIONAL MATCH / WHERE clauses with explicit node/edge variables appear
          strictly BEFORE any `WITH ... AS ...` or `RETURN` so official `get_ps_cypher()` captures
          the complete provenance subgraph.
        - Symmetry-breaking `elementId(src) < elementId(dst)` inserted for unanchored symmetric
          pair counting (`rho >= 0.999` and neither endpoint anchored).
        - Multi-stage plans (`UNION`, `HAVING`, `chained_aggregations`) explicitly set
          `psjs_fallback_mode=True` while preserving exact `EX`.
        """
        if spec.compare is not None:
            return self._compile_comparison(spec, spec.compare)
        pb = _ParamBuilder()
        did_col = escape_cypher_identifier(self.domain_id_prop)
        norm_root_lbl = self.registry.resolve_label(spec.root_label)
        esc_root_lbl = escape_cypher_identifier(norm_root_lbl)

        psjs_fallback = bool(
            spec.is_union_plan
            or spec.match_any
            or spec.having_filters
            or spec.chained_aggregations
            or (spec.root_element_ids and spec.root_entity_ref is None)
        )

        reciprocity_applied = False
        symmetry_breaking = False
        active_refs: list[EntityRef] = []
        active_rels: list[str] = []
        label_pairs: list[tuple[str, str]] = []
        warnings: list[str] = []
        equality_bindings: list[tuple[str, str, Any]] = []

        # Track anchored variables to detect unanchored symmetric pair counting.
        anchored_vars: set[str] = set()
        var_labels: dict[str, str] = {spec.root_var: norm_root_lbl}
        hop_dst_labels: list[str | None] = []
        for hop in spec.hops:
            dst_lbl = (
                self.registry.resolve_label(hop.dst_entity_ref.label)
                if hop.dst_entity_ref is not None
                else (self.registry.resolve_label(hop.dst_label) if hop.dst_label else None)
            )
            hop_dst_labels.append(dst_lbl)
            if dst_lbl and not spec.match_any:
                var_labels.setdefault(hop.dst_var, dst_lbl)

        # Variables bound by the MATCH prefix; any other bare name a model writes in a
        # projection is a property of the target variable (never an undefined variable).
        bound_vars = {spec.root_var, *var_labels}
        if spec.match_any:
            self._check_match_any(spec)
        else:
            for hop in spec.hops:
                bound_vars.update((hop.src_var, hop.rel_var, hop.dst_var))
        target_var = spec.target_var
        if target_var not in bound_vars:
            # The default `n0` is unbound whenever the model renames root_var; the last
            # traversed node is the entity the projection is about.
            target_var = (
                spec.hops[-1].dst_var if spec.hops and not spec.match_any else spec.root_var
            )
            warnings.append(
                f"target_var {spec.target_var!r} is not a bound variable; using {target_var!r}"
            )
        agg_target = self._resolve_agg_target(spec, var_labels, bound_vars, target_var, warnings)

        def note_equalities(label: str | None, filters: Sequence[PropertyFilter]) -> None:
            for flt in filters:
                if label and flt.op in ("=", "IN"):
                    prop = self.registry.resolve_property(flt.prop, label=label)
                    equality_bindings.append((label, prop, flt.value))

        # One clause per MATCH keyword: [keyword, patterns, predicates, optional]. Cypher binds
        # a WHERE to the immediately preceding (OPTIONAL) MATCH, so a mandatory predicate
        # trailing an OPTIONAL MATCH would only null out the optional part.
        root_kw = "MATCH"
        clauses: list[tuple[str, list[str], list[str], bool]] = [
            (root_kw, [f"({spec.root_var}:{esc_root_lbl})"], [], False)
        ]
        binding_clause: dict[str, int] = {spec.root_var: 0}
        root_preds = clauses[0][2]
        # The same clauses for the artifact: [labels, edges, predicates, id sets, id order].
        recorded: list[dict[str, Any]] = [_empty_group({spec.root_var: norm_root_lbl})]
        any_of: list[PatternTest] = []
        absent: list[PatternTest] = []
        alternative_texts: list[tuple[str, str]] = []

        if spec.root_entity_ref is not None:
            active_refs.append(spec.root_entity_ref)
            anchored_vars.add(spec.root_var)
            root_preds.append(
                f"{spec.root_var}.{did_col} = {pb.add(spec.root_entity_ref.domain_id)}"
            )
            recorded[0]["where"].append(
                self._id_predicate(spec.root_var, spec.root_entity_ref.domain_id)
            )
        elif spec.root_element_ids:
            anchored_vars.add(spec.root_var)
            seed_var = f"{spec.root_var}_seed_eid"
            clauses[0] = (
                f"UNWIND {pb.add(unique_ids(spec.root_element_ids))} AS {seed_var} MATCH",
                clauses[0][1],
                root_preds,
                False,
            )
            root_preds.append(f"elementId({spec.root_var}) = {seed_var}")
            recorded[0]["id_in"][spec.root_var] = tuple(unique_ids(spec.root_element_ids))

        for flt in spec.root_filters:
            root_preds.append(self._compile_filter(spec.root_var, flt, pb, label=norm_root_lbl))
        note_equalities(norm_root_lbl, spec.root_filters)
        recorded[0]["where"].extend(
            self._predicates(spec.root_var, spec.root_filters, label=norm_root_lbl)
        )

        # All mandatory hops share ONE MATCH clause, so (as in gold Cypher patterns) two hops
        # never reuse the same relationship: 'X that share a Y with Z' excludes Z itself. A hop
        # whose node is aggregated keeps its own clause so the aggregate sees every neighbour.
        group_idx: int | None = None
        any_alternatives: list[str] = []
        grouped_vars = {gb.split(".", 1)[0] for gb in spec.group_by}
        for hop, dst_lbl in zip(spec.hops, hop_dst_labels, strict=True):
            nr = self.registry.resolve_rel(hop.rel_type)
            active_rels.append(nr)
            src_lbl = (
                self.registry.resolve_label(hop.src_label)
                if hop.src_label
                else var_labels.get(hop.src_var)
            )
            if src_lbl and dst_lbl:
                label_pairs.append((src_lbl, dst_lbl))

            dec = self.registry.infer_direction(
                nr, src_label=src_lbl, dst_label=dst_lbl, requested=hop.direction
            )
            if dec.reciprocity_mode in ("FORCE_OUT", "UNDIRECTED_DISTINCT"):
                reciprocity_applied = True
                if dec.note:
                    warnings.append(dec.note)

            r_pat = _format_rel_pattern(hop.rel_var, nr, dec.direction)
            dst_lbl_part = f":{escape_cypher_identifier(dst_lbl)}" if dst_lbl else ""
            pattern = f"({hop.src_var}){r_pat}({hop.dst_var}{dst_lbl_part})"

            hop_preds: list[str] = []
            if hop.dst_entity_ref is not None:
                active_refs.append(hop.dst_entity_ref)
                anchored_vars.add(hop.dst_var)
                hop_preds.append(
                    f"{hop.dst_var}.{did_col} = {pb.add(hop.dst_entity_ref.domain_id)}"
                )
            for ef in hop.edge_filters:
                hop_preds.append(self._compile_filter(hop.rel_var, ef, pb, rel_type=nr))
            for df in hop.dst_filters:
                hop_preds.append(self._compile_filter(hop.dst_var, df, pb, label=dst_lbl))
            note_equalities(dst_lbl, hop.dst_filters)
            hop_edge = EdgePattern(
                src=hop.src_var, rel=hop.rel_var, tgt=hop.dst_var, rel_type=nr,
                direction=dec.direction, tgt_label=dst_lbl,
            )
            hop_where = (
                *(
                    (self._id_predicate(hop.dst_var, hop.dst_entity_ref.domain_id),)
                    if hop.dst_entity_ref is not None else ()
                ),
                *self._predicates(hop.rel_var, hop.edge_filters, rel_type=nr),
                *self._predicates(hop.dst_var, hop.dst_filters, label=dst_lbl),
            )

            if spec.match_any:
                inner = f" WHERE {' AND '.join(hop_preds)}" if hop_preds else ""
                any_alternatives.append(f"EXISTS {{ MATCH {pattern}{inner} }}")
                any_of.append(PatternTest(edge=hop_edge, where=hop_where))
                alternative_texts.append((pattern, inner))
                continue

            id_less: list[tuple[str, str]] = []
            # Unanchored symmetric pair counting -> insert symmetry-breaking elementId(a) < b.
            if (
                dec.is_same_label_symmetric
                and dec.reciprocity_mode == "FORCE_OUT"
                and hop.src_var not in anchored_vars
                and hop.dst_var not in anchored_vars
                and spec.agg_fn in ("COUNT", "COUNT_DISTINCT")
            ):
                hop_preds.append(f"elementId({hop.src_var}) < elementId({hop.dst_var})")
                id_less.append((hop.src_var, hop.dst_var))
                symmetry_breaking = True

            # The counted leaf gets its own MATCH so the aggregate sees every neighbour; a
            # counted node in the middle of a chain stays in the shared pattern.
            counted = (
                agg_target is not None
                and hop.dst_var == agg_target
                and len(spec.hops) > 1
                and not any(h.src_var == hop.dst_var for h in spec.hops)
            )
            # 'X in Germany and how many terrorists each': a per-group COUNT of an unfiltered
            # leaf keeps groups with no such neighbour (count 0), as Cypher's OPTIONAL MATCH.
            optional = hop.optional or (
                counted
                and spec.agg_fn in ("COUNT", "COUNT_DISTINCT")
                and hop.src_var in grouped_vars
                and not hop.dst_filters
                and not hop.edge_filters
                and hop.dst_entity_ref is None
            )
            if optional and not hop.optional:
                warnings.append(
                    f"counted {hop.dst_var} per {hop.src_var} is OPTIONAL MATCH so groups "
                    "with none count 0"
                )
            joinable = (
                not optional
                and not counted
                and group_idx is not None
                and binding_clause.get(hop.src_var, 0) <= group_idx
            )
            if joinable:
                assert group_idx is not None
                clauses[group_idx][1].append(pattern)
                clauses[group_idx][2].extend(hop_preds)
                hop_idx = group_idx
            else:
                kw = "OPTIONAL MATCH" if optional else "MATCH"
                clauses.append((kw, [pattern], hop_preds, optional))
                hop_idx = len(clauses) - 1
                recorded.append(_empty_group({}, optional=optional))
                if group_idx is None and not optional and not counted:
                    group_idx = hop_idx
            recorded[hop_idx]["edges"].append(hop_edge)
            recorded[hop_idx]["where"].extend(hop_where)
            recorded[hop_idx]["id_less"].extend(id_less)
            binding_clause.setdefault(hop.dst_var, hop_idx)
            binding_clause.setdefault(hop.rel_var, hop_idx)

        if any_alternatives:
            root_preds.append("(" + " OR ".join(any_alternatives) + ")")

        # Negation (`NOT EXISTS`) placed in outer WHERE BEFORE any WITH/RETURN!
        for abs_c in spec.absence_constraints:
            nr = self.registry.resolve_rel(abs_c.forbidden_rel)
            active_rels.append(nr)
            src_lbl = (
                self.registry.resolve_label(abs_c.src_label)
                if abs_c.src_label
                else var_labels.get(abs_c.src_var)
            )
            tgt_lbl = (
                self.registry.resolve_label(abs_c.forbidden_target_entity_ref.label)
                if abs_c.forbidden_target_entity_ref is not None
                else (
                    self.registry.resolve_label(abs_c.forbidden_target_label)
                    if abs_c.forbidden_target_label
                    else None
                )
            )
            dec = self.registry.infer_direction(
                nr, src_label=src_lbl, dst_label=tgt_lbl, requested=abs_c.direction
            )
            r_pat = _format_rel_pattern("rf", nr, dec.direction)
            tgt_lbl_part = f":{escape_cypher_identifier(tgt_lbl)}" if tgt_lbl else ""
            inner_conds: list[str] = []
            if abs_c.forbidden_target_entity_ref is not None:
                active_refs.append(abs_c.forbidden_target_entity_ref)
                inner_conds.append(
                    f"f.{did_col} = {pb.add(abs_c.forbidden_target_entity_ref.domain_id)}"
                )
            elif abs_c.forbidden_target_element_ids:
                inner_conds.append(
                    f"elementId(f) IN {pb.add(list(abs_c.forbidden_target_element_ids))}"
                )
            for ef in abs_c.edge_filters:
                inner_conds.append(self._compile_filter("rf", ef, pb, rel_type=nr))
            inner_where = f" WHERE {' AND '.join(inner_conds)}" if inner_conds else ""
            ref = abs_c.forbidden_target_entity_ref
            absent.append(
                PatternTest(
                    edge=EdgePattern(
                        src=abs_c.src_var, rel="rf", tgt="f", rel_type=nr,
                        direction=dec.direction, tgt_label=tgt_lbl,
                    ),
                    where=(
                        *((self._id_predicate("f", ref.domain_id),) if ref is not None else ()),
                        *self._predicates("rf", abs_c.edge_filters, rel_type=nr),
                    ),
                    target_ids=(
                        tuple(abs_c.forbidden_target_element_ids)
                        if ref is None and abs_c.forbidden_target_element_ids else None
                    ),
                )
            )
            # Negation filters rows at the clause that binds its source variable.
            clauses[binding_clause.get(abs_c.src_var, 0)][2].append(
                f"NOT EXISTS {{ MATCH ({abs_c.src_var}){r_pat}(f{tgt_lbl_part}){inner_where} }}"
            )

        # Assemble prefix (ALL MATCH/OPTIONAL MATCH/WHERE strictly before WITH / UNWIND / RETURN).
        parts: list[str] = []
        if any(optional for *_, optional in clauses):
            for kw, patterns, preds, _ in clauses:
                parts.append(f"{kw} {', '.join(patterns)}")
                if preds:
                    parts.append("WHERE " + " AND ".join(preds))
        else:
            # All-mandatory plans: a single trailing WHERE is equivalent and keeps PSJS output
            # identical to the gold-style `MATCH ... MATCH ... WHERE ...` layout.
            parts.extend(f"{kw} {', '.join(patterns)}" for kw, patterns, _, _ in clauses)
            all_preds = [p for _, _, preds, _ in clauses for p in preds]
            if all_preds:
                parts.append("WHERE " + " AND ".join(all_preds))

        if spec.unwind_prop:
            uprop = self.registry.resolve_property(
                spec.unwind_prop, label=var_labels.get(target_var)
            )
            parts.append(
                f"UNWIND {target_var}.{escape_cypher_identifier(uprop)} AS unwind_item"
            )

        match_text = " ".join(parts)

        uses_distinct = False
        if spec.distinct_entity and not spec.group_by and spec.agg_fn is None:
            uses_distinct = True

        if spec.unwind_prop:
            bound_vars.add("unwind_item")

        columns: list[OutputColumn] = []

        def projection_item(name: str) -> str:
            if "." in name:
                vname, pname = name.split(".", 1)
                vprop = self.registry.resolve_property(pname, label=var_labels.get(vname))
                columns.append(OutputColumn(name=f"{vname}_{vprop}", var=vname, prop=vprop))
                return f"{vname}.{escape_cypher_identifier(vprop)} AS {vname}_{vprop}"
            if name in bound_vars:
                columns.append(OutputColumn(name=name, var=name))
                return name
            tprop = self.registry.resolve_property(name, label=var_labels.get(target_var))
            columns.append(OutputColumn(name=tprop, var=target_var, prop=tprop))
            return (
                f"{target_var}.{escape_cypher_identifier(tprop)} "
                f"AS {escape_cypher_identifier(tprop)}"
            )

        # Build projection / aggregation items.
        ret_items: list[str] = [projection_item(gb) for gb in spec.group_by]

        aggregate: Aggregate | None = None
        if spec.agg_fn is not None:
            assert agg_target is not None
            agg_expr_inner = agg_target
            agg_read: str | None = None
            if spec.agg_prop:
                aprop = self.registry.resolve_property(
                    spec.agg_prop, label=var_labels.get(agg_target)
                )
                # Counting an identity property counts entities: two nodes may share a name.
                if not (
                    spec.agg_fn in ("COUNT", "COUNT_DISTINCT")
                    and aprop in self._identity_props()
                ):
                    agg_expr_inner = f"{agg_target}.{escape_cypher_identifier(aprop)}"
                    agg_read = aprop

            if spec.agg_fn == "COUNT_DISTINCT":
                agg_call = f"count(DISTINCT {agg_expr_inner})"
                uses_distinct = True
            elif spec.agg_fn == "COUNT":
                agg_call = (
                    f"count(DISTINCT {agg_expr_inner})"
                    if spec.distinct_entity
                    else f"count({agg_expr_inner})"
                )
                uses_distinct = uses_distinct or spec.distinct_entity
            else:
                agg_call = f"{spec.agg_fn.lower()}({agg_expr_inner})"
            ret_items.append(f"{agg_call} AS {escape_cypher_identifier(spec.agg_alias)}")
            aggregate = Aggregate(
                fn=spec.agg_fn, name=spec.agg_alias, var=agg_target, prop=agg_read,
                distinct=spec.agg_fn == "COUNT_DISTINCT"
                or (spec.agg_fn == "COUNT" and spec.distinct_entity),
            )
        elif spec.return_fields:
            ret_items.extend(projection_item(rf) for rf in spec.return_fields)
        else:
            ret_items.append(f"{target_var}.{did_col} AS domain_id")
            columns.append(
                OutputColumn(name="domain_id", var=target_var, prop=self.domain_id_prop)
            )

        distinct: Literal["value", "node", "none"] = (
            "value" if uses_distinct and spec.agg_fn is None and not spec.having_filters
            else "none"
        )
        row_vars: tuple[str, ...] = ()
        if spec.having_filters:
            # HAVING requires WITH after aggregation -> explicit psjs_fallback_mode=True.
            parts.append("WITH " + ", ".join(ret_items))
            having_conds: list[str] = []
            for hf in spec.having_filters:
                # Filter directly against alias produced in WITH.
                alias = escape_cypher_identifier(hf.prop)
                pval = pb.add(hf.value)
                having_conds.append(f"{alias} {_CYPHER_COMPARISON.get(hf.op, hf.op)} {pval}")
            parts.append("WHERE " + " AND ".join(having_conds))
            alias_names = [item.split(" AS ")[-1].strip() for item in ret_items]
            parts.append("RETURN " + ", ".join(alias_names))
        elif (
            spec.distinct_rows == "node"
            and spec.distinct_entity
            and uses_distinct
            and spec.agg_fn is None
            and not spec.group_by
            and not spec.unwind_prop
        ):
            # One row per distinct combination of the nodes the answer projects (and sorts by).
            node_vars = [
                rf.split(".", 1)[0] if "." in rf else (rf if rf in bound_vars else target_var)
                for rf in spec.return_fields
            ] or [target_var]
            if spec.sort_by and "." in spec.sort_by:
                node_vars.append(spec.sort_by.split(".", 1)[0])
            keep = [escape_cypher_identifier(v) for v in dict.fromkeys(node_vars)]
            distinct, row_vars = "node", tuple(dict.fromkeys(node_vars))
            parts.append("WITH DISTINCT " + ", ".join(keep))
            parts.append("RETURN " + ", ".join(ret_items))
        else:
            dist_kw = "DISTINCT " if (uses_distinct and spec.agg_fn is None) else ""
            parts.append(f"RETURN {dist_kw}" + ", ".join(ret_items))

        sort: SortKey | None = None
        if spec.sort_by:
            down = spec.sort_dir == "DESC"
            output_aliases = {
                item.rsplit(" AS ", 1)[-1].strip().strip("`") for item in ret_items
            }
            if "." not in spec.sort_by:
                if spec.sort_by in output_aliases or spec.sort_by in bound_vars:
                    sort_expr = escape_cypher_identifier(spec.sort_by)
                    sort = (
                        SortKey(column=spec.sort_by, descending=down)
                        if spec.sort_by in output_aliases
                        else SortKey(var=spec.sort_by, descending=down)
                    )
                else:
                    tprop = self.registry.resolve_property(
                        spec.sort_by, label=var_labels.get(target_var)
                    )
                    sort_expr = f"{target_var}.{escape_cypher_identifier(tprop)}"
                    sort = SortKey(var=target_var, prop=tprop, descending=down)
            else:
                svar, sprop = spec.sort_by.split(".", 1)
                rprop = self.registry.resolve_property(sprop)
                sort_expr = f"{svar}.{escape_cypher_identifier(rprop)}"
                sort = SortKey(var=svar, prop=rprop, descending=down)
            parts.append(f"ORDER BY {sort_expr} {spec.sort_dir}")
        if spec.limit is not None:
            parts.append(f"LIMIT {pb.add(int(spec.limit))}")

        cypher = " ".join(parts)
        query = ExecutedQuery(
            groups=tuple(MatchGroup(**g) for g in recorded),
            any_of=tuple(any_of),
            absent=tuple(absent),
            unwind=(target_var, uprop) if spec.unwind_prop else None,
            columns=tuple(columns),
            aggregate=aggregate,
            distinct=distinct,
            row_vars=row_vars,
            having=tuple(
                ColumnPredicate(column=h.prop, op=h.op, value=h.value)
                for h in spec.having_filters
            ),
            sort=sort,
            limit=spec.limit,
        )
        return CompiledQuery(
            query=query,
            match_text=match_text,
            alternative_texts=tuple(alternative_texts),
            cypher=cypher,
            params=pb.params,
            compilation_mode="REGIME_A_FALLBACK" if psjs_fallback else "REGIME_A_PSJS",
            reciprocity_applied=reciprocity_applied,
            symmetry_breaking_applied=symmetry_breaking,
            psjs_fallback_mode=psjs_fallback,
            uses_distinct=uses_distinct,
            warnings=tuple(dict.fromkeys(warnings)),
            active_entity_refs=tuple(active_refs),
            active_rel_types=tuple(dict.fromkeys(active_rels)),
            bound_clause_ids=spec.bound_clause_ids,
            active_label_pairs=tuple(dict.fromkeys(label_pairs)),
            has_negation=bool(spec.absence_constraints),
            has_aggregation=spec.agg_fn is not None,
            has_attribute_filter=bool(
                spec.root_filters
                or any(h.edge_filters or h.dst_filters for h in spec.hops)
                or spec.having_filters
            ),
            has_value_filter=bool(
                spec.having_filters
                or any(
                    f.prop not in self._identity_props()
                    for f in (
                        *spec.root_filters,
                        *(f for h in spec.hops for f in (*h.edge_filters, *h.dst_filters)),
                    )
                )
            ),
            equality_bindings=tuple(equality_bindings),
        )

    def _compile_comparison(self, spec: AggregatePlanSpec, cmp: CompareSpec) -> CompiledQuery:
        """One property of two named nodes, as one `answer` row.

        `MATCH (n:L) WHERE n.name IN [A, B]` binds both nodes in the MATCH prefix (PSJS captures
        exactly the two compared nodes); the WITH then picks each side by name. A disconnected
        `MATCH (a:L), (b:L)` would be a CartesianProduct the sandbox rejects whenever `name` has
        no index (estimated rows = label size squared, observed 3570 on CypherBench).
        """
        pb = _ParamBuilder()
        label = self.registry.resolve_label(spec.root_label)
        prop = escape_cypher_identifier(self.registry.resolve_property(cmp.prop, label=label))
        name = escape_cypher_identifier("name")
        n, a, b = spec.root_var, f"{spec.root_var}_a", f"{spec.root_var}_b"
        pa, pb_ = pb.add(cmp.names[0]), pb.add(cmp.names[1])
        left, right = f"{a}.{prop}", f"{b}.{prop}"
        expr = {
            "DIFFERENCE": f"{left} - {right}",
            "EQUAL": f"{left} = {right}",
            "GREATER": f"CASE WHEN {left} > {right} THEN {a}.{name} ELSE {b}.{name} END",
            "LESS": f"CASE WHEN {left} < {right} THEN {a}.{name} ELSE {b}.{name} END",
        }[cmp.op]
        cypher = (
            f"MATCH ({n}:{escape_cypher_identifier(label)}) WHERE {n}.{name} IN [{pa}, {pb_}] "
            f"WITH collect({n}) AS pair "
            f"WITH [x IN pair WHERE x.{name} = {pa}][0] AS {a}, "
            f"[x IN pair WHERE x.{name} = {pb_}][0] AS {b} "
            f"WHERE {a} IS NOT NULL AND {b} IS NOT NULL "
            f"RETURN {expr} AS answer"
        )
        return CompiledQuery(
            query=ExecutedQuery(
                compare=Comparison(
                    label=label, names=(cmp.names[0], cmp.names[1]),
                    prop=self.registry.resolve_property(cmp.prop, label=label), op=cmp.op,
                )
            ),
            cypher=cypher,
            params=pb.params,
            compilation_mode="REGIME_A_PSJS",
            bound_clause_ids=spec.bound_clause_ids,
            active_label_pairs=(),
            has_aggregation=True,
            has_attribute_filter=True,
            has_value_filter=True,
            equality_bindings=tuple((label, "name", v) for v in cmp.names),
        )

    def _id_predicate(self, var: str, domain_id: DomainId) -> Predicate:
        return Predicate(var=var, prop=self.domain_id_prop, op="=", value=domain_id)

    def _identity_props(self) -> frozenset[str]:
        """Properties that identify an entity rather than describe it."""
        return frozenset({"name", self.domain_id_prop})

    @staticmethod
    def _check_match_any(spec: AggregatePlanSpec) -> None:
        """`match_any` hops are alternatives tested with EXISTS, so they bind no variables."""
        problems = [
            f"hop {h.dst_var!r} starts at {h.src_var!r}"
            for h in spec.hops
            if h.src_var != spec.root_var or h.optional
        ]
        hop_vars = {v for h in spec.hops for v in (h.dst_var, h.rel_var)}
        refs = [*spec.return_fields, *spec.group_by, spec.sort_by or "", spec.agg_var or ""]
        problems.extend(
            f"{ref!r} reads hop variable {ref.split('.', 1)[0]!r}"
            for ref in refs
            if ref.split(".", 1)[0] in hop_vars
        )
        if len(spec.hops) < 2:
            problems.append("match_any needs at least two alternative hops")
        if problems:
            raise SchemaRepairError(
                error_code="INVALID_MATCH_ANY",
                invalid_symbol="match_any",
                message=(
                    "match_any=true treats each hop as an alternative (root qualifies when ANY "
                    f"hop exists): every hop must start at root {spec.root_var!r} and only root "
                    f"properties can be returned ({'; '.join(problems)})."
                ),
            )

    def _resolve_agg_target(
        self,
        spec: AggregatePlanSpec,
        var_labels: dict[str, str],
        bound_vars: set[str],
        target_var: str,
        warnings: list[str],
    ) -> str | None:
        """Variable an aggregate ranges over; rejects aggregates over a single grouped node.

        `group_by=['v.name']` puts every `v` in its own group, so aggregating `v` itself is
        degenerate (COUNT is always 1, MIN/MAX are the row's own value). An alias-like
        `agg_var` falls back to an ungrouped, unanchored variable that has `agg_prop`.
        """
        if spec.agg_fn is None:
            return None
        identity = self._identity_props()
        grouped: set[str] = set()
        for gb in spec.group_by:
            if "." in gb:
                var, prop = gb.split(".", 1)
                if prop in identity:
                    grouped.add(var)
            elif gb in bound_vars:
                grouped.add(gb)
            elif gb in identity:
                grouped.add(target_var)

        anchored = {spec.root_var} if (
            spec.root_entity_ref is not None
            or any(f.op == "=" and f.prop in identity for f in spec.root_filters)
        ) else set()
        for hop in spec.hops:
            if hop.dst_entity_ref is not None or any(
                f.op == "=" and f.prop in identity for f in hop.dst_filters
            ):
                anchored.add(hop.dst_var)

        def has_prop(var: str) -> bool:
            if var not in var_labels:
                return False
            if not spec.agg_prop:
                return True
            try:
                self.registry.resolve_property(spec.agg_prop, label=var_labels[var])
            except SchemaRepairError:
                return False
            return True

        def degenerate(var: str) -> SchemaRepairError:
            prop = f".{spec.agg_prop}" if spec.agg_prop else ""
            return SchemaRepairError(
                error_code="DEGENERATE_AGGREGATION",
                invalid_symbol=",".join(spec.group_by),
                message=(
                    f"group_by {list(spec.group_by)} puts every {var!r} in its own group, so "
                    f"{spec.agg_fn}({var}{prop}) is computed over a single node. For 'which "
                    f"item has the lowest/highest P' drop agg_fn and use sort_by='{var}.P' "
                    "with sort_dir and limit=1; for one overall value (lowest, highest, "
                    "average, how many) remove group_by and return only the aggregate."
                ),
            )

        if spec.agg_var is not None and spec.agg_var in bound_vars:
            if spec.agg_var in grouped:
                raise degenerate(spec.agg_var)
            if (
                grouped
                and spec.agg_var in anchored
                and spec.agg_fn in ("COUNT", "COUNT_DISTINCT")
            ):
                # One named node per group: the count is always 0 or 1.
                raise degenerate(spec.agg_var)
            return spec.agg_var
        if (
            target_var not in grouped
            and not (grouped and target_var in anchored)
            and has_prop(target_var)
        ):
            # A named target in a grouped count is one node per group (0 or 1), never the
            # counted collection.
            chosen = target_var
        else:
            order = [h.dst_var for h in reversed(spec.hops)] + [spec.root_var]
            fallback = next(
                (v for v in order if v not in grouped and v not in anchored and has_prop(v)),
                None,
            )
            if fallback is None:
                raise degenerate(target_var)
            chosen = fallback
        if spec.agg_var is not None or chosen != target_var:
            warnings.append(f"agg_var {spec.agg_var!r} is not a bound variable; using {chosen!r}")
        return chosen
