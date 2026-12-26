"""Flat 11-operator CISC schema registry with R13 ablation gating and OpenAI tool schemas (U4)."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from witness_rag.compiler.ast_compiler import (
    AbsenceConstraintSpec,
    AggFn,
    AggregatePlanSpec,
    CompareSpec,
    DirectionArg,
    PropertyFilter,
    TraversalHopSpec,
)
from witness_rag.contracts.clauses import (
    ALL_OPERATORS as ALL_OPERATORS,
)
from witness_rag.contracts.clauses import (
    DomainId,
    EntityRef,
    OperatorName,
    PlanRevision,
)


class OperatorDisabledError(ValueError):
    """Raised/returned when an agent invokes an operator disabled for R13 ablation."""

    def __init__(self, operator: str, enabled_operators: tuple[str, ...] = ()) -> None:
        self.error_code = "OPERATOR_DISABLED"
        self.operator = operator
        self.enabled_operators = enabled_operators
        super().__init__(
            f"Operator '{operator}' is disabled in this configuration. "
            f"Enabled operators: {list(enabled_operators)}"
        )

    def to_feedback_dict(self) -> dict[str, object]:
        return {
            "error_code": self.error_code,
            "operator": self.operator,
            "message": str(self),
            "enabled_operators": list(self.enabled_operators),
        }


class _BaseOperatorInput(BaseModel):
    """Shared base for all 11 flat CISC operator parameter models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_revision: PlanRevision | None = Field(
        default=None,
        description="Optional monotonic plan revision attached to this step (0 extra steps).",
    )
    # Clause tags are accepted on every operator (models attach them everywhere); operators
    # that bind evidence redeclare the field with the same type.
    clause_ids: tuple[str, ...] = Field(default=())

    @model_validator(mode="before")
    @classmethod
    def _clamp_limit_to_cap(cls, data: Any) -> Any:
        """Clamp an over-cap `limit` to the operator's cap instead of rejecting the call."""
        if not isinstance(data, dict):
            return data
        limit = data.get("limit")
        field = cls.model_fields.get("limit")
        if field is None or isinstance(limit, bool) or not isinstance(limit, int):
            return data
        caps = [m.le for m in field.metadata if getattr(m, "le", None) is not None]
        if caps and limit > min(caps):
            return {**data, "limit": min(caps)}
        return data


class SchemaInspectInput(_BaseOperatorInput):
    """Inspect graph schema labels, properties, relationship triples, and reciprocity stats."""

    focus_labels: tuple[str, ...] = Field(default=())
    focus_rels: tuple[str, ...] = Field(default=())
    include_enum_samples: bool = True


class SampleValuesInput(_BaseOperatorInput):
    """Sample frequent property values for a node label with optional prefix filter."""

    label: str = Field(min_length=1)
    prop: str = Field(min_length=1)
    prefix: str | None = None
    limit: int = Field(default=20, ge=1, le=100)


class AnchorSearchInput(_BaseOperatorInput):
    """Search for anchor entities using BM25, dense vectors, Field-Aware RRF, or exact props."""

    query_text: str = ""
    mode: Literal["bm25", "dense", "hybrid_rrf", "exact_prop"] = "hybrid_rrf"
    field_scope: Literal["identity", "context", "both"] = "both"
    labels: tuple[str, ...] = Field(default=())
    prop_filters: tuple[PropertyFilter, ...] = Field(default=())
    k: int = Field(default=25, ge=1, le=200)
    clause_ids: tuple[str, ...] = Field(default=())

    @model_validator(mode="after")
    def _validate_mode_requirements(self) -> AnchorSearchInput:
        if self.mode == "exact_prop":
            if not self.labels:
                raise ValueError("ANCHOR_SEARCH(mode='exact_prop') requires at least one label")
            if not self.prop_filters:
                raise ValueError("ANCHOR_SEARCH(mode='exact_prop') requires prop_filters")
        elif not self.query_text.strip():
            raise ValueError(f"ANCHOR_SEARCH(mode='{self.mode}') requires non-empty query_text")
        return self


class TypedExpandInput(_BaseOperatorInput):
    """Traverse typed edges from a PoolHandle or pinned EntityRef with hub protection."""

    source_handle: str | None = None
    source_entity_ref: EntityRef | None = None
    rel_type: str = Field(min_length=1)
    direction: DirectionArg = "AUTO"
    source_label: str | None = None
    target_label: str | None = None
    max_hops: int = Field(default=1, ge=1, le=3)
    edge_filters: tuple[PropertyFilter, ...] = Field(default=())
    target_filters: tuple[PropertyFilter, ...] = Field(default=())
    limit: int = Field(default=25, ge=1, le=500)
    clause_ids: tuple[str, ...] = Field(default=())

    @model_validator(mode="after")
    def _require_source(self) -> TypedExpandInput:
        if self.source_handle is None and self.source_entity_ref is None:
            raise ValueError("TYPED_EXPAND requires either source_handle or source_entity_ref")
        return self


class PatternIntersectConstraintInput(BaseModel):
    """Single anchor constraint for PATTERN_INTERSECT referencing a handle or EntityRef."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    clause_id: str | None = None
    anchor_handle: str | None = None
    anchor_entity_ref: EntityRef | None = None
    anchor_label: str | None = None
    rel_type: str = Field(min_length=1)
    direction: DirectionArg = "AUTO"
    edge_filters: tuple[PropertyFilter, ...] = Field(default=())

    @model_validator(mode="after")
    def _require_anchor(self) -> PatternIntersectConstraintInput:
        if self.anchor_handle is None and self.anchor_entity_ref is None:
            raise ValueError(
                "PatternIntersectConstraintInput requires anchor_handle or anchor_entity_ref"
            )
        return self


class PatternIntersectInput(_BaseOperatorInput):
    """Multi-anchor server-side intersection (auto soft-relaxation strictly from output_mode)."""

    constraints: tuple[PatternIntersectConstraintInput, ...] = Field(min_length=2, max_length=4)
    target_label: str = Field(min_length=1)
    prop_filters: tuple[PropertyFilter, ...] = Field(default=())
    k: int = Field(default=25, ge=1, le=500)
    max_branch_expand: int = Field(default=500, ge=10, le=5000)
    clause_ids: tuple[str, ...] = Field(default=())


class SetCombineInput(_BaseOperatorInput):
    """Perform deterministic INTERSECT, UNION, or DIFF across existing PoolHandles."""

    op: Literal["INTERSECT", "UNION", "DIFF"]
    handles: tuple[str, ...] = Field(min_length=2)
    limit: int = Field(default=200, ge=1, le=1000)
    clause_ids: tuple[str, ...] = Field(default=())


class CheckAbsenceInput(_BaseOperatorInput):
    """Filter candidates via NOT EXISTS and emit AbsenceCertificates into WorkingMemory."""

    source_handle: str | None = None
    source_entity_ref: EntityRef | None = None
    source_label: str | None = None
    forbidden_rel: str = Field(min_length=1)
    direction: DirectionArg = "AUTO"
    forbidden_target_label: str | None = None
    forbidden_target_handle: str | None = None
    forbidden_target_entity_ref: EntityRef | None = None
    edge_filters: tuple[PropertyFilter, ...] = Field(default=())
    clause_id: str = Field(default="absence", min_length=1)
    limit: int = Field(default=200, ge=1, le=1000)

    @model_validator(mode="after")
    def _require_source(self) -> CheckAbsenceInput:
        if self.source_handle is None and self.source_entity_ref is None:
            raise ValueError("CHECK_ABSENCE requires either source_handle or source_entity_ref")
        return self


class AggregateProjectInput(_BaseOperatorInput):
    """Compile and execute a Regime A PSJS/fallback tabular or aggregate projection."""

    plan_spec: AggregatePlanSpec | None = None
    source_handle: str | None = None
    root_var: str = "n0"
    root_label: str | None = None
    root_entity_ref: EntityRef | None = None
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
    is_union_plan: bool = False
    # 'either A or B' over different relations: root qualifies when ANY hop exists.
    match_any: bool = False
    chained_aggregations: bool = False
    # 'which had more P, A or B' / 'difference in P between A and B' / 'same P?': two named
    # root_label nodes compared on one property; no hops or agg_fn needed.
    compare: CompareSpec | None = None
    clause_ids: tuple[str, ...] = Field(default=())

    @model_validator(mode="after")
    def _require_spec_or_root_label(self) -> AggregateProjectInput:
        if self.plan_spec is None and not self.root_label:
            raise ValueError("AGGREGATE_PROJECT requires either plan_spec or root_label")
        return self


class InspectNodesInput(_BaseOperatorInput):
    """Hydrate node properties via NodeByElementIdSeek and optional ReviewSidecarStore."""

    handle: str | None = None
    entity_refs: tuple[EntityRef, ...] = Field(default=())
    domain_ids: tuple[DomainId, ...] = Field(default=())
    element_ids: tuple[str, ...] = Field(default=())
    fields: tuple[str, ...] | None = None
    query_terms: tuple[str, ...] = Field(default=())
    include_sidecar_text: bool = True
    limit: int = Field(default=10, ge=1, le=50)
    max_snippet_chars: int = Field(default=400, ge=50, le=2000)

    @model_validator(mode="after")
    def _require_targets(self) -> InspectNodesInput:
        if (
            self.handle is None
            and not self.entity_refs
            and not self.domain_ids
            and not self.element_ids
        ):
            raise ValueError(
                "INSPECT_NODES requires handle, entity_refs, domain_ids, or element_ids"
            )
        return self


class ScoreSemanticInput(_BaseOperatorInput):
    """Score a candidate pool in O(|C|) via disk-backed multi-field float16 vectors."""

    handle: str = Field(min_length=1)
    query_text: str = Field(min_length=1)
    field_scope: Literal["identity", "context", "both"] = "both"
    identity_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    context_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=500)
    clause_ids: tuple[str, ...] = Field(default=())


class SubmitWitnessInput(_BaseOperatorInput):
    """Submit final handle/plan for ClauseVerifier and WitnessClose (NO output_mode per R8!)."""

    target_handle: str | None = None
    claimed_clause_ids: tuple[str, ...] = Field(default=())
    rationale: str = ""
    compiled_plan_spec: AggregatePlanSpec | None = None
    answer_fields: tuple[str, ...] = Field(default=())
    empty_verified: bool = False
    spot_check_ack_hash: str | None = Field(
        default=None,
        description="Acknowledgment hash returned by 1-Row Spot-Check handshake (U5).",
    )
    reasoning_summary: str = ""

    @model_validator(mode="before")
    @classmethod
    def _drop_foreign_spec_keys(cls, data: Any) -> Any:
        """Models copy the whole AGGREGATE_PROJECT call (source_handle, clause_ids, ...) into
        compiled_plan_spec; keep only the AggregatePlanSpec fields. A spec without root_label
        (e.g. {'limit': 500} copied from earlier calls) cannot be a plan: drop it, so a
        submission with a target_handle still goes through (no target -> the usual error)."""
        if isinstance(data, dict) and isinstance(data.get("compiled_plan_spec"), dict):
            spec = data["compiled_plan_spec"]
            allowed = AggregatePlanSpec.model_fields
            kept = {k: v for k, v in spec.items() if k in allowed}
            data = {**data, "compiled_plan_spec": kept if kept.get("root_label") else None}
        return data

    @model_validator(mode="after")
    def _validate_target_or_empty(self) -> SubmitWitnessInput:
        if (
            not self.empty_verified
            and self.target_handle is None
            and self.compiled_plan_spec is None
        ):
            raise ValueError(
                "SUBMIT_WITNESS requires target_handle, compiled_plan_spec, or empty_verified=True"
            )
        return self


OperatorInputModel = (
    SchemaInspectInput
    | SampleValuesInput
    | AnchorSearchInput
    | TypedExpandInput
    | PatternIntersectInput
    | SetCombineInput
    | CheckAbsenceInput
    | AggregateProjectInput
    | InspectNodesInput
    | ScoreSemanticInput
    | SubmitWitnessInput
)

OPERATOR_INPUT_MODELS: dict[OperatorName, type[BaseModel]] = {
    OperatorName.SCHEMA_INSPECT: SchemaInspectInput,
    OperatorName.SAMPLE_VALUES: SampleValuesInput,
    OperatorName.ANCHOR_SEARCH: AnchorSearchInput,
    OperatorName.TYPED_EXPAND: TypedExpandInput,
    OperatorName.PATTERN_INTERSECT: PatternIntersectInput,
    OperatorName.SET_COMBINE: SetCombineInput,
    OperatorName.CHECK_ABSENCE: CheckAbsenceInput,
    OperatorName.AGGREGATE_PROJECT: AggregateProjectInput,
    OperatorName.INSPECT_NODES: InspectNodesInput,
    OperatorName.SCORE_SEMANTIC: ScoreSemanticInput,
    OperatorName.SUBMIT_WITNESS: SubmitWitnessInput,
}

OPERATOR_DESCRIPTIONS: dict[OperatorName, str] = {
    OperatorName.SCHEMA_INSPECT: (
        "Inspect graph labels, properties, relationship triples, reciprocity rho, and enum samples."
    ),
    OperatorName.SAMPLE_VALUES: (
        "Sample top representative property values for a label with optional prefix filter."
    ),
    OperatorName.ANCHOR_SEARCH: (
        "Find seed nodes; returns a new PoolHandle (p_k) and pinned EntityRefs when unambiguous. "
        "mode='hybrid_rrf' (default), 'bm25' or 'dense' REQUIRE query_text (names/keywords). "
        "mode='exact_prop' REQUIRES labels and prop_filters, e.g. "
        "[{\"prop\": \"name\", \"op\": \"=\", \"value\": \"APOA1\"}]; use only "
        "property names listed in the schema. Use labels to restrict node types."
    ),
    OperatorName.TYPED_EXPAND: (
        "Expand typed edges from a PoolHandle or pinned EntityRef with automatic reciprocity "
        "handling and hub-explosion protection."
    ),
    OperatorName.PATTERN_INTERSECT: (
        "Server-side multi-anchor intersection across 2..4 constraints; automatically orders by "
        "lowest degree and applies soft relaxation only in RANKED_ENTITIES mode."
    ),
    OperatorName.SET_COMBINE: (
        "Combine two or more existing PoolHandles using INTERSECT, UNION, or DIFF."
    ),
    OperatorName.CHECK_ABSENCE: (
        "Filter candidates with NOT EXISTS and record formal AbsenceCertificates."
    ),
    OperatorName.AGGREGATE_PROJECT: (
        "Compile and run a Regime A tabular projection, grouping, COUNT/AVG/SUM/MIN/MAX, "
        "or ORDER BY ... LIMIT query returning a ScalarOrTableHandle."
    ),
    OperatorName.INSPECT_NODES: (
        "Inspect bounded node properties and query-focused text snippets (including sidecar "
        "reviews) via NodeByElementIdSeek with vectors >128 dims stripped."
    ),
    OperatorName.SCORE_SEMANTIC: (
        "Score candidates in an existing PoolHandle via multi-field float16 cosine similarity."
    ),
    OperatorName.SUBMIT_WITNESS: (
        "Submit the target handle or compiled plan to ClauseVerifier and WitnessClose. "
        "Supports spot_check_ack_hash for 1-Row Spot-Check confirmation."
    ),
}


# `plan_revision` is accepted by every operator. Its full pydantic schema (Clause, ClauseUpdate,
# EntityRef, enums) cost ~900 tokens per tool; the arguments are still fully validated by
# ToolCallParser, so the model only needs a compact description.
PLAN_REVISION_COMPACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Omit unless the plan must change. "
        "{reason: str, add_clauses: [{clause_id, type: ANCHOR_ENTITY|"
        "STRUCTURAL_REL|ATTRIBUTE_PREDICATE|NEGATION_ABSENCE|AGGREGATION_ORDER|SEMANTIC_TEXT, "
        "mode: HARD|SOFT, target_role, description}], update_clauses: [{clause_id, "
        "target_role?, description?, mode?}]}. A HARD clause can never become SOFT."
    ),
}


PLAN_SPEC_COMPACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Optional object with the same fields as the flat AGGREGATE_PROJECT arguments; "
        "prefer the flat arguments."
    ),
}


def compact_tool_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """Shrink a pydantic JSON schema for LLM tool calling without changing what is valid.

    Drops `title` keys, empty/null/false defaults, `additionalProperties: false` and
    `minLength: 1` (the parser still enforces them), unwraps `anyOf: [X, null]` for optional fields,
    replaces `plan_revision` with a compact description, and prunes unreferenced `$defs`.
    """

    def _clean(node: Any) -> Any:
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for key, val in node.items():
                if key == "title" or (
                    key == "default" and (val is None or val is False or val == [])
                ):
                    continue
                if key == "additionalProperties" and val is False:
                    continue  # enforced by the pydantic parser (extra="forbid")
                if key == "minLength" and val == 1:
                    continue  # non-empty strings: enforced by the parser (~200 tokens/turn)
                out[key] = _clean(val)
            any_of = out.get("anyOf")
            if isinstance(any_of, list) and len(any_of) == 2 and {"type": "null"} in any_of:
                inner = next(x for x in any_of if x != {"type": "null"})
                rest = {k: v for k, v in out.items() if k != "anyOf"}
                out = {**inner, **rest}
            return out
        if isinstance(node, list):
            return [_clean(v) for v in node]
        return node

    compact: dict[str, Any] = _clean(schema)
    props = compact.get("properties", {})
    if "plan_revision" in props:
        # Last, so models fill the operator arguments first and rarely add a revision.
        props.pop("plan_revision")
        props["plan_revision"] = dict(PLAN_REVISION_COMPACT_SCHEMA)
    for nested in ("plan_spec", "compiled_plan_spec"):
        if nested in props:
            # Duplicates the flat AGGREGATE_PROJECT arguments field-for-field.
            props[nested] = dict(PLAN_SPEC_COMPACT_SCHEMA)

    defs = compact.get("$defs")
    if isinstance(defs, dict):
        # Iteratively keep only definitions still reachable from the parameters.
        reachable: set[str] = set()
        frontier = [json.dumps({k: v for k, v in compact.items() if k != "$defs"})]
        while frontier:
            text = frontier.pop()
            for name, body in defs.items():
                if name not in reachable and f"#/$defs/{name}" in text:
                    reachable.add(name)
                    frontier.append(json.dumps(body))
        kept = {k: v for k, v in defs.items() if k in reachable}
        if kept:
            compact["$defs"] = kept
        else:
            compact.pop("$defs")
    return compact


class OperatorRegistry:
    """Registry of the 11 CISC operators supporting R13 ablation hiding and validation."""

    def __init__(
        self,
        enabled_operators: Collection[OperatorName | str] | None = None,
    ) -> None:
        if enabled_operators is None:
            self._enabled: tuple[OperatorName, ...] = ALL_OPERATORS
        else:
            parsed: list[OperatorName] = []
            for raw in enabled_operators:
                op = raw if isinstance(raw, OperatorName) else OperatorName(str(raw))
                if op not in parsed:
                    parsed.append(op)
            self._enabled = tuple(parsed)
        self._enabled_set: frozenset[OperatorName] = frozenset(self._enabled)

    @property
    def enabled_operators(self) -> tuple[OperatorName, ...]:
        return self._enabled

    def is_enabled(self, op: OperatorName | str) -> bool:
        try:
            op_enum = op if isinstance(op, OperatorName) else OperatorName(str(op))
        except ValueError:
            return False
        return op_enum in self._enabled_set

    def resolve_operator(self, op: OperatorName | str) -> OperatorName:
        op_enum = op if isinstance(op, OperatorName) else OperatorName(str(op))
        if op_enum not in self._enabled_set:
            raise OperatorDisabledError(
                op_enum.value,
                enabled_operators=tuple(o.value for o in self._enabled),
            )
        return op_enum

    def require_enabled(self, op: OperatorName | str) -> OperatorName:
        """Return resolved OperatorName or raise OperatorDisabledError if disabled."""
        return self.resolve_operator(op)

    def validate_call(
        self,
        op: OperatorName | str,
        raw_args: Mapping[str, Any] | BaseModel,
    ) -> tuple[OperatorName, BaseModel]:
        """Enforce enabled_operators gate and parse arguments into the operator's Pydantic model."""
        op_enum = self.resolve_operator(op)
        model_cls = OPERATOR_INPUT_MODELS[op_enum]
        if isinstance(raw_args, model_cls):
            return op_enum, raw_args
        if isinstance(raw_args, BaseModel):
            return op_enum, model_cls.model_validate(raw_args.model_dump())
        return op_enum, model_cls.model_validate(dict(raw_args))

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Generate OpenAI-compatible JSON function tool schemas for enabled operators only."""
        tools: list[dict[str, Any]] = []
        for op in self._enabled:
            model_cls = OPERATOR_INPUT_MODELS[op]
            schema = compact_tool_parameters(model_cls.model_json_schema())
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": op.value,
                        "description": OPERATOR_DESCRIPTIONS[op],
                        "parameters": schema,
                    },
                }
            )
        return tools

    def get_openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Alias returning OpenAI-compatible tool schemas for enabled operators only."""
        return self.get_tool_schemas()
