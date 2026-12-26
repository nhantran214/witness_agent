"""Compact 11-Operator CISC Executor with trajectory memoization and progressive disclosure (U4).

Separates rich internal execution records (`OperatorExecutionResult` -> `Workspace`/`ProvenanceDAG`)
from token-bounded progressive-disclosure LLM observations (`ObservationBuilder`).
"""

from __future__ import annotations

import hashlib
import json
import operator
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from witness_rag.compiler.ast_compiler import (
    AggregatePlanSpec,
    AstCypherCompiler,
    CompiledQuery,
    IntersectionConstraint,
    PropertyFilter,
    element_id_seed,
    unique_ids,
)
from witness_rag.compiler.sandbox import SandboxViolationError
from witness_rag.contracts.clauses import (
    ClausePlan,
    DomainId,
    EntityRef,
    OperatorName,
    OutputMode,
    PlanRevision,
)
from witness_rag.contracts.cues import has_aggregation_cue, has_distinct_value_cue
from witness_rag.contracts.trace import OperatorStepRecord
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    GroupWitness,
    OptimalityCertificate,
    WitnessEdge,
    WitnessNode,
)
from witness_rag.ingest.stark_loader import ReviewSidecarStore
from witness_rag.memory.workspace import (
    PoolDigest,
    PoolEntry,
    StateDigest,
    TableDigest,
    Workspace,
)
from witness_rag.neo4j.client import QueryExecutionResult
from witness_rag.neo4j.schema_registry import (
    SchemaRepairError,
    SchemaSymbolRegistry,
    escape_cypher_identifier,
)
from witness_rag.operators.ast_repair import (
    aggregate_sort_refs,
    ast_repair_v3,
    ast_repair_v4,
    count_of_named_entity_property,
    dedupe_return_fields,
    either_or_to_match_any,
    fold_attribute_hops,
    has_count_cue,
    implicit_group_keys,
    relationship_filters_to_hops,
    rewrite_degenerate_aggregation,
    split_qualified_agg_prop,
    superlative_one,
    unwind_scalar,
)
from witness_rag.operators.ast_repair_v5 import (
    date_literals,
    relocate_name_filter,
    twin_answer,
)
from witness_rag.operators.gazetteer import NameGazetteer, build_gazetteer
from witness_rag.operators.observation import (
    ObservationBuilder,
    extract_keyword_snippet,
    sanitize_node_properties,
    wrap_untrusted_graph_data,
)
from witness_rag.operators.registry import (
    AggregateProjectInput,
    AnchorSearchInput,
    CheckAbsenceInput,
    InspectNodesInput,
    OperatorDisabledError,
    OperatorRegistry,
    PatternIntersectInput,
    SampleValuesInput,
    SchemaInspectInput,
    ScoreSemanticInput,
    SetCombineInput,
    SubmitWitnessInput,
    TypedExpandInput,
)
from witness_rag.vector.protocol import Embedder, VectorChannel, VectorHit, VectorStore

_RRF_K = 60.0
_IDENTITY_WEIGHT = 0.6
_CONTEXT_WEIGHT = 0.4


@runtime_checkable
class GraphQueryClient(Protocol):
    """Protocol satisfied by ReadOnlyNeo4jClient and InMemoryMicroGraphClient."""

    def execute_compiled(
        self,
        compiled: CompiledQuery,
        *,
        timeout_s: float | None = None,
        max_rows: int | None = None,
    ) -> QueryExecutionResult: ...

    def execute_read_safe(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        max_rows: int | None = None,
        retry: bool = True,
    ) -> QueryExecutionResult: ...

    def hydrate_nodes_by_element_ids(
        self,
        element_ids: Sequence[str],
        *,
        fields: Sequence[str] | None = None,
        timeout_s: float | None = None,
    ) -> QueryExecutionResult: ...


class WitnessSubmissionPayload(BaseModel):
    """Structured SUBMIT_WITNESS payload handed to U5 ClauseVerifier and U6 Orchestrator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_handle: str | None = None
    claimed_clause_ids: tuple[str, ...] = Field(default=())
    rationale: str = ""
    reasoning_summary: str = ""
    answer_fields: tuple[str, ...] = Field(default=())
    empty_verified: bool = False
    spot_check_ack_hash: str | None = None
    compiled_plan_spec: AggregatePlanSpec | None = None
    compiled_psjs_cypher: str | None = None
    psjs_fallback_mode: bool = False


_SCHEMA_ERROR_HINTS = {
    # AST-shape errors: the message already says how to rewrite the single call.
    "DEGENERATE_AGGREGATION": "Rewrite this one AGGREGATE_PROJECT call as the error describes.",
    "INVALID_MATCH_ANY": "Rewrite this one AGGREGATE_PROJECT call as the error describes.",
}


@dataclass(frozen=True)
class OperatorExecutionResult:
    """Structured internal execution record stored in WorkingMemory / ProvenanceDAG."""

    operator: OperatorName
    ok: bool
    workspace: Workspace
    output_handle: str | None = None
    parent_handles: tuple[str, ...] = ()
    pinned_entities: tuple[EntityRef, ...] = ()
    absence_certificates: tuple[AbsenceCertificate, ...] = ()
    captured_nodes: tuple[WitnessNode, ...] = ()
    captured_edges: tuple[WitnessEdge, ...] = ()
    compiled_query: CompiledQuery | None = None
    compiled_psjs_cypher: str | None = None
    psjs_fallback_mode: bool = False
    raw_rows: tuple[dict[str, Any], ...] = ()
    total_matched: int = 0
    truncated: bool = False
    observed_degree: int | None = None
    hub_explosion_warning: bool = False
    repeated_noop_warning: bool = False
    memoized: bool = False
    error_code: str | None = None
    error_message: str | None = None
    repair_suggestions: tuple[str, ...] = ()
    repair_hint: str | None = None
    anchor_degree_diagnostics: tuple[dict[str, Any], ...] = ()
    payload_lines: tuple[str, ...] = ()
    extra_notes: tuple[str, ...] = ()
    db_latency_ms: float = 0.0
    vector_latency_ms: float = 0.0
    plan_revision: PlanRevision | None = None
    submission_payload: WitnessSubmissionPayload | None = None
    observation_text: str = ""
    observation_tokens: int = 0
    data: dict[str, Any] = field(default_factory=dict)
    # AGGREGATE_PROJECT: the spec actually compiled, after deterministic repairs.
    plan_spec: AggregatePlanSpec | None = None

    def to_step_record(
        self,
        *,
        step_index: int,
        arguments: Mapping[str, Any],
    ) -> OperatorStepRecord:
        """Convert to a trace-serializable OperatorStepRecord for RetrievalTrace."""
        return OperatorStepRecord(
            step_index=step_index,
            operator=self.operator,
            arguments=dict(arguments),
            plan_revision=self.plan_revision,
            output_handle=self.output_handle,
            parent_handles=self.parent_handles,
            pinned_entities=self.pinned_entities,
            observation_summary=self.observation_text[:1000],
            observation_tokens=self.observation_tokens,
            memoized=self.memoized,
            repeated_noop_warning=self.repeated_noop_warning,
            hub_explosion_warning=self.hub_explosion_warning,
            error_code=self.error_code,
            db_latency_ms=self.db_latency_ms,
        )


def _is_empty_result(spec: AggregatePlanSpec, rows: Sequence[Mapping[str, Any]]) -> bool:
    """No rows, or one ungrouped aggregate computed over nothing (COUNT 0, SUM/MIN/... null)."""
    if not rows:
        return True
    if spec.agg_fn is None or spec.group_by or len(rows) != 1:
        return False
    return rows[0].get(spec.agg_alias) in (0, None, [])


def _value_variants(value: str) -> list[str]:
    """Spelling variants of a filter value the question may have inflected or re-cased."""
    out: list[str] = []
    for v in (value.lower(), value.title(), value[:1].upper() + value[1:]):
        out.append(v)
    for base in (value, value.lower()):
        if base.endswith("ies") and len(base) > 4:
            out.append(base[:-3] + "y")
        if base.endswith("es") and len(base) > 3:
            out.append(base[:-2])
        if base.endswith("s") and len(base) > 2:
            out.append(base[:-1])
        out.append(base + "s")
    return [v for v in dict.fromkeys(out) if v != value]


class _EntityRefNotFoundError(ValueError):
    """An operator's only source/anchor is an EntityRef that names no node."""


def _canonical_memo_key(op: OperatorName, parsed_args: BaseModel) -> str:
    payload = {
        "op": op.value,
        "args": parsed_args.model_dump(mode="json", exclude={"plan_revision"}),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _extract_display_name(props: Mapping[str, Any], domain_id: DomainId) -> str:
    for key in ("name", "title", "canonical_name", "label", "identity_text"):
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:200]
    return str(domain_id)


def _format_rel_fragment(
    rel_var: str,
    rel_type: str,
    direction: Literal["OUT", "IN", "BOTH"],
) -> str:
    esc = escape_cypher_identifier(rel_type)
    inner = f"[{rel_var}:{esc}]"
    if direction == "OUT":
        return f"-{inner}->"
    if direction == "IN":
        return f"<-{inner}-"
    return f"-{inner}-"


_ORDER_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
}


# Round 6: name gazetteers by graph snapshot (shared by every executor of a process).
_GAZETTEERS: dict[str, NameGazetteer] = {}


def _matches_single_filter(val: Any, flt: PropertyFilter) -> bool:
    if flt.op == "IS_NULL":
        return val is None
    if flt.op == "IS_NOT_NULL":
        return val is not None
    if val is None:
        return flt.or_null
    if flt.op == "=":
        return bool(val == flt.value)
    if flt.op == "!=":
        return bool(val != flt.value)
    if flt.op in _ORDER_OPS:
        cmp = _ORDER_OPS[flt.op]
        try:
            return bool(cmp(val, flt.value))
        except TypeError:
            # e.g. an int property against the string '50': compare as numbers, else no match.
            try:
                return bool(cmp(float(val), float(flt.value)))
            except (TypeError, ValueError):
                return False
    if flt.op == "IN":
        return bool(val in flt.value)
    if flt.op == "CONTAINS":
        return str(flt.value).lower() in str(val).lower()
    if flt.op == "STARTS_WITH":
        return str(val).lower().startswith(str(flt.value).lower())
    if flt.op == "ENDS_WITH":
        return str(val).lower().endswith(str(flt.value).lower())
    if flt.op == "ANY_IN_LIST":
        if not isinstance(val, list | tuple | set):
            return False
        targets = set(flt.value) if isinstance(flt.value, list | tuple | set) else {flt.value}
        return any(item in targets for item in val)
    return True


def _merge_same_prop_equalities(
    args: AnchorSearchInput,
) -> tuple[AnchorSearchInput, list[str]]:
    """Two `=` filters on one property can never both hold: search them as one IN filter."""
    by_prop: dict[str, list[PropertyFilter]] = {}
    for f in args.prop_filters:
        by_prop.setdefault(f.prop, []).append(f)
    merged = [p for p, fs in by_prop.items() if len(fs) > 1 and all(f.op == "=" for f in fs)]
    if not merged:
        return args, []
    out: list[PropertyFilter] = []
    for f in args.prop_filters:
        if f.prop not in merged:
            out.append(f)
        elif not any(o.prop == f.prop for o in out):
            values = list(dict.fromkeys(g.value for g in by_prop[f.prop]))
            out.append(PropertyFilter(prop=f.prop, op="IN", value=values))
    return args.model_copy(update={"prop_filters": tuple(out)}), merged


def _single_name_value(args: AnchorSearchInput) -> str | None:
    """The searched name when the exact search is one `name =` string (fallback candidate)."""
    if len(args.prop_filters) != 1:
        return None
    f = args.prop_filters[0]
    if f.prop != "name" or f.op != "=" or not isinstance(f.value, str) or not f.value.strip():
        return None
    return f.value.strip()


def _matches_prop_filters(props: Mapping[str, Any], filters: Sequence[PropertyFilter]) -> bool:
    return all(_matches_single_filter(props.get(flt.prop), flt) for flt in filters)


def _build_state_digest_fallback(
    workspace: Workspace,
    *,
    clause_plan: ClausePlan | None,
    max_steps: int,
) -> StateDigest:
    if clause_plan is not None:
        return workspace.build_state_digest(clause_plan=clause_plan, max_steps=max_steps)
    pool_digests = tuple(
        PoolDigest(
            handle=pool.handle,
            size=pool.size(),
            total_matched=pool.total_matched,
            truncated=pool.truncated,
            labels_present=pool.labels_present,
            top_preview=tuple(e.display_name or str(e.domain_id) for e in pool.entries[:3]),
        )
        for pool in workspace.pools.values()
    )
    table_digests = tuple(
        TableDigest(
            handle=tbl.handle,
            columns=tbl.columns,
            row_count=len(tbl.rows),
            scalar_value=tbl.scalar_value,
        )
        for tbl in workspace.tables.values()
    )
    return StateDigest(
        step_index=workspace.step_index,
        steps_remaining=max(0, max_steps - workspace.step_index),
        pools=pool_digests,
        tables=table_digests,
        pinned_entity_count=len(workspace.witness_ledger.pinned_entities),
        clause_statuses={},
        nodes_touched=len(workspace.provenance_dag.all_touched_element_ids()),
    )


class OperatorExecutor:
    """Compact 11-operator CISC executor with memoization, hub protection, and RRF search."""

    def __init__(
        self,
        client: GraphQueryClient,
        registry: SchemaSymbolRegistry,
        compiler: AstCypherCompiler,
        operator_registry: OperatorRegistry | None = None,
        *,
        vector_store: VectorStore | None = None,
        embedder: Embedder | None = None,
        review_sidecar: ReviewSidecarStore | None = None,
        output_mode: OutputMode = OutputMode.RANKED_ENTITIES,
        hub_degree_warning_threshold: int = 500,
        default_k: int = 25,
        observation_builder: ObservationBuilder | None = None,
    ) -> None:
        self.client = client
        self.registry = registry
        self.compiler = compiler
        self.operator_registry = operator_registry or OperatorRegistry()
        self.vector_store = vector_store
        self.embedder = embedder
        self.review_sidecar = review_sidecar
        self.output_mode = output_mode
        # The natural-language question of the current run (set by the orchestrator); only
        # read by repairs that need its connectives ('either A or B').
        self.question: str = ""
        # Round 3 Q4 (AgentBudgetConfig.distinct_by_node): distinct-entity tables keep one row
        # per node unless the question asks for distinct values. Set by the runtime.
        self.distinct_by_node = False
        # Round 4 (AgentBudgetConfig.ast_repair_v2): attribute-hop fields read the attribute,
        # aggregate-named / post-aggregation sort keys, COUNT of the grouped variable itself.
        self.ast_repair_v2 = False
        # Ablation (AgentBudgetConfig.ast_repair): off = no rewrite of the agent's AST at all.
        self.ast_repair = True
        # Round 4 (AgentBudgetConfig.superlative_one): one-extreme-entity questions are arg-max.
        self.superlative_one = False
        # Round 6 (AgentBudgetConfig.ast_repair_v3): null comparisons, copied root names, scalar
        # UNWIND, time intervals, unrequested limits, counts/groups of the named entity.
        self.ast_repair_v3 = False
        # Round 6b (AgentBudgetConfig.ast_repair_v4): names for 'names of', age sort direction.
        self.ast_repair_v4 = False
        # Round 11 (AgentBudgetConfig.ast_repair_v5): date literals, names on the wrong node
        # type (empty results only), the other end of 'same ... as X'.
        self.ast_repair_v5 = False
        self.hub_degree_warning_threshold = hub_degree_warning_threshold
        self.default_k = default_k
        self.observation_builder = observation_builder or ObservationBuilder()

        self._memo: dict[str, OperatorExecutionResult] = {}
        self._collected_nodes: dict[str, WitnessNode] = {}
        self._collected_edges: dict[str, WitnessEdge] = {}

    def reset_trajectory(self) -> None:
        """Clear trajectory-scoped memoization cache and accumulated G_pool graph."""
        self._memo.clear()
        self._collected_nodes.clear()
        self._collected_edges.clear()

    @property
    def collected_nodes(self) -> tuple[WitnessNode, ...]:
        """Return deduplicated WitnessNodes accumulated into G_pool during this trajectory."""
        return tuple(self._collected_nodes.values())

    @property
    def collected_edges(self) -> tuple[WitnessEdge, ...]:
        """Return deduplicated WitnessEdges accumulated into G_pool during this trajectory."""
        return tuple(self._collected_edges.values())

    def _record_graph_elements(
        self,
        nodes: Sequence[WitnessNode] = (),
        edges: Sequence[WitnessEdge] = (),
    ) -> None:
        for node in nodes:
            prev = self._collected_nodes.get(node.element_id)
            if prev is None or len(node.projected_props) > len(prev.projected_props):
                self._collected_nodes[node.element_id] = node
        for edge in edges:
            if edge.edge_id not in self._collected_edges:
                self._collected_edges[edge.edge_id] = edge

    def _attach_observation(
        self,
        result: OperatorExecutionResult,
        *,
        clause_plan: ClausePlan | None,
        max_steps: int,
    ) -> OperatorExecutionResult:
        digest = _build_state_digest_fallback(
            result.workspace,
            clause_plan=clause_plan,
            max_steps=max_steps,
        )
        obs_text, obs_tokens = self.observation_builder.build_from_result(result, digest)
        return replace(result, observation_text=obs_text, observation_tokens=obs_tokens)

    def _error_result(
        self,
        *,
        operator: OperatorName,
        workspace: Workspace,
        error_code: str,
        error_message: str,
        repair_suggestions: Sequence[str] = (),
        repair_hint: str | None = None,
        plan_revision: PlanRevision | None = None,
        clause_plan: ClausePlan | None = None,
        max_steps: int = 10,
    ) -> OperatorExecutionResult:
        res = OperatorExecutionResult(
            operator=operator,
            ok=False,
            workspace=workspace,
            error_code=error_code,
            error_message=error_message,
            repair_suggestions=tuple(repair_suggestions),
            repair_hint=repair_hint,
            plan_revision=plan_revision,
        )
        return self._attach_observation(res, clause_plan=clause_plan, max_steps=max_steps)

    def _apply_default_k(
        self,
        op_enum: OperatorName,
        raw_args: Mapping[str, Any] | BaseModel,
    ) -> Mapping[str, Any] | BaseModel:
        if not isinstance(raw_args, Mapping):
            return raw_args
        args_dict = dict(raw_args)
        if op_enum in (OperatorName.ANCHOR_SEARCH, OperatorName.PATTERN_INTERSECT):
            args_dict.setdefault("k", self.default_k)
        elif op_enum == OperatorName.TYPED_EXPAND:
            args_dict.setdefault("limit", self.default_k)
        return args_dict

    def execute(
        self,
        operator: OperatorName | str,
        raw_args: Mapping[str, Any] | BaseModel,
        workspace: Workspace,
        *,
        clause_plan: ClausePlan | None = None,
        max_steps: int = 10,
    ) -> OperatorExecutionResult:
        """Validate, memoize (except SUBMIT_WITNESS), execute, and format a CISC operator call."""
        try:
            op_enum = (
                operator if isinstance(operator, OperatorName) else OperatorName(str(operator))
            )
        except ValueError:
            return self._error_result(
                operator=OperatorName.SCHEMA_INSPECT,
                workspace=workspace,
                error_code="UNKNOWN_OPERATOR",
                error_message=f"Unknown operator '{operator}'.",
                repair_suggestions=tuple(o.value for o in self.operator_registry.enabled_operators),
                clause_plan=clause_plan,
                max_steps=max_steps,
            )

        try:
            self.operator_registry.require_enabled(op_enum)
        except OperatorDisabledError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code=exc.error_code,
                error_message=str(exc),
                repair_suggestions=exc.enabled_operators,
                repair_hint="Use one of the currently enabled operators.",
                clause_plan=clause_plan,
                max_steps=max_steps,
            )

        try:
            normalized_input = self._apply_default_k(op_enum, raw_args)
            _, parsed = self.operator_registry.validate_call(op_enum, normalized_input)
        except ValidationError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code="INVALID_ARGUMENTS",
                error_message=str(exc),
                repair_hint="Fix operator arguments to match the tool schema.",
                clause_plan=clause_plan,
                max_steps=max_steps,
            )

        plan_rev: PlanRevision | None = getattr(parsed, "plan_revision", None)

        try:
            parsed, ref_notes = self._canonicalize_entity_refs(parsed)
        except _EntityRefNotFoundError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code="ENTITY_REF_NOT_FOUND",
                error_message=str(exc),
                repair_hint=(
                    "Copy ids exactly as observations print them (e.g. 'Label#Q123'), or pass "
                    "the pool handle from ANCHOR_SEARCH instead of an entity ref."
                ),
                plan_revision=plan_rev,
                clause_plan=clause_plan,
                max_steps=max_steps,
            )

        # Trajectory-scoped memoization (STRICTLY EXEMPT SUBMIT_WITNESS per U4/U5!).
        memo_key: str | None = None
        if op_enum != OperatorName.SUBMIT_WITNESS:
            memo_key = _canonical_memo_key(op_enum, parsed)
            cached = self._memo.get(memo_key)
            if cached is not None:
                memo_res = replace(
                    cached,
                    workspace=workspace,
                    memoized=True,
                    repeated_noop_warning=True,
                    db_latency_ms=0.0,
                    vector_latency_ms=0.0,
                    plan_revision=plan_rev,
                )
                return self._attach_observation(
                    memo_res,
                    clause_plan=clause_plan,
                    max_steps=max_steps,
                )

        try:
            result = self._dispatch(op_enum, parsed, workspace)
        except SchemaRepairError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code=exc.error_code,
                error_message=str(exc),
                repair_suggestions=exc.suggestions,
                repair_hint=_SCHEMA_ERROR_HINTS.get(
                    exc.error_code, "Use SCHEMA_INSPECT or one of the suggested schema symbols."
                ),
                plan_revision=plan_rev,
                clause_plan=clause_plan,
                max_steps=max_steps,
            )
        except SandboxViolationError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code=f"{exc.layer}:{exc.code}",
                error_message=exc.message,
                repair_hint=exc.repair_hint,
                plan_revision=plan_rev,
                clause_plan=clause_plan,
                max_steps=max_steps,
            )
        except KeyError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code="UNKNOWN_HANDLE",
                error_message=str(exc),
                repair_hint=(
                    "Reference an existing PoolHandle or ScalarOrTableHandle from StateDigest."
                ),
                plan_revision=plan_rev,
                clause_plan=clause_plan,
                max_steps=max_steps,
            )
        except ValueError as exc:
            return self._error_result(
                operator=op_enum,
                workspace=workspace,
                error_code="INVALID_OPERATION",
                error_message=str(exc),
                plan_revision=plan_rev,
                clause_plan=clause_plan,
                max_steps=max_steps,
            )

        result = replace(result, plan_revision=plan_rev)
        if ref_notes:
            result = replace(result, extra_notes=(*ref_notes, *result.extra_notes))
        if result.ok:
            self._record_graph_elements(result.captured_nodes, result.captured_edges)
            if memo_key is not None and op_enum != OperatorName.SUBMIT_WITNESS:
                self._memo[memo_key] = result

        return self._attach_observation(result, clause_plan=clause_plan, max_steps=max_steps)

    def _dispatch(
        self,
        op: OperatorName,
        parsed: BaseModel,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        if op == OperatorName.SCHEMA_INSPECT:
            assert isinstance(parsed, SchemaInspectInput)
            return self._exec_schema_inspect(parsed, workspace)
        if op == OperatorName.SAMPLE_VALUES:
            assert isinstance(parsed, SampleValuesInput)
            return self._exec_sample_values(parsed, workspace)
        if op == OperatorName.ANCHOR_SEARCH:
            assert isinstance(parsed, AnchorSearchInput)
            return self._exec_anchor_search(parsed, workspace)
        if op == OperatorName.TYPED_EXPAND:
            assert isinstance(parsed, TypedExpandInput)
            return self._exec_typed_expand(parsed, workspace)
        if op == OperatorName.PATTERN_INTERSECT:
            assert isinstance(parsed, PatternIntersectInput)
            return self._exec_pattern_intersect(parsed, workspace)
        if op == OperatorName.SET_COMBINE:
            assert isinstance(parsed, SetCombineInput)
            return self._exec_set_combine(parsed, workspace)
        if op == OperatorName.CHECK_ABSENCE:
            assert isinstance(parsed, CheckAbsenceInput)
            return self._exec_check_absence(parsed, workspace)
        if op == OperatorName.AGGREGATE_PROJECT:
            assert isinstance(parsed, AggregateProjectInput)
            return self._exec_aggregate_project(parsed, workspace)
        if op == OperatorName.INSPECT_NODES:
            assert isinstance(parsed, InspectNodesInput)
            return self._exec_inspect_nodes(parsed, workspace)
        if op == OperatorName.SCORE_SEMANTIC:
            assert isinstance(parsed, ScoreSemanticInput)
            return self._exec_score_semantic(parsed, workspace)
        if op == OperatorName.SUBMIT_WITNESS:
            assert isinstance(parsed, SubmitWitnessInput)
            return self._exec_submit_witness(parsed, workspace)
        raise ValueError(f"Unsupported operator: {op}")

    # ------------------------------------------------------------------
    # 1. SCHEMA_INSPECT
    # ------------------------------------------------------------------
    def _exec_schema_inspect(
        self,
        args: SchemaInspectInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        norm_labels = tuple(self.registry.resolve_label(lbl) for lbl in args.focus_labels)
        norm_rels = tuple(self.registry.resolve_rel(rel) for rel in args.focus_rels)

        labels_to_show = norm_labels if norm_labels else self.registry.labels
        triples = []
        for rp in self.registry.profile.relation_profiles:
            if norm_rels and rp.rel_type not in norm_rels:
                continue
            if norm_labels and rp.src_label not in norm_labels and rp.dst_label not in norm_labels:
                continue
            triples.append(rp)

        payload_lines: list[str] = []
        for lbl in labels_to_show:
            cnt = self.registry.profile.node_counts.get(lbl, 0)
            payload_lines.append(f"Label {lbl}: count={cnt}")
        for rp in triples:
            payload_lines.append(
                f"Triple ({rp.src_label})-[:{rp.rel_type}]->({rp.dst_label}) "
                f"edges={rp.edge_count} rho={rp.reciprocity:.3f} "
                f"med_deg={rp.median_out_deg} p99_deg={rp.p99_out_deg}"
            )

        enum_filtered: dict[str, list[str]] = {}
        if args.include_enum_samples:
            for key, vals in sorted(self.registry.profile.enum_samples.items()):
                lbl_prefix = key.split(".", 1)[0]
                if norm_labels and lbl_prefix not in norm_labels:
                    continue
                enum_filtered[key] = list(vals)
                enum_json = wrap_untrusted_graph_data(json.dumps(list(vals), ensure_ascii=False))
                payload_lines.append(f"Enum {key}: {enum_json}")

        new_ws = workspace.record_inspection(
            operator=OperatorName.SCHEMA_INSPECT,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
        )
        return OperatorExecutionResult(
            operator=OperatorName.SCHEMA_INSPECT,
            ok=True,
            workspace=new_ws,
            total_matched=len(labels_to_show) + len(triples),
            payload_lines=tuple(payload_lines),
            data={
                "labels": list(labels_to_show),
                "node_counts": {
                    lbl: self.registry.profile.node_counts.get(lbl, 0) for lbl in labels_to_show
                },
                "relation_profiles": [rp.model_dump(mode="json") for rp in triples],
                "enum_samples": enum_filtered,
                "schema_summary": self.registry.render_schema_summary(),
            },
        )

    # ------------------------------------------------------------------
    # 2. SAMPLE_VALUES
    # ------------------------------------------------------------------
    def _exec_sample_values(
        self,
        args: SampleValuesInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        compiled = self.compiler.compile_sample_values(
            args.label,
            args.prop,
            prefix=args.prefix,
            limit=args.limit,
        )
        qres = self.client.execute_compiled(compiled)
        values = [{"value": r.get("value"), "freq": int(r.get("freq", 0))} for r in qres.rows]
        payload_lines = tuple(
            f"value={wrap_untrusted_graph_data(str(v['value']))} freq={v['freq']}" for v in values
        )
        new_ws = workspace.record_inspection(
            operator=OperatorName.SAMPLE_VALUES,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
        )
        return OperatorExecutionResult(
            operator=OperatorName.SAMPLE_VALUES,
            ok=True,
            workspace=new_ws,
            compiled_query=compiled,
            raw_rows=tuple(qres.rows),
            total_matched=len(values),
            payload_lines=payload_lines,
            db_latency_ms=qres.elapsed_ms,
            data={"values": values},
        )

    # ------------------------------------------------------------------
    # 3. ANCHOR_SEARCH
    # ------------------------------------------------------------------
    def _hydrate_map(
        self,
        element_ids: Sequence[str],
        *,
        fields: Sequence[str] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], float]:
        unique_eids = list(dict.fromkeys(eid for eid in element_ids if eid))
        if not unique_eids:
            return {}, 0.0
        qres = self.client.hydrate_nodes_by_element_ids(unique_eids, fields=fields)
        out: dict[str, dict[str, Any]] = {}
        for row in qres.rows:
            eid = str(row.get("element_id", ""))
            if eid:
                out[eid] = dict(row)
        return out, qres.elapsed_ms

    def _exec_anchor_search(
        self,
        args: AnchorSearchInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        norm_labels = tuple(self.registry.resolve_label(lbl) for lbl in args.labels)
        db_ms = 0.0
        vec_ms = 0.0
        extra_notes: list[str] = []
        last_compiled: CompiledQuery | None = None

        # Keyed by element_id (falling back to str(domain_id) before hydration).
        candidates_meta: dict[str, dict[str, Any]] = {}
        channel_ranks: dict[str, dict[str, int]] = {}
        direct_scores: dict[str, float] = {}

        def _register_row(
            *,
            channel_name: str,
            rank: int,
            element_id: str | None,
            domain_id: DomainId,
            labels: Sequence[str],
            raw_score: float,
            props: Mapping[str, Any] | None = None,
        ) -> None:
            key = element_id or f"did:{domain_id}"
            meta = candidates_meta.setdefault(
                key,
                {
                    "element_id": element_id,
                    "domain_id": domain_id,
                    "labels": tuple(str(x) for x in labels),
                    "props": dict(props) if props else None,
                },
            )
            if element_id and not meta["element_id"]:
                meta["element_id"] = element_id
            if labels and not meta["labels"]:
                meta["labels"] = tuple(str(x) for x in labels)
            if props and meta["props"] is None:
                meta["props"] = dict(props)
            channel_ranks.setdefault(key, {})[channel_name] = rank
            direct_scores[key] = max(direct_scores.get(key, float("-inf")), raw_score)

        fetch_k = max(args.k * 2, args.k + 10)
        name_fallback: str | None = None

        if args.mode == "exact_prop":
            args, merged = _merge_same_prop_equalities(args)
            if merged:
                extra_notes.append(
                    "Several '=' filters on " + ", ".join(merged) + " can never hold together; "
                    "searched them as one IN filter (either value)."
                )
            for lbl in norm_labels:
                compiled = self.compiler.compile_exact_prop_search(
                    lbl, args.prop_filters, limit=args.k
                )
                last_compiled = compiled
                qres = self.client.execute_compiled(compiled)
                db_ms += qres.elapsed_ms
                for rank_i, row in enumerate(qres.rows, start=1):
                    _register_row(
                        channel_name="exact_prop",
                        rank=rank_i,
                        element_id=str(row["element_id"]),
                        domain_id=row["domain_id"],
                        labels=row.get("labels", (lbl,)),
                        raw_score=float(row.get("score", 1.0)),
                        props=row.get("props") if isinstance(row.get("props"), Mapping) else None,
                    )
            name_fallback = _single_name_value(args) if not candidates_meta else None
            if name_fallback is not None:
                # No node carries this exact name: search it by name instead of dead-ending.
                args = AnchorSearchInput(
                    mode="hybrid_rrf", query_text=name_fallback, labels=args.labels,
                    field_scope="identity", k=max(args.k, 5), clause_ids=args.clause_ids,
                )
                fetch_k = max(args.k * 2, args.k + 10)
        if args.mode != "exact_prop":
            run_bm25 = args.mode in ("bm25", "hybrid_rrf")
            run_dense = args.mode in ("dense", "hybrid_rrf")

            if args.mode == "dense" and (self.vector_store is None or self.embedder is None):
                return OperatorExecutionResult(
                    operator=OperatorName.ANCHOR_SEARCH,
                    ok=False,
                    workspace=workspace,
                    error_code="VECTOR_STORE_UNAVAILABLE",
                    error_message="Dense ANCHOR_SEARCH requires both vector_store and embedder.",
                    repair_hint="Use mode='bm25' or mode='exact_prop'.",
                )

            if run_bm25:
                bm25_channels: tuple[Literal["identity", "context"], ...] = (
                    ("identity", "context")
                    if args.field_scope == "both"
                    else (("identity",) if args.field_scope == "identity" else ("context",))
                )
                for ch in bm25_channels:
                    compiled = self.compiler.compile_fulltext_search(
                        args.query_text,
                        channel=ch,
                        labels=norm_labels or None,
                        prop_filters=args.prop_filters,
                        limit=fetch_k,
                    )
                    last_compiled = compiled
                    qres = self.client.execute_compiled(compiled)
                    db_ms += qres.elapsed_ms
                    for rank_i, row in enumerate(qres.rows, start=1):
                        _register_row(
                            channel_name=f"bm25_{ch}",
                            rank=rank_i,
                            element_id=str(row["element_id"]),
                            domain_id=row["domain_id"],
                            labels=row.get("labels", ()),
                            raw_score=float(row.get("score", 0.0)),
                            props=(
                                row.get("props") if isinstance(row.get("props"), Mapping) else None
                            ),
                        )

            if run_dense:
                if self.vector_store is None or self.embedder is None:
                    extra_notes.append(
                        "VectorStore/Embedder unavailable; hybrid_rrf degraded to BM25-only RRF."
                    )
                else:
                    t0 = time.perf_counter()
                    qvec = self.embedder.encode([args.query_text], is_query=True)[0]
                    allowed_lbl_set = set(norm_labels) if norm_labels else None
                    dense_channels: tuple[tuple[str, VectorChannel], ...]
                    if args.mode == "dense":
                        vch = (
                            VectorChannel.IDENTITY
                            if args.field_scope == "identity"
                            else (
                                VectorChannel.CONTEXT
                                if args.field_scope == "context"
                                else VectorChannel.BOTH
                            )
                        )
                        dense_channels = ((f"dense_{args.field_scope}", vch),)
                    else:
                        if args.field_scope == "identity":
                            dense_channels = (("dense_identity", VectorChannel.IDENTITY),)
                        elif args.field_scope == "context":
                            dense_channels = (("dense_context", VectorChannel.CONTEXT),)
                        else:
                            dense_channels = (
                                ("dense_identity", VectorChannel.IDENTITY),
                                ("dense_context", VectorChannel.CONTEXT),
                            )

                    for ch_name, vch in dense_channels:
                        hits: list[VectorHit] = self.vector_store.search(
                            qvec,
                            channel=vch,
                            top_k=fetch_k,
                            allowed_labels=allowed_lbl_set,
                        )
                        for rank_i, hit in enumerate(hits, start=1):
                            eid = hit.element_id
                            if eid is None:
                                looked = self.vector_store.lookup_element(hit.domain_id)
                                if looked is not None:
                                    eid = looked[0]
                            _register_row(
                                channel_name=ch_name,
                                rank=rank_i,
                                element_id=eid,
                                domain_id=hit.domain_id,
                                labels=hit.labels,
                                raw_score=float(hit.score),
                            )
                    vec_ms += (time.perf_counter() - t0) * 1000.0

        # Compute final scores: Field-Aware RRF for hybrid_rrf / multi-channel bm25; direct else.
        channel_weights: dict[str, float] = {
            "bm25_identity": _IDENTITY_WEIGHT,
            "bm25_context": _CONTEXT_WEIGHT,
            "dense_identity": _IDENTITY_WEIGHT,
            "dense_context": _CONTEXT_WEIGHT,
            "dense_both": 1.0,
            "exact_prop": 1.0,
        }
        use_rrf = args.mode == "hybrid_rrf" or (args.mode == "bm25" and args.field_scope == "both")

        scored_keys: list[tuple[float, str]] = []
        for key in candidates_meta:
            ranks = channel_ranks.get(key, {})
            if use_rrf:
                score = sum(
                    channel_weights.get(ch, 0.5) / (_RRF_K + r) for ch, r in ranks.items()
                )
            else:
                score = direct_scores.get(key, 0.0)
            scored_keys.append((score, key))

        scored_keys.sort(key=lambda pair: (-pair[0], str(candidates_meta[pair[1]]["domain_id"])))

        # Hydrate candidates (especially dense-only hits) strictly via NodeByElementIdSeek.
        to_hydrate_eids = [
            str(candidates_meta[k]["element_id"])
            for _, k in scored_keys[: max(args.k * 2, args.k)]
            if candidates_meta[k]["element_id"] and candidates_meta[k]["props"] is None
        ]
        hydrated_map, hyd_ms = self._hydrate_map(to_hydrate_eids)
        db_ms += hyd_ms

        entries: list[PoolEntry] = []
        captured_nodes: list[WitnessNode] = []
        for score, key in scored_keys:
            meta = candidates_meta[key]
            eid = meta["element_id"] or key
            did: DomainId = meta["domain_id"]
            labels: tuple[str, ...] = meta["labels"]
            raw_props: dict[str, Any] = dict(meta["props"]) if meta["props"] else {}

            hyd = hydrated_map.get(eid)
            if hyd is not None:
                if hyd.get("labels"):
                    labels = tuple(str(x) for x in hyd["labels"])
                if isinstance(hyd.get("props"), Mapping):
                    raw_props = dict(hyd["props"])
                if hyd.get("domain_id") is not None:
                    did = hyd["domain_id"]

            if (
                args.prop_filters
                and args.mode in ("dense", "hybrid_rrf")
                and raw_props
                and not _matches_prop_filters(raw_props, args.prop_filters)
            ):
                continue

            clean_props = sanitize_node_properties(raw_props, max_list_len=128)
            disp_name = _extract_display_name(clean_props, did)
            is_cand = (
                bool(clean_props["is_candidate"])
                if isinstance(clean_props.get("is_candidate"), bool)
                else None
            )
            entry_meta: dict[str, Any] = {
                "channel_ranks": dict(channel_ranks.get(key, {})),
                "search_mode": args.mode,
                "field_scope": args.field_scope,
            }
            entries.append(
                PoolEntry(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    display_name=disp_name,
                    score=round(float(score), 6),
                    is_candidate=is_cand,
                    metadata=entry_meta,
                )
            )
            captured_nodes.append(
                WitnessNode(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    projected_props=clean_props,
                    is_candidate=is_cand,
                )
            )
            if len(entries) >= args.k:
                break

        total_matched = len(scored_keys)
        if name_fallback is not None:
            want = name_fallback.casefold()
            same = [i for i, e in enumerate(entries) if e.display_name.casefold() == want]
            if same:
                entries = [entries[i] for i in same]
                captured_nodes = [captured_nodes[i] for i in same]
                total_matched = len(entries)
                extra_notes.append(
                    f"No node is named exactly '{name_fallback}'; a name search found it with "
                    f"different capitalisation: {entries[0].display_name!r}."
                )
            else:
                extra_notes.append(
                    f"No node is named exactly '{name_fallback}'; a name search returned the "
                    "closest names below. Use the one the question means (or SCHEMA/SAMPLE "
                    "tools); repeating the exact search returns nothing."
                )
        truncated = total_matched > len(entries)

        # Pin resolved/disambiguated top candidates as EntityRefs in WorkingMemory.
        pinned: list[EntityRef] = []
        q_norm = args.query_text.strip().lower()
        exact_matches = [
            e
            for e in entries
            if q_norm and (e.display_name.lower() == q_norm or str(e.domain_id).lower() == q_norm)
        ]
        if exact_matches:
            for em in exact_matches[:3]:
                if em.labels:
                    pinned.append(
                        EntityRef(
                            label=em.labels[0],
                            domain_id=em.domain_id,
                            canonical_name=em.display_name,
                            element_id=em.element_id,
                        )
                    )
        elif len(entries) == 1 and entries[0].labels:
            e0 = entries[0]
            pinned.append(
                EntityRef(
                    label=e0.labels[0],
                    domain_id=e0.domain_id,
                    canonical_name=e0.display_name,
                    element_id=e0.element_id,
                )
            )
        elif args.mode == "exact_prop" and 0 < len(entries) <= 5:
            for e in entries:
                if e.labels:
                    pinned.append(
                        EntityRef(
                            label=e.labels[0],
                            domain_id=e.domain_id,
                            canonical_name=e.display_name,
                            element_id=e.element_id,
                        )
                    )
        elif len(entries) >= 2 and entries[0].labels and entries[0].score > entries[1].score * 1.15:
            e0 = entries[0]
            pinned.append(
                EntityRef(
                    label=e0.labels[0],
                    domain_id=e0.domain_id,
                    canonical_name=e0.display_name,
                    element_id=e0.element_id,
                )
            )

        pinned_tuple = tuple(pinned)
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.ANCHOR_SEARCH,
            entries=tuple(entries),
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            total_matched=total_matched,
            truncated=truncated,
            pinned_entities=pinned_tuple,
            bound_clause_ids=args.clause_ids,
        )

        payload_lines = tuple(
            f"{idx}. id={e.domain_id} labels={list(e.labels)} score={e.score:.4f} "
            f"name={wrap_untrusted_graph_data(e.display_name)}"
            for idx, e in enumerate(entries[: self.observation_builder.max_preview_items], start=1)
        )
        return OperatorExecutionResult(
            operator=OperatorName.ANCHOR_SEARCH,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            pinned_entities=pinned_tuple,
            captured_nodes=tuple(captured_nodes),
            compiled_query=last_compiled,
            total_matched=total_matched,
            truncated=truncated,
            payload_lines=payload_lines,
            extra_notes=tuple(extra_notes),
            db_latency_ms=db_ms,
            vector_latency_ms=vec_ms,
            data={"pinned_count": len(pinned_tuple), "mode": args.mode},
        )

    # ------------------------------------------------------------------
    # 4. TYPED_EXPAND
    # ------------------------------------------------------------------
    def _probe_typed_expand_degree(
        self,
        *,
        rel_type: str,
        direction: Literal["OUT", "IN", "BOTH"],
        source_entity_ref: EntityRef | None,
        source_element_ids: Sequence[str],
        source_label: str | None,
        target_label: str | None,
        max_hops: int,
    ) -> tuple[int | None, float]:
        norm_rel = self.registry.resolve_rel(rel_type)
        eff_src_lbl = (
            self.registry.resolve_label(source_entity_ref.label)
            if source_entity_ref is not None
            else (self.registry.resolve_label(source_label) if source_label else None)
        )
        norm_tgt_lbl = self.registry.resolve_label(target_label) if target_label else None
        did_col = escape_cypher_identifier(self.registry.domain_id_property)
        src_part = f":{escape_cypher_identifier(eff_src_lbl)}" if eff_src_lbl else ""
        tgt_part = f":{escape_cypher_identifier(norm_tgt_lbl)}" if norm_tgt_lbl else ""

        params: dict[str, Any] = {}
        seed_prefix = ""
        where_str = ""
        if source_entity_ref is not None:
            params["p_0"] = source_entity_ref.domain_id
            where_str = f" WHERE src.{did_col} = $p_0"
        else:
            params["p_0"] = unique_ids(source_element_ids)
            seed_prefix = element_id_seed("src", src_part, "$p_0") + " "
            src_part = ""

        if max_hops == 1:
            r_pat = _format_rel_fragment("r", norm_rel, direction)
            ret_expr = (
                "count(r) AS degree" if direction != "BOTH" else "count(DISTINCT tgt) AS degree"
            )
        else:
            esc_rel = escape_cypher_identifier(norm_rel)
            if direction == "OUT":
                r_pat = f"-[:{esc_rel}*1..{max_hops}]->"
            elif direction == "IN":
                r_pat = f"<-[:{esc_rel}*1..{max_hops}]-"
            else:
                r_pat = f"-[:{esc_rel}*1..{max_hops}]-"
            ret_expr = "count(DISTINCT tgt) AS degree"

        cypher = (
            f"{seed_prefix}MATCH (src{src_part}){r_pat}(tgt{tgt_part})"
            f"{where_str} RETURN {ret_expr}"
        )
        try:
            qres = self.client.execute_read_safe(cypher, params)
            if qres.rows and "degree" in qres.rows[0]:
                return int(qres.rows[0]["degree"]), qres.elapsed_ms
            return None, qres.elapsed_ms
        except Exception:
            return None, 0.0

    def _exec_typed_expand(
        self,
        args: TypedExpandInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        parent_handles: tuple[str, ...] = ()
        source_element_ids: tuple[str, ...] = ()
        eff_source_label = args.source_label
        source_ref = args.source_entity_ref

        if source_ref is None:
            assert args.source_handle is not None
            pool = workspace.get_pool(args.source_handle)
            parent_handles = (args.source_handle,)
            if pool.size() == 0:
                new_ws, handle = workspace.allocate_pool(
                    operator=OperatorName.TYPED_EXPAND,
                    entries=(),
                    parent_handles=parent_handles,
                    arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
                    total_matched=0,
                    truncated=False,
                    observed_degree=0,
                    bound_clause_ids=args.clause_ids,
                )
                return OperatorExecutionResult(
                    operator=OperatorName.TYPED_EXPAND,
                    ok=True,
                    workspace=new_ws,
                    output_handle=handle,
                    parent_handles=parent_handles,
                    total_matched=0,
                    truncated=False,
                    observed_degree=0,
                    extra_notes=("Source pool was empty; skipped graph traversal.",),
                )
            source_element_ids = pool.element_ids()
            if eff_source_label is None and len(pool.labels_present) == 1:
                eff_source_label = pool.labels_present[0]

        compiled = self.compiler.compile_typed_expand(
            rel_type=args.rel_type,
            source_entity_ref=source_ref,
            source_element_ids=source_element_ids,
            source_label=eff_source_label,
            target_label=args.target_label,
            direction=args.direction,
            max_hops=args.max_hops,
            edge_filters=args.edge_filters,
            target_filters=args.target_filters,
            limit=args.limit + 1,
        )
        qres = self.client.execute_compiled(compiled)
        db_ms = qres.elapsed_ms

        raw_rows = qres.rows
        truncated = len(raw_rows) > args.limit
        kept_rows = raw_rows[: args.limit]
        observed_degree = len(raw_rows)

        norm_rel = self.registry.resolve_rel(args.rel_type)
        if truncated or len(raw_rows) >= self.hub_degree_warning_threshold:
            dec = self.registry.infer_direction(
                norm_rel,
                src_label=source_ref.label if source_ref is not None else eff_source_label,
                dst_label=args.target_label,
                requested=args.direction,
            )
            eff_dir: Literal["OUT", "IN", "BOTH"] = dec.direction
            if qres.used_reverse_probe:
                eff_dir = "IN" if dec.direction == "OUT" else "OUT"
            probed_deg, probe_ms = self._probe_typed_expand_degree(
                rel_type=norm_rel,
                direction=eff_dir,
                source_entity_ref=source_ref,
                source_element_ids=source_element_ids,
                source_label=eff_source_label,
                target_label=args.target_label,
                max_hops=args.max_hops,
            )
            db_ms += probe_ms
            if probed_deg is not None:
                observed_degree = max(probed_deg, len(kept_rows))

        hub_explosion = observed_degree >= self.hub_degree_warning_threshold
        if hub_explosion and observed_degree > len(kept_rows):
            truncated = True
        total_matched = max(observed_degree, len(kept_rows))

        # Hydrate display names for kept targets.
        target_eids = [str(r["element_id"]) for r in kept_rows if r.get("element_id")]
        hyd_map, hyd_ms = self._hydrate_map(target_eids)
        db_ms += hyd_ms

        entries_by_eid: dict[str, PoolEntry] = {}
        captured_nodes: list[WitnessNode] = []
        captured_edges: list[WitnessEdge] = []
        seen_edge_ids: set[str] = set()

        for row in kept_rows:
            eid = str(row["element_id"])
            did: DomainId = row["domain_id"]
            labels = tuple(str(x) for x in row.get("labels", ()))
            hyd = hyd_map.get(eid)
            raw_props = (
                dict(hyd["props"])
                if hyd is not None and isinstance(hyd.get("props"), Mapping)
                else {}
            )
            clean_props = sanitize_node_properties(raw_props, max_list_len=128)
            disp_name = _extract_display_name(clean_props, did)

            src_eid = str(row.get("src_element_id", "")) if row.get("src_element_id") else ""
            src_did = row.get("src_domain_id")
            edge_id = str(row["edge_id"]) if row.get("edge_id") is not None else None

            if edge_id and src_eid and edge_id not in seen_edge_ids:
                seen_edge_ids.add(edge_id)
                captured_edges.append(
                    WitnessEdge(
                        edge_id=edge_id,
                        src=src_eid,
                        tgt=eid,
                        rel_type=norm_rel,
                    )
                )

            if eid not in entries_by_eid:
                entries_by_eid[eid] = PoolEntry(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    display_name=disp_name,
                    score=1.0,
                    metadata={
                        "rel_type": norm_rel,
                        "src_element_id": src_eid or None,
                        "src_domain_id": src_did,
                        "edge_id": edge_id,
                    },
                )
                captured_nodes.append(
                    WitnessNode(
                        domain_id=did,
                        element_id=eid,
                        labels=labels,
                        projected_props=clean_props,
                    )
                )

        entries = tuple(entries_by_eid.values())
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.TYPED_EXPAND,
            entries=entries,
            parent_handles=parent_handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            total_matched=total_matched,
            truncated=truncated,
            observed_degree=observed_degree,
            bound_clause_ids=args.clause_ids,
        )

        extra_notes = list(compiled.warnings)
        if qres.used_reverse_probe:
            extra_notes.append(
                f"Auto reverse probe matched via reversed direction for {norm_rel} "
                "(0 extra LLM turns)."
            )

        payload_lines = tuple(
            f"{idx}. id={e.domain_id} labels={list(e.labels)} "
            f"name={wrap_untrusted_graph_data(e.display_name)}"
            for idx, e in enumerate(entries[: self.observation_builder.max_preview_items], start=1)
        )
        return OperatorExecutionResult(
            operator=OperatorName.TYPED_EXPAND,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            parent_handles=parent_handles,
            captured_nodes=tuple(captured_nodes),
            captured_edges=tuple(captured_edges),
            compiled_query=compiled,
            raw_rows=tuple(kept_rows),
            total_matched=total_matched,
            truncated=truncated,
            observed_degree=observed_degree,
            hub_explosion_warning=hub_explosion,
            payload_lines=payload_lines,
            extra_notes=tuple(extra_notes),
            db_latency_ms=db_ms,
        )

    # ------------------------------------------------------------------
    # 5. PATTERN_INTERSECT
    # ------------------------------------------------------------------
    def _probe_constraint_degree(
        self,
        constraint: IntersectionConstraint,
        *,
        target_label: str,
    ) -> tuple[int | None, float]:
        norm_rel = self.registry.resolve_rel(constraint.rel_type)
        norm_target = self.registry.resolve_label(target_label)
        eff_lbl: str | None = None
        if constraint.anchor_entity_ref is not None:
            eff_lbl = self.registry.resolve_label(constraint.anchor_entity_ref.label)
        elif constraint.anchor_label is not None:
            eff_lbl = self.registry.resolve_label(constraint.anchor_label)

        dec = self.registry.infer_direction(
            norm_rel,
            src_label=eff_lbl,
            dst_label=norm_target,
            requested=constraint.direction,
        )
        did_col = escape_cypher_identifier(self.registry.domain_id_property)
        a_lbl_part = f":{escape_cypher_identifier(eff_lbl)}" if eff_lbl else ""
        t_lbl_part = f":{escape_cypher_identifier(norm_target)}"
        r_pat = _format_rel_fragment("r", norm_rel, dec.direction)

        params: dict[str, Any] = {}
        seed_prefix = ""
        where_str = ""
        if constraint.anchor_entity_ref is not None:
            params["p_0"] = constraint.anchor_entity_ref.domain_id
            where_str = f" WHERE a.{did_col} = $p_0"
        elif constraint.anchor_element_ids:
            params["p_0"] = unique_ids(constraint.anchor_element_ids)
            seed_prefix = element_id_seed("a", a_lbl_part, "$p_0") + " "
            a_lbl_part = ""
        elif constraint.anchor_domain_ids:
            params["p_0"] = list(constraint.anchor_domain_ids)
            where_str = f" WHERE a.{did_col} IN $p_0"
        else:
            return 0, 0.0

        cypher = (
            f"{seed_prefix}MATCH (a{a_lbl_part}){r_pat}(t{t_lbl_part})"
            f"{where_str} RETURN count(DISTINCT t) AS degree"
        )
        try:
            qres = self.client.execute_read_safe(cypher, params)
            if qres.rows and "degree" in qres.rows[0]:
                return int(qres.rows[0]["degree"]), qres.elapsed_ms
            return None, qres.elapsed_ms
        except Exception:
            return None, 0.0

    def _anchor_side_edge_filters(
        self,
        cin: Any,
        anchor_lbl: str | None,
        anchor_eids: tuple[str, ...],
        notes: list[str],
    ) -> tuple[tuple[PropertyFilter, ...], tuple[str, ...]]:
        """Edge filters on a property the relationship lacks but the anchor label has (e.g.
        `occursIn.name = 'Canada'` over a fuzzy Country pool) select anchors, not edges."""
        if not cin.edge_filters or not anchor_lbl:
            return cin.edge_filters, anchor_eids
        try:
            rel = self.registry.resolve_rel(cin.rel_type)
            lbl = self.registry.resolve_label(anchor_lbl)
        except SchemaRepairError:
            return cin.edge_filters, anchor_eids
        on_anchor = [
            f
            for f in cin.edge_filters
            if self.registry.rel_has_property(rel, f.prop) is False
            and self.registry.label_has_property(lbl, f.prop)
        ]
        if not on_anchor:
            return cin.edge_filters, anchor_eids
        kept = tuple(f for f in cin.edge_filters if f not in on_anchor)
        desc = ", ".join(f"{f.prop} {f.op} {f.value!r}" for f in on_anchor)
        if cin.anchor_entity_ref is not None:
            notes.append(
                f"[FILTER_REPAIR] '{rel}' edges have no {desc}; the anchor entity already "
                "fixes it, so the filter was dropped."
            )
            return kept, anchor_eids
        try:
            probe = self.compiler.compile_exact_prop_search(lbl, on_anchor, limit=500)
            hit_eids = [str(r["element_id"]) for r in self.client.execute_compiled(probe).rows]
        except Exception:  # noqa: BLE001 - leave the call as written if the probe fails
            return cin.edge_filters, anchor_eids
        pool_set = set(anchor_eids)
        narrowed = tuple(e for e in hit_eids if e in pool_set) or tuple(hit_eids)
        notes.append(
            f"[FILTER_REPAIR] '{rel}' edges have no {desc}; applied it to the {lbl} anchors "
            f"instead ({len(narrowed)} of {len(anchor_eids)} kept)."
        )
        return kept, narrowed

    def _exec_pattern_intersect(
        self,
        args: PatternIntersectInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        db_ms = 0.0
        parent_handles_list: list[str] = []
        resolved_constraints: list[IntersectionConstraint] = []
        diagnostics_info: list[dict[str, Any]] = []
        has_empty_anchor_pool = False
        pi_notes: list[str] = []

        for idx, cin in enumerate(args.constraints):
            anchor_eids: tuple[str, ...] = ()
            anchor_lbl = cin.anchor_label
            anchor_desc: str
            if cin.anchor_entity_ref is not None:
                anchor_desc = f"{cin.anchor_entity_ref.label}:{cin.anchor_entity_ref.domain_id}"
            else:
                assert cin.anchor_handle is not None
                pool = workspace.get_pool(cin.anchor_handle)
                if cin.anchor_handle not in parent_handles_list:
                    parent_handles_list.append(cin.anchor_handle)
                anchor_eids = pool.element_ids()
                if anchor_lbl is None and len(pool.labels_present) == 1:
                    anchor_lbl = pool.labels_present[0]
                anchor_desc = f"handle:{cin.anchor_handle}(size={pool.size()})"

            edge_filters, anchor_eids = self._anchor_side_edge_filters(
                cin, anchor_lbl, anchor_eids, pi_notes
            )
            if cin.anchor_entity_ref is None and not anchor_eids:
                has_empty_anchor_pool = True

            base_c = IntersectionConstraint(
                clause_id=cin.clause_id,
                anchor_entity_ref=cin.anchor_entity_ref,
                anchor_element_ids=anchor_eids,
                anchor_label=anchor_lbl,
                rel_type=cin.rel_type,
                direction=cin.direction,
                edge_filters=edge_filters,
            )
            if cin.anchor_entity_ref is None and not anchor_eids:
                deg: int | None = 0
            else:
                deg, p_ms = self._probe_constraint_degree(base_c, target_label=args.target_label)
                db_ms += p_ms

            resolved_constraints.append(base_c.model_copy(update={"anchor_degree": deg}))
            diagnostics_info.append(
                {
                    "constraint_index": idx,
                    "clause_id": cin.clause_id or f"constraint_{idx}",
                    "anchor": anchor_desc,
                    "rel_type": self.registry.resolve_rel(cin.rel_type),
                    "direction": cin.direction,
                    "degree": deg,
                }
            )

        allow_soft = self.output_mode == OutputMode.RANKED_ENTITIES
        parent_handles = tuple(parent_handles_list)

        if has_empty_anchor_pool and not allow_soft:
            new_ws, handle = workspace.allocate_pool(
                operator=OperatorName.PATTERN_INTERSECT,
                entries=(),
                parent_handles=parent_handles,
                arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
                total_matched=0,
                truncated=False,
                bound_clause_ids=args.clause_ids,
            )
            return OperatorExecutionResult(
                operator=OperatorName.PATTERN_INTERSECT,
                ok=True,
                workspace=new_ws,
                output_handle=handle,
                parent_handles=parent_handles,
                total_matched=0,
                anchor_degree_diagnostics=tuple(diagnostics_info),
                extra_notes=(*pi_notes, "Empty anchor pool caused 0-row hard intersection."),
                db_latency_ms=db_ms,
            )

        # In soft mode, drop empty handle branches only if >= 2 non-empty remain; else compile all.
        active_constraints = resolved_constraints
        if has_empty_anchor_pool and allow_soft:
            non_empty = [
                c
                for c in resolved_constraints
                if c.anchor_entity_ref is not None or c.anchor_element_ids or c.anchor_domain_ids
            ]
            if len(non_empty) < 2:
                new_ws, handle = workspace.allocate_pool(
                    operator=OperatorName.PATTERN_INTERSECT,
                    entries=(),
                    parent_handles=parent_handles,
                    arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
                    total_matched=0,
                    truncated=False,
                    bound_clause_ids=args.clause_ids,
                )
                return OperatorExecutionResult(
                    operator=OperatorName.PATTERN_INTERSECT,
                    ok=True,
                    workspace=new_ws,
                    output_handle=handle,
                    parent_handles=parent_handles,
                    total_matched=0,
                    anchor_degree_diagnostics=tuple(diagnostics_info),
                    extra_notes=tuple(pi_notes),
                    db_latency_ms=db_ms,
                )
            active_constraints = non_empty

        compiled = self.compiler.compile_pattern_intersect(
            active_constraints,
            target_label=args.target_label,
            prop_filters=args.prop_filters,
            allow_soft_relaxation=allow_soft,
            k=args.k,
            max_branch_expand=args.max_branch_expand,
        )
        qres = self.client.execute_compiled(compiled)
        db_ms += qres.elapsed_ms

        target_eids = [str(r["element_id"]) for r in qres.rows if r.get("element_id")]
        hyd_map, hyd_ms = self._hydrate_map(target_eids)
        db_ms += hyd_ms

        m = len(active_constraints)
        clause_keys = [c.clause_id or f"constraint_{i}" for i, c in enumerate(active_constraints)]

        entries: list[PoolEntry] = []
        captured_nodes: list[WitnessNode] = []
        for row in qres.rows:
            eid = str(row["element_id"])
            did: DomainId = row["domain_id"]
            labels = tuple(str(x) for x in row.get("labels", ()))
            matched_cnt = int(row.get("matched_count", m))
            raw_mask = row.get("clause_mask")
            if isinstance(raw_mask, list | tuple) and len(raw_mask) == m:
                mask_list = [int(x) for x in raw_mask]
            else:
                mask_list = [1] * m
            sat_map = {ck: bool(mv) for ck, mv in zip(clause_keys, mask_list, strict=True)}

            hyd = hyd_map.get(eid)
            raw_props = (
                dict(hyd["props"])
                if hyd is not None and isinstance(hyd.get("props"), Mapping)
                else {}
            )
            clean_props = sanitize_node_properties(raw_props, max_list_len=128)
            disp_name = _extract_display_name(clean_props, did)

            entries.append(
                PoolEntry(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    display_name=disp_name,
                    score=round(matched_cnt / float(m), 4),
                    clause_satisfaction_mask=sat_map,
                    metadata={
                        "matched_count": matched_cnt,
                        "total_constraints": m,
                        "clause_mask": mask_list,
                        "soft_relaxation_used": compiled.soft_relaxation_used,
                    },
                )
            )
            captured_nodes.append(
                WitnessNode(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    projected_props=clean_props,
                )
            )

        bound_cids = tuple(
            dict.fromkeys(
                [
                    *args.clause_ids,
                    *(c.clause_id for c in active_constraints if c.clause_id),
                ]
            )
        )
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.PATTERN_INTERSECT,
            entries=tuple(entries),
            parent_handles=parent_handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            total_matched=len(entries),
            truncated=len(entries) >= args.k,
            bound_clause_ids=bound_cids,
        )

        empty_diag = tuple(diagnostics_info) if not entries else ()
        payload_lines = tuple(
            f"{idx}. id={e.domain_id} matched={e.metadata['matched_count']}/{m} "
            f"mask={e.metadata['clause_mask']} name={wrap_untrusted_graph_data(e.display_name)}"
            for idx, e in enumerate(entries[: self.observation_builder.max_preview_items], start=1)
        )
        return OperatorExecutionResult(
            operator=OperatorName.PATTERN_INTERSECT,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            parent_handles=parent_handles,
            captured_nodes=tuple(captured_nodes),
            compiled_query=compiled,
            raw_rows=tuple(qres.rows),
            total_matched=len(entries),
            truncated=len(entries) >= args.k,
            anchor_degree_diagnostics=empty_diag,
            payload_lines=payload_lines,
            extra_notes=tuple(pi_notes),
            db_latency_ms=db_ms,
            data={"soft_relaxation_used": compiled.soft_relaxation_used},
        )

    # ------------------------------------------------------------------
    # 6. SET_COMBINE
    # ------------------------------------------------------------------
    def _exec_set_combine(
        self,
        args: SetCombineInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        pools = [workspace.get_pool(h) for h in args.handles]
        combined: list[PoolEntry] = []

        if args.op == "UNION":
            by_eid: dict[str, PoolEntry] = {}
            order: list[str] = []
            for pool in pools:
                for entry in pool.entries:
                    existing = by_eid.get(entry.element_id)
                    if existing is None:
                        by_eid[entry.element_id] = entry
                        order.append(entry.element_id)
                    else:
                        merged_mask = {
                            **existing.clause_satisfaction_mask,
                            **entry.clause_satisfaction_mask,
                        }
                        by_eid[entry.element_id] = existing.model_copy(
                            update={
                                "score": max(existing.score, entry.score),
                                "clause_satisfaction_mask": merged_mask,
                            }
                        )
            combined = [by_eid[eid] for eid in order]
        elif args.op == "INTERSECT":
            other_sets = [{e.element_id: e for e in p.entries} for p in pools[1:]]
            for entry in pools[0].entries:
                if all(entry.element_id in m for m in other_sets):
                    merged_mask = dict(entry.clause_satisfaction_mask)
                    scores = [entry.score]
                    for m in other_sets:
                        other = m[entry.element_id]
                        merged_mask.update(other.clause_satisfaction_mask)
                        scores.append(other.score)
                    combined.append(
                        entry.model_copy(
                            update={
                                "score": round(sum(scores) / len(scores), 6),
                                "clause_satisfaction_mask": merged_mask,
                            }
                        )
                    )
        else:  # DIFF
            excluded = {e.element_id for p in pools[1:] for e in p.entries}
            combined = [e for e in pools[0].entries if e.element_id not in excluded]

        total_matched = len(combined)
        truncated = total_matched > args.limit
        kept = tuple(combined[: args.limit])

        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.SET_COMBINE,
            entries=kept,
            parent_handles=args.handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            total_matched=total_matched,
            truncated=truncated,
            bound_clause_ids=args.clause_ids,
        )
        payload_lines = tuple(
            f"{idx}. id={e.domain_id} labels={list(e.labels)} "
            f"name={wrap_untrusted_graph_data(e.display_name)}"
            for idx, e in enumerate(kept[: self.observation_builder.max_preview_items], start=1)
        )
        return OperatorExecutionResult(
            operator=OperatorName.SET_COMBINE,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            parent_handles=args.handles,
            total_matched=total_matched,
            truncated=truncated,
            payload_lines=payload_lines,
        )

    # ------------------------------------------------------------------
    # 7. CHECK_ABSENCE
    # ------------------------------------------------------------------
    def _exec_check_absence(
        self,
        args: CheckAbsenceInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        parent_handles_list: list[str] = []
        source_eids: tuple[str, ...] = ()
        eff_src_lbl = args.source_label
        checked_count = 1
        existing_entries_by_eid: dict[str, PoolEntry] = {}

        if args.source_entity_ref is None:
            assert args.source_handle is not None
            pool = workspace.get_pool(args.source_handle)
            parent_handles_list.append(args.source_handle)
            source_eids = pool.element_ids()
            checked_count = pool.size()
            existing_entries_by_eid = {e.element_id: e for e in pool.entries}
            if eff_src_lbl is None and len(pool.labels_present) == 1:
                eff_src_lbl = pool.labels_present[0]
            if pool.size() == 0:
                new_ws, handle = workspace.allocate_pool(
                    operator=OperatorName.CHECK_ABSENCE,
                    entries=(),
                    parent_handles=tuple(parent_handles_list),
                    arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
                    total_matched=0,
                    bound_clause_ids=(args.clause_id,),
                )
                return OperatorExecutionResult(
                    operator=OperatorName.CHECK_ABSENCE,
                    ok=True,
                    workspace=new_ws,
                    output_handle=handle,
                    parent_handles=tuple(parent_handles_list),
                    total_matched=0,
                )

        forbidden_eids: tuple[str, ...] = ()
        eff_tgt_lbl = args.forbidden_target_label
        if args.forbidden_target_handle is not None:
            fpool = workspace.get_pool(args.forbidden_target_handle)
            if args.forbidden_target_handle not in parent_handles_list:
                parent_handles_list.append(args.forbidden_target_handle)
            forbidden_eids = fpool.element_ids()
            if eff_tgt_lbl is None and len(fpool.labels_present) == 1:
                eff_tgt_lbl = fpool.labels_present[0]

        compiled = self.compiler.compile_check_absence(
            source_entity_ref=args.source_entity_ref,
            source_element_ids=source_eids,
            source_label=eff_src_lbl,
            forbidden_rel=args.forbidden_rel,
            direction=args.direction,
            forbidden_target_label=eff_tgt_lbl,
            forbidden_target_entity_ref=args.forbidden_target_entity_ref,
            forbidden_target_element_ids=forbidden_eids,
            edge_filters=args.edge_filters,
            limit=args.limit,
        )
        qres = self.client.execute_compiled(compiled)

        norm_rel = self.registry.resolve_rel(args.forbidden_rel)
        resolved_tgt_lbl = (
            self.registry.resolve_label(args.forbidden_target_entity_ref.label)
            if args.forbidden_target_entity_ref is not None
            else (self.registry.resolve_label(eff_tgt_lbl) if eff_tgt_lbl else None)
        )
        dec = self.registry.infer_direction(
            norm_rel,
            src_label=(
                args.source_entity_ref.label if args.source_entity_ref is not None else eff_src_lbl
            ),
            dst_label=resolved_tgt_lbl,
            requested=args.direction,
        )

        entries: list[PoolEntry] = []
        certs: list[AbsenceCertificate] = []
        for row in qres.rows:
            eid = str(row["element_id"])
            did: DomainId = row["domain_id"]
            labels = tuple(str(x) for x in row.get("labels", ()))
            prev = existing_entries_by_eid.get(eid)
            disp_name = prev.display_name if prev is not None else str(did)
            mask = dict(prev.clause_satisfaction_mask) if prev is not None else {}
            mask[args.clause_id] = True
            entries.append(
                PoolEntry(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    display_name=disp_name,
                    score=prev.score if prev is not None else 1.0,
                    clause_satisfaction_mask=mask,
                    metadata={"verified_absent_rel": norm_rel},
                )
            )
            certs.append(
                AbsenceCertificate(
                    clause_id=args.clause_id,
                    subject_element_id=eid,
                    subject_domain_id=did,
                    forbidden_rel=norm_rel,
                    direction=dec.direction,
                    forbidden_target_label=resolved_tgt_lbl,
                    verified_absent=True,
                    checked_candidate_count=checked_count,
                )
            )

        certs_tuple = tuple(certs)
        parent_handles = tuple(parent_handles_list)
        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.CHECK_ABSENCE,
            entries=tuple(entries),
            parent_handles=parent_handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            total_matched=len(entries),
            truncated=len(entries) >= args.limit,
            absence_certificates=certs_tuple,
            bound_clause_ids=(args.clause_id,),
        )
        payload_lines = tuple(
            f"{idx}. id={e.domain_id} absence_verified=True rel={norm_rel} "
            f"name={wrap_untrusted_graph_data(e.display_name)}"
            for idx, e in enumerate(entries[: self.observation_builder.max_preview_items], start=1)
        )
        return OperatorExecutionResult(
            operator=OperatorName.CHECK_ABSENCE,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            parent_handles=parent_handles,
            absence_certificates=certs_tuple,
            compiled_query=compiled,
            raw_rows=tuple(qres.rows),
            total_matched=len(entries),
            truncated=len(entries) >= args.limit,
            payload_lines=payload_lines,
            db_latency_ms=qres.elapsed_ms,
        )

    # ------------------------------------------------------------------
    # 8. AGGREGATE_PROJECT
    # ------------------------------------------------------------------
    _MAX_FILTER_PROBES = 8

    def _value_exists(self, label: str, flt: PropertyFilter) -> bool | None:
        """Whether any `label` node satisfies `flt` (label-scoped lookup); None if unknown."""
        try:
            probe = self.compiler.compile_exact_prop_search(label, [flt], limit=1)
            return bool(self.client.execute_compiled(probe).rows)
        except Exception:  # noqa: BLE001 - a failed probe must never fail the operator
            return None

    def _resolve_duplicated_equalities(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Keep a name equality written on BOTH the root and a hop only where the data has it.

        Schema-constrained decoding often copies one entity name onto both ends of a hop; one
        name cannot identify both, so the end whose label has no such node loses the filter.
        """
        spec, notes = self._move_node_property_edge_filters(spec)
        root_eq = {
            (f.prop, repr(f.value)): f for f in spec.root_filters if f.op == "="
        }
        if not root_eq or not spec.hops:
            return spec, tuple(notes)
        drop_root: set[tuple[str, str]] = set()
        new_hops = []
        probes = 0
        for hop in spec.hops:
            kept = []
            for f in hop.dst_filters:
                key = (f.prop, repr(f.value))
                if (
                    f.op != "="
                    or key not in root_eq
                    or not hop.dst_label
                    or probes >= self._MAX_FILTER_PROBES
                ):
                    kept.append(f)
                    continue
                probes += 1
                on_root = self._value_exists(spec.root_label, f)
                on_dst = self._value_exists(hop.dst_label, f)
                if on_root and on_dst is False:
                    notes.append(
                        f"[FILTER_REPAIR] {f.prop} = {f.value!r} names a {spec.root_label}, "
                        f"not a {hop.dst_label}; removed it from hop {hop.dst_var}."
                    )
                    continue
                if on_dst and on_root is False:
                    drop_root.add(key)
                    notes.append(
                        f"[FILTER_REPAIR] {f.prop} = {f.value!r} names a {hop.dst_label}, "
                        f"not a {spec.root_label}; removed it from root {spec.root_var}."
                    )
                kept.append(f)
            new_hops.append(hop.model_copy(update={"dst_filters": tuple(kept)}))
        if not drop_root and all(
            len(h.dst_filters) == len(o.dst_filters)
            for h, o in zip(new_hops, spec.hops, strict=True)
        ):
            return spec, tuple(notes)
        root_filters = tuple(
            f
            for f in spec.root_filters
            if not (f.op == "=" and (f.prop, repr(f.value)) in drop_root)
        )
        return (
            spec.model_copy(update={"hops": tuple(new_hops), "root_filters": root_filters}),
            tuple(notes),
        )

    def _move_node_property_edge_filters(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, list[str]]:
        """Move a hop edge filter on a property the edge type lacks but the destination label
        has (e.g. `employs.name = 'rifle'`) onto the destination node."""
        notes: list[str] = []
        new_hops = []
        for hop in spec.hops:
            rel = self.registry.resolve_rel(hop.rel_type) if hop.edge_filters else hop.rel_type
            dst = self.registry.resolve_label(hop.dst_label) if hop.dst_label else None
            keep, move = [], []
            for f in hop.edge_filters:
                if (
                    dst is not None
                    and self.registry.rel_has_property(rel, f.prop) is False
                    and self.registry.label_has_property(dst, f.prop)
                ):
                    move.append(f)
                    notes.append(
                        f"[FILTER_REPAIR] '{rel}' edges have no '{f.prop}'; moved edge filter "
                        f"{f.prop} {f.op} {f.value!r} to {dst} node {hop.dst_var}."
                    )
                else:
                    keep.append(f)
            new_hops.append(
                hop.model_copy(
                    update={
                        "edge_filters": tuple(keep),
                        "dst_filters": (*hop.dst_filters, *move),
                    }
                )
                if move
                else hop
            )
        if not notes:
            return spec, notes
        return spec.model_copy(update={"hops": tuple(new_hops)}), notes

    def _entity_ref_exists(self, ref: EntityRef) -> bool | None:
        try:
            label = self.registry.resolve_label(ref.label)
        except SchemaRepairError:
            return False
        return self._value_exists(
            label, PropertyFilter(prop=self.compiler.domain_id_prop, value=str(ref.domain_id))
        )

    def _find_node_ids(
        self, label: str, flt: PropertyFilter, *, limit: int
    ) -> list[tuple[DomainId, str]] | None:
        """(domain_id, element_id) of `label` nodes matching `flt`; None if the probe failed."""
        try:
            probe = self.compiler.compile_exact_prop_search(label, [flt], limit=limit)
            rows = self.client.execute_compiled(probe).rows
        except Exception:  # noqa: BLE001 - a failed probe must never fail the operator
            return None
        return [(r["domain_id"], str(r["element_id"])) for r in rows]

    def _resolve_entity_ref(self, ref: EntityRef, notes: list[str]) -> EntityRef | None:
        """Map a model-written EntityRef onto a real node, or None if it names none.

        Observations print ids as `Label#Q123`; models often copy only `Q123`, or invent an
        id and keep the right `canonical_name`. Tried in order: the id as given, the id with
        its `Label#` prefix restored, then a unique node with that name.
        """
        try:
            label = self.registry.resolve_label(ref.label)
        except SchemaRepairError:
            return None
        did_prop = self.compiler.domain_id_prop
        raw = str(ref.domain_id)
        candidates: list[DomainId] = [ref.domain_id]
        if not raw.startswith(f"{label}#"):
            candidates.append(f"{label}#{raw}")
        if isinstance(ref.domain_id, str) and raw.isdigit():
            candidates.append(int(raw))
        for cand in candidates:
            hits = self._find_node_ids(label, PropertyFilter(prop=did_prop, value=cand), limit=1)
            if hits is None:
                return ref  # cannot check: leave the ref untouched
            if hits:
                did, eid = hits[0]
                if cand == ref.domain_id and label == ref.label:
                    return ref
                notes.append(
                    f"[ENTITY_REF_REPAIR] {ref.label} id {ref.domain_id!r} read as {did!r} "
                    "(copy ids exactly as observations print them)."
                )
                return ref.model_copy(
                    update={"label": label, "domain_id": did, "element_id": eid}
                )
        name = (ref.canonical_name or "").strip()
        if name and self.registry.label_has_property(label, "name") is not False:
            hits = self._find_node_ids(label, PropertyFilter(prop="name", value=name), limit=2)
            if hits is not None and len(hits) == 1:
                did, eid = hits[0]
                notes.append(
                    f"[ENTITY_REF_REPAIR] {ref.label} id {ref.domain_id!r} does not exist; "
                    f"resolved by name {name!r} to {did!r}."
                )
                return ref.model_copy(
                    update={"label": label, "domain_id": did, "element_id": eid}
                )
        return None

    def _canonicalize_entity_refs(self, parsed: BaseModel) -> tuple[BaseModel, tuple[str, ...]]:
        """Resolve every EntityRef in an operator call before it runs (see `_resolve_entity_ref`).

        An unresolvable ref next to a handle is dropped in favour of the handle; one that is the
        call's only source raises, so the agent sees an error instead of a silent empty pool.
        AGGREGATE_PROJECT keeps unresolvable refs for its own name-filter repair.
        """
        notes: list[str] = []

        def required(ref: EntityRef, fallback: str | None, what: str) -> EntityRef | None:
            fixed = self._resolve_entity_ref(ref, notes)
            if fixed is not None:
                return fixed
            if fallback is None:
                raise _EntityRefNotFoundError(
                    f"{what} {ref.label} id {ref.domain_id!r} "
                    f"(name {ref.canonical_name!r}) matches no node."
                )
            notes.append(
                f"[ENTITY_REF_REPAIR] {ref.label} id {ref.domain_id!r} matches no node; "
                f"used handle {fallback!r} instead."
            )
            return None

        if isinstance(parsed, TypedExpandInput | CheckAbsenceInput):
            update: dict[str, Any] = {}
            if parsed.source_entity_ref is not None:
                fixed = required(parsed.source_entity_ref, parsed.source_handle, "source")
                if fixed != parsed.source_entity_ref:
                    update["source_entity_ref"] = fixed
            if isinstance(parsed, CheckAbsenceInput) and parsed.forbidden_target_entity_ref:
                fixed_t = self._resolve_entity_ref(parsed.forbidden_target_entity_ref, notes)
                if fixed_t is not None and fixed_t != parsed.forbidden_target_entity_ref:
                    update["forbidden_target_entity_ref"] = fixed_t
            return (parsed.model_copy(update=update) if update else parsed), tuple(notes)

        if isinstance(parsed, PatternIntersectInput):
            constraints = []
            for c in parsed.constraints:
                if c.anchor_entity_ref is not None:
                    fixed = required(c.anchor_entity_ref, c.anchor_handle, "anchor")
                    if fixed != c.anchor_entity_ref:
                        c = c.model_copy(update={"anchor_entity_ref": fixed})
                constraints.append(c)
            if notes:
                parsed = parsed.model_copy(update={"constraints": tuple(constraints)})
            return parsed, tuple(notes)

        if isinstance(parsed, AggregateProjectInput):
            update = {}
            if parsed.root_entity_ref is not None:
                fixed = self._resolve_entity_ref(parsed.root_entity_ref, notes)
                if fixed is not None and fixed != parsed.root_entity_ref:
                    update["root_entity_ref"] = fixed
            hops = []
            for hop in parsed.hops:
                if hop.dst_entity_ref is not None:
                    fixed = self._resolve_entity_ref(hop.dst_entity_ref, notes)
                    if fixed is not None and fixed != hop.dst_entity_ref:
                        hop = hop.model_copy(update={"dst_entity_ref": fixed})
                hops.append(hop)
            if notes:
                update["hops"] = tuple(hops)
            return (parsed.model_copy(update=update) if update else parsed), tuple(notes)

        if isinstance(parsed, InspectNodesInput) and parsed.entity_refs:
            refs = tuple(
                self._resolve_entity_ref(r, notes) or r for r in parsed.entity_refs
            )
            if notes:
                parsed = parsed.model_copy(update={"entity_refs": refs})
            return parsed, tuple(notes)

        return parsed, ()

    def _ref_as_filter(
        self, ref: EntityRef, var: str, notes: list[str]
    ) -> tuple[PropertyFilter, ...]:
        """Replace an EntityRef whose domain id is not in the graph by its name, if any."""
        has_name = self.registry.label_has_property(ref.label, "name") is not False
        name = (ref.canonical_name or "").strip()
        if name and has_name:
            notes.append(
                f"[ENTITY_REF_REPAIR] {ref.label} id {ref.domain_id!r} does not exist; "
                f"matching {var}.name = {name!r} instead (copy ids only from observations)."
            )
            return (PropertyFilter(prop="name", value=name),)
        notes.append(
            f"[ENTITY_REF_REPAIR] {ref.label} id {ref.domain_id!r} does not exist and was "
            f"dropped from {var}."
        )
        return ()

    def _repair_entity_refs(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Schema-constrained decoding makes models fill `*_entity_ref` with invented ids
        (`'name'`, `'12345'`, the entity name); an id that matches no node becomes a name
        filter so the AST keeps its meaning instead of silently returning 0 rows."""
        notes: list[str] = []
        update: dict[str, Any] = {}
        ref = spec.root_entity_ref
        if ref is not None and self._entity_ref_exists(ref) is False:
            update["root_entity_ref"] = None
            update["root_filters"] = (
                *spec.root_filters, *self._ref_as_filter(ref, spec.root_var, notes)
            )
        new_hops = []
        for hop in spec.hops:
            href = hop.dst_entity_ref
            if href is not None and self._entity_ref_exists(href) is False:
                hop = hop.model_copy(update={
                    "dst_entity_ref": None,
                    "dst_label": hop.dst_label or href.label,
                    "dst_filters": (*hop.dst_filters, *self._ref_as_filter(href, hop.dst_var,
                                                                          notes)),
                })
            new_hops.append(hop)
        if not notes:
            return spec, ()
        update["hops"] = tuple(new_hops)
        return spec.model_copy(update=update), tuple(notes)

    @staticmethod
    def _merge_conflicting_equalities(
        spec: AggregatePlanSpec,
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """`v.p = A AND v.p = B` can never match one node: read it as `v.p IN [A, B]`."""
        notes: list[str] = []

        def merge(var: str, filters: tuple[PropertyFilter, ...]) -> tuple[PropertyFilter, ...]:
            values: dict[str, list[Any]] = {}
            for f in filters:
                if f.op == "=" and not f.is_date:
                    bucket = values.setdefault(f.prop, [])
                    if f.value not in bucket:
                        bucket.append(f.value)
            conflicting = {p for p, vals in values.items() if len(vals) > 1}
            if not conflicting:
                return filters
            out = [f for f in filters if not (f.op == "=" and f.prop in conflicting)]
            for prop in sorted(conflicting):
                vals = values[prop]
                out.append(PropertyFilter(prop=prop, op="IN", value=list(vals)))
                notes.append(
                    f"[FILTER_REPAIR] {var}.{prop} cannot equal {len(vals)} values at once; "
                    f"read as either/or: {var}.{prop} IN {vals!r}. For 'both A and B' use one "
                    "hop per entity instead."
                )
            return tuple(out)

        root_filters = merge(spec.root_var, spec.root_filters)
        hops = tuple(
            hop.model_copy(update={"dst_filters": merge(hop.dst_var, hop.dst_filters)})
            for hop in spec.hops
        )
        if not notes:
            return spec, ()
        return spec.model_copy(update={"root_filters": root_filters, "hops": hops}), tuple(notes)

    @staticmethod
    def _merge_duplicate_hops(
        spec: AggregatePlanSpec,
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Drop a hop identical to an earlier one (same source, relationship, direction, label
        and filters) and point its variables at the original. Mandatory hops share one MATCH
        clause, where a verbatim copy would otherwise demand a second, distinct edge."""
        if spec.match_any:
            return spec, ()

        def signature(hop: Any) -> tuple[Any, ...]:
            return (
                hop.src_var, hop.rel_type, hop.direction, hop.src_label, hop.dst_label,
                hop.optional, hop.dst_entity_ref,
                frozenset(f.model_dump_json() for f in hop.dst_filters),
                frozenset(f.model_dump_json() for f in hop.edge_filters),
            )

        rename: dict[str, str] = {}
        kept: list[Any] = []
        seen: dict[tuple[Any, ...], Any] = {}
        for hop in spec.hops:
            if hop.src_var in rename:
                hop = hop.model_copy(update={"src_var": rename[hop.src_var]})
            original = seen.get(signature(hop))
            if original is not None:
                rename[hop.dst_var] = original.dst_var
                rename[hop.rel_var] = original.rel_var
                continue
            seen[signature(hop)] = hop
            kept.append(hop)
        if not rename:
            return spec, ()

        def remap(ref: str | None) -> str | None:
            if ref is None:
                return None
            var, dot, rest = ref.partition(".")
            return f"{rename.get(var, var)}{dot}{rest}"

        update: dict[str, Any] = {
            "hops": tuple(kept),
            "return_fields": tuple(remap(f) or f for f in spec.return_fields),
            "group_by": tuple(remap(g) or g for g in spec.group_by),
            "sort_by": remap(spec.sort_by),
            "agg_var": remap(spec.agg_var),
            "target_var": remap(spec.target_var) or spec.target_var,
            "absence_constraints": tuple(
                a.model_copy(update={"src_var": rename.get(a.src_var, a.src_var)})
                for a in spec.absence_constraints
            ),
        }
        merged = sorted(k for k in rename if any(h.dst_var == rename[k] for h in kept))
        note = (
            f"[FILTER_REPAIR] hop(s) {merged} duplicate an earlier hop exactly; merged them "
            f"into {sorted({rename[k] for k in merged})}."
        )
        return spec.model_copy(update=update), (note,)

    def _repair_schema_misuse(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Attribute hops, relationship-named filters and `var.prop` agg_props (ast_repair)."""
        notes: list[str] = []
        spec, step_notes = fold_attribute_hops(
            spec, self.registry, attr_first=self.ast_repair_v2
        )
        notes.extend(step_notes)
        spec, step_notes = relationship_filters_to_hops(spec, self.registry)
        notes.extend(step_notes)
        spec, agg_notes = split_qualified_agg_prop(spec)
        notes.extend(agg_notes)
        spec, count_notes = count_of_named_entity_property(spec, self.registry)
        notes.extend(count_notes)
        return spec, tuple(notes)

    def _repair_before_compile(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Every deterministic rewrite that needs no query result, in its fixed order."""
        if not self.ast_repair:
            spec, var_notes = self._rename_colliding_rel_vars(spec)
            if self.distinct_by_node and not has_distinct_value_cue(self.question):
                spec = spec.model_copy(update={"distinct_rows": "node"})
            return spec, var_notes
        spec, schema_notes = self._repair_schema_misuse(spec)
        spec, var_notes = self._rename_colliding_rel_vars(spec)
        var_notes = (*schema_notes, *var_notes)
        spec, ref_notes = self._repair_entity_refs(spec)
        spec, filter_notes = self._resolve_duplicated_equalities(spec)
        spec, move_notes = self._move_root_filters_to_hops(spec)
        spec, in_notes = self._merge_conflicting_equalities(spec)
        spec, dup_notes = self._merge_duplicate_hops(spec)
        spec, or_notes = either_or_to_match_any(spec, self.question)
        spec, group_notes = implicit_group_keys(spec)
        if self.distinct_by_node and not has_distinct_value_cue(self.question):
            spec = spec.model_copy(update={"distinct_rows": "node"})
        sort_notes: tuple[str, ...] = ()
        if self.ast_repair_v3:
            # Before superlative_one, which leaves UNWIND row streams alone.
            spec, sort_notes = unwind_scalar(spec, self.registry)
        if self.ast_repair_v2:
            spec, agg_sort_notes = aggregate_sort_refs(spec, self.registry, self.question)
            spec, dedupe_notes = dedupe_return_fields(spec, self.registry)
            sort_notes = (*sort_notes, *agg_sort_notes, *dedupe_notes)
        if self.superlative_one:
            spec, sup_notes = superlative_one(spec, self.registry, self.question)
            sort_notes = (*sort_notes, *sup_notes)
        if self.ast_repair_v3:
            spec, v3_notes = ast_repair_v3(spec, self.registry, self.question)
            sort_notes = (*sort_notes, *v3_notes)
        if self.ast_repair_v4:
            spec, v4_notes = ast_repair_v4(spec, self.registry, self.question)
            sort_notes = (*sort_notes, *v4_notes)
        if self.ast_repair_v5:
            spec, date_notes = date_literals(spec, self.registry)
            sort_notes = (*sort_notes, *date_notes)
        return spec, (
            *var_notes, *ref_notes, *filter_notes, *move_notes, *in_notes,
            *dup_notes, *or_notes, *group_notes, *sort_notes,
        )

    @staticmethod
    def _rename_colliding_rel_vars(
        spec: AggregatePlanSpec,
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """A rel_var equal to a node variable (`-[target1]->(target1)`) is a Cypher type error;
        give such relationships fresh names."""
        node_vars = {spec.root_var} | {h.src_var for h in spec.hops} | {
            h.dst_var for h in spec.hops
        }
        taken = set(node_vars)
        notes: list[str] = []
        hops = []
        for idx, hop in enumerate(spec.hops):
            if hop.rel_var in taken:
                fresh = f"r{idx}"
                n = idx
                while fresh in taken:
                    n += 1
                    fresh = f"r{n}"
                notes.append(
                    f"[AST_REPAIR] rel_var {hop.rel_var!r} reuses a variable name; "
                    f"renamed to {fresh!r}."
                )
                hop = hop.model_copy(update={"rel_var": fresh})
            taken.add(hop.rel_var)
            hops.append(hop)
        if not notes:
            return spec, ()
        return spec.model_copy(update={"hops": tuple(hops)}), tuple(notes)

    def _move_root_filters_to_hops(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """A root equality whose value no root node has, but which names the destination of
        exactly one hop, belongs on that hop (e.g. root `TerroristAttack.name = 'shotgun'`
        beside a hop to Weapon)."""
        notes: list[str] = []
        keep_root: list[PropertyFilter] = []
        hops = list(spec.hops)
        probes = 0
        for f in spec.root_filters:
            if (
                f.op != "="
                or f.is_date
                or not isinstance(f.value, str)
                or probes >= self._MAX_FILTER_PROBES
            ):
                keep_root.append(f)
                continue
            probes += 1
            if self._value_exists(spec.root_label, f) is not False:
                keep_root.append(f)
                continue
            matches: list[tuple[int, PropertyFilter]] = []
            for idx, hop in enumerate(hops):
                if not hop.dst_label or hop.dst_label == spec.root_label:
                    continue
                prop = f.prop if self.registry.label_has_property(hop.dst_label, f.prop) else (
                    "name"
                )
                moved = PropertyFilter(prop=prop, op="=", value=f.value)
                if probes < self._MAX_FILTER_PROBES * 2 and self._value_exists(
                    hop.dst_label, moved
                ):
                    matches.append((idx, moved))
                probes += 1
            if len(matches) != 1:
                keep_root.append(f)
                continue
            idx, moved = matches[0]
            hop = hops[idx]
            same_prop = [g for g in hop.dst_filters if g.op == "=" and g.prop == moved.prop]
            if any(g.value == moved.value for g in same_prop):
                notes.append(
                    f"[FILTER_REPAIR] {spec.root_label}.{f.prop} = {f.value!r} matches no "
                    f"{spec.root_label}; it names the {hop.dst_label} on hop {hop.dst_var}, "
                    "which already has it; removed from the root."
                )
                continue
            if same_prop:
                keep_root.append(f)
                continue
            hops[idx] = hop.model_copy(update={"dst_filters": (*hop.dst_filters, moved)})
            notes.append(
                f"[FILTER_REPAIR] {spec.root_label}.{f.prop} = {f.value!r} matches no "
                f"{spec.root_label}; it names a {hop.dst_label}, so it was moved to hop "
                f"{hop.dst_var} as {hop.dst_var}.{moved.prop}."
            )
        if not notes:
            return spec, ()
        return (
            spec.model_copy(update={"root_filters": tuple(keep_root), "hops": tuple(hops)}),
            tuple(notes),
        )

    @staticmethod
    def _value_filter_slots(spec: AggregatePlanSpec) -> list[tuple[int, str, PropertyFilter]]:
        """(hop index or -1 for the root, node label, filter) for each node `=`/IN filter."""
        slots: list[tuple[int, str, PropertyFilter]] = [
            (-1, spec.root_label, f) for f in spec.root_filters if f.op in ("=", "IN")
        ]
        for idx, hop in enumerate(spec.hops):
            if hop.dst_label:
                slots.extend(
                    (idx, hop.dst_label, f) for f in hop.dst_filters if f.op in ("=", "IN")
                )
        return slots

    def _missing_values(self, label: str, flt: PropertyFilter) -> list[Any]:
        """Values of an `=`/IN filter that no `label` node has (unknown probes count as found)."""
        values = flt.value if flt.op == "IN" and isinstance(flt.value, list) else [flt.value]
        return [
            v
            for v in values
            if self._value_exists(label, flt.model_copy(update={"op": "=", "value": v}))
            is False
        ]

    def _repair_phantom_values(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Replace a string filter value no node has by its unique existing spelling variant
        (plural/singular, case): 'bullets' -> 'bullet', 'Semi-Automatic Pistol' -> '...'."""
        notes: list[str] = []
        root_filters = list(spec.root_filters)
        hops = list(spec.hops)
        probes = 0
        for slot, label, flt in self._value_filter_slots(spec):
            if flt.is_date or probes >= self._MAX_FILTER_PROBES * 3:
                continue
            values = flt.value if flt.op == "IN" and isinstance(flt.value, list) else [flt.value]
            new_values = list(values)
            for i, v in enumerate(values):
                if not isinstance(v, str):
                    continue
                probes += 1
                one = flt.model_copy(update={"op": "=", "value": v})
                if self._value_exists(label, one) is not False:
                    continue
                for variant in _value_variants(v):
                    probes += 1
                    if self._value_exists(label, one.model_copy(update={"value": variant})):
                        new_values[i] = variant
                        notes.append(
                            f"[VALUE_REPAIR] no {label} has {flt.prop} = {v!r}; "
                            f"used the existing {variant!r}."
                        )
                        break
            if new_values == values:
                continue
            fixed = flt.model_copy(
                update={"value": new_values if flt.op == "IN" else new_values[0]}
            )
            if slot < 0:
                root_filters = [fixed if f is flt else f for f in root_filters]
            else:
                hop = hops[slot]
                hops[slot] = hop.model_copy(update={
                    "dst_filters": tuple(fixed if f is flt else f for f in hop.dst_filters)
                })
        if not notes:
            return spec, ()
        return (
            spec.model_copy(update={"root_filters": tuple(root_filters), "hops": tuple(hops)}),
            tuple(notes),
        )

    def _relocate_missing_names(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """Round 11: a name no node of its label has, but nodes of one other label do, moves to
        a node of that label (`relocate_name_filter`)."""
        notes: list[str] = []
        for slot, raw_label, flt in self._value_filter_slots(spec)[: self._MAX_FILTER_PROBES]:
            if flt.prop != "name" or not self._missing_values(raw_label, flt):
                continue
            label = self.registry.resolve_label(raw_label)
            values = flt.value if flt.op == "IN" and isinstance(flt.value, list) else [flt.value]
            carriers = [
                other
                for other in self.registry.labels
                if other != label
                and all(
                    self._value_exists(other, flt.model_copy(update={"op": "=", "value": v}))
                    for v in values
                )
            ]
            var = spec.root_var if slot < 0 else spec.hops[slot].dst_var
            for carrier in carriers:
                moved, moved_notes = relocate_name_filter(
                    spec, self.registry, var=var, flt=flt, label=carrier, value=flt.value,
                    unique=len(carriers) == 1,
                )
                if moved_notes:
                    spec = moved
                    notes.extend(moved_notes)
                    break
        if notes:
            spec, or_notes = either_or_to_match_any(spec, self.question)
            notes.extend(or_notes)
        return spec, tuple(notes)

    def _run_repaired(
        self, spec: AggregatePlanSpec
    ) -> tuple[CompiledQuery, Any, tuple[dict[str, Any], ...]] | None:
        """Result of a repaired query, or None when it fails or is empty (the original stays)."""
        try:
            compiled = self.compiler.compile_aggregate_project(spec)
            result = self.client.execute_compiled(compiled)
        except Exception:  # noqa: BLE001 - a repair may never turn a valid query into an error
            return None
        rows = tuple(dict(r) for r in result.rows)
        return None if _is_empty_result(spec, rows) else (compiled, result, rows)

    def _repair_compare_names(
        self, spec: AggregatePlanSpec
    ) -> tuple[AggregatePlanSpec, tuple[str, ...]]:
        """A compared name no node has: use its unique existing spelling variant (a leading
        'the', case, plural), else name the closest existing names."""
        assert spec.compare is not None
        label = self.registry.resolve_label(spec.root_label)
        names = list(spec.compare.names)
        notes: list[str] = []
        for i, v in enumerate(names):
            if self._value_exists(label, PropertyFilter(prop="name", op="=", value=v)) is not False:
                continue
            stripped = v[4:] if v.lower().startswith("the ") else v
            variants = [stripped, *_value_variants(stripped)] if stripped != v else (
                _value_variants(v)
            )
            hit = next(
                (
                    w for w in dict.fromkeys(variants)
                    if self._value_exists(label, PropertyFilter(prop="name", op="=", value=w))
                ),
                None,
            )
            if hit is not None:
                names[i] = hit
                notes.append(f"[VALUE_REPAIR] no {label} is named {v!r}; used {hit!r}.")
            else:
                close = self._closest_names(label, v)
                notes.append(
                    f"compare name {v!r} matches no {label}"
                    + (f"; closest names: {close}" if close else "")
                    + ". Copy the exact name (ANCHOR_SEARCH) and call again."
                )
        if names == list(spec.compare.names):
            return spec, tuple(notes)
        fixed = spec.compare.model_copy(update={"names": tuple(names)})
        return spec.model_copy(update={"compare": fixed}), tuple(notes)

    def _closest_names(self, label: str, value: Any, *, k: int = 3) -> list[str]:
        """Up to k names of `label` nodes that fulltext-match `value` (suggestions only)."""
        if not isinstance(value, str) or not value.strip():
            return []
        try:
            compiled = self.compiler.compile_fulltext_search(
                value, channel="identity", labels=[label], limit=k
            )
            eids = [str(r["element_id"]) for r in self.client.execute_compiled(compiled).rows]
            hyd, _ = self._hydrate_map(eids)
        except Exception:  # noqa: BLE001 - suggestions are best-effort
            return []
        names = []
        for eid in eids:
            props = hyd.get(eid, {})
            props = props.get("props", props) if isinstance(props, dict) else {}
            name = props.get("name") if isinstance(props, dict) else None
            if isinstance(name, str) and name not in names:
                names.append(name)
        return names

    def _zero_row_diagnosis(self, spec: AggregatePlanSpec) -> tuple[str, ...]:
        """For an empty result, name each filter value that matches no node of its label, the
        labels that do carry it, and the closest existing names."""
        notes: list[str] = []
        for _, label, flt in self._value_filter_slots(spec)[: self._MAX_FILTER_PROBES]:
            for value in self._missing_values(label, flt):
                probe = flt.model_copy(update={"op": "=", "value": value})
                elsewhere = [
                    other
                    for other in self.registry.labels
                    if other != label and self._value_exists(other, probe)
                ]
                if elsewhere:
                    where = f" (found on: {', '.join(elsewhere)})"
                else:
                    close = self._closest_names(label, value)
                    where = (
                        f" (no node has it; closest {label} names: {close!r})"
                        if close
                        else " (no node has it)"
                    )
                notes.append(
                    f"[ZERO_ROW_DIAGNOSIS] {label}.{flt.prop} = {value!r} matches no "
                    f"{label} node{where}."
                )
        return tuple(notes)

    _MAX_RELAXATIONS = 6

    def _conflict_diagnosis(self, spec: AggregatePlanSpec) -> tuple[str, ...]:
        """All filter values exist but the conjunction is empty: drop one constraint at a time
        and report those whose removal yields rows. The agent learns which constraint (wrong
        node, relationship or direction) to re-read instead of declaring the answer empty."""
        did = self.compiler.domain_id_prop
        base = spec.model_copy(update={
            "agg_fn": None, "agg_var": None, "agg_prop": None, "group_by": (),
            "having_filters": (), "sort_by": None, "unwind_prop": None,
            "chained_aggregations": False, "target_var": spec.root_var,
            "return_fields": (f"{spec.root_var}.{did}",), "limit": 1,
        })
        candidates: list[tuple[str, AggregatePlanSpec]] = []
        for f in spec.root_filters:
            candidates.append((
                f"{spec.root_var}.{f.prop} {f.op} {f.value!r}",
                base.model_copy(update={
                    "root_filters": tuple(g for g in spec.root_filters if g is not f)
                }),
            ))
        used_as_src = {h.src_var for h in spec.hops}
        for idx, hop in enumerate(spec.hops):
            for attr in ("dst_filters", "edge_filters"):
                for f in getattr(hop, attr):
                    new_hop = hop.model_copy(update={
                        attr: tuple(g for g in getattr(hop, attr) if g is not f)
                    })
                    var = hop.dst_var if attr == "dst_filters" else hop.rel_var
                    candidates.append((
                        f"{var}.{f.prop} {f.op} {f.value!r}",
                        base.model_copy(update={
                            "hops": (*spec.hops[:idx], new_hop, *spec.hops[idx + 1:])
                        }),
                    ))
            if hop.dst_var not in used_as_src and hop.dst_var != spec.root_var:
                candidates.append((
                    f"the hop ({hop.src_var})-[:{hop.rel_type}]-(:{hop.dst_label})",
                    base.model_copy(update={
                        "hops": (*spec.hops[:idx], *spec.hops[idx + 1:])
                    }),
                ))
        culprits: list[str] = []
        for desc, relaxed in candidates[: self._MAX_RELAXATIONS]:
            try:
                rows = self.client.execute_compiled(
                    self.compiler.compile_aggregate_project(relaxed)
                ).rows
            except Exception:  # noqa: BLE001 - a failed relaxation is simply not reported
                continue
            if rows:
                culprits.append(desc)
        if not culprits:
            return ()
        return (
            "[CONFLICT_DIAGNOSIS] every filter value exists, but together they match nothing. "
            f"Dropping any one of these makes the query non-empty: {'; '.join(culprits)}. "
            "Re-read the question: one of them is likely on the wrong node, relationship or "
            "direction; fix it rather than declaring the answer empty.",
        )

    def _exec_aggregate_project(
        self,
        args: AggregateProjectInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        parent_handles: tuple[str, ...] = ()
        source_eids: tuple[str, ...] = ()
        handle_notes: tuple[str, ...] = ()
        if args.source_handle is not None and args.source_handle not in workspace.pools:
            # Models re-run a full AST with their own table handle (or an invented one) as
            # source; the AST alone defines the rows, so the handle is dropped, not fatal.
            handle_notes = (
                f"source_handle {args.source_handle!r} is not an existing pool and was "
                "ignored; the AST's root filters define the rows.",
            )
        elif args.source_handle is not None:
            pool = workspace.get_pool(args.source_handle)
            root_label = (
                args.plan_spec.root_label if args.plan_spec is not None else args.root_label
            )
            try:
                norm_root = self.registry.resolve_label(root_label) if root_label else None
            except SchemaRepairError:
                norm_root = None
            if norm_root and pool.labels_present and norm_root not in pool.labels_present:
                # A pool of e.g. Weapons cannot seed a TerroristAttack root; seeding it anyway
                # returns 0 rows. The AST's own filters say which roots are meant.
                handle_notes = (
                    f"source_handle {args.source_handle!r} holds "
                    f"{list(pool.labels_present)} nodes, not {norm_root}; it was ignored "
                    "and the AST's filters define the rows.",
                )
            else:
                parent_handles = (args.source_handle,)
                source_eids = pool.element_ids()

        if args.plan_spec is not None:
            spec = args.plan_spec
            if source_eids and not spec.root_element_ids and spec.root_entity_ref is None:
                spec = spec.model_copy(update={"root_element_ids": source_eids})
            if args.clause_ids and not spec.bound_clause_ids:
                spec = spec.model_copy(update={"bound_clause_ids": args.clause_ids})
        else:
            assert args.root_label is not None
            spec = AggregatePlanSpec(
                root_var=args.root_var,
                root_label=args.root_label,
                root_entity_ref=args.root_entity_ref,
                root_element_ids=source_eids,
                root_filters=args.root_filters,
                hops=args.hops,
                absence_constraints=args.absence_constraints,
                target_var=args.target_var,
                unwind_prop=args.unwind_prop,
                group_by=args.group_by,
                agg_fn=args.agg_fn,
                agg_var=args.agg_var,
                agg_prop=args.agg_prop,
                agg_alias=args.agg_alias,
                return_fields=args.return_fields,
                having_filters=args.having_filters,
                sort_by=args.sort_by,
                sort_dir=args.sort_dir,
                limit=args.limit,
                distinct_entity=args.distinct_entity,
                is_union_plan=args.is_union_plan,
                match_any=args.match_any,
                chained_aggregations=args.chained_aggregations,
                compare=args.compare,
                bound_clause_ids=args.clause_ids,
            )

        spec, repair_notes = self._repair_before_compile(spec)
        filter_notes = (*handle_notes, *repair_notes)
        try:
            compiled = self.compiler.compile_aggregate_project(spec)
        except SchemaRepairError as exc:
            unrequested = (
                self.ast_repair_v2
                and exc.error_code == "DEGENERATE_AGGREGATION"
                and not has_aggregation_cue(self.question)
            )
            rewritten = (
                rewrite_degenerate_aggregation(
                    spec, self.registry,
                    # Round 6: counting the other end needs a counting question ('sorted by
                    # date of birth' is no count; round 4 §4.2).
                    count_other_end=self.ast_repair_v2
                    and (not self.ast_repair_v3 or has_count_cue(self.question)),
                )
                if exc.error_code == "DEGENERATE_AGGREGATION" and not unrequested
                else None
            )
            if unrequested:
                # Round 4: the question asks for no aggregate; the table is the plain fields.
                rewritten = (
                    spec.model_copy(update={
                        "agg_fn": None, "agg_var": None, "agg_prop": None, "group_by": (),
                    }),
                    (
                        "[AST_REPAIR] the question asks for no count or aggregate; dropped "
                        f"{spec.agg_fn} and group_by and returned the fields.",
                    ),
                )
            if rewritten is None or not self.ast_repair:
                raise
            spec, agg_notes = rewritten
            filter_notes = (*filter_notes, *agg_notes)
            compiled = self.compiler.compile_aggregate_project(spec)
        qres = self.client.execute_compiled(compiled)
        rows = tuple(dict(r) for r in qres.rows)
        row_cap_hit = bool(getattr(qres, "row_cap_hit", False))
        if row_cap_hit:
            filter_notes = (
                *filter_notes,
                f"[ROW_CAP] the table has more than {len(rows)} rows; only the first {len(rows)} "
                "were read. Add the question's filters (or an aggregate) to narrow it.",
            )
        empty_certificate: dict[str, Any] | None = None
        if _is_empty_result(spec, rows):
            repaired, value_notes = (
                self._repair_compare_names(spec)
                if spec.compare is not None
                else self._repair_phantom_values(spec)
            )
            if value_notes and self.ast_repair:
                r_compiled = self.compiler.compile_aggregate_project(repaired)
                r_res = self.client.execute_compiled(r_compiled)
                r_rows = tuple(dict(r) for r in r_res.rows)
                if not _is_empty_result(repaired, r_rows):
                    spec, compiled, qres, rows = repaired, r_compiled, r_res, r_rows
                    filter_notes = (*filter_notes, *value_notes)
        if self.ast_repair_v5 and self.ast_repair:
            for rule in ("relocate", "twin"):
                if rule == "twin":
                    fixed, v5_notes = twin_answer(spec, self.registry, self.question)
                elif _is_empty_result(spec, rows):
                    fixed, v5_notes = self._relocate_missing_names(spec)
                else:
                    continue
                ran = self._run_repaired(fixed) if v5_notes else None
                if ran is not None:
                    spec, (compiled, qres, rows) = fixed, ran
                    row_cap_hit = bool(getattr(qres, "row_cap_hit", False))
                    filter_notes = (*filter_notes, *v5_notes)
        if _is_empty_result(spec, rows):
            phantom_notes = (
                self._repair_compare_names(spec)[1]
                if spec.compare is not None
                else self._zero_row_diagnosis(spec)
            )
            conflict_notes = () if phantom_notes else self._conflict_diagnosis(spec)
            filter_notes = (*filter_notes, *phantom_notes, *conflict_notes)
            empty_certificate = {
                "certified": not phantom_notes,
                "phantom_filters": list(phantom_notes),
                "conflicts": list(conflict_notes),
            }
        compiled = replace(compiled, repairs=(*compiled.warnings, *filter_notes))
        columns = tuple(rows[0].keys()) if rows else ()

        scalar_val: Any = None
        if len(rows) == 1 and len(columns) == 1:
            scalar_val = rows[0][columns[0]]

        clause_id = spec.bound_clause_ids[0] if spec.bound_clause_ids else "aggregate"
        group_witnesses: list[GroupWitness] = []
        if spec.agg_fn is not None:
            for row in rows:
                agg_val = row.get(spec.agg_alias)
                group_key = {k: v for k, v in row.items() if k != spec.agg_alias}
                exact_card = (
                    int(agg_val)
                    if spec.agg_fn in ("COUNT", "COUNT_DISTINCT") and isinstance(agg_val, int)
                    else len(rows)
                )
                group_witnesses.append(
                    GroupWitness(
                        clause_id=clause_id,
                        group_key=group_key,
                        agg_fn=spec.agg_fn,
                        agg_value=agg_val,
                        exact_cardinality=max(0, exact_card),
                        sampled_member_element_ids=(),
                        truncated=False,
                    )
                )

        opt_certs: list[OptimalityCertificate] = []
        if spec.sort_by and rows:
            sort_key = (
                spec.sort_by
                if spec.sort_by in rows[0]
                else spec.sort_by.replace(".", "_")
            )
            winner_val = rows[0].get(sort_key)
            runner_up_val = rows[1].get(sort_key) if len(rows) > 1 else None
            opt_certs.append(
                OptimalityCertificate(
                    clause_id=clause_id,
                    sort_by=spec.sort_by,
                    sort_dir=spec.sort_dir,
                    winner_element_ids=(),
                    winner_value=winner_val,
                    runner_up_value=runner_up_val,
                    total_compared=len(rows),
                )
            )

        new_ws, handle = workspace.allocate_table(
            operator=OperatorName.AGGREGATE_PROJECT,
            columns=columns,
            rows=rows,
            parent_handles=parent_handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            scalar_value=scalar_val,
            distinct_entity=spec.distinct_entity,
            group_witnesses=tuple(group_witnesses),
            optimality_certificates=tuple(opt_certs),
            bound_clause_ids=spec.bound_clause_ids,
        )

        payload_lines = tuple(
            f"row[{idx}]: "
            f"{wrap_untrusted_graph_data(json.dumps(row, ensure_ascii=False, sort_keys=True))}"
            for idx, row in enumerate(rows[: self.observation_builder.max_preview_items])
        )
        return OperatorExecutionResult(
            operator=OperatorName.AGGREGATE_PROJECT,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            parent_handles=parent_handles,
            compiled_query=compiled,
            compiled_psjs_cypher=compiled.cypher,
            psjs_fallback_mode=compiled.psjs_fallback_mode,
            raw_rows=rows,
            total_matched=len(rows),
            truncated=row_cap_hit or (spec.limit is not None and len(rows) >= spec.limit),
            payload_lines=payload_lines,
            extra_notes=(*compiled.warnings, *filter_notes),
            db_latency_ms=qres.elapsed_ms,
            data={
                "columns": list(columns),
                "rows": [dict(r) for r in rows],
                "scalar_value": scalar_val,
                "compilation_mode": compiled.compilation_mode,
                "psjs_fallback_mode": compiled.psjs_fallback_mode,
                "empty_certificate": empty_certificate,
            },
            plan_spec=spec,
        )

    # ------------------------------------------------------------------
    # 9. INSPECT_NODES
    # ------------------------------------------------------------------
    def _resolve_inspect_eids(
        self,
        args: InspectNodesInput,
        workspace: Workspace,
    ) -> tuple[list[str], tuple[str, ...], float]:
        eids: list[str] = []
        parent_handles: tuple[str, ...] = ()
        db_ms = 0.0

        # Build quick domain_id -> element_id lookup from existing workspace pools.
        did_to_eid: dict[DomainId, str] = {}
        for pool in workspace.pools.values():
            for entry in pool.entries:
                did_to_eid[entry.domain_id] = entry.element_id

        if args.handle is not None:
            pool = workspace.get_pool(args.handle)
            parent_handles = (args.handle,)
            eids.extend(pool.element_ids())

        eids.extend(args.element_ids)

        for ref in args.entity_refs:
            if ref.element_id:
                eids.append(ref.element_id)
                continue
            if ref.domain_id in did_to_eid:
                eids.append(did_to_eid[ref.domain_id])
                continue
            if self.vector_store is not None:
                looked = self.vector_store.lookup_element(ref.domain_id)
                if looked is not None and looked[0]:
                    eids.append(looked[0])
                    continue
            compiled = self.compiler.compile_exact_prop_search(
                ref.label,
                (
                    PropertyFilter(
                        prop=self.registry.domain_id_property,
                        op="=",
                        value=ref.domain_id,
                    ),
                ),
                limit=1,
            )
            qres = self.client.execute_compiled(compiled)
            db_ms += qres.elapsed_ms
            if qres.rows and qres.rows[0].get("element_id"):
                eids.append(str(qres.rows[0]["element_id"]))

        for did in args.domain_ids:
            if did in did_to_eid:
                eids.append(did_to_eid[did])
                continue
            if self.vector_store is not None:
                looked = self.vector_store.lookup_element(did)
                if looked is not None and looked[0]:
                    eids.append(looked[0])

        deduped = list(dict.fromkeys(e for e in eids if e))[: args.limit]
        return deduped, parent_handles, db_ms

    def _lookup_sidecar_text(self, domain_id: DomainId) -> str | None:
        if self.review_sidecar is None:
            return None
        if isinstance(domain_id, int) and not isinstance(domain_id, bool):
            return self.review_sidecar.get_text(domain_id)
        if isinstance(domain_id, str) and domain_id.isdigit():
            return self.review_sidecar.get_text(int(domain_id))
        return None

    def _exec_inspect_nodes(
        self,
        args: InspectNodesInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        target_eids, parent_handles, db_ms = self._resolve_inspect_eids(args, workspace)
        qres = self.client.hydrate_nodes_by_element_ids(target_eids, fields=args.fields)
        db_ms += qres.elapsed_ms

        inspected: list[dict[str, Any]] = []
        captured_nodes: list[WitnessNode] = []
        payload_lines: list[str] = []
        touched_eids: list[str] = []
        touched_dids: list[DomainId] = []

        for row in qres.rows:
            eid = str(row["element_id"])
            did: DomainId = row["domain_id"]
            labels = tuple(str(x) for x in row.get("labels", ()))
            raw_props = dict(row["props"]) if isinstance(row.get("props"), Mapping) else {}
            clean_props = sanitize_node_properties(raw_props, max_list_len=128)

            # Extract focused snippets for long text properties when query_terms are given.
            if args.query_terms:
                for text_key in ("context_text", "description", "summary", "abstract"):
                    tval = clean_props.get(text_key)
                    if isinstance(tval, str) and len(tval) > args.max_snippet_chars:
                        clean_props[text_key] = extract_keyword_snippet(
                            tval,
                            args.query_terms,
                            window_chars=args.max_snippet_chars,
                        )

            sidecar_snippet: str | None = None
            if args.include_sidecar_text:
                full_text = self._lookup_sidecar_text(did)
                if full_text:
                    sidecar_snippet = extract_keyword_snippet(
                        full_text,
                        args.query_terms,
                        window_chars=args.max_snippet_chars,
                    )

            node_record: dict[str, Any] = {
                "element_id": eid,
                "domain_id": did,
                "labels": list(labels),
                "properties": clean_props,
            }
            if sidecar_snippet is not None:
                node_record["sidecar_snippet"] = sidecar_snippet
            inspected.append(node_record)

            captured_nodes.append(
                WitnessNode(
                    domain_id=did,
                    element_id=eid,
                    labels=labels,
                    projected_props=clean_props,
                )
            )
            touched_eids.append(eid)
            touched_dids.append(did)

            serialized = json.dumps(node_record, ensure_ascii=False, sort_keys=True)
            payload_lines.append(
                f"node[{did}] labels={list(labels)}: {wrap_untrusted_graph_data(serialized)}"
            )

        new_ws = workspace.record_inspection(
            operator=OperatorName.INSPECT_NODES,
            parent_handles=parent_handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            touched_element_ids=tuple(touched_eids),
            touched_domain_ids=tuple(touched_dids),
        )
        return OperatorExecutionResult(
            operator=OperatorName.INSPECT_NODES,
            ok=True,
            workspace=new_ws,
            parent_handles=parent_handles,
            captured_nodes=tuple(captured_nodes),
            raw_rows=tuple(qres.rows),
            total_matched=len(inspected),
            payload_lines=tuple(payload_lines),
            db_latency_ms=db_ms,
            data={"nodes": inspected},
        )

    # ------------------------------------------------------------------
    # 10. SCORE_SEMANTIC
    # ------------------------------------------------------------------
    def name_gazetteer(self) -> NameGazetteer | None:
        """Round 6 verbatim-name gazetteer of this graph (None if the client cannot list names).

        Built once per graph snapshot and process: one read query per label.
        """
        loader = getattr(self.client, "name_index", None)
        if loader is None:
            return None
        manifest = getattr(self.client, "manifest", None)
        key = getattr(manifest, "db_snapshot_id", None) or str(id(self.client))
        gaz = _GAZETTEERS.get(key)
        if gaz is None:
            labels = list(self.registry.labels)
            gaz = build_gazetteer(loader(labels), labels)
            _GAZETTEERS[key] = gaz
        return gaz

    def question_similarity(
        self, question: str, domain_ids: Sequence[DomainId]
    ) -> dict[DomainId, float]:
        """Multi-field similarity of each node to the whole question ({} without vectors)."""
        if self.vector_store is None or self.embedder is None:
            return {}
        if not domain_ids or not question.strip():
            return {}
        qvec = self.embedder.encode([question], is_query=True)[0]
        scores = self.vector_store.score_candidates(
            qvec, list(dict.fromkeys(domain_ids)), channel=VectorChannel.BOTH,
            identity_weight=0.6, context_weight=0.4,
        )
        return {d: float(v) for d, v in scores.items()}

    def _exec_score_semantic(
        self,
        args: ScoreSemanticInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        pool = workspace.get_pool(args.handle)
        if self.vector_store is None or self.embedder is None:
            return OperatorExecutionResult(
                operator=OperatorName.SCORE_SEMANTIC,
                ok=False,
                workspace=workspace,
                error_code="VECTOR_STORE_UNAVAILABLE",
                error_message="SCORE_SEMANTIC requires both vector_store and embedder.",
                repair_hint="Use structural operators or INSPECT_NODES instead.",
            )

        t0 = time.perf_counter()
        qvec = self.embedder.encode([args.query_text], is_query=True)[0]
        vchan = (
            VectorChannel.IDENTITY
            if args.field_scope == "identity"
            else (
                VectorChannel.CONTEXT
                if args.field_scope == "context"
                else VectorChannel.BOTH
            )
        )
        score_map = self.vector_store.score_candidates(
            qvec,
            list(pool.domain_ids()),
            channel=vchan,
            identity_weight=args.identity_weight,
            context_weight=args.context_weight,
        )
        vec_ms = (time.perf_counter() - t0) * 1000.0

        rescored: list[tuple[float, int, PoolEntry]] = []
        for idx, entry in enumerate(pool.entries):
            sem_score = float(score_map.get(entry.domain_id, 0.0))
            updated_meta = {
                **entry.metadata,
                "semantic_score": round(sem_score, 6),
                "semantic_channel": args.field_scope,
            }
            updated_entry = entry.model_copy(
                update={"score": round(sem_score, 6), "metadata": updated_meta}
            )
            rescored.append((sem_score, idx, updated_entry))

        rescored.sort(key=lambda tup: (-tup[0], tup[1]))
        limit = args.top_k if args.top_k is not None else len(rescored)
        kept = tuple(item[2] for item in rescored[:limit])
        truncated = len(rescored) > len(kept)

        new_ws, handle = workspace.allocate_pool(
            operator=OperatorName.SCORE_SEMANTIC,
            entries=kept,
            parent_handles=(args.handle,),
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
            total_matched=pool.size(),
            truncated=truncated,
            bound_clause_ids=args.clause_ids,
        )
        payload_lines = tuple(
            f"{idx}. id={e.domain_id} sem_score={e.score:.4f} "
            f"name={wrap_untrusted_graph_data(e.display_name)}"
            for idx, e in enumerate(kept[: self.observation_builder.max_preview_items], start=1)
        )
        return OperatorExecutionResult(
            operator=OperatorName.SCORE_SEMANTIC,
            ok=True,
            workspace=new_ws,
            output_handle=handle,
            parent_handles=(args.handle,),
            total_matched=pool.size(),
            truncated=truncated,
            payload_lines=payload_lines,
            vector_latency_ms=vec_ms,
        )

    # ------------------------------------------------------------------
    # 11. SUBMIT_WITNESS (exempt from memoization)
    # ------------------------------------------------------------------
    def _exec_submit_witness(
        self,
        args: SubmitWitnessInput,
        workspace: Workspace,
    ) -> OperatorExecutionResult:
        parent_handles: tuple[str, ...] = ()
        if args.target_handle is not None:
            if not workspace.has_handle(args.target_handle):
                raise KeyError(f"Unknown handle '{args.target_handle}' in SUBMIT_WITNESS")
            parent_handles = (args.target_handle,)

        compiled_query: CompiledQuery | None = None
        compiled_cypher: str | None = None
        psjs_fallback = False
        extra_notes: tuple[str, ...] = ()
        if args.compiled_plan_spec is not None and args.target_handle in workspace.tables:
            # The table already carries the query that built it, with the executor's repairs.
            # Models copy their *raw* AGGREGATE_PROJECT arguments here; compiling those again
            # re-raised errors the repairs had fixed (DEGENERATE_AGGREGATION on a correct
            # table: 15/400 CB dev runs, which then "fixed" the right answer into a wrong one).
            args = args.model_copy(update={"compiled_plan_spec": None})
            extra_notes = (
                f"compiled_plan_spec ignored: table '{args.target_handle}' already carries "
                "the query that built it.",
            )
        if args.compiled_plan_spec is not None:
            compiled_query = self.compiler.compile_aggregate_project(args.compiled_plan_spec)
            compiled_cypher = compiled_query.cypher
            psjs_fallback = compiled_query.psjs_fallback_mode

        submission = WitnessSubmissionPayload(
            target_handle=args.target_handle,
            claimed_clause_ids=args.claimed_clause_ids,
            rationale=args.rationale,
            reasoning_summary=args.reasoning_summary,
            answer_fields=args.answer_fields,
            empty_verified=args.empty_verified,
            spot_check_ack_hash=args.spot_check_ack_hash,
            compiled_plan_spec=args.compiled_plan_spec,
            compiled_psjs_cypher=compiled_cypher,
            psjs_fallback_mode=psjs_fallback,
        )

        new_ws = workspace.record_inspection(
            operator=OperatorName.SUBMIT_WITNESS,
            parent_handles=parent_handles,
            arguments=args.model_dump(mode="json", exclude={"plan_revision"}),
        )
        summary_line = (
            f"SUBMIT_WITNESS recorded: target_handle={args.target_handle} "
            f"empty_verified={args.empty_verified} "
            f"claimed_clauses={list(args.claimed_clause_ids)} "
            f"spot_check_ack={'set' if args.spot_check_ack_hash else 'none'}"
        )
        return OperatorExecutionResult(
            operator=OperatorName.SUBMIT_WITNESS,
            ok=True,
            workspace=new_ws,
            output_handle=args.target_handle,
            parent_handles=parent_handles,
            compiled_query=compiled_query,
            compiled_psjs_cypher=compiled_cypher,
            psjs_fallback_mode=psjs_fallback,
            submission_payload=submission,
            payload_lines=(summary_line,),
            data=submission.model_dump(mode="json"),
            extra_notes=extra_notes,
        )
