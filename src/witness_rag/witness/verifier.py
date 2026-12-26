"""Deterministic ClauseVerifier with Regime routing and Dual Anti-Wrong-Row Guardrails (U5, R8).

Implements:
- Pure deterministic routing between REGIME_A (`OutputMode.EXACT_TABLE`) and REGIME_B
  (`OutputMode.RANKED_ENTITIES`) from `QueryRequest.output_mode` + `ClausePlan` (never LLM-guessed).
- Exhaustive HARD-clause grounding verification and `empty_verified` execution proof check.
- Rejection budget tracking (`max_rejections=2` per F2, counting standard rejections + spot-checks).
- Regime A Dual Guardrails against "executing-yet-wrong-rows":
  (a) Deterministic 0-LLM `Clause-to-AST` Coverage Check over `CompiledQuery`.
  (b) Conditional 1-Row Witness Spot-Check with SHA-256 query hash handshake and Phase-1 row cache.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.compiler.ast_compiler import CompiledQuery
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseStatus,
    ClauseType,
    EntityRef,
    OperatorName,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.cues import has_aggregation_cue, has_attribute_literal_cue
from witness_rag.memory.workspace import Workspace
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import GraphQueryClient, WitnessSubmissionPayload
from witness_rag.operators.observation import (
    count_tokens,
    truncate_to_token_budget,
    wrap_untrusted_graph_data,
)

RegimeName = Literal["REGIME_A", "REGIME_B"]

_RETRIEVAL_EXECUTION_OPS: frozenset[OperatorName] = frozenset(
    {
        OperatorName.ANCHOR_SEARCH,
        OperatorName.TYPED_EXPAND,
        OperatorName.PATTERN_INTERSECT,
        OperatorName.SET_COMBINE,
        OperatorName.CHECK_ABSENCE,
        OperatorName.AGGREGATE_PROJECT,
    }
)


class VerificationFeedback(BaseModel):
    """Structured deterministic verifier decision returned on SUBMIT_WITNESS."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted: bool
    regime: RegimeName
    missing_hard_clause_ids: tuple[str, ...] = Field(default=())
    reason_code: str = Field(min_length=1)
    message: str
    spot_check_required: bool = False
    spot_check_hash: str | None = None
    spot_check_sample: dict[str, Any] | None = None
    cached_phase1_rows: tuple[dict[str, Any], ...] | None = None
    repair_hints: tuple[str, ...] = Field(default=())


def route_regime(request: QueryRequest, clause_plan: ClausePlan) -> RegimeName:
    """Deterministically select REGIME_A vs REGIME_B from QueryRequest.output_mode + ClausePlan.

    NEVER trusts any LLM-claimed output mode (R8):
    - `OutputMode.EXACT_TABLE` -> `REGIME_A` (exact EX + PSJS + why-provenance/certificates).
    - `OutputMode.RANKED_ENTITIES` -> `REGIME_B` (per-candidate minimal witness + WitnessRank).
    """
    _ = clause_plan.has_soft_clauses()  # Validated ClausePlan structure.
    if request.output_mode == OutputMode.EXACT_TABLE:
        return "REGIME_A"
    return "REGIME_B"


def compute_compiled_query_hash(compiled: CompiledQuery) -> str:
    """Compute canonical SHA-256 hash over `(compiled.cypher, canonical_params)`."""
    payload = {
        "cypher": compiled.cypher,
        "params": compiled.params,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _schema_default_count_ceiling(registry: SchemaSymbolRegistry) -> int:
    total_nodes = sum(registry.profile.node_counts.values())
    max_edges = max(
        (rp.edge_count for rp in registry.profile.relation_profiles),
        default=0,
    )
    return max(total_nodes, max_edges)


def _is_count_query(compiled: CompiledQuery) -> bool:
    lower = compiled.cypher.lower()
    return compiled.has_aggregation and "count(" in lower


def _rows_exceed_count_ceiling(
    rows: Sequence[Mapping[str, Any]],
    ceiling: int,
) -> tuple[bool, int | None]:
    if ceiling <= 0:
        return False, None
    max_seen: int | None = None
    for row in rows:
        for val in row.values():
            if isinstance(val, bool):
                continue
            if isinstance(val, int | float) and val > ceiling:
                int_val = int(val)
                if max_seen is None or int_val > max_seen:
                    max_seen = int_val
    return (max_seen is not None), max_seen


def _build_compact_spot_check_sample(
    *,
    compiled: CompiledQuery,
    rows: Sequence[Mapping[str, Any]],
    triggers: Sequence[str],
    explicit_sample: Mapping[str, Any] | None = None,
    max_tokens: int = 120,
) -> dict[str, Any]:
    """Build a compact ~80-120 token 1-row witness sample safely wrapped for LLM inspection."""
    first_row: dict[str, Any] = dict(explicit_sample) if explicit_sample is not None else (
        dict(rows[0]) if rows else {}
    )
    row_json = json.dumps(first_row, sort_keys=True, ensure_ascii=False, default=str)
    if count_tokens(row_json) > max(40, max_tokens - 40):
        row_json, _ = truncate_to_token_budget(row_json, max(40, max_tokens - 40))

    return {
        "triggers": list(triggers),
        "active_rel_types": list(compiled.active_rel_types),
        "active_label_pairs": [list(p) for p in compiled.active_label_pairs],
        "psjs_fallback_mode": compiled.psjs_fallback_mode,
        "total_rows": len(rows),
        "sample_row": wrap_untrusted_graph_data(row_json),
    }


def _fold(text: str) -> str:
    return (text or "").casefold().replace("\u2019", "'").replace("\u2018", "'")


def _named_in(question: str, name: str | None) -> bool:
    """True when the entity's name occurs verbatim (case/apostrophe-insensitive)."""
    return bool(name) and _fold(str(name)).strip() in _fold(question)


def _question_literal_text(
    question: str, clause_plan: ClausePlan, compiled: CompiledQuery | None
) -> str:
    """The question with every bound entity name removed ('2021 Kabul Airlift' is a name,
    not a year to filter on)."""
    names: set[str] = {
        str(ref.canonical_name)
        for c in clause_plan.clauses
        for ref in c.pinned_entities
        if ref.canonical_name
    }
    if compiled is not None:
        for _label, _prop, value in compiled.equality_bindings:
            values = value if isinstance(value, list | tuple) else (value,)
            names.update(str(v) for v in values if isinstance(v, str))
    text = _fold(question)
    for name in sorted(names, key=len, reverse=True):
        if len(name.strip()) >= 3:
            text = text.replace(_fold(name).strip(), " ")
    return text


def _repair_hint_for_clause(clause: Clause) -> str:
    if clause.type == ClauseType.ANCHOR_ENTITY:
        return (
            f"Ground anchor clause '{clause.clause_id}' ({clause.target_role}) using "
            "ANCHOR_SEARCH and pin its EntityRef."
        )
    if clause.type == ClauseType.STRUCTURAL_REL:
        return (
            f"Ground structural relation clause '{clause.clause_id}' ({clause.target_role}) "
            "via TYPED_EXPAND, PATTERN_INTERSECT, or AGGREGATE_PROJECT hops."
        )
    if clause.type == ClauseType.ATTRIBUTE_PREDICATE:
        return (
            f"Apply attribute predicate for clause '{clause.clause_id}' ({clause.target_role}) "
            "via prop_filters/root_filters/dst_filters."
        )
    if clause.type == ClauseType.NEGATION_ABSENCE:
        return (
            f"Verify negation clause '{clause.clause_id}' ({clause.target_role}) using "
            "CHECK_ABSENCE or absence_constraints (NOT EXISTS)."
        )
    if clause.type == ClauseType.AGGREGATION_ORDER:
        return (
            f"Execute aggregation/ordering clause '{clause.clause_id}' ({clause.target_role}) "
            "via AGGREGATE_PROJECT."
        )
    return f"Provide verifiable evidence for clause '{clause.clause_id}' ({clause.target_role})."


# Round 2 D2/D3 (answer_shape_checks): question wording that fixes the table's shape.
_NAMES_AND_COUNT_RE = re.compile(
    r"\bnames?\b.*\band (?:how many|the (?:number|count) of)\b", re.IGNORECASE | re.DOTALL
)
_SAME_AS_RE = re.compile(r"\bsame\b.+\bas\b", re.IGNORECASE | re.DOTALL)
# Round 4 (shape_checks_v2).
_COUNT_QUESTION_RE = re.compile(
    r"^\s*(?:how many|what is the (?:total )?number of|what is the count of|count)\b",
    re.IGNORECASE,
)
_PER_ITEM_RE = re.compile(r"\b(?:each|per|every|respectively)\b", re.IGNORECASE)
_COMPARATIVE_RE = re.compile(
    r"\b(?:more|less|fewer|higher|lower|longer|shorter|later|earlier|older|younger|larger|"
    r"smaller|bigger|heavier|lighter|taller|greater|first|last|before|after)\b",
    re.IGNORECASE,
)
_YES_NO_SAME_RE = re.compile(
    r"^\s*(?:do|does|did|is|are|was|were|has|have|had)\b.*\b(?:same|share|shared|equal|"
    r"identical)\b",
    re.IGNORECASE | re.DOTALL,
)
# A choice between two named entities: '...[,:] A or B?' closing the question, or
# 'Which X, A or B, ...?' in the middle of it.
_CHOICE_OF_TWO_RE = re.compile(
    r"(?:[,:]\s*[^,:?]+?\s+or\s+[^,:?]+\?\s*$|,\s*[^,:?]+?\s+or\s+[^,:?]+?,)", re.IGNORECASE
)
_WIDE_TABLE_COLUMNS = 4


class ClauseVerifier:
    """Deterministic verifier gating SUBMIT_WITNESS before Phase-2 WitnessClose (U5, F2, R8)."""

    def __init__(
        self,
        registry: SchemaSymbolRegistry,
        *,
        max_rejections: int = 2,
        count_ceiling: int | None = None,
        client: GraphQueryClient | None = None,
        answer_shape_checks: bool = False,
        shape_checks_v2: bool = False,
    ) -> None:
        if max_rejections < 0:
            raise ValueError("max_rejections must be >= 0")
        self.registry = registry
        self.answer_shape_checks = answer_shape_checks
        self.shape_checks_v2 = shape_checks_v2
        self.max_rejections = max_rejections
        self.count_ceiling = count_ceiling
        self.client = client

        self._rejection_count: int = 0
        self._spot_check_cache: dict[str, tuple[dict[str, Any], ...]] = {}

    @property
    def rejections_used(self) -> int:
        return self._rejection_count

    @property
    def rejections_remaining(self) -> int:
        return max(0, self.max_rejections - self._rejection_count)

    @property
    def budget_exhausted(self) -> bool:
        return self._rejection_count >= self.max_rejections

    def reset(self) -> None:
        """Reset rejection counter and spot-check cache for a new trajectory."""
        self._rejection_count = 0
        self._spot_check_cache.clear()

    def get_cached_phase1_rows(
        self, compiled_query_hash: str
    ) -> tuple[dict[str, Any], ...] | None:
        return self._spot_check_cache.get(compiled_query_hash)

    def _reject(
        self,
        *,
        regime: RegimeName,
        reason_code: str,
        message: str,
        missing_hard_clause_ids: tuple[str, ...] = (),
        spot_check_required: bool = False,
        spot_check_hash: str | None = None,
        spot_check_sample: dict[str, Any] | None = None,
        cached_phase1_rows: tuple[dict[str, Any], ...] | None = None,
        repair_hints: Sequence[str] = (),
    ) -> VerificationFeedback:
        self._rejection_count += 1
        hints = list(repair_hints)
        eff_reason = reason_code
        if self._rejection_count > self.max_rejections:
            eff_reason = "MAX_REJECTIONS_EXCEEDED"
            hints.append(
                f"Verifier rejection budget ({self.max_rejections}) exceeded; "
                "terminate or invoke fallback witness selector."
            )
        return VerificationFeedback(
            accepted=False,
            regime=regime,
            missing_hard_clause_ids=missing_hard_clause_ids,
            reason_code=eff_reason,
            message=message,
            spot_check_required=spot_check_required,
            spot_check_hash=spot_check_hash,
            spot_check_sample=spot_check_sample,
            cached_phase1_rows=cached_phase1_rows,
            repair_hints=tuple(hints),
        )

    def _has_executed_retrieval_step(self, workspace: Workspace) -> bool:
        return any(
            node.operator in _RETRIEVAL_EXECUTION_OPS
            for node in workspace.provenance_dag.nodes
        )

    @staticmethod
    def _lineage_handles(workspace: Workspace, target_handle: str | None) -> set[str] | None:
        """Handles the submitted target derives from (itself included); None if unknown."""
        if not target_handle:
            return None
        try:
            nodes = workspace.provenance_dag.lineage_for_handle(target_handle)
        except KeyError:
            return None
        handles = {n.output_handle for n in nodes if n.output_handle}
        handles.add(target_handle)
        return handles

    @staticmethod
    def _ambiguous_anchor_pool(
        clause: Clause, workspace: Workspace, lineage: set[str] | None
    ) -> tuple[str, int] | None:
        """(handle, size) when every in-lineage anchor pool of an ANCHOR_ENTITY clause holds
        more nodes than the entities it pins (min 1); None when the anchor is precise."""
        if clause.type != ClauseType.ANCHOR_ENTITY or lineage is None:
            return None
        handles = set(workspace.witness_ledger.clause_bindings.get(clause.clause_id, ()))
        if clause.bound_handle:
            handles.add(clause.bound_handle)
        anchor_outputs = {
            n.output_handle
            for n in workspace.provenance_dag.nodes
            if n.operator == OperatorName.ANCHOR_SEARCH and n.output_handle
        }
        pools = sorted(h for h in handles & lineage & anchor_outputs if h in workspace.pools)
        if not pools:
            return None
        allowed = max(1, len(clause.pinned_entities))
        sizes = {h: workspace.get_pool(h).size() for h in pools}
        if min(sizes.values()) <= allowed:
            return None
        handle = min(pools, key=lambda h: sizes[h])
        return handle, sizes[handle]

    @staticmethod
    def _bound_only_off_lineage(
        clause: Clause, workspace: Workspace, lineage: set[str] | None
    ) -> set[str]:
        """Handles a clause is bound to when none of them is in the submission's lineage."""
        if lineage is None:
            return set()
        handles = set(workspace.witness_ledger.clause_bindings.get(clause.clause_id, ()))
        if clause.bound_handle:
            handles.add(clause.bound_handle)
        if not handles or handles & lineage:
            return set()
        return handles

    def _clause_has_evidence(
        self,
        clause: Clause,
        workspace: Workspace,
        compiled_query: CompiledQuery | None,
        *,
        off_lineage: bool = False,
    ) -> bool:
        # Grounding on a branch the submission does not derive from constrains nothing it
        # returns; only lineage-scoped evidence (compiled query, certificates) still counts.
        if not off_lineage:
            if clause.status == ClauseStatus.GROUNDED:
                return True
            if clause.clause_id in workspace.witness_ledger.clause_bindings:
                return True
        if clause.type == ClauseType.NEGATION_ABSENCE and any(
            c.clause_id == clause.clause_id
            for c in workspace.witness_ledger.absence_certificates
        ):
            return True
        if clause.type == ClauseType.AGGREGATION_ORDER and (
            any(
                gw.clause_id == clause.clause_id
                for gw in workspace.witness_ledger.group_witnesses
            )
            or any(
                oc.clause_id == clause.clause_id
                for oc in workspace.witness_ledger.optimality_certificates
            )
        ):
            return True
        if compiled_query is not None and clause.clause_id in compiled_query.bound_clause_ids:
            if clause.type == ClauseType.NEGATION_ABSENCE:
                return compiled_query.has_negation
            if clause.type == ClauseType.ATTRIBUTE_PREDICATE:
                return compiled_query.has_attribute_filter
            if clause.type == ClauseType.AGGREGATION_ORDER:
                return (
                    compiled_query.has_aggregation
                    or "ORDER BY" in compiled_query.cypher.upper()
                )
            return True
        return False

    def _check_clause_to_ast_coverage(
        self,
        clause_plan: ClausePlan,
        compiled: CompiledQuery,
        question: str | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Regime A Guardrail (a): 0-LLM deterministic Clause-to-AST coverage verification.

        With the question known, an anchor pin is required only for an entity the question
        names (exploration also pins intermediate and answer nodes), and an ATTRIBUTE_PREDICATE
        is required only when the question carries a literal to filter on; then it needs a
        filter on a descriptive property, since an anchor's name filter is not one.
        """
        missing: list[str] = []
        hints: list[str] = []
        literal_cue = (
            None
            if question is None
            else has_attribute_literal_cue(_question_literal_text(question, clause_plan, compiled))
        )

        active_ref_keys: set[tuple[str, str]] = {
            (self._norm_label_safe(ref.label), str(ref.domain_id))
            for ref in compiled.active_entity_refs
        }
        # An equality / IN filter on the entity's label and name (or domain id) binds exactly
        # the same node as its EntityRef.
        filter_keys: set[tuple[str, str]] = set()
        for label, prop, value in compiled.equality_bindings:
            values = value if isinstance(value, list | tuple) else (value,)
            for v in values:
                filter_keys.add((self._norm_label_safe(label), f"{prop}={str(v).strip().lower()}"))

        def ref_is_bound(ref: EntityRef) -> bool:
            label = self._norm_label_safe(ref.label)
            if (label, str(ref.domain_id)) in active_ref_keys:
                return True
            name = (ref.canonical_name or "").strip().lower()
            return (name != "" and (label, f"name={name}") in filter_keys) or (
                label, f"{self.registry.domain_id_property}={str(ref.domain_id).lower()}"
            ) in filter_keys

        for clause in clause_plan.clauses:
            if clause.mode != ClauseMode.HARD:
                continue

            # 1. Every pinned EntityRef in ClausePlan must be actively bound in CompiledQuery.
            for ref in clause.pinned_entities:
                if question is not None and not _named_in(question, ref.canonical_name):
                    continue
                if not ref_is_bound(ref):
                    if clause.clause_id not in missing:
                        missing.append(clause.clause_id)
                    hints.append(
                        f"Pinned EntityRef ({ref.label}:{ref.domain_id}) from clause "
                        f"'{clause.clause_id}' was dropped from CompiledQuery.active_entity_refs."
                    )

            # 2. NEGATION_ABSENCE must compile to has_negation=True.
            if clause.type == ClauseType.NEGATION_ABSENCE and not compiled.has_negation:
                if clause.clause_id not in missing:
                    missing.append(clause.clause_id)
                hints.append(
                    f"NEGATION_ABSENCE clause '{clause.clause_id}' is missing from CompiledQuery "
                    "(has_negation=False); add absence_constraints (NOT EXISTS)."
                )

            # 3. ATTRIBUTE_PREDICATE must compile to a filter (a value filter, when the
            # question has a literal; nothing, when it has none: the clause names an output).
            attr_ok = (
                compiled.has_attribute_filter
                if literal_cue is None
                else (not literal_cue or compiled.has_value_filter or compiled.has_negation)
            )
            if clause.type == ClauseType.ATTRIBUTE_PREDICATE and not attr_ok:
                if clause.clause_id not in missing:
                    missing.append(clause.clause_id)
                hints.append(
                    f"ATTRIBUTE_PREDICATE clause '{clause.clause_id}' is missing from "
                    "CompiledQuery (has_attribute_filter=False); add root/edge/dst filters."
                )

            # 4. AGGREGATION_ORDER must compile to has_aggregation=True or ORDER BY.
            if clause.type == ClauseType.AGGREGATION_ORDER and not (
                compiled.has_aggregation or "ORDER BY" in compiled.cypher.upper()
            ):
                if clause.clause_id not in missing:
                    missing.append(clause.clause_id)
                hints.append(
                    f"AGGREGATION_ORDER clause '{clause.clause_id}' is missing aggregation or "
                    "ORDER BY in CompiledQuery."
                )

            # 5. STRUCTURAL_REL must bind at least one active relationship type.
            if clause.type == ClauseType.STRUCTURAL_REL and not compiled.active_rel_types:
                if clause.clause_id not in missing:
                    missing.append(clause.clause_id)
                hints.append(
                    f"STRUCTURAL_REL clause '{clause.clause_id}' has no active relationship type "
                    "bound in CompiledQuery.active_rel_types."
                )

        return tuple(missing), tuple(hints)

    def _answer_shape_rejection(
        self,
        regime: RegimeName,
        question: str,
        compiled_query: CompiledQuery | None,
        rows: Sequence[Mapping[str, Any]],
    ) -> VerificationFeedback | None:
        """Round 2 D2/D3: tables whose shape contradicts the question's wording.

        - 'names of X ... and how many ...' answered with a single (count) column;
        - 'the same P as E' answered with E itself (every row repeats a name the query filters
          on), which only says E shares P with itself.
        """
        columns = list(rows[0].keys())
        if self.shape_checks_v2:
            v2 = self._answer_shape_rejection_v2(regime, question, compiled_query, rows)
            if v2 is not None:
                return v2
        if not self.answer_shape_checks:
            return None
        if (
            _NAMES_AND_COUNT_RE.search(question)
            and len(columns) == 1
            and compiled_query is not None
            and compiled_query.has_aggregation
        ):
            return self._reject(
                regime=regime,
                reason_code="NAMES_NOT_RETURNED",
                message=(
                    "The question asks for names and a count for each, but the table has only "
                    f"the column {columns[0]!r}."
                ),
                repair_hints=(
                    "Group by the entity whose names are asked (group_by ['x.name']) and return "
                    "x.name next to the count, then submit that table.",
                ),
            )
        given = {
            str(value).casefold()
            for _, prop, value in (compiled_query.equality_bindings if compiled_query else ())
            if prop == "name" and isinstance(value, str)
        }
        if (
            given
            and _SAME_AS_RE.search(question)
            and all(
                any(isinstance(v, str) and v.casefold() in given for v in row.values())
                for row in rows
            )
        ):
            return self._reject(
                regime=regime,
                reason_code="ANSWER_IS_GIVEN_ENTITY",
                message=(
                    "Every row is the entity the question names; 'the same ... as E' asks for "
                    "the other entities that share it with E."
                ),
                repair_hints=(
                    "Hop from E to the shared node, then from that node to the entities of the "
                    "asked type, and return those (E itself is not an answer).",
                ),
            )
        return None

    def _answer_shape_rejection_v2(
        self,
        regime: RegimeName,
        question: str,
        compiled_query: CompiledQuery | None,
        rows: Sequence[Mapping[str, Any]],
    ) -> VerificationFeedback | None:
        """Round 4 (shape_checks_v2): further tables whose shape contradicts the question.

        - 'how many ...' (one total) answered by listing several rows without an aggregate;
        - 'which/who ... more/later/..., A or B' and 'do A and B share the same P' answered
          without AGGREGATE_PROJECT's `compare` (a property value instead of a name/boolean);
        - a table whose every value is a name the query filters on (it only repeats the
          entity the question names);
        - a whole-node table (more than four columns) where the question asks for fields.
        """
        cypher = compiled_query.cypher if compiled_query is not None else ""
        aggregated = compiled_query is not None and compiled_query.has_aggregation
        compared = " AS answer" in cypher
        values = [v for row in rows for v in row.values()]
        given = {
            str(value).casefold()
            for _, prop, value in (compiled_query.equality_bindings if compiled_query else ())
            if prop == "name" and isinstance(value, str)
        }
        comparison = bool(
            _CHOICE_OF_TWO_RE.search(question) and _COMPARATIVE_RE.search(question)
        )
        if (
            _COUNT_QUESTION_RE.search(question)
            and not _PER_ITEM_RE.search(question)
            and not aggregated
            and not compared
            and len(rows) > 1
        ):
            return self._reject(
                regime=regime,
                reason_code="COUNT_NOT_RETURNED",
                message=(
                    f"The question asks how many, but the table lists {len(rows)} rows "
                    "instead of one number."
                ),
                repair_hints=(
                    "Re-run AGGREGATE_PROJECT with agg_fn COUNT (agg_var = the counted "
                    "variable, agg_prop for distinct values) and submit the single count.",
                ),
            )
        if (comparison or _YES_NO_SAME_RE.search(question)) and not compared and not aggregated:
            if comparison:
                hint = (
                    "Use AGGREGATE_PROJECT with root_label X and compare {names: [A, B], prop: "
                    "'P', op: GREATER or LESS}; it returns the name of the one asked for."
                )
            else:
                hint = (
                    "Use AGGREGATE_PROJECT with root_label X and compare {names: [A, B], prop: "
                    "'P', op: EQUAL}; it returns true or false."
                )
            if not all(isinstance(v, bool) for v in values) and not (
                comparison
                and all(isinstance(v, str) and v.casefold() in given for v in values)
                and len(rows) == 1
            ):
                return self._reject(
                    regime=regime,
                    reason_code="COMPARISON_NOT_ANSWERED",
                    message=(
                        "The question compares two named entities, but the table holds "
                        "property values, not the comparison's answer."
                    ),
                    repair_hints=(hint,),
                )
        if (
            given
            and not comparison
            and values
            and all(isinstance(v, str) and v.casefold() in given for v in values)
        ):
            return self._reject(
                regime=regime,
                reason_code="ANSWER_REPEATS_GIVEN_ENTITY",
                message=(
                    "Every value in the table is a name the question gives; the question asks "
                    "for something about it."
                ),
                repair_hints=(
                    "Return the asked property of the named entity as 'var.prop', or the "
                    "related entities of the asked type, not the given name.",
                ),
            )
        if len(rows[0]) > _WIDE_TABLE_COLUMNS and not aggregated:
            return self._reject(
                regime=regime,
                reason_code="WHOLE_NODE_TABLE",
                message=(
                    f"The table has {len(rows[0])} columns (whole nodes); the question asks for "
                    "specific fields."
                ),
                repair_hints=(
                    "Set return_fields to exactly the asked columns ('x.name', 'x.prop'); a "
                    "sort key is not a column unless asked.",
                ),
            )
        return None

    def _norm_label_safe(self, label: str) -> str:
        try:
            return self.registry.resolve_label(label)
        except Exception:
            return label

    def _evaluate_spot_check_risks(
        self,
        compiled: CompiledQuery,
        rows: Sequence[Mapping[str, Any]],
    ) -> tuple[str, ...]:
        """Deterministic 4-condition risk predicate for Conditional 1-Row Witness Spot-Check."""
        triggers: list[str] = []

        # 1. Multi-relation label pair risk (e.g., Person -> Movie via DIRECTED & ACTED_IN).
        for src_lbl, dst_lbl in compiled.active_label_pairs:
            try:
                if self.registry.is_multi_rel_pair(src_lbl, dst_lbl):
                    triggers.append(f"multi_rel_pair:{src_lbl}-{dst_lbl}")
            except Exception:
                continue

        # 2. Multi-stage PSJS fallback mode (UNION / HAVING / chained aggregations).
        if compiled.psjs_fallback_mode:
            triggers.append("psjs_fallback_mode")

        # 3. COUNT exceeds schema ceiling (or explicit count_ceiling threshold).
        if _is_count_query(compiled) and rows:
            ceiling = (
                self.count_ceiling
                if self.count_ceiling is not None
                else _schema_default_count_ceiling(self.registry)
            )
            exceeded, max_val = _rows_exceed_count_ceiling(rows, ceiling)
            if exceeded:
                triggers.append(f"count_exceeds_ceiling:{max_val}>{ceiling}")

        # 4. High reciprocity risk on COUNT query without symmetry breaking.
        if (
            compiled.reciprocity_applied
            and not compiled.symmetry_breaking_applied
            and _is_count_query(compiled)
        ):
            triggers.append("reciprocity_without_symmetry_breaking")

        return tuple(dict.fromkeys(triggers))

    def preview_spot_check(
        self,
        compiled: CompiledQuery,
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        """The 1-row spot-check sample a submission of these rows would require, or None."""
        triggers = self._evaluate_spot_check_risks(compiled, rows)
        if not triggers:
            return None
        return _build_compact_spot_check_sample(compiled=compiled, rows=rows, triggers=triggers)

    def verify(
        self,
        *,
        request: QueryRequest,
        clause_plan: ClausePlan,
        workspace: Workspace,
        submission: WitnessSubmissionPayload,
        compiled_query: CompiledQuery | None = None,
        phase1_rows: Sequence[Mapping[str, Any]] | None = None,
        spot_check_sample: Mapping[str, Any] | None = None,
        empty_certified: bool | None = None,
        count_rejection: bool = True,
    ) -> VerificationFeedback:
        """Verify one submission; `count_rejection=False` leaves the rejection budget untouched.

        Submissions the system makes on its own (auto_submit, auto_submit_b) must not use up the
        budget the model has for its own SUBMIT_WITNESS calls.
        """
        before = self._rejection_count
        try:
            return self._verify(
                request=request, clause_plan=clause_plan, workspace=workspace,
                submission=submission, compiled_query=compiled_query, phase1_rows=phase1_rows,
                spot_check_sample=spot_check_sample, empty_certified=empty_certified,
            )
        finally:
            if not count_rejection:
                self._rejection_count = before

    def _verify(
        self,
        *,
        request: QueryRequest,
        clause_plan: ClausePlan,
        workspace: Workspace,
        submission: WitnessSubmissionPayload,
        compiled_query: CompiledQuery | None = None,
        phase1_rows: Sequence[Mapping[str, Any]] | None = None,
        spot_check_sample: Mapping[str, Any] | None = None,
        empty_certified: bool | None = None,
    ) -> VerificationFeedback:
        """Deterministically verify SUBMIT_WITNESS against ClausePlan, Workspace, and Guardrails.

        `empty_certified` (Regime A): whether an executed AGGREGATE_PROJECT came back empty with
        every filter value present in the graph; None when no AST ran.
        """
        regime = route_regime(request, clause_plan)

        # 1. Validate target_handle / empty_verified contract.
        if submission.empty_verified and regime == "REGIME_A" and empty_certified is False:
            return self._reject(
                regime=regime,
                reason_code="EMPTY_NOT_CERTIFIED",
                message=(
                    "No AGGREGATE_PROJECT so far is evidence of an empty answer: each empty one "
                    "filtered on a value that no node of that label has (see "
                    "ZERO_ROW_DIAGNOSIS), so the emptiness comes from the query, not the data."
                ),
                repair_hints=(
                    "Re-run AGGREGATE_PROJECT with the existing names it suggests (or names "
                    "found with ANCHOR_SEARCH), on the node type that carries them.",
                ),
            )
        if submission.empty_verified:
            if not self._has_executed_retrieval_step(workspace):
                return self._reject(
                    regime=regime,
                    reason_code="EMPTY_UNVERIFIED_NO_EXECUTION",
                    message=(
                        "empty_verified=True requires at least one executed search, traversal, "
                        "intersection, absence, or aggregation step."
                    ),
                    repair_hints=(
                        "Execute at least one ANCHOR_SEARCH, TYPED_EXPAND, PATTERN_INTERSECT, "
                        "CHECK_ABSENCE, or AGGREGATE_PROJECT step before asserting empty_verified.",
                    ),
                )
            if submission.target_handle is not None and not workspace.has_handle(
                submission.target_handle
            ):
                return self._reject(
                    regime=regime,
                    reason_code="UNKNOWN_TARGET_HANDLE",
                    message=f"Unknown target_handle '{submission.target_handle}'.",
                    repair_hints=("Use an active handle from StateDigest or omit target_handle.",),
                )
            return VerificationFeedback(
                accepted=True,
                regime=regime,
                reason_code="EMPTY_VERIFIED_ACCEPTED",
                message="Verified empty result after executed retrieval/absence steps.",
                cached_phase1_rows=(),
            )

        # Non-empty submission must reference an active non-empty handle (or Regime A plan).
        resolved_rows: tuple[dict[str, Any], ...] | None = (
            tuple(dict(r) for r in phase1_rows) if phase1_rows is not None else None
        )
        if submission.target_handle is not None:
            if not workspace.has_handle(submission.target_handle):
                return self._reject(
                    regime=regime,
                    reason_code="UNKNOWN_TARGET_HANDLE",
                    message=f"Unknown target_handle '{submission.target_handle}'.",
                    repair_hints=("Reference an active PoolHandle or ScalarOrTableHandle.",),
                )
            if submission.target_handle in workspace.pools:
                pool = workspace.get_pool(submission.target_handle)
                if pool.size() == 0:
                    return self._reject(
                        regime=regime,
                        reason_code="EMPTY_TARGET_HANDLE",
                        message=(
                            f"Target pool '{submission.target_handle}' is empty while "
                            "empty_verified=False."
                        ),
                        repair_hints=(
                            "Broaden search/relax constraints or resubmit with empty_verified=True "
                            "if absence is verified.",
                        ),
                    )
            else:
                tbl = workspace.get_table(submission.target_handle)
                if len(tbl.rows) == 0:
                    return self._reject(
                        regime=regime,
                        reason_code="EMPTY_TARGET_HANDLE",
                        message=(
                            f"Target table '{submission.target_handle}' has 0 rows while "
                            "empty_verified=False."
                        ),
                        repair_hints=(
                            "Verify query filters/direction or resubmit with empty_verified=True.",
                        ),
                    )
                if resolved_rows is None:
                    resolved_rows = tbl.rows
        elif compiled_query is None and submission.compiled_plan_spec is None:
            return self._reject(
                regime=regime,
                reason_code="MISSING_TARGET_HANDLE",
                message="SUBMIT_WITNESS requires a non-empty target_handle or compiled plan.",
                repair_hints=("Provide target_handle from StateDigest or compiled_plan_spec.",),
            )

        # 2. Verify ALL HARD clauses in ClausePlan are evidenced.
        missing_hard: list[str] = []
        hard_hints: list[str] = []
        lineage = self._lineage_handles(workspace, submission.target_handle)
        for clause in clause_plan.hard_clauses():
            if request.output_mode == OutputMode.EXACT_TABLE:
                ambiguous = self._ambiguous_anchor_pool(clause, workspace, lineage)
                if ambiguous is not None:
                    handle, size = ambiguous
                    missing_hard.append(clause.clause_id)
                    hard_hints.append(
                        f"Anchor clause '{clause.clause_id}' is bound to pool '{handle}' with "
                        f"{size} candidates; an exact table needs the named entity only. "
                        "Re-run ANCHOR_SEARCH with mode='exact_prop' and an exact name filter "
                        "(or k=1), then rebuild the chain from that pool."
                    )
                    continue
            if (
                request.output_mode == OutputMode.EXACT_TABLE
                and clause.type == ClauseType.ATTRIBUTE_PREDICATE
                and not has_attribute_literal_cue(
                    _question_literal_text(request.query, clause_plan, compiled_query)
                )
            ):
                # Nothing in the question to filter on: the clause names an output column.
                continue
            off_lineage = self._bound_only_off_lineage(clause, workspace, lineage)
            if not self._clause_has_evidence(
                clause, workspace, compiled_query, off_lineage=bool(off_lineage)
            ):
                missing_hard.append(clause.clause_id)
                if off_lineage:
                    hard_hints.append(
                        f"Clause '{clause.clause_id}' is bound only to {sorted(off_lineage)}, "
                        f"which '{submission.target_handle}' does not derive from; combine "
                        "them (PATTERN_INTERSECT / SET_COMBINE INTERSECT / TYPED_EXPAND from the "
                        "submitted pool) and submit the combined handle."
                    )
                else:
                    hard_hints.append(_repair_hint_for_clause(clause))

        if missing_hard:
            return self._reject(
                regime=regime,
                reason_code="MISSING_HARD_CLAUSES",
                message=(
                    f"Missing verifiable evidence for {len(missing_hard)} HARD clause(s): "
                    f"{missing_hard}."
                ),
                missing_hard_clause_ids=tuple(missing_hard),
                repair_hints=tuple(hard_hints),
            )

        if (
            (self.answer_shape_checks or self.shape_checks_v2)
            and regime == "REGIME_A"
            and request.output_mode == OutputMode.EXACT_TABLE
            and resolved_rows
        ):
            shape_rejection = self._answer_shape_rejection(
                regime, request.query, compiled_query, resolved_rows
            )
            if shape_rejection is not None:
                return shape_rejection

        # 3. Regime A Dual Anti-"Executing-Yet-Wrong-Rows" Guardrails.
        if (
            regime == "REGIME_A"
            and compiled_query is not None
            and compiled_query.has_aggregation
            and not any(c.type == ClauseType.AGGREGATION_ORDER for c in clause_plan.clauses)
            and not has_aggregation_cue(request.query)
        ):
            # Reverse coverage: every AST construct must be licensed by the question.
            return self._reject(
                regime=regime,
                reason_code="UNREQUESTED_AGGREGATION",
                message=(
                    "The table aggregates (count/min/max/...) but neither the question nor any "
                    "clause asks for an aggregate."
                ),
                repair_hints=(
                    "Re-run AGGREGATE_PROJECT without agg_fn, agg_prop and group_by and return "
                    "only the asked fields (rows are already DISTINCT), then submit that table.",
                ),
            )
        if regime == "REGIME_A" and compiled_query is not None:
            # Guardrail (a): Deterministic Clause-to-AST coverage check (0 LLM).
            dropped_ids, ast_hints = self._check_clause_to_ast_coverage(
                clause_plan, compiled_query, request.query
            )
            if dropped_ids:
                return self._reject(
                    regime=regime,
                    reason_code="CLAUSE_TO_AST_COVERAGE_FAILED",
                    message=(
                        f"Active clause(s) {list(dropped_ids)} were dropped during AST compilation."
                    ),
                    missing_hard_clause_ids=dropped_ids,
                    repair_hints=ast_hints,
                )

            # Guardrail (b): Conditional 1-Row Witness Spot-Check.
            q_hash = compute_compiled_query_hash(compiled_query)
            cached = self._spot_check_cache.get(q_hash)
            if cached is not None:
                rows_for_check = cached
            elif resolved_rows is not None:
                rows_for_check = resolved_rows
            elif self.client is not None:
                qres = self.client.execute_compiled(compiled_query)
                rows_for_check = tuple(dict(r) for r in qres.rows)
            else:
                rows_for_check = ()

            triggers = self._evaluate_spot_check_risks(compiled_query, rows_for_check)
            if triggers:
                if submission.spot_check_ack_hash == q_hash:
                    reused_rows = self._spot_check_cache.get(q_hash, rows_for_check)
                    return VerificationFeedback(
                        accepted=True,
                        regime=regime,
                        reason_code="SPOT_CHECK_CONFIRMED",
                        message=(
                            "1-Row Witness Spot-Check acknowledged; reusing cached Phase-1 rows."
                        ),
                        spot_check_required=False,
                        spot_check_hash=q_hash,
                        cached_phase1_rows=reused_rows,
                    )

                self._spot_check_cache[q_hash] = rows_for_check
                sample = _build_compact_spot_check_sample(
                    compiled=compiled_query,
                    rows=rows_for_check,
                    triggers=triggers,
                    explicit_sample=spot_check_sample,
                )
                return self._reject(
                    regime=regime,
                    reason_code="SPOT_CHECK_REQUIRED",
                    message=(
                        f"Conditional 1-Row Witness Spot-Check triggered ({list(triggers)}). "
                        "Confirm sample row semantics with spot_check_ack_hash or revise query."
                    ),
                    spot_check_required=True,
                    spot_check_hash=q_hash,
                    spot_check_sample=sample,
                    cached_phase1_rows=rows_for_check,
                    repair_hints=(
                        f"If the 1-row sample matches query semantics, resubmit SUBMIT_WITNESS "
                        f"with spot_check_ack_hash='{q_hash}'. Otherwise revise relation/filters.",
                    ),
                )

            return VerificationFeedback(
                accepted=True,
                regime=regime,
                reason_code="VERIFIED",
                message="Regime A submission passed HARD-clause and Clause-to-AST verification.",
                cached_phase1_rows=rows_for_check,
            )

        return VerificationFeedback(
            accepted=True,
            regime=regime,
            reason_code="VERIFIED",
            message=f"{regime} submission passed deterministic HARD-clause verification.",
            cached_phase1_rows=resolved_rows,
        )
