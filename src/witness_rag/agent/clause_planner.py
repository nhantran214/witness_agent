"""LLM ClausePlan decomposition for the PLAN_CLAUSES state of the F2 state machine.

One structured-output LLM call turns the question into HARD/SOFT clauses before the tool loop,
so the verifier checks real requirements instead of a single generic clause, and the agent
does not burn steps re-adding clauses through `plan_revision`.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.cues import has_aggregation_cue
from witness_rag.neo4j.schema_registry import SchemaRepairError, SchemaSymbolRegistry

MAX_PLANNED_CLAUSES = 6

CLAUSE_PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "clauses": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_PLANNED_CLAUSES,
            "items": {
                "type": "object",
                "properties": {
                    "clause_id": {"type": "string"},
                    "type": {"type": "string", "enum": [t.value for t in ClauseType]},
                    "mode": {"type": "string", "enum": [m.value for m in ClauseMode]},
                    "target_role": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["type", "mode", "target_role", "description"],
            },
        }
    },
    "required": ["clauses"],
}

RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "clause_plan", "schema": CLAUSE_PLAN_JSON_SCHEMA},
}

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

# Output-only detection: models turn "what to return/display" (and meta steps such as
# "validate property names") into HARD clauses that no operator can ever bind.
_OUTPUT_CANDIDATE_TYPES = frozenset({ClauseType.ATTRIBUTE_PREDICATE, ClauseType.AGGREGATION_ORDER})
_OUTPUT_SIGNAL_RE = re.compile(
    r"^\s*(?:return|retrieve|display|show|output|print|provide|final|validate|verify|"
    r"re-?identify|identify (?:the )?correct|check)\b"
    r"|\bmust be (?:returned|retrieved|displayed|listed|shown|printed|reported)\b"
    r"|\banswer must (?:return|include|list|show|contain)\b"
    r"|^\s*(?:the )?(?:names?|values?|genders?|dates?|locations?)\b"
    r"(?!.*\b(?:must|is|are|was|were|has|have|had|with|that|who|which)\b)",
    re.IGNORECASE,
)
# A real restriction survives even when phrased with an output verb.
_RESTRICTION_SIGNAL_RE = re.compile(
    r"\d|\b(?:count(?:s|ed|ing)?|how many|average|mean|sum|total|maximum|minimum|most|"
    r"least|highest|lowest|sort\w*|order\w*|rank\w*|top|after|before|since|between|"
    r"more than|less than|fewer|greater|at least|at most|exactly|equal\w*|must be an?)\b|[<>=]",
    re.IGNORECASE,
)

class ClausePlanningError(ValueError):
    """Raised when the planner output cannot be turned into a valid ClausePlan."""


def is_output_only_clause(clause_type: ClauseType, description: str) -> bool:
    """True when a clause only names what to return (or a meta step), not a restriction."""
    if clause_type not in _OUTPUT_CANDIDATE_TYPES:
        return False
    if clause_type == ClauseType.AGGREGATION_ORDER and not has_aggregation_cue(description):
        return True
    if _OUTPUT_SIGNAL_RE.search(description) is None:
        return False
    return _RESTRICTION_SIGNAL_RE.search(description) is None


def build_planning_prompt(request: QueryRequest) -> str:
    lines = [
        "Decompose the question into a ClausePlan before any graph operation.",
        f"Caller-locked output_mode: {request.output_mode.value}",
        f"Question: {request.query}",
        "",
        "Return ONLY a JSON object: {\"clauses\": [{\"clause_id\", \"type\", \"mode\", "
        "\"target_role\", \"description\"}]} with 1-"
        f"{MAX_PLANNED_CLAUSES} clauses.",
        "Clause types (use 1-4 clauses; merge similar descriptive features into one):",
        "- ANCHOR_ENTITY, HARD: an entity explicitly named in the question (gene symbol, drug, "
        "person, place, event name).",
        "- STRUCTURAL_REL, HARD: a relation the answer must have to an anchor or another entity.",
        "- ATTRIBUTE_PREDICATE, HARD: an explicit condition on a schema property (a number, date, "
        "or category value), e.g. 'after 2010', 'more than 5 deaths'.",
        "- SEMANTIC_TEXT, SOFT: descriptive features, symptoms, characteristics or wording that "
        "must be matched against node descriptions (not a schema property).",
        "- NEGATION_ABSENCE, HARD: 'not', 'without', 'never' conditions.",
        "- AGGREGATION_ORDER, HARD: explicit counting, average, max/min, sorting or 'how many'; "
        "never use it for ranking by relevance.",
        "- target_role: the entity type the clause constrains; description: one short sentence.",
        "- What the answer should return or display (names, counts to print, listed fields) is "
        "NOT a clause; only conditions that restrict which answers qualify are clauses.",
    ]
    if request.output_mode == OutputMode.EXACT_TABLE:
        lines.append("- The answer is an exact table, so prefer HARD clauses.")
    return "\n".join(lines)


def parse_clause_plan(content: str) -> ClausePlan:
    """Parse planner output into a ClausePlan with canonical ids c1..cn (order preserved)."""
    match = _JSON_OBJECT_RE.search(content or "")
    if match is None:
        raise ClausePlanningError("planner output contains no JSON object")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ClausePlanningError(f"planner output is not valid JSON: {exc}") from exc
    raw_clauses = payload.get("clauses") if isinstance(payload, dict) else None
    if not isinstance(raw_clauses, list) or not raw_clauses:
        raise ClausePlanningError("planner output has no `clauses` list")

    clauses: list[Clause] = []
    for idx, raw in enumerate(raw_clauses[:MAX_PLANNED_CLAUSES], start=1):
        if not isinstance(raw, dict):
            raise ClausePlanningError(f"clause #{idx} is not an object")
        try:
            ctype = ClauseType(str(raw.get("type", "")).upper())
            description = str(raw.get("description") or "")[:240]
            if is_output_only_clause(ctype, description):
                continue
            clauses.append(
                Clause(
                    # Canonical ids: models often reuse/duplicate ids; order is the identity.
                    clause_id=f"c{len(clauses) + 1}",
                    type=ctype,
                    mode=ClauseMode(str(raw.get("mode", "HARD")).upper()),
                    target_role=str(raw.get("target_role") or "target")[:80],
                    description=description,
                )
            )
        except (ValueError, ValidationError) as exc:
            raise ClausePlanningError(f"clause #{idx} is invalid: {exc}") from exc
    if not clauses:
        raise ClausePlanningError("planner output has only output-only clauses")
    return ClausePlan(clauses=tuple(clauses))


# Round 10 (docs/round10_notes.md §4-5). Properties every node carries for identity or provenance
# bookkeeping (written by ingest, or copied from the source KB's node metadata): never a domain
# attribute a question's condition can be checked against.
METADATA_PROPERTIES = frozenset({
    "id", "eid", "node_idx", "name", "identity_text", "context_text", "is_candidate",
    "raw_node_type", "source", "type",
})


def _attribute_props(registry: SchemaSymbolRegistry, label: str) -> frozenset[str]:
    return frozenset(registry.node_properties(label)) - METADATA_PROPERTIES


def _role_label(registry: SchemaSymbolRegistry, role: str) -> str | None:
    name = re.sub(r"[\s/-]+", "_", role.strip())
    try:
        return registry.resolve_label(name)
    except SchemaRepairError:
        return None


def normalize_plan_modes(
    plan: ClausePlan,
    *,
    output_mode: OutputMode,
    schema_registry: SchemaSymbolRegistry,
    semantic_soft: bool,
    attr_schema_check: bool,
) -> tuple[ClausePlan, list[str]]:
    """Make the HARD/SOFT boundary of an LLM ClausePlan follow what the graph can prove.

    Ranked (Regime B) plans only; exact-table plans are returned unchanged.
    - semantic_soft (P1): SEMANTIC_TEXT is always SOFT, as the planning prompt defines it.
    - attr_schema_check (P2): an ATTRIBUTE_PREDICATE whose label has no property besides
      METADATA_PROPERTIES becomes SEMANTIC_TEXT SOFT. A target_role that names no label is
      judged on the whole graph; without a property catalog nothing changes.
    Returns the plan and one `PLAN_NORMALIZED` note per changed clause (kept in the trace).
    """
    if output_mode != OutputMode.RANKED_ENTITIES or not (semantic_soft or attr_schema_check):
        return plan, []
    has_catalog = any(schema_registry.node_properties(lb) for lb in schema_registry.labels)
    graph_has_attrs = any(_attribute_props(schema_registry, lb) for lb in schema_registry.labels)
    clauses: list[Clause] = []
    notes: list[str] = []
    for c in plan.clauses:
        if semantic_soft and c.type == ClauseType.SEMANTIC_TEXT and c.mode == ClauseMode.HARD:
            c = c.model_copy(update={"mode": ClauseMode.SOFT})
            notes.append(f"PLAN_NORMALIZED: {c.clause_id} SEMANTIC_TEXT HARD->SOFT")
        elif attr_schema_check and c.type == ClauseType.ATTRIBUTE_PREDICATE and has_catalog:
            label = _role_label(schema_registry, c.target_role)
            checkable = (
                bool(_attribute_props(schema_registry, label)) if label else graph_has_attrs
            )
            if not checkable:
                c = c.model_copy(
                    update={"type": ClauseType.SEMANTIC_TEXT, "mode": ClauseMode.SOFT}
                )
                notes.append(
                    f"PLAN_NORMALIZED: {c.clause_id} ATTRIBUTE_PREDICATE->SEMANTIC_TEXT SOFT "
                    f"(no filterable property on {label or 'any label'})"
                )
        clauses.append(c)
    if not notes:
        return plan, []
    return plan.model_copy(update={"clauses": tuple(clauses)}), notes
