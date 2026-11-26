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
