"""Strict LLM tool-call parser and monotonic PlanRevision guard (U6, R8, R13)."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseUpdate,
    OperatorName,
)
from witness_rag.contracts.clauses import (
    PlanRevision as PlanRevision,
)
from witness_rag.operators.registry import OperatorDisabledError, OperatorRegistry

# Explicit alias matching F2 / U6 terminology.
ClauseHardness = ClauseMode


class PlanRevisionViolationError(ValueError):
    """Raised when a plan_revision attempts a forbidden HARD -> SOFT clause downgrade."""

    def __init__(self, clause_id: str, message: str | None = None) -> None:
        self.clause_id = clause_id
        self.error_code = "PLAN_REVISION_FORBIDDEN_DOWNGRADE"
        super().__init__(
            message
            or f"Forbidden HARD -> SOFT downgrade on clause '{clause_id}' in plan_revision."
        )


class ToolCallParseError(ValueError):
    """Structured parse/schema validation error carrying an actionable LLM repair message."""

    def __init__(
        self,
        *,
        error_code: str,
        message: str,
        repair_message: str,
        raw_payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.repair_message = repair_message
        self.raw_payload = raw_payload


class ParsedToolCall(BaseModel):
    """Validated, schema-checked operator call extracted from an LLM response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    plan_revision: PlanRevision | None = None
    raw_tool_call_id: str | None = None

    @property
    def operator(self) -> OperatorName:
        return OperatorName(self.op_name)


def _normalize_raw_plan_revision(raw_rev: Any) -> Any:
    """Normalize shorthand fields (`rationale` -> `reason`, full Clause -> ClauseUpdate)."""
    if not isinstance(raw_rev, Mapping):
        return raw_rev

    normalized = dict(raw_rev)
    if "reason" not in normalized:
        rationale = normalized.pop("rationale", None)
        if isinstance(rationale, str) and rationale.strip():
            normalized["reason"] = rationale.strip()
        else:
            normalized["reason"] = "inline_plan_revision"
    else:
        normalized.pop("rationale", None)

    raw_updates = normalized.get("update_clauses")
    if isinstance(raw_updates, list | tuple):
        clean_updates: list[Any] = []
        allowed_update_keys = set(ClauseUpdate.model_fields.keys())
        for item in raw_updates:
            if isinstance(item, Mapping):
                clean_updates.append(
                    {k: v for k, v in item.items() if k in allowed_update_keys}
                )
            elif isinstance(item, Clause):
                clean_updates.append(
                    ClauseUpdate(
                        clause_id=item.clause_id,
                        target_role=item.target_role,
                        description=item.description,
                        status=item.status,
                        mode=item.mode,
                        bound_handle=item.bound_handle,
                        pinned_entities=item.pinned_entities,
                    ).model_dump()
                )
            else:
                clean_updates.append(item)
        normalized["update_clauses"] = clean_updates

    return normalized


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def _loads_first_object(text: str) -> Any:
    """json.loads, but text after one complete JSON value (a second call, a stray brace) is
    ignored; raises JSONDecodeError when the text does not start with a valid value."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if not exc.msg.startswith("Extra data"):
            raise
        value, _ = json.JSONDecoder().raw_decode(text.lstrip())
        return value


def _strip_tool_call_tags(text: str) -> str:
    """Return the payload of a hermes-style `<tool_call>...</tool_call>` block if present."""
    match = _TOOL_CALL_TAG_RE.search(text)
    return match.group(1).strip() if match else text


def _repair_premature_arguments_close(text: str) -> dict[str, Any] | None:
    """Repair `{"name": N, "arguments": {...}}, "k": v, ...}}` (arguments closed too early).

    Observed with Qwen3-14B when it emits a nested `plan_revision` first: `arguments` closes
    right after it, the remaining operator keys land beside `name`, and a surplus `}` trails.
    Those top-level keys are moved back into `arguments`.
    """
    try:
        head, end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        return None
    if text[end:].strip().strip("}") != "":
        return None
    if not (isinstance(head, dict) and isinstance(head.get("arguments"), dict)):
        return None
    stray = {k: v for k, v in head.items() if k not in ("name", "arguments", "id", "type")}
    if not stray:
        return None
    merged = dict(head["arguments"])
    for key, val in stray.items():
        merged.setdefault(key, val)
    return {"name": head.get("name"), "arguments": merged}


def _single_constraint_intersect_as_expand(args: Mapping[str, Any]) -> dict[str, Any] | None:
    """Rewrite a one-constraint PATTERN_INTERSECT into the equivalent TYPED_EXPAND.

    Both compile to `(anchor)-[rel]-(target)` with the direction read from the anchor, so a
    single constraint is exactly an expansion from that anchor; the schema's 2-constraint
    minimum would otherwise reject the call and cost the agent a step.
    """
    constraints = args.get("constraints")
    if not isinstance(constraints, list | tuple) or len(constraints) != 1:
        return None
    c = constraints[0]
    if not isinstance(c, Mapping):
        return None
    clause_ids = list(args.get("clause_ids") or ())
    if c.get("clause_id") and c["clause_id"] not in clause_ids:
        clause_ids.insert(0, c["clause_id"])
    expand: dict[str, Any] = {
        "source_handle": c.get("anchor_handle"),
        "source_entity_ref": c.get("anchor_entity_ref"),
        "source_label": c.get("anchor_label"),
        "rel_type": c.get("rel_type"),
        "direction": c.get("direction", "AUTO"),
        "edge_filters": c.get("edge_filters") or [],
        "target_label": args.get("target_label"),
        "target_filters": args.get("prop_filters") or [],
        "clause_ids": clause_ids,
    }
    if isinstance(args.get("k"), int):
        expand["limit"] = args["k"]
    if args.get("plan_revision") is not None:
        expand["plan_revision"] = args["plan_revision"]
    return {k: v for k, v in expand.items() if v is not None}


class ToolCallParser:
    """Strictly parses and validates raw LLM tool calls against OperatorRegistry schemas."""

    def __init__(self, operator_registry: OperatorRegistry) -> None:
        self.operator_registry = operator_registry

    def _extract_name_and_args(
        self,
        raw_call: Mapping[str, Any] | str,
    ) -> tuple[str, dict[str, Any], str | None]:
        call_obj: Mapping[str, Any]
        if isinstance(raw_call, str):
            text = raw_call.strip()
            if not text:
                raise ToolCallParseError(
                    error_code="EMPTY_TOOL_CALL",
                    message="LLM emitted an empty tool call payload.",
                    repair_message=(
                        "Emit exactly one valid JSON tool call with `name` and `arguments`."
                    ),
                    raw_payload=raw_call,
                )
            text = _strip_tool_call_tags(text)
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                repaired = _repair_premature_arguments_close(text)
                if repaired is None:
                    with contextlib.suppress(json.JSONDecodeError):
                        repaired = _loads_first_object(text)
                if repaired is not None:
                    decoded = repaired
                else:
                    raise ToolCallParseError(
                        error_code="MALFORMED_JSON",
                        message=f"Malformed JSON in tool call: {exc}",
                        repair_message=(
                            "Your previous tool call was invalid JSON. Emit strictly valid JSON "
                            "matching one of the enabled operator schemas."
                        ),
                        raw_payload=raw_call,
                    ) from exc
            if not isinstance(decoded, Mapping):
                raise ToolCallParseError(
                    error_code="NON_OBJECT_JSON",
                    message="Tool call JSON must be an object.",
                    repair_message="Emit a JSON object with `name` and `arguments`.",
                    raw_payload=raw_call,
                )
            call_obj = decoded
        else:
            call_obj = raw_call

        raw_id = call_obj.get("id")
        call_id = str(raw_id) if raw_id is not None else None

        # OpenAI shape: {"id": ..., "type": "function", "function": {"name": ..., "arguments": ...}}
        if "function" in call_obj and isinstance(call_obj["function"], Mapping):
            fn = call_obj["function"]
            raw_name = fn.get("name")
            raw_args = fn.get("arguments", {})
        else:
            raw_name = call_obj.get("op_name") or call_obj.get("name")
            raw_args = call_obj.get("arguments", {})

        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ToolCallParseError(
                error_code="MISSING_OPERATOR_NAME",
                message="Tool call is missing operator `name`.",
                repair_message=(
                    "Specify a valid enabled operator name from: "
                    f"{[op.value for op in self.operator_registry.enabled_operators]}."
                ),
                raw_payload=raw_call,
            )

        if isinstance(raw_args, str):
            raw_args_s = raw_args.strip()
            if not raw_args_s:
                args_dict: dict[str, Any] = {}
            else:
                try:
                    parsed_args = _loads_first_object(raw_args_s)
                except json.JSONDecodeError as exc:
                    raise ToolCallParseError(
                        error_code="MALFORMED_ARGUMENTS_JSON",
                        message=f"Malformed JSON in tool call arguments for '{raw_name}': {exc}",
                        repair_message=(
                            f"Arguments for {raw_name} were not valid JSON ({exc}). "
                            "Re-emit valid JSON matching the operator schema."
                        ),
                        raw_payload=raw_call,
                    ) from exc
                if isinstance(parsed_args, str):
                    # Some tool parsers (vLLM hermes) double-encode: a JSON string of JSON.
                    with contextlib.suppress(json.JSONDecodeError):
                        parsed_args = json.loads(parsed_args)
                if not isinstance(parsed_args, Mapping):
                    raise ToolCallParseError(
                        error_code="NON_OBJECT_ARGUMENTS",
                        message=f"Arguments for '{raw_name}' must be a JSON object.",
                        repair_message=f"Pass a JSON object as `arguments` for {raw_name}.",
                        raw_payload=raw_call,
                    )
                args_dict = dict(parsed_args)
        elif isinstance(raw_args, Mapping):
            args_dict = dict(raw_args)
        else:
            raise ToolCallParseError(
                error_code="INVALID_ARGUMENTS_TYPE",
                message=f"Arguments for '{raw_name}' must be an object or JSON string.",
                repair_message=f"Pass a JSON object as `arguments` for {raw_name}.",
                raw_payload=raw_call,
            )

        return raw_name.strip(), args_dict, call_id

    def parse_tool_call(self, raw_call: Mapping[str, Any] | str) -> ParsedToolCall:
        """Validate a single raw tool-call payload against OperatorRegistry schemas."""
        op_name, args_dict, call_id = self._extract_name_and_args(raw_call)

        try:
            op_enum = OperatorName(op_name)
        except ValueError as exc:
            enabled = [op.value for op in self.operator_registry.enabled_operators]
            raise ToolCallParseError(
                error_code="UNKNOWN_OPERATOR",
                message=f"Unknown operator '{op_name}'.",
                repair_message=(
                    f"Operator '{op_name}' does not exist. Choose one of: {enabled}."
                ),
                raw_payload=raw_call,
            ) from exc

        try:
            self.operator_registry.require_enabled(op_enum)
        except OperatorDisabledError as exc:
            raise ToolCallParseError(
                error_code="OPERATOR_DISABLED",
                message=str(exc),
                repair_message=(
                    f"Operator '{op_enum.value}' is disabled in this configuration (R13). "
                    f"Use only enabled operators: {list(exc.enabled_operators)}."
                ),
                raw_payload=raw_call,
            ) from exc

        # Explicit R8 guard rejecting `output_mode` on SUBMIT_WITNESS.
        if op_enum == OperatorName.SUBMIT_WITNESS and "output_mode" in args_dict:
            raise ToolCallParseError(
                error_code="FORBIDDEN_OUTPUT_MODE_ON_SUBMIT",
                message=(
                    "SUBMIT_WITNESS forbids `output_mode` (R8): output_mode is caller-supplied."
                ),
                repair_message=(
                    "Remove `output_mode` from SUBMIT_WITNESS arguments; output_mode is "
                    "locked by the caller."
                ),
                raw_payload=raw_call,
            )

        normalized_args = dict(args_dict)
        if "plan_revision" in normalized_args and normalized_args["plan_revision"] is not None:
            normalized_args["plan_revision"] = _normalize_raw_plan_revision(
                normalized_args["plan_revision"]
            )

        if (
            op_enum == OperatorName.PATTERN_INTERSECT
            and OperatorName.TYPED_EXPAND in self.operator_registry.enabled_operators
        ):
            rewritten = _single_constraint_intersect_as_expand(normalized_args)
            if rewritten is not None:
                op_enum, normalized_args = OperatorName.TYPED_EXPAND, rewritten

        try:
            _, validated_model = self.operator_registry.validate_call(op_enum, normalized_args)
        except ValidationError as exc:
            raise ToolCallParseError(
                error_code="SCHEMA_VALIDATION_ERROR",
                message=f"Invalid arguments for {op_enum.value}: {exc}",
                repair_message=(
                    f"Schema validation failed for {op_enum.value}: {exc}. "
                    "Remove unknown keys and fix missing/typed fields."
                ),
                raw_payload=raw_call,
            ) from exc

        plan_rev: PlanRevision | None = getattr(validated_model, "plan_revision", None)
        dumped_args = validated_model.model_dump(mode="json", exclude={"plan_revision"})

        return ParsedToolCall(
            op_name=op_enum.value,
            arguments=dumped_args,
            plan_revision=plan_rev,
            raw_tool_call_id=call_id,
        )

    def parse_response(
        self,
        *,
        tool_calls: Sequence[Mapping[str, Any]] = (),
        content: str = "",
    ) -> ParsedToolCall:
        """Parse an LLMResponse's `tool_calls` (preferred) or fallback JSON `content`."""
        if tool_calls:
            return self.parse_tool_call(tool_calls[0])
        if content and content.strip():
            return self.parse_tool_call(content)
        enabled_names = [op.value for op in self.operator_registry.enabled_operators]
        raise ToolCallParseError(
            error_code="NO_TOOL_CALL",
            message="LLM response contained neither tool_calls nor JSON content.",
            repair_message=(
                "Call one enabled operator tool with valid JSON arguments. "
                f"Enabled operators: {enabled_names}."
            ),
        )

    @staticmethod
    def apply_plan_revision(
        current_plan: ClausePlan,
        revision: PlanRevision,
    ) -> ClausePlan:
        """Apply a PlanRevision monotonically, raising PlanRevisionViolationError on HARD->SOFT."""
        existing_by_id = {c.clause_id: c for c in current_plan.clauses}
        for upd in revision.update_clauses:
            existing = existing_by_id.get(upd.clause_id)
            if (
                existing is not None
                and existing.mode == ClauseHardness.HARD
                and upd.mode == ClauseHardness.SOFT
            ):
                raise PlanRevisionViolationError(
                    clause_id=upd.clause_id,
                    message=(
                        f"Forbidden HARD -> SOFT downgrade on clause '{upd.clause_id}' "
                        "in plan_revision."
                    ),
                )
        try:
            return current_plan.apply_revision(revision)
        except ValueError as exc:
            if "HARD -> SOFT" in str(exc):
                raise PlanRevisionViolationError(clause_id="unknown", message=str(exc)) from exc
            raise
