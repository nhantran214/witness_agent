"""Taxonomy of the witness agent's tool-call parse errors (backbone diagnostic).

Each `PARSE_ERROR[<code>]: <message>` diagnostic in a trace falls into one category:

- SERIALIZATION: the call is not well-formed JSON (MALFORMED_JSON, NON_OBJECT_JSON,
  MALFORMED_ARGUMENTS_JSON), or a list/object argument arrived as a string that could not be
  decoded (garbled nested serialization; decodable ones are already fixed by the adapter's
  `coerce_stringified_tool_args`).
- REF_AS_TEXT: an entity/handle reference field (`*_ref`) holds text, typically copied from
  an observation (`"id=4094 labels=['drug']"`), instead of a reference object.
- SCHEMA_VIOLATION: well-formed JSON that breaks the tool contract: missing required fields,
  forbidden extra fields, wrong scalar types, out-of-range values, wrong list lengths, unknown
  enum values or operators.
- OTHER: anything else (e.g. no tool call at all).

SERIALIZATION is a decoding-format failure; REF_AS_TEXT and SCHEMA_VIOLATION need the model to
understand the tool contract. docs/backbone_diagnostic.md uses this split.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

ErrorCategory = Literal["SERIALIZATION", "REF_AS_TEXT", "SCHEMA_VIOLATION", "OTHER"]
CATEGORIES: tuple[ErrorCategory, ...] = (
    "SERIALIZATION",
    "REF_AS_TEXT",
    "SCHEMA_VIOLATION",
    "OTHER",
)

_PARSE_RE = re.compile(r"PARSE_ERROR\[(\w+)\]: ?(.*)", re.S)
_SERIALIZATION_CODES = frozenset({"MALFORMED_JSON", "NON_OBJECT_JSON", "MALFORMED_ARGUMENTS_JSON"})
_CONTRACT_CODES_PREFIX = ("FORBIDDEN_", "UNKNOWN_OPERATOR")
# Pydantic error types raised when a list/object field receives something else.
_CONTAINER_TYPES = frozenset(
    {"model_type", "model_attributes_type", "dict_type", "list_type", "tuple_type", "set_type"}
)
# One pydantic error: a location line, then an indented message line ending in
# `[type=<type>, input_value=..., input_type=<type>]`.
_ENTRY_RE = re.compile(
    r"^(?P<loc>\S+)\n  .*?\[type=(?P<type>[a-z_]+)(?:,.*input_type=(?P<itype>\w+))?\]$", re.M
)


def _entry_category(loc: str, err_type: str, input_type: str | None) -> ErrorCategory:
    if err_type in _CONTAINER_TYPES and input_type == "str":
        field = next((p for p in reversed(loc.split(".")) if not p.isdigit()), loc)
        return "REF_AS_TEXT" if field.endswith("_ref") else "SERIALIZATION"
    return "SCHEMA_VIOLATION"


def classify_schema_entries(message: str) -> list[ErrorCategory]:
    """Category of every pydantic error listed in a SCHEMA_VALIDATION_ERROR message."""
    return [
        _entry_category(m["loc"], m["type"], m["itype"]) for m in _ENTRY_RE.finditer(message)
    ]


def classify_parse_error(diagnostic: str) -> ErrorCategory | None:
    """Category of one trace diagnostic; None when it is not a PARSE_ERROR.

    A message listing several pydantic errors takes the first present of REF_AS_TEXT,
    SERIALIZATION, SCHEMA_VIOLATION.
    """
    m = _PARSE_RE.match(diagnostic)
    if m is None:
        return None
    code, message = m.group(1), m.group(2)
    if code in _SERIALIZATION_CODES:
        return "SERIALIZATION"
    if code == "SCHEMA_VALIDATION_ERROR":
        cats = set(classify_schema_entries(message))
        priority: tuple[ErrorCategory, ...] = ("REF_AS_TEXT", "SERIALIZATION", "SCHEMA_VIOLATION")
        for cat in priority:
            if cat in cats:
                return cat
        return "SCHEMA_VIOLATION"
    if code.startswith(_CONTRACT_CODES_PREFIX):
        return "SCHEMA_VIOLATION"
    return "OTHER"


def count_categories(diagnostics: Iterable[str]) -> dict[ErrorCategory, int]:
    """Parse errors per category in one trace's `error_diagnostics`."""
    counts: dict[ErrorCategory, int] = dict.fromkeys(CATEGORIES, 0)
    for d in diagnostics:
        cat = classify_parse_error(d)
        if cat is not None:
            counts[cat] += 1
    return counts
