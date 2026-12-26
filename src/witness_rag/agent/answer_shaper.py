"""Answer shaping: project the final EXACT_TABLE onto the columns the question asks for.

The tool loop builds a table that is correct as a query result but often carries the
columns it filtered or sorted on ('the attack with the fewest injuries' -> name AND
injuries), and budget fallbacks return (domain_id, name) pools. Which columns are *asked
for* is a reading of the question, so one short constrained LLM call picks them from the
table's own columns; everything else (validation, projection, de-duplication) is
deterministic, and any invalid choice leaves the table unchanged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.llm.adapter import LLMAdapter, LLMResponse

_UNIQUE_RE = re.compile(r"\b(?:unique|distinct)\b", re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_MAX_EXAMPLES = 3

SHAPING_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer_columns",
        "schema": {
            "type": "object",
            "properties": {
                "columns": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "distinct": {"type": "boolean"},
            },
            "required": ["columns", "distinct"],
            "additionalProperties": False,
        },
    },
}

_SYSTEM = (
    "You decide which columns of a database result answer a question. "
    "Reply with JSON only."
)


@dataclass(frozen=True)
class ShapedAnswer:
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    note: str | None = None
    response: LLMResponse | None = None


def _example(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= 80 else text[:77] + "..."


def build_shaping_messages(
    question: str, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, str]]:
    lines = [f"Question: {question}", "", f"Result columns ({len(rows)} rows), with examples:"]
    for col in columns:
        examples = ", ".join(_example(r.get(col)) for r in rows[:_MAX_EXAMPLES])
        lines.append(f"- {col}: {examples}")
    lines += [
        "",
        "List the columns the question asks to be returned, in the order it asks for them.",
        "- Leave out columns that only filter, sort or pick the top/bottom row: 'the city "
        "with the largest population' asks for the city, not its population.",
        "- When the question asks for a value itself (a number, date, count, minimum, "
        "total, yes/no), return only that column.",
        "- 'sorted/ordered by P' only orders the rows: do not return P unless it is also "
        "asked for.",
        "- Keep every column the question asks for: 'names and founding years' needs both.",
        "- distinct=true only when the question asks for unique/distinct values.",
        'Answer: {"columns": [...], "distinct": false}',
    ]
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_shaping_choice(
    content: str, available: Sequence[str]
) -> tuple[tuple[str, ...], bool] | None:
    """(columns, distinct) when every chosen column exists; None for anything else."""
    match = _JSON_OBJECT_RE.search(content or "")
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    raw = payload.get("columns")
    if not isinstance(raw, list) or not raw:
        return None
    chosen = tuple(dict.fromkeys(str(c) for c in raw))
    if any(c not in available for c in chosen):
        return None
    return chosen, bool(payload.get("distinct", False))


# Where a question starts to describe the order of its rows ('..., sorted by the number of
# deaths', 'listed from the earliest to the latest date').
_SORT_PHRASE_RE = re.compile(
    r"\b(?:sorted|ordered|listed|ranked|arranged)\b"
    r"|\bfrom (?:the )?(?:highest|lowest|most|fewest|least|earliest|latest|oldest|newest|"
    r"largest|smallest|biggest)\b",
    re.IGNORECASE,
)
_PROP_STOPWORDS = frozenset({"number", "of", "the", "count", "num"})


def drop_sort_key_column(
    question: str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    sort_by: str | None,
) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...], str | None]:
    """Drop the ORDER BY column when the question only sorts by it.

    'What are the names of attacks in X, sorted by the number of deaths?' asks for names; the
    deaths column only orders them. The column is dropped when `sort_by` ('n0.number_of_deaths')
    names exactly one column, the table has another column, and no word of the property
    ('deaths') appears in the question before its sorting phrase. Returns (columns, rows, note).
    """
    cols = tuple(columns)
    unchanged = (cols, tuple(dict(r) for r in rows), None)
    if not sort_by or len(cols) < 2:
        return unchanged
    match = _SORT_PHRASE_RE.search(question)
    if match is None:
        return unchanged
    var, _, prop = sort_by.rpartition(".")
    matching = [
        c for c in cols
        if c == sort_by.replace(".", "_")
        or (c.endswith("_" + prop) and (not var or c.startswith(var + "_")))
    ]
    if len(matching) != 1:
        return unchanged
    asked = question[: match.start()].lower()
    words = [w for w in prop.lower().split("_") if w and w not in _PROP_STOPWORDS] or [prop]
    if any(re.search(rf"\b{re.escape(w)}", asked) for w in words):
        return unchanged
    keep = tuple(c for c in cols if c != matching[0])
    return (
        keep,
        tuple({c: r.get(c) for c in keep} for r in rows),
        f"ANSWER_SHAPING: dropped sort-only column {matching[0]}.",
    )


def _row_key(row: Mapping[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)


def project_rows(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str], *, distinct: bool
) -> tuple[dict[str, Any], ...]:
    """Keep `columns`; with `distinct`, drop duplicate rows (one list column is unwound)."""
    projected = [{c: r.get(c) for c in columns} for r in rows]
    if not distinct:
        return tuple(projected)
    if len(columns) == 1 and any(isinstance(r[columns[0]], list) for r in projected):
        col = columns[0]
        flat: list[dict[str, Any]] = []
        for r in projected:
            val = r[col]
            # As Cypher UNWIND: a list yields its items, null yields no row.
            vals: list[Any] = val if isinstance(val, list) else ([] if val is None else [val])
            flat.extend({col: v} for v in vals)
        projected = flat
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in projected:
        key = _row_key(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return tuple(out)


class AnswerShaper:
    """One constrained LLM call per multi-column table; deterministic everywhere else."""

    def __init__(
        self,
        llm_adapter: LLMAdapter,
        *,
        db_snapshot_id: str,
        cache_mode: CacheMode | None = None,
    ) -> None:
        self.llm_adapter = llm_adapter
        self.db_snapshot_id = db_snapshot_id
        self.cache_mode = cache_mode

    def shape(
        self,
        question: str,
        columns: Sequence[str],
        rows: Sequence[Mapping[str, Any]],
        *,
        seed: int = 0,
        trajectory_idx: int = 0,
    ) -> ShapedAnswer:
        cols = tuple(columns)
        unchanged = ShapedAnswer(columns=cols, rows=tuple(dict(r) for r in rows))
        if not rows or not cols:
            return unchanged
        if len(cols) == 1:
            if _UNIQUE_RE.search(question) is None:
                return unchanged
            deduped = project_rows(rows, cols, distinct=True)
            if len(deduped) == len(rows):
                return unchanged
            return ShapedAnswer(
                columns=cols, rows=deduped,
                note=f"ANSWER_SHAPING: unique values of {cols[0]} ({len(rows)} -> "
                f"{len(deduped)} rows).",
            )

        response = self.llm_adapter.generate(
            build_shaping_messages(question, cols, rows),
            response_format=SHAPING_RESPONSE_FORMAT,
            seed=seed,
            trajectory_idx=trajectory_idx,
            db_snapshot_id=self.db_snapshot_id,
            cache_mode=self.cache_mode,
        )
        choice = parse_shaping_choice(response.content, cols)
        if choice is None:
            return ShapedAnswer(columns=cols, rows=unchanged.rows, response=response)
        chosen, distinct = choice
        if chosen == cols and not distinct:
            return ShapedAnswer(columns=cols, rows=unchanged.rows, response=response)
        shaped = project_rows(rows, chosen, distinct=distinct)
        dropped = [c for c in cols if c not in chosen]
        return ShapedAnswer(
            columns=chosen,
            rows=shaped,
            note=(
                f"ANSWER_SHAPING: kept {list(chosen)}, dropped {dropped}"
                + (", distinct" if distinct else "")
                + "."
            ),
            response=response,
        )
