"""Value linking for EXACT_TABLE questions: exact node names that the question quotes.

Text-to-query models mostly fail on *where* a quoted value lives (which label, which hop), not on
the value itself. Before the compile-first turn, every node `name` that occurs verbatim in the
question (word-bounded, case-insensitive, simple plurals, typographic apostrophes) is listed with
the labels that carry it. Overlapping matches keep the longest name ('Georgia Guidestones' over
'Georgia'). The lookup is deterministic and costs one read per label, once per graph.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from witness_rag.compiler.ast_compiler import AstCypherCompiler
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'"})
_MIN_NAME_LEN = 3
_MAX_NAMES_PER_LABEL = 500_000


def _normalize(text: str) -> str:
    """Casefold and unify apostrophes; keeps length so offsets map back to the question."""
    return text.translate(_APOSTROPHES).casefold()


@dataclass(frozen=True)
class LinkedMention:
    """A question span equal to the stored `name` of nodes with `labels`."""

    span: str
    value: str
    labels: tuple[str, ...]
    start: int


class NameIndex:
    """normalized name -> (stored name, labels), searched against question text."""

    def __init__(self, entries: dict[str, tuple[str, tuple[str, ...]]]) -> None:
        self._entries = entries
        # Bucket by first word so a question only checks names that can start in it.
        self._by_first: dict[str, list[str]] = {}
        for norm in entries:
            first = re.match(r"[^\W_]+", norm)
            if first is not None and first.start() == 0:
                self._by_first.setdefault(first.group(0), []).append(norm)

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[tuple[str, Sequence[str]]],
        *,
        schema_words: Iterable[str] = (),
    ) -> NameIndex:
        """Build from (name, labels) rows; names equal to a schema word are skipped."""
        skip = {_normalize(w) for w in schema_words}
        skip |= {_normalize(re.sub(r"(?<!^)(?=[A-Z])", " ", w)) for w in schema_words}
        merged: dict[str, tuple[str, set[str]]] = {}
        for name, labels in rows:
            if not isinstance(name, str):
                continue
            norm = _normalize(name.strip())
            if len(norm) < _MIN_NAME_LEN or norm in skip:
                continue
            stored, lbls = merged.setdefault(norm, (name.strip(), set()))
            lbls.update(labels)
        return cls({k: (v[0], tuple(sorted(v[1]))) for k, v in merged.items()})

    @classmethod
    def from_client(
        cls,
        client: Any,
        registry: SchemaSymbolRegistry,
        compiler: AstCypherCompiler,
    ) -> NameIndex:
        """Read every `name` value per label (labels without a `name` property are skipped)."""
        rows: list[tuple[str, tuple[str, ...]]] = []
        for label in registry.labels:
            if registry.label_has_property(label, "name") is False:
                continue
            try:
                compiled = compiler.compile_sample_values(
                    label, "name", limit=_MAX_NAMES_PER_LABEL
                )
                # Its own LIMIT, not the 200k-row cap for model ASTs (round 6 §10).
                result = client.execute_compiled(compiled, max_rows=_MAX_NAMES_PER_LABEL)
            except Exception:  # noqa: BLE001 - linking is advisory; skip unreadable labels
                continue
            rows.extend((r["value"], (label,)) for r in result.rows if r.get("value"))
        words = (*registry.labels, *registry.rel_types)
        return cls.from_rows(rows, schema_words=words)

    def __len__(self) -> int:
        return len(self._entries)

    def link(self, question: str) -> list[LinkedMention]:
        """Longest non-overlapping exact-name matches, in question order."""
        text = _normalize(question)
        found: list[tuple[int, int, str]] = []
        for m in re.finditer(r"[^\W_]+", text):
            start = m.start()
            if start > 0 and (text[start - 1].isalnum() or text[start - 1] in "-'"):
                continue
            tok = m.group(0)
            keys = dict.fromkeys((tok, tok[:-1], tok[:-2]))  # 'bullets' may start 'bullet'
            for norm in (n for k in keys for n in self._by_first.get(k, ())):
                if not text.startswith(norm, start):
                    continue
                end = start + len(norm)
                for suffix in ("", "s", "es"):
                    if not text.startswith(suffix, end):
                        continue
                    stop = end + len(suffix)
                    if stop < len(text) and (text[stop].isalnum() or text[stop] in "-'"):
                        continue
                    found.append((start, stop, norm))
                    break
        found.sort(key=lambda t: (-(t[1] - t[0]), t[0]))
        taken: list[tuple[int, int]] = []
        kept: list[tuple[int, int, str]] = []
        for start, stop, norm in found:
            if any(start < b and a < stop for a, b in taken):
                continue
            taken.append((start, stop))
            kept.append((start, stop, norm))
        kept.sort()
        out: list[LinkedMention] = []
        for start, stop, norm in kept:
            stored, labels = self._entries[norm]
            out.append(LinkedMention(span=question[start:stop], value=stored, labels=labels,
                                     start=start))
        return out


def format_grounded_mentions(mentions: Sequence[LinkedMention]) -> list[str]:
    """Prompt lines for the compile-first turn (empty when nothing was linked)."""
    if not mentions:
        return []
    lines = [
        "GROUNDED NAMES (exact node names found in the question; put each as a `name` filter "
        "on a node of the label shown, reached by its own hop, never on another label):"
    ]
    for m in mentions:
        target = " or ".join(f"{lbl}.name = {m.value!r}" for lbl in m.labels)
        lines.append(f"  - {m.span!r} -> {target}")
    return lines
