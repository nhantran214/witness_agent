"""Answer type: which node label(s) a RANKED_ENTITIES question asks to be returned.

The clause verifier checks that the submitted pool satisfies the clauses, never that it holds
the kind of entity the question asks for, so a trajectory that ends on the wrong hop ('Which
drug ...' answered with the genes the drug targets) closed as VERIFIED_COMPLETE. Reading the
asked-for type is a reading of the question, so one short constrained LLM call picks it from
the graph's own labels; everything that uses it is deterministic, and an invalid reply turns
the check off for that question.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.llm.adapter import LLMAdapter, LLMResponse

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM = (
    "You read a question over a knowledge graph and name the node type of its answers. "
    "Reply with JSON only."
)


def answer_type_response_format(labels: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_type",
            "schema": {
                "type": "object",
                "properties": {
                    "answer_phrase": {"type": "string"},
                    "answer_labels": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(labels)},
                        "minItems": 1,
                        "maxItems": 3,
                    },
                },
                "required": ["answer_phrase", "answer_labels"],
                "additionalProperties": False,
            },
        },
    }


def build_answer_type_messages(
    question: str,
    labels: Sequence[str],
    *,
    examples: Mapping[str, Sequence[str]] | None = None,
) -> list[dict[str, str]]:
    type_lines = []
    for lbl in labels:
        names = [str(n) for n in (examples or {}).get(lbl, ()) if str(n).strip()]
        type_lines.append(f"- {lbl} (e.g. {', '.join(names)})" if names else f"- {lbl}")
    lines = [
        f"Question: {question}",
        "",
        "Node types in the graph, with their best-connected nodes as examples:",
        *type_lines,
        "",
        "Which node type are the entities this question asks to be returned?",
        "1. answer_phrase: copy the noun phrase that names the requested entities, e.g. "
        "'Which drugs target genes expressed in the liver?' -> 'drugs'. The entities the "
        "question uses to describe them (here the genes and the liver) are not the answer.",
        "2. answer_labels: the node type of that phrase. Use the examples to map everyday "
        "words onto a type.",
        "- Give more than one type only when the question explicitly accepts either.",
        'Answer: {"answer_phrase": "...", "answer_labels": ["<type>"]}',
    ]
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_answer_labels(content: str, labels: Sequence[str]) -> tuple[str, ...] | None:
    """Chosen labels mapped onto the schema's spelling; None when nothing valid was chosen."""
    match = _JSON_OBJECT_RE.search(content or "")
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    raw = payload.get("answer_labels") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        return None
    by_fold = {lbl.casefold(): lbl for lbl in labels}
    chosen = tuple(dict.fromkeys(
        by_fold[str(x).casefold()] for x in raw if str(x).casefold() in by_fold
    ))
    return chosen or None


@dataclass(frozen=True)
class AnswerType:
    labels: tuple[str, ...] | None
    response: LLMResponse | None = None


class AnswerTypeResolver:
    """One constrained LLM call per question (cached like every other call)."""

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

    def resolve(
        self,
        question: str,
        labels: Sequence[str],
        *,
        examples: Mapping[str, Sequence[str]] | None = None,
        seed: int = 0,
        trajectory_idx: int = 0,
    ) -> AnswerType:
        if not question.strip() or not labels:
            return AnswerType(labels=None)
        response = self.llm_adapter.generate(
            build_answer_type_messages(question, labels, examples=examples),
            response_format=answer_type_response_format(labels),
            seed=seed,
            trajectory_idx=trajectory_idx,
            db_snapshot_id=self.db_snapshot_id,
            cache_mode=self.cache_mode,
        )
        return AnswerType(labels=parse_answer_labels(response.content, labels), response=response)
