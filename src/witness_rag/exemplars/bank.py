"""Verified CypherBench exemplars: record format, name masking, retrieval and prompt lines."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from witness_rag.compiler.ast_compiler import AggregatePlanSpec
from witness_rag.operators.registry import AggregateProjectInput

EXEMPLAR_HEADER = (
    "Example from a different graph (its labels/relations are NOT in this graph's schema):"
)
# Second sentence (review I2): exemplars carry no clause_ids, and calls shown without them made
# the model drop clause_ids (latency_ab7: 42-69% of calls), which the verifier then rejects.
EXEMPLAR_FOOTER = (
    "Use only labels, relationships and properties from THIS graph's schema. The examples "
    "omit clause_ids; always pass clause_ids for THIS question's clauses."
)
MAX_AST_CHARS = 1200

# Fields the AGGREGATE_PROJECT tool schema shows the model; an exemplar uses nothing else.
_TOOL_FIELDS = frozenset(AggregateProjectInput.model_fields) - {
    "plan_spec", "source_handle", "clause_ids", "plan_revision",
}


class ExemplarRecord(BaseModel):
    """One execution-verified train question with its AGGREGATE_PROJECT arguments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str
    graph: str
    question: str
    masked_question: str
    match_category: str
    return_pattern_id: str
    ast_json: str


def mask_question(question: str, literals: Mapping[str, str]) -> str:
    """Replace each literal (case-insensitive, NFC) by `[<label>]`, longest literal first."""
    out = unicodedata.normalize("NFC", question)
    for value in sorted(literals, key=len, reverse=True):
        needle = unicodedata.normalize("NFC", value)
        if not needle.strip():
            continue
        out = re.sub(re.escape(needle), f"[{literals[value]}]", out, flags=re.IGNORECASE)
    return out


def compact_ast_json(spec: AggregatePlanSpec) -> str:
    """The spec as AGGREGATE_PROJECT tool arguments: tool-visible fields, defaults dropped."""
    dumped: dict[str, Any] = spec.model_dump(mode="json", exclude_defaults=True)
    args = {k: v for k, v in dumped.items() if k in _TOOL_FIELDS}
    return json.dumps(args, ensure_ascii=False, separators=(",", ":"))


def render_exemplar_lines(records: Sequence[ExemplarRecord]) -> list[str]:
    """Prompt lines for the selected exemplars (empty when there are none)."""
    if not records:
        return []
    lines: list[str] = []
    for rec in records:
        lines += [EXEMPLAR_HEADER, f"Q: {rec.question}", f"AGGREGATE_PROJECT {rec.ast_json}"]
    lines.append(EXEMPLAR_FOOTER)
    return lines


class ExemplarBank:
    """`bank.jsonl` + row-aligned `bank_emb.npy` (masked-question embeddings)."""

    def __init__(self, records: Sequence[ExemplarRecord], vectors: NDArray[np.float32]) -> None:
        if len(records) != vectors.shape[0]:
            raise ValueError(f"{len(records)} records but {vectors.shape[0]} vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.records = list(records)
        self.vectors = (vectors / np.where(norms == 0, 1.0, norms)).astype(np.float32)

    @classmethod
    def load(cls, directory: Path) -> ExemplarBank:
        lines = (directory / "bank.jsonl").read_text(encoding="utf-8").splitlines()
        records = [ExemplarRecord.model_validate_json(x) for x in lines if x.strip()]
        vectors = np.load(directory / "bank_emb.npy").astype(np.float32)
        return cls(records, vectors)

    def select(
        self,
        query_vec: NDArray[np.float32],
        *,
        exclude_graph: str,
        k: int,
        max_ast_chars: int = MAX_AST_CHARS,
        shape: str | None = None,
    ) -> list[ExemplarRecord]:
        """Top-k by cosine, never from `exclude_graph`, skipping over-long ASTs; with `shape`,
        only exemplars of that MATCH shape (round 8b)."""
        if k <= 0 or not self.records:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        order = np.argsort(-(self.vectors @ q), kind="stable")
        out: list[ExemplarRecord] = []
        for i in order:
            rec = self.records[int(i)]
            if rec.graph == exclude_graph or len(rec.ast_json) > max_ast_chars:
                continue
            if shape is not None and rec.match_category != shape:
                continue
            out.append(rec)
            if len(out) == k:
                break
        return out
