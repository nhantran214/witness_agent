"""Round 9: STaRK trajectory exemplars, the successful tool calls of solved train questions.

Prompt only (no weights trained, no extra LLM call); the witness still comes from the executor
and verifier. Spec: docs/superpowers/specs/2026-12-22-stark-trajectory-exemplars-design.md.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

TRAJ_HEADER = (
    "Example of a solved question on this graph (its entities do not answer THIS question):"
)
TRAJ_FOOTER = (
    "Follow THIS question's clauses. The examples omit clause_ids; always pass clause_ids for "
    "THIS question's clauses."
)
MAX_CALLS_CHARS = 1500
_DROP_KEYS = frozenset({
    "clause_ids", "claimed_clause_ids", "plan_revision", "rationale", "reasoning_summary",
})


class TrajectoryRecord(BaseModel):
    """One solved (hit@1) STaRK train question and its successful calls, one per line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    qid: str
    question: str
    calls: str


PRE_GROUNDED_NOTE = " (pre-grounded by the system)"


def _clean(value: Any, rename: Mapping[str, str]) -> Any:
    """Drop None/empty values at every depth; rename handle strings to exemplar-local names."""
    if isinstance(value, Mapping):
        out = {k: _clean(v, rename) for k, v in value.items() if k not in _DROP_KEYS}
        return {k: v for k, v in out.items() if v is not None and v != [] and v != {} and v != ""}
    if isinstance(value, list):
        return [c for c in (_clean(v, rename) for v in value) if c is not None]
    if isinstance(value, str):
        return rename.get(value, value)
    return value


def _ok(step: Mapping[str, Any]) -> bool:
    return not step.get("error_code") and not step.get("memoized")


def _handle_refs(step: Mapping[str, Any], known: Mapping[str, Any]) -> set[str]:
    """Handles a step consumed: parent_handles, else handle-valued strings in its arguments."""
    parents = step.get("parent_handles")
    if parents:
        return {str(h) for h in parents}
    refs: set[str] = set()

    def walk(v: Any) -> None:
        if isinstance(v, Mapping):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) and v in known:
            refs.add(v)

    walk(step.get("arguments") or {})
    return refs


def witness_steps(steps: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    """The final successful non-empty SUBMIT_WITNESS and the steps its witness depends on.

    None if there is no such submit (then any right answer came from relaxation/fallback,
    not from these calls). Dead-end steps are dropped; the order is kept.
    """
    submits = [i for i, s in enumerate(steps)
               if s.get("operator") == "SUBMIT_WITNESS" and _ok(s)]
    if not submits or (steps[submits[-1]].get("arguments") or {}).get("empty_verified"):
        return None
    last = submits[-1]
    producer: dict[str, int] = {}
    for i, s in enumerate(steps[:last]):
        h = s.get("output_handle")
        if h and _ok(s) and s.get("operator") != "SUBMIT_WITNESS" and h not in producer:
            producer[str(h)] = i
    keep = {last}
    todo = [last]
    while todo:
        for h in _handle_refs(steps[todo.pop()], producer):
            j = producer.get(h)
            if j is not None and j not in keep:
                keep.add(j)
                todo.append(j)
    return [steps[i] for i in sorted(keep)]


def compact_trajectory(
    steps: Sequence[Mapping[str, Any]],
    *,
    pre_grounded: frozenset[str] = frozenset(),
    max_chars: int = MAX_CALLS_CHARS,
) -> str | None:
    """`OPERATOR {args} -> hN` per successful, non-memoized step (None if empty or long).

    Handles are renamed h1, h2, ... in order of production so an exemplar never names a live
    workspace pool; steps whose handle the system pre-grounded are marked.
    """
    rename: dict[str, str] = {}
    lines: list[str] = []
    for st in steps:
        if not _ok(st):
            continue
        out = st.get("output_handle")
        is_submit = st.get("operator") == "SUBMIT_WITNESS"
        if out and not is_submit and out not in rename:
            rename[str(out)] = f"h{len(rename) + 1}"
        args = _clean(dict(st.get("arguments") or {}), rename)
        line = f"{st['operator']} {json.dumps(args, ensure_ascii=False, separators=(',', ':'))}"
        if out and not is_submit:
            line += f" -> {rename[str(out)]}"
            if out in pre_grounded:
                line += PRE_GROUNDED_NOTE
        lines.append(line)
    text = "\n".join(lines)
    if not lines or len(text) > max_chars:
        return None
    return text


def render_trajectory_lines(records: Sequence[TrajectoryRecord]) -> list[str]:
    """Prompt lines for the selected trajectories (empty when there are none)."""
    if not records:
        return []
    lines: list[str] = []
    for rec in records:
        lines += [TRAJ_HEADER, f"Q: {rec.question}", *rec.calls.splitlines()]
    lines.append(TRAJ_FOOTER)
    return lines


class TrajectoryBank:
    """`bank.jsonl` + row-aligned `bank_emb.npy` (question embeddings)."""

    def __init__(
        self, records: Sequence[TrajectoryRecord], vectors: NDArray[np.float32]
    ) -> None:
        if len(records) != vectors.shape[0]:
            raise ValueError(f"{len(records)} records but {vectors.shape[0]} vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.records = list(records)
        self.vectors = (vectors / np.where(norms == 0, 1.0, norms)).astype(np.float32)

    @classmethod
    def load(cls, directory: Path) -> TrajectoryBank:
        lines = (directory / "bank.jsonl").read_text(encoding="utf-8").splitlines()
        records = [TrajectoryRecord.model_validate_json(x) for x in lines if x.strip()]
        return cls(records, np.load(directory / "bank_emb.npy").astype(np.float32))

    def _sims(self, query_vec: NDArray[np.float32]) -> NDArray[np.float32]:
        q = np.asarray(query_vec, dtype=np.float32)
        sims: NDArray[np.float32] = (self.vectors @ (q / (np.linalg.norm(q) or 1.0))).astype(
            np.float32
        )
        return sims

    def select(
        self, query_vec: NDArray[np.float32], *, k: int, without: Sequence[str] = ()
    ) -> list[TrajectoryRecord]:
        """Top-k trajectories by question similarity, none of which calls a `without` operator."""
        if k <= 0 or not self.records:
            return []
        ranked = (self.records[int(i)] for i in np.argsort(-self._sims(query_vec), kind="stable"))
        return list(islice((r for r in ranked if not any(op in r.calls for op in without)), k))

    def top_similarity(self, query_vec: NDArray[np.float32]) -> float:
        return float(self._sims(query_vec).max()) if self.records else 0.0
