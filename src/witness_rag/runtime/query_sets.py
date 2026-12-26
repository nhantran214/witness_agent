"""Deterministic evaluation query sets for STaRK and CypherBench (dev/val by default, KTD7)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from witness_rag.contracts.clauses import DomainId, OutputMode, QueryRequest
from witness_rag.ingest.cypherbench_loader import load_cypherbench_questions
from witness_rag.ingest.stark_loader import load_stark_qa_splits

# Development data allowed without an explicit flag (KTD7).
STARK_DEV_SPLITS = frozenset({"train", "val"})
# Graphs whose questions are in CypherBench's train.json (the released test.json covers the
# other 7 graphs), so they can be used for development without touching the test split.
CYPHERBENCH_DEV_GRAPHS = frozenset({"terrorist_attack", "art", "biology", "soccer"})


class HeldOutSplitError(PermissionError):
    """Raised when held-out test data is requested without `allow_test_eval=True`."""


@dataclass(frozen=True)
class EvalQuery:
    """One evaluation item: the caller request plus its gold reference."""

    query_id: str
    benchmark: str
    request: QueryRequest
    gold_answer_ids: tuple[DomainId, ...] = ()
    gold_rows: tuple[tuple[Any, ...], ...] | None = None
    gold_cypher: str | None = None


def read_query_id_file(path: Path) -> frozenset[str]:
    """One query id per line; blank lines and '#' comments are ignored."""
    ids = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return frozenset(i for i in ids if i)


def _sample(items: list[Any], num_queries: int | None, seed: int) -> list[Any]:
    if num_queries is None or num_queries >= len(items):
        return items
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(items)), num_queries))
    return [items[i] for i in picked]


def load_stark_eval_queries(
    qa_root: Path,
    *,
    split: str,
    num_queries: int | None,
    seed: int,
    allow_test_eval: bool = False,
    exclude_query_ids: frozenset[str] = frozenset(),
) -> list[EvalQuery]:
    """Sample `num_queries` questions of a STaRK split (RANKED_ENTITIES contract).

    `exclude_query_ids` are removed before sampling, so a fresh slice never contains a
    question the method was developed on.
    """
    if split not in STARK_DEV_SPLITS and not allow_test_eval:
        raise HeldOutSplitError(f"STaRK split {split!r} is held out; pass allow_test_eval.")
    records = [
        r for r in load_stark_qa_splits(qa_root)[split] if r.query_id not in exclude_query_ids
    ]
    return [
        EvalQuery(
            query_id=r.query_id,
            benchmark="stark",
            request=QueryRequest(
                query_id=r.query_id, query=r.query, output_mode=OutputMode.RANKED_ENTITIES
            ),
            gold_answer_ids=tuple(r.answer_ids),
        )
        for r in _sample(list(records), num_queries, seed)
    ]


def load_cypherbench_eval_queries(
    questions_path: Path,
    *,
    graph: str,
    num_queries: int | None,
    seed: int,
    allow_test_eval: bool = False,
    exclude_query_ids: frozenset[str] = frozenset(),
) -> list[EvalQuery]:
    """Sample CypherBench questions of one graph (EXACT_TABLE contract) with gold rows.

    `exclude_query_ids` are removed before sampling (e.g. dev questions used while tuning).
    """
    if graph not in CYPHERBENCH_DEV_GRAPHS and not allow_test_eval:
        raise HeldOutSplitError(f"CypherBench graph {graph!r} is held out; pass allow_test_eval.")
    questions = [
        q for q in load_cypherbench_questions(questions_path, graph_filter=graph)
        if q.qid not in exclude_query_ids
    ]
    out: list[EvalQuery] = []
    for q in _sample(questions, num_queries, seed):
        if q.answer_rows is None:
            raise ValueError(f"CypherBench question {q.qid} has no answer_json reference")
        out.append(
            EvalQuery(
                query_id=q.qid,
                benchmark="cypherbench",
                request=QueryRequest(
                    query_id=q.qid, query=q.question, output_mode=OutputMode.EXACT_TABLE
                ),
                gold_rows=q.answer_rows,
                gold_cypher=q.gold_cypher,
            )
        )
    return out
