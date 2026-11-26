"""Per-query scoring used by live Phase-A runs (official STaRK metrics, CypherBench EX)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from witness_rag.contracts.clauses import DomainId
from witness_rag.eval.stark_eval import score_stark_query
from witness_rag.ingest.parity_gate import cypherbench_ex_equal, gold_order_matters


def score_stark_ranking(
    predicted_ids: Sequence[DomainId],
    gold_answer_ids: Sequence[DomainId],
    *,
    query_id: str = "q",
) -> dict[str, float]:
    """Hit@1 / Hit@5 / Recall@20 / MRR for one query (duplicates ignored, misses score 0)."""
    s = score_stark_query(query_id, predicted_ids, gold_answer_ids)
    return {"hit@1": s.hit_at_1, "hit@5": s.hit_at_5, "recall@20": s.recall_at_20, "mrr": s.mrr}


def score_cypherbench_rows(
    predicted_rows: Sequence[Mapping[str, Any] | Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    *,
    gold_cypher: str,
) -> dict[str, float]:
    """Official CypherBench execution accuracy (column permutation free, ORDER BY aware)."""
    try:
        ok = cypherbench_ex_equal(
            predicted_rows, gold_rows, order_matters=gold_order_matters(gold_cypher)
        )
    except TypeError:
        ok = False
    return {"ex": 1.0 if ok else 0.0}
