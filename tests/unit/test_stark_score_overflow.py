"""STaRK scoring must survive predicted ids outside int64 (scored as misses, rank kept)."""

from __future__ import annotations

from witness_rag.eval.stark_eval import score_stark_query


def test_huge_predicted_id_is_a_miss_and_keeps_its_rank() -> None:
    s = score_stark_query("q", [10**25, 7, 3], [7])
    assert s.hit_at_1 == 0.0
    assert s.first_hit_rank == 2
    assert s.mrr == 0.5


def test_in_range_ids_score_as_before() -> None:
    s = score_stark_query("q", [7, 3], [7])
    assert (s.hit_at_1, s.first_hit_rank) == (1.0, 1)
