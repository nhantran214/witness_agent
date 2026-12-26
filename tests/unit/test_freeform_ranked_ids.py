"""freeform_cypher on RANKED_ENTITIES questions: output contract and node-id extraction."""

from __future__ import annotations

from witness_rag.baselines.freeform_cypher import (
    _extract_candidate_ids_from_rows,
    _ranked_answer_instruction,
)


def test_column_named_after_id_property_is_used() -> None:
    rows = ({"node_idx": 5, "name": "a"}, {"node_idx": 7, "name": "b"}, {"node_idx": 5})
    assert _extract_candidate_ids_from_rows(rows, "node_idx") == (5, 7)


def test_qualified_and_prefixed_id_columns() -> None:
    assert _extract_candidate_ids_from_rows(({"d.node_idx": 3},), "node_idx") == (3,)
    assert _extract_candidate_ids_from_rows(({"drug_node_idx": 4},), "node_idx") == (4,)


def test_external_id_column_is_not_a_node_id() -> None:
    # STaRK nodes carry `id` = source accession (DrugBank); it is never scored.
    rows = ({"id": "DB06594", "name": "x"}, {"name": "y"})
    assert _extract_candidate_ids_from_rows(rows, "node_idx") == ()


def test_returned_nodes_and_lists_of_nodes() -> None:
    rows = (
        {"n": {"node_idx": 11, "id": "DB1", "name": "a"}},
        {"ns": [{"node_idx": 12}, {"node_idx": 13}]},
        {"ids": [14, 15], "node_idx": [14, 15]},
    )
    assert _extract_candidate_ids_from_rows(rows, "node_idx") == (11, 12, 13, 14, 15)


def test_id_column_wins_over_node_value_in_the_same_row() -> None:
    rows = ({"m": {"node_idx": 1}, "node_idx": 2},)
    assert _extract_candidate_ids_from_rows(rows, "node_idx") == (2,)


def test_ranked_instruction_names_the_id_property() -> None:
    text = _ranked_answer_instruction("node_idx")
    assert "RETURN DISTINCT n.node_idx AS node_idx" in text
    assert text.endswith("\n")
