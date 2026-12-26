"""Exemplar bank format, masking, compact AST JSON, prompt lines, retrieval (round 8)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from witness_rag.compiler.ast_compiler import AggregatePlanSpec, PropertyFilter, TraversalHopSpec
from witness_rag.exemplars.bank import (
    ExemplarBank,
    ExemplarRecord,
    compact_ast_json,
    mask_question,
    render_exemplar_lines,
)


def _rec(qid: str, graph: str, ast_json: str = '{"root_label":"Player"}') -> ExemplarRecord:
    return ExemplarRecord(
        qid=qid, graph=graph, question=f"question {qid}", masked_question=f"masked {qid}",
        match_category="basic_(n)", return_pattern_id="n_name", ast_json=ast_json,
    )


def _bank(tmp_path: Path, recs: list[ExemplarRecord], vecs: list[list[float]]) -> ExemplarBank:
    (tmp_path / "bank.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8"
    )
    np.save(tmp_path / "bank_emb.npy", np.asarray(vecs, dtype=np.float32))
    return ExemplarBank.load(tmp_path)


def test_mask_question_longest_first() -> None:
    assert mask_question(
        "Players of Sporting CP B and Sporting CP",
        {"Sporting CP B": "Club", "Sporting CP": "Club"},
    ) == "Players of [Club] and [Club]"


def test_mask_case_insensitive_unicode() -> None:
    assert mask_question(
        "works at the städel museum", {"Städel Museum": "Museum"}
    ) == "works at the [Museum]"


def test_compact_json_hides_internal_fields() -> None:
    spec = AggregatePlanSpec(
        root_var="n", target_var="n", root_label="Player",
        hops=(TraversalHopSpec(
            src_var="n", rel_var="r0", dst_var="m0", rel_type="playsFor", direction="OUT",
            edge_filters=(PropertyFilter(prop="end_year", op=">=", value=2000, or_null=True),),
        ),),
        return_fields=("n.name",), bound_clause_ids=("c1",), distinct_rows="node",
    )
    j = compact_ast_json(spec)
    assert "or_null" not in j and "bound_clause_ids" not in j and "distinct_rows" not in j
    assert '"root_label":"Player"' in j and "plan_spec" not in j
    assert json.loads(j)["hops"][0]["edge_filters"][0] == {"prop": "end_year", "op": ">=",
                                                         "value": 2000}


def test_render_lines_exact_copy() -> None:
    rec = _rec("q1", "soccer")
    lines = render_exemplar_lines([rec])
    assert lines[0] == (
        "Example from a different graph (its labels/relations are NOT in this graph's schema):"
    )
    assert lines[1] == f"Q: {rec.question}" and lines[2] == f"AGGREGATE_PROJECT {rec.ast_json}"
    assert lines[-1] == (
        "Use only labels, relationships and properties from THIS graph's schema. The examples "
        "omit clause_ids; always pass clause_ids for THIS question's clauses."
    )
    assert render_exemplar_lines([]) == []


def test_select_excludes_same_graph_and_long_asts(tmp_path: Path) -> None:
    long_ast = '{"root_label":"' + "x" * 1300 + '"}'
    bank = _bank(
        tmp_path,
        [_rec("a1", "art"), _rec("s1", "soccer"), _rec("s2", "soccer", long_ast),
         _rec("t1", "terrorist_attack")],
        [[1, 0], [0.9, 0.1], [1, 0], [0.5, 0.5]],
    )
    got = bank.select(np.asarray([1.0, 0.0], dtype=np.float32), exclude_graph="art", k=3)
    assert [r.qid for r in got] == ["s1", "t1"]


def test_select_with_fewer_than_k(tmp_path: Path) -> None:
    bank = _bank(tmp_path, [_rec("a1", "art"), _rec("s1", "soccer"), _rec("s2", "soccer")],
                 [[1, 0], [0, 1], [1, 1]])
    got = bank.select(np.asarray([0.0, 1.0], dtype=np.float32), exclude_graph="art", k=3)
    assert [r.qid for r in got] == ["s1", "s2"]
