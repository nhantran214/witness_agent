"""Round 8b: predict the question's MATCH shape from its clause plan (docs/round8_notes.md §4-5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from witness_rag.contracts.clauses import ClauseType
from witness_rag.exemplars.bank import ExemplarBank, ExemplarRecord
from witness_rag.exemplars.shape import ShapeClassifier, shape_features

A, S, P = ClauseType.ANCHOR_ENTITY, ClauseType.STRUCTURAL_REL, ClauseType.ATTRIBUTE_PREDICATE


def test_shape_features_counts_clause_types_and_cues() -> None:
    f = shape_features("How many attacks targeted the same target as X?", [A, S, S, P])
    g = shape_features("Which painters were born in Rome?", [A, S])
    assert len(f) == len(g)
    assert f != g
    # counts per ClauseType, total, then 0/1 cues
    types = list(ClauseType)
    assert f[types.index(S)] == 2 and f[len(types)] == 4
    assert set(f[len(types) + 1:]) <= {0.0, 1.0}


def _toy() -> ShapeClassifier:
    qs, plans, shapes = [], [], []
    for i in range(20):
        qs.append(f"Which attacks share a target with attack {i}?")
        plans.append([A, S, S])
        shapes.append("chain")
        qs.append(f"How many players play for club {i}?")
        plans.append([A, S])
        shapes.append("one_hop")
    return ShapeClassifier.fit(qs, plans, shapes)


def test_classifier_roundtrip_predicts_trained_shape(tmp_path: Path) -> None:
    clf = _toy()
    path = tmp_path / "shape_clf.joblib"
    clf.save(path)
    loaded = ShapeClassifier.load(path)
    shape, conf = loaded.predict("Which attacks share a target with attack 99?", [A, S, S])
    assert shape == "chain" and 0.5 < conf <= 1.0
    assert loaded.predict("How many players play for club 7?", [A, S])[0] == "one_hop"


def _rec(qid: str, graph: str, shape: str) -> ExemplarRecord:
    return ExemplarRecord(qid=qid, graph=graph, question="q", masked_question="q",
                          match_category=shape, return_pattern_id="n_name", ast_json="{}")


def test_select_filters_by_shape() -> None:
    recs = [_rec("a", "soccer", "chain"), _rec("b", "soccer", "one_hop"),
            _rec("c", "terrorist_attack", "chain"), _rec("d", "art", "chain")]
    bank = ExemplarBank(recs, np.asarray([[1, 0], [1, 0], [0.5, 0.5], [1, 0]], np.float32))
    q = np.asarray([1, 0], np.float32)
    assert [r.qid for r in bank.select(q, exclude_graph="art", k=3, shape="chain")] == ["a", "c"]
    assert [r.qid for r in bank.select(q, exclude_graph="art", k=3)] == ["a", "b", "c"]
    assert bank.select(q, exclude_graph="art", k=3, shape="nope") == []
