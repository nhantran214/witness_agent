"""Round 8 Task 4: verified exemplars in the first Regime A user turn (ast_exemplars_k)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _COMPILE_FIRST_SCRIPT,
    _HAPPY_TOOL_SCRIPT,
    _REQ_PLAN,
    _REQ_TABLE,
    DeterministicMockLLMAdapter,
    _make_diamond_components,
    _make_two_clause_plan,
    _RecordingAdapter,
)
from witness_rag.agent.clause_planner import build_planning_prompt
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.exemplars.bank import EXEMPLAR_HEADER, ExemplarRecord
from witness_rag.llm.prompts import COMPILE_FIRST_GUIDANCE

_AST = '{"root_label":"Player","return_fields":["n.name"]}'


class _FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, texts: list[str], *, is_query: bool = False, **_: Any) -> np.ndarray:
        assert is_query
        self.texts.extend(texts)
        return np.tile(np.asarray([1.0, 0.0], dtype=np.float32), (len(texts), 1))


def _write_bank(directory: Path) -> Path:
    graphs = ["art", "art", "soccer", "soccer", "terrorist_attack", "soccer"]
    vecs = [[1, 0], [1, 0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.1, 0.9]]
    recs = [
        ExemplarRecord(qid=f"{g}_{i}", graph=g, question=f"Question {i}?",
                       masked_question=f"Question {i}?", match_category="basic",
                       return_pattern_id="n_name", ast_json=_AST)
        for i, g in enumerate(graphs)
    ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "bank.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8"
    )
    np.save(directory / "bank_emb.npy", np.asarray(vecs, dtype=np.float32))
    return directory


def _orch(
    script: list[Any], bank_dir: Path | None, *, k: int = 3, current_graph: str | None = "art"
) -> tuple[WitnessAgentOrchestrator, _RecordingAdapter, _FakeEmbedder]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    emb = _FakeEmbedder()
    executor.embedder = emb  # type: ignore[assignment]
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-ex"))
    budget = legacy_budget(
        max_steps=10, regime_a_compile_first=True, mention_grounding=True, ast_exemplars_k=k,
        ast_exemplars_dir=str(bank_dir or Path("/nonexistent/cb_exemplars")),
    )
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id, budget=budget,
        current_graph=current_graph,
    )
    return orch, rec, emb


def _script() -> list[Any]:
    return json.loads(json.dumps(_COMPILE_FIRST_SCRIPT))


def _first_user(rec: _RecordingAdapter) -> str:
    return str(rec.calls[0][1]["content"])


def test_default_off_prompt_unchanged(tmp_path: Path) -> None:
    on_zero, rec0, emb0 = _orch(_script(), _write_bank(tmp_path / "b"), k=0, current_graph=None)
    on_zero.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=_script(), model_id="mock-ex"))
    WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, regime_a_compile_first=True, mention_grounding=True),
    ).run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert _first_user(rec0) == _first_user(rec)
    assert EXEMPLAR_HEADER not in _first_user(rec0) and not emb0.texts


def test_exemplars_inserted_after_guidance_in_regime_a(tmp_path: Path) -> None:
    orch, rec, _ = _orch(_script(), _write_bank(tmp_path / "b"))
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    lines = _first_user(rec).splitlines()
    assert lines.count(EXEMPLAR_HEADER) == 3
    guidance_end = lines.index(COMPILE_FIRST_GUIDANCE[-1])
    first_ex = lines.index(EXEMPLAR_HEADER)
    assert first_ex == guidance_end + 2 and lines[guidance_end + 1] == ""
    mention_start = next(i for i, ln in enumerate(lines) if "Alice" in ln and i > first_ex)
    assert first_ex < mention_start
    assert res.trace.exemplar_qids == ("soccer_2", "soccer_3", "terrorist_attack_4")
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def test_regime_b_never_gets_exemplars(tmp_path: Path) -> None:
    orch, rec, emb = _orch(json.loads(json.dumps(_HAPPY_TOOL_SCRIPT)), _write_bank(tmp_path / "b"))
    res = orch.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    assert EXEMPLAR_HEADER not in _first_user(rec)
    assert res.trace.exemplar_qids == () and not emb.texts


def test_same_graph_never_selected(tmp_path: Path) -> None:
    orch, _, _ = _orch(_script(), _write_bank(tmp_path / "b"), k=5)
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert res.trace.exemplar_qids
    assert not any(q.startswith("art_") for q in res.trace.exemplar_qids)


def test_missing_bank_runs_without_exemplars() -> None:
    orch, rec, _ = _orch(_script(), None)
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert EXEMPLAR_HEADER not in _first_user(rec)
    assert any("AST_EXEMPLARS_UNAVAILABLE" in d for d in res.trace.error_diagnostics)


def test_exemplars_require_current_graph(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="current_graph"):
        _orch(_script(), _write_bank(tmp_path / "b"), current_graph=None)


def test_question_names_are_masked_before_embedding(tmp_path: Path) -> None:
    orch, _, emb = _orch(_script(), _write_bank(tmp_path / "b"))
    orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert emb.texts == ["Which projects does [Person] lead?"]


def test_no_mentions_keeps_question(tmp_path: Path) -> None:
    orch, _, emb = _orch(_script(), _write_bank(tmp_path / "b"))
    req = _REQ_TABLE.model_copy(update={"query": "Which projects are led by nobody known?"})
    orch.run(req, clause_plan=_make_two_clause_plan())
    assert emb.texts == ["Which projects are led by nobody known?"]


def test_planning_prompt_has_no_exemplars() -> None:
    """Planning calls carry no exemplars, so a copy of the base run's cache still hits."""
    assert EXEMPLAR_HEADER not in build_planning_prompt(_REQ_TABLE)


# --- Round 8b: exemplars of the predicted MATCH shape only (ast_exemplars_shape) ---------------

def _write_shaped_bank(directory: Path, *, ambiguous: bool = False) -> Path:
    from witness_rag.contracts.clauses import ClauseType
    from witness_rag.exemplars.shape import ShapeClassifier

    graphs = ["soccer", "soccer", "terrorist_attack", "soccer"]
    shapes = ["three", "two", "two", "two"]
    vecs = [[1, 0], [0.9, 0.1], [0.8, 0.2], [0.1, 0.9]]
    recs = [
        ExemplarRecord(qid=f"{g}_{i}", graph=g, question=f"Question {i}?",
                       masked_question=f"Question {i}?", match_category=s,
                       return_pattern_id="n_name", ast_json=_AST)
        for i, (g, s) in enumerate(zip(graphs, shapes, strict=True))
    ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "bank.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8"
    )
    np.save(directory / "bank_emb.npy", np.asarray(vecs, dtype=np.float32))
    a, s_ = ClauseType.ANCHOR_ENTITY, ClauseType.STRUCTURAL_REL
    two, three = [a, s_], [a, s_, s_]
    plans = [two, three] * 10 if not ambiguous else [two, two] * 10
    labels = ["two", "three"] * 10
    ShapeClassifier.fit(["Which projects does X lead?"] * 20, plans, labels).save(
        directory / "shape_clf.joblib"
    )
    return directory


def _shape_orch(bank_dir: Path, *, min_conf: float = 0.7) -> tuple[
    WitnessAgentOrchestrator, _RecordingAdapter, _FakeEmbedder
]:
    orch, rec, emb = _orch(_script(), bank_dir)
    orch.budget = orch.budget.model_copy(
        update={"ast_exemplars_shape": True, "ast_exemplars_min_shape_conf": min_conf}
    )
    return orch, rec, emb


def test_shape_mode_selects_only_the_predicted_shape(tmp_path: Path) -> None:
    orch, rec, _ = _shape_orch(_write_shaped_bank(tmp_path / "b"))
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())  # ANCHOR + STRUCTURAL
    assert res.trace.exemplar_qids == ("soccer_1", "terrorist_attack_2", "soccer_3")
    assert any(d.startswith("AST_EXEMPLARS_SHAPE: two") for d in res.trace.error_diagnostics)
    assert _first_user(rec).count(EXEMPLAR_HEADER) == 3


def test_shape_mode_low_confidence_runs_without_exemplars(tmp_path: Path) -> None:
    orch, rec, _ = _shape_orch(_write_shaped_bank(tmp_path / "b", ambiguous=True))
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert res.trace.exemplar_qids == ()
    assert EXEMPLAR_HEADER not in _first_user(rec)
    assert any(d.startswith("AST_EXEMPLARS_SKIPPED") for d in res.trace.error_diagnostics)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def test_shape_mode_missing_classifier_runs_without_exemplars(tmp_path: Path) -> None:
    bank_dir = _write_bank(tmp_path / "b")  # no shape_clf.joblib
    orch, rec, _ = _shape_orch(bank_dir)
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert res.trace.exemplar_qids == () and EXEMPLAR_HEADER not in _first_user(rec)
    assert any("AST_EXEMPLARS_UNAVAILABLE" in d for d in res.trace.error_diagnostics)
