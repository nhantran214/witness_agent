"""Round 9: trajectory exemplars in the first Regime B user turn (traj_exemplars_k)."""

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
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.exemplars.trajectory import TRAJ_FOOTER, TRAJ_HEADER, TrajectoryRecord


class _FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, texts: list[str], *, is_query: bool = False, **_: Any) -> np.ndarray:
        assert is_query
        self.texts.extend(texts)
        return np.tile(np.asarray([1.0, 0.0], dtype=np.float32), (len(texts), 1))


def _write_bank(directory: Path) -> Path:
    recs = [TrajectoryRecord(qid=f"t{i}", question=f"Train question {i}?",
                             calls=f'ANCHOR_SEARCH {{"query_text":"X{i}"}} -> p_1')
            for i in range(3)]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "bank.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in recs))
    np.save(directory / "bank_emb.npy", np.asarray([[0.2, 0.98], [1, 0], [0.9, 0.44]], np.float32))
    return directory


def _orch(script: list[Any], bank_dir: Path | None, *, k: int = 2, **budget: Any) -> tuple[
    WitnessAgentOrchestrator, _RecordingAdapter, _FakeEmbedder
]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    emb = _FakeEmbedder()
    executor.embedder = emb  # type: ignore[assignment]
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=script, model_id="mock-tx"))
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(
            max_steps=10, regime_a_compile_first=True, traj_exemplars_k=k,
            traj_exemplars_dir=str(bank_dir or Path("/nonexistent/stark_exemplars")), **budget,
        ),
    )
    return orch, rec, emb


def _happy() -> list[Any]:
    return json.loads(json.dumps(_HAPPY_TOOL_SCRIPT))


def _first_user(rec: _RecordingAdapter) -> str:
    return str(rec.calls[0][1]["content"])


def test_default_off_prompt_unchanged(tmp_path: Path) -> None:
    off, rec_off, emb_off = _orch(_happy(), _write_bank(tmp_path / "b"), k=0)
    off.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    client, executor, verifier, snapshot_id = _make_diamond_components()
    rec = _RecordingAdapter(DeterministicMockLLMAdapter(script=_happy(), model_id="mock-tx"))
    WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier, schema_registry=client.registry,
        db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, regime_a_compile_first=True),
    ).run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    assert _first_user(rec_off) == _first_user(rec) and not emb_off.texts


def test_regime_b_gets_nearest_trajectories_before_the_final_instruction(tmp_path: Path) -> None:
    orch, rec, emb = _orch(_happy(), _write_bank(tmp_path / "b"))
    res = orch.run(_REQ_PLAN, clause_plan=_make_two_clause_plan())
    lines = _first_user(rec).splitlines()
    assert lines.count(TRAJ_HEADER) == 2
    assert lines[-3] == TRAJ_FOOTER and lines[-2] == ""
    assert lines[-1].startswith("Select the next enabled operator")
    assert res.trace.exemplar_qids == ("t1", "t2")
    assert emb.texts == [_REQ_PLAN.query]  # the raw question: no masking on STaRK
    assert any(d.startswith("TRAJ_EXEMPLARS: top_sim=1.00") for d in res.trace.error_diagnostics)


def test_regime_a_never_gets_trajectories(tmp_path: Path) -> None:
    orch, rec, emb = _orch(json.loads(json.dumps(_COMPILE_FIRST_SCRIPT)),
                           _write_bank(tmp_path / "b"))
    res = orch.run(_REQ_TABLE, clause_plan=_make_two_clause_plan())
    assert TRAJ_HEADER not in _first_user(rec) and res.trace.exemplar_qids == ()
    assert not emb.texts


def test_missing_bank_fails_at_construction() -> None:
    """A treatment arm without its bank must not silently run as a second control."""
    with pytest.raises(ValueError, match="trajectory bank"):
        _orch(_happy(), None)
    assert _orch(_happy(), None, k=0)[0] is not None  # off: the bank is never read


def test_missing_embedder_fails_at_construction(tmp_path: Path) -> None:
    _write_bank(tmp_path)
    client, executor, verifier, snapshot_id = _make_diamond_components()
    executor.embedder = None
    with pytest.raises(ValueError, match="embedder"):
        WitnessAgentOrchestrator(
            llm_adapter=DeterministicMockLLMAdapter(script=_happy(), model_id="m"),
            executor=executor, verifier=verifier, schema_registry=client.registry,
            db_snapshot_id=snapshot_id,
            budget=legacy_budget(traj_exemplars_k=2, traj_exemplars_dir=str(tmp_path)),
        )
