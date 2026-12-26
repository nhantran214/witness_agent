"""Latency group 1: answer-type prefetch, inline spot-check, configurable embedder device.

Each change must leave the answer unchanged and only remove sequential LLM turns:
- prefetch_answer_type sends the (question-only) answer-type call alongside clause planning;
- inline_spot_check shows a risky table's sample row with the AGGREGATE_PROJECT observation,
  so submitting that table is the acknowledgement (55% of Gemini CypherBench test queries
  paid one extra turn to resubmit unchanged after SPOT_CHECK_REQUIRED).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _HAPPY_TOOL_SCRIPT,
    _make_diamond_components,
    _make_two_clause_plan,
    _tool_call_step,
)
from tests.unit.test_answer_type_guard import _award_submission_script, _plan
from witness_rag.agent.orchestrator import WitnessAgentOrchestrator
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter, LLMResponse, TokenAccounting

_QUESTION = "Which projects led by Alice won an award?"


class _RoutingAdapter:
    """Answers answer-type calls itself (slowly) and the tool loop from a script; thread-safe."""

    def __init__(self, script: list[dict[str, Any]], label: str, delay_s: float = 0.2) -> None:
        self.inner = DeterministicMockLLMAdapter(script=script, model_id="mock-route")
        self.label = label
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.events: list[tuple[str, str, float]] = []  # (kind, start|end, time)

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    def generate(self, messages: Any, **kwargs: Any) -> LLMResponse:
        fmt = kwargs.get("response_format") or {}
        kind = "answer_type" if fmt.get("json_schema", {}).get("name") == "answer_type" else "loop"
        with self.lock:
            self.events.append((kind, "start", time.perf_counter()))
        if kind == "answer_type":
            time.sleep(self.delay_s)
            resp = LLMResponse(
                content=json.dumps({"answer_phrase": "x", "answer_labels": [self.label]}),
                tool_calls=(),
                usage=TokenAccounting(prompt_tokens=7, completion_tokens=3, llm_latency_ms=1.0),
                model_id=self.model_id,
                finish_reason="stop",
            )
        else:
            with self.lock:
                resp = self.inner.generate(messages, **kwargs)
        with self.lock:
            self.events.append((kind, "end", time.perf_counter()))
        return resp


def _run_ranked(label: str, **budget: Any) -> tuple[Any, _RoutingAdapter]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    llm = _RoutingAdapter(_award_submission_script(), label)
    orch = WitnessAgentOrchestrator(
        llm_adapter=llm, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=8, answer_type_guard=True, **budget),
    )
    res = orch.run(QueryRequest(query_id="q", query=_QUESTION,
                                output_mode=OutputMode.RANKED_ENTITIES),
                   clause_plan=_plan())
    return res, llm


def _summary(res: Any) -> tuple[Any, ...]:
    return (
        res.artifact.completion_status,
        [c.domain_id for c in res.artifact.ranked_candidates],
        res.llm_turns,
        res.total_prompt_tokens,
        res.total_completion_tokens,
    )


def test_prefetch_gives_the_same_answer_and_token_accounting() -> None:
    for label in ("Award", "Project"):  # kept answer, and a switch to the asked-for type
        on, _ = _run_ranked(label, prefetch_answer_type=True)
        off, _ = _run_ranked(label)
        assert _summary(on) == _summary(off)


def test_prefetch_overlaps_the_answer_type_call_with_the_tool_loop() -> None:
    _, llm = _run_ranked("Award", prefetch_answer_type=True)
    starts = [(k, t) for k, e, t in llm.events if e == "start"]
    at_start = next(t for k, t in starts if k == "answer_type")
    first_loop_start = next(t for k, t in starts if k == "loop")
    at_end = next(t for k, e, t in llm.events if k == "answer_type" and e == "end")
    # The answer-type call is in flight while the first tool turn runs.
    assert at_start <= first_loop_start < at_end

    _, seq = _run_ranked("Award")
    kinds = [k for k, e, _ in seq.events if e == "start"]
    assert kinds[-1] == "answer_type"  # without prefetch it is the last, sequential call


def test_prefetch_is_counted_even_when_the_guard_is_never_consulted() -> None:
    """An EXACT_TABLE request never sends the call; a RANKED one always counts it once."""
    on, llm = _run_ranked("Award", prefetch_answer_type=True)
    assert sum(1 for k, e, _ in llm.events if k == "answer_type" and e == "start") == 1
    assert on.llm_turns == 5  # 4 tool turns + 1 answer-type call


def _spot_check_script() -> list[dict[str, Any]]:
    """An element-id-seeded table (trips the 1-row spot-check), submitted unchanged."""
    return [
        _HAPPY_TOOL_SCRIPT[0],
        _HAPPY_TOOL_SCRIPT[1],
        _tool_call_step(
            "AGGREGATE_PROJECT",
            {"source_handle": "p_2", "root_label": "Project", "return_fields": ["name"],
             "clause_ids": ["c2"]},
            call_id="t3",
        ),
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "s_1", "claimed_clause_ids": ["c1", "c2"]},
            call_id="t4",
        ),
    ]


def _run_table(script: list[dict[str, Any]], **budget: Any) -> tuple[Any, list[Any]]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    calls: list[Any] = []
    inner = DeterministicMockLLMAdapter(script=script, model_id="mock-spot")

    class _Rec:
        model_id = "mock-spot"

        def generate(self, messages: Any, **kwargs: Any) -> Any:
            calls.append([dict(m) for m in messages])
            return inner.generate(messages, **kwargs)

    orch = WitnessAgentOrchestrator(
        llm_adapter=_Rec(), executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=10, clause_planning="llm", **budget),
    )
    req = QueryRequest(query_id="q_table", query="Which projects does Alice lead?",
                       output_mode=OutputMode.EXACT_TABLE)
    return orch.run(req, clause_plan=_make_two_clause_plan()), calls


def test_inline_spot_check_shows_the_sample_and_accepts_the_first_submission() -> None:
    res, calls = _run_table(_spot_check_script(), inline_spot_check=True)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE, (
        res.trace.error_diagnostics
    )
    assert not any("SPOT_CHECK_REQUIRED" in d for d in res.trace.error_diagnostics)
    assert res.verifier_rejections == 0 and res.steps_used == 4
    assert "SPOT_CHECK_SHOWN_INLINE: s_1" in res.trace.error_diagnostics
    # The observation the model read before submitting carried the sample row.
    agg_obs = calls[3][-1]["content"]
    assert "[SPOT_CHECK]" in agg_obs and "sample_row" in agg_obs and "'s_1'" in agg_obs


def test_without_inline_spot_check_the_same_script_is_rejected_first() -> None:
    res, calls = _run_table(_spot_check_script())
    assert "SPOT_CHECK_REQUIRED" in res.trace.error_diagnostics[0]
    assert "[SPOT_CHECK]" not in calls[3][-1]["content"]


def test_inline_ack_covers_only_the_table_that_was_shown() -> None:
    """Submitting a pool (no sample shown for it) keeps the normal verifier path."""
    script = [
        *_spot_check_script()[:3],
        _tool_call_step(
            "SUBMIT_WITNESS", {"target_handle": "p_2", "claimed_clause_ids": ["c1", "c2"]},
            call_id="t4",
        ),
    ]
    on, _ = _run_table(script, inline_spot_check=True)
    off, _ = _run_table(script)
    assert on.artifact.completion_status == off.artifact.completion_status
    shown = [d for d in on.trace.error_diagnostics if d.startswith("SPOT_CHECK_SHOWN_INLINE")]
    assert shown == ["SPOT_CHECK_SHOWN_INLINE: s_1"]
    assert [d for d in on.trace.error_diagnostics if d not in shown] == list(
        off.trace.error_diagnostics
    )


def test_experiment_config_wires_latency_flags_and_embedder_device(tmp_path: Path) -> None:
    from witness_rag.runtime.experiment import PhaseAConfig

    cfg = PhaseAConfig.model_validate({
        "experiment_name": "x", "prefetch_answer_type": True, "inline_spot_check": True,
        "embedder_device": "cuda",
        "splits": [{"name": "s", "benchmark": "stark", "dataset": "prime", "split": "val",
                    "graph_profile": "stark_prime", "qa_path": "q", "artifacts_dir": "a"}],
    })
    assert cfg.prefetch_answer_type and cfg.inline_spot_check and cfg.embedder_device == "cuda"
    assert PhaseAConfig.model_validate({**cfg.model_dump(), "prefetch_answer_type": False,
                                        "inline_spot_check": False,
                                        "embedder_device": "cpu"}).embedder_device == "cpu"


def test_cypherbench_sampler_excludes_listed_questions(tmp_path: Path) -> None:
    from witness_rag.runtime.query_sets import load_cypherbench_eval_queries

    qa = Path("data/raw/cypherbench/fd80c26a9f5447e4c9ba952cc70575544117306c/train.json")
    if not qa.exists():
        import pytest

        pytest.skip("CypherBench data not present")
    first = load_cypherbench_eval_queries(qa, graph="terrorist_attack", num_queries=50, seed=42)
    excluded = frozenset(q.query_id for q in first[:25])
    again = load_cypherbench_eval_queries(
        qa, graph="terrorist_attack", num_queries=50, seed=42, exclude_query_ids=excluded
    )
    assert len(again) == 50 and not excluded & {q.query_id for q in again}
