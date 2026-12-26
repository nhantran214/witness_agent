"""Latency group 2: several tool calls per reply, batch compaction of old observations.

- multi_tool_calls runs every independent call of one reply instead of only the first, and the
  whole reply costs one step of budget, so e.g. two ANCHOR_SEARCHes cost one LLM turn, not two;
- compact_history_tokens rewrites old observations into short summaries once they exceed a
  token threshold, in batches so the server prefix cache breaks rarely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.fixtures.budgets import legacy_budget
from tests.unit.test_agent_orchestrator import (
    _HAPPY_TOOL_SCRIPT,
    _make_diamond_components,
    _make_two_clause_plan,
)
from witness_rag.agent.orchestrator import (
    WitnessAgentOrchestrator,
    _compact_old_observations,
)
from witness_rag.contracts.trace import OutputMode, QueryRequest
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.adapter import DeterministicMockLLMAdapter
from witness_rag.operators.observation import count_tokens

_REQ = QueryRequest(query_id="q", query="Which award did projects led by Alice win?",
                    output_mode=OutputMode.RANKED_ENTITIES)


def _batch(*steps: dict[str, Any]) -> dict[str, Any]:
    """One reply carrying the tool calls of several single-call script steps."""
    return {
        "tool_calls": [s["tool_calls"][0] for s in steps],
        "prompt_tokens": 120,
        "completion_tokens": 35 * len(steps),
        "llm_latency_ms": 12.5,
    }


def _run(script: list[dict[str, Any]], profile: Any = None, **budget: Any) -> tuple[Any, list]:
    client, executor, verifier, snapshot_id = _make_diamond_components()
    inner = DeterministicMockLLMAdapter(script=script, model_id="mock-g2")
    calls: list[list[dict[str, Any]]] = []

    class _Rec:
        model_id = "mock-g2"

        def generate(self, messages: Any, **kwargs: Any) -> Any:
            calls.append([dict(m) for m in messages])
            return inner.generate(messages, **kwargs)

    rec = _Rec()
    if profile is not None:
        rec.profile = profile  # type: ignore[attr-defined]
    orch = WitnessAgentOrchestrator(
        llm_adapter=rec, executor=executor, verifier=verifier,
        schema_registry=client.registry, db_snapshot_id=snapshot_id,
        budget=legacy_budget(max_steps=budget.pop("max_steps_override", 10), **budget),
    )
    return orch.run(_REQ, clause_plan=_make_two_clause_plan()), calls


def _answer(res: Any) -> tuple[Any, ...]:
    return (res.artifact.completion_status, [c.domain_id for c in res.artifact.ranked_candidates])


_BATCHED = [
    _batch(_HAPPY_TOOL_SCRIPT[0], _HAPPY_TOOL_SCRIPT[1]),  # ANCHOR_SEARCH -> p_1, expand -> p_2
    _HAPPY_TOOL_SCRIPT[2],
    _HAPPY_TOOL_SCRIPT[3],
]


def test_multi_tool_calls_runs_the_whole_batch_in_one_turn() -> None:
    single, _ = _run(_HAPPY_TOOL_SCRIPT)
    multi, calls = _run(_BATCHED, multi_tool_calls=True)
    assert multi.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert _answer(multi) == _answer(single)
    assert multi.steps_used == single.steps_used == 4
    assert multi.llm_turns == 3 and single.llm_turns == 4
    # Both observations come back in one user message after the batched assistant message.
    obs = calls[1][-1]
    assert obs["role"] == "user" and obs["content"].count("[OPERATOR_RESULT]") == 2
    assert len(calls[1][-2]["tool_calls"]) == 2
    assert "MULTI_CALL_TURN: 2 calls" in multi.trace.error_diagnostics


def test_a_batched_reply_costs_one_step_of_budget() -> None:
    single, _ = _run(_HAPPY_TOOL_SCRIPT, max_steps_override=3)
    multi, calls = _run(_BATCHED, multi_tool_calls=True, max_steps_override=3)
    assert single.artifact.completion_status != CompletionStatus.VERIFIED_COMPLETE
    assert multi.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert multi.steps_used == 4  # every operator call is still recorded
    # The digest after the batch counts replies: 1 of 3 used.
    assert "steps_remaining=2" in calls[1][-1]["content"].split("[OPERATOR_RESULT]")[-1]


def test_without_the_flag_only_the_first_call_of_a_batch_runs() -> None:
    res, calls = _run(_BATCHED)
    assert calls[1][-1]["content"].count("[OPERATOR_RESULT]") == 1
    assert [s.operator.value for s in res.trace.steps][:2] == ["ANCHOR_SEARCH", "TYPED_EXPAND"]
    assert res.trace.steps[1].arguments.get("rel_type") == "WON"  # the batch's 2nd call never ran


def test_submit_in_a_batch_is_skipped_with_a_note() -> None:
    script = [
        _batch(_HAPPY_TOOL_SCRIPT[0], _HAPPY_TOOL_SCRIPT[3]),
        _HAPPY_TOOL_SCRIPT[1], _HAPPY_TOOL_SCRIPT[2], _HAPPY_TOOL_SCRIPT[3],
    ]
    res, calls = _run(script, multi_tool_calls=True)
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert "SUBMIT_WITNESS was not run" in calls[1][-1]["content"]
    assert [s.operator.value for s in res.trace.steps].count("SUBMIT_WITNESS") == 1


def test_calls_beyond_the_per_turn_cap_are_skipped() -> None:
    script = [_batch(_HAPPY_TOOL_SCRIPT[0], _HAPPY_TOOL_SCRIPT[1], _HAPPY_TOOL_SCRIPT[2]),
              _HAPPY_TOOL_SCRIPT[2], _HAPPY_TOOL_SCRIPT[3]]
    res, calls = _run(script, multi_tool_calls=True, max_calls_per_turn=2)
    assert "at most 2 calls per turn" in calls[1][-1]["content"]
    assert res.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def test_single_tool_call_profiles_keep_one_call_per_turn() -> None:
    class _Profile:
        single_tool_call_per_message = True

    res, calls = _run(_BATCHED, profile=_Profile(), multi_tool_calls=True)
    assert calls[1][-1]["content"].count("[OPERATOR_RESULT]") == 1
    assert "7. Independent operator calls" not in calls[0][0]["content"]


def test_system_prompt_mentions_batching_only_when_enabled() -> None:
    _, on = _run(_BATCHED, multi_tool_calls=True)
    _, off = _run(_BATCHED)
    assert "7. Independent operator calls" in on[0][0]["content"]
    assert "7. Independent operator calls" not in off[0][0]["content"]


def _obs(handle: str, n_data: int) -> str:
    data = [f"- item {i} <untrusted>name {i}</untrusted>" for i in range(n_data)]
    return "\n".join([
        f"[OPERATOR_RESULT] op=ANCHOR_SEARCH ok=True handle={handle}",
        "stats: total_matched=9 truncated=False memoized=False",
        "note: something the model should keep",
        "[DATA]", *data,
        "[STATE_DIGEST]", "step=1 steps_remaining=9 pinned_entities=0 nodes_touched=3",
        "pools: p_1(size=9/9 labels=[A] top=x)",
    ])


def _history(n: int) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"},
                                  {"role": "user", "content": "task"}]
    for k in range(1, n + 1):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": str(k)}]})
        msgs.append({"role": "user", "content": _obs(f"p_{k}", 12)})
    return msgs


def test_compaction_waits_for_the_threshold_then_keeps_the_latest_in_full() -> None:
    msgs = _history(3)
    full = [m["content"] for m in msgs]
    assert _compact_old_observations(msgs, threshold_tokens=10_000, count=count_tokens) == 0
    assert [m["content"] for m in msgs] == full
    assert _compact_old_observations(msgs, threshold_tokens=200, count=count_tokens) == 2
    old, latest = msgs[3]["content"], msgs[7]["content"]
    assert latest == full[7]
    assert "[STATE_DIGEST]" not in old and "note: something the model should keep" in old
    assert "handle=p_1" in old and "item 2" in old and "item 3" not in old
    assert "9 more data line(s) omitted" in old
    assert count_tokens(old) < count_tokens(full[3]) / 2
    # Already compacted messages are left alone: the prefix stays stable until the next batch.
    assert _compact_old_observations(msgs, threshold_tokens=200, count=count_tokens) == 0
    msgs += [{"role": "assistant", "content": ""}, {"role": "user", "content": _obs("p_4", 12)}]
    before = [m["content"] for m in msgs[:8]]
    assert _compact_old_observations(msgs, threshold_tokens=200, count=count_tokens) == 1
    assert [m["content"] for m in msgs[:4]] == before[:4]  # earlier summaries unchanged


def test_compaction_handles_multi_call_messages_and_skips_other_user_messages() -> None:
    msgs = _history(1)
    msgs.append({"role": "user", "content": "[VERIFIER_REJECTED] keep me verbatim"})
    msgs.append({"role": "user", "content": _obs("p_2", 12) + "\n\n" + _obs("p_3", 12)})
    msgs.append({"role": "user", "content": _obs("p_4", 1)})
    _compact_old_observations(msgs, threshold_tokens=200, count=count_tokens)
    assert msgs[4]["content"] == "[VERIFIER_REJECTED] keep me verbatim"
    both = msgs[5]["content"]
    assert both.count("[OPERATOR_RESULT]") == 2 and both.count("[COMPACTED]") == 2


def test_compaction_in_a_run_keeps_the_answer() -> None:
    off, _ = _run(_HAPPY_TOOL_SCRIPT)
    on, calls = _run(_HAPPY_TOOL_SCRIPT, compact_history_tokens=200)
    assert _answer(on) == _answer(off)
    last = calls[-1]
    obs = [m["content"] for m in last if m["role"] == "user" and "[OPERATOR_RESULT]" in
           m["content"]]
    assert len(obs) == 3 and "[COMPACTED]" in obs[0] and "[COMPACTED]" not in obs[-1]
    assert any(d.startswith("HISTORY_COMPACTED") for d in on.trace.error_diagnostics)
    assert not any(d.startswith("HISTORY_COMPACTED") for d in off.trace.error_diagnostics)


def test_experiment_config_wires_group2_flags(tmp_path: Path) -> None:
    from witness_rag.runtime.experiment import PhaseAConfig

    cfg = PhaseAConfig.model_validate({
        "experiment_name": "x", "multi_tool_calls": True, "compact_history_tokens": 3000,
        "splits": [{"name": "s", "benchmark": "stark", "dataset": "prime", "split": "val",
                    "graph_profile": "stark_prime", "qa_path": "q", "artifacts_dir": "a"}],
    })
    assert cfg.multi_tool_calls and cfg.compact_history_tokens == 3000
    assert PhaseAConfig.model_validate({"experiment_name": "x", "splits": []}
                                       ).compact_history_tokens is None
