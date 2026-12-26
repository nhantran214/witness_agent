"""Latency group 4: fewer generated tokens and repair turns (docs/latency_group4.md).

- json_repair: an unbalanced-bracket tool call is repaired by the parser instead of costing a
  PARSE_ERROR turn;
- clean_history: the history replays the parsed call (as written, minus a plan_revision that
  only restates the plan), not the raw output;
- terse_submit: SUBMIT_WITNESS's unused free-text fields are hidden from its tool schema.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.unit.test_agent_orchestrator import _HAPPY_TOOL_SCRIPT
from tests.unit.test_latency_group2 import _answer, _run
from witness_rag.agent.orchestrator import (
    _replay_tool_calls,
    _without_submit_free_text,
)
from witness_rag.contracts.witness import CompletionStatus
from witness_rag.llm.parser import (
    ToolCallParseError,
    ToolCallParser,
    _balance_json,
)
from witness_rag.operators.registry import OperatorRegistry
from witness_rag.runtime.experiment import PhaseAConfig

_ADD_C1 = {"clause_id": "c1", "type": "ANCHOR_ENTITY", "mode": "HARD",
           "target_role": "person", "description": "Person named Alice"}
_NEW_C3 = {"clause_id": "c3", "type": "ATTRIBUTE_PREDICATE", "mode": "SOFT",
           "target_role": "award", "description": "Award given after 2010"}


@pytest.mark.parametrize(
    ("broken", "fixed"),
    [
        ('{"a": {"b": [{"c": 1}]}', '{"a": {"b": [{"c": 1}]}}'),  # one `}` short
        ('{"a": {"b": [{"c": 1}]}}}', '{"a": {"b": [{"c": 1}]}}'),  # surplus `}`
        ('{"a": [{"c": 1}]}))', '{"a": [{"c": 1}]}'),  # stray `)`
        ('{"a": [{"c": 1}}', '{"a": [{"c": 1}]}'),  # `}` closes the open list first
        ('{"a": "x}]){", "b": 2', '{"a": "x}]){", "b": 2}'),  # brackets in strings untouched
    ],
)
def test_balance_json(broken: str, fixed: str) -> None:
    assert _balance_json(broken) == fixed
    json.loads(_balance_json(broken))


def _content(call: dict[str, Any], cut: str = "", extra: str = "") -> str:
    """A hermes `<tool_call>` block whose JSON lost the closers in `cut` (or gained `extra`)."""
    text = json.dumps(call)
    if cut:
        assert text.endswith(cut)
        text = text[: -len(cut)]
    return f"<tool_call>\n{text}{extra}\n</tool_call>"


_EXPAND = {"name": "TYPED_EXPAND", "arguments": {
    "source_handle": "p_1", "rel_type": "LEADS", "direction": "OUT", "target_label": "Project",
    "clause_ids": ["c2"], "plan_revision": {"reason": "r", "add_clauses": [_ADD_C1]}}}


@pytest.mark.parametrize(("cut", "extra"), [("}}", ""), ("}", ""), ("", "}"), ("}}", "))")])
def test_parser_repairs_unbalanced_tool_calls_only_with_the_flag(cut: str, extra: str) -> None:
    content = _content(_EXPAND, cut, extra)
    if extra != "}":  # a surplus `}` was already tolerated before group 4
        with pytest.raises(ToolCallParseError) as exc:
            ToolCallParser(OperatorRegistry()).parse_response(content=content)
        assert exc.value.error_code == "MALFORMED_JSON"
    call = ToolCallParser(OperatorRegistry(), json_repair=True).parse_response(content=content)
    assert call.op_name == "TYPED_EXPAND"
    assert call.arguments["rel_type"] == "LEADS"
    assert call.plan_revision is not None and call.plan_revision.add_clauses[0].clause_id == "c1"
    assert call.json_repaired == (extra != "}")


def test_repair_moves_keys_left_inside_plan_revision_back_to_arguments() -> None:
    # The model never closed plan_revision, so target_handle etc. landed inside it.
    text = ('{"name": "SUBMIT_WITNESS", "arguments": {"plan_revision": {"reason": "r", '
            '"add_clauses": [' + json.dumps(_ADD_C1) + '], "target_handle": "p_3", '
            '"claimed_clause_ids": ["c1", "c2"]}}')
    call = ToolCallParser(OperatorRegistry(), json_repair=True).parse_response(
        content=f"<tool_call>{text}</tool_call>")
    assert call.op_name == "SUBMIT_WITNESS" and call.json_repaired
    assert call.arguments["target_handle"] == "p_3"
    assert call.arguments["claimed_clause_ids"] == ["c1", "c2"]
    assert call.plan_revision is not None and call.plan_revision.reason == "r"


def test_repair_of_a_malformed_arguments_string() -> None:
    args = json.dumps(_EXPAND["arguments"])[:-2]  # two closers short
    raw = {"id": "t", "type": "function", "function": {"name": "TYPED_EXPAND", "arguments": args}}
    with pytest.raises(ToolCallParseError):
        ToolCallParser(OperatorRegistry()).parse_response(tool_calls=[raw])
    call = ToolCallParser(OperatorRegistry(), json_repair=True).parse_response(tool_calls=[raw])
    assert call.json_repaired and call.arguments["target_label"] == "Project"


def test_raw_arguments_are_the_written_ones_without_plan_revision() -> None:
    call = ToolCallParser(OperatorRegistry()).parse_response(content=_content(_EXPAND))
    assert call.raw_arguments == {k: v for k, v in _EXPAND["arguments"].items()
                                  if k != "plan_revision"}
    assert len(call.arguments) > len(call.raw_arguments)  # validated args carry defaults


def test_replay_drops_a_restating_plan_revision_but_keeps_a_new_clause() -> None:
    from tests.unit.test_agent_orchestrator import _make_two_clause_plan

    parser = ToolCallParser(OperatorRegistry())
    restate = parser.parse_response(content=_content(_EXPAND))
    new = {"name": "TYPED_EXPAND", "arguments": {
        **_EXPAND["arguments"], "plan_revision": {"reason": "r", "add_clauses": [_NEW_C3]}}}
    adds = parser.parse_response(content=_content(new))
    replay = _replay_tool_calls([restate, adds], _make_two_clause_plan())
    first, second = (json.loads(c["function"]["arguments"]) for c in replay)
    assert "plan_revision" not in first and first["rel_type"] == "LEADS"
    assert second["plan_revision"]["add_clauses"][0]["clause_id"] == "c3"
    assert all(c["type"] == "function" and c["id"] for c in replay)


def test_terse_submit_hides_only_the_free_text_fields() -> None:
    tools = OperatorRegistry().get_tool_schemas()
    terse = _without_submit_free_text(tools)
    by_name = {t["function"]["name"]: t["function"]["parameters"] for t in terse}
    before = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    submit = by_name["SUBMIT_WITNESS"]["properties"]
    assert "rationale" not in submit and "reasoning_summary" not in submit
    assert "target_handle" in submit
    assert "rationale" in before["SUBMIT_WITNESS"]["properties"]  # input not mutated
    assert by_name["TYPED_EXPAND"] == before["TYPED_EXPAND"]
    # Still accepted when the model sends them anyway.
    call = ToolCallParser(OperatorRegistry()).parse_response(content=_content(
        {"name": "SUBMIT_WITNESS", "arguments": {"target_handle": "p_3", "rationale": "x"}}))
    assert call.arguments["rationale"] == "x"


def _malformed_step(step: dict[str, Any], cut: str = "}}") -> dict[str, Any]:
    """The same call as a script step, emitted as a broken `<tool_call>` text block."""
    fn = step["tool_calls"][0]["function"]
    args = fn["arguments"]
    call = {"name": fn["name"], "arguments": json.loads(args) if isinstance(args, str) else args}
    call["arguments"]["plan_revision"] = {"reason": "restate", "add_clauses": [_ADD_C1]}
    return {"content": _content(call, cut), "tool_calls": [], "prompt_tokens": 120,
            "completion_tokens": 60, "llm_latency_ms": 12.5}


_BROKEN = [_HAPPY_TOOL_SCRIPT[0], _malformed_step(_HAPPY_TOOL_SCRIPT[1]),
           *_HAPPY_TOOL_SCRIPT[1:]]


def test_json_repair_saves_the_repair_turn() -> None:
    off, _ = _run(_BROKEN)
    on, _ = _run(_BROKEN, json_repair=True)
    assert off.artifact.completion_status == on.artifact.completion_status
    assert on.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE
    assert _answer(on) == _answer(off)
    # Off: the broken reply costs a PARSE_ERROR turn and the script's clean copy is re-issued.
    assert any(d.startswith("PARSE_ERROR[MALFORMED_JSON]") for d in off.trace.error_diagnostics)
    assert "JSON_REPAIRED: 1 call(s)" in on.trace.error_diagnostics
    assert on.llm_turns == off.llm_turns - 1 or on.steps_used == off.steps_used + 1


def test_clean_history_replays_the_parsed_call() -> None:
    _, raw_calls = _run(_BROKEN, json_repair=True)
    _, clean_calls = _run(_BROKEN, json_repair=True, clean_history=True)
    raw_msg, clean_msg = raw_calls[2][-2], clean_calls[2][-2]
    assert raw_msg["role"] == clean_msg["role"] == "assistant"
    assert "<tool_call>" in raw_msg["content"]  # the broken text, verbatim
    assert clean_msg["content"] == ""
    (call,) = clean_msg["tool_calls"]
    args = json.loads(call["function"]["arguments"])
    assert call["function"]["name"] == "TYPED_EXPAND" and args["rel_type"] == "LEADS"
    assert "plan_revision" not in args  # it only restated clause c1


def test_terse_submit_in_a_run_keeps_the_answer() -> None:
    base, _ = _run(_HAPPY_TOOL_SCRIPT)
    terse, _ = _run(_HAPPY_TOOL_SCRIPT, terse_submit=True, clean_history=True, json_repair=True)
    assert _answer(terse) == _answer(base)
    assert terse.artifact.completion_status == CompletionStatus.VERIFIED_COMPLETE


def test_phase_a_config_passes_the_flags() -> None:
    fields = PhaseAConfig.model_fields
    for flag in ("json_repair", "clean_history", "terse_submit"):
        assert fields[flag].default is True  # on by default since 2026-12-18
