"""Parse failures from iter11: 9/100 CypherBench queries ended in LLM_PARSE_FAILURE.

After the compile-first AST the model submits with `compiled_plan_spec` copied from the
AGGREGATE_PROJECT call (extra keys `source_handle`, `clause_ids`), and its retries concatenate
two JSON objects ("Extra data").
"""

from __future__ import annotations

import json

from witness_rag.llm.parser import ToolCallParser
from witness_rag.operators.registry import OperatorName, OperatorRegistry, SubmitWitnessInput


def test_submit_ignores_aggregate_only_keys_in_compiled_plan_spec() -> None:
    sub = SubmitWitnessInput.model_validate({
        "target_handle": "s_1",
        "compiled_plan_spec": {"root_label": "Person", "source_handle": "p1",
                               "clause_ids": ["c1"], "plan_revision": None},
    })
    assert sub.compiled_plan_spec is not None
    assert sub.compiled_plan_spec.root_label == "Person"


def test_tool_call_followed_by_extra_json_keeps_the_first_object() -> None:
    call = {"name": "SUBMIT_WITNESS", "arguments": {"target_handle": "s_1"}}
    text = json.dumps(call) + "\n" + json.dumps(call)
    parsed = ToolCallParser(OperatorRegistry()).parse_tool_call(text)
    assert parsed.operator == OperatorName.SUBMIT_WITNESS
    assert parsed.arguments["target_handle"] == "s_1"


def test_arguments_followed_by_a_stray_brace_are_accepted() -> None:
    raw = {"id": "c", "type": "function",
           "function": {"name": "SUBMIT_WITNESS", "arguments": '{"target_handle": "s_1"}}'}}
    parsed = ToolCallParser(OperatorRegistry()).parse_tool_call(raw)
    assert parsed.arguments["target_handle"] == "s_1"
