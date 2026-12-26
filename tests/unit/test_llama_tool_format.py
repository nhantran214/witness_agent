"""Llama 3.1 tool-call format: stringified list/object/null arguments, one call per message."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from witness_rag.llm.adapter import (
    OpenAICompatibleLLMAdapter,
    coerce_stringified_tool_args,
    load_models_config,
)
from witness_rag.operators.registry import OperatorRegistry


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "x",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _args(call: dict[str, Any]) -> dict[str, Any]:
    return json.loads(call["function"]["arguments"])


TOOLS = OperatorRegistry().get_tool_schemas()


def test_stringified_lists_and_objects_decode_where_the_schema_expects_them() -> None:
    raw = {
        "clause_ids": "['c1', 'c2']",
        "rel_type": "target",
        "edge_filters": "[{'prop': 'year', 'op': '>', 'value': 2000}]",
        "source_entity_ref": '{"label": "drug", "domain_id": 7}',
    }
    (out,) = coerce_stringified_tool_args([_call("TYPED_EXPAND", raw)], TOOLS)
    assert _args(out) == {
        "clause_ids": ["c1", "c2"],
        "rel_type": "target",
        "edge_filters": [{"prop": "year", "op": ">", "value": 2000}],
        "source_entity_ref": {"label": "drug", "domain_id": 7},
    }


def test_optional_none_is_dropped_and_string_fields_are_kept() -> None:
    raw = {"rel_type": "[weird]", "source_entity_ref": "None", "source_label": "None"}
    (out,) = coerce_stringified_tool_args([_call("TYPED_EXPAND", raw)], TOOLS)
    assert _args(out) == {"rel_type": "[weird]", "source_label": "None"}


def test_malformed_values_stay_for_the_parser_to_reject() -> None:
    raw = {"clause_ids": "[c1, oops", "source_entity_ref": "id=4094"}
    call = _call("TYPED_EXPAND", raw)
    assert coerce_stringified_tool_args([call], TOOLS) == (call,)


def test_unknown_tool_is_left_alone() -> None:
    call = _call("NOT_A_TOOL", {"ids": "[1]"})
    assert coerce_stringified_tool_args([call], TOOLS) == (call,)


def _body(profile_name: str) -> dict[str, Any]:
    cfg = load_models_config(Path("configs/models.yaml"))
    adapter = OpenAICompatibleLLMAdapter(cfg.get_profile(profile_name))
    two_calls = [_call("F", {}), {**_call("G", {}), "id": "b"}]
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": two_calls},
    ]
    return adapter._build_request_body(
        messages,
        tools=None,
        tool_choice=None,
        response_format=None,
        temperature=0.0,
        max_tokens=8,
        seed=0,
    )


def test_llama_profile_sends_one_tool_call_per_message() -> None:
    assert [c["id"] for c in _body("llama3_1_8b")["messages"][1]["tool_calls"]] == ["x"]


def test_other_profiles_keep_every_tool_call() -> None:
    assert [c["id"] for c in _body("qwen3_14b_awq")["messages"][1]["tool_calls"]] == ["x", "b"]


def test_coercion_is_enabled_only_for_llama() -> None:
    cfg = load_models_config(Path("configs/models.yaml"))
    assert cfg.get_profile("llama3_1_8b").coerce_stringified_tool_args
    assert not cfg.get_profile("qwen3_14b_awq").coerce_stringified_tool_args


def test_prompt_budget_uses_profile_margin_and_keeps_the_default() -> None:
    from witness_rag.runtime.live_runner import prompt_budget_for

    cfg = load_models_config(Path("configs/models.yaml"))

    def budget(name: str) -> int | None:
        return prompt_budget_for(cfg.get_profile(name), tokenizer_loader=lambda _m: None)[0]

    assert budget("qwen3_14b_awq") == 16384 - 1024 - 512
    assert budget("llama3_1_8b") == 16384 - 1024 - 2560
