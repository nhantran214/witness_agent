"""Backbone diagnostic: parse-error taxonomy and the constrained-decoding profile flag."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from witness_rag.eval.tool_errors import classify_parse_error, count_categories
from witness_rag.llm.adapter import OpenAICompatibleLLMAdapter, load_models_config

# Diagnostics as the orchestrator writes them (taken from llama3_1_8b / qwen3_14b_awq traces).
REF_AS_TEXT = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for TYPED_EXPAND: 1 validation "
    "error for TypedExpandInput\nsource_entity_ref\n  Input should be a valid dictionary or "
    "instance of EntityRef [type=model_type, input_value=\"id=14609 labels=['drug']...\", "
    "input_type=str]\n    For further information visit https://errors.pydantic.dev/2.13/v/model_type"
)
NESTED_REF_AS_TEXT = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for PATTERN_INTERSECT: 1 validation "
    "error for PatternIntersectInput\nconstraints.0.anchor_entity_ref\n  Input should be a valid "
    "dictionary or instance of EntityRef [type=model_type, input_value='id=1', input_type=str]\n"
    "    For further information visit https://errors.pydantic.dev/2.13/v/model_type"
)
GARBLED_OBJECT = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for ANCHOR_SEARCH: 1 validation "
    "error for AnchorSearchInput\nplan_revision\n  Input should be a valid dictionary or instance "
    "of PlanRevision [type=model_type, input_value=\"{'reason': 'ground HARD ...oned in the "
    "question.'}\", input_type=str]\n    For further information visit https://errors.pydantic.dev"
)
GARBLED_LIST = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for PATTERN_INTERSECT: 1 validation "
    "error for PatternIntersectInput\nconstraints\n  Input should be a valid tuple "
    "[type=tuple_type, input_value=\"[{'anchor_handle': 'p_1'... cap hypermethylation'}\", "
    "input_type=str]\n    For further information visit https://errors.pydantic.dev"
)
MISSING = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for SUBMIT_WITNESS: 1 validation "
    "error for SubmitWitnessInput\ncompiled_plan_spec.root_label\n  Field required "
    "[type=missing, input_value={}, input_type=dict]\n    For further information visit x"
)
WRONG_SCALARS = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for PATTERN_INTERSECT: 2 validation "
    "errors for PatternIntersectInput\nconstraints.0.anchor_entity_ref.element_id\n  Input should "
    "be a valid string [type=string_type, input_value=1, input_type=int]\n    For further "
    "information visit x\nconstraints\n  Tuple should have at least 2 items after validation, "
    "not 1 [type=too_short, input_value=[{'a': 1}], input_type=list]\n    For further x"
)
OUT_OF_RANGE = (
    "PARSE_ERROR[SCHEMA_VALIDATION_ERROR]: Invalid arguments for ANCHOR_SEARCH: 1 validation "
    "error for AnchorSearchInput\nk\n  Input should be less than or equal to 200 "
    "[type=less_than_equal, input_value=500, input_type=int]\n    For further information visit x"
)


def test_serialization_errors() -> None:
    for code in ("MALFORMED_JSON", "NON_OBJECT_JSON", "MALFORMED_ARGUMENTS_JSON"):
        assert classify_parse_error(f"PARSE_ERROR[{code}]: Expecting ',' delimiter") == (
            "SERIALIZATION"
        )
    assert classify_parse_error(GARBLED_OBJECT) == "SERIALIZATION"
    assert classify_parse_error(GARBLED_LIST) == "SERIALIZATION"


def test_reference_fields_holding_text() -> None:
    assert classify_parse_error(REF_AS_TEXT) == "REF_AS_TEXT"
    assert classify_parse_error(NESTED_REF_AS_TEXT) == "REF_AS_TEXT"


def test_contract_violations() -> None:
    assert classify_parse_error(MISSING) == "SCHEMA_VIOLATION"
    assert classify_parse_error(WRONG_SCALARS) == "SCHEMA_VIOLATION"
    assert classify_parse_error(OUT_OF_RANGE) == "SCHEMA_VIOLATION"
    assert classify_parse_error(
        "PARSE_ERROR[FORBIDDEN_OUTPUT_MODE_ON_SUBMIT]: SUBMIT_WITNESS forbids `output_mode`"
    ) == "SCHEMA_VIOLATION"
    assert classify_parse_error("PARSE_ERROR[UNKNOWN_OPERATOR]: FOO") == "SCHEMA_VIOLATION"


def test_non_parse_diagnostics_are_ignored_and_counted_per_category() -> None:
    assert classify_parse_error("VERIFIER_REJECTED: c1 unsupported") is None
    assert classify_parse_error("PARSE_ERROR[NO_TOOL_CALL]: neither") == "OTHER"
    counts = count_categories(
        [REF_AS_TEXT, GARBLED_LIST, MISSING, "Budget cap reached", "PARSE_ERROR[MALFORMED_JSON]: x"]
    )
    assert counts == {"SERIALIZATION": 2, "REF_AS_TEXT": 1, "SCHEMA_VIOLATION": 1, "OTHER": 0}


def _capture(profile: str, tools: list[dict[str, Any]] | None, tool_choice: Any = None
             ) -> dict[str, Any]:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    cfg = load_models_config(Path("configs/models.yaml"))
    adapter = OpenAICompatibleLLMAdapter(
        cfg.get_profile(profile), http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    adapter.generate([{"role": "user", "content": "q"}], tools=tools, tool_choice=tool_choice)
    return sent


TOOL = [{"type": "function", "function": {"name": "F", "parameters": {"type": "object"}}}]


def test_constrained_profiles_require_a_tool_call() -> None:
    assert _capture("llama3_1_8b_constrained", TOOL)["tool_choice"] == "required"
    assert _capture("qwen3_14b_awq_constrained", TOOL)["tool_choice"] == "required"


def test_constrained_profile_keeps_an_explicit_choice_and_tool_free_calls() -> None:
    named = {"type": "function", "function": {"name": "F"}}
    assert _capture("llama3_1_8b_constrained", TOOL, named)["tool_choice"] == named
    assert "tool_choice" not in _capture("llama3_1_8b_constrained", None)


def test_default_profiles_send_no_tool_choice() -> None:
    assert "tool_choice" not in _capture("llama3_1_8b", TOOL)
    assert "tool_choice" not in _capture("qwen3_14b_awq", TOOL)


def _without_spec_decode(profile: dict) -> dict:
    """qwen3_14b_awq later gained server-side n-gram speculative decoding
    (docs/latency_group3.md); the diagnostic's other profiles stay as they were run."""
    args = list(profile["vllm_launch_args"])
    if "--speculative-config" in args:
        j = args.index("--speculative-config")
        args = args[:j] + args[j + 2:]
    return {**profile, "vllm_launch_args": type(profile["vllm_launch_args"])(args)}


def test_constrained_profiles_differ_from_their_base_only_by_the_flag() -> None:
    cfg = load_models_config(Path("configs/models.yaml"))
    for base in ("llama3_1_8b", "qwen3_14b_awq"):
        a = cfg.get_profile(base).model_dump(exclude={"profile_name"})
        b = cfg.get_profile(f"{base}_constrained").model_dump(exclude={"profile_name"})
        assert {k for k in a if a[k] != b[k]} == {"default_tool_choice", "vllm_launch_args"}
        extra = list(b["vllm_launch_args"])
        i = extra.index("--tool-strict-level")
        assert extra[i + 1] == "parameter"
        assert extra[:i] + extra[i + 2:] == list(_without_spec_decode(a)["vllm_launch_args"])


def test_qwen_ladder_profiles_differ_only_by_weights() -> None:
    cfg = load_models_config(Path("configs/models.yaml"))
    a = _without_spec_decode(cfg.get_profile("qwen3_14b_awq").model_dump(exclude={"profile_name"}))
    for name in ("qwen3_8b_awq", "qwen3_32b_awq"):
        b = cfg.get_profile(name).model_dump(exclude={"profile_name"})
        assert {k for k in a if a[k] != b[k]} == {"model_id"}


def test_strict_level_is_part_of_the_cache_key_only_when_set() -> None:
    cfg = load_models_config(Path("configs/models.yaml"))

    def sig(name: str) -> str | None:
        return OpenAICompatibleLLMAdapter(cfg.get_profile(name))._decoding_signature()

    assert sig("qwen3_14b_awq") == "xgrammar"
    assert sig("llama3_1_8b") == "xgrammar"
    assert sig("llama3_1_8b_constrained") == "xgrammar|tool_strict_level=parameter"
    assert sig("gpt-4.1") is None
