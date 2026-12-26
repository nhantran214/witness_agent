"""Gemini through its OpenAI-compatible endpoint: thinking level, signatures, cache key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from witness_rag.llm.adapter import OpenAICompatibleLLMAdapter, load_models_config

TOOL = [{"type": "function", "function": {"name": "F", "parameters": {"type": "object"}}}]


def _send(profile: str, messages: list[dict[str, Any]], monkeypatch: Any) -> dict[str, Any]:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = load_models_config(Path("configs/models.yaml"))
    adapter = OpenAICompatibleLLMAdapter(
        cfg.get_profile(profile), http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    adapter.generate(messages, tools=TOOL)
    return sent


def test_gemini_profile_sends_its_thinking_level(monkeypatch: Any) -> None:
    body = _send("gemini-2.5-flash-lite", [{"role": "user", "content": "q"}], monkeypatch)
    assert body["reasoning_effort"] == "medium"
    assert body["model"] == "gemini-2.5-flash-lite"
    assert "seed" not in body  # Gemini's endpoint rejects it (HTTP 400 "Unknown name seed")


def test_other_profiles_send_no_reasoning_effort(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    body = _send("gpt-4.1", [{"role": "user", "content": "q"}], monkeypatch)
    assert "reasoning_effort" not in body
    assert body["seed"] == 0


def test_thought_signature_on_a_tool_call_is_sent_back(monkeypatch: Any) -> None:
    # Gemini 3/4 reject a follow-up turn whose first function call lost its thought signature;
    # 2.5 accepts it but reasons worse without it.
    call = {"id": "c1", "type": "function", "function": {"name": "F", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": "SIG"}}}
    body = _send("gemini-2.5-flash-lite", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [call, {**call, "id": "c2"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"},
    ], monkeypatch)
    sent_calls = body["messages"][1]["tool_calls"]
    # Only the executed (first) call is kept, so every call has its tool response.
    assert len(sent_calls) == 1
    assert sent_calls[0]["extra_content"]["google"]["thought_signature"] == "SIG"


def test_thinking_level_is_part_of_the_cache_key() -> None:
    cfg = load_models_config(Path("configs/models.yaml"))

    def sig(name: str) -> str | None:
        return OpenAICompatibleLLMAdapter(cfg.get_profile(name))._decoding_signature()

    assert sig("gemini-2.5-flash-lite") == "reasoning_effort=medium"
    assert sig("gemini-3.5-flash-lite") == "reasoning_effort=medium"
    assert sig("gpt-4.1") is None  # unchanged, so earlier cache entries stay valid
    assert sig("qwen3_14b_awq") == "xgrammar"


def _flaky(profile: str, statuses: list[int], monkeypatch: Any) -> tuple[Any, list[float]]:
    calls = iter(statuses)
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        code = next(calls, 200)
        if code != 200:
            return httpx.Response(code, headers={"retry-after": "3"}, json={"error": "busy"})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("witness_rag.llm.adapter.time.sleep", slept.append)
    cfg = load_models_config(Path("configs/models.yaml"))
    adapter = OpenAICompatibleLLMAdapter(
        cfg.get_profile(profile), http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    return adapter, slept


def test_commercial_api_retries_rate_limits_and_server_errors(monkeypatch: Any) -> None:
    adapter, slept = _flaky("gemini-2.5-flash-lite", [429, 503], monkeypatch)
    assert adapter.generate([{"role": "user", "content": "q"}]).content == "ok"
    assert slept == [3.0, 3.0]  # Retry-After is honoured


def test_client_errors_are_not_retried(monkeypatch: Any) -> None:
    import pytest

    from witness_rag.llm.adapter import LLMHTTPError

    adapter, slept = _flaky("gemini-2.5-flash-lite", [400], monkeypatch)
    with pytest.raises(LLMHTTPError):
        adapter.generate([{"role": "user", "content": "q"}])
    assert slept == []


def test_local_vllm_is_not_retried(monkeypatch: Any) -> None:
    import pytest

    from witness_rag.llm.adapter import LLMHTTPError

    adapter, slept = _flaky("qwen3_14b_awq", [503], monkeypatch)
    with pytest.raises(LLMHTTPError):
        adapter.generate([{"role": "user", "content": "q"}])
    assert slept == []


def test_gemini_35_flash_lite_profile_matches_the_api_rules(monkeypatch: Any) -> None:
    body = _send("gemini-3.5-flash-lite", [{"role": "user", "content": "q"}], monkeypatch)
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["reasoning_effort"] == "medium"
    assert "seed" not in body
