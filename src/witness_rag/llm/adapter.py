"""Dual-tier LLM Adapter (Commercial API + Local vLLM), SQLite Cache & Tier-2 WitnessRank."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from witness_rag.cache.sqlite_cache import (
    CacheKey,
    CacheMode,
    DeterministicSQLiteCache,
)
from witness_rag.contracts.sanitizer import sanitize_text
from witness_rag.contracts.trace import WitnessRankTier2Verdict
from witness_rag.witness.witness_rank import ListwiseRerankerBackend

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


class LLMHTTPError(RuntimeError):
    """Raised for non-2xx LLM endpoint responses, carrying the sanitized server message."""


class ModelProfile(BaseModel):
    """Typed model configuration for commercial API or local vLLM tiers (KTD6, R14)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_name: str = Field(min_length=1)
    tier: Literal["commercial", "local_vllm"]
    provider: Literal["openai", "vllm"]
    model_id: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)
    enable_prefix_caching: bool = False
    guided_decoding_backend: str | None = None
    max_model_len: int | None = Field(default=None, ge=512)
    gpu_memory_utilization: float | None = Field(default=None, gt=0.0, le=0.98)
    max_concurrent_trajectories: int = Field(default=1, ge=1, le=32)
    quantization: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=16384)
    timeout_s: float = Field(default=60.0, gt=0.0)
    vllm_launch_args: tuple[str, ...] = Field(default=())

    @field_validator("api_key_env")
    @classmethod
    def _validate_env_var_name(cls, value: str) -> str:
        if not _ENV_VAR_NAME_RE.match(value):
            raise ValueError(
                f"api_key_env must be an uppercase env var name (never a raw secret), got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_local_loopback(self) -> ModelProfile:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid model base_url: {self.base_url!r}")
        if self.tier == "local_vllm" and parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"Local vLLM profile '{self.profile_name}' MUST bind strictly to loopback "
                f"(127.0.0.1/localhost), got host={parsed.hostname!r}"
            )
        return self

    def build_vllm_launch_command(self) -> list[str]:
        """Construct deterministic `vllm serve` CLI command from profile fields."""
        cmd = ["vllm", "serve", self.model_id]
        if self.vllm_launch_args:
            cmd.extend(self.vllm_launch_args)
        return cmd


class ModelsConfig(BaseModel):
    """Top-level typed loader model for `configs/models.yaml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_commercial_profile: str = Field(min_length=1)
    default_local_profile: str = Field(min_length=1)
    profiles: dict[str, ModelProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_defaults(self) -> ModelsConfig:
        if self.default_commercial_profile not in self.profiles:
            raise ValueError(
                f"default_commercial_profile '{self.default_commercial_profile}' not in profiles"
            )
        if self.default_local_profile not in self.profiles:
            raise ValueError(
                f"default_local_profile '{self.default_local_profile}' not in profiles"
            )
        return self

    def get_profile(self, name: str) -> ModelProfile:
        if name not in self.profiles:
            raise KeyError(
                f"Unknown model profile '{name}'. Available: {sorted(self.profiles.keys())}"
            )
        return self.profiles[name]


def load_models_config(path: Path) -> ModelsConfig:
    """Load and validate dual-tier LLM profiles from YAML (R14)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {path}")
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, Mapping):
        raise ValueError(f"Missing `profiles` mapping in {path}")

    parsed_profiles: dict[str, ModelProfile] = {}
    for pname, pdata in raw_profiles.items():
        if not isinstance(pdata, Mapping):
            raise ValueError(f"Profile '{pname}' in {path} must be a mapping")
        merged = dict(pdata)
        merged["profile_name"] = str(pname)
        parsed_profiles[str(pname)] = ModelProfile.model_validate(merged)

    return ModelsConfig(
        default_commercial_profile=str(raw["default_commercial_profile"]),
        default_local_profile=str(raw["default_local_profile"]),
        profiles=parsed_profiles,
    )


class TokenAccounting(BaseModel):
    """Per-call token and latency accounting (R12)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    embedding_tokens: int = Field(default=0, ge=0)
    llm_latency_ms: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False


class LLMResponse(BaseModel):
    """Normalized immutable response returned by any LLMAdapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = ""
    tool_calls: tuple[dict[str, Any], ...] = Field(default=())
    usage: TokenAccounting = Field(default_factory=TokenAccounting)
    model_id: str = Field(min_length=1)
    finish_reason: str = "stop"


def _hash_canonical(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_llm_cache_key(
    *,
    model_id: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    response_format: Mapping[str, Any] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    guided_decoding_backend: str | None = None,
    seed: int = 0,
    trajectory_idx: int = 0,
    db_snapshot_id: str = "",
    prompt_prefix_hash: str | None = None,
) -> CacheKey:
    """Build a canonical CacheKey isolating enabled_operators, rerank prompts, and trajectories."""
    tool_names = [
        str(t.get("function", {}).get("name", ""))
        for t in (tools or ())
        if isinstance(t, Mapping)
    ]
    prompt_hash = _hash_canonical(
        {
            "messages": [dict(m) for m in messages],
            "prompt_prefix_hash": prompt_prefix_hash or "",
            "tool_names": tool_names,
        }
    )
    params_hash = _hash_canonical(
        {
            "tools": [dict(t) for t in (tools or ())],
            "tool_choice": tool_choice,
            "response_format": dict(response_format) if response_format is not None else None,
            "temperature": round(float(temperature), 6),
            "max_tokens": int(max_tokens),
            "guided_decoding_backend": guided_decoding_backend,
        }
    )
    return CacheKey(
        model_id=model_id,
        prompt_hash=prompt_hash,
        params_hash=params_hash,
        seed=seed,
        trajectory_idx=trajectory_idx,
        db_snapshot_id=db_snapshot_id,
    )


@runtime_checkable
class LLMAdapter(Protocol):
    """Protocol implemented by live OpenAI/vLLM adapters and deterministic mock adapters."""

    @property
    def model_id(self) -> str: ...

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        response_format: Mapping[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int = 0,
        trajectory_idx: int = 0,
        db_snapshot_id: str = "",
        cache_mode: CacheMode | None = None,
        prompt_prefix_hash: str | None = None,
    ) -> LLMResponse: ...


def _extract_thinking_tokens(raw_usage: Mapping[str, Any]) -> int:
    if isinstance(raw_usage.get("thinking_tokens"), int):
        return max(0, int(raw_usage["thinking_tokens"]))
    details = raw_usage.get("completion_tokens_details")
    if isinstance(details, Mapping) and isinstance(details.get("reasoning_tokens"), int):
        return max(0, int(details["reasoning_tokens"]))
    return 0


class OpenAICompatibleLLMAdapter:
    """Zero-SDK-lockin httpx adapter supporting OpenAI API and local vLLM 127.0.0.1:8000/v1."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        cache: DeterministicSQLiteCache | None = None,
        cache_mode: CacheMode = "read_write",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.profile = profile
        self.cache = cache
        self.cache_mode: CacheMode = cache_mode
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=profile.timeout_s)
        self._semaphore = threading.BoundedSemaphore(profile.max_concurrent_trajectories)

    @property
    def model_id(self) -> str:
        return self.profile.model_id

    def _resolve_api_key(self) -> str:
        key = os.environ.get(self.profile.api_key_env, "").strip()
        if not key and self.profile.tier == "commercial":
            raise RuntimeError(
                f"Environment variable '{self.profile.api_key_env}' is required for "
                f"commercial model profile '{self.profile.profile_name}'."
            )
        return key or "EMPTY"

    def _build_request_body(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        tool_choice: str | Mapping[str, Any] | None,
        response_format: Mapping[str, Any] | None,
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.profile.model_id,
            "messages": [dict(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if tools:
            body["tools"] = [dict(t) for t in tools]
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = dict(response_format)
        if self.profile.provider == "vllm" and self.profile.guided_decoding_backend:
            body["guided_decoding_backend"] = self.profile.guided_decoding_backend
        return body

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        response_format: Mapping[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int = 0,
        trajectory_idx: int = 0,
        db_snapshot_id: str = "",
        cache_mode: CacheMode | None = None,
        prompt_prefix_hash: str | None = None,
    ) -> LLMResponse:
        eff_temp = self.profile.temperature if temperature is None else temperature
        eff_max_tokens = self.profile.max_tokens if max_tokens is None else max_tokens
        eff_cache_mode = cache_mode if cache_mode is not None else self.cache_mode

        cache_key = build_llm_cache_key(
            model_id=self.profile.model_id,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            guided_decoding_backend=(
                self.profile.guided_decoding_backend
                if self.profile.provider == "vllm"
                else None
            ),
            seed=seed,
            trajectory_idx=trajectory_idx,
            db_snapshot_id=db_snapshot_id,
            prompt_prefix_hash=prompt_prefix_hash,
        )

        if self.cache is not None:
            cached = self.cache.get(cache_key, mode=eff_cache_mode)
            if cached is not None:
                resp = LLMResponse.model_validate(cached.response)
                return resp.model_copy(
                    update={
                        "usage": resp.usage.model_copy(
                            update={"cache_hit": True, "llm_latency_ms": 0.0}
                        )
                    }
                )

        api_key = self._resolve_api_key()
        endpoint = f"{self.profile.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = self._build_request_body(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            seed=seed,
        )

        t0 = time.perf_counter()
        with self._semaphore:
            http_resp = self._client.post(endpoint, headers=headers, json=body)
            if http_resp.is_error:
                # Keep the server's explanation (vLLM puts the reason for a 400 in the body).
                raise LLMHTTPError(
                    f"{self.profile.profile_name}: HTTP {http_resp.status_code} from "
                    f"{endpoint}: {sanitize_text(http_resp.text)[:2000]}"
                )
            payload = http_resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = payload.get("choices") or []
        first_choice = choices[0] if choices else {}
        message = first_choice.get("message") or {}
        content = str(message.get("content") or "")
        raw_tool_calls = message.get("tool_calls") or ()
        tool_calls = tuple(dict(tc) for tc in raw_tool_calls if isinstance(tc, Mapping))
        finish_reason = str(first_choice.get("finish_reason") or "stop")

        raw_usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
        usage = TokenAccounting(
            prompt_tokens=max(0, int(raw_usage.get("prompt_tokens", 0))),
            completion_tokens=max(0, int(raw_usage.get("completion_tokens", 0))),
            thinking_tokens=_extract_thinking_tokens(raw_usage),
            embedding_tokens=0,
            llm_latency_ms=round(elapsed_ms, 3),
            cache_hit=False,
        )
        llm_resp = LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            model_id=str(payload.get("model") or self.profile.model_id),
            finish_reason=finish_reason,
        )

        if self.cache is not None:
            extra_secrets = (api_key,) if api_key and api_key != "EMPTY" else ()
            self.cache.put(
                cache_key,
                llm_resp.model_dump(mode="json"),
                metadata={
                    "profile_name": self.profile.profile_name,
                    "provider": self.profile.provider,
                    "tier": self.profile.tier,
                    "prompt_prefix_hash": prompt_prefix_hash or "",
                    "llm_latency_ms": round(elapsed_ms, 3),
                },
                mode=eff_cache_mode,
                extra_secrets=extra_secrets,
            )

        return llm_resp

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatibleLLMAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class CachedListwiseRerankerBackend(ListwiseRerankerBackend):
    """Tier-2 WitnessRank listwise backend wired through LLMAdapter + SQLite cache (U6)."""

    def __init__(
        self,
        llm_adapter: LLMAdapter,
        *,
        db_snapshot_id: str = "",
        seed: int = 0,
        trajectory_idx: int = 0,
        cache_mode: CacheMode = "read_write",
    ) -> None:
        self.llm_adapter = llm_adapter
        self.db_snapshot_id = db_snapshot_id
        self.seed = seed
        self.trajectory_idx = trajectory_idx
        self.cache_mode: CacheMode = cache_mode
        self.last_usage: TokenAccounting | None = None
        self.last_verdict: WitnessRankTier2Verdict | None = None

    @property
    def model_id(self) -> str:
        return self.llm_adapter.model_id

    def rerank_listwise(
        self,
        *,
        query: str,
        prompt: str,
        candidate_element_ids: tuple[str, ...],
        prompt_hash: str,
    ) -> WitnessRankTier2Verdict:
        del query
        messages = (
            {
                "role": "system",
                "content": (
                    "You are WitnessRank Tier-2. Return ONLY a JSON object with keys "
                    "`ranked_element_ids` (ordered list of candidate element_ids) and "
                    "optional `rationales` (dict mapping element_id to brief rationale)."
                ),
            },
            {"role": "user", "content": prompt},
        )
        resp = self.llm_adapter.generate(
            messages,
            response_format={"type": "json_object"},
            seed=self.seed,
            trajectory_idx=self.trajectory_idx,
            db_snapshot_id=self.db_snapshot_id,
            cache_mode=self.cache_mode,
            prompt_prefix_hash=f"witness_rank_tier2:{prompt_hash}",
        )
        self.last_usage = resp.usage

        ranked_ids: list[str] = []
        rationales: dict[str, str] = {}
        try:
            parsed = json.loads(resp.content)
            if isinstance(parsed, Mapping):
                raw_ids = parsed.get("ranked_element_ids")
                if isinstance(raw_ids, list):
                    valid_set = set(candidate_element_ids)
                    for item in raw_ids:
                        s_item = str(item)
                        if s_item in valid_set and s_item not in ranked_ids:
                            ranked_ids.append(s_item)
                # Short keys: candidate numbers [1..M] in prompt order.
                raw_keys = parsed.get("ranking")
                if isinstance(raw_keys, list):
                    for item in raw_keys:
                        try:
                            k = int(str(item).strip().strip("[]"))
                        except ValueError:
                            continue
                        if 1 <= k <= len(candidate_element_ids):
                            eid = candidate_element_ids[k - 1]
                            if eid not in ranked_ids:
                                ranked_ids.append(eid)
                raw_rats = parsed.get("rationales")
                if isinstance(raw_rats, Mapping):
                    rationales = {str(k): str(v)[:200] for k, v in raw_rats.items()}
        except (json.JSONDecodeError, TypeError, ValueError):
            ranked_ids = []

        # Append any omitted candidates deterministically in Tier-1 order.
        for eid in candidate_element_ids:
            if eid not in ranked_ids:
                ranked_ids.append(eid)

        verdict = WitnessRankTier2Verdict(
            model_id=resp.model_id,
            prompt_hash=prompt_hash,
            ranked_element_ids=tuple(ranked_ids),
            rationales=rationales,
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
        )
        self.last_verdict = verdict
        return verdict


MockTurnItem = (
    LLMResponse
    | Mapping[str, Any]
    | str
    | Callable[[int, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]] | None], LLMResponse]
)


def make_tool_call_response(
    op_name: str,
    arguments: Mapping[str, Any],
    *,
    model_id: str = "mock-llm",
    call_id: str | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
    thinking_tokens: int = 0,
    llm_latency_ms: float = 1.0,
) -> LLMResponse:
    """Helper constructing a well-formed OpenAI tool_call LLMResponse for deterministic tests."""
    tc = {
        "id": call_id or f"call_{op_name.lower()}",
        "type": "function",
        "function": {
            "name": op_name,
            "arguments": json.dumps(dict(arguments), sort_keys=True, ensure_ascii=False),
        },
    }
    return LLMResponse(
        content="",
        tool_calls=(tc,),
        usage=TokenAccounting(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            embedding_tokens=0,
            llm_latency_ms=llm_latency_ms,
            cache_hit=False,
        ),
        model_id=model_id,
        finish_reason="tool_calls",
    )


class DeterministicMockLLMAdapter:
    """Scripted deterministic mock LLM adapter for exhaustive 0-API FSM unit tests (U6)."""

    def __init__(
        self,
        scripted_turns: Sequence[MockTurnItem] | None = None,
        *,
        script: Sequence[MockTurnItem] | None = None,
        model_id: str = "mock-llm-v1",
        cache: DeterministicSQLiteCache | None = None,
        cache_mode: CacheMode = "read_write",
        repeat_last: bool = False,
    ) -> None:
        turns = script if script is not None else (scripted_turns or ())
        self._scripted = list(turns)
        self._model_id = model_id
        self.cache = cache
        self.cache_mode: CacheMode = cache_mode
        self.repeat_last = repeat_last
        self._cursor = 0
        self.calls: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def reset(self) -> None:
        self._cursor = 0
        self.calls.clear()

    def _materialize_turn(
        self,
        turn_idx: int,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> LLMResponse:
        if not self._scripted:
            return LLMResponse(
                content="",
                tool_calls=(),
                usage=TokenAccounting(prompt_tokens=10, completion_tokens=1, llm_latency_ms=0.5),
                model_id=self._model_id,
                finish_reason="stop",
            )
        if turn_idx < len(self._scripted):
            item = self._scripted[turn_idx]
        elif self.repeat_last:
            item = self._scripted[-1]
        else:
            item = self._scripted[-1]

        if callable(item):
            return item(turn_idx, messages, tools)
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            return LLMResponse(
                content=item,
                tool_calls=(),
                usage=TokenAccounting(prompt_tokens=80, completion_tokens=20, llm_latency_ms=0.5),
                model_id=self._model_id,
                finish_reason="stop",
            )
        # Full response dict shorthand: {"content": ..., "tool_calls": [...], "prompt_tokens": ...}
        if "tool_calls" in item or "content" in item:
            raw_tcs = item.get("tool_calls") or ()
            tcs = tuple(dict(tc) for tc in raw_tcs) if isinstance(raw_tcs, Sequence) else ()
            usage = TokenAccounting(
                prompt_tokens=int(item.get("prompt_tokens", 100)),
                completion_tokens=int(item.get("completion_tokens", 30)),
                thinking_tokens=int(item.get("thinking_tokens", 0)),
                embedding_tokens=int(item.get("embedding_tokens", 0)),
                llm_latency_ms=float(item.get("llm_latency_ms", 0.5)),
                cache_hit=False,
            )
            return LLMResponse(
                content=str(item.get("content", "")),
                tool_calls=tcs,
                usage=usage,
                model_id=self._model_id,
                finish_reason=str(
                    item.get("finish_reason", "tool_calls" if tcs else "stop")
                ),
            )
        # Mapping shorthand: {"op_name": ..., "arguments": ...} or {"name": ..., "arguments": ...}
        if "function" in item:
            return LLMResponse(
                content="",
                tool_calls=(dict(item),),
                usage=TokenAccounting(prompt_tokens=100, completion_tokens=30, llm_latency_ms=0.5),
                model_id=self._model_id,
                finish_reason="tool_calls",
            )
        name = str(item.get("op_name") or item.get("name") or "")
        args = item.get("arguments", {})
        if isinstance(args, Mapping):
            return make_tool_call_response(
                name,
                args,
                model_id=self._model_id,
                call_id=f"call_{turn_idx}",
            )
        return LLMResponse(
            content="",
            tool_calls=(
                {
                    "id": f"call_{turn_idx}",
                    "type": "function",
                    "function": {"name": name, "arguments": str(args)},
                },
            ),
            usage=TokenAccounting(prompt_tokens=100, completion_tokens=30, llm_latency_ms=0.5),
            model_id=self._model_id,
            finish_reason="tool_calls",
        )

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        response_format: Mapping[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int = 0,
        trajectory_idx: int = 0,
        db_snapshot_id: str = "",
        cache_mode: CacheMode | None = None,
        prompt_prefix_hash: str | None = None,
    ) -> LLMResponse:
        eff_mode = cache_mode if cache_mode is not None else self.cache_mode
        cache_key = build_llm_cache_key(
            model_id=self._model_id,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            temperature=0.0 if temperature is None else temperature,
            max_tokens=1024 if max_tokens is None else max_tokens,
            seed=seed,
            trajectory_idx=trajectory_idx,
            db_snapshot_id=db_snapshot_id,
            prompt_prefix_hash=prompt_prefix_hash,
        )
        self.calls.append(
            {
                "turn_index": self._cursor,
                "messages": [dict(m) for m in messages],
                "tools": [dict(t) for t in (tools or ())],
                "seed": seed,
                "trajectory_idx": trajectory_idx,
                "db_snapshot_id": db_snapshot_id,
                "prompt_prefix_hash": prompt_prefix_hash,
            }
        )

        if self.cache is not None:
            cached = self.cache.get(cache_key, mode=eff_mode)
            if cached is not None:
                self._cursor += 1
                resp = LLMResponse.model_validate(cached.response)
                return resp.model_copy(
                    update={
                        "usage": resp.usage.model_copy(
                            update={"cache_hit": True, "llm_latency_ms": 0.0}
                        )
                    }
                )

        turn_idx = self._cursor
        self._cursor += 1
        resp = self._materialize_turn(turn_idx, messages, tools)

        if self.cache is not None:
            self.cache.put(
                cache_key,
                resp.model_dump(mode="json"),
                metadata={
                    "mock_turn": turn_idx,
                    "prompt_prefix_hash": prompt_prefix_hash or "",
                },
                mode=eff_mode,
            )
        return resp
