"""Dual-tier LLM Adapter (Commercial API + Local vLLM), SQLite Cache & Tier-2 WitnessRank."""

from __future__ import annotations

import ast
import contextlib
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


_RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_COMMERCIAL_RETRY_ATTEMPTS = 8  # backoff 2, 4, ... 60 s: about 4 minutes before giving up


def _retry_delay(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retry `attempt + 1`: Retry-After if sane, else exponential."""
    try:
        after = float(resp.headers.get("retry-after", ""))
    except ValueError:
        after = -1.0
    return after if 0.0 <= after <= 120.0 else float(min(60, 2**attempt))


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
    # Chat templates that accept one tool call per assistant message (Llama 3.1): agents
    # execute only the first call, so requests keep only that one. Off for other models, whose
    # prompts stay byte-identical.
    single_tool_call_per_message: bool = False
    # Models that pass list/object/null arguments as strings (Llama 3.1: `"ids": "['a']"`,
    # `"ref": "None"`): such strings are decoded where the tool's JSON schema expects a list,
    # object or null. The cache keeps the raw reply. Off for other models.
    coerce_stringified_tool_args: bool = False
    # Prompt tokens kept free for the chat template around messages and tool schemas, which
    # the budget counts as compact JSON. None = the default (512). Llama 3.1 renders tool
    # schemas indented, ~1.9K tokens more than compact JSON for the witness tools.
    prompt_template_margin: int | None = Field(default=None, ge=0)
    # Ablation only (backbone diagnostic, docs/backbone_diagnostic.md): `tool_choice` sent
    # whenever tools are offered and the caller names none. "required" forces a tool call; with
    # vLLM launched with `--tool-strict-level parameter` the arguments are also decoded under
    # the tools' JSON schemas, so malformed JSON and schema violations cannot be emitted.
    # Part of the cache key. None = model decides (default).
    default_tool_choice: Literal["required"] | None = None
    # OpenAI-style `reasoning_effort`, sent as-is. Gemini's OpenAI-compatible endpoint maps it
    # to the model's thinking level (thinking cannot be turned off on Gemini 3/4). Part of the
    # cache key. None = not sent (every earlier profile).
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    # Some OpenAI-compatible endpoints reject `seed` (Gemini: HTTP 400 "Unknown name seed").
    # The seed stays in the cache key either way.
    send_seed: bool = True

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
    # True when a ToolArgEarlyStop cut the reply: arguments after the cut were never generated.
    early_stopped: bool = False


class ToolArgEarlyStop(BaseModel):
    """Stop decoding a tool call once it starts an argument that nothing downstream reads.

    Latency only: the request (prompt, tools, sampling) is unchanged, so the model's output up
    to the cut point is the one it would have produced anyway. The call keeps every argument
    written before the first top-level key in `stop_keys`; the rest of the generation is
    aborted. Only for tools whose later arguments are known to be unused (see the orchestrator's
    `submit_early_stop`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_names: tuple[str, ...] = Field(min_length=1)
    stop_keys: tuple[str, ...] = Field(min_length=1)


_JSON_KEY_RE = re.compile(r'\s*"([^"\\]*)"\s*:')


def early_stop_cut(args_text: str, stop_keys: Sequence[str]) -> int | None:
    """Index of the top-level ',' that precedes the first `stop_keys` key, else None.

    `args_text` is a (possibly partial) JSON object. A key counts only once its closing quote
    and ':' have arrived; `args_text[:index] + "}"` is then a complete JSON object holding every
    earlier argument. The first key is never cut (nothing would be left).
    """
    depth = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(args_text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "," and depth == 1:
            match = _JSON_KEY_RE.match(args_text, i + 1)
            if match and match.group(1) in stop_keys:
                return i
    return None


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
    early_stop: ToolArgEarlyStop | None = None,
) -> CacheKey:
    """Build a canonical CacheKey isolating enabled_operators, rerank prompts, and trajectories.

    `early_stop` enters the key only when set, so keys without it are unchanged.
    """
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
    params: dict[str, Any] = {
        "tools": [dict(t) for t in (tools or ())],
        "tool_choice": tool_choice,
        "response_format": dict(response_format) if response_format is not None else None,
        "temperature": round(float(temperature), 6),
        "max_tokens": int(max_tokens),
        "guided_decoding_backend": guided_decoding_backend,
    }
    if early_stop is not None:
        params["early_stop"] = early_stop.model_dump(mode="json")
    params_hash = _hash_canonical(params)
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
        early_stop: ToolArgEarlyStop | None = None,
    ) -> LLMResponse: ...


def _extract_thinking_tokens(raw_usage: Mapping[str, Any]) -> int:
    if isinstance(raw_usage.get("thinking_tokens"), int):
        return max(0, int(raw_usage["thinking_tokens"]))
    details = raw_usage.get("completion_tokens_details")
    if isinstance(details, Mapping) and isinstance(details.get("reasoning_tokens"), int):
        return max(0, int(details["reasoning_tokens"]))
    return 0


def _schema_kinds(schema: Any, defs: Mapping[str, Any], depth: int = 0) -> set[str]:
    """JSON types a (pydantic-generated) schema accepts, following $ref / anyOf / oneOf."""
    if not isinstance(schema, Mapping) or depth > 8:
        return set()
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        return _schema_kinds(defs.get(ref.split("/")[-1]), defs, depth + 1)
    kinds: set[str] = set()
    t = schema.get("type")
    if isinstance(t, str):
        kinds.add(t)
    elif isinstance(t, list):
        kinds.update(str(x) for x in t)
    if "properties" in schema:
        kinds.add("object")
    if "items" in schema or "prefixItems" in schema:
        kinds.add("array")
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in schema.get(key) or ():
            kinds |= _schema_kinds(sub, defs, depth + 1)
    return kinds


def _decode_stringified(value: str, kinds: set[str]) -> Any:
    """`value` decoded to a list/dict/None that the schema accepts, else `value` unchanged."""
    text = value.strip()
    if "null" in kinds and text in ("None", "null"):
        return None
    if text[:1] not in ("[", "{") or text[-1:] not in ("]", "}"):
        return value
    decoded: Any = None
    try:
        decoded = json.loads(text)
    except ValueError:
        with contextlib.suppress(ValueError, SyntaxError, MemoryError, RecursionError):
            decoded = ast.literal_eval(text)
    if isinstance(decoded, list) and "array" in kinds:
        return decoded
    if isinstance(decoded, dict) and "object" in kinds:
        return decoded
    return value


def coerce_stringified_tool_args(
    tool_calls: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None
) -> tuple[dict[str, Any], ...]:
    """Decode string arguments where the called tool's schema expects a list, object or null."""
    schemas: dict[str, Mapping[str, Any]] = {}
    for t in tools or ():
        tfn = t.get("function") if isinstance(t, Mapping) else None
        if isinstance(tfn, Mapping) and isinstance(tfn.get("parameters"), Mapping):
            schemas[str(tfn.get("name"))] = tfn["parameters"]
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        call = dict(tc)
        fn = call.get("function")
        if not isinstance(fn, Mapping):
            out.append(call)
            continue
        params = schemas.get(str(fn.get("name")))
        raw = fn.get("arguments")
        args: Any = raw
        if isinstance(raw, str):
            try:
                args = json.loads(raw)
            except ValueError:
                args = None
        if params is not None and isinstance(args, dict):
            defs = params.get("$defs") or {}
            props = params.get("properties") or {}
            required = set(params.get("required") or ())
            changed = False
            for key, val in list(args.items()):
                if not (isinstance(val, str) and key in props):
                    continue
                kinds = _schema_kinds(props[key], defs)
                if (
                    val.strip() in ("None", "null")
                    and "null" not in kinds
                    and "string" not in kinds
                    and key not in required
                ):
                    del args[key]  # an optional argument "set" to None: use its default
                    changed = True
                    continue
                new = _decode_stringified(val, kinds)
                if new is not val:
                    args[key] = new
                    changed = True
            if changed:
                call["function"] = {**fn, "arguments": json.dumps(args, ensure_ascii=False)}
        out.append(call)
    return tuple(out)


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
        out_messages = [dict(m) for m in messages]
        if self.profile.single_tool_call_per_message:
            for m in out_messages:
                calls = m.get("tool_calls")
                if m.get("role") == "assistant" and isinstance(calls, list) and len(calls) > 1:
                    m["tool_calls"] = calls[:1]
        body: dict[str, Any] = {
            "model": self.profile.model_id,
            "messages": out_messages,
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
        if self.profile.reasoning_effort is not None:
            body["reasoning_effort"] = self.profile.reasoning_effort
        if not self.profile.send_seed:
            del body["seed"]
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
        early_stop: ToolArgEarlyStop | None = None,
    ) -> LLMResponse:
        eff_temp = self.profile.temperature if temperature is None else temperature
        eff_max_tokens = self.profile.max_tokens if max_tokens is None else max_tokens
        eff_cache_mode = cache_mode if cache_mode is not None else self.cache_mode
        if tools and tool_choice is None and self.profile.default_tool_choice is not None:
            tool_choice = self.profile.default_tool_choice
        # Early stop streams the reply, which only the local vLLM path implements.
        if not tools or self.profile.provider != "vllm":
            early_stop = None

        cache_key = build_llm_cache_key(
            model_id=self.profile.model_id,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            guided_decoding_backend=self._decoding_signature(),
            seed=seed,
            trajectory_idx=trajectory_idx,
            db_snapshot_id=db_snapshot_id,
            prompt_prefix_hash=prompt_prefix_hash,
            early_stop=early_stop,
        )

        if self.cache is not None:
            cached = self.cache.get(cache_key, mode=eff_cache_mode)
            if cached is not None:
                resp = LLMResponse.model_validate(cached.response)
                return self._coerce(
                    resp.model_copy(
                        update={
                            "usage": resp.usage.model_copy(
                                update={"cache_hit": True, "llm_latency_ms": 0.0}
                            )
                        }
                    ),
                    tools,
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
        if early_stop is not None:
            payload = self._post_streaming(endpoint, headers, body, early_stop)
        else:
            payload = self._post(endpoint, headers, body)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = payload.get("choices") or []
        first_choice = choices[0] if choices else {}
        message = first_choice.get("message") or {}
        content = str(message.get("content") or "")
        raw_tool_calls = message.get("tool_calls") or ()
        tool_calls = tuple(dict(tc) for tc in raw_tool_calls if isinstance(tc, Mapping))
        finish_reason = str(first_choice.get("finish_reason") or "stop")

        usage_obj = payload.get("usage")
        raw_usage: Mapping[str, Any] = usage_obj if isinstance(usage_obj, Mapping) else {}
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
            early_stopped=bool(payload.get("early_stopped")),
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

        return self._coerce(llm_resp, tools)

    def _post(
        self, endpoint: str, headers: Mapping[str, str], body: Mapping[str, Any]
    ) -> dict[str, Any]:
        # Commercial APIs answer rate limits and overload with 429/5xx; those are retried with
        # backoff (Retry-After when given). Local vLLM errors are bugs, so they fail at once.
        attempts = _COMMERCIAL_RETRY_ATTEMPTS if self.profile.tier == "commercial" else 1
        for attempt in range(1, attempts + 1):
            with self._semaphore:
                http_resp = self._client.post(endpoint, headers=dict(headers), json=dict(body))
            if http_resp.status_code in _RETRYABLE_STATUS and attempt < attempts:
                time.sleep(_retry_delay(http_resp, attempt))
                continue
            break
        if http_resp.is_error:
            # Keep the server's explanation (vLLM puts the reason for a 400 in the body).
            raise LLMHTTPError(
                f"{self.profile.profile_name}: HTTP {http_resp.status_code} from "
                f"{endpoint}: {sanitize_text(http_resp.text)[:2000]}"
            )
        payload = http_resp.json()
        return payload if isinstance(payload, dict) else {}

    def _post_streaming(
        self,
        endpoint: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any],
        early_stop: ToolArgEarlyStop,
    ) -> dict[str, Any]:
        """Stream the reply and abort it once an early-stop tool call starts a stop key.

        Returns a non-streaming-shaped payload. Arguments are re-serialized the way vLLM's
        non-streaming tool parser does (`json.dumps(..., ensure_ascii=False)`); a tool call
        whose arguments are not valid JSON is returned as text content, as that parser does.
        Leaving the `stream` context closes the connection, which makes vLLM abort the request.
        """
        stream_body = {
            **body,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        content_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        usage: Mapping[str, Any] = {}
        model = ""
        finish_reason: str | None = None
        cut: tuple[int, int] | None = None
        with self._semaphore, self._client.stream(
            "POST", endpoint, headers=dict(headers), json=stream_body
        ) as resp:
            if resp.is_error:
                resp.read()
                raise LLMHTTPError(
                    f"{self.profile.profile_name}: HTTP {resp.status_code} from "
                    f"{endpoint}: {sanitize_text(resp.text)[:2000]}"
                )
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                model = str(chunk.get("model") or model)
                if isinstance(chunk.get("usage"), Mapping):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or ():
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    for tc in delta.get("tool_calls") or ():
                        idx = int(tc.get("index") or 0)
                        slot = calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = str(fn["name"])
                        if fn.get("arguments"):
                            slot["args"] += str(fn["arguments"])
                        if slot["name"] in early_stop.tool_names and cut is None:
                            at = early_stop_cut(slot["args"], early_stop.stop_keys)
                            if at is not None:
                                cut = (idx, at)
                if cut is not None:
                    break

        content = "".join(content_parts)
        tool_calls: list[dict[str, Any]] = []
        for idx in sorted(calls):
            if cut is not None and idx > cut[0]:
                break
            slot = calls[idx]
            raw = slot["args"]
            if cut is not None and idx == cut[0]:
                raw = raw[: cut[1]] + "}"
            try:
                arguments = json.dumps(json.loads(raw), ensure_ascii=False)
            except ValueError:
                # vLLM's non-streaming parser returns the whole reply as text in this case.
                rebuilt = "".join(
                    "<tool_call>\n"
                    + json.dumps({"name": c["name"]}, ensure_ascii=False)[:-1]
                    + ', "arguments": '
                    + c["args"]
                    + "}\n</tool_call>"
                    for _, c in sorted(calls.items())
                )
                return {
                    "model": model,
                    "choices": [
                        {"message": {"content": content + rebuilt}, "finish_reason": "stop"}
                    ],
                    "usage": dict(usage),
                }
            tool_calls.append(
                {
                    "id": slot["id"] or f"chatcmpl-tool-{idx}",
                    "type": "function",
                    "function": {"name": slot["name"], "arguments": arguments},
                }
            )
        message: dict[str, Any] = {"content": content or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if cut is not None:
            finish_reason = "tool_calls"
        return {
            "model": model,
            "choices": [{"message": message, "finish_reason": finish_reason or "stop"}],
            "usage": dict(usage),
            "early_stopped": cut is not None,
        }

    def _decoding_signature(self) -> str | None:
        """Server-side decoding settings that change replies, for the cache key.

        The guided-decoding backend, plus vLLM's `--tool-strict-level` when the profile launches
        with one (absent = unchanged key, so earlier caches stay valid).
        """
        if self.profile.provider != "vllm":
            effort = self.profile.reasoning_effort
            return None if effort is None else f"reasoning_effort={effort}"
        sig = self.profile.guided_decoding_backend
        args = list(self.profile.vllm_launch_args)
        if "--tool-strict-level" in args[:-1]:
            level = args[args.index("--tool-strict-level") + 1]
            sig = f"{sig}|tool_strict_level={level}"
        return sig

    def _coerce(
        self, resp: LLMResponse, tools: Sequence[Mapping[str, Any]] | None
    ) -> LLMResponse:
        if not self.profile.coerce_stringified_tool_args or not resp.tool_calls:
            return resp
        return resp.model_copy(
            update={"tool_calls": coerce_stringified_tool_args(resp.tool_calls, tools)}
        )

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
                # Same answer format as the prompt asks for. Inviting element ids and
                # rationales here made some calls write long explanations: replay of 300 STaRK
                # val calls, mean latency 2.6 s -> 1.4 s, p90 8.3 s -> 2.1 s, same rankings.
                "content": (
                    "You are WitnessRank Tier-2. Return ONLY a JSON object "
                    '{"ranking": [candidate numbers, best first]}; no other keys, '
                    "no explanations."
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
                        if s_item not in valid_set:
                            # The prompt shows candidates only by number [1..M], so a model that
                            # follows the system message's key answers with numbers here.
                            s_item = self._candidate_key_to_eid(s_item, candidate_element_ids)
                        if s_item in valid_set and s_item not in ranked_ids:
                            ranked_ids.append(s_item)
                # Short keys: candidate numbers [1..M] in prompt order.
                raw_keys = parsed.get("ranking")
                if isinstance(raw_keys, list):
                    for item in raw_keys:
                        eid = self._candidate_key_to_eid(str(item), candidate_element_ids)
                        if eid and eid not in ranked_ids:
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

    @staticmethod
    def _candidate_key_to_eid(key: str, candidate_element_ids: tuple[str, ...]) -> str:
        """Candidate number '3' / '[3]' (1-based, prompt order) -> element id; '' if not one."""
        try:
            k = int(key.strip().strip("[]"))
        except ValueError:
            return ""
        return candidate_element_ids[k - 1] if 1 <= k <= len(candidate_element_ids) else ""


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
        early_stop: ToolArgEarlyStop | None = None,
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
            early_stop=early_stop,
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
