"""Centralized secret sanitization for traces, caches, HTTP metadata, and reports (R14)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_EXACT: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "apikey",
        "auth",
        "neo4j_auth",
        "password",
        "passwd",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "private_key",
        "credential",
        "credentials",
    }
)

_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_key",
    "_password",
    "_passwd",
    "_token",
    "_secret",
    "_auth",
    "-key",
    "-password",
    "-token",
    "-secret",
)

_ENV_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(key|password|passwd|token|secret|auth)$"),
)

_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Bearer tokens
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/]+=*"), f"Bearer {REDACTED}"),
    # OpenAI / Anthropic / OpenRouter / HuggingFace style tokens
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"), REDACTED),
    (re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"), REDACTED),
    # Basic/bolt/http/postgres/neo4j credentials in URIs: scheme://user:pass@host
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^/\s:@]+:)([^/\s@]+)(@)"),
        rf"\1{REDACTED}\3",
    ),
    # Inline key=value or NEO4J_AUTH=user/pass fragments in tracebacks/logs
    (
        re.compile(r"(?i)(NEO4J_AUTH\s*[=:]\s*[^/\s\"']+/)\S+"),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(
            r"(?i)\b(api_key|password|passwd|secret|access_token|auth_token)\s*([=:])\s*['\"]?([^\s,'\"}\]]+)['\"]?"
        ),
        rf"\1\2{REDACTED}",
    ),
)


_NON_SENSITIVE_SCHEMA_KEYS: frozenset[str] = frozenset({"group_key"})


def is_sensitive_key(key: str) -> bool:
    """Return True if a dictionary key or HTTP header name denotes a credential."""
    normalized = key.strip().lower()
    if normalized in _NON_SENSITIVE_SCHEMA_KEYS:
        return False
    if normalized in _SENSITIVE_KEY_EXACT:
        return True
    return normalized.endswith(_SENSITIVE_KEY_SUFFIXES)


def collect_env_secrets(
    env: Mapping[str, str] | None = None,
    *,
    min_length: int = 6,
) -> tuple[str, ...]:
    """Collect non-trivial secret values from environment variables for exact-match redaction."""
    source = os.environ if env is None else env
    secrets: set[str] = set()
    for key, val in source.items():
        if not val:
            continue
        if is_sensitive_key(key) or any(p.search(key) for p in _ENV_SECRET_PATTERNS):
            cleaned = val.strip()
            if len(cleaned) >= min_length:
                secrets.add(cleaned)
            # Also split NEO4J_AUTH=user/password so the raw password alone is redacted.
            if "/" in cleaned and key.upper() == "NEO4J_AUTH":
                _, pwd = cleaned.split("/", 1)
                if len(pwd) >= min_length:
                    secrets.add(pwd)
    # Sort longest first so partial substrings never leave fragments behind.
    return tuple(sorted(secrets, key=len, reverse=True))


def sanitize_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> str:
    """Redact credentials, API tokens, URI passwords, and env secrets from a string."""
    result = text
    all_secrets = set(collect_env_secrets(env))
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            all_secrets.add(secret)
    for secret in sorted(all_secrets, key=len, reverse=True):
        if secret in result:
            result = result.replace(secret, REDACTED)
    for pattern, replacement in _VALUE_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def sanitize_value(
    value: Any,
    *,
    extra_secrets: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> Any:
    """Recursively sanitize nested dicts, lists, tuples, and strings prior to persistence."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return sanitize_text(value, extra_secrets=extra_secrets, env=env)
    if isinstance(value, Mapping):
        sanitized_dict: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if is_sensitive_key(key_str):
                sanitized_dict[key_str] = REDACTED
            else:
                sanitized_dict[key_str] = sanitize_value(
                    v, extra_secrets=extra_secrets, env=env
                )
        return sanitized_dict
    if isinstance(value, tuple):
        return tuple(
            sanitize_value(item, extra_secrets=extra_secrets, env=env) for item in value
        )
    if isinstance(value, list):
        return [
            sanitize_value(item, extra_secrets=extra_secrets, env=env) for item in value
        ]
    return sanitize_text(str(value), extra_secrets=extra_secrets, env=env)


def sanitize_object(
    obj: Any,
    *,
    extra_secrets: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> Any:
    """Alias for `sanitize_value`: recursively sanitize nested objects prior to persistence."""
    return sanitize_value(obj, extra_secrets=extra_secrets, env=env)
