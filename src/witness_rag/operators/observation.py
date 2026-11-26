"""Progressive-disclosure ObservationBuilder and prompt-injection defense helpers (R4, R6, U4).

Shared security primitive:
- `wrap_untrusted_graph_data(text)` escapes any pre-existing `<untrusted_graph_data>` or
  `</untrusted_graph_data>` tags (case-insensitive) BEFORE wrapping with
  `<untrusted_graph_data>...</untrusted_graph_data>`. Reused by baselines in U7.
"""

from __future__ import annotations

import functools
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import tiktoken

from witness_rag.memory.workspace import StateDigest

UNTRUSTED_OPEN_TAG = "<untrusted_graph_data>"
UNTRUSTED_CLOSE_TAG = "</untrusted_graph_data>"

# Matches any pre-existing opening/closing untrusted_graph_data tag (case-insensitive,
# tolerant of whitespace or attributes) so injected text can never break out of the fence.
_UNTRUSTED_TAG_RE = re.compile(
    r"<\s*(/?)\s*untrusted_graph_data\b([^>]*)>",
    re.IGNORECASE,
)

_TOKEN_FALLBACK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def wrap_untrusted_graph_data(text: str) -> str:
    """Escape embedded `<untrusted_graph_data>` tags (case-insensitive) and wrap safely (U4, U7)."""
    escaped = _UNTRUSTED_TAG_RE.sub(
        lambda m: f"&lt;{m.group(0)[1:-1]}&gt;",
        text,
    )
    return f"{UNTRUSTED_OPEN_TAG}{escaped}{UNTRUSTED_CLOSE_TAG}"


def _is_high_dim_numeric_vector(value: Any, max_vec_len: int) -> bool:
    """Return True if value is a numeric list/tuple/ndarray of length > max_vec_len."""
    if isinstance(value, np.ndarray):
        return bool(np.issubdtype(value.dtype, np.number) and value.size > max_vec_len)
    if isinstance(value, list | tuple):
        if len(value) <= max_vec_len:
            return False
        return all(
            isinstance(x, int | float | np.number) and not isinstance(x, bool)
            for x in value
        )
    return False


def strip_high_dim_vectors(
    props: Mapping[str, Any],
    max_vec_len: int = 128,
) -> dict[str, Any]:
    """Strip numeric list/array properties longer than `max_vec_len` from node/edge properties."""
    cleaned: dict[str, Any] = {}
    for key, val in props.items():
        if _is_high_dim_numeric_vector(val, max_vec_len):
            continue
        if isinstance(val, Mapping):
            cleaned[str(key)] = strip_high_dim_vectors(val, max_vec_len=max_vec_len)
        elif isinstance(val, np.ndarray):
            cleaned[str(key)] = val.tolist()
        else:
            cleaned[str(key)] = val
    return cleaned


def _truncate_str(value: str, max_str_len: int) -> str:
    if max_str_len <= 0:
        return ""
    if len(value) <= max_str_len:
        return value
    if max_str_len <= 3:
        return value[:max_str_len]
    return value[: max_str_len - 3].rstrip() + "..."


def sanitize_node_properties(
    props: Mapping[str, Any],
    *,
    max_list_len: int = 128,
    max_str_len: int = 1000,
) -> dict[str, Any]:
    """Strip numeric embeddings (> max_list_len) and safely truncate giant strings/lists."""
    cleaned: dict[str, Any] = {}
    for key, val in props.items():
        if _is_high_dim_numeric_vector(val, max_list_len):
            continue
        k_str = str(key)
        if isinstance(val, Mapping):
            cleaned[k_str] = sanitize_node_properties(
                val,
                max_list_len=max_list_len,
                max_str_len=max_str_len,
            )
        elif isinstance(val, np.ndarray):
            cleaned[k_str] = val.tolist()
        elif isinstance(val, str):
            cleaned[k_str] = _truncate_str(val, max_str_len)
        elif isinstance(val, list | tuple):
            capped = list(val[:max_list_len])
            cleaned[k_str] = [
                _truncate_str(item, max_str_len) if isinstance(item, str) else item
                for item in capped
            ]
        else:
            cleaned[k_str] = val
    return cleaned


def extract_keyword_snippet(
    text: str,
    query_terms: Sequence[str],
    max_chars: int | None = None,
    *,
    window_chars: int = 320,
) -> str:
    """Extract a focused window around query terms for INSPECT_NODES within `window_chars`."""
    eff_max = max_chars if max_chars is not None else window_chars
    if not text:
        return ""
    if eff_max <= 0:
        return ""
    if len(text) <= eff_max:
        return text

    # Normalize query terms into individual lowercase tokens (longest first for specificity).
    terms: list[str] = []
    seen: set[str] = set()
    for raw in query_terms:
        cleaned = raw.strip().lower()
        if not cleaned:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            terms.append(cleaned)
        for tok in re.findall(r"[A-Za-z0-9_/-]{2,}", cleaned):
            if tok not in seen:
                seen.add(tok)
                terms.append(tok)

    lower = text.lower()
    hit_positions: list[int] = []
    for term in terms:
        start = 0
        while True:
            idx = lower.find(term, start)
            if idx == -1:
                break
            hit_positions.append(idx)
            start = idx + max(1, len(term))
            if len(hit_positions) >= 64:
                break

    if not hit_positions:
        if eff_max <= 3:
            return text[:eff_max]
        return text[: eff_max - 3].rstrip() + "..."

    hit_positions.sort()
    # Pick the window containing the maximum number of query-term hits (earliest tie-break).
    best_center = hit_positions[0]
    best_count = 0
    half = eff_max // 2
    for pos in hit_positions:
        win_lo = max(0, pos - half)
        win_hi = min(len(text), win_lo + eff_max)
        cnt = sum(1 for h in hit_positions if win_lo <= h < win_hi)
        if cnt > best_count:
            best_count = cnt
            best_center = pos

    lo = max(0, best_center - half)
    hi = lo + eff_max
    if hi > len(text):
        hi = len(text)
        lo = max(0, hi - eff_max)

    need_prefix = lo > 0
    need_suffix = hi < len(text)
    prefix = "..." if need_prefix else ""
    suffix = "..." if need_suffix else ""
    inner_budget = eff_max - len(prefix) - len(suffix)
    if inner_budget <= 0:
        return text[lo : lo + eff_max]

    slice_lo = lo
    slice_hi = min(len(text), slice_lo + inner_budget)
    snippet = text[slice_lo:slice_hi]
    return f"{prefix}{snippet}{suffix}"


@functools.lru_cache(maxsize=1)
def _get_tiktoken_encoding() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base with a deterministic offline fallback."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # Deterministic fallback if tiktoken encoding table is unavailable offline.
    word_tokens = len(_TOKEN_FALLBACK_RE.findall(text))
    char_est = math.ceil(len(text) / 3.5)
    return max(word_tokens, char_est)


def _close_dangling_untrusted_tag(text: str) -> str:
    """Close any unclosed `<untrusted_graph_data>` fence left open by truncation."""
    opens = text.count(UNTRUSTED_OPEN_TAG)
    closes = text.count(UNTRUSTED_CLOSE_TAG)
    if opens > closes:
        return text + (UNTRUSTED_CLOSE_TAG * (opens - closes))
    return text


def truncate_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    """Deterministically truncate `text` so `count_tokens(out) <= max_tokens`."""
    if max_tokens <= 0:
        return "", bool(text)
    if count_tokens(text) <= max_tokens:
        return text, False

    suffix = "\n...[TRUNCATED_TO_TOKEN_CAP]"
    suffix_tokens = count_tokens(suffix)
    if max_tokens <= suffix_tokens:
        # Very tiny budget edge case: binary search raw chars.
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_tokens(text[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo], True

    target_tokens = max_tokens - suffix_tokens
    enc = _get_tiktoken_encoding()
    if enc is not None:
        toks = enc.encode(text, disallowed_special=())
        clipped = enc.decode(toks[:target_tokens])
        out = _close_dangling_untrusted_tag(clipped) + suffix
        # Re-verify after re-tokenization / tag-closing boundary effects.
        while count_tokens(out) > max_tokens and len(clipped) > 0:
            clipped = clipped[: max(0, len(clipped) - 32)]
            out = _close_dangling_untrusted_tag(clipped) + suffix
        return out, True

    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = _close_dangling_untrusted_tag(text[:mid]) + suffix
        if count_tokens(candidate) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return _close_dangling_untrusted_tag(text[:lo]) + suffix, True


def _format_state_digest_lines(digest: StateDigest) -> list[str]:
    lines: list[str] = [
        "[STATE_DIGEST]",
        (
            f"step={digest.step_index} steps_remaining={digest.steps_remaining} "
            f"pinned_entities={digest.pinned_entity_count} nodes_touched={digest.nodes_touched}"
        ),
    ]
    if digest.pools:
        pool_strs: list[str] = []
        for p in digest.pools:
            trunc_tag = " truncated=True" if p.truncated else ""
            lbls = ",".join(p.labels_present[:3])
            preview_raw = ", ".join(p.top_preview[:3])
            preview_safe = wrap_untrusted_graph_data(preview_raw) if preview_raw else ""
            pool_strs.append(
                f"{p.handle}(size={p.size}/{p.total_matched}{trunc_tag} "
                f"labels=[{lbls}] top={preview_safe})"
            )
        lines.append("pools: " + "; ".join(pool_strs))
    else:
        lines.append("pools: none")

    if digest.tables:
        tbl_strs = [
            f"{t.handle}(rows={t.row_count} cols={list(t.columns[:5])})" for t in digest.tables
        ]
        lines.append("tables: " + "; ".join(tbl_strs))

    if digest.clause_statuses:
        c_str = ", ".join(
            f"{cid}:{status.value}" for cid, status in sorted(digest.clause_statuses.items())
        )
        lines.append(f"clauses: {c_str}")
    return lines


def _compact_state_digest_lines(digest: StateDigest) -> list[str]:
    """Minimal fallback StateDigest when extreme payload pressure requires tightening."""
    pool_brief = ", ".join(
        f"{p.handle}({p.size}/{p.total_matched}{'*' if p.truncated else ''})" for p in digest.pools
    )
    tbl_brief = ", ".join(f"{t.handle}({t.row_count}r)" for t in digest.tables)
    return [
        "[STATE_DIGEST]",
        (
            f"step={digest.step_index} rem={digest.steps_remaining} "
            f"pinned={digest.pinned_entity_count} touched={digest.nodes_touched} "
            f"pools=[{pool_brief}] tables=[{tbl_brief}]"
        ),
    ]


class ObservationBuilder:
    """Progressive-disclosure observation formatter enforcing strict token ceiling (<= 2000)."""

    def __init__(
        self,
        *,
        max_observation_tokens: int = 2000,
        max_tokens: int | None = None,
        max_preview_items: int = 15,
    ) -> None:
        cap = max_tokens if max_tokens is not None else max_observation_tokens
        if cap < 64:
            raise ValueError("max_observation_tokens must be >= 64")
        self.max_observation_tokens = cap
        self.max_tokens = cap
        self.max_preview_items = max_preview_items

    def build(
        self,
        *,
        operator: str,
        ok: bool,
        state_digest: StateDigest,
        output_handle: str | None = None,
        total_matched: int = 0,
        truncated: bool = False,
        observed_degree: int | None = None,
        hub_explosion_warning: bool = False,
        repeated_noop_warning: bool = False,
        memoized: bool = False,
        error_code: str | None = None,
        error_message: str | None = None,
        repair_suggestions: Sequence[str] = (),
        repair_hint: str | None = None,
        anchor_degree_diagnostics: Sequence[Mapping[str, Any]] = (),
        payload_lines: Sequence[str] = (),
        extra_notes: Sequence[str] = (),
    ) -> tuple[str, int]:
        """Render a progressive-disclosure observation strictly <= `self.max_tokens` tokens."""
        header_lines: list[str] = [
            f"[OPERATOR_RESULT] op={operator} ok={ok} handle={output_handle or 'none'}",
            (
                f"stats: total_matched={total_matched} truncated={truncated}"
                + (f" observed_degree={observed_degree}" if observed_degree is not None else "")
                + f" memoized={memoized}"
            ),
        ]

        warning_lines: list[str] = []
        if repeated_noop_warning:
            warning_lines.append(
                "WARNING[repeated_noop_warning=True]: Identical operator call returned memoized "
                "result without re-querying Neo4j. Choose a different operator or parameters."
            )
        if hub_explosion_warning:
            warning_lines.append(
                f"WARNING[hub_explosion_warning=True]: High-degree hub detected "
                f"(observed_degree={observed_degree}, truncated=True). "
                "Use PATTERN_INTERSECT from selective anchors or add target/edge filters."
            )
        if not ok:
            warning_lines.append(f"ERROR[{error_code or 'ERROR'}]: {error_message or 'Failed'}")
            if repair_suggestions:
                warning_lines.append("suggestions: " + ", ".join(repair_suggestions))
            if repair_hint:
                warning_lines.append(f"repair_hint: {repair_hint}")
        if anchor_degree_diagnostics:
            diag_parts = [
                json.dumps(dict(item), ensure_ascii=False, sort_keys=True)
                for item in anchor_degree_diagnostics
            ]
            warning_lines.append(
                "EMPTY_INTERSECTION_DIAGNOSTICS (per-anchor degrees): " + "; ".join(diag_parts)
            )
        for note in extra_notes:
            warning_lines.append(f"note: {note}")

        digest_lines = _format_state_digest_lines(state_digest)
        fixed_prefix = "\n".join(header_lines + warning_lines)
        fixed_suffix = "\n".join(digest_lines)

        fixed_tokens = count_tokens(fixed_prefix + "\n" + fixed_suffix)
        if fixed_tokens > self.max_tokens:
            # Switch to compact StateDigest if full digest plus warnings already exceed budget.
            fixed_suffix = "\n".join(_compact_state_digest_lines(state_digest))
            fixed_tokens = count_tokens(fixed_prefix + "\n" + fixed_suffix)

        remaining_budget = self.max_tokens - fixed_tokens - 16
        selected_payload: list[str] = []
        clipped_payload = False

        if payload_lines and remaining_budget > 0:
            used = 0
            for raw_line in payload_lines:
                line_tokens = count_tokens(raw_line) + 1
                if used + line_tokens <= remaining_budget:
                    selected_payload.append(raw_line)
                    used += line_tokens
                else:
                    # Try fitting a truncated version of this first/next item if room permits.
                    avail = remaining_budget - used
                    if avail >= 24 and not selected_payload:
                        clipped_line, _ = truncate_to_token_budget(raw_line, avail)
                        selected_payload.append(clipped_line)
                    clipped_payload = True
                    break

        sections: list[str] = [fixed_prefix]
        if selected_payload:
            sections.append("[DATA]")
            sections.extend(selected_payload)
            if clipped_payload:
                sections.append("...[ADDITIONAL_ITEMS_OMITTED_FOR_TOKEN_BUDGET]")
        sections.append(fixed_suffix)

        rendered = "\n".join(sections)
        tok_count = count_tokens(rendered)
        if tok_count > self.max_tokens:
            rendered, _ = truncate_to_token_budget(rendered, self.max_tokens)
            tok_count = count_tokens(rendered)
        return rendered, tok_count

    def build_from_result(
        self,
        record: ObservationRecordLike,
        state_digest: StateDigest,
    ) -> tuple[str, int]:
        """Serialize an OperatorExecutionResult-like object into a bounded LLM observation."""
        op_name = (
            record.operator.value if hasattr(record.operator, "value") else str(record.operator)
        )
        return self.build(
            operator=op_name,
            ok=record.ok,
            state_digest=state_digest,
            output_handle=record.output_handle,
            total_matched=record.total_matched,
            truncated=record.truncated,
            observed_degree=record.observed_degree,
            hub_explosion_warning=record.hub_explosion_warning,
            repeated_noop_warning=record.repeated_noop_warning,
            memoized=record.memoized,
            error_code=record.error_code,
            error_message=record.error_message,
            repair_suggestions=record.repair_suggestions,
            repair_hint=record.repair_hint,
            anchor_degree_diagnostics=record.anchor_degree_diagnostics,
            payload_lines=record.payload_lines,
            extra_notes=record.extra_notes,
        )


@runtime_checkable
class ObservationRecordLike(Protocol):
    """Structural protocol satisfied by OperatorExecutionResult for ObservationBuilder."""

    @property
    def operator(self) -> Any: ...

    @property
    def ok(self) -> bool: ...

    @property
    def output_handle(self) -> str | None: ...

    @property
    def total_matched(self) -> int: ...

    @property
    def truncated(self) -> bool: ...

    @property
    def observed_degree(self) -> int | None: ...

    @property
    def hub_explosion_warning(self) -> bool: ...

    @property
    def repeated_noop_warning(self) -> bool: ...

    @property
    def memoized(self) -> bool: ...

    @property
    def error_code(self) -> str | None: ...

    @property
    def error_message(self) -> str | None: ...

    @property
    def repair_suggestions(self) -> Sequence[str]: ...

    @property
    def repair_hint(self) -> str | None: ...

    @property
    def anchor_degree_diagnostics(self) -> Sequence[Mapping[str, Any]]: ...

    @property
    def payload_lines(self) -> Sequence[str]: ...

    @property
    def extra_notes(self) -> Sequence[str]: ...
