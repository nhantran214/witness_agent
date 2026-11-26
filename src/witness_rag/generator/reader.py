"""Frozen decoupled downstream AnswerGenerator for context-variant evaluation (R13, R15, U7).

Guarantees:
- Strictly decoupled from retrieval: NEVER issues DB queries or feeds back into retrieval.
- Wraps all serialized graph context safely via `wrap_untrusted_graph_data` so embedded
  `</untrusted_graph_data>` tags cannot break out of the data fence.
- Enforces deterministic head-tail truncation strictly to
  `context_tokens <= max_model_len - reserve_output_tokens` (default `reserve_output_tokens=1024`)
  with a concurrency=1 lock for local vLLM stability.
- Preserves `aggregate_results` identically across all variants (`minimal_witness`,
  `coarse_witness`, `pcst`, `full_trace`) for CypherBench R15 fairness.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.contracts.clauses import DomainId, OutputMode, QueryRequest
from witness_rag.contracts.trace import RetrievalTrace
from witness_rag.contracts.witness import (
    AbsenceCertificate,
    AggregateResult,
    CompletionStatus,
    RankedCandidate,
    WitnessArtifact,
    WitnessEdge,
    WitnessNode,
    WitnessSubgraph,
)
from witness_rag.llm.adapter import LLMAdapter
from witness_rag.llm.prompts import UNTRUSTED_DATA_SECURITY_INSTRUCTION
from witness_rag.operators.observation import (
    UNTRUSTED_CLOSE_TAG,
    UNTRUSTED_OPEN_TAG,
    _get_tiktoken_encoding,
    count_tokens,
    wrap_untrusted_graph_data,
)
from witness_rag.voting.consensus import ERROR_TIER_STATUSES

ContextVariant = Literal["minimal_witness", "coarse_witness", "pcst", "full_trace"]

_HEAD_TAIL_MARKER = "\n...[HEAD_TAIL_TRUNCATED]...\n"


class ReaderContextError(ValueError):
    """Raised when downstream reader context is empty, mismatched, or violates token invariants."""


class FullTraceContext(BaseModel):
    """Serialized context bundle for full-trace, PCST, coarse, or minimal witness comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: ContextVariant | None = None
    db_snapshot_id: str = ""
    nodes: tuple[WitnessNode, ...] = Field(default=())
    edges: tuple[WitnessEdge, ...] = Field(default=())
    ranked_candidates: tuple[RankedCandidate, ...] = Field(default=())
    aggregate_results: AggregateResult | None = None
    absence_certificates: tuple[AbsenceCertificate, ...] = Field(default=())
    raw_context_text: str = ""
    step_summaries: tuple[str, ...] = Field(default=())
    empty_verified: bool = False

    def is_empty(self) -> bool:
        """Return True when this context carries no structured or textual evidence at all."""
        if self.empty_verified:
            return False
        if self.aggregate_results is not None:
            return False
        return (
            not self.nodes
            and not self.edges
            and not self.ranked_candidates
            and not self.absence_certificates
            and not self.raw_context_text.strip()
            and not self.step_summaries
        )

    @classmethod
    def from_retrieval_trace(
        cls,
        trace: RetrievalTrace,
        *,
        variant: ContextVariant = "full_trace",
        subgraph_override: WitnessSubgraph | None = None,
    ) -> FullTraceContext:
        """Build a FullTraceContext from a RetrievalTrace with identical aggregate_results (R15)."""
        artifact = trace.final_artifact
        agg_res = artifact.clause_proofs.aggregate_results if artifact is not None else None
        abs_certs = (
            artifact.clause_proofs.absence_certificates
            if artifact is not None
            else trace.provenance_dag.absence_certificates
        )
        ranked = artifact.ranked_candidates if artifact is not None else ()
        empty_ver = trace.completion_status == CompletionStatus.EMPTY_VERIFIED

        if subgraph_override is not None:
            nodes = subgraph_override.nodes
            edges = subgraph_override.edges
        elif variant == "full_trace":
            if trace.phase1_regime_a is not None:
                nodes = trace.phase1_regime_a.captured_nodes
                edges = trace.phase1_regime_a.captured_edges
            elif trace.phase1_regime_b is not None:
                nodes = trace.phase1_regime_b.pool_nodes
                edges = trace.phase1_regime_b.pool_edges
            elif artifact is not None:
                nodes = artifact.witness_subgraph.nodes
                edges = artifact.witness_subgraph.edges
            else:
                nodes = ()
                edges = ()
        elif artifact is not None:
            nodes = artifact.witness_subgraph.nodes
            edges = artifact.witness_subgraph.edges
        else:
            nodes = ()
            edges = ()

        step_summaries = (
            tuple(
                f"step {s.step_index} {s.operator.value}: {s.observation_summary}"
                for s in trace.steps
                if s.observation_summary
            )
            if variant == "full_trace"
            else ()
        )

        return cls(
            variant=variant,
            db_snapshot_id=trace.db_snapshot_id,
            nodes=nodes,
            edges=edges,
            ranked_candidates=ranked,
            aggregate_results=agg_res,
            absence_certificates=abs_certs,
            step_summaries=step_summaries,
            empty_verified=empty_ver,
        )


class AnswerOutput(BaseModel):
    """Immutable downstream answer emitted by the frozen AnswerGenerator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str = Field(min_length=1)
    variant: ContextVariant
    answer_text: str
    extracted_answer_ids: tuple[DomainId, ...] = Field(default=())
    extracted_rows: tuple[dict[str, Any], ...] = Field(default=())
    context_tokens: int = Field(ge=0)
    was_truncated: bool = False
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    model_id: str = Field(min_length=1)


def head_tail_truncate_to_token_budget(
    text: str,
    max_tokens: int,
    *,
    head_ratio: float = 0.65,
) -> tuple[str, bool]:
    """Deterministically head-tail truncate `text` so `count_tokens(out) <= max_tokens`."""
    if max_tokens <= 0:
        raise ReaderContextError(
            f"Impossible token budget for head-tail truncation: max_tokens={max_tokens}"
        )
    if count_tokens(text) <= max_tokens:
        return text, False

    marker_tokens = count_tokens(_HEAD_TAIL_MARKER)
    if max_tokens <= marker_tokens + 2:
        # Extreme tiny-budget fallback: clip prefix only.
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_tokens(text[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo], True

    avail = max_tokens - marker_tokens
    head_budget = max(1, int(avail * head_ratio))
    tail_budget = max(1, avail - head_budget)

    enc = _get_tiktoken_encoding()
    if enc is not None:
        toks = enc.encode(text, disallowed_special=())
        head_len = min(head_budget, len(toks))
        tail_len = min(tail_budget, max(0, len(toks) - head_len))
        candidate = (
            enc.decode(toks[:head_len])
            + _HEAD_TAIL_MARKER
            + (enc.decode(toks[-tail_len:]) if tail_len > 0 else "")
        )
        while count_tokens(candidate) > max_tokens and (head_len > 1 or tail_len > 0):
            if tail_len > 1:
                tail_len -= max(1, tail_len // 10)
            elif head_len > 1:
                head_len -= max(1, head_len // 10)
            else:
                tail_len = 0
                head_len = max(0, head_len - 1)
            candidate = (
                enc.decode(toks[:head_len])
                + _HEAD_TAIL_MARKER
                + (enc.decode(toks[-tail_len:]) if tail_len > 0 else "")
            )
        return candidate, True

    # Deterministic fallback when tiktoken encoding is unavailable offline.
    total_chars = len(text)
    ratio_scale = max(0.05, min(0.95, avail / float(max(1, count_tokens(text)))))
    est_chars = max(2, int(total_chars * ratio_scale))
    h_chars = max(1, int(est_chars * head_ratio))
    t_chars = max(1, est_chars - h_chars)
    candidate = text[:h_chars] + _HEAD_TAIL_MARKER + text[-t_chars:]
    while count_tokens(candidate) > max_tokens and (h_chars > 1 or t_chars > 0):
        if t_chars > 1:
            t_chars = max(0, t_chars - max(1, t_chars // 8))
        elif h_chars > 1:
            h_chars = max(0, h_chars - max(1, h_chars // 8))
        else:
            break
        candidate = (
            text[:h_chars] + _HEAD_TAIL_MARKER + (text[-t_chars:] if t_chars > 0 else "")
        )
    return candidate, True


def _serialize_aggregate_results(agg: AggregateResult) -> str:
    """Serialize AggregateResult identically across every context variant (CypherBench R15)."""
    payload: dict[str, Any] = {
        "columns": list(agg.columns),
        "rows": [dict(r) for r in agg.rows],
    }
    if agg.group_witnesses:
        payload["group_witnesses"] = [
            {
                "clause_id": gw.clause_id,
                "group_key": gw.group_key,
                "agg_fn": gw.agg_fn,
                "agg_value": gw.agg_value,
                "exact_cardinality": gw.exact_cardinality,
                "truncated": gw.truncated,
            }
            for gw in agg.group_witnesses
        ]
    if agg.optimality_certificates:
        payload["optimality_certificates"] = [
            {
                "clause_id": oc.clause_id,
                "sort_by": oc.sort_by,
                "sort_dir": oc.sort_dir,
                "winner_value": oc.winner_value,
                "runner_up_value": oc.runner_up_value,
                "total_compared": oc.total_compared,
            }
            for oc in agg.optimality_certificates
        ]
    return "[AGGREGATE_RESULTS]\n" + json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str
    )


def _serialize_nodes_edges(
    nodes: tuple[WitnessNode, ...],
    edges: tuple[WitnessEdge, ...],
) -> list[str]:
    lines: list[str] = []
    if nodes:
        lines.append(f"[WITNESS_NODES count={len(nodes)}]")
        for n in nodes:
            props_json = json.dumps(
                n.projected_props, ensure_ascii=False, sort_keys=True, default=str
            )
            lines.append(
                f"node domain_id={n.domain_id} element_id={n.element_id} "
                f"labels={list(n.labels)} props={props_json}"
            )
    if edges:
        lines.append(f"[WITNESS_EDGES count={len(edges)}]")
        for e in edges:
            props_json = (
                json.dumps(e.projected_props, ensure_ascii=False, sort_keys=True, default=str)
                if e.projected_props
                else "{}"
            )
            lines.append(
                f"edge id={e.edge_id} ({e.src})-[:{e.rel_type}]->({e.tgt}) props={props_json}"
            )
    return lines


def _serialize_ranked_candidates(cands: tuple[RankedCandidate, ...]) -> list[str]:
    if not cands:
        return []
    lines: list[str] = [f"[RANKED_CANDIDATES count={len(cands)}]"]
    for c in cands:
        lines.append(
            f"rank={c.rank} domain_id={c.domain_id} element_id={c.element_id} "
            f"score={c.score:.4f} witness_nodes={len(c.witness_slice.nodes)} "
            f"witness_edges={len(c.witness_slice.edges)}"
        )
    return lines


def _serialize_absence_certs(certs: tuple[AbsenceCertificate, ...]) -> list[str]:
    if not certs:
        return []
    lines: list[str] = [f"[ABSENCE_CERTIFICATES count={len(certs)}]"]
    for cert in certs:
        lines.append(
            f"clause={cert.clause_id} subject={cert.subject_domain_id} "
            f"NOT_EXISTS rel={cert.forbidden_rel} dir={cert.direction} "
            f"target_label={cert.forbidden_target_label} verified={cert.verified_absent}"
        )
    return lines


def _build_reader_system_prompt(output_mode: OutputMode) -> str:
    return "\n".join(
        [
            "You are a frozen downstream answer reader for a Knowledge Graph QA benchmark.",
            "Answer the user question strictly and faithfully from the supplied graph context.",
            "Do not invent facts, rows, or entity IDs not supported by the context.",
            UNTRUSTED_DATA_SECURITY_INSTRUCTION,
            f"Output Mode: {output_mode.value}.",
            (
                "Respond as a JSON object with keys `answer_text` (string), "
                "`answer_ids` (list of domain IDs, if applicable), and "
                "`rows` (list of row objects, if applicable)."
            ),
        ]
    )


class AnswerGenerator:
    """Frozen decoupled downstream reader enforcing token caps and untrusted-data fencing."""

    def __init__(
        self,
        llm_adapter: LLMAdapter,
        *,
        max_model_len: int = 16384,
        reserve_output_tokens: int = 1024,
        temperature: float = 0.0,
        cache_mode: CacheMode = "read_write",
        db_snapshot_id: str = "",
    ) -> None:
        if reserve_output_tokens < 1:
            raise ReaderContextError(
                f"reserve_output_tokens must be >= 1, got {reserve_output_tokens}"
            )
        if max_model_len <= reserve_output_tokens:
            raise ReaderContextError(
                f"Impossible token budget: max_model_len={max_model_len} must be strictly "
                f"greater than reserve_output_tokens={reserve_output_tokens}."
            )
        self.llm_adapter = llm_adapter
        self.max_model_len = max_model_len
        self.reserve_output_tokens = reserve_output_tokens
        self.temperature = temperature
        self.cache_mode: CacheMode = cache_mode
        self.db_snapshot_id = db_snapshot_id
        # Concurrency=1 lock for safe downstream inference on local vLLM (R13/R15).
        self._lock = threading.Lock()

    @property
    def max_prompt_tokens(self) -> int:
        """Maximum allowed input prompt tokens (`max_model_len - reserve_output_tokens`)."""
        return self.max_model_len - self.reserve_output_tokens

    def _validate_and_serialize_context(
        self,
        request: QueryRequest,
        context: WitnessArtifact | FullTraceContext,
        variant: ContextVariant,
    ) -> tuple[
        str,
        AggregateResult | None,
        tuple[RankedCandidate, ...],
        str,
    ]:
        if isinstance(context, WitnessArtifact):
            if context.completion_status in ERROR_TIER_STATUSES:
                raise ReaderContextError(
                    f"Cannot generate answer from error-tier WitnessArtifact "
                    f"(status={context.completion_status.value})."
                )
            agg_res = context.clause_proofs.aggregate_results
            has_evidence = (
                context.completion_status == CompletionStatus.EMPTY_VERIFIED
                or agg_res is not None
                or bool(context.witness_subgraph.nodes)
                or bool(context.witness_subgraph.edges)
                or bool(context.ranked_candidates)
                or bool(context.clause_proofs.absence_certificates)
                or bool(context.clause_proofs.positive_bindings)
            )
            if not has_evidence:
                raise ReaderContextError(
                    "WitnessArtifact contains no subgraph, candidates, rows, or empty verification."
                )

            sections: list[str] = [f"[CONTEXT_VARIANT={variant}]"]
            if context.completion_status == CompletionStatus.EMPTY_VERIFIED:
                sections.append("[STATUS=EMPTY_VERIFIED] Verified empty result set.")
            # Always place aggregate_results at the head so head-tail truncation preserves parity.
            if agg_res is not None:
                sections.append(_serialize_aggregate_results(agg_res))
            sections.extend(_serialize_ranked_candidates(context.ranked_candidates))
            sections.extend(_serialize_absence_certs(context.clause_proofs.absence_certificates))
            sections.extend(
                _serialize_nodes_edges(
                    context.witness_subgraph.nodes,
                    context.witness_subgraph.edges,
                )
            )
            return (
                "\n".join(sections),
                agg_res,
                context.ranked_candidates,
                context.db_snapshot_id,
            )

        if isinstance(context, FullTraceContext):
            if context.variant is not None and context.variant != variant:
                raise ReaderContextError(
                    f"Context variant mismatch: FullTraceContext.variant='{context.variant}' "
                    f"!= requested variant='{variant}'."
                )
            if context.is_empty():
                raise ReaderContextError(
                    f"FullTraceContext for variant='{variant}' is empty."
                )
            if (
                request.output_mode == OutputMode.EXACT_TABLE
                and not context.empty_verified
                and context.aggregate_results is None
                and not context.nodes
                and not context.raw_context_text.strip()
            ):
                raise ReaderContextError(
                    "EXACT_TABLE context lacks aggregate_results, nodes, and textual evidence."
                )

            sections = [f"[CONTEXT_VARIANT={variant}]"]
            if context.empty_verified:
                sections.append("[STATUS=EMPTY_VERIFIED] Verified empty result set.")
            # Identical head placement of aggregate_results across all variants (CypherBench R15).
            if context.aggregate_results is not None:
                sections.append(_serialize_aggregate_results(context.aggregate_results))
            sections.extend(_serialize_ranked_candidates(context.ranked_candidates))
            sections.extend(_serialize_absence_certs(context.absence_certificates))
            sections.extend(_serialize_nodes_edges(context.nodes, context.edges))
            if context.step_summaries:
                sections.append(f"[TRACE_STEPS count={len(context.step_summaries)}]")
                sections.extend(context.step_summaries)
            if context.raw_context_text.strip():
                sections.append("[RAW_CONTEXT]")
                sections.append(context.raw_context_text)
            return (
                "\n".join(sections),
                context.aggregate_results,
                context.ranked_candidates,
                context.db_snapshot_id,
            )

        raise ReaderContextError(
            f"Unsupported context type: {type(context).__name__}. "
            "Expected WitnessArtifact or FullTraceContext."
        )

    def _parse_llm_answer(
        self,
        raw_content: str,
        *,
        output_mode: OutputMode,
        agg_res: AggregateResult | None,
        ranked_candidates: tuple[RankedCandidate, ...],
    ) -> tuple[str, tuple[DomainId, ...], tuple[dict[str, Any], ...]]:
        text = raw_content.strip()
        fallback_ids = (
            tuple(c.domain_id for c in ranked_candidates)
            if output_mode == OutputMode.RANKED_ENTITIES
            else ()
        )
        fallback_rows = agg_res.rows if agg_res is not None else ()

        if not text:
            return "", fallback_ids, fallback_rows

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError, ValueError):
            return text, fallback_ids, fallback_rows

        if not isinstance(parsed, Mapping):
            return text, fallback_ids, fallback_rows

        answer_text = str(
            parsed.get("answer_text")
            if parsed.get("answer_text") is not None
            else parsed.get("answer", text)
        )

        extracted_ids: tuple[DomainId, ...] = fallback_ids
        raw_ids = parsed.get("answer_ids")
        if isinstance(raw_ids, list):
            clean_ids: list[DomainId] = []
            for item in raw_ids:
                if isinstance(item, int) and not isinstance(item, bool):
                    clean_ids.append(item)
                elif isinstance(item, str) and item.strip():
                    clean_ids.append(item.strip())
            if clean_ids:
                extracted_ids = tuple(clean_ids)

        extracted_rows: tuple[dict[str, Any], ...] = fallback_rows
        raw_rows = parsed.get("rows")
        if isinstance(raw_rows, list) and all(isinstance(r, Mapping) for r in raw_rows):
            extracted_rows = tuple(dict(r) for r in raw_rows)

        return answer_text, extracted_ids, extracted_rows

    def generate(
        self,
        request: QueryRequest,
        context: WitnessArtifact | FullTraceContext,
        *,
        variant: ContextVariant = "minimal_witness",
        seed: int = 0,
    ) -> AnswerOutput:
        """Generate a downstream answer bounded to `max_model_len - reserve_output_tokens`."""
        raw_serialized, agg_res, ranked_candidates, ctx_snapshot = (
            self._validate_and_serialize_context(request, context, variant)
        )

        system_prompt = _build_reader_system_prompt(request.output_mode)
        user_header = (
            f"Query ID: {request.query_id}\n"
            f"Question: {request.query}\n"
            f"Context Variant: {variant}\n"
            "Context:\n"
        )
        overhead_tokens = (
            count_tokens(system_prompt)
            + count_tokens(user_header)
            + count_tokens(UNTRUSTED_OPEN_TAG + UNTRUSTED_CLOSE_TAG)
            + 16
        )
        available_context_budget = self.max_prompt_tokens - overhead_tokens
        if available_context_budget <= 16:
            raise ReaderContextError(
                f"Impossible token cap: prompt overhead ({overhead_tokens} tokens) leaves "
                f"only {available_context_budget} tokens under budget "
                f"{self.max_prompt_tokens} (max_model_len={self.max_model_len}, "
                f"reserve_output_tokens={self.reserve_output_tokens})."
            )

        # Escape embedded tags BEFORE truncation so inner tags cannot break out of the fence,
        # then truncate inner text and apply outer `<untrusted_graph_data>` fence cleanly.
        escaped_inner = wrap_untrusted_graph_data(raw_serialized)[
            len(UNTRUSTED_OPEN_TAG) : -len(UNTRUSTED_CLOSE_TAG)
        ]
        truncated_inner, was_truncated = head_tail_truncate_to_token_budget(
            escaped_inner,
            available_context_budget,
        )
        fenced_context = f"{UNTRUSTED_OPEN_TAG}{truncated_inner}{UNTRUSTED_CLOSE_TAG}"
        ctx_tokens = count_tokens(fenced_context)
        if ctx_tokens > self.max_prompt_tokens:
            raise ReaderContextError(
                f"Serialized context ({ctx_tokens} tokens) exceeded max_prompt_tokens "
                f"({self.max_prompt_tokens})."
            )

        messages = (
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_header + fenced_context},
        )

        t0 = time.perf_counter()
        with self._lock:
            resp = self.llm_adapter.generate(
                messages,
                temperature=self.temperature,
                max_tokens=self.reserve_output_tokens,
                seed=seed,
                db_snapshot_id=ctx_snapshot or self.db_snapshot_id,
                cache_mode=self.cache_mode,
                prompt_prefix_hash=f"answer_reader:{variant}:{request.output_mode.value}",
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        answer_text, answer_ids, extracted_rows = self._parse_llm_answer(
            resp.content,
            output_mode=request.output_mode,
            agg_res=agg_res,
            ranked_candidates=ranked_candidates,
        )

        return AnswerOutput(
            query_id=request.query_id,
            variant=variant,
            answer_text=answer_text,
            extracted_answer_ids=answer_ids,
            extracted_rows=extracted_rows,
            context_tokens=ctx_tokens,
            was_truncated=was_truncated,
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            latency_ms=max(elapsed_ms, resp.usage.llm_latency_ms),
            model_id=resp.model_id,
        )
