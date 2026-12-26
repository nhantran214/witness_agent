"""Run the witness agent over an evaluation query set, score it, and persist per-query results.

Shared by the 100q feasibility gate and Phase-A experiment sweeps so both measure the same
thing: tool-call parse health, OOMs, minimality audit, and task quality (STaRK / EX).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.baselines.common import BaselineRunResult
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.compiler.ast_compiler import AstCypherCompiler
from witness_rag.contracts.clauses import QueryRequest
from witness_rag.contracts.sanitizer import sanitize_object, sanitize_text
from witness_rag.contracts.witness import WitnessArtifact
from witness_rag.ingest.stark_loader import ReviewSidecarStore
from witness_rag.llm.adapter import LLMAdapter, ModelProfile
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import GraphQueryClient, OperatorExecutor
from witness_rag.runtime.query_sets import EvalQuery
from witness_rag.runtime.scoring import score_cypherbench_rows, score_stark_ranking
from witness_rag.vector.protocol import Embedder, VectorStore
from witness_rag.witness.verifier import ClauseVerifier

_OOM_MARKERS = ("out of memory", "cuda oom", "kv cache", "outofmemoryerror")
# A sweep stops after this many consecutive crashed queries (vLLM or Neo4j down), so a resumed
# run re-does them instead of recording thousands of zero scores.
MAX_CONSECUTIVE_ERRORS = 8
_WRITE_LOCK = threading.Lock()


class SweepAbortedError(RuntimeError):
    """Raised when the backend looks down (too many consecutive crashed queries)."""


def _check_streak(streak: int, outcome: QueryOutcome) -> int:
    if outcome.status not in ("RUNTIME_ERROR", "OOM_ERROR"):
        return 0
    streak += 1
    if streak >= MAX_CONSECUTIVE_ERRORS:
        raise SweepAbortedError(
            f"{streak} consecutive crashed queries ({outcome.method}, last: {outcome.error}); "
            "fix the backend and re-run with --resume"
        )
    return streak


# Tokens reserved for the chat template and the tool-calling preamble the server injects.
PROMPT_TEMPLATE_MARGIN = 512


def _load_hf_tokenizer(model_id: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def prompt_budget_for(
    profile: ModelProfile,
    *,
    tokenizer_loader: Callable[[str], Any] = _load_hf_tokenizer,
) -> tuple[int | None, Callable[[str], int] | None]:
    """(max_prompt_tokens, token_counter) for a served model with a fixed context window.

    Only local vLLM models are capped: API models have long windows and no HF tokenizer.
    """
    if profile.max_model_len is None or profile.tier != "local_vllm":
        return None, None
    tokenizer = tokenizer_loader(profile.model_id)

    def _count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    margin = (
        PROMPT_TEMPLATE_MARGIN
        if profile.prompt_template_margin is None
        else profile.prompt_template_margin
    )
    return profile.max_model_len - profile.max_tokens - margin, _count


@dataclass(frozen=True)
class GraphComponents:
    """Everything the agent needs from one served graph."""

    client: GraphQueryClient
    registry: SchemaSymbolRegistry
    compiler: AstCypherCompiler
    db_snapshot_id: str
    vector_store: VectorStore | None = None
    embedder: Embedder | None = None
    review_sidecar: ReviewSidecarStore | None = None


@dataclass
class QueryOutcome:
    """Per-query record (JSONL row) for paired statistics and failure analysis."""

    query_id: str
    split: str
    benchmark: str
    status: str
    scores: dict[str, float]
    method: str = "witness_agent"
    steps_used: int = 0
    llm_turns: int = 0
    valid_tool_turns: int = 0
    parse_failures: int = 0
    verifier_rejections: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    llm_latency_ms: float = 0.0
    db_latency_ms: float = 0.0
    wall_ms: float = 0.0
    cache_hits: int = 0
    audit_passed: bool | None = None
    witness_nodes: int = 0
    oom: bool = False
    error: str | None = None
    predicted_top: list[Any] = field(default_factory=list)

    def to_record(self) -> dict[str, Any]:
        return dict(sanitize_object(asdict(self)))


def _is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(m in text for m in _OOM_MARKERS)


def _failure_scores(query: EvalQuery) -> dict[str, float]:
    if query.benchmark == "stark":
        return score_stark_ranking([], query.gold_answer_ids or ("__none__",))
    return {"ex": 0.0}


def score_artifact(
    query: EvalQuery, artifact: WitnessArtifact
) -> tuple[dict[str, float], list[Any]]:
    """Score one artifact against its gold reference; returns (scores, short prediction)."""
    if query.benchmark == "stark":
        ranked = [c.domain_id for c in artifact.ranked_candidates]
        scores = score_stark_ranking(ranked, query.gold_answer_ids, query_id=query.query_id)
        return scores, ranked[:20]
    agg = artifact.clause_proofs.aggregate_results
    rows = list(agg.rows) if agg is not None else []
    assert query.gold_rows is not None and query.gold_cypher is not None
    return score_cypherbench_rows(rows, query.gold_rows, gold_cypher=query.gold_cypher), rows[:5]


def run_agent_on_queries(
    components: GraphComponents,
    queries: Sequence[EvalQuery],
    *,
    llm_adapter: LLMAdapter,
    budget: AgentBudgetConfig,
    split_name: str,
    seed: int,
    cache_mode: CacheMode = "read_write",
    max_verifier_rejections: int = 2,
    trajectory_idx: int = 0,
    outcomes_jsonl: Path | None = None,
    traces_jsonl: Path | None = None,
    token_counter: Callable[[str], int] | None = None,
    current_graph: str | None = None,
) -> list[QueryOutcome]:
    """Run the verifier-gated agent once per query; never aborts the whole set on one failure.

    `current_graph` (CypherBench graph name) keeps round-8 AST exemplars off this graph."""
    executor = OperatorExecutor(
        components.client,
        components.registry,
        compiler=components.compiler,
        vector_store=components.vector_store,
        embedder=components.embedder,
        review_sidecar=components.review_sidecar,
    )
    executor.distinct_by_node = budget.distinct_by_node
    executor.ast_repair_v2 = budget.ast_repair_v2
    executor.superlative_one = budget.superlative_one
    executor.ast_repair_v3 = budget.ast_repair_v3
    executor.ast_repair_v4 = budget.ast_repair_v4
    executor.ast_repair_v5 = budget.ast_repair_v5
    executor.ast_repair = budget.ast_repair
    components.registry.reciprocity_lock = budget.reciprocity_lock
    orchestrator = WitnessAgentOrchestrator(
        llm_adapter=llm_adapter,
        executor=executor,
        verifier=ClauseVerifier(
            components.registry, max_rejections=max_verifier_rejections,
            answer_shape_checks=budget.answer_shape_checks,
            shape_checks_v2=budget.shape_checks_v2,
        ),
        schema_registry=components.registry,
        db_snapshot_id=components.db_snapshot_id,
        budget=budget,
        cache_mode=cache_mode,
        token_counter=token_counter,
        current_graph=current_graph,
    )
    for path in (outcomes_jsonl, traces_jsonl):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    outcomes: list[QueryOutcome] = []
    streak = 0
    for query in queries:
        t0 = time.perf_counter()
        try:
            res = orchestrator.run(
                query.request, trajectory_idx=trajectory_idx, seed=seed
            )
        except Exception as exc:  # one bad query must not hide the rest of the sweep
            oom = _is_oom(exc)
            outcome = QueryOutcome(
                query_id=query.query_id,
                split=split_name,
                benchmark=query.benchmark,
                status="OOM_ERROR" if oom else "RUNTIME_ERROR",
                scores=_failure_scores(query),
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                oom=oom,
                error=sanitize_text(f"{type(exc).__name__}: {exc}")[:500],
            )
        else:
            scores, predicted = score_artifact(query, res.artifact)
            outcome = QueryOutcome(
                query_id=query.query_id,
                split=split_name,
                benchmark=query.benchmark,
                status=res.artifact.completion_status.value,
                scores=scores,
                steps_used=res.steps_used,
                llm_turns=res.llm_turns,
                valid_tool_turns=res.llm_turns - res.parse_failures,
                parse_failures=res.parse_failures,
                verifier_rejections=res.verifier_rejections,
                prompt_tokens=res.total_prompt_tokens,
                completion_tokens=res.total_completion_tokens,
                thinking_tokens=res.total_thinking_tokens,
                llm_latency_ms=res.total_llm_latency_ms,
                db_latency_ms=res.total_db_latency_ms,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                cache_hits=res.cache_hits,
                audit_passed=None if res.audit_report is None else res.audit_report.passed,
                witness_nodes=len(res.artifact.witness_subgraph.nodes),
                predicted_top=predicted,
            )
            if traces_jsonl is not None:
                line = res.trace.to_jsonl() + "\n"
                with _WRITE_LOCK, traces_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        outcomes.append(outcome)
        _append_jsonl(outcomes_jsonl, outcome)
        streak = _check_streak(streak, outcome)
    return outcomes


def _append_jsonl(path: Path | None, outcome: QueryOutcome) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(outcome.to_record(), sort_keys=True, default=str) + "\n"
    with _WRITE_LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def run_baseline_on_queries(
    method: str,
    run_fn: Callable[[QueryRequest], BaselineRunResult],
    queries: Sequence[EvalQuery],
    *,
    split_name: str,
    outcomes_jsonl: Path | None = None,
) -> list[QueryOutcome]:
    """Run a baseline (same graph components and LLM as the agent) and score it identically."""
    outcomes: list[QueryOutcome] = []
    streak = 0
    for query in queries:
        t0 = time.perf_counter()
        try:
            res = run_fn(query.request)
        except Exception as exc:
            oom = _is_oom(exc)
            outcome = QueryOutcome(
                query_id=query.query_id,
                split=split_name,
                benchmark=query.benchmark,
                status="OOM_ERROR" if oom else "RUNTIME_ERROR",
                scores=_failure_scores(query),
                method=method,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                oom=oom,
                error=sanitize_text(f"{type(exc).__name__}: {exc}")[:500],
            )
        else:
            if query.benchmark == "stark":
                predicted: list[Any] = list(res.ranked_candidates)
                scores = score_stark_ranking(
                    predicted, query.gold_answer_ids, query_id=query.query_id
                )
            else:
                assert query.gold_rows is not None and query.gold_cypher is not None
                predicted = list(res.exact_rows)
                scores = score_cypherbench_rows(
                    predicted, query.gold_rows, gold_cypher=query.gold_cypher
                )
            outcome = QueryOutcome(
                query_id=query.query_id,
                split=split_name,
                benchmark=query.benchmark,
                status=res.completion_status.value,
                scores=scores,
                method=method,
                steps_used=res.steps_used,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                thinking_tokens=res.thinking_tokens,
                llm_latency_ms=res.llm_latency_ms,
                db_latency_ms=res.db_latency_ms,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                predicted_top=predicted[:20],
            )
        outcomes.append(outcome)
        _append_jsonl(outcomes_jsonl, outcome)
        streak = _check_streak(streak, outcome)
    return outcomes
