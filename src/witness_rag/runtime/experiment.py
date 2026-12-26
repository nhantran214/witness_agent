"""Phase-A experiment: witness agent vs same-backbone baselines on dev/val slices.

Every method on a split shares the same served graph, vector index, LLM endpoint, step budget
and scoring, so differences are attributable to the retrieval method (R13 compute matching).
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.baselines.ark_agent import ARK_AGENTS, ArkAgentBaseline, ArkGraph
from witness_rag.baselines.ark_style_agent import ArkStyleAgentBaseline
from witness_rag.baselines.common import BaselineRunResult
from witness_rag.baselines.cypherbench_zeroshot import CypherBenchZeroShotBaseline
from witness_rag.baselines.freeform_cypher import FreeformCypherBaseline
from witness_rag.baselines.hybrid_rag import HybridRAGBaseline
from witness_rag.baselines.stark_llm_reranker import StarkLLMRerankerBaseline
from witness_rag.baselines.stark_protocol import StarkProtocolIndex, StarkProtocolRetriever
from witness_rag.cache.sqlite_cache import CacheMode, DeterministicSQLiteCache
from witness_rag.contracts.clauses import QueryRequest
from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.eval.stats import exact_mcnemar_test, paired_randomization_test
from witness_rag.llm.adapter import LLMAdapter, OpenAICompatibleLLMAdapter, load_models_config
from witness_rag.llm.hop_vars import HopVarMode
from witness_rag.runtime.live_graph import open_live_graph
from witness_rag.runtime.live_runner import (
    GraphComponents,
    QueryOutcome,
    prompt_budget_for,
    run_agent_on_queries,
    run_baseline_on_queries,
)
from witness_rag.runtime.query_sets import (
    EvalQuery,
    load_cypherbench_eval_queries,
    load_stark_eval_queries,
    read_query_id_file,
)
from witness_rag.runtime.vllm_server import VllmServer

MethodName = Literal[
    "witness_agent",
    "hybrid_rag",
    "bm25",
    "vss",
    "vss_llm_reranker",
    "freeform_cypher",
    "ark_style_agent",
    "ark_agent",
    "ark_agent_n1",
    "cypherbench_zeroshot",
]
ALL_METHODS: tuple[MethodName, ...] = (
    "witness_agent",
    "hybrid_rag",
    "bm25",
    "vss",
    "vss_llm_reranker",
    "freeform_cypher",
    "ark_style_agent",
    "ark_agent",
    "ark_agent_n1",
    "cypherbench_zeroshot",
)
REFERENCE_METHOD: MethodName = "witness_agent"
# Baselines that can produce the benchmark's output type (ranked ids vs exact table rows).
APPLICABLE_METHODS: dict[str, tuple[MethodName, ...]] = {
    "stark": (
        "witness_agent",
        "bm25",
        "vss",
        "hybrid_rag",
        "vss_llm_reranker",
        "ark_style_agent",
        "ark_agent",
        "ark_agent_n1",
        "freeform_cypher",
    ),
    "cypherbench": ("witness_agent", "cypherbench_zeroshot", "freeform_cypher"),
}
ERROR_STATUSES = frozenset({"RUNTIME_ERROR", "OOM_ERROR"})
BINARY_METRIC = {"stark": "hit@1", "cypherbench": "ex"}
CONTINUOUS_METRIC = {"stark": "mrr"}


class PhaseASplit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    benchmark: Literal["stark", "cypherbench"]
    dataset: str
    split: str
    graph_profile: str
    # None = every question of the split (full benchmark run).
    num_queries: int | None = Field(default=None, ge=1)
    qa_path: str
    artifacts_dir: str
    # File of query ids (one per line) never sampled, e.g. those used while tuning.
    exclude_query_ids_path: str | None = None
    # Restrict this split to some methods (default: every configured, applicable method).
    methods: tuple[MethodName, ...] | None = None
    # CypherBench: official schema JSON, needed by cypherbench_zeroshot.
    schema_json_path: str | None = None
    # STaRK: index built by scripts/build_stark_protocol_index.py. When set, bm25 / vss /
    # hybrid_rag and the reranker's first stage retrieve over the STaRK-paper documents.
    stark_protocol_index: str | None = None
    # STaRK: graph files of the ARK port (scripts/build_ark_graph.py); needs stark_protocol_index.
    ark_graph: str | None = None


class PhaseAConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_name: str
    model_profile: str = "qwen3_14b_awq"
    models_config_path: str = "configs/models.yaml"
    methods: tuple[MethodName, ...] = (
        "witness_agent",
        "hybrid_rag",
        "freeform_cypher",
        "ark_style_agent",
    )
    seed: int = 42
    n_trajectories: int = Field(default=1, ge=1, le=3)
    max_steps: int = Field(default=10, ge=1)
    max_verifier_rejections: int = Field(default=2, ge=0)
    max_plan_revisions: int = Field(default=2, ge=0)
    max_parse_retries: int = Field(default=2, ge=0)
    max_nodes_touched: int = Field(default=5000, ge=50)
    max_total_tokens: int = Field(default=160000, ge=1000)
    clause_planning: Literal["default", "llm"] = "llm"
    regime_a_compile_first: bool = True
    # Compile-first prompt lists question spans that are exact node names, with their labels.
    mention_grounding: bool = True
    # EXACT_TABLE answers keep only the columns the question asks for (one short LLM call).
    answer_shaping: bool = True
    # RANKED_ENTITIES: final candidates scored against the whole question (no LLM call).
    question_rank_scoring: bool = True
    # RANKED_ENTITIES: an empty answer degrades to a relaxed ranking (PARTIAL_RELAXED).
    relaxed_empty_ranking: bool = True
    # RANKED_ENTITIES: one LLM call reads the asked-for node type; a final pool of another type
    # is replaced by the trajectory's pools of that type or a typed search (PARTIAL_RELAXED).
    answer_type_guard: bool = True
    # Two-Tier WitnessRank: "llm_listwise" adds one listwise LLM rerank of the top candidates.
    witness_rerank_mode: Literal["deterministic", "llm_listwise"] = "llm_listwise"
    # Latency: the answer-type call runs concurrently with clause planning (same prompts).
    prefetch_answer_type: bool = True
    # Latency: an AGGREGATE_PROJECT table that would trip the 1-row spot-check shows its sample
    # row at once; submitting that table then counts as the acknowledgement (no extra turn).
    inline_spot_check: bool = True
    # Online query embedder device ("cpu" keeps the GPU for vLLM; "cuda" is ~5x faster).
    embedder_device: str = "cpu"
    # Latency group 2 (docs/latency_group2.md): several tool calls per reply, and batch
    # compaction of old observations once they exceed this many tokens (None = off).
    multi_tool_calls: bool = False
    compact_history_tokens: int | None = None
    # Latency group 4 (docs/latency_group4.md): repair unbalanced tool-call JSON, replay clean
    # tool calls in the history, hide SUBMIT_WITNESS's unused free-text fields.
    json_repair: bool = True
    # Round 11: `target_*` and `dst_*` field names are interchangeable in tool calls.
    endpoint_aliases: bool = True
    # Round 11: fill missing hop variables when the schema allows one reading (off|chain|schema).
    infer_hop_vars: HopVarMode = "off"
    clean_history: bool = True
    terse_submit: bool = True
    # Latency group 5 (docs/latency_group5.md): exact-name anchor searches before the first
    # agent turn (REGIME_B), no LLM call.
    pre_ground_anchors: bool = True
    # Quality step 1 (docs/quality_step1.md): RANKED_ENTITIES answers are completed with
    # answer-typed 1-hop neighbours of the pinned anchors and nodes the trajectory touched.
    anchor_completion: bool = True
    # Completion candidates kept per closure (docs/quality_step1.md; 25 = lossless for ranking).
    anchor_completion_max: int = 40
    anchor_completion_two_hop: bool = False
    anchor_completion_limit: int = 200
    # Candidates shown to the Tier-2 listwise reranker (llm_listwise mode only).
    tier2_top_m: int = 40
    tier2_max_prompt_tokens: int = 8192
    # Round 2 (docs/plans/2026-12-17-quality-latency-round2-plan.md); all off by default.
    closure_top_k: int = 40
    tier2_clause_evidence: bool = True
    question_search_k: int = 0
    tier2_focus_top: int = 0
    gazetteer_anchors: bool = False
    gazetteer_bound_only: bool = False
    auto_submit: bool = True
    stall_stop_after: int = 2
    close_after_rejection: bool = True
    drop_sort_key: bool = True
    answer_shape_checks: bool = True
    # Round 3 (docs/round3_analysis.md): L1 lean SUBMIT_WITNESS.
    lean_submit: bool = False
    # Round 3 L1b: Regime B SUBMIT_WITNESS stops decoding at its unused free-text fields.
    submit_early_stop: bool = False
    # Round 3 Q1: anchor type repair (pre-ground the other-typed named node).
    anchor_type_repair: bool = False
    auto_submit_b: bool = True
    distinct_by_node: bool = True
    ast_repair_v2: bool = True
    superlative_one: bool = True
    ast_repair_v3: bool = True
    ast_repair_v4: bool = True
    ast_repair_v5: bool = True
    answer_proof: bool = True
    ast_exemplars_k: int = Field(default=0, ge=0, le=5)
    ast_exemplars_dir: str = "artifacts/cb_exemplars"
    ast_exemplars_shape: bool = False
    ast_exemplars_min_shape_conf: float = Field(default=0.7, ge=0.0, le=1.0)
    # Round 9 (docs/round9_notes.md; user OK 23/12): STaRK trajectory exemplars on by default.
    # CypherBench splits always run with 0 (budget_for_benchmark; Regime A never uses them).
    traj_exemplars_k: int = Field(default=3, ge=0, le=5)
    traj_exemplars_dir: str = "artifacts/stark_exemplars"
    # Round 11 G1 (docs/round11_notes.md): graph-evidence re-sort of the first K ranked answers.
    # G1 and G2 on since 2026-12-24 (user OK; passed every gate on four LLMs, notes §5).
    graph_evidence_rerank: int = Field(default=5, ge=0, le=10)
    # G2: also promote one unranked node that has more question names than the first answer.
    graph_evidence_candidates: bool = True
    # Round 10 (docs/round10_notes.md §4-5): schema-grounded HARD/SOFT plan normalisation (P1, P2).
    # On since 2026-12-24 (user OK; val/train results in §6).
    plan_semantic_soft: bool = True
    plan_attr_schema_check: bool = True
    # Ablation switches (see AgentBudgetConfig); the defaults are the full system.
    # verifier_gate=False: the agent's first submission is the answer, whatever the verifier says.
    verifier_gate: bool = True
    # ast_repair=False: no deterministic rewrite of AGGREGATE_PROJECT (schema errors go back).
    ast_repair: bool = True
    disabled_operators: tuple[str, ...] = ()
    # What the Tier-2 ranking call reads per candidate: its witness, its node alone, or its node
    # next to the whole exploration trace.
    tier2_view: Literal["witness", "node", "trace"] = "witness"
    # reciprocity_lock=False: AUTO/BOTH on a two-way relation matches both stored directions.
    reciprocity_lock: bool = True
    # cypherbench_zeroshot runs its query with the limits of its paper (120 s, no plan rules).
    zeroshot_official_limits: bool = True
    shape_checks_v2: bool = False
    schema_path_hints: bool = False
    cache_mode: CacheMode = "read_write"
    cache_db_path: str = "artifacts/cache/phase_a.sqlite"
    run_dir: str = "artifacts/runs/phase_a"
    vllm_bin: str = ".venv-vllm/bin/vllm"
    # Queries run concurrently per method (each worker owns its agent/baseline objects).
    workers: int = Field(default=1, ge=1, le=8)
    # VSS + LLM reranker: number of VSS candidates scored by the LLM (STaRK paper: 20).
    reranker_top_k: int = Field(default=20, ge=1)
    splits: tuple[PhaseASplit, ...]


def load_phase_a_config(path: Path) -> PhaseAConfig:
    return PhaseAConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Aggregation and paired statistics (pure functions)
# ---------------------------------------------------------------------------


def summarize_outcomes(outcomes: Sequence[QueryOutcome]) -> dict[str, dict[str, dict[str, Any]]]:
    """Mean metrics, status counts and cost per (split, method)."""
    groups: dict[tuple[str, str], list[QueryOutcome]] = {}
    for o in outcomes:
        groups.setdefault((o.split, o.method), []).append(o)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for (split, method), items in sorted(groups.items()):
        n = len(items)
        metrics = sorted({m for o in items for m in o.scores})
        row: dict[str, Any] = {"n": n}
        for m in metrics:
            row[m] = round(sum(o.scores.get(m, 0.0) for o in items) / n, 4)
        row["status_counts"] = dict(sorted(Counter(o.status for o in items).items()))
        row["avg_prompt_tokens"] = round(sum(o.prompt_tokens for o in items) / n, 1)
        row["avg_completion_tokens"] = round(sum(o.completion_tokens for o in items) / n, 1)
        row["avg_wall_ms"] = round(sum(o.wall_ms for o in items) / n, 1)
        row["avg_steps"] = round(sum(o.steps_used for o in items) / n, 2)
        out.setdefault(split, {})[method] = row
    return out


def paired_comparisons(
    outcomes: Sequence[QueryOutcome],
    *,
    reference: str = REFERENCE_METHOD,
) -> list[dict[str, Any]]:
    """Reference vs each baseline on shared queries: exact McNemar + paired randomization."""
    by_key: dict[tuple[str, str], dict[str, QueryOutcome]] = {}
    benchmark_of: dict[str, str] = {}
    for o in outcomes:
        by_key.setdefault((o.split, o.method), {})[o.query_id] = o
        benchmark_of[o.split] = o.benchmark
    results: list[dict[str, Any]] = []
    for (split, method), items in sorted(by_key.items()):
        ref = by_key.get((split, reference))
        if method == reference or ref is None:
            continue
        shared = sorted(set(ref) & set(items))
        if not shared:
            continue
        bench = benchmark_of[split]
        bin_m = BINARY_METRIC[bench]
        entry: dict[str, Any] = {
            "split": split,
            "reference": reference,
            "baseline": method,
            "n_paired": len(shared),
            "binary_metric": bin_m,
            "mcnemar": exact_mcnemar_test(
                [ref[q].scores[bin_m] >= 1.0 for q in shared],
                [items[q].scores[bin_m] >= 1.0 for q in shared],
            ).model_dump(),
        }
        cont_m = CONTINUOUS_METRIC.get(bench)
        if cont_m is not None:
            rnd = paired_randomization_test(
                [ref[q].scores[cont_m] for q in shared],
                [items[q].scores[cont_m] for q in shared],
            ).model_dump()
            entry["randomization"] = {"metric": cont_m, **rnd}
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# Live orchestration
# ---------------------------------------------------------------------------


def budget_for_benchmark(budget: AgentBudgetConfig, benchmark: str) -> AgentBudgetConfig:
    """Switch off what was only validated on the other benchmark.

    STaRK trajectory exemplars run on STaRK only (a CypherBench split never loads the STaRK bank);
    ast_repair_v5 on CypherBench only.
    """
    off: dict[str, Any] = (
        {"ast_repair_v5": False} if benchmark == "stark" else {"traj_exemplars_k": 0}
    )
    return budget.model_copy(update=off)


def _load_queries(
    split: PhaseASplit, *, seed: int, limit: int | None, allow_test_eval: bool
) -> list[EvalQuery]:
    n = split.num_queries
    if limit:
        n = min(n, limit) if n else limit
    excluded = (
        read_query_id_file(Path(split.exclude_query_ids_path))
        if split.exclude_query_ids_path
        else frozenset()
    )
    if split.benchmark == "stark":
        return load_stark_eval_queries(
            Path(split.qa_path), split=split.split, num_queries=n, seed=seed,
            allow_test_eval=allow_test_eval, exclude_query_ids=excluded,
        )
    return load_cypherbench_eval_queries(
        Path(split.qa_path), graph=split.dataset, num_queries=n, seed=seed,
        allow_test_eval=allow_test_eval, exclude_query_ids=excluded,
    )


# Retrieval-only baselines: the channels fused by RRF (no LLM, no traversal).
RETRIEVAL_CHANNELS: dict[str, tuple[str, ...]] = {
    "hybrid_rag": ("bm25_identity", "bm25_context", "dense_identity", "dense_context"),
    "bm25": ("bm25_identity", "bm25_context"),
    "vss": ("dense_identity", "dense_context"),
}
RETRIEVAL_TOP_K = 100


_PROTOCOL_INDEXES: dict[str, StarkProtocolIndex] = {}
_PROTOCOL_LOCK = threading.Lock()


def _protocol_index(path: str) -> StarkProtocolIndex:
    """Load each STaRK-protocol index once per process (shared read-only by all workers)."""
    with _PROTOCOL_LOCK:
        if path not in _PROTOCOL_INDEXES:
            _PROTOCOL_INDEXES[path] = StarkProtocolIndex(Path(path))
        return _PROTOCOL_INDEXES[path]


_ARK_GRAPHS: dict[tuple[str, str], ArkGraph] = {}


def _ark_graph(graph_dir: str, index_dir: str) -> ArkGraph:
    index = _protocol_index(index_dir)
    with _PROTOCOL_LOCK:
        key = (graph_dir, index_dir)
        if key not in _ARK_GRAPHS:
            _ARK_GRAPHS[key] = ArkGraph(Path(graph_dir), index)
        return _ARK_GRAPHS[key]


def _retriever(
    method: str, comps: GraphComponents, split: PhaseASplit | None = None
) -> HybridRAGBaseline | StarkProtocolRetriever:
    if split is not None and split.stark_protocol_index:
        return StarkProtocolRetriever(
            index=_protocol_index(split.stark_protocol_index),
            method=method,  # type: ignore[arg-type]
            db_snapshot_id=comps.db_snapshot_id,
            embedder=comps.embedder,
            vector_store=comps.vector_store,
            top_k=RETRIEVAL_TOP_K,
        )
    return HybridRAGBaseline(
        client=comps.client,
        schema_registry=comps.registry,
        db_snapshot_id=comps.db_snapshot_id,
        vector_store=comps.vector_store,
        embedder=comps.embedder,
        compiler=comps.compiler,
        channels=RETRIEVAL_CHANNELS[method],
        # hybrid_rag keeps its historical depth so earlier runs stay comparable.
        top_k=25 if method == "hybrid_rag" else RETRIEVAL_TOP_K,
        baseline_name=method,
    )


def _baseline_runner(
    method: MethodName,
    comps: GraphComponents,
    adapter: LLMAdapter,
    cfg: PhaseAConfig,
    split: PhaseASplit | None = None,
    *,
    token_counter: Callable[[str], int] | None = None,
    max_prompt_tokens: int | None = None,
) -> Callable[[QueryRequest], BaselineRunResult]:
    if method in RETRIEVAL_CHANNELS:
        retriever = _retriever(method, comps, split)
        return lambda req: retriever.run(req)
    if method == "vss_llm_reranker":
        reranker = StarkLLMRerankerBaseline(
            vss=_retriever("vss", comps, split),
            llm_adapter=adapter,
            client=comps.client,
            compiler=comps.compiler,
            db_snapshot_id=comps.db_snapshot_id,
            top_k=cfg.reranker_top_k,
            cache_mode=cfg.cache_mode,
        )
        return lambda req: reranker.run(req, seed=cfg.seed)
    if method == "cypherbench_zeroshot":
        if split is None or not split.schema_json_path:
            raise ValueError("cypherbench_zeroshot needs `schema_json_path` on the split")
        zeroshot = CypherBenchZeroShotBaseline(
            llm_adapter=adapter,
            client=comps.client,
            db_snapshot_id=comps.db_snapshot_id,
            schema_json_path=Path(split.schema_json_path),
            cache_mode=cfg.cache_mode,
            official_limits=cfg.zeroshot_official_limits,
        )
        return lambda req: zeroshot.run(req, seed=cfg.seed)
    if method == "freeform_cypher":
        freeform = FreeformCypherBaseline(
            llm_adapter=adapter,
            client=comps.client,
            schema_registry=comps.registry,
            db_snapshot_id=comps.db_snapshot_id,
            max_steps=cfg.max_steps,
            cache_mode=cfg.cache_mode,
        )
        return lambda req: freeform.run(req, n_trajectories=cfg.n_trajectories, seed=cfg.seed)
    if method == "ark_style_agent":
        ark = ArkStyleAgentBaseline(
            llm_adapter=adapter,
            client=comps.client,
            schema_registry=comps.registry,
            db_snapshot_id=comps.db_snapshot_id,
            vector_store=comps.vector_store,
            embedder=comps.embedder,
            compiler=comps.compiler,
            max_steps=cfg.max_steps,
            cache_mode=cfg.cache_mode,
        )
        return lambda req: ark.run(req, n_trajectories=cfg.n_trajectories, seed=cfg.seed)
    if method in ("ark_agent", "ark_agent_n1"):
        if split is None or not split.stark_protocol_index or not split.ark_graph:
            raise ValueError(f"{method} needs `stark_protocol_index` and `ark_graph` on the split")
        ark_port = ArkAgentBaseline(
            adapter,
            _ark_graph(split.ark_graph, split.stark_protocol_index),
            db_snapshot_id=comps.db_snapshot_id,
            cache_mode=cfg.cache_mode,
            token_counter=token_counter,
            max_prompt_tokens=max_prompt_tokens,
            baseline_name=method,
        )
        n_agents = 1 if method == "ark_agent_n1" else ARK_AGENTS
        return lambda req: ark_port.run(req, n_agents=n_agents, seed=cfg.seed)
    raise ValueError(f"Not a baseline: {method}")


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class _Serialized:
    """Proxy running every method of a shared, not thread-safe object under one lock."""

    def __init__(self, target: Any, lock: threading.RLock) -> None:
        self._target = target
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def _locked(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return _locked


def _thread_safe(comps: GraphComponents) -> GraphComponents:
    """Shared vector index, embedder and sidecar behind one lock (Neo4j driver is safe)."""
    lock = threading.RLock()

    def wrap(obj: Any) -> Any:
        return None if obj is None else _Serialized(obj, lock)

    return replace(
        comps,
        vector_store=wrap(comps.vector_store),
        embedder=wrap(comps.embedder),
        review_sidecar=wrap(comps.review_sidecar),
    )


def _locked_counter(counter: Callable[[str], int] | None) -> Callable[[str], int] | None:
    if counter is None:
        return None
    lock = threading.Lock()

    def _count(text: str) -> int:
        with lock:
            return counter(text)

    return _count


def _chunks(items: Sequence[EvalQuery], n: int) -> list[list[EvalQuery]]:
    return [c for c in (list(items[i::n]) for i in range(n)) if c]


def _run_parallel(
    queries: Sequence[EvalQuery],
    workers: int,
    run_chunk: Callable[[list[EvalQuery]], list[QueryOutcome]],
) -> list[QueryOutcome]:
    if workers <= 1 or len(queries) <= 1:
        return run_chunk(list(queries))
    chunks = _chunks(queries, workers)
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(run_chunk, chunks))
    return [o for chunk in results for o in chunk]


def read_outcomes(path: Path) -> list[QueryOutcome]:
    if not path.exists():
        return []
    fields = set(QueryOutcome.__dataclass_fields__)
    out: list[QueryOutcome] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out.append(QueryOutcome(**{k: v for k, v in rec.items() if k in fields}))
    return out


def _prepare_outcomes(
    path: Path, *, resume: bool, rerun: Callable[[QueryOutcome], bool] = lambda o: True
) -> set[tuple[str, str, str]]:
    """Keys (split, method, query_id) already done. Crashed rows this run covers (`rerun`) are
    dropped and re-run; those of other splits or methods stay in the file, still not done."""
    if not resume:
        path.unlink(missing_ok=True)
        return set()
    kept = [o for o in read_outcomes(path) if o.status not in ERROR_STATUSES or not rerun(o)]
    if path.exists():
        path.write_text(
            "".join(
                json.dumps(o.to_record(), sort_keys=True, default=str) + "\n" for o in kept
            ),
            encoding="utf-8",
        )
    return {(o.split, o.method, o.query_id) for o in kept if o.status not in ERROR_STATUSES}


def run_phase_a(
    cfg: PhaseAConfig,
    *,
    start_vllm: bool = False,
    limit_per_split: int | None = None,
    allow_test_eval: bool = False,
    methods: Sequence[MethodName] | None = None,
    resume: bool = False,
    split_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run all configured methods on every split; write outcomes/traces/summary under run_dir.

    With `resume`, queries already in outcomes.jsonl are skipped (crashed ones are re-run),
    so a multi-day full-benchmark sweep can be stopped and continued.
    """
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    outcomes_path, traces_path = run_dir / "outcomes.jsonl", run_dir / "traces.jsonl"
    wanted = tuple(methods) if methods else cfg.methods
    splits = [s for s in cfg.splits if not split_names or s.name in split_names]
    covered = {s.name for s in splits}
    done = _prepare_outcomes(
        outcomes_path, resume=resume, rerun=lambda o: o.split in covered and o.method in wanted
    )
    if not resume:
        traces_path.unlink(missing_ok=True)

    profile = load_models_config(Path(cfg.models_config_path)).get_profile(cfg.model_profile)
    budget = AgentBudgetConfig(
        max_steps=cfg.max_steps,
        max_verifier_rejections=cfg.max_verifier_rejections,
        max_plan_revisions=cfg.max_plan_revisions,
        max_parse_retries=cfg.max_parse_retries,
        max_nodes_touched=cfg.max_nodes_touched,
        max_total_tokens=cfg.max_total_tokens,
        clause_planning=cfg.clause_planning,
        regime_a_compile_first=cfg.regime_a_compile_first,
        mention_grounding=cfg.mention_grounding,
        answer_shaping=cfg.answer_shaping,
        question_rank_scoring=cfg.question_rank_scoring,
        relaxed_empty_ranking=cfg.relaxed_empty_ranking,
        answer_type_guard=cfg.answer_type_guard,
        witness_rerank_mode=cfg.witness_rerank_mode,
        prefetch_answer_type=cfg.prefetch_answer_type,
        inline_spot_check=cfg.inline_spot_check,
        multi_tool_calls=cfg.multi_tool_calls,
        compact_history_tokens=cfg.compact_history_tokens,
        json_repair=cfg.json_repair,
        endpoint_aliases=cfg.endpoint_aliases,
        infer_hop_vars=cfg.infer_hop_vars,
        clean_history=cfg.clean_history,
        terse_submit=cfg.terse_submit,
        pre_ground_anchors=cfg.pre_ground_anchors,
        anchor_completion=cfg.anchor_completion,
        anchor_completion_max=cfg.anchor_completion_max,
        anchor_completion_two_hop=cfg.anchor_completion_two_hop,
        anchor_completion_limit=cfg.anchor_completion_limit,
        tier2_top_m=cfg.tier2_top_m,
        tier2_max_prompt_tokens=cfg.tier2_max_prompt_tokens,
        closure_top_k=cfg.closure_top_k,
        tier2_clause_evidence=cfg.tier2_clause_evidence,
        question_search_k=cfg.question_search_k,
        tier2_focus_top=cfg.tier2_focus_top,
        gazetteer_anchors=cfg.gazetteer_anchors,
        gazetteer_bound_only=cfg.gazetteer_bound_only,
        auto_submit=cfg.auto_submit,
        stall_stop_after=cfg.stall_stop_after,
        close_after_rejection=cfg.close_after_rejection,
        drop_sort_key=cfg.drop_sort_key,
        answer_shape_checks=cfg.answer_shape_checks,
        lean_submit=cfg.lean_submit,
        submit_early_stop=cfg.submit_early_stop,
        anchor_type_repair=cfg.anchor_type_repair,
        auto_submit_b=cfg.auto_submit_b,
        distinct_by_node=cfg.distinct_by_node,
        ast_repair_v2=cfg.ast_repair_v2,
        superlative_one=cfg.superlative_one,
        ast_repair_v3=cfg.ast_repair_v3,
        ast_repair_v4=cfg.ast_repair_v4,
        ast_repair_v5=cfg.ast_repair_v5,
        answer_proof=cfg.answer_proof,
        ast_exemplars_k=cfg.ast_exemplars_k,
        ast_exemplars_dir=cfg.ast_exemplars_dir,
        ast_exemplars_shape=cfg.ast_exemplars_shape,
        ast_exemplars_min_shape_conf=cfg.ast_exemplars_min_shape_conf,
        traj_exemplars_k=cfg.traj_exemplars_k,
        graph_evidence_rerank=cfg.graph_evidence_rerank,
        graph_evidence_candidates=cfg.graph_evidence_candidates,
        traj_exemplars_dir=cfg.traj_exemplars_dir,
        plan_semantic_soft=cfg.plan_semantic_soft,
        plan_attr_schema_check=cfg.plan_attr_schema_check,
        shape_checks_v2=cfg.shape_checks_v2,
        schema_path_hints=cfg.schema_path_hints,
        verifier_gate=cfg.verifier_gate,
        ast_repair=cfg.ast_repair,
        disabled_operators=cfg.disabled_operators,
        tier2_view=cfg.tier2_view,
        reciprocity_lock=cfg.reciprocity_lock,
    )
    max_prompt_tokens, token_counter = prompt_budget_for(profile)
    token_counter = _locked_counter(token_counter)
    budget = budget.model_copy(update={"max_prompt_tokens": max_prompt_tokens})
    with ExitStack() as stack:
        cache = DeterministicSQLiteCache(Path(cfg.cache_db_path))
        stack.callback(cache.close)
        if start_vllm:
            stack.enter_context(
                VllmServer(profile, vllm_bin=Path(cfg.vllm_bin), log_path=run_dir / "vllm.log")
            )
        adapter = OpenAICompatibleLLMAdapter(profile, cache=cache)
        stack.callback(adapter.close)

        for split in splits:
            queries = _load_queries(
                split, seed=cfg.seed, limit=limit_per_split, allow_test_eval=allow_test_eval
            )
            allowed = split.methods or cfg.methods
            split_methods = [
                m for m in APPLICABLE_METHODS[split.benchmark] if m in wanted and m in allowed
            ]
            todo = {
                m: [q for q in queries if (split.name, m, q.query_id) not in done]
                for m in split_methods
            }
            if not any(todo.values()):
                continue
            with open_live_graph(
                split.graph_profile, Path(split.artifacts_dir), allow_test_eval=allow_test_eval,
                embedder_device=cfg.embedder_device,
            ) as raw_comps:
                comps = _thread_safe(raw_comps) if cfg.workers > 1 else raw_comps
                for method in split_methods:
                    if not todo[method]:
                        continue
                    if method == "witness_agent":

                        def _agent_chunk(
                            chunk: list[EvalQuery],
                            comps: GraphComponents = comps,
                            split: PhaseASplit = split,
                        ) -> list[QueryOutcome]:
                            return run_agent_on_queries(
                                comps,
                                chunk,
                                llm_adapter=adapter,
                                budget=budget_for_benchmark(budget, split.benchmark),
                                split_name=split.name,
                                seed=cfg.seed,
                                cache_mode=cfg.cache_mode,
                                max_verifier_rejections=cfg.max_verifier_rejections,
                                outcomes_jsonl=outcomes_path,
                                traces_jsonl=traces_path,
                                token_counter=token_counter,
                                current_graph=split.graph_profile.removeprefix("cypherbench_"),
                            )

                        _run_parallel(todo[method], cfg.workers, _agent_chunk)
                    else:

                        def _baseline_chunk(
                            chunk: list[EvalQuery],
                            method: MethodName = method,
                            comps: GraphComponents = comps,
                            split: PhaseASplit = split,
                        ) -> list[QueryOutcome]:
                            return run_baseline_on_queries(
                                method,
                                _baseline_runner(
                                    method, comps, adapter, cfg, split,
                                    token_counter=token_counter,
                                    max_prompt_tokens=max_prompt_tokens,
                                ),
                                chunk,
                                split_name=split.name,
                                outcomes_jsonl=outcomes_path,
                            )

                        _run_parallel(todo[method], cfg.workers, _baseline_chunk)

    return write_summary(cfg, run_dir, limit_per_split=limit_per_split, model_id=profile.model_id)


def write_summary(
    cfg: PhaseAConfig,
    run_dir: Path,
    *,
    limit_per_split: int | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Summary over every outcome in run_dir/outcomes.jsonl (also after a resumed run)."""
    all_outcomes = read_outcomes(run_dir / "outcomes.jsonl")
    summary = {
        "experiment": cfg.experiment_name,
        "git_sha": _git_sha(),
        "model_id": model_id,
        "model_profile": cfg.model_profile,
        "seed": cfg.seed,
        "n_trajectories": cfg.n_trajectories,
        "max_steps": cfg.max_steps,
        "workers": cfg.workers,
        "clause_planning": cfg.clause_planning,
        "regime_a_compile_first": cfg.regime_a_compile_first,
        "mention_grounding": cfg.mention_grounding,
        "answer_shaping": cfg.answer_shaping,
        "question_rank_scoring": cfg.question_rank_scoring,
        "relaxed_empty_ranking": cfg.relaxed_empty_ranking,
        "answer_type_guard": cfg.answer_type_guard,
        "witness_rerank_mode": cfg.witness_rerank_mode,
        "prefetch_answer_type": cfg.prefetch_answer_type,
        "inline_spot_check": cfg.inline_spot_check,
        "embedder_device": cfg.embedder_device,
        "multi_tool_calls": cfg.multi_tool_calls,
        "compact_history_tokens": cfg.compact_history_tokens,
        "json_repair": cfg.json_repair,
        "endpoint_aliases": cfg.endpoint_aliases,
        "infer_hop_vars": cfg.infer_hop_vars,
        "clean_history": cfg.clean_history,
        "terse_submit": cfg.terse_submit,
        "pre_ground_anchors": cfg.pre_ground_anchors,
        "anchor_completion": cfg.anchor_completion,
        "anchor_completion_max": cfg.anchor_completion_max,
        "anchor_completion_two_hop": cfg.anchor_completion_two_hop,
        "anchor_completion_limit": cfg.anchor_completion_limit,
        "tier2_top_m": cfg.tier2_top_m,
        "tier2_max_prompt_tokens": cfg.tier2_max_prompt_tokens,
        "closure_top_k": cfg.closure_top_k,
        "tier2_clause_evidence": cfg.tier2_clause_evidence,
        "question_search_k": cfg.question_search_k,
        "tier2_focus_top": cfg.tier2_focus_top,
        "gazetteer_anchors": cfg.gazetteer_anchors,
        "gazetteer_bound_only": cfg.gazetteer_bound_only,
        "auto_submit": cfg.auto_submit,
        "stall_stop_after": cfg.stall_stop_after,
        "close_after_rejection": cfg.close_after_rejection,
        "drop_sort_key": cfg.drop_sort_key,
        "answer_shape_checks": cfg.answer_shape_checks,
        "lean_submit": cfg.lean_submit,
        "submit_early_stop": cfg.submit_early_stop,
        "anchor_type_repair": cfg.anchor_type_repair,
        "auto_submit_b": cfg.auto_submit_b,
        "distinct_by_node": cfg.distinct_by_node,
        "ast_repair_v2": cfg.ast_repair_v2,
        "superlative_one": cfg.superlative_one,
        "ast_repair_v3": cfg.ast_repair_v3,
        "ast_repair_v4": cfg.ast_repair_v4,
        "ast_repair_v5": cfg.ast_repair_v5,
        "answer_proof": cfg.answer_proof,
        "ast_exemplars_k": cfg.ast_exemplars_k,
        "ast_exemplars_dir": cfg.ast_exemplars_dir,
        "ast_exemplars_shape": cfg.ast_exemplars_shape,
        "ast_exemplars_min_shape_conf": cfg.ast_exemplars_min_shape_conf,
        "traj_exemplars_k": cfg.traj_exemplars_k,
        "graph_evidence_rerank": cfg.graph_evidence_rerank,
        "graph_evidence_candidates": cfg.graph_evidence_candidates,
        "traj_exemplars_dir": cfg.traj_exemplars_dir,
        "plan_semantic_soft": cfg.plan_semantic_soft,
        "plan_attr_schema_check": cfg.plan_attr_schema_check,
        "shape_checks_v2": cfg.shape_checks_v2,
        "schema_path_hints": cfg.schema_path_hints,
        "limit_per_split": limit_per_split,
        "metrics": summarize_outcomes(all_outcomes),
        "paired_comparisons": paired_comparisons(all_outcomes),
    }
    safe = sanitize_object(summary)
    (run_dir / "summary.json").write_text(
        json.dumps(safe, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return dict(safe)
