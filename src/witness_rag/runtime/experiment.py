"""Phase-A experiment: witness agent vs same-backbone baselines on dev/val slices.

Every method on a split shares the same served graph, vector index, LLM endpoint, step budget
and scoring, so differences are attributable to the retrieval method (R13 compute matching).
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.baselines.ark_style_agent import ArkStyleAgentBaseline
from witness_rag.baselines.common import BaselineRunResult
from witness_rag.baselines.freeform_cypher import FreeformCypherBaseline
from witness_rag.baselines.hybrid_rag import HybridRAGBaseline
from witness_rag.cache.sqlite_cache import CacheMode, DeterministicSQLiteCache
from witness_rag.contracts.clauses import QueryRequest
from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.eval.stats import exact_mcnemar_test, paired_randomization_test
from witness_rag.llm.adapter import LLMAdapter, OpenAICompatibleLLMAdapter, load_models_config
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

MethodName = Literal["witness_agent", "hybrid_rag", "freeform_cypher", "ark_style_agent"]
REFERENCE_METHOD: MethodName = "witness_agent"
# Baselines that can produce the benchmark's output type (ranked ids vs exact table rows).
APPLICABLE_METHODS: dict[str, tuple[MethodName, ...]] = {
    "stark": ("witness_agent", "hybrid_rag", "ark_style_agent", "freeform_cypher"),
    "cypherbench": ("witness_agent", "freeform_cypher"),
}
BINARY_METRIC = {"stark": "hit@1", "cypherbench": "ex"}
CONTINUOUS_METRIC = {"stark": "mrr"}


class PhaseASplit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    benchmark: Literal["stark", "cypherbench"]
    dataset: str
    split: str
    graph_profile: str
    num_queries: int = Field(ge=1)
    qa_path: str
    artifacts_dir: str
    # STaRK: file of query ids (one per line) never sampled, e.g. those used while tuning.
    exclude_query_ids_path: str | None = None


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
    max_total_tokens: int = Field(default=32000, ge=1000)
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
    answer_type_guard: bool = False
    # Two-Tier WitnessRank: "llm_listwise" adds one listwise LLM rerank of the top candidates.
    witness_rerank_mode: Literal["deterministic", "llm_listwise"] = "deterministic"
    cache_mode: CacheMode = "read_write"
    cache_db_path: str = "artifacts/cache/phase_a.sqlite"
    run_dir: str = "artifacts/runs/phase_a"
    vllm_bin: str = ".venv-vllm/bin/vllm"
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


def _load_queries(
    split: PhaseASplit, *, seed: int, limit: int | None, allow_test_eval: bool
) -> list[EvalQuery]:
    n = min(split.num_queries, limit) if limit else split.num_queries
    if split.benchmark == "stark":
        excluded = (
            read_query_id_file(Path(split.exclude_query_ids_path))
            if split.exclude_query_ids_path
            else frozenset()
        )
        return load_stark_eval_queries(
            Path(split.qa_path), split=split.split, num_queries=n, seed=seed,
            allow_test_eval=allow_test_eval, exclude_query_ids=excluded,
        )
    return load_cypherbench_eval_queries(
        Path(split.qa_path), graph=split.dataset, num_queries=n, seed=seed,
        allow_test_eval=allow_test_eval,
    )


def _baseline_runner(
    method: MethodName,
    comps: GraphComponents,
    adapter: LLMAdapter,
    cfg: PhaseAConfig,
) -> Callable[[QueryRequest], BaselineRunResult]:
    if method == "hybrid_rag":
        hybrid = HybridRAGBaseline(
            client=comps.client,
            schema_registry=comps.registry,
            db_snapshot_id=comps.db_snapshot_id,
            vector_store=comps.vector_store,
            embedder=comps.embedder,
            compiler=comps.compiler,
        )
        return lambda req: hybrid.run(req)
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
    raise ValueError(f"Not a baseline: {method}")


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_phase_a(
    cfg: PhaseAConfig,
    *,
    start_vllm: bool = False,
    limit_per_split: int | None = None,
    allow_test_eval: bool = False,
    methods: Sequence[MethodName] | None = None,
) -> dict[str, Any]:
    """Run all configured methods on every split; write outcomes/traces/summary under run_dir."""
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    outcomes_path, traces_path = run_dir / "outcomes.jsonl", run_dir / "traces.jsonl"
    for stale in (outcomes_path, traces_path):
        stale.unlink(missing_ok=True)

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
    )
    max_prompt_tokens, token_counter = prompt_budget_for(profile)
    budget = budget.model_copy(update={"max_prompt_tokens": max_prompt_tokens})
    wanted = tuple(methods) if methods else cfg.methods
    all_outcomes: list[QueryOutcome] = []
    with ExitStack() as stack:
        cache = DeterministicSQLiteCache(Path(cfg.cache_db_path))
        stack.callback(cache.close)
        if start_vllm:
            stack.enter_context(
                VllmServer(profile, vllm_bin=Path(cfg.vllm_bin), log_path=run_dir / "vllm.log")
            )
        adapter = OpenAICompatibleLLMAdapter(profile, cache=cache)
        stack.callback(adapter.close)

        for split in cfg.splits:
            queries = _load_queries(
                split, seed=cfg.seed, limit=limit_per_split, allow_test_eval=allow_test_eval
            )
            split_methods = [m for m in APPLICABLE_METHODS[split.benchmark] if m in wanted]
            with open_live_graph(
                split.graph_profile, Path(split.artifacts_dir), allow_test_eval=allow_test_eval
            ) as comps:
                for method in split_methods:
                    if method == "witness_agent":
                        all_outcomes += run_agent_on_queries(
                            comps,
                            queries,
                            llm_adapter=adapter,
                            budget=budget,
                            split_name=split.name,
                            seed=cfg.seed,
                            cache_mode=cfg.cache_mode,
                            max_verifier_rejections=cfg.max_verifier_rejections,
                            outcomes_jsonl=outcomes_path,
                            traces_jsonl=traces_path,
                            token_counter=token_counter,
                        )
                    else:
                        all_outcomes += run_baseline_on_queries(
                            method,
                            _baseline_runner(method, comps, adapter, cfg),
                            queries,
                            split_name=split.name,
                            outcomes_jsonl=outcomes_path,
                        )

    summary = {
        "experiment": cfg.experiment_name,
        "git_sha": _git_sha(),
        "model_id": profile.model_id,
        "model_profile": cfg.model_profile,
        "seed": cfg.seed,
        "n_trajectories": cfg.n_trajectories,
        "max_steps": cfg.max_steps,
        "clause_planning": cfg.clause_planning,
        "regime_a_compile_first": cfg.regime_a_compile_first,
        "mention_grounding": cfg.mention_grounding,
        "answer_shaping": cfg.answer_shaping,
        "question_rank_scoring": cfg.question_rank_scoring,
        "relaxed_empty_ranking": cfg.relaxed_empty_ranking,
        "answer_type_guard": cfg.answer_type_guard,
        "witness_rerank_mode": cfg.witness_rerank_mode,
        "limit_per_split": limit_per_split,
        "metrics": summarize_outcomes(all_outcomes),
        "paired_comparisons": paired_comparisons(all_outcomes),
    }
    safe = sanitize_object(summary)
    (run_dir / "summary.json").write_text(
        json.dumps(safe, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return dict(safe)
