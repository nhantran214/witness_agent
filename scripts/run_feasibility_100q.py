#!/usr/bin/env python3
"""Early 100-query Feasibility Gate CLI for Hybrid LPG Retrieval Agent (U6).

Validates before full evaluation runs:
  - Tool-call parse rate >= 0.98
  - Zero GPU / KV-cache OOM failures (oom_count == 0)
  - 100% deterministic witness minimality audit pass rate (minimality_pass_rate == 1.0)

Supports `--mock-smoke` for deterministic offline CI verification as well as live
OpenAI / local vLLM runs backed by `configs/models.yaml` and `DeterministicSQLiteCache`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from witness_rag.agent.orchestrator import AgentBudgetConfig, WitnessAgentOrchestrator
from witness_rag.cache.sqlite_cache import CacheMode, DeterministicSQLiteCache
from witness_rag.compiler.ast_compiler import AstCypherCompiler, CompiledQuery
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    OutputMode,
    QueryRequest,
    RelationTripleProfile,
    SchemaProfile,
)
from witness_rag.contracts.sanitizer import sanitize_object
from witness_rag.llm.adapter import (
    DeterministicMockLLMAdapter,
    LLMAdapter,
    OpenAICompatibleLLMAdapter,
    load_models_config,
)
from witness_rag.neo4j.client import QueryExecutionResult
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.runtime.live_graph import open_live_graph
from witness_rag.runtime.live_runner import prompt_budget_for, run_agent_on_queries
from witness_rag.runtime.query_sets import (
    EvalQuery,
    load_cypherbench_eval_queries,
    load_stark_eval_queries,
)
from witness_rag.runtime.vllm_server import VllmServer
from witness_rag.witness.verifier import ClauseVerifier

DEFAULT_CONFIG_PATH = Path("configs/experiments/feasibility_100q.yaml")
DEFAULT_MODELS_PATH = Path("configs/models.yaml")


class SplitSpec(BaseModel):
    """Per-dataset query allocation for the early feasibility gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    benchmark: str
    dataset: str
    split: str
    graph_profile: str
    output_mode: OutputMode
    num_queries: int = Field(ge=1)
    subset: str | None = None
    # Live mode: STaRK QA root (qa/<ds>) or CypherBench questions JSON, and ingest artifacts.
    qa_path: str | None = None
    artifacts_dir: str | None = None


class FeasibilityGateThresholds(BaseModel):
    """Numeric gate criteria enforced by the 100q feasibility check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_tool_parse_rate: float = Field(default=0.98, ge=0.0, le=1.0)
    require_zero_oom: bool = True
    require_minimality_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)


class FeasibilityConfig(BaseModel):
    """Typed schema for `configs/experiments/feasibility_100q.yaml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_name: str
    model_profile: str = "qwen3_14b_awq"
    models_config_path: str = "configs/models.yaml"
    n_trajectories: int = Field(default=1, ge=1)
    seed: int = 42
    max_steps: int = Field(default=10, ge=1)
    max_verifier_rejections: int = Field(default=2, ge=0)
    max_plan_revisions: int = Field(default=2, ge=0)
    max_parse_retries: int = Field(default=2, ge=0)
    max_nodes_touched: int = Field(default=5000, ge=50)
    max_total_tokens: int = Field(default=32000, ge=1000)
    clause_planning: Literal["default", "llm"] = "llm"
    regime_a_compile_first: bool = True
    cache_mode: CacheMode = "read_write"
    witness_rerank_mode: Literal["deterministic", "llm_listwise"] = "deterministic"
    # The Phase-0 gate measures the base agent: the answer-type LLM call (an agent default since
    # 2026-12-18) stays off unless the gate config asks for it.
    answer_type_guard: bool = False
    gates: FeasibilityGateThresholds = Field(default_factory=FeasibilityGateThresholds)
    splits: tuple[SplitSpec, ...]
    report_path: str = "artifacts/feasibility_100q_report.json"
    cache_db_path: str = "artifacts/cache/feasibility_100q.sqlite"
    run_dir: str = "artifacts/runs/feasibility_100q"
    vllm_bin: str = ".venv-vllm/bin/vllm"


class FeasibilityReport(BaseModel):
    """Sanitized feasibility gate summary emitted to JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    mode: Literal["mock_smoke", "live"]
    model_profile: str
    total_queries: int = Field(ge=0)
    total_tool_turns: int = Field(ge=0)
    valid_tool_turns: int = Field(ge=0)
    parse_failures: int = Field(ge=0)
    tool_parse_rate: float = Field(ge=0.0, le=1.0)
    oom_count: int = Field(ge=0)
    minimality_audited: int = Field(ge=0)
    minimality_passed: int = Field(ge=0)
    minimality_pass_rate: float = Field(ge=0.0, le=1.0)
    avg_steps_used: float = Field(ge=0.0)
    avg_llm_latency_ms: float = Field(ge=0.0)
    avg_db_latency_ms: float = Field(ge=0.0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    completion_status_counts: dict[str, int]
    split_counts: dict[str, int]
    runtime_error_count: int = Field(default=0, ge=0)
    quality_by_split: dict[str, dict[str, float]] = Field(default_factory=dict)
    gate_passed: bool
    gate_failures: tuple[str, ...] = ()


def load_feasibility_config(path: Path) -> FeasibilityConfig:
    """Load and strictly validate a feasibility YAML config file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Feasibility config at {path} must be a YAML mapping")
    return FeasibilityConfig.model_validate(dict(raw))


class _SmokeMicroGraphClient:
    """Self-contained deterministic GraphQueryClient stub for `--mock-smoke`."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {
            "4:smoke:0": {
                "element_id": "4:smoke:0",
                "domain_id": "a1",
                "labels": ["Person"],
                "props": {"eid": "a1", "name": "Alice"},
            },
            "4:smoke:1": {
                "element_id": "4:smoke:1",
                "domain_id": "b1",
                "labels": ["Team"],
                "props": {"eid": "b1", "name": "Alpha"},
            },
            "4:smoke:2": {
                "element_id": "4:smoke:2",
                "domain_id": "t1",
                "labels": ["Award"],
                "props": {"eid": "t1", "name": "Turing"},
            },
        }
        self._edges: list[dict[str, Any]] = [
            {
                "edge_id": "5:smoke:0",
                "src": "4:smoke:0",
                "tgt": "4:smoke:1",
                "rel_type": "LEADS",
            },
            {
                "edge_id": "5:smoke:1",
                "src": "4:smoke:1",
                "tgt": "4:smoke:2",
                "rel_type": "WON",
            },
        ]

    def execute_compiled(
        self,
        compiled: CompiledQuery,
        *,
        timeout_s: float | None = None,
    ) -> QueryExecutionResult:
        return self.execute_read_safe(compiled.cypher, compiled.params, timeout_s=timeout_s)

    def execute_read_safe(
        self,
        cypher: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        retry: bool = True,
    ) -> QueryExecutionResult:
        _ = (timeout_s, retry)
        p = dict(params or {})
        q = cypher.strip()

        # TYPED_EXPAND
        if "edge_id" in q or "src_element_id" in q:
            src_ids = set(p.get("src_eids", p.get("source_eids", ())))
            rows: list[dict[str, Any]] = []
            for e in self._edges:
                if f":`{e['rel_type']}`" not in q and f":{e['rel_type']}" not in q:
                    continue
                if src_ids and e["src"] not in src_ids:
                    continue
                s_node = self._nodes[e["src"]]
                t_node = self._nodes[e["tgt"]]
                rows.append(
                    {
                        "element_id": t_node["element_id"],
                        "domain_id": t_node["domain_id"],
                        "labels": list(t_node["labels"]),
                        "src_element_id": s_node["element_id"],
                        "src_domain_id": s_node["domain_id"],
                        "edge_id": e["edge_id"],
                    }
                )
            return QueryExecutionResult(rows=rows, elapsed_ms=0.2)

        # Degree probe
        if "AS degree" in q or "count(" in q.lower():
            return QueryExecutionResult(rows=[{"degree": 1, "cnt": 1}], elapsed_ms=0.1)

        # Regime A edge hydration query from RegimeAPhase1Extractor
        if "AS edge_id" in q and "AS src_element_id" in q and "AS tgt_element_id" in q:
            req_eids = set(p.get("edge_ids", ()))
            return QueryExecutionResult(
                rows=[
                    {
                        "edge_id": e["edge_id"],
                        "src_element_id": e["src"],
                        "tgt_element_id": e["tgt"],
                        "rel_type": e["rel_type"],
                    }
                    for e in self._edges
                    if not req_eids or e["edge_id"] in req_eids
                ],
                elapsed_ms=0.1,
            )

        # Regime A PSJS / AGGREGATE_PROJECT query returning exact rows + witness IDs
        if "__w_node_" in q or "__w_edge_" in q or "RETURN DISTINCT" in q or "a.`name`" in q:
            return QueryExecutionResult(
                rows=[
                    {
                        "a.name": "Turing",
                        "__w_node_p": "4:smoke:0",
                        "__w_node_t": "4:smoke:1",
                        "__w_node_a": "4:smoke:2",
                        "__w_edge_r0": "5:smoke:0",
                        "__w_edge_r1": "5:smoke:1",
                    }
                ],
                elapsed_ms=0.2,
            )

        # ANCHOR_SEARCH exact_prop
        match_vals = {
            str(v).lower()
            for k, v in p.items()
            if k.startswith("f_") or k in ("exact_val", "val", "p0")
        }
        out: list[dict[str, Any]] = []
        for n in self._nodes.values():
            label_ok = any(f":`{lbl}`" in q or f":{lbl}" in q for lbl in n["labels"])
            val_ok = not match_vals or any(
                str(v).lower() in match_vals for v in n["props"].values()
            )
            if label_ok and val_ok:
                    out.append(
                        {
                            "element_id": n["element_id"],
                            "domain_id": n["domain_id"],
                            "labels": list(n["labels"]),
                            "props": dict(n["props"]),
                            "score": 1.0,
                        }
                    )
        return QueryExecutionResult(rows=out, elapsed_ms=0.2)

    def hydrate_nodes_by_element_ids(
        self,
        element_ids: Sequence[str],
        *,
        fields: Sequence[str] | None = None,
        timeout_s: float | None = None,
    ) -> QueryExecutionResult:
        _ = (fields, timeout_s)
        rows: list[dict[str, Any]] = []
        for eid in element_ids:
            node = self._nodes.get(eid)
            if node is not None:
                rows.append(
                    {
                        "element_id": node["element_id"],
                        "domain_id": node["domain_id"],
                        "labels": list(node["labels"]),
                        "props": dict(node["props"]),
                    }
                )
        return QueryExecutionResult(rows=rows, elapsed_ms=0.1)


def _build_smoke_schema_registry() -> SchemaSymbolRegistry:
    profile = SchemaProfile(
        node_labels=("Person", "Team", "Award"),
        node_counts={"Person": 1, "Team": 1, "Award": 1},
        relation_profiles=(
            RelationTripleProfile(
                src_label="Person",
                rel_type="LEADS",
                dst_label="Team",
                edge_count=1,
                reciprocity=0.0,
                median_out_deg=1.0,
                p99_out_deg=1.0,
            ),
            RelationTripleProfile(
                src_label="Team",
                rel_type="WON",
                dst_label="Award",
                edge_count=1,
                reciprocity=0.0,
                median_out_deg=1.0,
                p99_out_deg=1.0,
            ),
        ),
        label_mapping={"Person": "Person", "Team": "Team", "Award": "Award"},
        rel_mapping={"LEADS": "LEADS", "WON": "WON"},
    )
    return SchemaSymbolRegistry(
        profile,
        domain_id_property="eid",
        node_properties_by_label={
            "Person": ("eid", "name"),
            "Team": ("eid", "name"),
            "Award": ("eid", "name"),
        },
    )


def _build_smoke_script_regime_a() -> list[dict[str, Any]]:
    return [
        {
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "ANCHOR_SEARCH",
                        "arguments": json.dumps(
                            {
                                "mode": "exact_prop",
                                "labels": ["Person"],
                                "prop_filters": [
                                    {"prop": "name", "op": "=", "value": "Alice"}
                                ],
                                "clause_ids": ["c1"],
                            }
                        ),
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "AGGREGATE_PROJECT",
                        "arguments": json.dumps(
                            {
                                "root_var": "p",
                                "root_label": "Person",
                                "root_entity_ref": {
                                    "label": "Person",
                                    "domain_id": "a1",
                                    "element_id": "4:smoke:0",
                                },
                                "hops": [
                                    {
                                        "src_var": "p",
                                        "rel_var": "r0",
                                        "rel_type": "LEADS",
                                        "direction": "OUT",
                                        "dst_var": "t",
                                        "dst_label": "Team",
                                    },
                                    {
                                        "src_var": "t",
                                        "rel_var": "r1",
                                        "rel_type": "WON",
                                        "direction": "OUT",
                                        "dst_var": "a",
                                        "dst_label": "Award",
                                    },
                                ],
                                "target_var": "a",
                                "return_fields": ["a.name"],
                                "clause_ids": ["c1", "c2"],
                            }
                        ),
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "SUBMIT_WITNESS",
                        "arguments": json.dumps(
                            {
                                "target_handle": "s_1",
                                "claimed_clause_ids": ["c1", "c2"],
                            }
                        ),
                    },
                }
            ]
        },
    ]


def _build_smoke_script() -> list[dict[str, Any]]:
    return [
        {
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "ANCHOR_SEARCH",
                        "arguments": json.dumps(
                            {
                                "mode": "exact_prop",
                                "labels": ["Person"],
                                "prop_filters": [
                                    {"prop": "name", "op": "=", "value": "Alice"}
                                ],
                                "clause_ids": ["c1"],
                            }
                        ),
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "TYPED_EXPAND",
                        "arguments": json.dumps(
                            {
                                "source_handle": "p_1",
                                "rel_type": "LEADS",
                                "direction": "OUT",
                                "target_label": "Team",
                                "clause_ids": ["c2"],
                            }
                        ),
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "TYPED_EXPAND",
                        "arguments": json.dumps(
                            {
                                "source_handle": "p_2",
                                "rel_type": "WON",
                                "direction": "OUT",
                                "target_label": "Award",
                                "clause_ids": ["c2"],
                            }
                        ),
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "call_4",
                    "type": "function",
                    "function": {
                        "name": "SUBMIT_WITNESS",
                        "arguments": json.dumps(
                            {
                                "target_handle": "p_3",
                                "claimed_clause_ids": ["c1", "c2"],
                            }
                        ),
                    },
                }
            ]
        },
    ]


def _build_smoke_queries(
    cfg: FeasibilityConfig,
    *,
    limit_per_split: int | None = None,
) -> list[tuple[SplitSpec, QueryRequest, ClausePlan]]:
    items: list[tuple[SplitSpec, QueryRequest, ClausePlan]] = []
    for split in cfg.splits:
        count = (
            min(split.num_queries, limit_per_split)
            if limit_per_split is not None
            else split.num_queries
        )
        for idx in range(count):
            qid = f"{split.name}_{idx:03d}"
            req = QueryRequest(
                query_id=qid,
                query=f"Which awards did teams led by Alice win? ({qid})",
                output_mode=split.output_mode,
            )
            plan = ClausePlan(
                clauses=(
                    Clause(
                        clause_id="c1",
                        type=ClauseType.ANCHOR_ENTITY,
                        mode=ClauseMode.HARD,
                        target_role="person",
                        description="Person named Alice",
                    ),
                    Clause(
                        clause_id="c2",
                        type=ClauseType.STRUCTURAL_REL,
                        mode=ClauseMode.HARD,
                        target_role="award",
                        description="Award won by team led by Alice",
                    ),
                )
            )
            items.append((split, req, plan))
    return items


def _load_live_split_queries(
    split: SplitSpec, seed: int, limit_per_split: int | None
) -> list[EvalQuery]:
    """Load real benchmark questions for one split (dev/val only; KTD7 guard inside)."""
    if split.qa_path is None:
        raise ValueError(f"Split {split.name!r} needs qa_path in live mode")
    n = min(split.num_queries, limit_per_split) if limit_per_split else split.num_queries
    if split.benchmark == "stark":
        return load_stark_eval_queries(
            Path(split.qa_path), split=split.split, num_queries=n, seed=seed
        )
    if split.benchmark == "cypherbench":
        return load_cypherbench_eval_queries(
            Path(split.qa_path), graph=split.dataset, num_queries=n, seed=seed
        )
    raise ValueError(f"Unsupported benchmark {split.benchmark!r}")


def _is_oom_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        isinstance(exc, MemoryError)
        or "out of memory" in text
        or "cuda oom" in text
        or "kv cache" in text
    )


def run_feasibility_gate(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    model_profile: str = "qwen3_14b_awq",
    mock_smoke: bool = False,
    limit_per_split: int | None = None,
    output_path: Path | None = None,
    cache_db_path: Path | None = None,
    start_vllm: bool = False,
) -> FeasibilityReport:
    """Execute the early 100q feasibility gate and return a sanitized FeasibilityReport."""
    cfg = load_feasibility_config(config_path)
    budget = AgentBudgetConfig(
        max_steps=cfg.max_steps,
        max_verifier_rejections=cfg.max_verifier_rejections,
        max_plan_revisions=cfg.max_plan_revisions,
        max_parse_retries=cfg.max_parse_retries,
        max_nodes_touched=cfg.max_nodes_touched,
        max_total_tokens=cfg.max_total_tokens,
        witness_rerank_mode=cfg.witness_rerank_mode,
        answer_type_guard=cfg.answer_type_guard,
        clause_planning=cfg.clause_planning,
        regime_a_compile_first=cfg.regime_a_compile_first,
    )

    eff_cache_path = cache_db_path or Path(cfg.cache_db_path)
    cache: DeterministicSQLiteCache | None = None
    if not mock_smoke:
        cache = DeterministicSQLiteCache(eff_cache_path)

    total_queries = 0
    total_tool_turns = 0
    valid_tool_turns = 0
    total_parse_failures = 0
    oom_count = 0
    minimality_audited = 0
    minimality_passed = 0
    total_steps = 0
    total_llm_ms = 0.0
    total_db_ms = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cache_hits = 0
    status_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    runtime_errors = 0
    quality_by_split: dict[str, dict[str, float]] = {}

    try:
        if mock_smoke:
            schema_reg = _build_smoke_schema_registry()
            client = _SmokeMicroGraphClient()
            compiler = AstCypherCompiler(schema_reg)
            work_items = _build_smoke_queries(cfg, limit_per_split=limit_per_split)

            for split, req, plan in work_items:
                total_queries += 1
                split_counts[split.name] += 1
                script = (
                    _build_smoke_script_regime_a()
                    if req.output_mode == OutputMode.EXACT_TABLE
                    else _build_smoke_script()
                )
                adapter: LLMAdapter = DeterministicMockLLMAdapter(
                    script=script,
                    model_id=f"mock-{model_profile}",
                )
                executor = OperatorExecutor(
                    client,
                    schema_reg,
                    compiler=compiler,
                    output_mode=req.output_mode,
                )
                verifier = ClauseVerifier(
                    schema_reg,
                    max_rejections=cfg.max_verifier_rejections,
                )
                orchestrator = WitnessAgentOrchestrator(
                    llm_adapter=adapter,
                    executor=executor,
                    verifier=verifier,
                    schema_registry=schema_reg,
                    db_snapshot_id=f"{split.graph_profile}_smoke_v1",
                    budget=budget,
                    cache_mode=cfg.cache_mode,
                )
                try:
                    res = orchestrator.run(
                        req,
                        clause_plan=plan,
                        trajectory_idx=0,
                        seed=cfg.seed,
                    )
                except BaseException as exc:
                    if _is_oom_error(exc):
                        oom_count += 1
                        status_counts["OOM_ERROR"] += 1
                        continue
                    raise

                valid_turns = len(res.trace.steps)
                total_tool_turns += valid_turns + res.parse_failures
                valid_tool_turns += valid_turns
                total_parse_failures += res.parse_failures
                total_steps += res.steps_used
                total_llm_ms += res.total_llm_latency_ms
                total_db_ms += res.total_db_latency_ms
                total_prompt_tokens += res.total_prompt_tokens
                total_completion_tokens += res.total_completion_tokens
                total_cache_hits += res.cache_hits
                status_counts[res.artifact.completion_status.value] += 1

                if res.audit_report is not None:
                    minimality_audited += 1
                    if res.audit_report.passed:
                        minimality_passed += 1
        else:
            models_cfg = load_models_config(models_path)
            profile = models_cfg.get_profile(model_profile)
            max_prompt_tokens, token_counter = prompt_budget_for(profile)
            budget = budget.model_copy(update={"max_prompt_tokens": max_prompt_tokens})
            run_dir = Path(cfg.run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            outcomes_path = run_dir / "outcomes.jsonl"
            traces_path = run_dir / "traces.jsonl"
            for stale in (outcomes_path, traces_path):
                stale.unlink(missing_ok=True)
            with ExitStack() as stack:
                if start_vllm:
                    stack.enter_context(
                        VllmServer(
                            profile,
                            vllm_bin=Path(cfg.vllm_bin),
                            log_path=run_dir / "vllm.log",
                        )
                    )
                live_adapter = OpenAICompatibleLLMAdapter(profile, cache=cache)
                stack.callback(live_adapter.close)
                for split in cfg.splits:
                    queries = _load_live_split_queries(split, cfg.seed, limit_per_split)
                    if split.artifacts_dir is None:
                        raise ValueError(f"Split {split.name!r} needs artifacts_dir in live mode")
                    with open_live_graph(split.graph_profile, Path(split.artifacts_dir)) as comps:
                        outcomes = run_agent_on_queries(
                            comps,
                            queries,
                            llm_adapter=live_adapter,
                            budget=budget,
                            split_name=split.name,
                            seed=cfg.seed,
                            cache_mode=cfg.cache_mode,
                            max_verifier_rejections=cfg.max_verifier_rejections,
                            outcomes_jsonl=outcomes_path,
                            traces_jsonl=traces_path,
                            token_counter=token_counter,
                        )
                    split_scores: dict[str, list[float]] = {}
                    for o in outcomes:
                        total_queries += 1
                        split_counts[split.name] += 1
                        status_counts[o.status] += 1
                        oom_count += int(o.oom)
                        runtime_errors += int(o.status == "RUNTIME_ERROR")
                        total_tool_turns += o.valid_tool_turns + o.parse_failures
                        valid_tool_turns += o.valid_tool_turns
                        total_parse_failures += o.parse_failures
                        total_steps += o.steps_used
                        total_llm_ms += o.llm_latency_ms
                        total_db_ms += o.db_latency_ms
                        total_prompt_tokens += o.prompt_tokens
                        total_completion_tokens += o.completion_tokens
                        total_cache_hits += o.cache_hits
                        if o.audit_passed is not None:
                            minimality_audited += 1
                            minimality_passed += int(o.audit_passed)
                        for metric, value in o.scores.items():
                            split_scores.setdefault(metric, []).append(value)
                    quality_by_split[split.name] = {
                        m: round(sum(v) / len(v), 4) for m, v in sorted(split_scores.items())
                    }
    finally:
        if cache is not None:
            cache.close()

    tool_parse_rate = (
        valid_tool_turns / total_tool_turns if total_tool_turns > 0 else 1.0
    )
    minimality_pass_rate = (
        minimality_passed / minimality_audited if minimality_audited > 0 else 0.0
    )

    failures: list[str] = []
    if tool_parse_rate < cfg.gates.min_tool_parse_rate:
        failures.append(
            f"tool_parse_rate={tool_parse_rate:.4f} < {cfg.gates.min_tool_parse_rate:.4f}"
        )
    if cfg.gates.require_zero_oom and oom_count > 0:
        failures.append(f"oom_count={oom_count} > 0")
    if runtime_errors > 0:
        failures.append(f"runtime_error_count={runtime_errors} > 0")
    if minimality_pass_rate < cfg.gates.require_minimality_pass_rate:
        failures.append(
            f"minimality_pass_rate={minimality_pass_rate:.4f} "
            f"< {cfg.gates.require_minimality_pass_rate:.4f}"
        )

    report = FeasibilityReport(
        experiment_id=cfg.experiment_name,
        mode="mock_smoke" if mock_smoke else "live",
        model_profile=model_profile,
        total_queries=total_queries,
        total_tool_turns=total_tool_turns,
        valid_tool_turns=valid_tool_turns,
        parse_failures=total_parse_failures,
        tool_parse_rate=round(tool_parse_rate, 6),
        oom_count=oom_count,
        minimality_audited=minimality_audited,
        minimality_passed=minimality_passed,
        minimality_pass_rate=round(minimality_pass_rate, 6),
        avg_steps_used=round(total_steps / total_queries, 3) if total_queries else 0.0,
        avg_llm_latency_ms=(
            round(total_llm_ms / total_queries, 3) if total_queries else 0.0
        ),
        avg_db_latency_ms=round(total_db_ms / total_queries, 3) if total_queries else 0.0,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        cache_hits=total_cache_hits,
        completion_status_counts=dict(sorted(status_counts.items())),
        split_counts=dict(sorted(split_counts.items())),
        runtime_error_count=runtime_errors,
        quality_by_split=quality_by_split,
        gate_passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )

    eff_output = output_path or Path(cfg.report_path)
    eff_output.parent.mkdir(parents=True, exist_ok=True)
    sanitized_report = sanitize_object(report.model_dump(mode="json"))
    eff_output.write_text(
        json.dumps(sanitized_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the early 100q feasibility gate for Hybrid LPG Witness Agent (U6)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to feasibility YAML config.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_PATH,
        help="Path to dual-tier models.yaml.",
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        default="qwen3_14b_awq",
        help="Profile key from configs/models.yaml.",
    )
    parser.add_argument(
        "--mock-smoke",
        action="store_true",
        help="Run deterministic offline smoke verification against micro fixtures.",
    )
    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=None,
        help="Optional per-split query cap (useful for rapid smoke tests).",
    )
    parser.add_argument(
        "--start-vllm",
        action="store_true",
        help="Launch the local vLLM server (isolated .venv-vllm) and stop it afterwards.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for sanitized JSON feasibility summary.",
    )
    parser.add_argument(
        "--cache-db",
        type=Path,
        default=None,
        help="Override SQLite cache DB path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = run_feasibility_gate(
        config_path=args.config,
        models_path=args.models_config,
        model_profile=args.model_profile,
        mock_smoke=bool(args.mock_smoke),
        limit_per_split=args.limit_per_split,
        output_path=args.output,
        cache_db_path=args.cache_db,
        start_vllm=bool(args.start_vllm),
    )
    print(json.dumps(sanitize_object(report.model_dump(mode="json")), indent=2, sort_keys=True))
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
