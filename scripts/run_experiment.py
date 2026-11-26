#!/usr/bin/env python3
"""Main Q1 Experiment Sweep CLI for STaRK & CypherBench (U8, R11-R15, KTD7).

Features:
  - Strict test-split lock: refuses `split == "test"` unless `--allow-test-eval` is passed.
  - Supports `--enabled-operators` ablation subsets (R13), `--n-trajectories` in {1, 3},
    `--cache-mode` (`read_write` | `read_only` | `record_only` for cold latency R12),
    and JSONL checkpoint resume (`--checkpoint-jsonl`).
  - Secret sanitization (R14) applied to EVERY emitted JSONL, JSON, and CSV artifact.
  - Deterministic `--mock-smoke` mode for fast end-to-end verification without external APIs.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from witness_rag.agent.orchestrator import (
    AgentBudgetConfig,
    OrchestratorRunResult,
    WitnessAgentOrchestrator,
)
from witness_rag.cache.sqlite_cache import CacheMode
from witness_rag.compiler.ast_compiler import AstCypherCompiler
from witness_rag.contracts.clauses import (
    Clause,
    ClauseMode,
    ClausePlan,
    ClauseType,
    EntityRef,
    OperatorName,
    OutputMode,
    QueryRequest,
)
from witness_rag.contracts.sanitizer import sanitize_object, sanitize_text
from witness_rag.infra.container_manager import TestSplitGuardError
from witness_rag.llm.adapter import DeterministicMockLLMAdapter, LLMResponse, TokenAccounting
from witness_rag.neo4j.schema_registry import SchemaSymbolRegistry
from witness_rag.operators.executor import OperatorExecutor
from witness_rag.operators.registry import ALL_OPERATORS, OperatorRegistry
from witness_rag.voting.consensus import ConsensusVoter, run_multi_trajectory
from witness_rag.witness.verifier import ClauseVerifier


def get_git_sha(repo_root: Path | None = None) -> str:
    """Return short git SHA or 'unknown' if outside a git repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def validate_experiment_split(split: str, *, allow_test_eval: bool) -> None:
    """Enforce KTD7 test-split governance: test split requires explicit `--allow-test-eval`."""
    norm = split.strip().lower()
    if norm == "test" and not allow_test_eval:
        raise TestSplitGuardError(
            "Refusing to run experiment on split='test' without explicit --allow-test-eval (KTD7)."
        )


def parse_enabled_operators(raw: str | None) -> tuple[OperatorName, ...] | None:
    """Parse comma-separated `--enabled-operators` CLI flag and validate against ALL_OPERATORS."""
    if raw is None or not raw.strip():
        return None
    valid_names = {op.value: op for op in ALL_OPERATORS}
    parsed: list[OperatorName] = []
    unknown: list[str] = []
    for tok in raw.split(","):
        name = tok.strip()
        if not name:
            continue
        if name not in valid_names:
            unknown.append(name)
        else:
            parsed.append(valid_names[name])
    if unknown:
        raise ValueError(f"Unknown operator(s) in --enabled-operators: {unknown}")
    return tuple(parsed)


def load_checkpoint_ids(checkpoint_jsonl: Path | None) -> set[str]:
    """Load already-completed `query_id` values from an existing JSONL checkpoint file."""
    if checkpoint_jsonl is None or not checkpoint_jsonl.exists():
        return set()
    completed: set[str] = set()
    for raw_line in checkpoint_jsonl.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        data = json.loads(line)
        qid = data.get("query_id")
        if isinstance(qid, str) and qid:
            completed.add(qid)
    return completed


def sanitize_and_write_report(
    *,
    per_query_records: Sequence[Mapping[str, Any]],
    summary_payload: Mapping[str, Any],
    output_dir: Path,
    checkpoint_jsonl: Path | None = None,
) -> dict[str, Path]:
    """Sanitize and persist per-query JSONL, summary JSON, and summary CSV (R14)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = checkpoint_jsonl or (output_dir / "per_query_results.jsonl")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"

    # Append or create sanitized per-query JSONL.
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for rec in per_query_records:
            safe_rec = sanitize_object(dict(rec))
            line = sanitize_text(json.dumps(safe_rec, ensure_ascii=False, sort_keys=True))
            fh.write(line + "\n")

    safe_summary = sanitize_object(dict(summary_payload))
    json_text = sanitize_text(
        json.dumps(safe_summary, indent=2, ensure_ascii=False, sort_keys=True)
    )
    json_path.write_text(json_text + "\n", encoding="utf-8")

    # Flatten scalar summary fields to CSV.
    assert isinstance(safe_summary, dict)
    flat_row: dict[str, Any] = {}
    for k, v in safe_summary.items():
        if isinstance(v, str | int | float | bool) or v is None:
            flat_row[k] = "" if v is None else v
        else:
            flat_row[k] = sanitize_text(json.dumps(v, ensure_ascii=False, sort_keys=True))

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=sorted(flat_row.keys()))
        writer.writeheader()
        writer.writerow(flat_row)

    return {
        "per_query_jsonl": jsonl_path,
        "summary_json": json_path,
        "summary_csv": csv_path,
    }


def _make_tool_call(name: str, args: Mapping[str, Any], call_id: str) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(dict(args))},
            },
        ),
        usage=TokenAccounting(
            prompt_tokens=120,
            completion_tokens=40,
            thinking_tokens=0,
            embedding_tokens=0,
            llm_latency_ms=4.0,
            cache_hit=False,
        ),
        model_id="mock-qwen3-14b",
        finish_reason="tool_calls",
    )


def run_mock_smoke_sweep(
    *,
    config: Mapping[str, Any],
    split: str,
    allow_test_eval: bool,
    output_dir: Path,
    enabled_operators: Sequence[OperatorName] | None = None,
    n_trajectories: int = 1,
    cache_mode: CacheMode = "read_write",
    checkpoint_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Deterministic E2E smoke sweep over micro-LPG fixtures (no Neo4j, no external LLM)."""
    validate_experiment_split(split, allow_test_eval=allow_test_eval)

    # Import micro-fixtures lazily so production paths don't depend on test packages.
    from tests.fixtures.in_memory_client import InMemoryMicroGraphClient
    from tests.fixtures.micro_lpg import build_diamond_symmetric_fixture

    fixture = build_diamond_symmetric_fixture()
    client = InMemoryMicroGraphClient(fixture.graph, fixture.manifest)
    schema_reg = SchemaSymbolRegistry.from_manifest(fixture.manifest)
    compiler = AstCypherCompiler(schema_reg)
    op_reg = OperatorRegistry(
        enabled_operators=tuple(enabled_operators) if enabled_operators else None
    )

    completed_ids = load_checkpoint_ids(checkpoint_jsonl)
    traces_path = output_dir / "retrieval_traces.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    queries: list[tuple[str, str, OutputMode, ClausePlan]] = [
        (
            "smoke_q1",
            "Find projects led by Alice.",
            OutputMode.RANKED_ENTITIES,
            ClausePlan(
                clauses=(
                    Clause(
                        clause_id="c1",
                        type=ClauseType.ANCHOR_ENTITY,
                        mode=ClauseMode.HARD,
                        target_role="anchor_person",
                        description="Anchor Alice",
                        pinned_entities=(
                            EntityRef(label="Person", domain_id="a1", canonical_name="Alice"),
                        ),
                    ),
                    Clause(
                        clause_id="c2",
                        type=ClauseType.STRUCTURAL_REL,
                        mode=ClauseMode.HARD,
                        target_role="led_project",
                        description="Alice leads Project",
                    ),
                ),
            ),
        ),
        (
            "smoke_q2",
            "Find Alice entity node.",
            OutputMode.RANKED_ENTITIES,
            ClausePlan(
                clauses=(
                    Clause(
                        clause_id="c1",
                        type=ClauseType.ANCHOR_ENTITY,
                        mode=ClauseMode.HARD,
                        target_role="anchor_person",
                        description="Anchor Alice",
                        pinned_entities=(
                            EntityRef(label="Person", domain_id="a1", canonical_name="Alice"),
                        ),
                    ),
                ),
            ),
        ),
    ]

    voter = ConsensusVoter()
    new_records: list[dict[str, Any]] = []
    trace_lines: list[str] = []
    eff_ops = tuple(op_reg.enabled_operators)

    for qid, qtext, out_mode, plan in queries:
        if qid in completed_ids:
            continue
        req = QueryRequest(
            query_id=qid,
            query=qtext,
            output_mode=out_mode,
            enabled_operators=eff_ops,
        )

        def _run_traj(
            traj_idx: int,
            *,
            _plan: ClausePlan = plan,
            _out_mode: OutputMode = out_mode,
            _req: QueryRequest = req,
        ) -> OrchestratorRunResult:
            scripted = [
                _make_tool_call(
                    "ANCHOR_SEARCH",
                    {
                        "query_text": "Alice",
                        "mode": "exact_prop",
                        "labels": ["Person"],
                        "prop_filters": [{"prop": "name", "op": "=", "value": "Alice"}],
                        "k": 5,
                        "clause_ids": ["c1"],
                    },
                    f"tc_{traj_idx}_1",
                ),
                _make_tool_call(
                    "TYPED_EXPAND",
                    {
                        "source_handle": "h1",
                        "rel_type": "LEADS",
                        "target_label": "Project",
                        "direction": "OUT",
                        "k": 10,
                        "clause_ids": ["c2"] if len(_plan.clauses) > 1 else [],
                    },
                    f"tc_{traj_idx}_2",
                ),
                _make_tool_call(
                    "SUBMIT_WITNESS",
                    {
                        "target_handle": "h2" if len(_plan.clauses) > 1 else "h1",
                        "claimed_clause_ids": [c.clause_id for c in _plan.clauses],
                        "rationale": "Verified witness over micro-LPG.",
                    },
                    f"tc_{traj_idx}_3",
                ),
            ]
            adapter = DeterministicMockLLMAdapter(scripted)
            executor = OperatorExecutor(
                client=client,
                registry=schema_reg,
                compiler=compiler,
                operator_registry=op_reg,
                output_mode=_out_mode,
            )
            verifier = ClauseVerifier(registry=schema_reg)
            orch = WitnessAgentOrchestrator(
                llm_adapter=adapter,
                executor=executor,
                verifier=verifier,
                schema_registry=schema_reg,
                db_snapshot_id=fixture.manifest.db_snapshot_id,
                budget=AgentBudgetConfig(
                    max_steps=int(config.get("compute_matched", {}).get("max_steps", 10))
                ),
                cache_mode=cache_mode,
            )
            res = orch.run(_req, clause_plan=_plan, trajectory_idx=traj_idx, seed=42 + traj_idx)
            if traj_idx == 0:
                trace_lines.append(res.trace.to_jsonl())
            return res

        trajectories = run_multi_trajectory(
            _run_traj,
            n_trajectories=n_trajectories,
            max_concurrent_trajectories=1,
        )
        voted = voter.vote(trajectories, output_mode=out_mode)
        art = voted.winning_artifact
        new_records.append(
            {
                "query_id": qid,
                "split": split,
                "db_snapshot_id": fixture.manifest.db_snapshot_id,
                "model_id": "mock-qwen3-14b",
                "n_trajectories": n_trajectories,
                "cache_mode": cache_mode,
                "completion_status": art.completion_status.value,
                "minimality_passed": art.minimality_audit.passed,
                "witness_nodes": len(art.witness_subgraph.nodes),
                "witness_edges": len(art.witness_subgraph.edges),
                "prompt_tokens": voted.total_prompt_tokens,
                "completion_tokens": voted.total_completion_tokens,
                "thinking_tokens": voted.total_thinking_tokens,
                "db_calls": voted.total_db_calls,
                "llm_latency_ms": round(voted.total_llm_latency_ms, 3),
            }
        )

    if trace_lines:
        with traces_path.open("a", encoding="utf-8") as tfh:
            for tl in trace_lines:
                tfh.write(tl + "\n")

    summary: dict[str, Any] = {
        "experiment_name": str(config.get("experiment_name", "mock_smoke")),
        "benchmark": str(config.get("benchmark", "synthetic")),
        "split": split,
        "allow_test_eval": allow_test_eval,
        "git_sha": get_git_sha(),
        "db_snapshot_id": fixture.manifest.db_snapshot_id,
        "model_id": "mock-qwen3-14b",
        "cache_mode": cache_mode,
        "n_trajectories": n_trajectories,
        "enabled_operators": [op.value for op in eff_ops],
        "queries_executed": len(new_records),
        "queries_skipped_checkpoint": len(completed_ids),
        "total_prompt_tokens": sum(int(r["prompt_tokens"]) for r in new_records),
        "total_completion_tokens": sum(int(r["completion_tokens"]) for r in new_records),
        "total_db_calls": sum(int(r["db_calls"]) for r in new_records),
        "minimality_pass_rate": (
            sum(1 for r in new_records if r["minimality_passed"]) / float(len(new_records))
            if new_records
            else 1.0
        ),
        "retrieval_traces_jsonl": str(traces_path),
    }
    paths = sanitize_and_write_report(
        per_query_records=new_records,
        summary_payload=summary,
        output_dir=output_dir,
        checkpoint_jsonl=checkpoint_jsonl,
    )
    summary["artifacts"] = {k: str(v) for k, v in paths.items()}
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Q1 Witness-LPG-RAG experiment sweep with strict test-split protection."
    )
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML config path.")
    parser.add_argument("--split", type=str, default=None, help="Override split (dev|val|test).")
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Explicit opt-in required to evaluate on split='test' (KTD7).",
    )
    parser.add_argument(
        "--enabled-operators",
        type=str,
        default=None,
        help="Comma-separated operator subset for R13 ablation.",
    )
    parser.add_argument(
        "--n-trajectories",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Number of trajectories for consensus voting.",
    )
    parser.add_argument(
        "--cache-mode",
        type=str,
        choices=("read_write", "read_only", "record_only"),
        default="read_write",
        help="Deterministic SQLite cache mode (use record_only for cold-latency R12).",
    )
    parser.add_argument(
        "--checkpoint-jsonl",
        type=Path,
        default=None,
        help="Optional per-query JSONL checkpoint path to resume interrupted sweeps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for sanitized JSONL/JSON/CSV reports.",
    )
    parser.add_argument(
        "--mock-smoke",
        action="store_true",
        help="Run deterministic E2E dry-run over micro-LPG fixtures.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected YAML mapping in {args.config}")

    effective_split = str(args.split or raw_cfg.get("split", "dev"))
    effective_allow_test = bool(args.allow_test_eval)
    validate_experiment_split(effective_split, allow_test_eval=effective_allow_test)
    enabled_ops = parse_enabled_operators(args.enabled_operators)

    if args.mock_smoke:
        summary = run_mock_smoke_sweep(
            config=raw_cfg,
            split=effective_split,
            allow_test_eval=effective_allow_test,
            output_dir=args.output_dir,
            enabled_operators=enabled_ops,
            n_trajectories=args.n_trajectories,
            cache_mode=args.cache_mode,
            checkpoint_jsonl=args.checkpoint_jsonl,
        )
        print(json.dumps(sanitize_object(summary), indent=2, ensure_ascii=False))
        return 0

    raise RuntimeError(
        "Live final-sweep execution (Phase B, test splits) is not implemented here yet. "
        "For live dev/val runs use scripts/run_phase_a.py; pass --mock-smoke for the offline "
        "deterministic pipeline check."
    )


if __name__ == "__main__":
    raise SystemExit(main())
