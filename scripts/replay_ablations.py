#!/usr/bin/env python3
"""Zero-LLM, Zero-Neo4j Offline Ablation Replay CLI (U8, R10, R12, R14).

Replays persisted `RetrievalTrace` JSONL (plus optional `gold_references.jsonl`) strictly inside
`NetworkIsolationGuard` across all 4 witness variants (`full_trace`, `pcst`, `coarse`,
`fine_grained`) and exports secret-sanitized JSON + CSV summary tables with git_sha,
db_snapshot_id, model_id, and Holm-Bonferroni statistical comparisons.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from witness_rag.contracts.clauses import DomainId
from witness_rag.contracts.sanitizer import sanitize_object, sanitize_text
from witness_rag.eval.gold_provenance import load_gold_references_jsonl
from witness_rag.eval.offline_replay import (
    ALL_ABLATION_VARIANTS,
    OfflineReplayReport,
    export_replay_report_csv,
    export_replay_report_json,
    load_retrieval_traces_jsonl,
    replay_offline_ablations,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_stark_answers_json(path: Path) -> dict[str, tuple[DomainId, ...]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object mapping query_id -> answer_ids in {path}")
    return {str(k): tuple(v) for k, v in raw.items()}


def run_replay_cli(
    *,
    traces_jsonl: Path,
    output_dir: Path,
    gold_refs_jsonl: Path | None = None,
    stark_answers_json: Path | None = None,
    db_snapshot_id: str | None = None,
    model_id: str = "offline-replay",
    randomization_resamples: int = 10_000,
) -> tuple[OfflineReplayReport, dict[str, Path]]:
    """Run zero-LLM / zero-Neo4j offline ablation replay and export sanitized artifacts."""
    traces = load_retrieval_traces_jsonl(traces_jsonl)
    gold_refs = (
        load_gold_references_jsonl(
            gold_refs_jsonl,
            expected_db_snapshot_id=db_snapshot_id,
        )
        if gold_refs_jsonl is not None
        else None
    )
    stark_answers = (
        _load_stark_answers_json(stark_answers_json) if stark_answers_json is not None else None
    )

    report = replay_offline_ablations(
        traces,
        expected_db_snapshot_id=db_snapshot_id,
        gold_references=gold_refs,
        stark_answers_by_qid=stark_answers,
        variants=ALL_ABLATION_VARIANTS,
        randomization_resamples=randomization_resamples,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "replay_summary.json"
    csv_path = output_dir / "replay_summary.csv"
    meta_path = output_dir / "replay_metadata.json"

    export_replay_report_json(report, json_path)
    export_replay_report_csv(report, csv_path)

    metadata: dict[str, Any] = {
        "git_sha": _git_sha(),
        "db_snapshot_id": report.db_snapshot_id,
        "model_id": model_id,
        "total_traces": report.total_traces,
        "variants": list(report.variants.keys()),
        "summary_json": str(json_path),
        "summary_csv": str(csv_path),
    }
    safe_meta = sanitize_object(metadata)
    meta_path.write_text(
        sanitize_text(json.dumps(safe_meta, indent=2, ensure_ascii=False, sort_keys=True)) + "\n",
        encoding="utf-8",
    )
    return report, {
        "summary_json": json_path,
        "summary_csv": csv_path,
        "metadata_json": meta_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay persisted RetrievalTraces across 4 ablation variants (0 LLM, 0 Neo4j)."
    )
    parser.add_argument("--traces-jsonl", type=Path, required=True)
    parser.add_argument("--gold-refs-jsonl", type=Path, default=None)
    parser.add_argument("--stark-answers-json", type=Path, default=None)
    parser.add_argument("--db-snapshot-id", type=str, default=None)
    parser.add_argument("--model-id", type=str, default="offline-replay")
    parser.add_argument("--randomization-resamples", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report, paths = run_replay_cli(
        traces_jsonl=args.traces_jsonl,
        output_dir=args.output_dir,
        gold_refs_jsonl=args.gold_refs_jsonl,
        stark_answers_json=args.stark_answers_json,
        db_snapshot_id=args.db_snapshot_id,
        model_id=args.model_id,
        randomization_resamples=args.randomization_resamples,
    )
    payload = sanitize_object(
        {
            "db_snapshot_id": report.db_snapshot_id,
            "total_traces": report.total_traces,
            "variants": {
                k: {
                    "mean_witness_nodes": round(v.mean_witness_nodes, 3),
                    "mean_context_tokens": round(v.mean_context_tokens, 2),
                    "minimality_pass_rate": round(v.minimality_pass_rate, 4),
                    "mean_compression_ratio": round(v.mean_compression_ratio, 4),
                }
                for k, v in report.variants.items()
            },
            "artifacts": {k: str(v) for k, v in paths.items()},
        }
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
