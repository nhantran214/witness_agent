#!/usr/bin/env python3
"""Run the witness agent and same-backbone baselines on benchmark splits (local or API LLM).

Examples:
    set -a; . ./.env; set +a
    python scripts/run_phase_a.py --config configs/experiments/phase_a_dev.yaml --start-vllm
    python scripts/run_phase_a.py --config configs/experiments/full_stark_prime_test.yaml \
        --start-vllm --allow-test-eval --resume
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from witness_rag.runtime.experiment import ALL_METHODS, load_phase_a_config, run_phase_a


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_a_dev.yaml"))
    parser.add_argument("--start-vllm", action="store_true", help="Launch/stop local vLLM.")
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS)
    parser.add_argument("--splits", nargs="+", default=None, help="Only these split names.")
    parser.add_argument(
        "--model-profile", default=None, help="Override model_profile (configs/models.yaml)."
    )
    parser.add_argument("--run-dir", default=None, help="Override run_dir.")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent queries/method.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep outcomes.jsonl and skip queries already done (crashed ones are re-run).",
    )
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Required for held-out test splits/graphs (never while tuning).",
    )
    args = parser.parse_args(argv)
    cfg = load_phase_a_config(args.config)
    overrides = {
        k: v
        for k, v in (
            ("model_profile", args.model_profile),
            ("run_dir", args.run_dir),
            ("workers", args.workers),
        )
        if v is not None
    }
    if overrides:
        cfg = cfg.model_validate({**cfg.model_dump(), **overrides})
    summary = run_phase_a(
        cfg,
        start_vllm=args.start_vllm,
        limit_per_split=args.limit_per_split,
        allow_test_eval=args.allow_test_eval,
        methods=args.methods,
        resume=args.resume,
        split_names=args.splits,
    )
    print(json.dumps(summary["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
