#!/usr/bin/env python3
"""Phase A: witness agent vs same-backbone baselines on dev/val slices (local LLM).

Example:
    set -a; . ./.env; set +a
    python scripts/run_phase_a.py --start-vllm --limit-per-split 20
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from witness_rag.runtime.experiment import load_phase_a_config, run_phase_a


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_a_dev.yaml"))
    parser.add_argument("--start-vllm", action="store_true", help="Launch/stop local vLLM.")
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        choices=("witness_agent", "hybrid_rag", "freeform_cypher", "ark_style_agent"),
    )
    parser.add_argument(
        "--allow-test-eval",
        action="store_true",
        help="Required for held-out test splits/graphs (never during Phase A tuning).",
    )
    args = parser.parse_args(argv)
    summary = run_phase_a(
        load_phase_a_config(args.config),
        start_vllm=args.start_vllm,
        limit_per_split=args.limit_per_split,
        allow_test_eval=args.allow_test_eval,
        methods=args.methods,
    )
    print(json.dumps(summary["metrics"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
