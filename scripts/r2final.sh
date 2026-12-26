#!/usr/bin/env bash
# Round-2 final evaluation (docs/plans/2026-12-17-quality-latency-round2-plan.md): witness agent only,
# full STaRK-PRIME test then full CypherBench test, Qwen3-14B-AWQ, final full_* configs.
# Code frozen in artifacts/ab_src/final. Results: artifacts/runs/full_*_qwen3_14b_awq_r2/.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/artifacts/ab_src/final"
echo "=== $(date -Is) r2final start"
./run_all.sh --benchmark all --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r2 --methods witness_agent
echo "r2final chain done $(date -Is) rc=$?"
