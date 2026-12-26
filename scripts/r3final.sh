#!/usr/bin/env bash
# Round-3 final evaluation (docs/round3_analysis.md §13): witness agent only, full STaRK-PRIME test
# then full CypherBench test, Qwen3-14B-AWQ, full_* configs with the round-3 defaults
# (distinct_by_node, auto_submit_b, auto-submit rejection-budget fix). Fresh LLM caches.
# Code frozen in artifacts/ab_src/r3final. Results: artifacts/runs/full_*_qwen3_14b_awq_r3/.
# Run: systemd-run --user --unit=witness-r3final scripts/r3final.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/artifacts/ab_src/r3final"
echo "=== $(date -Is) r3final start"
./run_all.sh --benchmark all --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r3 --methods witness_agent
rc=$?
echo "r3final chain done $(date -Is) rc=$rc"
