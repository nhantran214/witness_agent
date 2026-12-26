#!/usr/bin/env bash
# Round-4 final evaluation (docs/round4_notes.md §5-6): witness agent only, full STaRK-PRIME test
# then full CypherBench test, Qwen3-14B-AWQ, full_* configs with the round-4 defaults
# (ast_repair_v2, superlative_one, schema_path_hints). LLM caches are copies of the round-3 test
# caches, so each question replays round 3 until a round-4 change first alters a prompt/result.
# Code frozen in artifacts/ab_src/r4final. Results: artifacts/runs/full_*_qwen3_14b_awq_r4/.
# Run: systemd-run --user --unit=witness-r4final scripts/r4final.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/artifacts/ab_src/r4final"
echo "=== $(date -Is) r4final start"
./run_all.sh --benchmark all --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r4 --methods witness_agent
rc=$?
echo "r4final chain done $(date -Is) rc=$rc"
