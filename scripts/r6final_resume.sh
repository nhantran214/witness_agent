#!/usr/bin/env bash
# Round-6 final evaluation, CypherBench part resumed (docs/round6_notes.md §9): the first run was
# OOM-killed at 1,635/2,348 questions (one unbounded result in the movie graph). Resumes the same run dir
# (finished questions are skipped) with the code of round 6 plus the 200,000-row read cap
# (artifacts/ab_src/r6final_cap; every other new flag is off by default).
# Waits for the r7 chain (PID given as $1) and for any other runner of this user to exit.
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_PID="${1:-}"
while [[ -n "$WAIT_PID" ]] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
export PYTHONPATH="$PWD/artifacts/ab_src/r6final_cap"
echo "=== $(date -Is) r6final resume start"
./run_all.sh --benchmark cypherbench --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r6 --methods witness_agent
echo "r6final resume done $(date -Is) rc=$?"
