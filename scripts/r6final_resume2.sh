#!/usr/bin/env bash
# Round-6 final evaluation, CypherBench part, second resume (docs/round6_notes.md §10).
# The first resume was stopped by the memory watchdog at 16.5 GB on the same movie question as the
# first OOM: the Regime A witness join multiplied paths in Python (the 200k-row read cap did not
# reach it), and that cap also cut the mention linker's name index. Code frozen in
# artifacts/ab_src/r6final_fix = round 6 + bounded witness join + name index past the cap +
# optimality re-run tolerant of Neo4j's budget (every new flag off, as in r6final).
# The 9 movie questions of the first resume (truncated name index) were removed and run again.
# One process per graph. Run: systemd-run --user --unit=witness-r6final-resume2 scripts/r6final_resume2.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export PYTHONPATH="$PWD/artifacts/ab_src/r6final_fix"
RUN_DIR=artifacts/runs/full_cypherbench_test_qwen3_14b_awq_r6
for split in cypherbench_movie_test cypherbench_nba_test cypherbench_politics_test; do
  echo "=== $(date -Is) start $split"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/full_cypherbench_test.yaml \
    --model-profile qwen3_14b_awq_ab --run-dir "$RUN_DIR" --allow-test-eval --start-vllm --resume \
    --methods witness_agent --splits "$split" >> "$RUN_DIR/run.log" 2>&1
  echo "=== $(date -Is) done $split rc=$?"
done
.venv/bin/python scripts/collect_results.py >/dev/null
echo "r6final resume2 done $(date -Is)"
