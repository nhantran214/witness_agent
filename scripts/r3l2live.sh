#!/usr/bin/env bash
# Round 3 L2 live A/B on STaRK val: auto_submit_b off/on, interleaved ABAB so wall time is
# compared under the same load. Fresh LLM caches (no replay). Code frozen in artifacts/ab_src/r3l2live.
# Run: systemd-run --user --unit=witness-r3l2live scripts/r3l2live.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in stark_base5 stark_l2_1 stark_base6 stark_l2_2; do
  echo "=== $(date -Is) start r3_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r3l2live .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r3_$run.yaml \
    --run-dir artifacts/runs/r3_$run --start-vllm --resume \
    > artifacts/runs/r3_$run.log 2>&1
  rc=$?
  echo "=== $(date -Is) done r3_$run rc=$rc"
done
echo "r3l2live chain done $(date -Is)"
