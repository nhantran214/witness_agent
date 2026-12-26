#!/usr/bin/env bash
# Round 3 A/B treatment arm L1b (submit_early_stop) + Q1, two STaRK val runs; controls
# r3_stark_base{,2}. CB is not run: both flags act on Regime B only.
# Code frozen in artifacts/ab_src/r3e. Run: systemd-run --user --unit=witness-r3e scripts/r3e.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in stark_e stark_e2; do
  echo "=== $(date -Is) start r3_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r3e .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r3_$run.yaml \
    --run-dir artifacts/runs/r3_$run --start-vllm --resume \
    > artifacts/runs/r3_$run.log 2>&1
  echo "=== $(date -Is) done r3_$run rc=$?"
done
echo "r3e chain done $(date -Is)"
