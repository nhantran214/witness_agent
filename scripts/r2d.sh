#!/usr/bin/env bash
# Round 2 group D A/B on CB dev: waits for the r2ab chain, then runs d, d2 (code artifacts/ab_src/r2d).
# Run detached: systemd-run --user --unit=witness-r2d scripts/r2d.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r2ab; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in d d2; do
  echo "=== $(date -Is) start r2d_cb_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r2d .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r2d_cb_$run.yaml \
    --run-dir artifacts/runs/r2d_cb_$run --start-vllm --resume \
    > artifacts/runs/r2d_cb_$run.log 2>&1
  echo "=== $(date -Is) done r2d_cb_$run rc=$?"
done
echo "r2d chain done $(date -Is)"
