#!/usr/bin/env bash
# Round 2 group C1 A/B on STaRK val: waits for the r2ab and r2d chains, then runs c1, c1b
# (code artifacts/ab_src/r2c; controls r2ab_stark_ctl/ctl2).
# Run detached: systemd-run --user --unit=witness-r2c scripts/r2c.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r2ab || systemctl --user is-active --quiet witness-r2d; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in c1 c1b; do
  echo "=== $(date -Is) start r2c_stark_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r2c .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r2c_stark_$run.yaml \
    --run-dir artifacts/runs/r2c_stark_$run --start-vllm --resume \
    > artifacts/runs/r2c_stark_$run.log 2>&1
  echo "=== $(date -Is) done r2c_stark_$run rc=$?"
done
echo "r2c chain done $(date -Is)"
