#!/usr/bin/env bash
# Round 3 extra controls: r3_stark_base3/4 (baseline code artifacts/ab_src/r3), after witness-r3f.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r3f; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in stark_base3 stark_base4; do
  echo "=== $(date -Is) start r3_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r3 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r3_$run.yaml \
    --run-dir artifacts/runs/r3_$run --start-vllm --resume \
    > artifacts/runs/r3_$run.log 2>&1
  echo "=== $(date -Is) done r3_$run rc=$?"
done
echo "r3c chain done $(date -Is)"
