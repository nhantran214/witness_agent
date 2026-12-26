#!/usr/bin/env bash
# Round 3 baseline (val/dev): the code defaults since 2026-12-18, two runs per benchmark
# (ABAB-free: same arm twice, gives run-to-run noise and controls for round-3 A/B).
# Code frozen in artifacts/ab_src/r3. Run: systemd-run --user --unit=witness-r3base scripts/r3base.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in stark_base cb_base stark_base2 cb_base2; do
  echo "=== $(date -Is) start r3_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r3 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r3_$run.yaml \
    --run-dir artifacts/runs/r3_$run --start-vllm --resume \
    > artifacts/runs/r3_$run.log 2>&1
  echo "=== $(date -Is) done r3_$run rc=$?"
done
echo "r3base chain done $(date -Is)"
