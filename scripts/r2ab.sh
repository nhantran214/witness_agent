#!/usr/bin/env bash
# Round 2 group B A/B (docs/plans/2026-12-17-quality-latency-round2-plan.md), val/dev only.
# ctl = current standard config; r2 = + round-2 flags. Both arms run the frozen code
# artifacts/ab_src/r2. ABBA per benchmark; each run starts its own vLLM, fresh LLM cache.
# Run detached: systemd-run --user --unit=witness-r2ab scripts/r2ab.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/r2ab_gpu.log 2>&1 &
mon=$!
for run in stark_ctl stark_r2 stark_r2b stark_ctl2 cb_ctl cb_r2 cb_r2b cb_ctl2; do
  echo "=== $(date -Is) start r2ab_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r2 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r2ab_$run.yaml \
    --run-dir artifacts/runs/r2ab_$run --start-vllm --resume \
    > artifacts/runs/r2ab_$run.log 2>&1
  echo "=== $(date -Is) done r2ab_$run rc=$?"
done
kill $mon
echo "r2ab chain done $(date -Is)"
