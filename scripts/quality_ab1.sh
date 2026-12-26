#!/usr/bin/env bash
# Quality step 1 A/B on STaRK val (docs/quality_step1.md): anchor_completion (comp) vs the current
# configuration (ctl), both without spec decode. ABBA, 2 runs per arm; each run starts its own
# vLLM and uses a fresh LLM cache; GPU use is sampled each minute.
# Run detached: systemd-run --user --unit=witness-quality-ab1 scripts/quality_ab1.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/quality_ab1_gpu.log 2>&1 &
mon=$!
for run in stark_ctl stark_comp stark_comp2 stark_ctl2; do
  echo "=== $(date -Is) start quality_ab1_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/quality_ab1_$run.yaml \
    --run-dir artifacts/runs/quality_ab1_$run --start-vllm --resume \
    > artifacts/runs/quality_ab1_$run.log 2>&1
  echo "=== $(date -Is) done quality_ab1_$run rc=$?"
done
kill $mon
echo "quality ab1 chain done $(date -Is)"
