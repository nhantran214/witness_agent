#!/usr/bin/env bash
# Latency group 2 A/B on val/dev with qwen3_14b_awq_ab (docs/latency_group2.md).
# Baseline arm = group 1 ON (g1), treatment = group 1 + group 2 (g2). ABBA order so drifting
# load on the shared GPU affects both arms alike; each run starts its own vLLM and uses a fresh
# LLM cache. GPU use of every process is sampled each minute to explain drift.
# Run detached: systemd-run --user --unit=witness-latency-ab2 scripts/latency_ab2.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab2_gpu.log 2>&1 &
mon=$!
for run in stark_g1 stark_g2 cb_g2 cb_g1; do
  echo "=== $(date -Is) start latency_ab2_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab2_$run.yaml \
    --run-dir artifacts/runs/latency_ab2_$run --start-vllm --resume \
    > artifacts/runs/latency_ab2_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab2_$run rc=$?"
done
kill $mon
echo "latency ab2 chain done $(date -Is)"
