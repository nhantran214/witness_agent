#!/usr/bin/env bash
# Latency group 3 K sweep on val/dev (docs/latency_group3.md): n-gram drafts K=2,3,5 vs no spec decode.
# All arms run group 1 ON and differ only in the vLLM profile. Mirrored order (STaRK base,k2,k3,k5; CB k5,k3,k2,base) so drifting
# load on the shared GPU affects both arms alike; each run starts its own vLLM and uses a fresh
# LLM cache. GPU use of every process is sampled each minute to explain drift.
# Run detached: systemd-run --user --unit=witness-latency-ab4 scripts/latency_ab4.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab4_gpu.log 2>&1 &
mon=$!
for run in stark_base stark_k2 stark_k3 stark_k5 cb_k5 cb_k3 cb_k2 cb_base; do
  echo "=== $(date -Is) start latency_ab4_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab4_$run.yaml \
    --run-dir artifacts/runs/latency_ab4_$run --start-vllm --resume \
    > artifacts/runs/latency_ab4_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab4_$run rc=$?"
done
kill $mon
echo "latency ab4 chain done $(date -Is)"
