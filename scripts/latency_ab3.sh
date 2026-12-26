#!/usr/bin/env bash
# Latency group 3 A/B on val/dev (docs/latency_group3.md): n-gram speculative decoding.
# Both arms run group 1 ON; base = qwen3_14b_awq_ab, ngram = qwen3_14b_awq_ab_ngram. ABBA order so drifting
# load on the shared GPU affects both arms alike; each run starts its own vLLM and uses a fresh
# LLM cache. GPU use of every process is sampled each minute to explain drift.
# Run detached: systemd-run --user --unit=witness-latency-ab3 scripts/latency_ab3.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab3_gpu.log 2>&1 &
mon=$!
for run in stark_base stark_ngram cb_ngram cb_base; do
  echo "=== $(date -Is) start latency_ab3_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab3_$run.yaml \
    --run-dir artifacts/runs/latency_ab3_$run --start-vllm --resume \
    > artifacts/runs/latency_ab3_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab3_$run rc=$?"
done
kill $mon
echo "latency ab3 chain done $(date -Is)"
