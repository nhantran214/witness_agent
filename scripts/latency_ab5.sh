#!/usr/bin/env bash
# Latency group 4 A/B on val/dev (docs/latency_group4.md): json_repair + clean_history + terse_submit.
# Both arms run group 1 ON on qwen3_14b_awq_ab_ngram_k3; g4 adds the group 4 flags. ABBA order so drifting
# load on the shared GPU affects both arms alike; each run starts its own vLLM and uses a fresh
# LLM cache. GPU use of every process is sampled each minute to explain drift.
# Run detached: systemd-run --user --unit=witness-latency-ab5 scripts/latency_ab5.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab5_gpu.log 2>&1 &
mon=$!
for run in stark_base stark_g4 cb_g4 cb_base; do
  echo "=== $(date -Is) start latency_ab5_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab5_$run.yaml \
    --run-dir artifacts/runs/latency_ab5_$run --start-vllm --resume \
    > artifacts/runs/latency_ab5_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab5_$run rc=$?"
done
kill $mon
echo "latency ab5 chain done $(date -Is)"
