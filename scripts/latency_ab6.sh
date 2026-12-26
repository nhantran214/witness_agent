#!/usr/bin/env bash
# Latency group 4b on val/dev (docs/latency_group4.md): group 4 without terse_submit, and a repeat of full g4 on CB.
# g4nt = group 1 + json_repair + clean_history (no terse_submit); cb_g4r repeats latency_ab5_cb_g4.
# Each run starts its own vLLM and uses a fresh LLM cache; GPU use is sampled each minute.
# Run detached: systemd-run --user --unit=witness-latency-ab6 scripts/latency_ab6.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab6_gpu.log 2>&1 &
mon=$!
for run in stark_g4nt cb_g4nt cb_g4r; do
  echo "=== $(date -Is) start latency_ab6_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab6_$run.yaml \
    --run-dir artifacts/runs/latency_ab6_$run --start-vllm --resume \
    > artifacts/runs/latency_ab6_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab6_$run rc=$?"
done
kill $mon
echo "latency ab6 chain done $(date -Is)"
