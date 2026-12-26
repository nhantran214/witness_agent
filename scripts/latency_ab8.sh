#!/usr/bin/env bash
# Latency group 5b A/B on STaRK val (docs/latency_group5.md): pre_ground_anchors shown as tool-call turns,
# against base (group 1 + json_repair + clean_history, ngram K=3) and orig (the full-eval config of
# docs/Kết quả Witness Agent.pdf, no spec decode). Each arm runs twice (ABCCBA); each run starts
# its own vLLM and uses a fresh LLM cache; GPU use is sampled each minute.
# Run detached: systemd-run --user --unit=witness-latency-ab8 scripts/latency_ab8.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab8_gpu.log 2>&1 &
mon=$!
for run in stark_orig stark_base stark_g5f stark_g5f2 stark_base2 stark_orig2; do
  echo "=== $(date -Is) start latency_ab8_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab8_$run.yaml \
    --run-dir artifacts/runs/latency_ab8_$run --start-vllm --resume \
    > artifacts/runs/latency_ab8_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab8_$run rc=$?"
done
kill $mon
echo "latency ab7 chain done $(date -Is)"
