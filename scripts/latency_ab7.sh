#!/usr/bin/env bash
# Latency group 5 A/B on STaRK val (docs/latency_group5.md): pre_ground_anchors.
# base = group 1 + json_repair + clean_history; g5 adds pre_ground_anchors (REGIME_B only, so
# CypherBench, all REGIME_A, is unaffected). Each arm runs twice in ABBA order; each run starts
# its own vLLM and uses a fresh LLM cache; GPU use is sampled each minute.
# Run detached: systemd-run --user --unit=witness-latency-ab7 scripts/latency_ab7.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/latency_ab7_gpu.log 2>&1 &
mon=$!
for run in stark_base stark_g5 stark_g52 stark_base2; do
  echo "=== $(date -Is) start latency_ab7_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab7_$run.yaml \
    --run-dir artifacts/runs/latency_ab7_$run --start-vllm --resume \
    > artifacts/runs/latency_ab7_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab7_$run rc=$?"
done
kill $mon
echo "latency ab7 chain done $(date -Is)"
