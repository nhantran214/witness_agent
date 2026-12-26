#!/usr/bin/env bash
# Latency group 1 A/B on val/dev with qwen3_14b_awq_ab (docs/latency_group1.md).
# ABBA order (STaRK: base then g1; CypherBench: g1 then base) so drifting load on the shared
# GPU affects both arms alike. Each run starts its own vLLM and uses a fresh LLM cache.
# Run detached: systemd-run --user --unit=witness-latency-ab scripts/latency_ab.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in stark_base stark_g1 cb_g1 cb_base; do
  echo "=== $(date -Is) start latency_ab_$run"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/latency_ab_$run.yaml \
    --run-dir artifacts/runs/latency_ab_$run --start-vllm --resume \
    > artifacts/runs/latency_ab_$run.log 2>&1
  echo "=== $(date -Is) done latency_ab_$run rc=$?"
done
echo "latency ab chain done $(date -Is)"
