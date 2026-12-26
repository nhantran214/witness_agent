#!/usr/bin/env bash
# Ranking step 2 A/B on STaRK val (docs/quality_step1.md). Both arms run anchor_completion.
#   ctl: artifacts/ab_src/t2_ctl  old Tier-2 system message, no completion cap, top_m 15
#   new: artifacts/ab_src/t2_new  numbers-only system message, cap 25, top_m 25
# ABBA, 2 runs per arm; each run starts its own vLLM and uses a fresh LLM cache.
# Run detached: systemd-run --user --unit=witness-rank-ab1 scripts/rank_ab1.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
( while true; do
    echo "$(date -Is) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
    sleep 60
  done ) > artifacts/runs/rank_ab1_gpu.log 2>&1 &
mon=$!
for run in ctl new new2 ctl2; do
  case $run in ctl*) src=t2_ctl;; *) src=t2_new;; esac
  echo "=== $(date -Is) start rank_ab1_stark_$run ($src)"
  PYTHONPATH=$PWD/artifacts/ab_src/$src .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/rank_ab1_stark_$run.yaml \
    --run-dir artifacts/runs/rank_ab1_stark_$run --start-vllm --resume \
    > artifacts/runs/rank_ab1_stark_$run.log 2>&1
  echo "=== $(date -Is) done rank_ab1_stark_$run rc=$?"
done
kill $mon
echo "rank ab1 chain done $(date -Is)"
