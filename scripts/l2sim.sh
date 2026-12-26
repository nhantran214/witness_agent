#!/usr/bin/env bash
# Round 3 L2 simulation: replay r3_stark_base1-4 from copies of their LLM caches with auto_submit_b on
# (code artifacts/ab_src/r3l2). Waits for the Q2 replay (witness-q2) to free the GPU and Neo4j.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-q2; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for i in 1 2 3 4; do
  echo "=== $(date -Is) start l2sim_$i"
  PYTHONPATH=$PWD/artifacts/ab_src/r3l2 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/l2sim_$i.yaml \
    --run-dir artifacts/runs/l2sim_$i --start-vllm --resume \
    > artifacts/runs/l2sim_$i.log 2>&1
  echo "=== $(date -Is) done l2sim_$i rc=$?"
done
echo "l2sim chain done $(date -Is)"
