#!/usr/bin/env bash
# Round 3 Q4: replay CB dev runs (art, soccer, terrorist_attack x2) from cache copies with
# distinct_by_node on (code artifacts/ab_src/q4dbn).
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in dbn_art dbn_soccer dbn_ta1 dbn_ta2; do
  echo "=== $(date -Is) start $run"
  PYTHONPATH=$PWD/artifacts/ab_src/q4dbn .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$run.yaml --run-dir artifacts/runs/$run --start-vllm --resume \
    > artifacts/runs/$run.log 2>&1
  rc=$?; echo "=== $(date -Is) done $run rc=$rc"
done
echo "q4dbn chain done $(date -Is)"
