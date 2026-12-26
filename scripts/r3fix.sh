#!/usr/bin/env bash
# Round 3: L2 simulation v2 (l2simb_1-4) and the CB replay of the auto_submit rejection-budget fix
# (cbfix_rej_1-2), both from copies of the base runs' LLM caches (code artifacts/ab_src/r3l2b);
# then the Q4 dev runs (scripts/q4_eval.sh). Waits for the Q4 ingest chain to free GPU and Neo4j.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-q4ingest; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in l2simb_1 l2simb_2 l2simb_3 l2simb_4 cbfix_rej_1 cbfix_rej_2; do
  echo "=== $(date -Is) start $run"
  PYTHONPATH=$PWD/artifacts/ab_src/r3l2b .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$run.yaml --run-dir artifacts/runs/$run --start-vllm --resume \
    > artifacts/runs/$run.log 2>&1
  echo "=== $(date -Is) done $run rc=$?"
done
./scripts/q4_eval.sh
echo "r3fix chain done $(date -Is)"
