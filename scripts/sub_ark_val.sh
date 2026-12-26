#!/usr/bin/env bash
# ARK port, 300 STaRK-PRIME val questions with Qwen3-8B (published: 18.37 hit@1 on test) and Qwen3-14B.
# Run: systemd-run --user --unit=witness-sub-ark-val --working-directory=$PWD $PWD/scripts/sub_ark_val.sh
set -uo pipefail
cd "$(dirname "$0")/.."
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH LD_LIBRARY_PATH=/home/ai/anaconda3/lib PYTHONPATH=$PWD/artifacts/ab_src/sub_ark
for m in q8 q14; do
  echo "=== $(date -Is) start $m"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/submission/ark_val_$m.yaml --start-vllm --resume >> artifacts/submission/ark_val_$m.log 2>&1
  echo "=== $(date -Is) done $m rc=$?"
done
