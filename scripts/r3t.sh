#!/usr/bin/env bash
# Round 3 A/B treatment arm (P1+L1+Q1), two runs per benchmark; controls r3_*_base{,2}.
# Run after r3base; compare pooled with scripts r2_report.py (load-independent measures too).
# Code frozen in artifacts/ab_src/r3t. Run: systemd-run --user --unit=witness-r3t scripts/r3t.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in stark_t cb_t stark_t2 cb_t2; do
  echo "=== $(date -Is) start r3_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/r3t .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/r3_$run.yaml \
    --run-dir artifacts/runs/r3_$run --start-vllm --resume \
    > artifacts/runs/r3_$run.log 2>&1
  echo "=== $(date -Is) done r3_$run rc=$?"
done
echo "r3t chain done $(date -Is)"
