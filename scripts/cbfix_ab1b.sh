#!/usr/bin/env bash
# CypherBench dev, 2 more fix arms (fixb, fixb2) after the first A/B (scripts/cbfix_ab1.sh) showed
# that `compare` compiled to a disconnected MATCH the sandbox rejects as a CartesianProduct.
# Code: artifacts/ab_src/cbfix_new2 (single label MATCH + WITH; explicit op mapping in the prompt).
# Compared against the ctl/ctl2 runs of cbfix_ab1 (same config, same 200 queries).
# Run detached: systemd-run --user --unit=witness-cbfix-ab1b scripts/cbfix_ab1b.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for run in fixb fixb2; do
  echo "=== $(date -Is) start cbfix_ab1_cb_$run"
  PYTHONPATH=$PWD/artifacts/ab_src/cbfix_new2 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/cbfix_ab1_cb_$run.yaml \
    --run-dir artifacts/runs/cbfix_ab1_cb_$run --start-vllm --resume \
    > artifacts/runs/cbfix_ab1_cb_$run.log 2>&1
  echo "=== $(date -Is) done cbfix_ab1_cb_$run rc=$?"
done
echo "cbfix ab1b chain done $(date -Is)"
