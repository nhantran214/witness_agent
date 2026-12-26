#!/usr/bin/env bash
# Round 3 Q4: baseline (code defaults) on 150 dev questions of each newly ingested CypherBench
# train-split graph. Waits for the ingest chain (witness-q4ingest). Code: artifacts/ab_src/q4.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-q4ingest; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for g in art soccer biology; do
  if [ ! -f artifacts/cypherbench_$g/manifest.json ]; then echo "skip $g: not sealed"; continue; fi
  echo "=== $(date -Is) start q4_cb_$g"
  PYTHONPATH=$PWD/artifacts/ab_src/q4 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/q4_cb_$g.yaml \
    --run-dir artifacts/runs/q4_cb_$g --start-vllm --resume \
    > artifacts/runs/q4_cb_$g.log 2>&1
  echo "=== $(date -Is) done q4_cb_$g rc=$?"
done
echo "q4 eval chain done $(date -Is)"
