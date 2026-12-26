#!/usr/bin/env bash
# Round 4 batch 3 (docs/round4_notes.md §3): schema_path_hints on a second fresh STaRK val
# slice (300 questions disjoint from s4_*), interleaved ABAB. Waits for batch 2 (witness-r4b).
# Code frozen in artifacts/ab_src/r4b. Run: systemd-run --user --unit=witness-r4c scripts/r4c.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r4 || systemctl --user is-active --quiet witness-r4b; do
  sleep 60
done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
run() {
  echo "=== $(date -Is) start $1"
  PYTHONPATH=$PWD/artifacts/ab_src/r4b .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
    > artifacts/runs/$1.log 2>&1
  local rc=$?; echo "=== $(date -Is) done $1 rc=$rc"
}
for r in s4b_base1 s4b_q3_1 s4b_base2 s4b_q3_2; do run $r; done
echo "r4c chain done $(date -Is)"
