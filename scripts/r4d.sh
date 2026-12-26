#!/usr/bin/env bash
# Round 4 batch 4 (docs/round4_notes.md §4): ast_repair_v2 + superlative_one on a second fresh
# CypherBench dev slice (150 each of art/soccer/terrorist_attack, disjoint from cb4_*):
# cb4b_base1 live, then cb4b_win1 replayed from a copy of its LLM cache. Waits for batches 1-3.
# Code frozen in artifacts/ab_src/r4b. Run: systemd-run --user --unit=witness-r4d scripts/r4d.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r4 || systemctl --user is-active --quiet witness-r4b \
  || systemctl --user is-active --quiet witness-r4c; do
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
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run cb4b_base1
copy_cache cb4b_base1 cb4b_win1; run cb4b_win1
echo "r4d chain done $(date -Is)"
