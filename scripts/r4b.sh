#!/usr/bin/env bash
# Round 4 batch 2 (docs/round4_notes.md §2). Waits for batch 1 (witness-r4), then CypherBench
# fresh-dev replays, each from a copy of the LLM cache of the run it is paired with:
#   cb4_shapeb{1,2}  shape_checks_v2 with the choice-regex fix          vs cb4_base{1,2}
#   cb4_sup{1,2}     ast_repair_v2 + superlative_one                    vs cb4_ast{1,2}
#   cb4_combo{1,2}   ast_repair_v2 + superlative_one + shape_checks_v2  vs cb4_sup{1,2}
# Code frozen in artifacts/ab_src/r4b. Run: systemd-run --user --unit=witness-r4b scripts/r4b.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r4; do sleep 60; done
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
for i in 1 2; do
  copy_cache cb4_base$i cb4_shapeb$i; run cb4_shapeb$i
  copy_cache cb4_ast$i cb4_sup$i;     run cb4_sup$i
  copy_cache cb4_sup$i cb4_combo$i;   run cb4_combo$i
done
echo "r4b chain done $(date -Is)"
