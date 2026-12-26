#!/usr/bin/env bash
# Round 4 batch 1 (docs/plans/2026-12-19-round4-plan.md, results in docs/round4_notes.md).
# Waits for the round-3 final test evaluation, then:
#   CB fresh dev slice: cb4_base1, cb4_base2 (live), then replays from copies of their LLM caches
#   with ast_repair_v2 (cb4_ast{1,2}) and shape_checks_v2 (cb4_shape{1,2});
#   STaRK fresh val slice, interleaved ABAB: s4_base1, s4_q3_1, s4_base2, s4_q3_2 (schema_path_hints).
# Code frozen in artifacts/ab_src/r4. Run: systemd-run --user --unit=witness-r4 scripts/r4.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r3final; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
run() {
  echo "=== $(date -Is) start $1"
  PYTHONPATH=$PWD/artifacts/ab_src/r4 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
    > artifacts/runs/$1.log 2>&1
  local rc=$?; echo "=== $(date -Is) done $1 rc=$rc"
}
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run cb4_base1
run cb4_base2
for i in 1 2; do
  copy_cache cb4_base$i cb4_ast$i;   run cb4_ast$i
  copy_cache cb4_base$i cb4_shape$i; run cb4_shape$i
done
for r in s4_base1 s4_q3_1 s4_base2 s4_q3_2; do run $r; done
echo "r4 chain done $(date -Is)"
