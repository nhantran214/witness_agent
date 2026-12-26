#!/usr/bin/env bash
# Round 6b/6c (docs/round6_notes.md §7-8), after the round-6 test run (witness-r6final):
#  - STaRK: Tier-2 prompt budget 8192 (t2tok) and 8192 + top_m 40 (t2m40), cache replays of seven val
#    baselines (only the Tier-2 call runs live; one call per question as before).
#  - CypherBench: ast_repair_v4 on a fresh dev slice (cb7: live control, then replay) and design-set replays.
# Code frozen in artifacts/ab_src/r7. Run: systemd-run --user --unit=witness-r7 scripts/r7.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active -q witness-r6final; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run() {
  echo "=== $(date -Is) start $1"
  PYTHONPATH=$PWD/artifacts/ab_src/r7 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
    > artifacts/runs/$1.log 2>&1
  local rc=$?; echo "=== $(date -Is) done $1 rc=$rc"
}
replay() { copy_cache $1 $2; run $2; }
# STaRK Tier-2 budget (held-out-style slices first).
for b in s6 s5 s5b; do
  replay ${b}_base1 ${b}_t2tok_1
  replay ${b}_base1 ${b}_t2m40_1
done
for b in s4 s4b; do for i in 1 2; do
  replay ${b}_base$i ${b}_t2tok_$i
  replay ${b}_base$i ${b}_t2m40_$i
done; done
# CypherBench ast_repair_v4.
run cb7_base1
replay cb7_base1 cb7_v4
for b in cb6 cb4_sup1 cb4_sup2 cb4b_win1; do replay ${b}_v3 ${b}_v4; done
echo "r7 chain done $(date -Is)"
