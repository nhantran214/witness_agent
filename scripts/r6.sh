#!/usr/bin/env bash
# Round 6 (docs/round6_notes.md): hướng A = ast_repair_v3 (CypherBench), hướng B = gazetteer_anchors (STaRK).
# Fresh slices first: one live control at current defaults, then a cache replay of it with the flag on (the tool
# loop replays exactly; only calls whose prompt changed run live). Then design-set replays of earlier runs.
# Code frozen in artifacts/ab_src/r6. Run: systemd-run --user --unit=witness-r6 scripts/r6.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run() {
  echo "=== $(date -Is) start $1"
  PYTHONPATH=$PWD/artifacts/ab_src/r6 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
    > artifacts/runs/$1.log 2>&1
  local rc=$?; echo "=== $(date -Is) done $1 rc=$rc"
}
replay() {  # replay BASE ARM
  copy_cache $1 $2; run $2
}
# Fresh slices (unbiased estimates).
run cb6_base1
replay cb6_base1 cb6_v3
run s6_base1
replay s6_base1 s6_gaz1
# Design-set replays (rules/gazetteer were designed from these runs' failures).
replay s5_base1 s5_gaz1
replay s5b_base1 s5b_gaz1
replay cb4_sup1 cb4_sup1_v3
replay cb4_sup2 cb4_sup2_v3
replay cb4b_win1 cb4b_win1_v3
replay s4_base1 s4_gaz1
replay s4_base2 s4_gaz2
replay s4b_base1 s4b_gaz1
replay s4b_base2 s4b_gaz2
echo "r6 chain done $(date -Is)"
