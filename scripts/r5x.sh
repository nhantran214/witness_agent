#!/usr/bin/env bash
# Round 5 extra (docs/round4_notes.md §8.2): tier2_focus_top=5 replayed on the four round-4
# STaRK val baselines (s4_base{1,2}, s4b_base{1,2}; 600 questions x 2 live runs = 1,200 pairs).
# Code frozen in artifacts/ab_src/r5. Run: systemd-run --user --unit=witness-r5x scripts/r5x.sh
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
  PYTHONPATH=$PWD/artifacts/ab_src/r5 .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
    > artifacts/runs/$1.log 2>&1
  local rc=$?; echo "=== $(date -Is) done $1 rc=$rc"
}
for b in s4_base1 s4_base2 s4b_base1 s4b_base2; do
  n=${b/base/focus}; copy_cache $b $n; run $n
done
echo "r5x chain done $(date -Is)"
