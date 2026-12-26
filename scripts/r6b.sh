#!/usr/bin/env bash
# Round 6 hướng B' (docs/round6_notes.md §3): gazetteer anchors bound to a clause only. Cache replays of the
# s5/s5b/s6 live baselines. Waits for witness-r6 to finish (one vLLM at a time).
# Code frozen in artifacts/ab_src/r6b. Run: systemd-run --user --unit=witness-r6b scripts/r6b.sh
cd "$(dirname "$0")/.."
while systemctl --user is-active -q witness-r6; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run() {
  echo "=== $(date -Is) start $1"
  PYTHONPATH=$PWD/artifacts/ab_src/r6b .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
    > artifacts/runs/$1.log 2>&1
  local rc=$?; echo "=== $(date -Is) done $1 rc=$rc"
}
replay() { copy_cache $1 $2; run $2; }
replay s5_base1 s5_gazb1
replay s5b_base1 s5b_gazb1
replay s6_base1 s6_gazb1
echo "r6b chain done $(date -Is)"
