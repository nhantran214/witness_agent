#!/usr/bin/env bash
# Round 6c redo (docs/round6_notes.md §9.1): s6_t2tok_1 (Neo4j container clash, 12:35) and s5b_t2tok_1
# (lost the vLLM/Neo4j it had borrowed from r6final at 13:12; partial output kept as *.broken).
# Waits for the process given as $1 (witness-r6final-resume bash) and for any runner of this user.
# Code frozen in artifacts/ab_src/r7 (with the 200k-row cap). Run: systemd-run --user --unit=witness-r7redo scripts/r7_redo.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_PID="${1:-}"
while [[ -n "$WAIT_PID" ]] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
for pair in "s6_base1 s6_t2tok_1" "s5b_base1 s5b_t2tok_1"; do
  set -- $pair; copy_cache "$1" "$2"
  echo "=== $(date -Is) start $2"
  PYTHONPATH=$PWD/artifacts/ab_src/r7 .venv/bin/python scripts/run_phase_a.py \
    --config "configs/experiments/$2.yaml" --run-dir "artifacts/runs/$2" --start-vllm --resume \
    > "artifacts/runs/$2.log" 2>&1
  echo "=== $(date -Is) done $2 rc=$?"
done
echo "r7 redo done $(date -Is)"
