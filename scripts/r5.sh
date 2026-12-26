#!/usr/bin/env bash
# Round 5 (docs/round4_notes.md §8): question_search_k (hướng 1) and tier2_focus_top (hướng 2) on
# two fresh STaRK val slices. Per slice: one live baseline, then three cache replays of it
# (qs, focus, both): the tool loop replays exactly; only the closure's new calls run live.
# Code frozen in artifacts/ab_src/r5. Run: systemd-run --user --unit=witness-r5 scripts/r5.sh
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
slice() {  # slice PREFIX
  run $1_base1
  for arm in qs1 focus1 both1; do copy_cache $1_base1 $1_$arm; run $1_$arm; done
}
slice s5
# Fourth slice excludes the third one's questions too.
PYTHONPATH=src .venv/bin/python - <<'PY'
import json
from pathlib import Path
from witness_rag.runtime.query_sets import read_query_id_file
ex = sorted(read_query_id_file(Path("configs/query_sets/stark_prime_val_r5_exclude.txt")), key=int)
s5 = [json.loads(l)["query_id"] for l in open("artifacts/runs/s5_base1/outcomes.jsonl")]
Path("configs/query_sets/stark_prime_val_r5b_exclude.txt").write_text(
    "# Round 5: the r5 exclude list plus the 300 questions of s5_*.\n"
    + "\n".join(dict.fromkeys(ex + s5)) + "\n")
PY
slice s5b
echo "r5 chain done $(date -Is)"
