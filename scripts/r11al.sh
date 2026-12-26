#!/usr/bin/env bash
# Round 11, field-name aliases (docs/round11_notes.md §3): gpt-oss-20b on the 300 CypherBench dev questions of
# r11s0_g20_cb_def, now with `target_*` / `dst_*` interchangeable. Waits for the running GPU chain (lock).
# Report: artifacts/r11s0/r11al_g20_cb_vs_def.md. Code frozen in artifacts/ab_src/r11al.
# Run: systemd-run --user --unit=witness-r11al --working-directory=$PWD $PWD/scripts/r11al.sh
set -uo pipefail
cd "$(dirname "$0")/.."
exec 9>artifacts/.gpu_chain.lock; flock 9
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$PWD/artifacts/ab_src/r11al
BASE=r11s0_g20_cb_def TREAT=r11al_g20_cb N=300
if [[ ! -e artifacts/cache/$TREAT.sqlite ]]; then
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$BASE.sqlite artifacts/cache/$TREAT.sqlite
fi
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({(o['split'],o['query_id']) for o in map(json.loads,[l for l in (p.read_text().splitlines() if p.exists() else []) if l.strip()]) if o.get('method')=='witness_agent' and not o.get('error')}))" \
    artifacts/runs/$1/outcomes.jsonl
}
for try in 1 2; do
  echo "=== $(date -Is) start $TREAT (try $try)"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/$TREAT.yaml \
    --run-dir artifacts/runs/$TREAT --start-vllm --resume >> artifacts/runs/$TREAT.log 2>&1
  rc=$?; n=$(n_done "$TREAT"); echo "=== $(date -Is) done $TREAT rc=$rc outcomes=$n"
  if [[ $rc -eq 0 && $n -eq $N ]]; then
    .venv/bin/python "$PYTHONPATH/_scripts/paired_report.py" cb $BASE $TREAT > artifacts/r11s0/${TREAT}_vs_def.md
    echo "=== $(date -Is) r11al report rc=$?"; exit 0
  fi
done
echo "r11al incomplete"; exit 4
