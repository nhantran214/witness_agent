#!/usr/bin/env bash
# Round 11 ast_repair_v5 on CypherBench dev (docs/round11_notes.md §6): Qwen3-14B on 942 unused questions (control
# live, treatment on a copy of its LLM cache), then the step-0 questions of Qwen3-32B and gpt-oss-20b. A run
# incomplete after one --resume retry stops the chain (exit 4). Starts after unit witness-r11g.
# Reports: artifacts/r11v5/*.md. Code frozen in artifacts/ab_src/r11v5.
# Run: systemd-run --user --unit=witness-r11v5 --working-directory=$PWD $PWD/scripts/r11v5.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r11hv || systemctl --user is-active --quiet witness-r11g; do sleep 30; done
exec 9>artifacts/.gpu_chain.lock; flock 9
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$PWD/artifacts/ab_src/r11v5
OUT=artifacts/r11v5; mkdir -p $OUT
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({(o['split'],o['query_id']) for o in map(json.loads,[l for l in (p.read_text().splitlines() if p.exists() else []) if l.strip()]) if o.get('method')=='witness_agent' and not o.get('error')}))" \
    artifacts/runs/$1/outcomes.jsonl
}
copy_cache() {
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run() {  # run NAME EXPECTED
  local try rc n
  for try in 1 2; do
    echo "=== $(date -Is) start $1 (try $try)"
    .venv/bin/python scripts/run_phase_a.py --config configs/experiments/$1.yaml \
      --run-dir artifacts/runs/$1 --start-vllm --resume >> artifacts/runs/$1.log 2>&1
    rc=$?; n=$(n_done "$1"); echo "=== $(date -Is) done $1 rc=$rc outcomes=$n"
    [[ $rc -eq 0 && $n -eq $2 ]] && return 0
  done
  echo "r11v5 stopped: $1 incomplete"; exit 4
}
report() {  # report OUTFILE BASES TREATS
  .venv/bin/python "$PYTHONPATH/_scripts/paired_report.py" cb "$2" "$3" --by-run > "$OUT/$1.md"
  echo "=== $(date -Is) report $1 rc=$?"
}
run r11v5_q14_base 942
copy_cache r11v5_q14_base r11v5_q14_v5; run r11v5_q14_v5 942
report q14_v5_vs_base r11v5_q14_base r11v5_q14_v5
echo "=== $(date -Is) model q14 finished"
copy_cache r11s0_q32_cb_def r11v5_q32_v5; run r11v5_q32_v5 300
report q32_v5_vs_base r11s0_q32_cb_def r11v5_q32_v5
copy_cache r11al_g20_cb r11v5_g20_v5; run r11v5_g20_v5 300
report g20_v5_vs_base r11al_g20_cb r11v5_g20_v5
report others_v5_vs_base r11s0_q32_cb_def,r11al_g20_cb r11v5_q32_v5,r11v5_g20_v5
echo "r11v5 done $(date -Is)"
