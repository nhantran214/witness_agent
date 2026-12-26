#!/usr/bin/env bash
# Round 11 step 0 (docs/round11_notes.md §1): do the defaults tuned on Qwen3-14B carry over to gpt-oss-20b,
# Qwen3-32B and Llama-3.1-8B? Per model: CypherBench dev def / old (not Llama, whose EX is ~0), then STaRK
# train def / nok / old.
# nok and old run on a copy of def's LLM cache. Any run incomplete after one --resume retry stops the chain (exit 4).
# Reports: artifacts/r11s0/*.md. Code frozen in artifacts/ab_src/r11s0.
# Run: systemd-run --user --unit=witness-r11s0 scripts/r11s0.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/r11s0
OUT=artifacts/r11s0
mkdir -p $OUT
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({(o['split'],o['query_id']) for o in map(json.loads,[l for l in (p.read_text().splitlines() if p.exists() else []) if l.strip()]) if o.get('method')=='witness_agent' and not o.get('error')}))" \
    artifacts/runs/$1/outcomes.jsonl
}
run() {  # run NAME EXPECTED
  local try rc n
  for try in 1 2; do
    echo "=== $(date -Is) start $1 (try $try)"
    PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
      --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
      >> artifacts/runs/$1.log 2>&1
    rc=$?; n=$(n_done "$1"); echo "=== $(date -Is) done $1 rc=$rc outcomes=$n"
    [[ $rc -eq 0 && $n -eq $2 ]] && return 0
  done
  echo "r11s0 chain stopped: $1 incomplete (rc=$rc, $n of $2 outcomes)"; exit 4
}
report() {  # report BENCH BASE TREAT N
  PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" "$1" "$2" "$3" --expect "$4" > "$OUT/$3_vs_${2##*_}.md"
  echo "=== $(date -Is) report $3 vs $2 rc=$?"
}
for spec in g20:600 q32:300 l8:300; do
  m=${spec%%:*}; n=${spec##*:}
  if [[ $m != l8 ]]; then
    run r11s0_${m}_cb_def 300
    copy_cache r11s0_${m}_cb_def r11s0_${m}_cb_old
    run r11s0_${m}_cb_old 300
    report cb r11s0_${m}_cb_old r11s0_${m}_cb_def 300
  fi
  run r11s0_${m}_sx_def "$n"
  for a in nok old; do
    copy_cache r11s0_${m}_sx_def r11s0_${m}_sx_$a
    run r11s0_${m}_sx_$a "$n"
    report stark r11s0_${m}_sx_$a r11s0_${m}_sx_def "$n"
  done
  echo "=== $(date -Is) model $m finished"
done
echo "r11s0 chain done $(date -Is)"
