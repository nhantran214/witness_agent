#!/usr/bin/env bash
# Round 11, missing hop variables (docs/round11_notes.md §4): gpt-oss-20b on the 300 CypherBench dev questions of
# r11al_g20_cb with infer_hop_vars chain, then schema, each on a copy of the previous run's LLM cache.
# Starts after unit witness-r11al. Reports: artifacts/r11s0/r11hv_*.md. Code frozen in artifacts/ab_src/r11hv.
# Run: systemd-run --user --unit=witness-r11hv --working-directory=$PWD $PWD/scripts/r11hv.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r11al; do sleep 30; done
exec 9>artifacts/.gpu_chain.lock; flock 9
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$PWD/artifacts/ab_src/r11hv
N=300
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({(o['split'],o['query_id']) for o in map(json.loads,[l for l in (p.read_text().splitlines() if p.exists() else []) if l.strip()]) if o.get('method')=='witness_agent' and not o.get('error')}))" \
    artifacts/runs/$1/outcomes.jsonl
}
copy_cache() {
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
run() {
  local try rc n
  for try in 1 2; do
    echo "=== $(date -Is) start $1 (try $try)"
    .venv/bin/python scripts/run_phase_a.py --config configs/experiments/$1.yaml \
      --run-dir artifacts/runs/$1 --start-vllm --resume >> artifacts/runs/$1.log 2>&1
    rc=$?; n=$(n_done "$1"); echo "=== $(date -Is) done $1 rc=$rc outcomes=$n"
    [[ $rc -eq 0 && $n -eq $N ]] && return 0
  done
  echo "r11hv stopped: $1 incomplete"; exit 4
}
report() {
  .venv/bin/python "$PYTHONPATH/_scripts/paired_report.py" cb "$1" "$2" > "artifacts/r11s0/$2_vs_$3.md"
  echo "=== $(date -Is) report $2 vs $1 rc=$?"
}
DEF=r11s0_g20_cb_def AL=r11al_g20_cb CH=r11hv_g20_cb_chain SC=r11hv_g20_cb_schema
[[ $(n_done $AL) -eq $N ]] || { echo "r11hv stopped: $AL incomplete"; exit 4; }
copy_cache $AL $CH; run $CH
report $AL $CH alias; report $DEF $CH def
copy_cache $CH $SC; run $SC
report $CH $SC chain; report $AL $SC alias; report $DEF $SC def
echo "r11hv done $(date -Is)"
