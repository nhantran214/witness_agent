#!/usr/bin/env bash
# Round 11 G1 and G1+G2 on STaRK (docs/round11_notes.md §5): Qwen3-14B on 900 val questions, then the step-0
# train questions of gpt-oss-20b, Qwen3-32B and Llama-3.1-8B. Controls are the existing runs; g1 replays a copy
# of the control's LLM cache, g2 a copy of g1's. Any run incomplete after one --resume retry stops the chain (exit 4).
# Starts after unit witness-r11hv. Reports: artifacts/r11g/*.md. Code frozen in artifacts/ab_src/r11g.
# Run: systemd-run --user --unit=witness-r11g --working-directory=$PWD $PWD/scripts/r11g.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-r11al || systemctl --user is-active --quiet witness-r11hv; do sleep 30; done
exec 9>artifacts/.gpu_chain.lock; flock 9
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$PWD/artifacts/ab_src/r11g
OUT=artifacts/r11g; mkdir -p $OUT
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
  echo "r11g stopped: $1 incomplete"; exit 4
}
report() {  # report OUTFILE BASES TREATS
  .venv/bin/python "$PYTHONPATH/_scripts/paired_report.py" stark "$2" "$3" --by-run > "$OUT/$1.md"
  echo "=== $(date -Is) report $1 rc=$?"
}
for s in s6 s5 s5b; do
  copy_cache ${s}_r10p12 r11g_${s}_g1; run r11g_${s}_g1 300
  copy_cache r11g_${s}_g1 r11g_${s}_g2; run r11g_${s}_g2 300
done
B=s6_r10p12,s5_r10p12,s5b_r10p12 G1=r11g_s6_g1,r11g_s5_g1,r11g_s5b_g1 G2=r11g_s6_g2,r11g_s5_g2,r11g_s5b_g2
report q14_g1_vs_base $B $G1; report q14_g2_vs_base $B $G2; report q14_g2_vs_g1 $G1 $G2
echo "=== $(date -Is) model q14 finished"
OB= O1= O2=
for spec in g20:600 q32:300 l8:300; do
  m=${spec%%:*} n=${spec##*:} b=r11s0_${spec%%:*}_sx_def
  copy_cache $b r11g_${m}_g1; run r11g_${m}_g1 "$n"
  copy_cache r11g_${m}_g1 r11g_${m}_g2; run r11g_${m}_g2 "$n"
  report ${m}_g1_vs_base $b r11g_${m}_g1; report ${m}_g2_vs_base $b r11g_${m}_g2; report ${m}_g2_vs_g1 r11g_${m}_g1 r11g_${m}_g2
  OB+=${OB:+,}$b O1+=${O1:+,}r11g_${m}_g1 O2+=${O2:+,}r11g_${m}_g2
  echo "=== $(date -Is) model $m finished"
done
report others_g1_vs_base $OB $O1; report others_g2_vs_base $OB $O2; report others_g2_vs_g1 $O1 $O2
echo "r11g done $(date -Is)"
