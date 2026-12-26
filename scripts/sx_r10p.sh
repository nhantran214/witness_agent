#!/usr/bin/env bash
# Round 10 (docs/round10_notes.md §5): A/B of the plan-mode flags P1 (plan_semantic_soft) and P1+P2
# (+ plan_attr_schema_check). User OK 23/12.
#  1. Waits for the bank-v2 chain (unit witness-sxr10, after witness-sxh3) via the runner check + GPU lock;
#     needs the three <s>_r10base control runs complete (else exit 3).
#  2. Val, Qwen3-14B: per slice <s>_r10p1 and <s>_r10p12, each on a copy of <s>_r10base's LLM cache.
#  3. Train probe (the 300 sx32 probe ids, k = 0): sx14_p12 on a copy of sx_harvest's cache (Qwen3-14B),
#     then sx32_p12 on a copy of sx32_probe's cache (Qwen3-32B).
#  4. Reports in artifacts/plan_modes/: val_p1.md, val_p12.md (paired, by run), train_14b.md, train_32b.md,
#     train_gap.md (sx32_probe_report.py: hit@1, statuses, kept exemplars).
# Any run still incomplete after one --resume retry stops the chain (exit 4).
# Code frozen in artifacts/ab_src/sx_r10p. Run: systemd-run --user --unit=witness-sxr10p scripts/sx_r10p.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-sxh3 || systemctl --user is-active --quiet witness-sxr10; do
  sleep 60
done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx_r10p
OUT=artifacts/plan_modes
mkdir -p $OUT
PROBE_IDS=configs/query_sets/stark_prime_train_sx32_probe_ids.txt
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent' and not json.loads(l).get('error')}))" \
    artifacts/runs/$1/outcomes.jsonl
}
run() {
  local try rc n
  for try in 1 2; do
    echo "=== $(date -Is) start $1 (try $try)"
    PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
      --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
      >> artifacts/runs/$1.log 2>&1
    rc=$?; n=$(n_done "$1"); echo "=== $(date -Is) done $1 rc=$rc outcomes=$n"
    [[ $rc -eq 0 && $n -eq 300 ]] && return 0
  done
  echo "sx_r10p chain stopped: $1 incomplete (rc=$rc, $n of 300 outcomes)"; exit 4
}
for s in s6 s5 s5b; do
  [[ $(n_done ${s}_r10base) -eq 300 ]] || { echo "sx_r10p chain stopped: ${s}_r10base incomplete"; exit 3; }
done
for s in s6 s5 s5b; do
  for arm in p1 p12; do
    copy_cache ${s}_r10base ${s}_r10$arm
    run ${s}_r10$arm
  done
done
copy_cache sx_harvest sx14_p12
run sx14_p12
copy_cache sx32_probe sx32_p12
run sx32_p12
report() {  # report BASE TREAT OUTFILE
  PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" stark "$1" "$2" --by-run > "$3"
  echo "=== $(date -Is) report $3 rc=$?"
}
report s6_r10base,s5_r10base,s5b_r10base s6_r10p1,s5_r10p1,s5b_r10p1 $OUT/val_p1.md
report s6_r10base,s5_r10base,s5b_r10base s6_r10p12,s5_r10p12,s5b_r10p12 $OUT/val_p12.md
probe() {  # probe BASE TREAT OUTFILE
  PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/sx32_probe_report.py" \
    --base artifacts/runs/$1 --probe artifacts/runs/$2 --ids $PROBE_IDS > "$3"
  echo "=== $(date -Is) probe report $3 rc=$?"
}
probe sx_harvest sx14_p12 $OUT/train_14b.md
probe sx32_probe sx32_p12 $OUT/train_32b.md
probe sx14_p12 sx32_p12 $OUT/train_gap.md
echo "sx_r10p chain done $(date -Is)"
