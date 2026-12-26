#!/usr/bin/env bash
# Round 10 (docs/round10_notes.md), step A2: A/B of bank v2 (direction A) on the round-9 val slices s6, s5, s5b.
#  1. Waits for the batch-3 harvest + bank v2 build (scripts/sx_harvest3.sh, unit witness-sxh3) via the runner
#     check + GPU lock; stops (exit 3) if artifacts/stark_exemplars_v2/bank.jsonl was not written.
#  2. Per slice: <s>_r10base = current default (bank v1) replayed on a copy of <s>_r9tx's LLM cache, then
#     <s>_r10a = bank v2 on a copy of <s>_r10base's cache.
#  3. Reports: replay check r9tx vs r10base (no gate), and the stx-gated pooled paired report r10base vs r10a
#     -> artifacts/stark_exemplars_v2/report_ab.md.
# Any run still incomplete after one --resume retry stops the chain (exit 4).
# Code frozen in artifacts/ab_src/sx_r10. Run: systemd-run --user --unit=witness-sxr10 scripts/sx_r10ab.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-sxh3; do sleep 60; done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx_r10
PER_RUN=300
[[ -e artifacts/stark_exemplars_v2/bank.jsonl ]] || { echo "sx_r10ab chain stopped: no bank v2"; exit 3; }
echo "=== $(date -Is) bank v2: $(wc -l < artifacts/stark_exemplars_v2/bank.jsonl) exemplars"
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent'}))" \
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
    [[ $rc -eq 0 && $n -eq $PER_RUN ]] && return 0
  done
  echo "sx_r10ab chain stopped: $1 incomplete (rc=$rc, $n of $PER_RUN outcomes)"; exit 4
}
for s in s6 s5 s5b; do
  copy_cache ${s}_r9tx ${s}_r10base
  run ${s}_r10base
  copy_cache ${s}_r10base ${s}_r10a
  run ${s}_r10a
done
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" stark \
  s6_r9tx,s5_r9tx,s5b_r9tx s6_r10base,s5_r10base,s5b_r10base --by-run \
  > artifacts/stark_exemplars_v2/replay_check.md
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" stark \
  s6_r10base,s5_r10base,s5b_r10base s6_r10a,s5_r10a,s5b_r10a --by-run --sim-tiers \
  --gate stx --expect $((3 * PER_RUN)) > artifacts/stark_exemplars_v2/report_ab.md
rc=$?; [[ $rc -eq 0 ]] || { echo "sx_r10ab chain stopped: report rc=$rc (2 = gate refused)"; exit 5; }
echo "sx_r10ab chain done $(date -Is)"
