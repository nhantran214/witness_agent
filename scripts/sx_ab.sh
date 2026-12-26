#!/usr/bin/env bash
# Round 9 (docs/round9_notes.md): STaRK trajectory-exemplar A/B.
#  1. Waits for the harvest (scripts/sx_harvest.sh, unit witness-sxh) via the runner check + GPU lock.
#  2. Builds artifacts/stark_exemplars from artifacts/runs/sx_harvest; if fewer than 300 exemplars, harvests
#     batch 2 (configs/experiments/sx_harvest2.yaml) and rebuilds from both (still < 300: exit 3).
#  3. For s6, s5, s5b: live control <s>_r9base, then <s>_r9tx on a copy of its LLM cache.
#  4. Pooled paired report (per slice, by top exemplar similarity) with the stx gate ->
#     artifacts/stark_exemplars/report.md.
# Any run still incomplete after one --resume retry stops the chain (exit 4).
# Code frozen in artifacts/ab_src/sx_ab. Run: systemd-run --user --unit=witness-sxab scripts/sx_ab.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx_ab
PER_RUN=300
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
  echo "sx_ab chain stopped: $1 incomplete (rc=$rc, $n of $PER_RUN outcomes)"; exit 4
}
build_bank() {  # build_bank RUN... -> rc 0 (gate passed), 3 (fewer than 300 exemplars), other
  local args=() r rc
  for r in "$@"; do args+=(--run "artifacts/runs/$r"); done
  PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/build_stark_traj_bank.py" \
    "${args[@]}" --out artifacts/stark_exemplars >> artifacts/runs/sx_bank.log 2>&1
  rc=$?; echo "=== $(date -Is) bank from $*: $(tail -1 artifacts/runs/sx_bank.log) rc=$rc"
  return $rc
}
n=$(n_done sx_harvest); echo "=== $(date -Is) harvest outcomes: $n of 1500"
[[ $n -eq 1500 ]] || { echo "sx_ab chain stopped: harvest batch 1 incomplete ($n of 1500)"; exit 6; }
if [[ ! -e artifacts/stark_exemplars/bank.jsonl ]]; then  # written only when the bank gate passes
  build_bank sx_harvest; rc=$?
  if [[ $rc -eq 3 ]]; then  # too few: harvest batch 2 (1,500 other train questions), then rebuild
    PER_RUN=1500 run sx_harvest2
    build_bank sx_harvest sx_harvest2; rc=$?
  fi
  [[ $rc -eq 0 ]] || { echo "sx_ab chain stopped: bank build rc=$rc"; exit 3; }
fi
for s in s6 s5 s5b; do
  run ${s}_r9base
  copy_cache ${s}_r9base ${s}_r9tx
  run ${s}_r9tx
done
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" stark \
  s6_r9base,s5_r9base,s5b_r9base s6_r9tx,s5_r9tx,s5b_r9tx --by-run --sim-tiers \
  --gate stx --expect $((3 * PER_RUN)) > artifacts/stark_exemplars/report.md
rc=$?; [[ $rc -eq 0 ]] || { echo "sx_ab chain stopped: report rc=$rc (2 = gate refused)"; exit 5; }
echo "sx_ab chain done $(date -Is)"
