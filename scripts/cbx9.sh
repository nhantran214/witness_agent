#!/usr/bin/env bash
# Round 8b (docs/round8_notes.md §5): exemplars of the MATCH shape predicted from the clause plan.
#  1. Shape classifier (artifacts/cb_exemplars/shape_clf.joblib) trained on dev plans of cb4*..cb8*
#     (scripts/train_shape_classifier.py; skipped if present). The verified bank is round 8's.
#  2. Fresh dev slice cb9: live control cb9_r8base, then cb9_shape on a copy of its cache.
#  3. Paired report with the cbx gate -> artifacts/cb_exemplars/report_cb9.md.
# Any run still incomplete after one --resume retry stops the chain (exit 4).
# Code frozen in artifacts/ab_src/cbx9. Run: systemd-run --user --unit=witness-cbx9 scripts/cbx9.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/cbx9
PER_RUN=450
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
  echo "cbx9 chain stopped: $1 incomplete (rc=$rc, $n of $PER_RUN outcomes)"; exit 4
}
if [[ ! -e artifacts/cb_exemplars/shape_clf.joblib ]]; then
  PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/train_shape_classifier.py" \
    --out artifacts/cb_exemplars --run-prefixes cb4,cb6,cb7,cb8 \
    --exclude-config configs/experiments/cb9_r8base.yaml || exit 5
fi
run cb9_r8base
copy_cache cb9_r8base cb9_shape
run cb9_shape
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" cb cb9_r8base cb9_shape \
  --gate cbx --expect $PER_RUN > artifacts/cb_exemplars/report_cb9.md
echo "cbx9 chain done $(date -Is)"
