#!/usr/bin/env bash
# Round 8 (docs/round8_notes.md): CypherBench AST exemplar bank, then the paired dev A/B.
#  1. Build the verified bank from CypherBench train (art, soccer, terrorist_attack); stop if its
#     gate fails (exit 3: < 70% verified or a (MATCH, RETURN) pair without an exemplar).
#  2. Per slice cb8, cb6, cb7: live control <slice>_r8base, then <slice>_r8ex (ast_exemplars_k 3)
#     on a copy of the control's cache (planning and answer-type calls replay).
#  3. Pooled paired report with the cbx gate -> artifacts/cb_exemplars/report.md.
# Code frozen in artifacts/ab_src/cbx (bank/report scripts in artifacts/ab_src/cbx/_scripts).
# Any run that is still incomplete after one --resume retry stops the chain (exit 4), so a
# partial control cache is never copied and the report never gates on a subset of pairs.
# Waits for witness-r7final and any runner of this user, then the GPU chain lock.
# Run: systemd-run --user --unit=witness-cbx scripts/cbx.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active -q witness-r7final; do sleep 60; done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/cbx
PER_RUN=450  # 150 questions x 3 graphs
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
n_done() {  # n_done RUN: distinct witness_agent outcomes written by RUN
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent'}))" \
    artifacts/runs/$1/outcomes.jsonl
}
run() {  # run NAME: one --resume retry; stops the chain unless all 450 questions are done
  local try rc n
  for try in 1 2; do
    echo "=== $(date -Is) start $1 (try $try)"
    PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
      --config configs/experiments/$1.yaml --run-dir artifacts/runs/$1 --start-vllm --resume \
      >> artifacts/runs/$1.log 2>&1
    rc=$?; n=$(n_done "$1"); echo "=== $(date -Is) done $1 rc=$rc outcomes=$n"
    [[ $rc -eq 0 && $n -eq $PER_RUN ]] && return 0
  done
  echo "cbx chain stopped: $1 incomplete (rc=$rc, $n of $PER_RUN outcomes)"; exit 4
}
mkdir -p artifacts/cb_exemplars
if [[ ! -e artifacts/cb_exemplars/bank.jsonl ]]; then
  echo "=== $(date -Is) build bank"
  PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/build_cb_exemplar_bank.py" \
    --out artifacts/cb_exemplars --graphs art,soccer,terrorist_attack \
    > artifacts/cb_exemplars/build.log 2>&1
  rc=$?
  echo "=== $(date -Is) bank rc=$rc"
  if [[ $rc -ne 0 ]]; then
    [[ $rc -eq 3 ]] && mv artifacts/cb_exemplars/bank.jsonl artifacts/cb_exemplars/bank.gate_failed.jsonl
    echo "cbx chain stopped: bank build rc=$rc (see artifacts/cb_exemplars/build.log)"; exit "$rc"
  fi
fi
for s in cb8 cb6 cb7; do
  run ${s}_r8base
  copy_cache ${s}_r8base ${s}_r8ex  # only after a complete control run (run exits otherwise)
  run ${s}_r8ex
done
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" cb \
  cb8_r8base,cb6_r8base,cb7_r8base cb8_r8ex,cb6_r8ex,cb7_r8ex --gate cbx --expect $((3 * PER_RUN)) \
  > artifacts/cb_exemplars/report.md
echo "cbx chain done $(date -Is)"
