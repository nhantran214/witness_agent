#!/usr/bin/env bash
# Round 10 test run (docs/round10_notes.md §7; user OK 24/12): STaRK-PRIME test (2,801) with the current defaults
# (P1 + P2 plan flags, round-9 bank), paired with the round-9 test run. Cache = a copy of the round-9 test cache.
# CypherBench is not re-run: the plan flags never touch exact-table (Regime A) plans.
# Code frozen in artifacts/ab_src/sx_r10test. Run: systemd-run --user --unit=witness-sxr10t scripts/sx_r10test.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx_r10test
BASE=full_stark_prime_test_qwen3_14b_awq_r9tx
RUN=full_stark_prime_test_qwen3_14b_awq_r10p12
N=2801
[[ -e artifacts/cache/full_r10p12_stark.sqlite ]] || .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
  artifacts/cache/full_r9tx_stark.sqlite artifacts/cache/full_r10p12_stark.sqlite
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent' and not json.loads(l).get('error')}))" \
    artifacts/runs/$RUN/outcomes.jsonl
}
mkdir -p artifacts/runs/$RUN artifacts/plan_modes
for try in 1 2; do
  echo "=== $(date -Is) start $RUN (try $try)"
  PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
    --config artifacts/ab_src/sx_r10test/full_stark_prime_test.yaml --model-profile qwen3_14b_awq_ab \
    --run-dir artifacts/runs/$RUN --allow-test-eval --start-vllm --resume --methods witness_agent \
    >> artifacts/runs/$RUN/run.log 2>&1
  rc=$?; n=$(n_done); echo "=== $(date -Is) done $RUN rc=$rc outcomes=$n"
  [[ $rc -eq 0 && $n -eq $N ]] && break
done
[[ $n -eq $N ]] || { echo "sx_r10test stopped: $n of $N outcomes"; exit 4; }
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" stark $BASE $RUN --expect $N \
  > artifacts/plan_modes/report_test.md
echo "=== report rc=$?"
echo "sx_r10test chain done $(date -Is)"
