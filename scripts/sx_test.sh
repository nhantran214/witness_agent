#!/usr/bin/env bash
# Round 9 test run (docs/round9_notes.md §5; user request 22/12): STaRK-PRIME test (2,801) with trajectory
# exemplars, paired with the r7 test run (current defaults). Cache = a copy of the r7 test cache.
# CypherBench is not re-run: every CB test question takes Regime A, which never gets trajectories,
# so its current test result is r7's.
# Waits for the round-9 A/B chain (unit witness-sxab). Code frozen in artifacts/ab_src/sx_ab.
# Run: systemd-run --user --unit=witness-sxtest scripts/sx_test.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-sxab; do sleep 60; done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx_ab
RUN=full_stark_prime_test_qwen3_14b_awq_r9tx
N=2801
[[ -e artifacts/stark_exemplars/bank.jsonl ]] || { echo "sx_test stopped: no trajectory bank"; exit 3; }
[[ -e artifacts/cache/full_r9tx_stark.sqlite ]] || .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
  artifacts/cache/full_r7_stark.sqlite artifacts/cache/full_r9tx_stark.sqlite
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent'}))" \
    artifacts/runs/$RUN/outcomes.jsonl
}
mkdir -p artifacts/runs/$RUN
for try in 1 2; do
  echo "=== $(date -Is) start $RUN (try $try)"
  PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/full_stark_prime_test_r9tx.yaml --model-profile qwen3_14b_awq_ab \
    --run-dir artifacts/runs/$RUN --allow-test-eval --start-vllm --resume --methods witness_agent \
    >> artifacts/runs/$RUN/run.log 2>&1
  rc=$?; n=$(n_done); echo "=== $(date -Is) done $RUN rc=$rc outcomes=$n"
  [[ $rc -eq 0 && $n -eq $N ]] && break
done
[[ $n -eq $N ]] || { echo "sx_test stopped: $n of $N outcomes"; exit 4; }
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/paired_report.py" stark \
  full_stark_prime_test_qwen3_14b_awq_r7 $RUN --sim-tiers --gate stx --expect $N \
  > artifacts/stark_exemplars/report_test.md
echo "=== report rc=$?"
.venv/bin/python scripts/collect_results.py >/dev/null
echo "sx_test chain done $(date -Is)"
