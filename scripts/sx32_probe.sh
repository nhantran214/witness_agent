#!/usr/bin/env bash
# Round 9 follow-up (docs/round9_notes.md §7; user request 2026-12-23): Qwen3-32B-AWQ harvest probe on
# 300 train questions of the Qwen3-14B harvest batch 1 (configs/experiments/sx32_probe.yaml), then the
# per-answer-type comparison of kept exemplars (scripts/sx32_probe_report.py). Train only.
# Code frozen in artifacts/ab_src/sx32_probe. One --resume retry.
# Run: systemd-run --user --unit=witness-sx32 scripts/sx32_probe.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx32_probe
RUN=sx32_probe
N=300
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent' and not json.loads(l).get('error')}))" \
    artifacts/runs/$RUN/outcomes.jsonl
}
mkdir -p artifacts/runs/$RUN artifacts/stark_exemplars/probe32
for try in 1 2; do
  echo "=== $(date -Is) start $RUN (try $try)"
  PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/sx32_probe.yaml --run-dir artifacts/runs/$RUN --start-vllm --resume \
    >> artifacts/runs/$RUN.log 2>&1
  rc=$?; n=$(n_done); echo "=== $(date -Is) done $RUN rc=$rc outcomes=$n"
  [[ $rc -eq 0 && $n -eq $N ]] && break
done
[[ $n -eq $N ]] || { echo "sx32_probe stopped: $n of $N outcomes without error"; exit 4; }
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/sx32_probe_report.py" \
  --base artifacts/runs/sx_harvest --probe artifacts/runs/$RUN \
  --ids configs/query_sets/stark_prime_train_sx32_probe_ids.txt \
  > artifacts/stark_exemplars/probe32/report.md
echo "=== report rc=$? $(date -Is)"
