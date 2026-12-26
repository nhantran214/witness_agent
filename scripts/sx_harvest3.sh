#!/usr/bin/env bash
# Round 10 (docs/round10_notes.md), step A1: harvest batch 3 = all 3,162 train questions not in batches 1+2
# (configs/experiments/sx_harvest3.yaml, traj_exemplars_k 3 over the round-9 bank), then build bank v2 from
# batches 1+2+3 into artifacts/stark_exemplars_v2 (the round-9 bank artifacts/stark_exemplars stays untouched).
# One --resume retry; fewer than 3,162 outcomes stops the chain (exit 4). Code frozen in artifacts/ab_src/sx_harvest3.
# Run: systemd-run --user --unit=witness-sxh3 scripts/sx_harvest3.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
FROZEN=$PWD/artifacts/ab_src/sx_harvest3
RUN=sx_harvest3
N=3162
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({json.loads(l)['query_id'] for l in (p.read_text().splitlines() if p.exists() else []) if l.strip() and json.loads(l).get('method')=='witness_agent' and not json.loads(l).get('error')}))" \
    artifacts/runs/$RUN/outcomes.jsonl
}
for try in 1 2; do
  echo "=== $(date -Is) start $RUN (try $try)"
  PYTHONPATH=$FROZEN .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/$RUN.yaml --run-dir artifacts/runs/$RUN --start-vllm --resume \
    >> artifacts/runs/$RUN.log 2>&1
  rc=$?; n=$(n_done); echo "=== $(date -Is) done $RUN rc=$rc outcomes=$n"
  [[ $rc -eq 0 && $n -eq $N ]] && break
done
[[ $n -eq $N ]] || { echo "sx_harvest3 chain stopped: $n of $N outcomes"; exit 4; }
PYTHONPATH=$FROZEN .venv/bin/python "$FROZEN/_scripts/build_stark_traj_bank.py" \
  --run artifacts/runs/sx_harvest --run artifacts/runs/sx_harvest2 --run artifacts/runs/$RUN \
  --out artifacts/stark_exemplars_v2 >> artifacts/runs/sx_bank_v2.log 2>&1
rc=$?; echo "=== $(date -Is) bank v2 rc=$rc: $(tail -1 artifacts/runs/sx_bank_v2.log)"
exit $rc
