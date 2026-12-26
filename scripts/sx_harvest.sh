#!/usr/bin/env bash
# Round 9 step 1: harvest STaRK train trajectories (configs/experiments/sx_harvest.yaml).
# One --resume retry. Code frozen in artifacts/ab_src/sx_harvest.
# Run: systemd-run --user --unit=witness-sxh scripts/sx_harvest.sh
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
for try in 1 2; do
  echo "=== $(date -Is) start sx_harvest (try $try)"
  PYTHONPATH=$PWD/artifacts/ab_src/sx_harvest .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/sx_harvest.yaml --run-dir artifacts/runs/sx_harvest --start-vllm --resume \
    >> artifacts/runs/sx_harvest.log 2>&1
  rc=$?; echo "=== $(date -Is) done sx_harvest rc=$rc"
  [[ $rc -eq 0 ]] && break
done
echo "sx_harvest done $(date -Is)"
