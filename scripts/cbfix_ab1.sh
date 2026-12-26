#!/usr/bin/env bash
# CypherBench dev A/B of the CB fixes (docs/cb_failure_analysis.md): C1 AGGREGATE_PROJECT `compare`
# (two named entities, one property) and C2-C4 group-by COUNT repairs. Both arms also drop
# `minLength: 1` from the tool schemas (parser-enforced), so they differ only by C1-C4.
# 1) Zero-LLM replay: the final AGGREGATE_PROJECT spec of the 5 earlier dev runs through the old
#    and the new code (isolates the deterministic change from LLM noise).
# 2) Live ABBA (ctl, fix, fix2, ctl2), 200 dev queries each, no spec decode, fresh LLM cache.
# Old/new code are frozen copies in artifacts/ab_src/, chosen per arm with PYTHONPATH, so src/
# can change while this runs. Waits for the STaRK quality chain to free the GPU first.
# Run detached: systemd-run --user --unit=witness-cbfix-ab1 scripts/cbfix_ab1.sh
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
while systemctl --user is-active --quiet witness-quality-ab1; do sleep 60; done
OLD=$PWD/artifacts/ab_src/cbfix_orig
NEW=$PWD/artifacts/ab_src/cbfix_new
PRIOR="latency_ab3_cb_base latency_ab4_cb_base latency_ab4_cb_k3 latency_ab5_cb_base latency_ab5_cb_g4"
for side in old new; do
  src=$OLD; [ $side = new ] && src=$NEW
  echo "=== $(date -Is) replay $side"
  PYTHONPATH=$src .venv/bin/python scripts/cbfix_replay.py artifacts/runs/cbfix_replay_$side.jsonl \
    $PRIOR > artifacts/runs/cbfix_replay_$side.log 2>&1
  echo "=== $(date -Is) replay $side rc=$?"
done
for run in ctl fix fix2 ctl2; do
  src=$OLD; case $run in fix*) src=$NEW;; esac
  echo "=== $(date -Is) start cbfix_ab1_cb_$run"
  PYTHONPATH=$src .venv/bin/python scripts/run_phase_a.py \
    --config configs/experiments/cbfix_ab1_cb_$run.yaml \
    --run-dir artifacts/runs/cbfix_ab1_cb_$run --start-vllm --resume \
    > artifacts/runs/cbfix_ab1_cb_$run.log 2>&1
  echo "=== $(date -Is) done cbfix_ab1_cb_$run rc=$?"
done
echo "cbfix ab1 chain done $(date -Is)"
