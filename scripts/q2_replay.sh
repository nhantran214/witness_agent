#!/usr/bin/env bash
# Round 3 Q2: offline Tier-2 replay (prompt budget 4000 / 6000 / 8000+long descriptions) on r3_stark_base1-4.
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
mkdir -p artifacts/q2_replay
cp /tmp/claude-1000/-home-ai-ethan-witness-agent/45510f2c-8c96-4c48-88b2-c634880ea952/scratchpad/q2_replay.py artifacts/q2_replay/q2_replay.py
PYTHONPATH=$PWD/artifacts/ab_src/r3 .venv/bin/python artifacts/q2_replay/q2_replay.py \
  artifacts/q2_replay/q2.jsonl r3_stark_base,r3_stark_base2,r3_stark_base3,r3_stark_base4 \
  > artifacts/q2_replay/q2.log 2>&1
echo "q2 done rc=$?"
