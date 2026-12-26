#!/usr/bin/env bash
# Round-7 confirmation on test (docs/round6_notes.md §11): ast_repair_v4 and Tier-2 with 40 candidates in an
# 8192-token prompt became the defaults (user OK 21/12). Witness agent only, Qwen3-14B-AWQ.
#  - STaRK-PRIME: cache = a copy of the round-6 test cache; every call before Tier-2 replays, Tier-2 runs live.
#  - CypherBench: cache = a copy of the round-6 test cache (taken after that run finished); a question
#    diverges only where a v4 repair alters a tool result. One process per graph.
# Code frozen in artifacts/ab_src/r7final. Results: artifacts/runs/full_*_qwen3_14b_awq_r7/.
# Waits for the process given as $1 and for any runner of this user.
# Run: systemd-run --user --unit=witness-r7final scripts/r7final.sh <pid>
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_PID="${1:-}"
while [[ -n "$WAIT_PID" ]] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
copy_cache full_r6_stark full_r7_stark
copy_cache full_r6_cypherbench full_r7_cypherbench
export PYTHONPATH="$PWD/artifacts/ab_src/r7final"
echo "=== $(date -Is) r7final start"
./run_all.sh --benchmark stark --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r7 --methods witness_agent
echo "=== $(date -Is) stark done rc=$?"
RUN_DIR=artifacts/runs/full_cypherbench_test_qwen3_14b_awq_r7
mkdir -p "$RUN_DIR"
.venv/bin/python - "$RUN_DIR" <<'PY'
import json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
Path(sys.argv[1], "run_meta.json").write_text(json.dumps({
    "model_profile": "qwen3_14b_awq_ab", "config": "configs/experiments/full_cypherbench_test.yaml",
    "git_sha": sha, "git_dirty": True, "code": "artifacts/ab_src/r7final",
    "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}, indent=2) + "\n")
PY
for g in company fictional_character flight_accident geography movie nba politics; do
  echo "=== $(date -Is) start cypherbench_${g}_test"
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/full_cypherbench_test.yaml \
    --model-profile qwen3_14b_awq_ab --run-dir "$RUN_DIR" --allow-test-eval --start-vllm --resume \
    --methods witness_agent --splits "cypherbench_${g}_test" >> "$RUN_DIR/run.log" 2>&1
  echo "=== $(date -Is) done cypherbench_${g}_test rc=$?"
done
.venv/bin/python scripts/collect_results.py >/dev/null
echo "r7final chain done $(date -Is)"
