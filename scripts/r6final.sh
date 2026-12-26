#!/usr/bin/env bash
# Round-6 final evaluation (docs/round6_notes.md §6): witness agent only, full CypherBench test then full
# STaRK-PRIME test, Qwen3-14B-AWQ, full_* configs with the round-6 defaults (ast_repair_v3 on).
# LLM caches: CypherBench = a copy of the round-4 test cache (Regime A differs from round 4 only by
# ast_repair_v3); STaRK = a copy of the round-3 test cache (Regime B defaults are round 3's again).
# Code frozen in artifacts/ab_src/r6final. Results: artifacts/runs/full_*_qwen3_14b_awq_r6/.
# Run: systemd-run --user --unit=witness-r6final scripts/r6final.sh
set -uo pipefail
cd "$(dirname "$0")/.."
copy_cache() {  # copy_cache SRC DST (sqlite online backup; skipped if DST exists)
  [[ -e artifacts/cache/$2.sqlite ]] && return
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
    artifacts/cache/$1.sqlite artifacts/cache/$2.sqlite
}
copy_cache full_r4_cypherbench full_r6_cypherbench
copy_cache full_r3_stark full_r6_stark
export PYTHONPATH="$PWD/artifacts/ab_src/r6final"
echo "=== $(date -Is) r6final start"
./run_all.sh --benchmark cypherbench --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r6 --methods witness_agent
rc1=$?
./run_all.sh --benchmark stark --model qwen3_14b_awq_ab --run-tag qwen3_14b_awq_r6 --methods witness_agent
rc2=$?
echo "r6final chain done $(date -Is) rc=$rc1,$rc2"
