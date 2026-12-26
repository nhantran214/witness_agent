#!/usr/bin/env bash
# Round 11 test run (docs/round11_notes.md; user OK 24/12, only for flags that pass every pre-registered gate).
# r11test.sh stark: STaRK-PRIME test (2,801), paired with the round-10 test run (cache = a copy of its cache).
# r11test.sh cb:    CypherBench test (2,347, one process per graph), paired with the round-7 test run (same).
# Launch only after the default is flipped and src + scripts/paired_report.py + the config are frozen in
# artifacts/ab_src/r11test_<bench>. Baselines ran before the parser aliases, which never fire on Qwen3-14B (notes §3).
# Run: systemd-run --user --unit=witness-r11test-<bench> --working-directory=$PWD $PWD/scripts/r11test.sh <bench>
set -uo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  stark) CFG=full_stark_prime_test; BASE=${CFG}_qwen3_14b_awq_r10p12; SRC=full_r10p12_stark; DST=full_r11_stark; N=2801
         SPLITS=(stark_prime_test) ;;
  cb) CFG=full_cypherbench_test; BASE=${CFG}_qwen3_14b_awq_r7; SRC=full_r7_cypherbench; DST=full_r11_cypherbench; N=2347
      SPLITS=(); for g in company fictional_character flight_accident geography movie nba politics; do SPLITS+=("cypherbench_${g}_test"); done ;;
  *) echo "usage: r11test.sh stark|cb"; exit 2 ;;
esac
FROZEN=$PWD/artifacts/ab_src/r11test_$1; RUN=${CFG}_qwen3_14b_awq_r11
[[ -d $FROZEN/witness_rag && -f $FROZEN/$CFG.yaml ]] || { echo "r11test stopped: no frozen code in $FROZEN"; exit 3; }
grep -q "cache_db_path: artifacts/cache/$DST.sqlite" "$FROZEN/$CFG.yaml" || { echo "r11test stopped: config does not use $DST"; exit 3; }
exec 9>artifacts/.gpu_chain.lock; flock 9
while pgrep -u "$(id -u)" -f "scripts/run_phase_a.py" >/dev/null; do sleep 60; done
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH
export LD_LIBRARY_PATH=/home/ai/anaconda3/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$FROZEN
[[ -e artifacts/cache/$DST.sqlite ]] || .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" \
  artifacts/cache/$SRC.sqlite artifacts/cache/$DST.sqlite
n_done() {
  .venv/bin/python -c "import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); print(len({o['query_id'] for o in map(json.loads,[l for l in (p.read_text().splitlines() if p.exists() else []) if l.strip()]) if o.get('method')=='witness_agent' and not o.get('error')}))" \
    artifacts/runs/$RUN/outcomes.jsonl
}
mkdir -p artifacts/runs/$RUN artifacts/r11test
for try in 1 2; do
  for s in "${SPLITS[@]}"; do
    echo "=== $(date -Is) start $s (try $try)"
    .venv/bin/python scripts/run_phase_a.py --config "$FROZEN/$CFG.yaml" --model-profile qwen3_14b_awq_ab \
      --run-dir artifacts/runs/$RUN --allow-test-eval --start-vllm --resume --methods witness_agent --splits "$s" \
      >> artifacts/runs/$RUN/run.log 2>&1
    echo "=== $(date -Is) done $s rc=$?"
  done
  n=$(n_done); echo "=== outcomes=$n of $N"; [[ $n -eq $N ]] && break
done
[[ $n -eq $N ]] || { echo "r11test stopped: $n of $N outcomes"; exit 4; }
.venv/bin/python "$FROZEN/_scripts/paired_report.py" "$1" $BASE $RUN > artifacts/r11test/$1.md
echo "=== report rc=$?"
echo "r11test $1 done $(date -Is)"
