#!/usr/bin/env bash
# The submission runs one after another (docs/submission_runs.md). Every step resumes, and a step
# that fails does not stop the ones after it; a second pass over the list retries what is missing.
# Steps are read from artifacts/submission/steps.txt (one per line: CONFIG PROFILE WORKERS N [CACHE_FROM]),
# so steps can be appended while the chain runs. N counts (question, method) outcomes without error.
# Code and configs are the frozen copy in artifacts/ab_src/submission.
# Run: systemd-run --user --unit=witness-submission --working-directory=$PWD $PWD/scripts/submission_chain.sh
set -uo pipefail
cd "$(dirname "$0")/.."
FROZEN=$PWD/artifacts/ab_src/submission
STEPS=artifacts/submission/steps.txt
[[ -d $FROZEN/witness_rag && -d $FROZEN/configs && -f $STEPS ]] || { echo "submission stopped: no frozen code or steps"; exit 3; }
exec 9>artifacts/.gpu_chain.lock; flock 9
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH LD_LIBRARY_PATH=/home/ai/anaconda3/lib PYTHONPATH=$FROZEN
n_done() {
  .venv/bin/python - "artifacts/runs/sub_$1/outcomes.jsonl" <<'P'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
print(len({(o["split"], o["query_id"], o["method"]) for o in rows if not o.get("error")}))
P
}
copy_cache() {  # a consistent copy, also while the source is open
  .venv/bin/python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d)" "$1" "$2"
}
for pass in 1 2; do
  i=0
  while i=$((i + 1)); line=$(sed -n "${i}p" "$STEPS"); [[ $i -le $(wc -l < "$STEPS") ]]; do
    read -r name profile workers want from <<< "$line"
    [[ -z ${name:-} || $name == \#* ]] && continue
    [[ $(n_done "$name") -ge $want ]] && continue
    if [[ $(df --output=avail -BG . | tail -1 | tr -dc 0-9) -lt 25 ]]; then echo "submission stopped: less than 25 GB of disk left"; exit 5; fi
    cfg=$FROZEN/configs/$name.yaml
    cache=$(sed -n 's/^cache_db_path: //p' "$cfg")
    [[ -n ${from:-} && ! -e $cache ]] && copy_cache "artifacts/cache/sub_$from.sqlite" "$cache"
    mkdir -p "artifacts/runs/sub_$name"
    splits=$(.venv/bin/python -c "import yaml,sys; print(*dict.fromkeys(s['name'] for s in yaml.safe_load(open(sys.argv[1]))['splits']))" "$cfg")
    for s in $splits; do  # one process and one graph at a time
      echo "=== $(date -Is) start $name $s (pass $pass)"
      .venv/bin/python scripts/run_phase_a.py --config "$cfg" --model-profile "$profile" --workers "$workers" \
        --allow-test-eval --start-vllm --resume --splits "$s" >> "artifacts/submission/$name.log" 2>&1
      echo "=== $(date -Is) done $name $s rc=$?"
    done
    echo "=== $(date -Is) $name: $(n_done "$name") of $want"
  done
done
echo "submission chain done $(date -Is)"
