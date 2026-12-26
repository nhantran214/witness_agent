#!/usr/bin/env bash
# Round 3 Q4: ingest CypherBench train-split graphs art, soccer, biology as dev graphs.
# Waits for the L2 simulation (witness-l2sim) to free the GPU. Dev parity: up to 2% of a graph's
# train questions may re-execute differently; their qids go to parity_failed_qids.txt.
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet witness-l2sim; do sleep 60; done
set -a; . ./.env; set +a
SHA=fd80c26a9f5447e4c9ba952cc70575544117306c
R=data/raw/cypherbench/$SHA
for g in art:60 soccer:37 biology:46; do
  name=${g%%:*}; tol=${g##*:}
  echo "=== $(date -Is) ingest $name (tolerance $tol)"
  .venv/bin/python scripts/ingest_graph.py --graph cypherbench_$name \
    --input-dir $R/graphs/simplekg/${name}_simplekg.json \
    --schema-json $R/graphs/schemas/${name}_schema.json \
    --qa-path $R/train.json --artifacts-dir artifacts/cypherbench_$name --commit-sha $SHA \
    --max-parity-failures $tol > artifacts/ingest_cypherbench_$name.log 2>&1
  echo "=== $(date -Is) done $name rc=$?"
done
echo "q4 ingest chain done $(date -Is)"
