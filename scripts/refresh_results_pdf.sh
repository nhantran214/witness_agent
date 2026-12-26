#!/usr/bin/env bash
# Rebuild the results PDF whenever another submission run is finished; ends with the chain.
# Run: systemd-run --user --unit=witness-results-pdf --working-directory=$PWD $PWD/scripts/refresh_results_pdf.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src
last=
while :; do
  systemctl --user is-active --quiet witness-submission; running=$?
  now=$(PYTHONPATH=$PWD/src:$PWD/scripts .venv/bin/python -c "import build_results_pdf as b; print(sum(map(b.complete, b.steps())))")
  if [[ -n $now && $now != "$last" ]]; then
    .venv/bin/python scripts/build_results_pdf.py && last=$now && echo "$(date -Is) $now runs finished"
  fi
  [[ $running -ne 0 ]] && break
  sleep 600
done
