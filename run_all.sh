#!/usr/bin/env bash
# Run the full benchmark evaluations (witness agent + same-backbone baselines) for one LLM.
#
#   ./run_all.sh --benchmark stark|cypherbench|all --model <profile in configs/models.yaml>
#   ./run_all.sh --benchmark stark-test01 --model gpt-4.1   # witness only, STaRK test-0.1
#   ./run_all.sh --benchmark cypherbench-test01 --model gemini-3.5-flash-lite   # witness, 10% CypherBench
#   ./run_all.sh --benchmark diag --model qwen3_32b_awq     # backbone diagnostic (docs/)
#   ./run_all.sh --benchmark rerank-val --model <profile>   # Tier-2 parser fix check, STaRK val 100
#
# Options:
#   --workers N        concurrent queries per method (default: from the config, 2)
#   --limit N          only the first N sampled questions per split (smoke test)
#   --methods M [M..]  only these methods (default: every method of the benchmark config)
#   --fresh            discard earlier results of this run dir (default: resume)
#   --run-tag TAG      suffix of the run dir (default: the model profile)
#
# Runs are resumable: re-running the same command skips finished questions and re-does
# crashed ones. Results: artifacts/runs/full_<benchmark>_<tag>/ and results/RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")"

BENCHMARK=""
MODEL="qwen3_14b_awq"
WORKERS=""
LIMIT=""
METHODS=()
FRESH=0
TAG=""

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --methods) shift; while [[ $# -gt 0 && "$1" != --* ]]; do METHODS+=("$1"); shift; done ;;
    --fresh) FRESH=1; shift ;;
    --run-tag) TAG="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 1 ;;
  esac
done

case "$BENCHMARK" in
  stark) BENCHES=(stark) ;;
  cypherbench) BENCHES=(cypherbench) ;;
  all) BENCHES=(stark cypherbench) ;;
  stark-test01) BENCHES=(stark-test01) ;;
  cypherbench-test01) BENCHES=(cypherbench-test01) ;;
  diag-stark) BENCHES=(diag-stark) ;;
  diag-cypherbench) BENCHES=(diag-cypherbench) ;;
  diag) BENCHES=(diag-stark diag-cypherbench) ;;
  diag-smoke) BENCHES=(diag-smoke) ;;
  rerank-val) BENCHES=(rerank-val) ;;
  *) echo "--benchmark must be stark, cypherbench, all, stark-test01, cypherbench-test01, diag-stark, diag-cypherbench, diag, diag-smoke or rerank-val" >&2; usage 1 ;;
esac

PY=.venv/bin/python
# Secrets (NEO4J_AUTH, VLLM_API_KEY, OPENAI_API_KEY, ...) only from the gitignored .env.
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
: "${NEO4J_AUTH:?NEO4J_AUTH must be set in .env}"

# Local vLLM profiles are started/stopped by the runner; API profiles need their key.
TIER_AND_KEY=$($PY - "$MODEL" <<'EOF'
import sys
from pathlib import Path
from witness_rag.llm.adapter import load_models_config
p = load_models_config(Path("configs/models.yaml")).get_profile(sys.argv[1])
print(p.tier, p.api_key_env)
EOF
)
read -r TIER KEY_ENV <<<"$TIER_AND_KEY"
VLLM_FLAG=()
if [[ "$TIER" == "local_vllm" ]]; then
  VLLM_FLAG=(--start-vllm)
elif [[ -z "${!KEY_ENV:-}" ]]; then
  echo "Model '$MODEL' needs \$$KEY_ENV in .env (still empty)." >&2
  exit 2
fi

TAG="${TAG:-$MODEL}"
for bench in "${BENCHES[@]}"; do
  case "$bench" in
    stark) CONFIG=configs/experiments/full_stark_prime_test.yaml; NAME=full_stark_prime_test ;;
    cypherbench) CONFIG=configs/experiments/full_cypherbench_test.yaml; NAME=full_cypherbench_test ;;
    stark-test01) CONFIG=configs/experiments/full_stark_prime_test01_gpt41.yaml; NAME=full_stark_prime_test01 ;;
    cypherbench-test01) CONFIG=configs/experiments/full_cypherbench_test01.yaml; NAME=full_cypherbench_test01 ;;
    diag-stark) CONFIG=configs/experiments/diag_stark_test01.yaml; NAME=diag_stark_test01 ;;
    diag-cypherbench) CONFIG=configs/experiments/diag_cypherbench_s50.yaml; NAME=diag_cypherbench_s50 ;;
    diag-smoke) CONFIG=configs/experiments/diag_smoke_dev.yaml; NAME=diag_smoke_dev ;;
    rerank-val) CONFIG=configs/experiments/rerank_fix_val100.yaml; NAME=rerank_fix_val100 ;;
  esac
  RUN_DIR="artifacts/runs/${NAME}_${TAG}"
  mkdir -p "$RUN_DIR"
  ARGS=(--config "$CONFIG" --model-profile "$MODEL" --run-dir "$RUN_DIR" --allow-test-eval
        "${VLLM_FLAG[@]}")
  [[ $FRESH -eq 0 ]] && ARGS+=(--resume)
  [[ -n "$WORKERS" ]] && ARGS+=(--workers "$WORKERS")
  [[ -n "$LIMIT" ]] && ARGS+=(--limit-per-split "$LIMIT")
  [[ ${#METHODS[@]} -gt 0 ]] && ARGS+=(--methods "${METHODS[@]}")

  echo "=== $(date -Is) $bench | model=$MODEL | run_dir=$RUN_DIR"
  $PY - "$RUN_DIR" "$MODEL" "$CONFIG" <<'EOF'
import json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
run_dir, model, config = sys.argv[1:4]
sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "scripts"],
                            capture_output=True, text=True).stdout.strip())
Path(run_dir, "run_meta.json").write_text(json.dumps({
    "model_profile": model, "config": config, "git_sha": sha, "git_dirty": dirty,
    "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}, indent=2) + "\n")
EOF
  $PY scripts/run_phase_a.py "${ARGS[@]}" 2>&1 | tee -a "$RUN_DIR/run.log"
  $PY scripts/collect_results.py >/dev/null
  echo "=== $(date -Is) done: $RUN_DIR (table: results/RESULTS.md)"
done
