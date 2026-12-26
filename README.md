# WitnessAgent

Code for the paper *WitnessAgent: Verifiable Question Answering over Property Graphs with Typed
Operators and Minimal Why-Provenance Witnesses*.

WitnessAgent answers questions over a Neo4j labeled property graph. The LLM writes a clause plan and
calls typed operators; it never writes Cypher. Every answer comes with a completion status and a
witness (why-provenance for exact answers, a clause cover for ranked ones) that can be checked
without the LLM.

## Repository layout

```
src/witness_rag/        the system
  agent/                  agent loop, clause plan, verifier gate
  operators/, compiler/   typed operators, Cypher compiler, read-only sandbox
  witness/                WitnessClose (Regime A / B), WitnessRank, evidence levels
  baselines/              BM25, VSS, hybrid, LLM reranker, ARK, zero-shot / free-form Cypher
  eval/                   STaRK and CypherBench scoring
  runtime/                experiment runner
configs/
  models.yaml             LLM profiles (local vLLM and API)
  neo4j_profiles.yaml     graphs and pinned dataset commits
  experiments/submission/ one config per run reported in the paper
  query_sets/             question id lists (held-out sets)
scripts/                run, ingest, analysis and paper scripts
docker/                 Neo4j image and compose file
paper/                  LaTeX source of the paper
tests/                  unit tests
```

## Setup

### Environment

```bash
python -m venv .venv && .venv/bin/pip install -e .[dev]
python -m venv .venv-vllm && .venv-vllm/bin/pip install vllm      # separate venv for the local LLM server
docker build -f docker/Dockerfile.neo4j-community -t witness-lpg-neo4j:2026.10.2-community docker/
cp .env.example .env        # set NEO4J_AUTH=user/password and VLLM_API_KEY=<any string>
```

Scripts read secrets from `.env`. When calling Python directly, load it first:

```bash
set -a; . ./.env; set +a
export PATH=$PWD/.venv-vllm/bin:$PATH     # vLLM needs its ninja on PATH
```

Tested with vLLM 0.32 (CUDA 12.9) on one NVIDIA RTX 5880 Ada (48 GB). Local models are listed in
`configs/models.yaml`; the runner starts and stops vLLM itself (`--start-vllm`).

### Data

Both datasets are pinned to a Hugging Face commit:

```bash
STARK=88269e23e90587f99476c5dd74e235a0877e69be
CB=fd80c26a9f5447e4c9ba952cc70575544117306c

huggingface-cli download snap-stanford/stark --repo-type dataset --revision $STARK \
  --include "skb/prime/processed.zip" "qa/prime/*" --local-dir data/raw/stark/$STARK
unzip data/raw/stark/$STARK/skb/prime/processed.zip -d data/raw/stark/$STARK/skb/prime/processed_x

huggingface-cli download megagonlabs/cypherbench --repo-type dataset --revision $CB \
  --local-dir data/raw/cypherbench/$CB
```

### Graphs

Each graph is loaded once into a read-only Neo4j volume with its vector index. Before a volume is
sealed, every gold query is re-executed and compared with the released answer.

```bash
R=data/raw/stark/$STARK
.venv/bin/python scripts/ingest_graph.py --graph stark_prime \
  --input-dir $R/skb/prime/processed_x/processed --qa-path $R/qa/prime \
  --artifacts-dir artifacts/stark_prime --commit-sha $STARK

R=data/raw/cypherbench/$CB
for g in company fictional_character flight_accident geography movie nba politics art soccer; do
  .venv/bin/python scripts/ingest_graph.py --graph cypherbench_$g \
    --input-dir $R/graphs/simplekg/${g}_simplekg.json \
    --schema-json $R/graphs/schemas/${g}_schema.json \
    --qa-path $R/test.json --artifacts-dir artifacts/cypherbench_$g --commit-sha $CB \
    --max-parity-failures 10
done
```

The seven test graphs are used for the main results; `art` and `soccer` are used for the clean
(never-inspected) question set.

### Baseline and exemplar indexes

```bash
P=data/raw/stark/$STARK/skb/prime/processed_x/processed
# Document index of the STaRK paper, used by bm25 / vss / hybrid_rag / vss_llm_reranker (~45 min on GPU)
.venv/bin/python scripts/build_stark_protocol_index.py --processed-dir $P \
  --out-dir artifacts/stark_prime/stark_protocol --commit-sha $STARK
# Graph files behind the tools of the ARK baseline
.venv/bin/python scripts/build_ark_graph.py --processed-dir $P --out-dir artifacts/stark_prime/ark_graph
```

The STaRK configuration retrieves three solved trajectories as in-context examples
(`traj_exemplars_k: 3`). The bank is built from runs on the STaRK **train** split:

```bash
for c in sx_harvest sx_harvest2; do
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/$c.yaml \
    --run-dir artifacts/runs/$c --start-vllm --resume
done
.venv/bin/python scripts/build_stark_traj_bank.py --run artifacts/runs/sx_harvest \
  --run artifacts/runs/sx_harvest2 --out artifacts/stark_exemplars
```

## Reproducing the experiments

Every run in the paper has one config in `configs/experiments/submission/`. Run a config with:

```bash
run() {   # run CONFIG_NAME MODEL_PROFILE WORKERS
  .venv/bin/python scripts/run_phase_a.py --config configs/experiments/submission/$1.yaml \
    --model-profile $2 --workers $3 --allow-test-eval --start-vllm --resume
}
run main_stark_q14 qwen3_14b_awq_ab 2
```

Runs resume: calling the same command again skips finished questions and re-runs failed ones.
Results go to `artifacts/runs/sub_<name>/` (`outcomes.jsonl`, `traces.jsonl`, `summary.json`).
LLM responses are cached in `artifacts/cache/sub_<name>.sqlite`, so a rerun replays the same
trajectories. Profiles ending in `_ab` and `_par` serve the same model and differ only in GPU memory
and the number of parallel requests; `_ab` with 2 workers is used for the timings in the paper.

Add `--limit-per-split 5` for a smoke test.

### Run list

| Paper | Config | Profile | Workers |
|---|---|---|---|
| Main results, Qwen3-14B | `main_stark_q14`, `main_cb_q14` | `qwen3_14b_awq_ab` | 2 |
| Main results, Qwen3-32B | `main_stark_q32`, `main_cb_q32` | `qwen3_32b_awq_ab` | 4 |
| Main results, Llama-3.1-8B | `main_stark_l8`, `main_cb_l8` | `llama3_1_8b_ab` | 4 |
| Main results, gpt-oss-20b | `main_stark_g20`, `main_cb_g20` | `gpt_oss_20b_ab` | 4 |
| CypherBench zero-shot baseline | `zs_q14`, `zs_q32`, `zs_l8`, `zs_g20` | as for the main runs, but `qwen3_14b_awq_par` for 14B | 4 |
| ARK baseline (1,000 STaRK questions) | `ark_q14`, `ark_l8`, `ark_q32` | as for the main runs, but `qwen3_14b_awq_par` for 14B | 4 |
| ARK port check (STaRK val, Qwen3-8B) | `ark_val_q8` | `qwen3_8b_awq_par` | 4 |
| Other baselines, gpt-oss-20b | `base_stark_g20`, `base_cb_g20` | `gpt_oss_20b_ab` | 4 |
| Clean question set | `clean_stark_q14`, `clean_cb_q14` | `qwen3_14b_awq_par` | 4 |
| No in-context examples | `noex_stark_q14` | `qwen3_14b_awq_par` | 4 |
| Ablations | `abl_stark_*`, `abl_cb_*` | `qwen3_14b_awq_par` | 4 |

The same-backbone STaRK baselines for Qwen3 and Llama (BM25, VSS, hybrid, LLM reranker, free-form
Cypher) come from the full test configs:

```bash
./run_all.sh --benchmark all --model qwen3_14b_awq     # also qwen3_32b_awq, llama3_1_8b
```

**Ablations.** Each ablation config is the main config with one setting changed. Copy the cache of
the main run first, so that every LLM call before the ablated component is replayed:

```bash
for a in configs/experiments/submission/abl_stark_*.yaml; do
  n=$(basename $a .yaml); cp -n artifacts/cache/sub_main_stark_q14.sqlite artifacts/cache/sub_$n.sqlite
  run $n qwen3_14b_awq_par 4
done
for a in configs/experiments/submission/abl_cb_*.yaml; do
  n=$(basename $a .yaml); cp -n artifacts/cache/sub_main_cb_q14.sqlite artifacts/cache/sub_$n.sqlite
  run $n qwen3_14b_awq_par 4
done
```

The configs are written by `scripts/make_submission_configs.py`, which also lists the settings each
ablation changes.

**API models.** The main configs run with any profile in `configs/models.yaml`. Put the key in
`.env` (`OPENAI_API_KEY`, or the variable named by the profile's `api_key_env`) and drop
`--start-vllm`:

```bash
.venv/bin/python scripts/run_phase_a.py --config configs/experiments/submission/main_stark_q14.yaml \
  --model-profile gpt-4.1 --workers 4 --allow-test-eval --resume \
  --run-dir artifacts/runs/sub_main_stark_gpt41
```

**Backbone diagnostic** (why the 8B backbone fails; design in `docs/backbone_diagnostic.md`):

```bash
./run_all.sh --benchmark diag --model <qwen3_32b_awq|qwen3_8b_awq|llama3_1_8b_constrained|qwen3_14b_awq_constrained>
.venv/bin/python scripts/analyze_backbone_diagnostic.py
```

## Tables, figures and checks

All of these read stored runs only; they make no LLM calls.

```bash
export PYTHONPATH=src
# Numbers quoted in the paper for one backbone (main, status, evidence, cost)
.venv/bin/python scripts/paper_evidence/current_version_numbers.py q14 artifacts/paper_evidence/q14.json
# Results table of every run with CIs and paired tests -> results/RESULTS.md, results/results.csv
.venv/bin/python scripts/collect_results.py --runs 'artifacts/runs/sub_*'
# Independent checker, levels 1-3, on every test artifact (boots each graph read-only)
.venv/bin/python scripts/paper_evidence/check_test_artifacts.py artifacts/paper_evidence/checker.jsonl \
  sub_main_stark_q14 sub_main_cb_q14
# Risky constructs in the Cypher written by the text-to-Cypher baselines (safety table)
.venv/bin/python scripts/paper_evidence/baseline_cypher_risk.py artifacts/paper_evidence/baseline_cypher_risk.json
# Evidence figures (selective accuracy, witness size)
.venv/bin/python scripts/paper_evidence/extract_witness_evidence.py artifacts/paper_evidence/rows <run> [<run> ...]
.venv/bin/python scripts/paper_evidence/make_evidence_figures.py artifacts/paper_evidence/q14.json paper/figures
# Diagrams (architecture, flow, real witnesses), with .drawio sources
.venv/bin/python paper/figures/make_figures.py
```

Build the paper:

```bash
cd paper && tectonic main.tex
```

### Checking the evidence of an answer

```bash
.venv/bin/python scripts/check_artifact.py artifacts/runs/sub_main_cb_q14/traces.jsonl [--query-id ID]
.venv/bin/python scripts/check_artifact.py artifacts/runs/sub_main_cb_q14/traces.jsonl --bolt bolt://127.0.0.1:7687
```

Without `--bolt` the checker verifies that each answer follows from the recorded nodes and edges
(level 1). With `--bolt` it also checks them against the graph (levels 2 and 3). Each artifact has an
`evidence_level`: `PROVEN`, `COVERED`, `PARTIAL`, `EMPTY`, `TEXT_ONLY` or `NONE`. A checked artifact
shows that the answer follows from the query that ran, not that the question was understood
correctly.

## Tests

```bash
.venv/bin/python -m pytest tests -q
ruff check src tests
.venv/bin/python -m mypy src
```
