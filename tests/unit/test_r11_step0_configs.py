"""Round 11 step 0: do the defaults tuned on Qwen3-14B carry over to other LLMs?"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.runtime.experiment import (
    PhaseAConfig,
    _load_queries,
    budget_for_benchmark,
    load_phase_a_config,
)

CFG = Path("configs/experiments")
QA = Path("data/raw/stark/88269e23e90587f99476c5dd74e235a0877e69be/qa/prime")
CB = Path("data/raw/cypherbench/fd80c26a9f5447e4c9ba952cc70575544117306c/train.json")
BANK = Path("artifacts/stark_exemplars/bank.jsonl")
IDENTITY = {"experiment_name", "cache_db_path", "run_dir"}
RUN_FIELDS = IDENTITY | {"model_profile", "methods", "splits", "seed", "embedder_device",
                         "workers", "vllm_bin"}
GRAPH_FLAGS = {"graph_evidence_rerank": 0, "graph_evidence_candidates": False}
ARMS = {"sx": ("def", "nok", "old"), "cb": ("def", "old")}
CASES = [("g20", "sx"), ("g20", "cb"), ("q32", "sx"), ("q32", "cb"), ("l8", "sx")]


def _cfg(model: str, bench: str, arm: str) -> PhaseAConfig:
    return load_phase_a_config(CFG / f"r11s0_{model}_{bench}_{arm}.yaml")


@pytest.mark.parametrize(("model", "bench"), CASES)
def test_default_arm_is_the_current_default(model: str, bench: str) -> None:
    cfg = _cfg(model, bench, "def")
    # Defaults switched on after this run (24/12 and 25/12).
    pinned = GRAPH_FLAGS if bench == "sx" else {"ast_repair_v5": False}
    assert all(getattr(cfg, name) == value for name, value in pinned.items())
    for name, info in PhaseAConfig.model_fields.items():
        if name not in RUN_FIELDS | pinned.keys():
            assert getattr(cfg, name) == info.default, name


@pytest.mark.parametrize(("model", "bench"), CASES)
def test_other_arms_differ_only_in_agent_settings(model: str, bench: str) -> None:
    base = _cfg(model, bench, "def").model_dump()
    for arm in ARMS[bench][1:]:
        other = _cfg(model, bench, arm).model_dump()
        diff = {k for k in base if base[k] != other[k]}
        assert diff >= IDENTITY
        assert not diff & (RUN_FIELDS - IDENTITY)
        if arm == "nok":
            assert diff == IDENTITY | {"traj_exemplars_k"}
        else:  # before tuning, but with the budget and planner of the first full test runs
            assert other["max_total_tokens"] == 160000 and other["clause_planning"] == "llm"
            assert not other["ast_repair_v2"] and not other["anchor_completion"]
            assert other["traj_exemplars_k"] == 0


@pytest.mark.skipif(not (QA.exists() and BANK.exists()), reason="STaRK QA or bank not present")
def test_stark_questions_are_not_in_the_exemplar_bank() -> None:
    bank = {str(json.loads(x)["qid"]) for x in BANK.read_text().splitlines() if x.strip()}
    for model, n in (("g20", 600), ("q32", 300), ("l8", 300)):
        cfg = _cfg(model, "sx", "def")
        ids = {q.query_id for q in _load_queries(cfg.splits[0], seed=cfg.seed, limit=None,
                                                 allow_test_eval=False)}
        assert len(ids) == n and not ids & bank


@pytest.mark.skipif(not CB.exists(), reason="CypherBench QA not present")
def test_cypherbench_questions_are_unused_dev_questions() -> None:
    cfg = _cfg("g20", "cb", "def")
    for split in cfg.splits:
        assert split.split == "dev"
        ids = {q.query_id for q in _load_queries(split, seed=cfg.seed, limit=None,
                                                 allow_test_eval=False)}
        used = Path(f"configs/query_sets/{split.name}_r9_exclude.txt").read_text().split("\n")
        assert len(ids) == 100 and not ids & set(used)


def test_alias_run_repeats_the_gpt_oss_default_run() -> None:
    """scripts/r11al.sh: treatment = r11s0_g20_cb_def with interchangeable field names."""
    base = _cfg("g20", "cb", "def").model_dump()
    treat = load_phase_a_config(CFG / "r11al_g20_cb.yaml").model_dump()
    assert {k for k in base if base[k] != treat[k]} == IDENTITY
    assert treat["endpoint_aliases"] is True  # the control ran on code without the flag


@pytest.mark.parametrize("mode", ["chain", "schema"])
def test_hop_var_runs_differ_from_the_alias_run_only_in_the_flag(mode: str) -> None:
    """scripts/r11hv.sh."""
    base = load_phase_a_config(CFG / "r11al_g20_cb.yaml").model_dump()
    treat = load_phase_a_config(CFG / f"r11hv_g20_cb_{mode}.yaml").model_dump()
    assert {k for k in base if base[k] != treat[k]} == IDENTITY | {"infer_hop_vars"}
    assert treat["infer_hop_vars"] == mode


@pytest.mark.parametrize(("name", "base"), [
    ("s6", "s6_r10p12"), ("s5", "s5_r10p12"), ("s5b", "s5b_r10p12"),
    ("g20", "r11s0_g20_sx_def"), ("q32", "r11s0_q32_sx_def"), ("l8", "r11s0_l8_sx_def"),
])
def test_graph_evidence_runs_differ_from_their_control_only_in_the_flags(
    name: str, base: str
) -> None:
    """scripts/r11g.sh."""
    control = load_phase_a_config(CFG / f"{base}.yaml").model_dump()
    g1 = load_phase_a_config(CFG / f"r11g_{name}_g1.yaml").model_dump()
    g2 = load_phase_a_config(CFG / f"r11g_{name}_g2.yaml").model_dump()
    assert {k for k in control if control[k] != g1[k]} == IDENTITY | {"graph_evidence_rerank"}
    assert {k for k in g1 if g1[k] != g2[k]} == IDENTITY | {"graph_evidence_candidates"}
    assert g1["graph_evidence_rerank"] == 5 and g2["graph_evidence_candidates"] is True


@pytest.mark.parametrize(("treat", "control", "extra"), [
    ("r11v5_q14_v5", "r11v5_q14_base", set()), ("r11v5_g20_v5", "r11al_g20_cb", set()),
    # The Qwen3-32B control ran on code without the field aliases.
    ("r11v5_q32_v5", "r11s0_q32_cb_def", {"endpoint_aliases"}),
])
def test_ast_repair_v5_runs_differ_from_their_control_only_in_the_flag(
    treat: str, control: str, extra: set[str]
) -> None:
    """scripts/r11v5.sh."""
    a = load_phase_a_config(CFG / f"{control}.yaml").model_dump()
    b = load_phase_a_config(CFG / f"{treat}.yaml").model_dump()
    assert {k for k in a if a[k] != b[k]} == IDENTITY | {"ast_repair_v5"} | extra
    assert b["ast_repair_v5"] is True


def test_ast_repair_v5_is_a_cypherbench_default_and_pinned_off_in_earlier_experiments() -> None:
    """Passed every gate on 25/12 on CypherBench only, so STaRK splits run without it."""
    budget = AgentBudgetConfig()
    assert budget_for_benchmark(budget, "cypherbench").ast_repair_v5 is True
    assert budget_for_benchmark(budget, "stark").ast_repair_v5 is False
    for path in sorted(CFG.glob("*.yaml")):
        text = path.read_text()
        if "benchmark: cypherbench" not in text or "splits:" not in text:
            continue
        on = path.name == "full_cypherbench_test.yaml" or (
            path.name.startswith("r11v5_") and path.name.endswith("_v5.yaml"))
        assert load_phase_a_config(path).ast_repair_v5 is on, path.name
    full = load_phase_a_config(CFG / "full_cypherbench_test.yaml")
    assert full.cache_db_path == "artifacts/cache/full_r11_cypherbench.sqlite"


@pytest.mark.skipif(not CB.exists(), reason="CypherBench QA not present")
def test_ast_repair_v5_questions_were_never_used_before() -> None:
    cfg = load_phase_a_config(CFG / "r11v5_q14_base.yaml")
    earlier = _cfg("g20", "cb", "def")
    for split, old, n in zip(cfg.splits, earlier.splits, (400, 400, 142), strict=True):
        assert split.split == "dev"
        ids, step0 = (
            {q.query_id for q in _load_queries(s, seed=c.seed, limit=None, allow_test_eval=False)}
            for s, c in ((split, cfg), (old, earlier))
        )
        used = Path(f"configs/query_sets/{split.name}_r11_exclude.txt").read_text().split()
        assert len(ids) == n and not ids & (set(used) | step0)
