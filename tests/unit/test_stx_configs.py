"""Round 9: the stx A/B configs (docs/round9_notes.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from witness_rag.runtime.experiment import PhaseAConfig, _load_queries, load_phase_a_config

CFG = Path("configs/experiments")
SLICES = ("s6", "s5", "s5b")
PLAN_FLAGS = ("plan_semantic_soft", "plan_attr_schema_check")  # default on since 24/12 (round 10)
GRAPH_FLAGS = ("graph_evidence_rerank", "graph_evidence_candidates")  # same, round 11
RUNS = Path("artifacts/runs")
QA = Path("data/raw/stark/88269e23e90587f99476c5dd74e235a0877e69be/qa/prime")


def test_tx_configs_match_base_except_flag_and_cache() -> None:
    identity = {"experiment_name", "cache_db_path", "run_dir", "traj_exemplars_k"}
    for s in SLICES:
        base = load_phase_a_config(CFG / f"{s}_r9base.yaml").model_dump()
        tx = load_phase_a_config(CFG / f"{s}_r9tx.yaml").model_dump()
        assert base["traj_exemplars_k"] == 0 and tx["traj_exemplars_k"] == 3
        assert {k for k in base if base[k] != tx[k]} == identity, s
        assert tx["cache_db_path"] == f"artifacts/cache/{s}_r9tx.sqlite"


def test_r9_base_uses_the_current_defaults() -> None:
    skip = {"experiment_name", "model_profile", "methods", "splits", "cache_db_path", "run_dir",
            "embedder_device", "workers", "vllm_bin"}
    for s in SLICES:
        cfg = load_phase_a_config(CFG / f"{s}_r9base.yaml")
        assert cfg.traj_exemplars_k == 0  # pinned when traj_exemplars_k 3 became the default
        for name, info in PhaseAConfig.model_fields.items():
            if name not in skip | {"traj_exemplars_k", *PLAN_FLAGS, *GRAPH_FLAGS}:
                assert getattr(cfg, name) == info.default, (s, name)


@pytest.mark.skipif(not QA.exists(), reason="STaRK QA not present")
def test_r9_slices_are_the_old_slices() -> None:
    for s in SLICES:
        old = load_phase_a_config(CFG / f"{s}_base1.yaml").splits[0]
        new = load_phase_a_config(CFG / f"{s}_r9base.yaml").splits[0]
        assert old == new
        ids = {q.query_id for q in _load_queries(new, seed=42, limit=None, allow_test_eval=False)}
        assert len(ids) == 300
        if (RUNS / f"{s}_base1" / "outcomes.jsonl").exists():
            ran = {json.loads(x)["query_id"]
                   for x in (RUNS / f"{s}_base1" / "outcomes.jsonl").read_text().splitlines()
                   if x.strip()}
            assert ids == ran, s


@pytest.mark.skipif(not QA.exists(), reason="STaRK QA not present")
def test_harvest_batches_are_disjoint_train_questions() -> None:
    def ids(name: str, seed: int) -> set[str]:
        cfg = load_phase_a_config(CFG / f"{name}.yaml")
        assert cfg.seed == seed and cfg.splits[0].split == "train"
        return {q.query_id for q in _load_queries(cfg.splits[0], seed=cfg.seed, limit=None,
                                                  allow_test_eval=False)}

    one, two = ids("sx_harvest", 42), ids("sx_harvest2", 43)
    assert len(one) == len(two) == 1500 and not one & two
    three = ids("sx_harvest3", 44)  # round 10: every other train question
    assert len(three) == 3162 and not three & (one | two)
    assert load_phase_a_config(CFG / "sx_harvest3.yaml").traj_exemplars_k == 3


def test_r9_test_config_matches_the_test_config() -> None:
    base = load_phase_a_config(CFG / "full_stark_prime_test.yaml").model_dump()
    tx = load_phase_a_config(CFG / "full_stark_prime_test_r9tx.yaml").model_dump()
    # since the flips the test config itself runs with the exemplars (23/12) and the round-10
    # plan flags and round-11 graph evidence (24/12); r9tx pins the latter two off
    assert {k for k in base if base[k] != tx[k]} == {
        "experiment_name", "run_dir", "cache_db_path", *PLAN_FLAGS, *GRAPH_FLAGS}
    assert tx["traj_exemplars_k"] == base["traj_exemplars_k"] == 3
    assert tx["cache_db_path"] == "artifacts/cache/full_r9tx_stark.sqlite"


def test_traj_exemplars_are_the_stark_default_and_off_for_cypherbench() -> None:
    """User OK 23/12: traj_exemplars_k 3 is the default for STaRK; CB (Regime A) never uses it."""
    from witness_rag.agent.orchestrator import AgentBudgetConfig
    from witness_rag.runtime.experiment import budget_for_benchmark

    assert PhaseAConfig.model_fields["traj_exemplars_k"].default == 3
    assert AgentBudgetConfig().traj_exemplars_k == 0  # library default: needs a data artifact
    budget = AgentBudgetConfig(traj_exemplars_k=3)
    assert budget_for_benchmark(budget, "stark").traj_exemplars_k == 3
    assert budget_for_benchmark(budget, "cypherbench").traj_exemplars_k == 0
    assert load_phase_a_config(CFG / "full_stark_prime_test.yaml").traj_exemplars_k == 3


def test_earlier_stark_experiments_stay_reproducible() -> None:
    """Every STaRK experiment that ran before the flip pins traj_exemplars_k: 0."""
    current = {"full_stark_prime_test.yaml", "full_stark_prime_test_r9tx.yaml", "s6_r9tx.yaml",
               "s5_r9tx.yaml", "s5b_r9tx.yaml", "sx_harvest3.yaml"}
    current |= {f"{s}_r10{arm}.yaml" for s in SLICES for arm in ("base", "a", "p1", "p12")}
    # Round 11 step 0 compares the current defaults with older settings (test_r11_step0_configs).
    current |= {p.name for p in CFG.glob("r11s0_*_sx_def.yaml")}
    # Round 11 graph evidence runs on top of the current defaults.
    current |= {p.name for p in CFG.glob("r11g_*.yaml")}
    for path in sorted(CFG.glob("*.yaml")):
        text = path.read_text()
        if path.name in current or "benchmark: stark" not in text or "splits:" not in text:
            continue
        assert load_phase_a_config(path).traj_exemplars_k == 0, path.name


def test_r10_ab_configs_differ_only_in_the_bank() -> None:
    """Round 10 (docs/round10_notes.md): control = r9tx replayed; treatment = bank v2 only."""
    identity = {"experiment_name", "cache_db_path", "run_dir"}
    for s in SLICES:
        r9 = load_phase_a_config(CFG / f"{s}_r9tx.yaml").model_dump()
        base = load_phase_a_config(CFG / f"{s}_r10base.yaml").model_dump()
        tx = load_phase_a_config(CFG / f"{s}_r10a.yaml").model_dump()
        assert {k for k in r9 if r9[k] != base[k]} == identity, s
        assert {k for k in base if base[k] != tx[k]} == identity | {"traj_exemplars_dir"}, s
        assert base["traj_exemplars_dir"] == "artifacts/stark_exemplars"
        assert tx["traj_exemplars_dir"] == "artifacts/stark_exemplars_v2"
        assert tx["cache_db_path"] == f"artifacts/cache/{s}_r10a.sqlite"


def test_r10_plan_mode_arms_differ_only_in_the_flags() -> None:
    """Round 10 §5: P1 / P1+P2 arms = control + flags; train probes = their base run + P1+P2."""
    identity = {"experiment_name", "cache_db_path", "run_dir"}
    p1, p12 = {"plan_semantic_soft"}, {"plan_semantic_soft", "plan_attr_schema_check"}
    pairs = [(f"{s}_r10base", f"{s}_r10p1", p1) for s in SLICES]
    pairs += [(f"{s}_r10base", f"{s}_r10p12", p12) for s in SLICES]
    pairs += [("sx32_probe", "sx32_p12", p12)]
    for base_name, arm_name, flags in pairs:
        base = load_phase_a_config(CFG / f"{base_name}.yaml").model_dump()
        arm = load_phase_a_config(CFG / f"{arm_name}.yaml").model_dump()
        assert {k for k in base if base[k] != arm[k]} == identity | flags, arm_name
        assert all(arm[f] is True for f in flags)
        assert arm["cache_db_path"] == f"artifacts/cache/{arm_name}.sqlite"


@pytest.mark.skipif(not QA.exists(), reason="STaRK QA not present")
def test_sx14_p12_runs_the_probe_questions_like_sx_harvest() -> None:
    harvest = load_phase_a_config(CFG / "sx_harvest.yaml")
    arm = load_phase_a_config(CFG / "sx14_p12.yaml")
    probe = load_phase_a_config(CFG / "sx32_probe.yaml")
    a, h = arm.model_dump(), harvest.model_dump()
    assert {k for k in a if a[k] != h[k]} == {
        "experiment_name", "cache_db_path", "run_dir", "splits", "plan_semantic_soft",
        "plan_attr_schema_check",
    }

    def ids(cfg: PhaseAConfig) -> set[str]:
        return {q.query_id for q in _load_queries(cfg.splits[0], seed=cfg.seed, limit=None,
                                                  allow_test_eval=False)}

    assert ids(arm) == ids(probe) and len(ids(arm)) == 300
    assert ids(arm) <= ids(harvest)


def test_plan_flags_are_on_by_default_and_pinned_off_in_earlier_stark_experiments() -> None:
    """User OK 24/12: P1 + P2 are the default; experiments that ran before the flip pin them."""
    on = {f"{s}_r10p12.yaml" for s in SLICES} | {"sx14_p12.yaml", "sx32_p12.yaml",
                                                "full_stark_prime_test.yaml"}
    on |= {f"r11s0_{m}_sx_{arm}.yaml" for m in ("g20", "q32", "l8") for arm in ("def", "nok")}
    on |= {f"r11g_{m}_{arm}.yaml" for m in (*SLICES, "g20", "q32", "l8") for arm in ("g1", "g2")}
    for path in sorted(CFG.glob("*.yaml")):
        text = path.read_text()
        if "benchmark: stark" not in text or "splits:" not in text:
            continue
        cfg = load_phase_a_config(path)
        got = tuple(getattr(cfg, f) for f in PLAN_FLAGS)
        if path.name in on:
            assert got == (True, True), path.name
        else:
            assert got == ("_r10p1." in path.name, False), path.name


def test_graph_evidence_is_on_by_default_and_pinned_off_in_earlier_stark_experiments() -> None:
    """User OK 24/12: G1 + G2 are the default; experiments that ran before the flip pin them."""
    for path in sorted(CFG.glob("*.yaml")):
        text = path.read_text()
        if "benchmark: stark" not in text or "splits:" not in text:
            continue
        cfg = load_phase_a_config(path)
        g1 = path.name == "full_stark_prime_test.yaml" or path.name.startswith("r11g_")
        g2 = g1 and not path.name.endswith("_g1.yaml")
        assert (cfg.graph_evidence_rerank, cfg.graph_evidence_candidates) == (
            5 if g1 else 0, g2), path.name
    full = load_phase_a_config(CFG / "full_stark_prime_test.yaml")
    assert full.cache_db_path == "artifacts/cache/full_r11_stark.sqlite"
