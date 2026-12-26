"""The code defaults are the round-2 final configuration (2026-12-18).

docs/plans/2026-12-17-quality-latency-round2-plan.md: the configuration of the 17/12 full test run
(STaRK hit@1 34.70, CypherBench EX 51.58 with Qwen3-14B) is the default of both the agent budget
and the experiment config, and the full-benchmark configs only add deployment choices.
"""

from __future__ import annotations

from pathlib import Path

from tests.fixtures.budgets import LEGACY_BUDGET_FIELDS
from witness_rag.agent.orchestrator import AgentBudgetConfig
from witness_rag.runtime.experiment import PhaseAConfig, load_phase_a_config

# Deployment choices, not part of the agent's algorithm.
_DEPLOYMENT = {"embedder_device", "workers"}
_RUN_IDENTITY = {"experiment_name", "model_profile", "methods", "splits", "cache_db_path",
                 "run_dir", "reranker_top_k"}
# Round 9 (23/12): trajectory exemplars need a data artifact (the STaRK train bank), so they are
# an experiment default (3, STaRK splits only; budget_for_benchmark) and off in the bare agent.
_EXPERIMENT_ONLY = {"traj_exemplars_k": (0, 3)}


def test_agent_and_experiment_defaults_agree() -> None:
    budget = AgentBudgetConfig()
    phase = PhaseAConfig.model_fields
    shared = set(AgentBudgetConfig.model_fields) & set(phase)
    assert set(LEGACY_BUDGET_FIELDS) <= shared
    for name in shared:
        if name in _EXPERIMENT_ONLY:
            assert (getattr(budget, name), phase[name].default) == _EXPERIMENT_ONLY[name]
            continue
        assert getattr(budget, name) == phase[name].default, name


def test_full_benchmark_configs_use_the_defaults() -> None:
    for name in ("full_stark_prime_test.yaml", "full_cypherbench_test.yaml"):
        cfg = load_phase_a_config(Path("configs/experiments") / name)
        for field, info in PhaseAConfig.model_fields.items():
            if field in _DEPLOYMENT | _RUN_IDENTITY:
                continue
            assert getattr(cfg, field) == info.default, (name, field)
