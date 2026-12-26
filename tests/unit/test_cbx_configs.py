"""Round 8 Task 6: the cbx A/B configs (docs/round8_notes.md §2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from witness_rag.runtime.experiment import _load_queries, load_phase_a_config
from witness_rag.runtime.query_sets import read_query_id_file

CFG = Path("configs/experiments")
SLICES = ("cb8", "cb6", "cb7")
RUNS = Path("artifacts/runs")
QA = Path("data/raw/cypherbench/fd80c26a9f5447e4c9ba952cc70575544117306c/train.json")


def _ids(run: str) -> set[str]:
    path = RUNS / run / "outcomes.jsonl"
    return {json.loads(x)["query_id"] for x in path.read_text().splitlines() if x.strip()}


def test_all_cbx_configs_load() -> None:
    for s in SLICES:
        base = load_phase_a_config(CFG / f"{s}_r8base.yaml")
        ex = load_phase_a_config(CFG / f"{s}_r8ex.yaml")
        assert base.ast_exemplars_k == 0 and ex.ast_exemplars_k == 3
        assert [sp.dataset for sp in base.splits] == ["art", "soccer", "terrorist_attack"]
        assert all(sp.num_queries == 150 for sp in base.splits)


def test_ex_configs_match_base_except_flag_and_cache() -> None:
    identity = {"experiment_name", "cache_db_path", "run_dir", "ast_exemplars_k"}
    for s in SLICES:
        base = load_phase_a_config(CFG / f"{s}_r8base.yaml").model_dump()
        ex = load_phase_a_config(CFG / f"{s}_r8ex.yaml").model_dump()
        assert {k for k in base if base[k] != ex[k]} == identity, s
        assert ex["cache_db_path"] == f"artifacts/cache/{s}_r8ex.sqlite"


def test_r8_base_uses_the_current_defaults() -> None:
    from witness_rag.runtime.experiment import PhaseAConfig

    skip = {"experiment_name", "model_profile", "methods", "splits", "cache_db_path", "run_dir",
            "embedder_device", "workers", "vllm_bin"}
    for s in SLICES:
        cfg = load_phase_a_config(CFG / f"{s}_r8base.yaml")
        for name, info in PhaseAConfig.model_fields.items():
            if name == "ast_repair_v5":  # default since 2026-12-25, after these runs
                assert cfg.ast_repair_v5 is False, s
            elif name not in skip:
                assert getattr(cfg, name) == info.default, (s, name)


@pytest.mark.skipif(not QA.exists() or not (RUNS / "cb7_base1").exists(),
                    reason="CypherBench train / earlier dev runs not present")
def test_cb8_is_disjoint_from_used_ids() -> None:
    used: set[str] = set()
    for run in [p.name for p in RUNS.iterdir()
                if p.is_dir() and p.name.startswith("cb") and not p.name.startswith("cb8")]:
        if (RUNS / run / "outcomes.jsonl").exists():
            used |= _ids(run)
    cfg = load_phase_a_config(CFG / "cb8_r8base.yaml")
    for sp in cfg.splits:
        assert sp.exclude_query_ids_path is not None
        excluded = read_query_id_file(Path(sp.exclude_query_ids_path))
        qids = {q.query_id for q in _load_queries(sp, seed=cfg.seed, limit=None,
                                                    allow_test_eval=False)}
        assert len(qids) == 150
        assert not qids & used, sp.dataset
        assert not qids & excluded


@pytest.mark.skipif(not (RUNS / "cb6_base1").exists() or not (RUNS / "cb7_base1").exists(),
                    reason="earlier dev runs not present")
@pytest.mark.parametrize("slice_name", ["cb6", "cb7"])
def test_old_slices_keep_their_questions(slice_name: str) -> None:
    cfg = load_phase_a_config(CFG / f"{slice_name}_r8base.yaml")
    qids = {q.query_id for sp in cfg.splits
            for q in _load_queries(sp, seed=cfg.seed, limit=None, allow_test_eval=False)}
    assert qids == _ids(f"{slice_name}_base1")


def test_cb9_shape_config_differs_only_by_shape_flags() -> None:
    base = load_phase_a_config(CFG / "cb9_r8base.yaml").model_dump()
    shp = load_phase_a_config(CFG / "cb9_shape.yaml").model_dump()
    assert {k for k in base if base[k] != shp[k]} == {
        "experiment_name", "cache_db_path", "run_dir", "ast_exemplars_k", "ast_exemplars_shape"}
    assert shp["ast_exemplars_k"] == 3 and shp["ast_exemplars_min_shape_conf"] == 0.7


@pytest.mark.skipif(not QA.exists() or not (RUNS / "cb8_r8base").exists(),
                    reason="CypherBench train / earlier dev runs not present")
def test_cb9_is_disjoint_from_every_used_dev_question() -> None:
    used: set[str] = set()
    for run in [p.name for p in RUNS.iterdir() if p.is_dir() and p.name.startswith("cb")
                and not p.name.startswith("cb9")]:
        if (RUNS / run / "outcomes.jsonl").exists():
            used |= _ids(run)
    cfg = load_phase_a_config(CFG / "cb9_r8base.yaml")
    for sp in cfg.splits:
        qids = {q.query_id for q in _load_queries(sp, seed=cfg.seed, limit=None,
                                                    allow_test_eval=False)}
        assert len(qids) == 150 and not qids & used, sp.dataset
