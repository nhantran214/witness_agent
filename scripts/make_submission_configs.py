"""Write the configs of the submission runs (docs/submission_runs.md) from the full-test ones.

Each config is the full-system config plus the few lines listed below, so a run can only differ
from the main run in what its row says. Also writes the lists of questions used while developing
(any run before 2026-12-25), which the untouched evaluation excludes.

Usage: python scripts/make_submission_configs.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

OUT = Path("configs/experiments/submission")
CLEAN = Path("configs/query_sets")
STARK, CB = "full_stark_prime_test", "full_cypherbench_test"

# Ablations on the full test set: they change nothing before the last LLM call, so every earlier
# call is replayed from the cache of the main run.
AFTER_LLM: dict[str, dict[str, Any]] = {
    "no_tier2": {"witness_rerank_mode": "deterministic"},
    "view_node": {"tier2_view": "node"},
    "view_trace": {"tier2_view": "trace"},
    "no_graph_evidence": {"graph_evidence_rerank": 0, "graph_evidence_candidates": False},
    "no_type_guard": {"answer_type_guard": False},
}
# Ablations that change the course of the agent: STaRK 1,000 random questions, CypherBench 100 per
# graph, seed 42; paired with the main run on the same questions.
ONLINE_STARK: dict[str, dict[str, Any]] = {
    "no_gate": {"verifier_gate": False},
    "no_intersect": {"disabled_operators": ["PATTERN_INTERSECT"]},
    "no_anchor_completion": {"anchor_completion": False},
}
ONLINE_CB: dict[str, dict[str, Any]] = {
    "no_gate": {"verifier_gate": False},
    "no_ast_repair": {"ast_repair": False},
    "no_compile_first": {"regime_a_compile_first": False},
    "no_shaping": {"answer_shaping": False},
    "no_lock": {"reciprocity_lock": False},
}


def base(name: str) -> dict[str, Any]:
    cfg: dict[str, Any] = yaml.safe_load((Path("configs/experiments") / f"{name}.yaml").read_text())
    cfg["methods"] = ["witness_agent"]
    cfg["splits"] = [s for s in cfg["splits"] if s["split"] == "test"]
    for s in cfg["splits"]:
        s.pop("methods", None)
    return cfg


def write(name: str, cfg: dict[str, Any], *, cache: str | None = None, **update: Any) -> None:
    cfg = {**cfg, "experiment_name": f"sub_{name}", "run_dir": f"artifacts/runs/sub_{name}",
           "cache_db_path": f"artifacts/cache/sub_{cache or name}.sqlite", **update}
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    (OUT / f"{name}.yaml").write_text("# Written by scripts/make_submission_configs.py.\n" + text)


def with_splits(cfg: dict[str, Any], **update: Any) -> dict[str, Any]:
    return {**cfg, "splits": [{**s, **update} for s in cfg["splits"]]}


def used_questions() -> dict[str, set[str]]:
    """Dataset -> ids of every question an earlier run answered."""
    used: dict[str, set[str]] = defaultdict(set)
    for path in sorted(Path("artifacts/runs").glob("*/outcomes.jsonl")):
        if path.parent.name.startswith("sub_"):
            continue
        for line in path.open():
            if line.strip():
                o = json.loads(line)
                name = "stark_prime" if o["benchmark"] == "stark" else o["split"].split("_dev")[0]
                used[name].add(o["query_id"])
    return used


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stark, cb = base(STARK), base(CB)

    for model in ("q14", "q32", "l8", "g20"):
        write(f"main_stark_{model}", stark)
        write(f"main_cb_{model}", cb)
    write("noex_stark_q14", stark, traj_exemplars_k=0)
    for name, update in AFTER_LLM.items():
        write(f"abl_stark_{name}", stark, cache="abl_stark_after", **update)
    for name, update in ONLINE_STARK.items():
        write(f"abl_stark_{name}", with_splits(stark, num_queries=1000), **update)
    for name, update in ONLINE_CB.items():
        write(f"abl_cb_{name}", with_splits(cb, num_queries=100), **update)

    used = used_questions()
    for name in ("stark_prime", "cypherbench_art", "cypherbench_soccer"):
        lines = "\n".join(sorted(used[name]))
        (CLEAN / f"{name}_used_before_submission.txt").write_text(lines + "\n")
    clean = {"exclude_query_ids_path": str(CLEAN / "stark_prime_used_before_submission.txt")}
    s = stark["splits"][0]
    write("clean_stark_q14", {**stark, "splits": [
        {**s, **clean, "name": "stark_prime_val_clean", "split": "val"},
        {**s, "name": "stark_prime_human", "split": "human_generated_eval"},
    ]})
    c = cb["splits"][0]
    graphs = Path(c["qa_path"]).parent / "graphs/schemas"
    write("clean_cb_q14", {**cb, "splits": [
        {**c, "name": f"cypherbench_{g}_clean", "dataset": g, "split": "train",
         "graph_profile": f"cypherbench_{g}", "artifacts_dir": f"artifacts/cypherbench_{g}",
         "qa_path": str(Path(c["qa_path"]).with_name("train.json")),
         "schema_json_path": str(graphs / f"{g}_schema.json"),
         "exclude_query_ids_path": str(CLEAN / f"cypherbench_{g}_used_before_submission.txt"),
         "num_queries": n}
        for g, n in (("art", 700), ("soccer", 300))
    ]})
    print(f"{len(list(OUT.glob('*.yaml')))} configs in {OUT}")


if __name__ == "__main__":
    main()
