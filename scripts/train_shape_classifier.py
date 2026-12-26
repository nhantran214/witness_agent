"""Round 8b: train the exemplar shape classifier on CB dev clause plans (round8_notes §5).

Rows: the initial clause plan of every question in artifacts/runs/<run>/traces.jsonl (runs given by
prefix), labelled with the gold MATCH shape (`from_template.match_category`) from train.json.
Questions of --exclude-config (the A/B slice) are dropped. Reports leave-one-graph-out accuracy,
then fits on all rows and writes <out>/shape_clf.joblib and <out>/shape_clf.json.

    python scripts/train_shape_classifier.py --out artifacts/cb_exemplars \
        --run-prefixes cb4,cb6,cb7,cb8 --exclude-config configs/experiments/cb9_r8base.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from witness_rag.exemplars.shape import FEATURES_VERSION, ShapeClassifier
from witness_rag.ingest.cypherbench_loader import load_cypherbench_questions
from witness_rag.runtime.experiment import _load_queries, load_phase_a_config

QA = Path("data/raw/cypherbench/fd80c26a9f5447e4c9ba952cc70575544117306c/train.json")
GRAPHS = ("art", "soccer", "terrorist_attack")


def collect_rows(
    runs_dir: Path, prefixes: list[str], gold_shape: dict[str, tuple[str, str, str]],
    exclude: set[str],
) -> dict[str, tuple[str, list[str], str, str]]:
    """qid -> (question, clause types, shape, graph); the first plan seen per question."""
    rows: dict[str, tuple[str, list[str], str, str]] = {}
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if not any(run.name.startswith(pre) for pre in prefixes):
            continue
        traces = run / "traces.jsonl"
        if not traces.exists():
            continue
        for line in traces.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            qid = t["request"]["query_id"]
            if qid in rows or qid in exclude or qid not in gold_shape:
                continue
            question, shape, graph = gold_shape[qid]
            types = [c["type"] for c in t["initial_plan"]["clauses"]]
            rows[qid] = (question, types, shape, graph)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/cb_exemplars"))
    ap.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    ap.add_argument("--run-prefixes", default="cb4,cb6,cb7,cb8")
    ap.add_argument("--exclude-config", type=Path, default=None)
    args = ap.parse_args()
    gold = {
        q.qid: (q.question, q.match_category, g)
        for g in GRAPHS for q in load_cypherbench_questions(QA, graph_filter=g)
    }
    exclude: set[str] = set()
    if args.exclude_config is not None:
        cfg = load_phase_a_config(args.exclude_config)
        for sp in cfg.splits:
            exclude |= {q.query_id for q in _load_queries(sp, seed=cfg.seed, limit=None,
                                                          allow_test_eval=False)}
    rows = collect_rows(args.runs_dir, args.run_prefixes.split(","), gold, exclude)
    report: dict[str, Any] = {"features_version": FEATURES_VERSION, "n": len(rows),
                              "excluded_qids": len(exclude), "held_out_graph_acc": {}}
    for g in GRAPHS:
        tr = [r for r in rows.values() if r[3] != g]
        te = [r for r in rows.values() if r[3] == g]
        if not tr or not te:
            continue
        clf = ShapeClassifier.fit([r[0] for r in tr], [r[1] for r in tr], [r[2] for r in tr])
        acc = sum(clf.predict(r[0], r[1])[0] == r[2] for r in te) / len(te)
        report["held_out_graph_acc"][g] = round(acc, 4)
    clf = ShapeClassifier.fit([r[0] for r in rows.values()], [r[1] for r in rows.values()],
                              [r[2] for r in rows.values()])
    clf.save(args.out / "shape_clf.joblib")
    (args.out / "shape_clf.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
