"""Round 9 follow-up (docs/round9_notes.md §7): exemplars two models harvest on the same questions.

Applies the harvest filter of scripts/build_stark_traj_bank.py (hit@1 = 1, own witness, no verifier
rejection, top-1 not from anchor completion) to a base run (Qwen3-14B, artifacts/runs/sx_harvest)
and a probe run (Qwen3-32B, artifacts/runs/sx32_probe) on the probe's ids, per gold answer type.

Usage: python scripts/sx32_probe_report.py --base artifacts/runs/sx_harvest \
           --probe artifacts/runs/sx32_probe \
           --ids configs/query_sets/stark_prime_train_sx32_probe_ids.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stark_traj_bank import collect  # noqa: E402

from witness_rag.eval.paired import mcnemar_exact  # noqa: E402
from witness_rag.runtime.query_sets import read_query_id_file  # noqa: E402

STARK = Path("data/raw/stark/88269e23e90587f99476c5dd74e235a0877e69be")


def gold_types() -> dict[str, str]:
    """Query id -> node type of its first gold answer ('gene/protein' -> 'gene_protein')."""
    import torch

    proc = STARK / "skb/prime/processed_x/processed"
    node_types = torch.load(proc / "node_types.pt")
    names = pickle.loads((proc / "node_type_dict.pkl").read_bytes())
    out = {}
    with (STARK / "qa/prime/stark_qa/stark_qa.csv").open() as fh:
        for row in csv.DictReader(fh):
            first = json.loads(row["answer_ids"])[0]
            out[row["id"]] = str(names[int(node_types[first])]).replace("/", "_")
    return out


def _rows(path: Path, ids: frozenset[str], qid_of: Any) -> list[str]:
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and qid_of(json.loads(line)) in ids:
            keep.append(line)
    return keep


def restricted(run: Path, ids: frozenset[str], out: Path) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Copy of `run` holding only the rows of `ids`; also its last outcome row per question."""
    out.mkdir()
    o_rows = _rows(run / "outcomes.jsonl", ids,
                   lambda o: o["query_id"] if o.get("method") == "witness_agent" else None)
    (out / "outcomes.jsonl").write_text("\n".join(o_rows) + "\n")
    (out / "traces.jsonl").write_text(
        "\n".join(_rows(run / "traces.jsonl", ids, lambda t: t["request"]["query_id"])) + "\n")
    last = {json.loads(r)["query_id"]: json.loads(r) for r in o_rows}
    return out, last


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    args = ap.parse_args()
    ids = read_query_id_file(args.ids)
    types = gold_types()
    with tempfile.TemporaryDirectory() as td:
        b_dir, b_out = restricted(args.base, ids, Path(td) / "base")
        p_dir, p_out = restricted(args.probe, ids, Path(td) / "probe")
        b_recs, b_stats = collect(b_dir)
        p_recs, p_stats = collect(p_dir)
    common = sorted(set(b_out) & set(p_out), key=int)
    if len(common) != len(ids):
        print(f"REFUSED: {len(common)} questions in both runs, expected {len(ids)}")
        return 2
    b_keep = {r.qid for r in b_recs}
    p_keep = {r.qid for r in p_recs}

    def hit(o: dict[str, Any]) -> bool:
        return float(o["scores"].get("hit@1", 0.0)) >= 1.0

    def mean(rows: list[dict[str, Any]], key: str) -> float:
        return sum(float(r[key]) for r in rows) / len(rows)

    b_rows = [b_out[q] for q in common]
    p_rows = [p_out[q] for q in common]
    only_b = sum(1 for q in common if hit(b_out[q]) and not hit(p_out[q]))
    only_p = sum(1 for q in common if hit(p_out[q]) and not hit(b_out[q]))
    title = f"# Harvest probe: {args.base.name} vs {args.probe.name} ({len(common)} questions)"
    lines = [title, ""]
    lines += ["| | base | probe |", "|---|---|---|"]
    for k in ("hit1", "kept", "no_own_witness", "verifier_rejected", "anchor_completion_top",
              "too_long_or_empty"):
        lines.append(f"| {k} | {b_stats[k]} | {p_stats[k]} |")
    lines.append(f"| hit@1 (%) | {100 * sum(map(hit, b_rows)) / len(common):.2f} | "
                 f"{100 * sum(map(hit, p_rows)) / len(common):.2f} |")
    for key in ("llm_turns", "prompt_tokens", "completion_tokens", "wall_ms"):
        lines.append(f"| {key} / question | {mean(b_rows, key):.1f} | {mean(p_rows, key):.1f} |")
    p_val = mcnemar_exact(only_b, only_p)
    lines += ["", f"hit@1 only base {only_b} / only probe {only_p}, McNemar p={p_val:.4f}",
              f"kept: both {len(b_keep & p_keep)}, only base {len(b_keep - p_keep)}, "
              f"only probe {len(p_keep - b_keep)}, union {len(b_keep | p_keep)}", ""]
    st_b = Counter(r["status"] for r in b_rows)
    st_p = Counter(r["status"] for r in p_rows)
    lines += ["| status | base | probe |", "|---|---|---|"]
    lines += [f"| {s} | {st_b[s]} | {st_p[s]} |" for s in sorted(set(st_b) | set(st_p))]
    lines += ["", "| gold answer type | n | hit@1 base | hit@1 probe | kept base | kept probe "
              "| kept union |", "|---|---|---|---|---|---|---|"]
    by_type = Counter(types[q] for q in common)
    for t, n in by_type.most_common():
        qs = [q for q in common if types[q] == t]
        lines.append(
            f"| {t} | {n} | {sum(hit(b_out[q]) for q in qs)} | {sum(hit(p_out[q]) for q in qs)} | "
            f"{sum(q in b_keep for q in qs)} | {sum(q in p_keep for q in qs)} | "
            f"{sum(q in b_keep or q in p_keep for q in qs)} |")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
