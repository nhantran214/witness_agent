"""Evidence figures for the paper (static PDF), from existing outcomes and extracted rows.

  fig5_confidence.pdf   selective accuracy vs. coverage when answers are admitted in
                        a fixed status order (WitnessAgent) or by non-empty result
                        (text-to-Cypher baselines)
  fig6_witness_size.pdf ECDF of evidence size vs. explored graph elements (current version)

Qwen3-14B is the current version (round-11 test runs); the other two backbones were run with the
first version. Also prints the numbers quoted in the text.

Usage: python scripts/paper_evidence/make_evidence_figures.py [current_version.json] [fig_dir]
  current_version.json: output of current_version_numbers.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS = Path("artifacts/runs")
CURRENT = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/paper_evidence/r11.json")
FIGS = Path(sys.argv[2] if len(sys.argv) > 2 else "paper/figures")

# categorical slots 1-3 of the reference palette (validated all-pairs, light mode)
BACKBONES = [
    ("qwen3_14b_awq", "Qwen3-14B", "#257de0", "o", "-"),
    ("qwen3_32b_awq", "Qwen3-32B", "#f47230", "s", "--"),
    ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "#00b894", "^", "-."),
]
BASE_GRAY = "#666666"
TEXT = "#191919"
GRID = "#e6e6e6"

CURRENT_RUN = "_r11"  # suffix of the current version's Qwen3-14B runs

# fixed a priori admission order: verified non-empty, relaxed, budget-exhausted,
# parse failure, then empty answers and errors
ORDER = [
    "VERIFIED_COMPLETE",
    "PARTIAL_RELAXED",
    "PARTIAL_BUDGET_EXHAUSTED",
    "LLM_PARSE_FAILURE",
    "EMPTY_VERIFIED",
    "EMPTY_FAILED",
    "TIMEOUT_FALLBACK",
    "RUNTIME_ERROR",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": "#999999",
    "axes.labelcolor": TEXT,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def score(d: dict) -> float:
    s = d["scores"]
    return s["ex"] if "ex" in s else s["hit@1"]


def outcomes(run: str) -> dict[str, list[tuple[str, float]]]:
    by: dict[str, list[tuple[str, float]]] = collections.defaultdict(list)
    with open(RUNS / run / "outcomes.jsonl") as f:
        for line in f:
            d = json.loads(line)
            by[d["method"]].append((d["status"], score(d)))
    return by


def curve(items: list[tuple[str, float]], groups: list[list[str]]) -> list[tuple[float, float, str]]:
    n = len(items)
    pts = []
    admitted: list[float] = []
    for g in groups:
        admitted += [s for st, s in items if st in g]
        if admitted:
            pts.append((len(admitted) / n, 100 * sum(admitted) / len(admitted), g[0]))
    return pts


def fig_confidence() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55), sharey=False)
    for ax, bench, title in [
        (axes[0], "cypherbench", "CypherBench test (EX)"),
        (axes[1], "stark_prime", "STaRK-PRIME test (Hit@1)"),
    ]:
        print(f"\n== confidence: {title}")
        for key, label, color, marker, ls in BACKBONES:
            by = outcomes(f"full_{bench}_test_{key}")
            current = key == "qwen3_14b_awq"
            if current:  # the baselines above did not change
                by["witness_agent"] = outcomes(f"full_{bench}_test_{key}{CURRENT_RUN}")["witness_agent"]
            items = by["witness_agent"]
            groups = [[s] for s in ORDER if any(st == s for st, _ in items)]
            pts = curve(items, groups)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, color=color, lw=1.6, ls=ls, marker=marker, ms=4.5,
                    mec="white", mew=0.8, label=f"{label} (ours, {'current' if current else 'first'} version)", zorder=3)
            print(f"  {label}: " + ", ".join(f"{g}: cov {c*100:.1f}% acc {a:.1f}" for c, a, g in pts))
            if bench == "cypherbench" and key != "gemini-3.5-flash-lite":
                for meth, mk, mlabel in [("freeform_cypher", "D", "free-form"),
                                         ("cypherbench_zeroshot", "X", "zero-shot")]:
                    b = by[meth]
                    bp = curve(b, [["VERIFIED_COMPLETE"], ["EMPTY_VERIFIED", "EMPTY_FAILED",
                                                           "TIMEOUT_FALLBACK", "LLM_PARSE_FAILURE"]])
                    ax.plot([p[0] for p in bp], [p[1] for p in bp], color=color, lw=0.9, ls=":",
                            marker=mk, ms=4, mfc="white", mec=color, zorder=2, alpha=0.9)
                    print(f"    {mlabel} ({label}): " + ", ".join(
                        f"cov {c*100:.1f}% acc {a:.1f}" for c, a, _ in bp))
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
        ax.set_xlabel("coverage (share of questions answered)")
        ax.set_xlim(0, 1.03)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("accuracy of admitted answers (%)")
    axes[0].set_ylim(0, 90)
    axes[1].set_ylim(0, 70)
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color=BASE_GRAY, ls=":", marker="D", mfc="white", ms=4, lw=0.9),
                Line2D([], [], color=BASE_GRAY, ls=":", marker="X", mfc="white", ms=4, lw=0.9)]
    labels += ["free-form Cypher (same backbone)", "zero-shot Cypher (same backbone)"]
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(FIGS / "fig5_confidence.pdf", bbox_inches="tight")
    plt.close(fig)


def ecdf(vals: list[float]) -> tuple[np.ndarray, np.ndarray]:
    v = np.sort(np.asarray(vals, dtype=float))
    return v, np.arange(1, len(v) + 1) / len(v)


def fig_witness_size() -> None:
    data = json.loads(CURRENT.read_text())
    covered = [r for r in data["stark_prime"] if r["level"] == "COVERED"]
    proven = [r for r in data["cypherbench"] if r["level"] == "PROVEN" and r["status"] == "VERIFIED_COMPLETE"]
    main, second = BACKBONES[0][2], BACKBONES[1][2]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35))
    for ax, title, series in [
        (axes[0], "STaRK-PRIME (first answer)", [
            ("clause cover", [r["cover_size"] for r in covered], main, "-"),
            ("elements the agent touched", [r["touched"] for r in covered if r["touched"]], BASE_GRAY, ":"),
        ]),
        (axes[1], "CypherBench (proven answers)", [
            ("derivation of one row", [x for r in proven for x in r.get("row_sizes", [])], main, "-"),
            ("evidence for the whole answer", [r["proof_size"] for r in proven], second, "--"),
        ]),
    ]:
        for label, vals, color, ls in series:
            x, y = ecdf([v for v in vals if v > 0])
            ax.step(x, y, where="post", color=color, lw=1.6, ls=ls, label=label)
            print(f"  {title} / {label}: n={len(vals)} median {np.median(vals):.0f} p90 {np.percentile(vals, 90):.0f}")
        ax.set_xscale("log")
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
        ax.set_xlabel("nodes + edges (log scale)")
        ax.set_ylim(0, 1.02)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=7)
    axes[0].set_ylabel("cumulative share")
    fig.tight_layout()
    fig.savefig(FIGS / "fig6_witness_size.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    fig_confidence()
    fig_witness_size()
