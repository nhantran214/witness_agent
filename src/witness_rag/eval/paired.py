"""Paired A/B summary of two runs over the same questions; round-8 cbx and round-9 stx gates."""

from __future__ import annotations

import statistics as st
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import comb
from typing import Any

COST_FIELDS = ("llm_turns", "prompt_tokens", "completion_tokens")
VERIFIED = "VERIFIED_COMPLETE"

# Round 8 A/B criteria (docs/superpowers/specs/2026-12-21-cb-exemplar-bank-design.md).
CBX_MAX_P = 0.05
CBX_MAX_VERIFIED_PRECISION_DROP = 2.0  # points
CBX_MAX_TURNS_INCREASE = 5.0  # %
CBX_MAX_PROMPT_TOKENS_INCREASE = 25.0  # %

# Round 9 A/B criteria (docs/superpowers/specs/2026-12-22-stark-trajectory-exemplars-design.md).
STX_MAX_P = 0.05
STX_MAX_HIT5_DROP = 1.0  # points
STX_MAX_TURNS_INCREASE = 5.0  # %
STX_MAX_PROMPT_TOKENS_INCREASE = 25.0  # %

Outcome = Mapping[str, Any]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for b vs c discordant pairs."""
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(comb(m, i) for i in range(min(b, c) + 1))
    return min(1.0, float(2 * tail / 2**m))


@dataclass(frozen=True)
class PairedSummary:
    metric: str
    n: int
    base_mean: float
    treat_mean: float
    diff: float
    ci95: tuple[float, float]
    only_base: int
    only_treat: int
    p: float
    # status -> (share of runs, mean metric among them)
    base_by_status: dict[str, tuple[float, float]] = field(default_factory=dict)
    treat_by_status: dict[str, tuple[float, float]] = field(default_factory=dict)
    # cost field -> (base mean, treat mean, % change)
    costs: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # split -> (n, base mean, treat mean)
    by_split: dict[str, tuple[int, float, float]] = field(default_factory=dict)


def _score(o: Outcome, metric: str) -> float:
    return float(o["scores"].get(metric, 0.0))


def _by_status(outcomes: Sequence[Outcome], metric: str) -> dict[str, tuple[float, float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for o in outcomes:
        groups[str(o["status"])].append(_score(o, metric))
    n = len(outcomes)
    return {k: (len(v) / n, st.mean(v)) for k, v in sorted(groups.items())}


def paired_summary(pairs: Sequence[tuple[Outcome, Outcome]], metric: str) -> PairedSummary:
    """Summary of (base, treatment) outcome pairs of the same questions."""
    if not pairs:
        raise ValueError("no paired outcomes")
    sb = [_score(b, metric) for b, _ in pairs]
    stt = [_score(t, metric) for _, t in pairs]
    diffs = [y - x for x, y in zip(sb, stt, strict=True)]
    n = len(pairs)
    d = st.mean(diffs)
    se = st.pstdev(diffs) / n**0.5
    only_base = sum(x >= 0.5 > y for x, y in zip(sb, stt, strict=True))
    only_treat = sum(y >= 0.5 > x for x, y in zip(sb, stt, strict=True))
    costs: dict[str, tuple[float, float, float]] = {}
    for f in COST_FIELDS:
        mb = st.mean(float(b.get(f, 0) or 0) for b, _ in pairs)
        mt = st.mean(float(t.get(f, 0) or 0) for _, t in pairs)
        costs[f] = (mb, mt, (mt - mb) / mb * 100 if mb else 0.0)
    split_scores: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (b, _t), x, y in zip(pairs, sb, stt, strict=True):
        split_scores[str(b.get("split", ""))].append((x, y))
    by_split = {
        k: (len(v), st.mean(x for x, _ in v), st.mean(y for _, y in v))
        for k, v in sorted(split_scores.items())
    }
    return PairedSummary(
        metric=metric, n=n, base_mean=st.mean(sb), treat_mean=st.mean(stt), diff=d,
        ci95=(d - 1.96 * se, d + 1.96 * se), only_base=only_base, only_treat=only_treat,
        p=mcnemar_exact(only_base, only_treat),
        base_by_status=_by_status([b for b, _ in pairs], metric),
        treat_by_status=_by_status([t for _, t in pairs], metric),
        costs=costs, by_split=by_split,
    )


def cbx_gate(s: PairedSummary) -> tuple[bool, list[str]]:
    """Round 8 decision: (passed, reasons for each failed criterion)."""
    why: list[str] = []
    if not (s.p < CBX_MAX_P and s.only_treat > s.only_base):
        why.append(f"mcnemar: p={s.p:.3f}, only-base {s.only_base} / only-treat {s.only_treat}")
    base_prec = s.base_by_status.get(VERIFIED, (0.0, 0.0))[1]
    treat_prec = s.treat_by_status.get(VERIFIED, (0.0, 0.0))[1]
    drop = (base_prec - treat_prec) * 100
    if drop > CBX_MAX_VERIFIED_PRECISION_DROP:
        why.append(f"verified precision: {base_prec:.1%} -> {treat_prec:.1%} (-{drop:.1f} pts)")
    turns = s.costs["llm_turns"][2]
    if turns > CBX_MAX_TURNS_INCREASE:
        why.append(f"llm turns: {turns:+.1f}%")
    prompt = s.costs["prompt_tokens"][2]
    if prompt > CBX_MAX_PROMPT_TOKENS_INCREASE:
        why.append(f"prompt tokens: {prompt:+.1f}%")
    return not why, why


def stx_gate(hit1: PairedSummary, hit5: PairedSummary) -> tuple[bool, list[str]]:
    """Round 9 decision on STaRK: (passed, reasons for each failed criterion)."""
    why: list[str] = []
    if not (hit1.p < STX_MAX_P and hit1.only_treat > hit1.only_base):
        why.append(f"mcnemar: p={hit1.p:.3f}, only-base {hit1.only_base} / "
                   f"only-treat {hit1.only_treat}")
    drop = -hit5.diff * 100
    if drop > STX_MAX_HIT5_DROP + 1e-9:
        why.append(f"hit@5: {hit5.base_mean:.1%} -> {hit5.treat_mean:.1%} (-{drop:.1f} pts)")
    turns = hit1.costs["llm_turns"][2]
    if turns > STX_MAX_TURNS_INCREASE:
        why.append(f"llm turns: {turns:+.1f}%")
    prompt = hit1.costs["prompt_tokens"][2]
    if prompt > STX_MAX_PROMPT_TOKENS_INCREASE:
        why.append(f"prompt tokens: {prompt:+.1f}%")
    return not why, why
