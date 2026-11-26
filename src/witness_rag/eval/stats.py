"""Statistical rigor utilities for Q1 benchmark evaluation (R12, R15).

Zero-SciPy pure Python + NumPy implementations:
- Wilson 95% confidence intervals for binary proportions.
- Exact two-sided McNemar test via exact binomial calculation (`math.comb`).
- Deterministic paired randomization (sign-flip) test for continuous metrics.
- Holm-Bonferroni step-down multiple-testing adjustment.
- Paired non-inferiority check for frozen downstream reader evaluation (R15).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

_Z_95: float = 1.959963984540054


class McNemarResult(BaseModel):
    """Result of an exact two-sided McNemar test on paired binary outcomes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_total: int = Field(ge=0)
    a_rate: float = Field(ge=0.0, le=1.0)
    b_rate: float = Field(ge=0.0, le=1.0)
    diff: float
    a_only: int = Field(ge=0)
    b_only: int = Field(ge=0)
    discordant: int = Field(ge=0)
    p_value: float = Field(ge=0.0, le=1.0)
    significant_05: bool


class RandomizationResult(BaseModel):
    """Result of a deterministic paired sign-flip randomization test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_total: int = Field(ge=0)
    mean_a: float
    mean_b: float
    observed_diff: float
    p_value: float = Field(ge=0.0, le=1.0)
    n_resamples: int = Field(ge=1)
    seed: int
    significant_05: bool


class HolmBonferroniEntry(BaseModel):
    """Single hypothesis entry after Holm-Bonferroni step-down adjustment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis_id: str = Field(min_length=1)
    raw_p_value: float = Field(ge=0.0, le=1.0)
    adjusted_p_value: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)
    threshold: float = Field(ge=0.0, le=1.0)
    reject: bool


class NonInferiorityResult(BaseModel):
    """Result of a paired non-inferiority test (`new` vs `ref` within `margin`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_total: int = Field(ge=0)
    new_rate: float = Field(ge=0.0, le=1.0)
    ref_rate: float = Field(ge=0.0, le=1.0)
    diff: float
    ci_lower: float = Field(ge=-1.0, le=1.0)
    ci_upper: float = Field(ge=-1.0, le=1.0)
    margin: float = Field(ge=0.0)
    non_inferior: bool
    n_new_only: int = Field(ge=0)
    n_ref_only: int = Field(ge=0)


def wilson_ci_95(successes: int, total: int) -> tuple[float, float, float]:
    """Compute `(point_estimate, lower_95, upper_95)` using the Wilson score interval."""
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    if successes < 0 or successes > total:
        raise ValueError(f"successes must be in [0, {total}], got {successes}")
    if total == 0:
        return (0.0, 0.0, 0.0)

    n = float(total)
    p = float(successes) / n
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return (p, lower, upper)


def _exact_two_sided_binomial_p(k: int, m: int) -> float:
    """Compute exact two-sided P(Binomial(m, 0.5) <= k) * 2 using `math.comb`."""
    if m <= 0:
        return 1.0
    tail_k = min(k, m - k)
    if 2 * tail_k == m:
        return 1.0

    comb_sum = sum(math.comb(m, i) for i in range(tail_k + 1))
    if m <= 1020:
        return min(1.0, (2.0 * float(comb_sum)) / float(1 << m))

    # Avoid float overflow for very large m while staying exact on integer comb_sum.
    log_p = math.log(comb_sum) - float(m - 1) * math.log(2.0)
    return min(1.0, math.exp(log_p))


def exact_mcnemar_test(
    a_correct: Sequence[bool],
    b_correct: Sequence[bool],
) -> McNemarResult:
    """Run exact two-sided McNemar test on paired binary outcomes without SciPy."""
    if len(a_correct) != len(b_correct):
        raise ValueError(
            f"Paired sequences must have equal length ({len(a_correct)} != {len(b_correct)})."
        )
    n_total = len(a_correct)
    if n_total == 0:
        return McNemarResult(
            n_total=0,
            a_rate=0.0,
            b_rate=0.0,
            diff=0.0,
            a_only=0,
            b_only=0,
            discordant=0,
            p_value=1.0,
            significant_05=False,
        )

    a_hits = 0
    b_hits = 0
    a_only = 0
    b_only = 0
    for a_val, b_val in zip(a_correct, b_correct, strict=True):
        a_bool = bool(a_val)
        b_bool = bool(b_val)
        if a_bool:
            a_hits += 1
        if b_bool:
            b_hits += 1
        if a_bool and not b_bool:
            a_only += 1
        elif b_bool and not a_bool:
            b_only += 1

    discordant = a_only + b_only
    p_value = _exact_two_sided_binomial_p(min(a_only, b_only), discordant)
    a_rate = a_hits / float(n_total)
    b_rate = b_hits / float(n_total)
    return McNemarResult(
        n_total=n_total,
        a_rate=a_rate,
        b_rate=b_rate,
        diff=a_rate - b_rate,
        a_only=a_only,
        b_only=b_only,
        discordant=discordant,
        p_value=p_value,
        significant_05=p_value < 0.05,
    )


def paired_randomization_test(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> RandomizationResult:
    """Run a deterministic two-sided paired sign-flip randomization test in pure NumPy."""
    if len(a_scores) != len(b_scores):
        raise ValueError(
            f"Paired sequences must have equal length ({len(a_scores)} != {len(b_scores)})."
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    n_total = len(a_scores)
    if n_total == 0:
        return RandomizationResult(
            n_total=0,
            mean_a=0.0,
            mean_b=0.0,
            observed_diff=0.0,
            p_value=1.0,
            n_resamples=n_resamples,
            seed=seed,
            significant_05=False,
        )

    a_arr = np.asarray(a_scores, dtype=np.float64)
    b_arr = np.asarray(b_scores, dtype=np.float64)
    diffs = a_arr - b_arr
    mean_a = float(np.mean(a_arr))
    mean_b = float(np.mean(b_arr))
    observed_diff = float(np.mean(diffs))

    if bool(np.all(np.abs(diffs) <= 1e-15)):
        return RandomizationResult(
            n_total=n_total,
            mean_a=mean_a,
            mean_b=mean_b,
            observed_diff=0.0,
            p_value=1.0,
            n_resamples=n_resamples,
            seed=seed,
            significant_05=False,
        )

    rng = np.random.default_rng(seed)
    abs_obs = abs(observed_diff) - 1e-12
    # Chunk resamples so memory stays bounded even for large n_total.
    chunk_size = min(n_resamples, max(1, 2_000_000 // max(1, n_total)))
    extreme_count = 0
    remaining = n_resamples
    while remaining > 0:
        cur = min(chunk_size, remaining)
        bits = rng.integers(0, 2, size=(cur, n_total), dtype=np.int8)
        signs = np.where(bits == 0, -1.0, 1.0)
        perm_means = (signs @ diffs) / float(n_total)
        extreme_count += int(np.sum(np.abs(perm_means) >= abs_obs))
        remaining -= cur

    p_value = (extreme_count + 1) / float(n_resamples + 1)
    return RandomizationResult(
        n_total=n_total,
        mean_a=mean_a,
        mean_b=mean_b,
        observed_diff=observed_diff,
        p_value=p_value,
        n_resamples=n_resamples,
        seed=seed,
        significant_05=p_value < 0.05,
    )


def holm_bonferroni_adjust(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, HolmBonferroniEntry]:
    """Apply step-down Holm-Bonferroni family-wise error correction."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not p_values:
        return {}

    for hid, pval in p_values.items():
        if not (0.0 <= float(pval) <= 1.0) or math.isnan(float(pval)):
            raise ValueError(f"Invalid p-value for '{hid}': {pval}")

    ordered = sorted(
        ((str(hid), float(pval)) for hid, pval in p_values.items()),
        key=lambda item: (item[1], item[0]),
    )
    m = len(ordered)

    results: dict[str, HolmBonferroniEntry] = {}
    running_max_adj = 0.0
    still_rejecting = True
    for idx, (hid, raw_p) in enumerate(ordered):
        remaining = m - idx
        threshold = alpha / float(remaining)
        raw_adj = min(1.0, raw_p * float(remaining))
        adj_p = max(running_max_adj, raw_adj)
        running_max_adj = adj_p
        if still_rejecting and raw_p <= threshold:
            reject = True
        else:
            still_rejecting = False
            reject = False

        results[hid] = HolmBonferroniEntry(
            hypothesis_id=hid,
            raw_p_value=raw_p,
            adjusted_p_value=adj_p,
            rank=idx + 1,
            threshold=threshold,
            reject=reject,
        )

    return results


def non_inferiority_check(
    new_correct: Sequence[bool],
    ref_correct: Sequence[bool],
    *,
    margin: float = 0.02,
) -> NonInferiorityResult:
    """Check paired non-inferiority of `new` vs `ref` at 95% two-sided (97.5% one-sided) CI."""
    if len(new_correct) != len(ref_correct):
        raise ValueError(
            f"Paired sequences must have equal length ({len(new_correct)} != {len(ref_correct)})."
        )
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0.0, got {margin}")

    n_total = len(new_correct)
    if n_total == 0:
        return NonInferiorityResult(
            n_total=0,
            new_rate=0.0,
            ref_rate=0.0,
            diff=0.0,
            ci_lower=-1.0,
            ci_upper=1.0,
            margin=margin,
            non_inferior=False,
            n_new_only=0,
            n_ref_only=0,
        )

    new_hits = 0
    ref_hits = 0
    n_new_only = 0
    n_ref_only = 0
    for n_val, r_val in zip(new_correct, ref_correct, strict=True):
        n_bool = bool(n_val)
        r_bool = bool(r_val)
        if n_bool:
            new_hits += 1
        if r_bool:
            ref_hits += 1
        if n_bool and not r_bool:
            n_new_only += 1
        elif r_bool and not n_bool:
            n_ref_only += 1

    n_f = float(n_total)
    new_rate = new_hits / n_f
    ref_rate = ref_hits / n_f
    diff = new_rate - ref_rate

    p10 = n_new_only / n_f
    p01 = n_ref_only / n_f
    var_diff = max(0.0, (p10 + p01 - (p10 - p01) ** 2) / n_f)
    se = math.sqrt(var_diff)

    ci_lower = max(-1.0, diff - _Z_95 * se)
    ci_upper = min(1.0, diff + _Z_95 * se)
    non_inferior = ci_lower >= -margin - 1e-12

    return NonInferiorityResult(
        n_total=n_total,
        new_rate=new_rate,
        ref_rate=ref_rate,
        diff=diff,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        margin=margin,
        non_inferior=non_inferior,
        n_new_only=n_new_only,
        n_ref_only=n_ref_only,
    )
