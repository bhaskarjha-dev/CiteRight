"""Statistical confidence intervals, hypothesis tests, and rater agreement via SciPy/statsmodels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True, slots=True)
class MetricCI:
    """Point estimate with 95% confidence interval and sample count."""

    mean: float
    ci_low: float
    ci_high: float
    n: int
    method: str


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    """Compute percentile bootstrap confidence interval over per-item metric scores."""
    if not values:
        return MetricCI(mean=0.0, ci_low=0.0, ci_high=0.0, n=0, method="bootstrap_percentile")
    arr = np.asarray(values, dtype=float)
    point = float(np.mean(arr))
    if len(arr) == 1 or float(np.std(arr)) == 0.0:
        return MetricCI(
            mean=round(point, 4),
            ci_low=round(point, 4),
            ci_high=round(point, 4),
            n=len(arr),
            method="bootstrap_percentile",
        )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[indices], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return MetricCI(
        mean=round(point, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
        n=len(arr),
        method="bootstrap_percentile",
    )


def paired_bootstrap_delta(
    arm_a: list[float],
    arm_b: list[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    """Paired bootstrap interval for (arm_b - arm_a) per-item metric difference."""
    if len(arm_a) != len(arm_b) or not arm_a:
        raise ValueError("Paired arms must be non-empty and have equal length")
    diffs = [float(b - a) for a, b in zip(arm_a, arm_b, strict=True)]
    res = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed, alpha=alpha)
    return MetricCI(
        mean=res.mean,
        ci_low=res.ci_low,
        ci_high=res.ci_high,
        n=res.n,
        method="paired_bootstrap",
    )


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score 95% interval for binomial proportions (including 0/N leaks)."""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def cohens_kappa_with_ci(
    rater_a: list[int],
    rater_b: list[int],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> MetricCI:
    """Compute Cohen's kappa and bootstrap 95% CI between two binary/categorical labelers."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater lists must be non-empty and equal length")
    a = np.asarray(rater_a, dtype=int)
    b = np.asarray(rater_b, dtype=int)

    def _kappa(x: np.ndarray, y: np.ndarray) -> float:
        cats = np.unique(np.concatenate([x, y]))
        p_o = float(np.mean(x == y))
        p_e = sum(float(np.mean(x == c)) * float(np.mean(y == c)) for c in cats)
        if abs(1.0 - p_e) < 1e-12:
            return 1.0 if p_o == 1.0 else 0.0
        return (p_o - p_e) / (1.0 - p_e)

    point = _kappa(a, b)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(a), size=len(a))
        boots.append(_kappa(a[idx], b[idx]))
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return MetricCI(
        mean=round(point, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
        n=len(a),
        method="cohens_kappa_bootstrap",
    )


def minimum_detectable_effect(n: int, std: float, *, alpha: float = 0.05, power: float = 0.80) -> float:
    """Compute MDE at 80% power using normal approximation."""
    if n <= 1 or std <= 0.0:
        return 0.0
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    return round((z_alpha + z_beta) * (std / math.sqrt(n)), 4)
