"""Publication-grade statistical inference utilities for multi-seed MARL evaluation.

Provides:
  - Percentile / BCa bootstrap confidence intervals (95% CI).
  - Interquartile Mean (IQM) with bootstrap CI (Agarwal et al., rliable).
  - Welch's t-test, Mann-Whitney U test, Cohen's d, and Probability of Improvement.
  - Holm-Bonferroni family-wise error rate correction.
  - Markdown & LaTeX table formatters.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(
    samples: Sequence[float] | np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Compute sample mean and bootstrap confidence interval.

    Returns:
        (mean, ci_low, ci_high, half_width)
    """
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    mean_val = float(np.mean(arr))
    if arr.size == 1 or np.allclose(arr, arr[0]):
        return (mean_val, mean_val, mean_val, 0.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)

    alpha = 1.0 - ci
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    half_width = 0.5 * (high - low)
    return (mean_val, low, high, half_width)


def interquartile_mean(
    samples: Sequence[float] | np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute Interquartile Mean (IQM, 25% trimmed mean) and its bootstrap CI."""
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    iqm_val = float(stats.trim_mean(arr, proportiontocut=0.25))
    if arr.size < 4 or np.allclose(arr, arr[0]):
        return (iqm_val, iqm_val, iqm_val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_samples = arr[idx]
    boot_samples.sort(axis=1)
    k = int(np.floor(0.25 * arr.size))
    trimmed = boot_samples[:, k : arr.size - k] if k > 0 else boot_samples
    boot_iqms = trimmed.mean(axis=1)

    alpha = 1.0 - ci
    low = float(np.percentile(boot_iqms, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_iqms, 100.0 * (1.0 - alpha / 2.0)))
    return (iqm_val, low, high)


def compare_algorithms(
    samples_a: Sequence[float] | np.ndarray,
    samples_b: Sequence[float] | np.ndarray,
    higher_is_better: bool = True,
) -> Dict[str, float]:
    """Statistical comparison of Algorithm A vs Algorithm B across seeds.

    Computes Welch's t-test, Mann-Whitney U test, Cohen's d effect size,
    and Probability of Improvement P(A better than B).
    """
    a = np.asarray(samples_a, dtype=np.float64).reshape(-1)
    b = np.asarray(samples_b, dtype=np.float64).reshape(-1)

    if a.size < 2 or b.size < 2:
        return {
            "welch_t": float("nan"),
            "welch_p": float("nan"),
            "mannwhitney_u": float("nan"),
            "mannwhitney_p": float("nan"),
            "cohens_d": float("nan"),
            "prob_improvement": float("nan"),
        }

    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")

    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_std = float(np.sqrt(0.5 * (var_a + var_b))) + 1e-12
    cohens_d = float((np.mean(a) - np.mean(b)) / pooled_std)
    if not higher_is_better:
        cohens_d = -cohens_d

    # Exact pairwise probability of improvement P(A > B) + 0.5 * P(A == B)
    diff = a[:, None] - b[None, :]
    if higher_is_better:
        prob_imp = float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))
    else:
        prob_imp = float(np.mean(diff < 0) + 0.5 * np.mean(diff == 0))

    return {
        "welch_t": float(t_stat),
        "welch_p": float(t_p),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(u_p),
        "cohens_d": cohens_d,
        "prob_improvement": prob_imp,
    }


def holm_bonferroni_correction(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (np.isnan(x[1]), x[1]))
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if np.isnan(p):
            adjusted[orig_idx] = float("nan")
            continue
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def format_mean_ci(
    mean: float,
    ci_low: float,
    ci_high: float,
    decimals: int = 2,
    latex: bool = False,
) -> str:
    """Format Mean +/- 95% CI half-width cleanly for Markdown or LaTeX tables."""
    half = 0.5 * (ci_high - ci_low)
    if latex:
        return f"${mean:.{decimals}f} \\pm {half:.{decimals}f}$"
    return f"{mean:.{decimals}f} ± {half:.{decimals}f}"


def summarize_metric_across_seeds(
    values: Sequence[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
) -> Dict[str, float]:
    """Return Mean, 95% Bootstrap CI, and IQM for a list of per-seed metric values."""
    mean, lo, hi, hw = bootstrap_ci(values, n_resamples=n_resamples, ci=ci)
    iqm, iqm_lo, iqm_hi = interquartile_mean(values, n_resamples=n_resamples, ci=ci)
    return {
        "mean": mean,
        "ci_low": lo,
        "ci_high": hi,
        "ci_half_width": hw,
        "iqm": iqm,
        "iqm_ci_low": iqm_lo,
        "iqm_ci_high": iqm_hi,
        "n_seeds": len(values),
    }
