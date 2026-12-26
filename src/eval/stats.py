"""Paired bootstrap for baseline-vs-hybrid comparisons."""
from __future__ import annotations

import numpy as np


def paired_diff_ci(
    baseline, hybrid, n_boot: int = 10_000, seed: int = 0
) -> tuple[float, float, float, int]:
    """Mean of (hybrid - baseline) with a 95% bootstrap interval.

    Resamples questions, not scores, because both setups answer the same
    questions. A question with a NaN in either setup is dropped from both.
    Returns (mean, low, high, number of pairs used).
    """
    diff = np.asarray(hybrid, dtype=float) - np.asarray(baseline, dtype=float)
    diff = diff[~np.isnan(diff)]
    if diff.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, (n_boot, diff.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high), int(diff.size)
