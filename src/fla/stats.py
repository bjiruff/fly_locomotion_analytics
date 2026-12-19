"""Fly-level binned statistics for group comparisons.

Bouts and frames from the same fly are not independent, so error bars are
computed across flies (the experimental unit), not across bouts or frames:

1. For each fly, average the measurement over its observations (bouts or
   frames) inside each speed bin.
2. For each bin, report the mean of those per-fly values and a t-based 95%
   confidence interval across flies.
3. Bins supported by fewer than ``min_flies`` flies are left out (NaN).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


def per_fly_binned_means(xs: Sequence[np.ndarray], ys: Sequence[np.ndarray],
                         edges: np.ndarray, min_obs: int = 1) -> np.ndarray:
    """(n_flies, n_bins) matrix of each fly's mean y per x-bin.

    A fly's entry is NaN where it has fewer than ``min_obs`` observations.
    ``ys`` may be 1-D (one value per observation) or 2-D (n_obs, k), in which
    case the result is (n_flies, n_bins, k).
    """
    n_bins = len(edges) - 1
    out = []
    for x, y in zip(xs, ys):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        keep = np.isfinite(x) & (np.isfinite(y) if y.ndim == 1 else np.isfinite(y).all(axis=1))
        x, y = x[keep], y[keep]
        idx = np.digitize(x, edges) - 1
        shape = (n_bins,) if y.ndim == 1 else (n_bins, y.shape[1])
        m = np.full(shape, np.nan)
        for b in range(n_bins):
            sel = idx == b
            if sel.sum() >= min_obs:
                m[b] = y[sel].mean(axis=0)
        out.append(m)
    return np.array(out)


def fly_binned_stat(xs: Sequence[np.ndarray], ys: Sequence[np.ndarray], edges: np.ndarray,
                    min_obs: int = 1, min_flies: int = 5, ci: float = 0.95) -> Dict[str, np.ndarray]:
    """Mean across flies of per-fly binned means, with a t-based CI.

    Args:
        xs, ys: One array per fly (e.g. per-bout average speed and gait index).
        edges: Bin edges for x.
        min_obs: Observations a fly needs in a bin to contribute to it.
        min_flies: Flies a bin needs to be reported (otherwise NaN).
        ci: Confidence level.
    Returns:
        dict with centers, mean, lo, hi, n_flies (all length n_bins).
    """
    m = per_fly_binned_means(xs, ys, edges, min_obs)
    n = np.sum(np.isfinite(m), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(m, axis=0)
            sd = np.nanstd(m, axis=0, ddof=1)
        half = stats.t.ppf(0.5 + ci / 2, np.maximum(n - 1, 1)) * sd / np.sqrt(n)
    bad = n < max(min_flies, 2)
    mean, lo, hi = mean.copy(), mean - half, mean + half
    for a in (mean, lo, hi):
        a[bad] = np.nan
    return {"centers": (edges[:-1] + edges[1:]) / 2, "mean": mean, "lo": lo, "hi": hi, "n_flies": n}


def plot_fly_binned(ax, res: Dict[str, np.ndarray], color: str, label: Optional[str] = None,
                    band_alpha: float = 0.2, marker: str = "o", **line_kw) -> None:
    """Line of bin means with a shaded confidence band."""
    ax.fill_between(res["centers"], res["lo"], res["hi"], color=color, alpha=band_alpha,
                    linewidth=0)
    ax.plot(res["centers"], res["mean"], color=color, label=label, marker=marker,
            markersize=3, **line_kw)


def fly_mean_ci(values: Sequence[float], ci: float = 0.95) -> tuple:
    """(mean, lo, hi) across flies for one per-fly summary value."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    half = stats.t.ppf(0.5 + ci / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)
