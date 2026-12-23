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


# ── Group comparisons with multiple-testing correction ──────────────────────────

def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pairwise_tests(values: Dict[str, Sequence[float]], pairs: Sequence[tuple],
                   test: str = "mannwhitney") -> List[dict]:
    """Two-sided tests between pairs of groups of per-fly values, Holm-corrected.

    Args:
        values: group name -> one value per fly (non-finite values are dropped).
        pairs: (group_a, group_b) comparisons forming one family of tests.
        test: "mannwhitney" (Mann–Whitney U, default) or "welch" (Welch's t-test).
    Returns:
        One dict per pair: a, b, n_a, n_b, stat, p, p_holm, stars.
    """
    out = []
    for a, b in pairs:
        x = np.asarray([v for v in values[a] if np.isfinite(v)], dtype=float)
        y = np.asarray([v for v in values[b] if np.isfinite(v)], dtype=float)
        if test == "mannwhitney":
            r = stats.mannwhitneyu(x, y, alternative="two-sided")
        elif test == "welch":
            r = stats.ttest_ind(x, y, equal_var=False)
        else:
            raise ValueError('test must be "mannwhitney" or "welch".')
        out.append(dict(a=a, b=b, n_a=len(x), n_b=len(y), stat=float(r.statistic), p=float(r.pvalue)))
    for r, padj in zip(out, holm_adjust([r["p"] for r in out])):
        r["p_holm"] = float(padj)
        r["stars"] = p_to_stars(padj)
    return out


def p_to_stars(p: float) -> str:
    """'***' p<0.001, '**' p<0.01, '*' p<0.05, otherwise 'ns'."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def add_significance_brackets(ax, comparisons: Sequence[tuple], y_start: float,
                              step: float, tick: Optional[float] = None,
                              fontsize: float = 9) -> float:
    """Draw paper-style brackets with stars above a categorical plot.

    Args:
        ax: Matplotlib axes.
        comparisons: (x_a, x_b, label) tuples; brackets that overlap
            horizontally are stacked on separate levels.
        y_start: Height of the lowest bracket.
        step: Vertical distance between bracket levels.
        tick: Length of the bracket's downward ticks (default step/4).
    Returns:
        The y coordinate just above the highest bracket (useful for ylim).
    """
    tick = step / 4 if tick is None else tick
    levels: List[List[tuple]] = []
    top = y_start
    for xa, xb, label in sorted(comparisons, key=lambda c: abs(c[1] - c[0])):
        lo, hi = sorted((xa, xb))
        lvl = next((i for i, spans in enumerate(levels)
                    if all(hi < s - 0.05 or lo > e + 0.05 for s, e in spans)), len(levels))
        if lvl == len(levels):
            levels.append([])
        levels[lvl].append((lo, hi))
        y = y_start + lvl * step
        ax.plot([lo, lo, hi, hi], [y - tick, y, y, y - tick], color="k", lw=0.8, clip_on=False)
        ax.text((lo + hi) / 2, y, label, ha="center", va="bottom",
                fontsize=fontsize if label != "ns" else fontsize - 1)
        top = max(top, y + step * 0.6)
    return top
