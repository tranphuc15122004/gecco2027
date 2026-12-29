"""Statistical tests, Wilson CIs, and exact 2D/3D hypervolume (minimization)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats as sp_stats


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (point_estimate, low, high) Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 0.0, 0.0)
    k = int(k)
    n = int(n)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def paired_bootstrap_ci(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(x - y)."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if ax.shape != ay.shape or ax.size == 0:
        raise ValueError("x and y must be non-empty arrays of identical shape")
    diffs = ax - ay
    n = diffs.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean_diff": float(diffs.mean()), "ci_low": lo, "ci_high": hi}


def wilcoxon_signed_rank(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test, handling identical arrays gracefully."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    diffs = ax - ay
    if diffs.size == 0 or np.allclose(diffs, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    res = sp_stats.wilcoxon(ax, ay, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def mann_whitney_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Two-sided Mann-Whitney U test handling degenerate ties cleanly."""
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if ax.size == 0 or ay.size == 0:
        return {"statistic": 0.0, "p_value": 1.0}
    if np.allclose(ax, ax[0]) and np.allclose(ay, ax[0]):
        return {"statistic": float(ax.size * ay.size / 2.0), "p_value": 1.0}
    res = sp_stats.mannwhitneyu(ax, ay, alternative="two-sided")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def nondominated_indices(objectives_min: np.ndarray) -> np.ndarray:
    """Return indices of nondominated rows under minimization (strict dominance)."""
    pts = np.asarray(objectives_min, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.array([], dtype=int)
    n = pts.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        le = np.all(pts <= pts[i], axis=1)
        lt = np.any(pts < pts[i], axis=1)
        if np.any(le & lt):
            keep[i] = False
    return np.flatnonzero(keep)


def hypervolume_2d(points_min: np.ndarray, ref_point: Sequence[float] | np.ndarray) -> float:
    """Exact 2D hypervolume dominated by points_min bounded above by ref_point."""
    pts = np.asarray(points_min, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.size == 0:
        return 0.0
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    mask = np.all(pts < ref, axis=1)
    pts = pts[mask]
    if pts.shape[0] == 0:
        return 0.0
    nd = pts[nondominated_indices(pts)]
    order = np.argsort(nd[:, 0])
    nd = nd[order]
    hv = 0.0
    prev_y = float(ref[1])
    for x, y in nd:
        if y < prev_y:
            hv += float(ref[0] - x) * float(prev_y - y)
            prev_y = float(y)
    return float(max(0.0, hv))


def hypervolume_3d(points_min: np.ndarray, ref_point: Sequence[float] | np.ndarray) -> float:
    """Exact 3D hypervolume via z-slice sweep over 2D dominated projections (minimization)."""
    pts = np.asarray(points_min, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.size == 0:
        return 0.0
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    mask = np.all(pts < ref, axis=1)
    pts = pts[mask]
    if pts.shape[0] == 0:
        return 0.0
    nd = pts[nondominated_indices(pts)]
    z_vals = np.unique(nd[:, 2])
    z_vals.sort()
    ref_2d = ref[:2]
    hv = 0.0
    for i, z in enumerate(z_vals):
        z_next = float(z_vals[i + 1]) if i + 1 < len(z_vals) else float(ref[2])
        dz = z_next - float(z)
        if dz <= 0.0:
            continue
        active = nd[nd[:, 2] <= z, :2]
        hv += dz * hypervolume_2d(active, ref_2d)
    return float(max(0.0, hv))


def normalized_hypervolume(
    points_min: np.ndarray,
    ideal_point: Sequence[float] | np.ndarray,
    ref_point: Sequence[float] | np.ndarray,
) -> float:
    """Exact 2D/3D hypervolume normalized by the ideal-to-ref box volume."""
    ideal = np.asarray(ideal_point, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    box_vol = float(np.prod(np.maximum(ref - ideal, 0.0)))
    if box_vol <= 0.0:
        return 0.0
    dim = ideal.size
    if dim == 2:
        raw = hypervolume_2d(points_min, ref)
    elif dim == 3:
        raw = hypervolume_3d(points_min, ref)
    else:
        raise ValueError(f"normalized_hypervolume supports 2D and 3D only, got {dim}D")
    return float(raw / box_vol)
