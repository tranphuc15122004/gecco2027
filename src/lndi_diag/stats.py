"""Deterministic statistical utilities for LNDI Prob phase (remediated post-Codex audit).

Fixes:
- P0-05: Exact ordered-pair reversal selector argmax_{u,v} min(J1(u)-J1(v), J2(v)-J2(u)).
- P0-07: Covariate-matched control excess estimator with calipers & balance diagnostics.
- P0-08: Rare-event cluster upper bound + full-frame bootstrap (no fake [0,0] or singleton CIs).
- P0-09: Strict 5-category WM taxonomy (separates strict_ambiguity from asymmetric_low_margin;
         raises ValueError on non-finite margins).
- P0-13: Finite-library 2*eta bridge verification.
- P1-01/P1-02: Separate Horvitz-Thompson (known N) & Hajek ratio estimators over full goal frame.
- P1-03: Goal-clustered sign-flip paired test alongside exact McNemar.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binomtest, fisher_exact

WM_RANKING_CATEGORIES: tuple[str, ...] = (
    "confident_inversion",
    "wrong_sign",
    "strict_ambiguity",
    "asymmetric_low_margin",
    "correctly_discriminated",
)


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 1.0
    p = float(successes) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def classify_wm_ranking(mhat1: float, mhat2: float, eps_pred: float) -> str:
    """Strict 5-category disjoint decomposition of WM ranking outcome (P0-09).

    Raises ValueError on non-finite margins so bad numerical outputs NEVER enter scientific tables.
    Precedence:
      1. confident_inversion:     max(mhat1, mhat2) < -eps_pred
      2. wrong_sign:              min(mhat1, mhat2) < 0.0 (not confident inversion)
      3. strict_ambiguity:        |mhat1| <= eps_pred AND |mhat2| <= eps_pred
      4. asymmetric_low_margin:   0.0 <= min(mhat1, mhat2) <= eps_pred AND max(mhat1, mhat2) > eps_pred
      5. correctly_discriminated: min(mhat1, mhat2) > eps_pred
    """
    a = float(mhat1)
    b = float(mhat2)
    eps = max(float(eps_pred), 0.0)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(eps)):
        raise ValueError(f"Non-finite WM margins in classify_wm_ranking: mhat1={a!r}, mhat2={b!r}, eps={eps!r}")
    if max(a, b) < -eps:
        return "confident_inversion"
    if min(a, b) < 0.0:
        return "wrong_sign"
    if abs(a) <= eps and abs(b) <= eps:
        return "strict_ambiguity"
    if min(a, b) > eps:
        return "correctly_discriminated"
    return "asymmetric_low_margin"


def is_wm_ranking_failure_strict(category: str) -> bool:
    """Primary strict failure definition: excludes asymmetric_low_margin (reported separately)."""
    return category in ("confident_inversion", "wrong_sign", "strict_ambiguity")


def is_wm_ranking_failure_broad(category: str) -> bool:
    """Sensitivity broad indicator (includes asymmetric_low_margin for side-by-side comparison)."""
    return category in ("confident_inversion", "wrong_sign", "strict_ambiguity", "asymmetric_low_margin")


def is_both_within_eps(mhat1: float, mhat2: float, eps_pred: float) -> bool:
    eps = max(float(eps_pred), 0.0)
    return bool(abs(float(mhat1)) <= eps and abs(float(mhat2)) <= eps)


def select_best_physical_reversal(
    j1_candidates: Sequence[float] | np.ndarray,
    j2_candidates: Sequence[float] | np.ndarray,
) -> tuple[int, int, float, float]:
    """Exact ordered-pair maximizer: argmax_{u, v in P} min(J1(u)-J1(v), J2(v)-J2(u)) (P0-05)."""
    j1 = np.asarray(j1_candidates, dtype=np.float64).reshape(-1)
    j2 = np.asarray(j2_candidates, dtype=np.float64).reshape(-1)
    if j1.shape != j2.shape or j1.size == 0:
        raise ValueError("Candidate return arrays must be non-empty and identically shaped")
    if not (np.all(np.isfinite(j1)) and np.all(np.isfinite(j2))):
        raise ValueError("Non-finite physical utilities in select_best_physical_reversal")
    m1_mat = j1[:, None] - j1[None, :]  # [u, v]
    m2_mat = j2[None, :] - j2[:, None]  # [u, v]
    score_mat = np.minimum(m1_mat, m2_mat)
    flat_idx = int(np.argmax(score_mat))
    n = int(j1.size)
    iu, iv = divmod(flat_idx, n)
    return int(iu), int(iv), float(m1_mat[iu, iv]), float(m2_mat[iu, iv])


def canonicalize_physical_orientation(
    j1_u: float,
    j1_v: float,
    j2_u: float,
    j2_v: float,
    jhat1_u: float,
    jhat1_v: float,
    jhat2_u: float,
    jhat2_v: float,
) -> tuple[bool, float, float, float, float]:
    """Choose orientation in {(u,v), (v,u)} maximizing min(m1, m2) purely from physical scores."""
    m1_a = float(j1_u - j1_v)
    m2_a = float(j2_v - j2_u)
    m1_b = float(j1_v - j1_u)
    m2_b = float(j2_u - j2_v)
    if min(m1_a, m2_a) >= min(m1_b, m2_b):
        return False, m1_a, m2_a, float(jhat1_u - jhat1_v), float(jhat2_v - jhat2_u)
    return True, m1_b, m2_b, float(jhat1_v - jhat1_u), float(jhat2_u - jhat2_v)


def compute_minimax_regret_from_arrays(
    v1: float,
    v2: float,
    j1_candidates: np.ndarray,
    j2_candidates: np.ndarray,
) -> tuple[float, int]:
    """Exact minimax regret min_w max(V1 - J1(w), V2 - J2(w))."""
    j1 = np.asarray(j1_candidates, dtype=np.float64)
    j2 = np.asarray(j2_candidates, dtype=np.float64)
    if j1.shape != j2.shape or j1.size == 0:
        raise ValueError("Candidate return arrays must be non-empty and identically shaped")
    if not (math.isfinite(float(v1)) and math.isfinite(float(v2)) and np.all(np.isfinite(j1)) and np.all(np.isfinite(j2))):
        raise ValueError("Non-finite inputs in compute_minimax_regret_from_arrays")
    regrets = np.maximum(float(v1) - j1, float(v2) - j2)
    best_idx = int(np.argmin(regrets))
    return float(regrets[best_idx]), best_idx


def evaluate_2eta_bridge(
    scores1: Sequence[float] | np.ndarray,
    scores2: Sequence[float] | np.ndarray,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify the finite-library 2*eta deterministic argmax agreement theorem (P0-13)."""
    s1 = np.asarray(scores1, dtype=np.float64).reshape(-1)
    s2 = np.asarray(scores2, dtype=np.float64).reshape(-1)
    if s1.shape != s2.shape or s1.size < 2:
        raise ValueError("Bridge check requires identically shaped arrays with >= 2 candidates")
    if not (np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
        raise ValueError("Non-finite scores in evaluate_2eta_bridge")
    eta = float(np.max(np.abs(s1 - s2)))
    two_eta = 2.0 * eta
    w1 = int(np.argmax(s1))
    w2 = int(np.argmax(s2))
    o1 = np.sort(s1)
    o2 = np.sort(s2)
    gap1 = float(o1[-1] - o1[-2])
    gap2 = float(o2[-1] - o2[-2])
    prem1 = bool(gap1 > two_eta + float(tol))
    prem2 = bool(gap2 > two_eta + float(tol))
    agree = bool(w1 == w2)
    violation = bool((prem1 or prem2) and not agree)
    return {
        "eta": eta,
        "two_eta": two_eta,
        "winner_1": w1,
        "winner_2": w2,
        "gap_1": gap1,
        "gap_2": gap2,
        "premise_holds_1": prem1,
        "premise_holds_2": prem2,
        "premise_holds_any": bool(prem1 or prem2),
        "argmax_agree": agree,
        "violation": violation,
    }


def goal_clustered_bootstrap_ci(
    groups: dict[Any, Sequence[float] | np.ndarray],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Bootstrap CI resampling WHOLE goal groups; returns ci_valid=False for < 2 groups (no fake point CI!)."""
    keys = sorted(groups.keys(), key=lambda k: str(k))
    arrays = [np.asarray(groups[k], dtype=np.float64).reshape(-1) for k in keys]
    arrays = [a for a in arrays if a.size > 0]
    if not arrays:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n_groups": 0, "n_items": 0, "ci_valid": False}
    full = np.concatenate(arrays, axis=0)
    est = float(stat_fn(full))
    n_g = len(arrays)
    if n_g < 2:
        return {"estimate": est, "ci_low": None, "ci_high": None, "n_groups": int(n_g), "n_items": int(full.size), "ci_valid": False}
    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_g, size=n_g)
        sample = np.concatenate([arrays[int(i)] for i in idx], axis=0)
        boots[b] = float(stat_fn(sample))
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return {
        "estimate": est,
        "ci_low": lo,
        "ci_high": hi,
        "n_groups": int(n_g),
        "n_items": int(full.size),
        "ci_valid": True,
    }


def survey_rate_and_clustered_ci(
    records: Sequence[dict[str, Any]],
    value_key: str,
    all_goal_ids: Sequence[Any] | None = None,
    population_size: float | None = None,
    group_key: str = "goal_id",
    weight_key: str = "inv_inclusion_prob",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Full-frame Horvitz-Thompson + Hajek ratio estimator with rare-event cluster upper bound (P0-08, P1-01, P1-02)."""
    if not records:
        return {
            "ht_rate": None,
            "hajek_rate": None,
            "hajek_ci_low": None,
            "hajek_ci_high": None,
            "unweighted_rate": None,
            "unweighted_ci_low": None,
            "unweighted_ci_high": None,
            "n_records": 0,
            "n_positive": 0,
            "n_groups_nonempty": 0,
            "n_groups_frame": len(set(all_goal_ids)) if all_goal_ids is not None else 0,
            "sum_weights": 0.0,
            "ci_valid": False,
            "rare_event_upper_bound": None,
        }

    # Build complete goal frame (including 0-count goals when provided!).
    rec_gids = {r[group_key] for r in records}
    frame_keys = sorted(rec_gids | set(all_goal_ids) if all_goal_ids is not None else rec_gids, key=lambda k: str(k))
    g_wsum: dict[Any, float] = {k: 0.0 for k in frame_keys}
    g_wnum: dict[Any, float] = {k: 0.0 for k in frame_keys}
    g_cnt: dict[Any, int] = {k: 0 for k in frame_keys}
    g_pos: dict[Any, float] = {k: 0.0 for k in frame_keys}

    n_pos = 0
    for r in records:
        k = r[group_key]
        v = float(r[value_key])
        w = float(r.get(weight_key, 1.0))
        if not (math.isfinite(v) and math.isfinite(w) and w > 0.0):
            raise ValueError(f"Invalid value/weight in survey_rate_and_clustered_ci: v={v!r}, w={w!r}")
        g_wsum[k] += w
        g_wnum[k] += v * w
        g_cnt[k] += 1
        g_pos[k] += v
        if v > 0.5:
            n_pos += 1

    num_arr = np.array([g_wnum[k] for k in frame_keys], dtype=np.float64)
    den_arr = np.array([g_wsum[k] for k in frame_keys], dtype=np.float64)
    cnt_arr = np.array([g_cnt[k] for k in frame_keys], dtype=np.float64)
    pos_arr = np.array([g_pos[k] for k in frame_keys], dtype=np.float64)

    total_w = float(den_arr.sum())
    hajek_est = float(num_arr.sum() / total_w) if total_w > 0 else None
    ht_est = float(num_arr.sum() / float(population_size)) if (population_size is not None and float(population_size) > 0) else None
    uw_est = float(pos_arr.sum() / cnt_arr.sum()) if cnt_arr.sum() > 0 else None
    n_nonempty = int(np.sum(cnt_arr > 0))
    n_frame = len(frame_keys)

    # Conservative one-sided cluster-level 95% exact Clopper-Pearson upper bound when zero events occur.
    rare_upper = float(1.0 - alpha ** (1.0 / max(1, n_nonempty))) if n_pos == 0 else None
    n_goals_any_pos = int(np.sum(pos_arr > 0.5))
    goal_any_rate = float(n_goals_any_pos / max(1, n_frame))
    g_lo, g_hi = wilson_ci_95(n_goals_any_pos, n_frame)

    if n_nonempty < 2:
        # Never produce fake point CIs from a single goal cluster!
        return {
            "ht_rate": ht_est,
            "hajek_rate": hajek_est,
            "hajek_ci_low": None,
            "hajek_ci_high": rare_upper,
            "unweighted_rate": uw_est,
            "unweighted_ci_low": None,
            "unweighted_ci_high": rare_upper,
            "n_records": int(len(records)),
            "n_positive": int(n_pos),
            "n_groups_nonempty": n_nonempty,
            "n_groups_frame": n_frame,
            "sum_weights": total_w,
            "ci_valid": False,
            "rare_event_upper_bound": rare_upper,
            "rare_event_goal_upper_bound": rare_upper,
            "goal_any_positive_rate": goal_any_rate,
            "goal_any_positive_wilson_ci": [float(g_lo), float(g_hi)],
        }

    rng = np.random.default_rng(int(seed))
    hj_boots = np.empty(int(n_boot), dtype=np.float64)
    uw_boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_frame, size=n_frame)
        hd = float(den_arr[idx].sum())
        hj_boots[b] = float(num_arr[idx].sum() / hd) if hd > 0 else float("nan")
        ud = float(cnt_arr[idx].sum())
        uw_boots[b] = float(pos_arr[idx].sum() / ud) if ud > 0 else float("nan")

    hj_lo = float(np.nanquantile(hj_boots, alpha / 2.0))
    hj_hi = float(np.nanquantile(hj_boots, 1.0 - alpha / 2.0))
    uw_lo = float(np.nanquantile(uw_boots, alpha / 2.0))
    uw_hi = float(np.nanquantile(uw_boots, 1.0 - alpha / 2.0))
    if rare_upper is not None:
        hj_hi = max(hj_hi, rare_upper)
        uw_hi = max(uw_hi, rare_upper)

    return {
        "ht_rate": ht_est,
        "hajek_rate": hajek_est,
        "hajek_ci_low": hj_lo,
        "hajek_ci_high": hj_hi,
        "unweighted_rate": uw_est,
        "unweighted_ci_low": uw_lo,
        "unweighted_ci_high": uw_hi,
        "n_records": int(len(records)),
        "n_positive": int(n_pos),
        "n_groups_nonempty": n_nonempty,
        "n_groups_frame": n_frame,
        "sum_weights": total_w,
        "ci_valid": True,
        "rare_event_upper_bound": rare_upper,
        "rare_event_goal_upper_bound": rare_upper,
        "goal_any_positive_rate": goal_any_rate,
        "goal_any_positive_wilson_ci": [float(g_lo), float(g_hi)],
    }


def weighted_rate_and_clustered_ci(
    records: Sequence[dict[str, Any]],
    value_key: str,
    group_key: str = "goal_id",
    weight_key: str = "inv_inclusion_prob",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Backwards-compatible alias exposing both weighted_rate (=hajek_rate) and ht_rate."""
    res = survey_rate_and_clustered_ci(
        records, value_key, group_key=group_key, weight_key=weight_key,
        n_boot=n_boot, seed=seed, alpha=alpha,
    )
    res["weighted_rate"] = res["hajek_rate"]
    res["weighted_ci_low"] = res["hajek_ci_low"]
    res["weighted_ci_high"] = res["hajek_ci_high"]
    return res


def _smd(vals_t: Sequence[float], vals_c: Sequence[float]) -> float | None:
    if len(vals_t) < 2 or len(vals_c) < 2:
        return None
    a = np.asarray(vals_t, dtype=np.float64)
    b = np.asarray(vals_c, dtype=np.float64)
    pooled = math.sqrt(0.5 * (float(np.var(a, ddof=1)) + float(np.var(b, ddof=1))))
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def _weighted_smd(vals_t: np.ndarray, wt: np.ndarray, vals_c: np.ndarray, wc: np.ndarray) -> float | None:
    if vals_t.size < 2 or vals_c.size < 2 or float(wt.sum()) <= 0.0 or float(wc.sum()) <= 0.0:
        return None
    wt_n = wt / float(wt.sum())
    wc_n = wc / float(wc.sum())
    mt = float(np.sum(wt_n * vals_t))
    mc = float(np.sum(wc_n * vals_c))
    vt = float(np.sum(wt_n * (vals_t - mt) ** 2))
    vc = float(np.sum(wc_n * (vals_c - mc) ** 2))
    pooled = math.sqrt(0.5 * (vt + vc))
    if pooled <= 1e-12:
        return 0.0
    return float((mt - mc) / pooled)


def _fit_weighted_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    l2: float = 0.5,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> np.ndarray:
    """Fast pure-NumPy damped IRLS solver for L2-regularized weighted logistic regression."""
    n, p = X.shape
    Xd = np.concatenate([np.ones((n, 1), dtype=np.float64), X.astype(np.float64)], axis=1)
    w_s = np.asarray(sample_weight, dtype=np.float64)
    w_s = w_s / max(float(np.mean(w_s)), 1e-12)
    yt = np.asarray(y, dtype=np.float64)
    beta = np.zeros(p + 1, dtype=np.float64)
    p0 = float(np.clip(np.sum(w_s * yt) / max(float(np.sum(w_s)), 1e-12), 1e-4, 1.0 - 1e-4))
    beta[0] = math.log(p0 / (1.0 - p0))
    reg = np.full(p + 1, float(l2), dtype=np.float64)
    reg[0] = 0.0  # Do not penalize intercept.

    for _ in range(int(max_iter)):
        eta = np.clip(Xd @ beta, -20.0, 20.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        grad = Xd.T @ (w_s * (prob - yt)) + reg * beta
        w_h = np.maximum(w_s * prob * (1.0 - prob), 1e-9)
        hess = (Xd * w_h[:, None]).T @ Xd + np.diag(reg + 1e-6)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step, _, _, _ = np.linalg.lstsq(hess, grad, rcond=None)
        if not np.all(np.isfinite(step)):
            break
        beta_new = beta - step
        # Simple backtracking damping if norm explodes.
        if float(np.max(np.abs(step))) > 5.0:
            scale = 5.0 / float(np.max(np.abs(step)))
            beta_new = beta - scale * step
        if float(np.max(np.abs(beta_new - beta))) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


def _predict_logistic_prob(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    Xd = np.concatenate([np.ones((X.shape[0], 1), dtype=np.float64), X.astype(np.float64)], axis=1)
    eta = np.clip(Xd @ beta, -20.0, 20.0)
    return np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-4, 1.0 - 1e-4)


def overlap_weighted_excess_and_ci(
    records: Sequence[dict[str, Any]],
    treated_key: str,
    outcome_key: str,
    cov_keys: Sequence[str] = ("phys_sep", "min_m", "progress_mean"),
    quad_keys: Sequence[str] = ("phys_sep", "min_m"),
    weight_key: str = "inv_inclusion_prob",
    group_key: str = "goal_id",
    l2: float = 0.05,
    min_overlap_retention: float = 0.70,
    min_goals: int = 20,
    max_abs_smd: float = 0.10,
    min_ess: float = 25.0,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Design-weighted overlap-weighting estimator with full refit goal-clustered bootstrap (Plan v2.1)."""
    n_all = len(records)
    if n_all < 4:
        return {
            "n_total": n_all,
            "n_treated": 0,
            "n_control": 0,
            "n_contributing_goals": 0,
            "overlap_retention_frac": 0.0,
            "ess_treated": 0.0,
            "ess_control": 0.0,
            "overlap_ok": False,
            "balance_ok": False,
            "max_abs_smd_post": None,
            "treated_rate": None,
            "control_rate": None,
            "excess_rate": None,
            "excess_ci_low": None,
            "excess_ci_high": None,
            "ci_valid": False,
            "covariate_balance": {},
        }

    t_arr = np.array([1.0 if bool(r.get(treated_key, False)) else 0.0 for r in records], dtype=np.float64)
    y_arr = np.array([1.0 if bool(r.get(outcome_key, False)) else 0.0 for r in records], dtype=np.float64)
    w_arr = np.array([float(r.get(weight_key, 1.0)) for r in records], dtype=np.float64)
    g_arr = np.array([int(r.get(group_key, 0)) for r in records], dtype=np.int64)
    if not (np.all(np.isfinite(w_arr)) and np.all(w_arr > 0.0)):
        raise ValueError("Invalid design weights in overlap_weighted_excess_and_ci")

    n_tr = int(np.sum(t_arr > 0.5))
    n_ct = int(np.sum(t_arr <= 0.5))
    uniq_goals = sorted(set(int(x) for x in g_arr.tolist()))
    if n_tr < 2 or n_ct < 2 or len(uniq_goals) < 2:
        return {
            "n_total": n_all,
            "n_treated": n_tr,
            "n_control": n_ct,
            "n_contributing_goals": len(uniq_goals),
            "overlap_retention_frac": 0.0,
            "ess_treated": 0.0,
            "ess_control": 0.0,
            "overlap_ok": False,
            "balance_ok": False,
            "max_abs_smd_post": None,
            "treated_rate": None,
            "control_rate": None,
            "excess_rate": None,
            "excess_ci_low": None,
            "excess_ci_high": None,
            "ci_valid": False,
            "covariate_balance": {},
        }

    # Build raw covariate matrix, skipping non-finite or missing/constant columns safely.
    kept_keys: list[str] = []
    cols: list[np.ndarray] = []
    for ck in cov_keys:
        vals = []
        ok_col = True
        for r in records:
            rv = r.get(ck)
            if rv is None:
                ok_col = False
                break
            fv = float(rv)
            if not math.isfinite(fv):
                ok_col = False
                break
            vals.append(fv)
        if not ok_col:
            continue
        col = np.asarray(vals, dtype=np.float64)
        if float(np.std(col)) > 1e-10:
            kept_keys.append(str(ck))
            cols.append(col)

    if not cols:
        X_raw = np.zeros((n_all, 0), dtype=np.float64)
    else:
        X_raw = np.stack(cols, axis=1)
    quad_idxs = [i for i, k in enumerate(kept_keys) if k in set(quad_keys)]
    ps_idx = kept_keys.index("phys_sep") if "phys_sep" in kept_keys else None

    def _fit_and_eval(idxs: np.ndarray) -> tuple[float | None, float | None, float | None, float, float, float, dict[str, Any]]:
        ti = t_arr[idxs]
        yi = y_arr[idxs]
        wi = w_arr[idxs]
        mt = ti > 0.5
        mc = ~mt
        if int(np.sum(mt)) < 2 or int(np.sum(mc)) < 2:
            return None, None, None, 0.0, 0.0, 0.0, {}
        if X_raw.shape[1] == 0:
            e = np.full(idxs.size, float(np.sum(wi * ti) / max(float(np.sum(wi)), 1e-12)), dtype=np.float64)
            e = np.clip(e, 1e-4, 1.0 - 1e-4)
            bal: dict[str, Any] = {}
        else:
            Xi = X_raw[idxs]
            mu = np.mean(Xi, axis=0, keepdims=True)
            sd = np.maximum(np.std(Xi, axis=0, keepdims=True), 1e-6)
            Xz = (Xi - mu) / sd
            if quad_idxs:
                Xd = np.concatenate([Xz, np.clip(Xz[:, quad_idxs] ** 2, 0.0, 25.0)], axis=1)
            else:
                Xd = Xz
            beta = _fit_weighted_logistic(Xd, ti, wi, l2=l2)
            e = _predict_logistic_prob(Xd, beta)
            bal = {}

        e_c_lo, e_c_hi = float(np.min(e[mc])), float(np.max(e[mc]))
        in_supp = (e[mt] >= e_c_lo) & (e[mt] <= e_c_hi)
        if ps_idx is not None:
            ps_vals = X_raw[idxs, ps_idx]
            ps_lo, ps_hi = float(np.min(ps_vals[mc])), float(np.max(ps_vals[mc]))
            in_supp = in_supp & (ps_vals[mt] >= ps_lo) & (ps_vals[mt] <= ps_hi)
        ret_frac = float(np.mean(in_supp)) if np.any(mt) else 0.0

        w1 = (1.0 - e[mt]) * wi[mt]
        w0 = e[mc] * wi[mc]
        s1 = float(np.sum(w1))
        s0 = float(np.sum(w0))
        if s1 <= 0.0 or s0 <= 0.0:
            return None, None, None, ret_frac, 0.0, 0.0, {}
        ess1 = float((s1 * s1) / max(float(np.sum(w1 * w1)), 1e-12))
        ess0 = float((s0 * s0) / max(float(np.sum(w0 * w0)), 1e-12))
        r1 = float(np.sum(w1 * yi[mt]) / s1)
        r0 = float(np.sum(w0 * yi[mc]) / s0)

        for ci, ck in enumerate(kept_keys):
            xc = X_raw[idxs, ci]
            bal[ck] = {
                "smd_pre": _weighted_smd(xc[mt], wi[mt], xc[mc], wi[mc]),
                "smd_post": _weighted_smd(xc[mt], w1, xc[mc], w0),
            }
        return r1, r0, r1 - r0, ret_frac, ess1, ess0, bal

    all_idx = np.arange(n_all, dtype=np.int64)
    r1_pt, r0_pt, rd_pt, ret_pt, ess1_pt, ess0_pt, bal_pt = _fit_and_eval(all_idx)
    post_smds = [abs(v["smd_post"]) for v in bal_pt.values() if v["smd_post"] is not None]
    max_smd_post = float(max(post_smds)) if post_smds else 0.0

    # Contributing goals = unique goals with >=1 treated or control in the fitted sample.
    n_tr_goals = len(set(int(x) for x in g_arr[t_arr > 0.5].tolist()))
    n_ct_goals = len(set(int(x) for x in g_arr[t_arr <= 0.5].tolist()))
    n_contrib_goals = min(n_tr_goals, n_ct_goals)
    overlap_ok = bool(
        ret_pt >= float(min_overlap_retention)
        and ess1_pt >= float(min_ess)
        and ess0_pt >= float(min_ess)
        and n_contrib_goals >= int(min_goals)
    )
    balance_ok = bool(bal_pt and max_smd_post <= float(max_abs_smd))

    # Full-refit goal-clustered bootstrap.
    g_to_idx: dict[int, np.ndarray] = {}
    for g in uniq_goals:
        g_to_idx[g] = np.where(g_arr == g)[0]
    g_lists = [g_to_idx[g] for g in uniq_goals]
    n_g = len(g_lists)

    rng = np.random.default_rng(int(seed))
    boots: list[float] = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n_g, size=n_g)
        b_idx = np.concatenate([g_lists[int(i)] for i in pick], axis=0)
        _, _, rd_b, _, _, _, _ = _fit_and_eval(b_idx)
        if rd_b is not None and math.isfinite(rd_b):
            boots.append(float(rd_b))

    if len(boots) >= max(10, int(0.5 * n_boot)):
        ci_lo = float(np.quantile(boots, alpha / 2.0))
        ci_hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
        ci_valid = True
    else:
        ci_lo = ci_hi = None
        ci_valid = False

    return {
        "n_total": n_all,
        "n_treated": n_tr,
        "n_control": n_ct,
        "n_contributing_goals": n_contrib_goals,
        "n_treated_goals": n_tr_goals,
        "n_control_goals": n_ct_goals,
        "overlap_retention_frac": float(ret_pt),
        "ess_treated": float(ess1_pt),
        "ess_control": float(ess0_pt),
        "overlap_ok": overlap_ok,
        "balance_ok": balance_ok,
        "max_abs_smd_post": max_smd_post,
        "treated_rate": r1_pt,
        "control_rate": r0_pt,
        "excess_rate": rd_pt,
        "excess_ci_low": ci_lo,
        "excess_ci_high": ci_hi,
        "ci_valid": ci_valid,
        "n_boot_valid": len(boots),
        "covariates_used": kept_keys,
        "quad_keys_used": [kept_keys[i] for i in quad_idxs],
        "covariate_balance": bal_pt,
    }


def match_controls_and_estimate_excess(
    treated: Sequence[dict[str, Any]],
    controls: Sequence[dict[str, Any]],
    value_key: str,
    exact_keys: Sequence[str] = ("layout_regime", "horizon_blocks", "actual_collision_either"),
    cont_keys: Sequence[str] = ("phys_sep", "progress_mean"),
    calipers: Sequence[float] = (1.5, 0.30),
    standardize_calipers: bool = False,
    min_matched: int = 10,
    min_goals: int = 5,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Exact-stratum + caliper 1:1 nearest-neighbor matched-control excess estimator (P0-07 / Plan v2.1)."""
    if len(calipers) != len(cont_keys):
        raise ValueError("calipers must align with cont_keys")
    eff_calipers = [float(c) for c in calipers]
    if standardize_calipers and treated and controls:
        eff_calipers = []
        for ck, cal in zip(cont_keys, calipers):
            pool_vals = [float(r.get(ck, 0.0)) for r in list(treated) + list(controls) if math.isfinite(float(r.get(ck, 0.0)))]
            sd = float(np.std(pool_vals, ddof=1)) if len(pool_vals) >= 2 else 1.0
            eff_calipers.append(float(cal) * max(sd, 1e-6))

    used_ctrl: set[int] = set()
    matched_pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []

    ctrl_by_stratum: dict[tuple[Any, ...], list[int]] = {}
    for ci, cr in enumerate(controls):
        key = tuple(cr.get(k) for k in exact_keys)
        ctrl_by_stratum.setdefault(key, []).append(ci)

    # Sort treated deterministically for reproducible matching.
    t_sorted = sorted(treated, key=lambda r: (int(r.get("goal_id", 0)), int(r.get("pair_id", 0))))
    for tr in t_sorted:
        skey = tuple(tr.get(k) for k in exact_keys)
        cand_idxs = [ci for ci in ctrl_by_stratum.get(skey, []) if ci not in used_ctrl]
        best_ci = None
        best_d = 1e30
        for ci in cand_idxs:
            cr = controls[ci]
            ok = True
            norm_sq = 0.0
            for ck, cal in zip(cont_keys, eff_calipers):
                tv = float(tr.get(ck, 0.0))
                cv = float(cr.get(ck, 0.0))
                if not (math.isfinite(tv) and math.isfinite(cv)) or abs(tv - cv) > float(cal):
                    ok = False
                    break
                norm_sq += ((tv - cv) / max(float(cal), 1e-6)) ** 2
            if ok and norm_sq < best_d:
                best_d = norm_sq
                best_ci = ci
        if best_ci is not None:
            used_ctrl.add(best_ci)
            matched_pairs.append((tr, controls[best_ci], math.sqrt(best_d)))

    n_matched = len(matched_pairs)
    goal_deltas: dict[Any, list[float]] = {}
    t_vals, c_vals = [], []
    for tr, cr, _ in matched_pairs:
        vt = float(tr[value_key])
        vc = float(cr[value_key])
        t_vals.append(vt)
        c_vals.append(vc)
        goal_deltas.setdefault(tr["goal_id"], []).append(vt - vc)

    n_goals = len(goal_deltas)
    common_support_ok = bool(n_matched >= int(min_matched) and n_goals >= int(min_goals))
    delta_ci = goal_clustered_bootstrap_ci(goal_deltas, stat_fn=np.mean, n_boot=n_boot, seed=seed)

    balance = {}
    post_smds = []
    for ck in cont_keys:
        smd_post = _smd([float(t.get(ck, 0.0)) for t, _, _ in matched_pairs], [float(c.get(ck, 0.0)) for _, c, _ in matched_pairs])
        if smd_post is not None:
            post_smds.append(abs(smd_post))
        balance[ck] = {
            "smd_pre": _smd([float(r.get(ck, 0.0)) for r in treated], [float(r.get(ck, 0.0)) for r in controls]),
            "smd_post": smd_post,
        }

    return {
        "n_treated": len(treated),
        "n_controls_available": len(controls),
        "n_matched": n_matched,
        "n_unmatched_treated": len(treated) - n_matched,
        "n_matched_goals": n_goals,
        "common_support_ok": common_support_ok,
        "standardize_calipers": bool(standardize_calipers),
        "max_abs_smd_post": (float(max(post_smds)) if post_smds else None),
        "treated_rate": float(np.mean(t_vals)) if t_vals else None,
        "control_rate": float(np.mean(c_vals)) if c_vals else None,
        "excess_rate": delta_ci["estimate"],
        "excess_ci_low": delta_ci["ci_low"],
        "excess_ci_high": delta_ci["ci_high"],
        "ci_valid": bool(delta_ci["ci_valid"]),
        "covariate_balance": balance,
        "matched_pair_ids": [[int(t["pair_id"]), int(c["pair_id"])] for t, c, _ in matched_pairs if "pair_id" in t and "pair_id" in c],
    }


def paired_clustered_diff_ci(
    group_deltas: dict[Any, Sequence[float]],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    equal_goal_weight: bool = False,
) -> dict[str, Any]:
    """Goal-clustered bootstrap CI for paired differences (episode-weighted by default to align with sign-flip)."""
    if equal_goal_weight:
        keys = sorted(group_deltas.keys(), key=lambda k: str(k))
        g_means = {k: [float(np.mean(group_deltas[k]))] for k in keys if len(group_deltas[k]) > 0}
        return goal_clustered_bootstrap_ci(g_means, stat_fn=np.mean, n_boot=n_boot, seed=seed, alpha=alpha)
    return goal_clustered_bootstrap_ci(group_deltas, stat_fn=np.mean, n_boot=n_boot, seed=seed, alpha=alpha)


def goal_clustered_sign_flip_test(
    group_deltas: dict[Any, Sequence[float]],
    n_perm: int = 4000,
    seed: int = 0,
    equal_goal_weight: bool = False,
) -> dict[str, Any]:
    """Cluster-level sign-flip permutation test aligned with bootstrap estimand (P1-03 / Plan v2.1)."""
    keys = sorted(group_deltas.keys(), key=lambda k: str(k))
    nonempty = [np.asarray(group_deltas[k], dtype=np.float64).reshape(-1) for k in keys if len(group_deltas[k]) > 0]
    n_g = len(nonempty)
    if n_g == 0:
        return {
            "n_groups": 0,
            "observed_mean": None,
            "p_two_sided": None,
            "p_greater": None,
            "goal_equal_weighted_p_two_sided": None,
            "equal_goal_weight": bool(equal_goal_weight),
        }

    sums = np.array([float(a.sum()) for a in nonempty], dtype=np.float64)
    total_n = float(sum(a.size for a in nonempty))
    g_means = np.array([float(a.mean()) for a in nonempty], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), n_g))

    perm_ep = (signs * sums[None, :]).sum(axis=1) / max(total_n, 1.0)
    obs_ep = float(sums.sum() / max(total_n, 1.0))
    p_ep_two = float((np.sum(np.abs(perm_ep) >= abs(obs_ep) - 1e-12) + 1) / (int(n_perm) + 1))
    p_ep_gt = float((np.sum(perm_ep >= obs_ep - 1e-12) + 1) / (int(n_perm) + 1))

    perm_eq = (signs * g_means[None, :]).mean(axis=1)
    obs_eq = float(np.mean(g_means))
    p_eq_two = float((np.sum(np.abs(perm_eq) >= abs(obs_eq) - 1e-12) + 1) / (int(n_perm) + 1))
    p_eq_gt = float((np.sum(perm_eq >= obs_eq - 1e-12) + 1) / (int(n_perm) + 1))

    if equal_goal_weight:
        return {
            "n_groups": n_g,
            "observed_mean": obs_eq,
            "p_two_sided": p_eq_two,
            "p_greater": p_eq_gt,
            "goal_equal_weighted_p_two_sided": p_eq_two,
            "episode_weighted_p_two_sided": p_ep_two,
            "equal_goal_weight": True,
        }
    return {
        "n_groups": n_g,
        "observed_mean": obs_ep,
        "p_two_sided": p_ep_two,
        "p_greater": p_ep_gt,
        "goal_equal_weighted_p_two_sided": p_eq_two,
        "episode_weighted_p_two_sided": p_ep_two,
        "equal_goal_weight": False,
    }


def ratio_of_aggregates_bootstrap_ci(
    group_num: dict[Any, Sequence[float]],
    group_den: dict[Any, Sequence[float]],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Goal-clustered CI for 1 - sum(num) / sum(den) without dropping zero-denominator pairs (Plan v2.1)."""
    keys = sorted(set(group_num.keys()) & set(group_den.keys()), key=lambda k: str(k))
    num_sums = []
    den_sums = []
    n_items = 0
    for k in keys:
        na = np.asarray(group_num[k], dtype=np.float64).reshape(-1)
        da = np.asarray(group_den[k], dtype=np.float64).reshape(-1)
        if na.size == 0 or da.size == 0:
            continue
        num_sums.append(float(na.sum()))
        den_sums.append(float(da.sum()))
        n_items += int(da.size)

    if not den_sums or float(sum(den_sums)) <= 1e-12:
        return {"estimate": None, "ci_low": None, "ci_high": None, "n_groups": len(den_sums), "n_items": n_items, "ci_valid": False}

    n_arr = np.asarray(num_sums, dtype=np.float64)
    d_arr = np.asarray(den_sums, dtype=np.float64)
    est = float(1.0 - n_arr.sum() / d_arr.sum())
    n_g = len(den_sums)
    if n_g < 2:
        return {"estimate": est, "ci_low": None, "ci_high": None, "n_groups": n_g, "n_items": n_items, "ci_valid": False}

    rng = np.random.default_rng(int(seed))
    boots = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_g, size=n_g)
        ds = float(d_arr[idx].sum())
        if ds > 1e-12:
            boots.append(float(1.0 - n_arr[idx].sum() / ds))
    if len(boots) < max(10, int(0.5 * n_boot)):
        return {"estimate": est, "ci_low": None, "ci_high": None, "n_groups": n_g, "n_items": n_items, "ci_valid": False}
    return {
        "estimate": est,
        "ci_low": float(np.quantile(boots, alpha / 2.0)),
        "ci_high": float(np.quantile(boots, 1.0 - alpha / 2.0)),
        "n_groups": n_g,
        "n_items": n_items,
        "ci_valid": True,
    }


def holm_bonferroni_adjust(pvals: dict[str, float | None]) -> dict[str, float | None]:
    """Step-down Holm-Bonferroni adjusted p-values preserving key names."""
    valid = [(k, float(v)) for k, v in pvals.items() if v is not None and math.isfinite(float(v))]
    out: dict[str, float | None] = {k: None for k in pvals}
    if not valid:
        return out
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    running_max = 0.0
    for rank, (k, pv) in enumerate(valid):
        adj = min(1.0, max(0.0, pv) * float(m - rank))
        if adj < running_max:
            adj = running_max
        else:
            running_max = adj
        out[k] = float(adj)
    return out


def mcnemar_exact_test(b_only: int, a_only: int) -> dict[str, Any]:
    """Exact McNemar paired test via binomial test on discordant pairs (descriptive alongside clustered tests)."""
    b = int(b_only)
    a = int(a_only)
    n_disc = b + a
    if n_disc <= 0:
        return {
            "b_only": b,
            "a_only": a,
            "n_discordant": 0,
            "p_two_sided": 1.0,
            "p_b_greater_a": 1.0,
        }
    p_two = float(binomtest(b, n_disc, 0.5, alternative="two-sided").pvalue)
    p_gt = float(binomtest(b, n_disc, 0.5, alternative="greater").pvalue)
    return {
        "b_only": b,
        "a_only": a,
        "n_discordant": n_disc,
        "p_two_sided": p_two,
        "p_b_greater_a": p_gt,
    }


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    odds, pval = fisher_exact([[int(a), int(b)], [int(c), int(d)]], alternative="two-sided")
    return {
        "odds_ratio": float(odds),
        "p_two_sided": float(pval),
        "table": [[int(a), int(b)], [int(c), int(d)]],
    }
