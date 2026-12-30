"""Pairwise-disjoint bipartite placebo matching & anti-Simpson's-paradox mechanism stats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from alibi_gp.graph import TokenGraph

_INFEASIBLE = 1e9


@dataclass
class PlaceboMatch:
    matched: bool
    a0: list[int]
    b0: list[int]
    reason: str = "ok"
    total_cost: float = 0.0
    smd_pos: float = 0.0
    smd_conf: float = 0.0
    smd_rev: float = 0.0


def _equal_bins(n: int, n_bins: int = 5) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=int)
    pos = np.arange(n, dtype=np.float64) / float(max(1, n - 1))
    return np.clip(np.floor(pos * n_bins).astype(int), 0, n_bins - 1)


def _quantile_bins(vals: np.ndarray, elig_mask: np.ndarray, n_bins: int = 5) -> np.ndarray:
    out = np.zeros(vals.shape[0], dtype=int)
    elig_idx = np.flatnonzero(elig_mask)
    if elig_idx.size == 0:
        return out
    edges = np.quantile(vals[elig_idx], np.linspace(0.0, 1.0, n_bins + 1))
    # Ensure strictly non-decreasing searchsorted behavior cleanly.
    for i in range(vals.shape[0]):
        b = int(np.searchsorted(edges[1:-1], vals[i], side="right"))
        out[i] = min(max(b, 0), n_bins - 1)
    return out


def _smd(x1: np.ndarray, x2: np.ndarray) -> float:
    if x1.size == 0 or x2.size == 0:
        return 0.0
    diff = abs(float(np.mean(x1)) - float(np.mean(x2)))
    v = 0.5 * (float(np.var(x1)) + float(np.var(x2)))
    if v < 1e-12:
        # Fix M14: unequal constant groups must NOT be reported as perfectly balanced (0.0)!
        return 0.0 if diff < 1e-12 else float("inf")
    return diff / float(np.sqrt(v))


def match_placebos(
    graph: TokenGraph,
    set_a: Sequence[int],
    set_b: Sequence[int],
    n_bins: int = 5,
    caliper: int = 1,
) -> PlaceboMatch:
    """Joint minimum-cost bipartite matching without replacement for (A0, B0).

    Guarantees 5-way pairwise disjointness: A, B, A0, B0, F are all disjoint,
    |A0| == |A|, |B0| == |B|, exact token category match, and bin diff <= caliper
    on position, confidence, and reveal time.
    """
    A = sorted(set(int(i) for i in set_a))
    B = sorted(set(int(i) for i in set_b))
    if not A or not B:
        return PlaceboMatch(False, [], [], reason="empty_coalition")
    if set(A) & set(B):
        return PlaceboMatch(False, [], [], reason="ab_not_disjoint")
    if any(not graph.eligible_mask[i] for i in A + B):
        return PlaceboMatch(False, [], [], reason="coalition_hits_answer_region")

    need = len(A) + len(B)
    used = set(A) | set(B)
    pool = sorted(int(i) for i in np.flatnonzero(graph.eligible_mask) if int(i) not in used)
    if len(pool) < need:
        return PlaceboMatch(False, [], [], reason="insufficient_eligible_pool")

    pos_bins = _equal_bins(graph.length, n_bins=n_bins)
    conf_bins = _quantile_bins(graph.feature_map["conf"], graph.eligible_mask, n_bins=n_bins)
    rev_bins = _quantile_bins(graph.feature_map["rev_time"], graph.eligible_mask, n_bins=n_bins)

    targets = A + B
    cost = np.full((need, len(pool)), _INFEASIBLE, dtype=np.float64)
    for r, t_idx in enumerate(targets):
        t_cat = graph.token_categories[t_idx]
        t_pb, t_cb, t_rb = int(pos_bins[t_idx]), int(conf_bins[t_idx]), int(rev_bins[t_idx])
        for c, p_idx in enumerate(pool):
            if graph.token_categories[p_idx] != t_cat:
                continue
            dp = abs(t_pb - int(pos_bins[p_idx]))
            dc = abs(t_cb - int(conf_bins[p_idx]))
            dr = abs(t_rb - int(rev_bins[p_idx]))
            if dp <= caliper and dc <= caliper and dr <= caliper:
                # Tiny deterministic tie-break favoring lower token index without overriding integer bin cost.
                cost[r, c] = float(dp + dc + dr) + 1e-6 * float(c)

    row_ind, col_ind = linear_sum_assignment(cost)
    if len(row_ind) != need:
        return PlaceboMatch(False, [], [], reason="assignment_incomplete")

    chosen_costs = cost[row_ind, col_ind]
    if float(np.max(chosen_costs)) >= _INFEASIBLE * 0.5:
        return PlaceboMatch(False, [], [], reason="caliper_infeasible")

    assigned = [pool[int(c)] for c in col_ind]
    a0 = sorted(assigned[: len(A)])
    b0 = sorted(assigned[len(A) :])

    # Hard 5-way disjointness assertion.
    f_set = set(int(i) for i in np.flatnonzero(graph.answer_mask))
    assert len(set(A) & set(B)) == 0
    assert len(set(a0) & set(b0)) == 0
    assert len((set(A) | set(B)) & (set(a0) | set(b0))) == 0
    assert len((set(A) | set(B) | set(a0) | set(b0)) & f_set) == 0

    ab = np.array(A + B, dtype=int)
    pab = np.array(a0 + b0, dtype=int)
    return PlaceboMatch(
        matched=True,
        a0=a0,
        b0=b0,
        reason="ok",
        total_cost=float(np.sum(np.floor(chosen_costs))),
        smd_pos=_smd(graph.feature_map["rel_pos"][ab], graph.feature_map["rel_pos"][pab]),
        smd_conf=_smd(graph.feature_map["conf"][ab], graph.feature_map["conf"][pab]),
        smd_rev=_smd(graph.feature_map["rev_time"][ab], graph.feature_map["rev_time"][pab]),
    )


def compute_mechanism_stats(
    i_vals: Sequence[float],
    d_ab_vals: Sequence[float],
    d_ba_vals: Sequence[float],
    question_ids: Sequence[str] | None = None,
    strata: Sequence[str] | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Stratified question-clustered simultaneous bootstrap (max-t / shared index matrix, P0.6)."""
    iv = np.asarray(i_vals, dtype=np.float64)
    dab = np.asarray(d_ab_vals, dtype=np.float64)
    dba = np.asarray(d_ba_vals, dtype=np.float64)
    if not (iv.shape == dab.shape == dba.shape):
        raise ValueError("All mechanism arrays must share identical shape")
    n = int(iv.shape[0])
    if n == 0:
        return {"n": 0}
    dmin = np.minimum(dab, dba)
    qids = list(question_ids) if question_ids is not None else [str(i) for i in range(n)]
    st_list = list(strata) if strata is not None else ["all"] * n
    if len(qids) != n or len(st_list) != n:
        raise ValueError("question_ids and strata lengths must match outcome arrays")

    # Collapse to unique question clusters (preventing pseudoreplication!).
    q_map: dict[str, tuple[str, list[int]]] = {}
    for idx, (qid, st) in enumerate(zip(qids, st_list)):
        if qid not in q_map:
            q_map[qid] = (str(st), [])
        q_map[qid][1].append(idx)

    clusters = list(q_map.keys())
    mat = np.zeros((len(clusters), 4), dtype=np.float64)  # [I, D_ab, D_ba, D_min]
    stratum_to_cidx: dict[str, list[int]] = {}
    for c_i, qid in enumerate(clusters):
        st, rows = q_map[qid]
        stratum_to_cidx.setdefault(st, []).append(c_i)
        mat[c_i, 0] = float(np.mean(iv[rows]))
        mat[c_i, 1] = float(np.mean(dab[rows]))
        mat[c_i, 2] = float(np.mean(dba[rows]))
        mat[c_i, 3] = float(np.mean(dmin[rows]))

    obs_means = mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    n_c = len(clusters)
    if n_c <= 1:
        ci_sim = [[float(m), float(m)] for m in obs_means]
        ci_marg = ci_sim
    else:
        # Shared stratified cluster bootstrap index matrix across ALL 4 endpoints.
        boot_idx_parts = []
        for c_idxs in stratum_to_cidx.values():
            arr_c = np.asarray(c_idxs, dtype=int)
            draws = rng.integers(0, arr_c.size, size=(int(n_boot), arr_c.size))
            boot_idx_parts.append(arr_c[draws])
        boot_idx = np.concatenate(boot_idx_parts, axis=1)  # [B, n_c]
        boot_means = mat[boot_idx].mean(axis=1)  # [B, 4]
        se = np.maximum(boot_means.std(axis=0), 1e-12)
        t_stats = np.max(np.abs(boot_means - obs_means[None, :]) / se[None, :], axis=1)
        q_crit = float(np.quantile(t_stats, 1.0 - alpha))
        ci_sim = [[float(obs_means[j] - q_crit * se[j]), float(obs_means[j] + q_crit * se[j])] for j in range(4)]
        ci_marg = [[float(np.quantile(boot_means[:, j], alpha / 2.0)), float(np.quantile(boot_means[:, j], 1.0 - alpha / 2.0))] for j in range(4)]

    return {
        "n_rows": n,
        "n_clusters": n_c,
        "I_mean": float(obs_means[0]),
        "I_ci95": ci_sim[0],
        "I_ci95_marginal": ci_marg[0],
        "D_ab_mean": float(obs_means[1]),
        "D_ab_ci95": ci_sim[1],
        "D_ba_mean": float(obs_means[2]),
        "D_ba_ci95": ci_sim[2],
        "D_min_mean": float(obs_means[3]),
        "D_min_ci95": ci_sim[3],
        "D_min_ci95_marginal": ci_marg[3],
    }
