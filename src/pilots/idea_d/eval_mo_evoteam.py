"""CPU evaluation & statistical audit for MO-EvoTeam v2 across banks, splits, transfers & ablations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, spearmanr

from pilots.common.stats import (
    holm_bonferroni,
    hypervolume_2d,
    wilcoxon_signed_rank,
    wilson_ci,
)

from .evo_team import (
    antithetic_factorial_team,
    best_k_indiv_team,
    dpp_k_team,
    encode_answer_matrix,
    greedy_diversity_team,
    marginal_balance_score,
    random_k_team,
    run_mo_evoteam_nsga2,
    run_random_pareto_search,
    run_scalarized_so_sweep,
    vectorized_team_metrics,
    zscore_conf_matrix,
)


def _load_banks(banks_dir: Path, model_tag: str, domains: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for dom in domains:
        p = banks_dir / f"bank_{model_tag}_{dom}.json"
        if p.exists():
            out[dom] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _concat_banks(banks: dict[str, dict[str, Any]], domains: Sequence[str]) -> dict[str, Any]:
    corr_parts, ose_corr_parts = [], []
    conf_parts, ose_conf_parts = [], []
    ans_all: list[list[str]] = []
    ose_ans_all: list[list[str]] = []
    task_domains: list[str] = []
    task_ids: list[str] = []
    policies = None
    for dom in domains:
        b = banks[dom]
        policies = b["policies"]
        corr_parts.append(np.asarray(b["corr_mat"], dtype=np.int32))
        conf_parts.append(np.asarray(b["conf_mat"], dtype=np.float32))
        ose_corr_parts.append(np.asarray(b["ose_corr_mat"], dtype=np.int32))
        ose_conf_parts.append(np.asarray(b["ose_conf_mat"], dtype=np.float32))
        ans_all.extend(b["ans_mat"])
        ose_ans_all.extend(b["ose_ans_mat"])
        task_domains.extend([dom] * b["n_tasks"])
        task_ids.extend(b["task_ids"])
    return {
        "policies": policies,
        "task_domains": np.asarray(task_domains),
        "task_ids": task_ids,
        "corr_mat": np.vstack(corr_parts),
        "ans_mat": ans_all,
        "ans_id_mat": encode_answer_matrix(ans_all),
        "conf_mat": np.vstack(conf_parts),
        "ose_corr_mat": np.vstack(ose_corr_parts),
        "ose_ans_mat": ose_ans_all,
        "ose_ans_id_mat": encode_answer_matrix(ose_ans_all),
        "ose_conf_mat": np.vstack(ose_conf_parts),
    }


def _slice_ans(ans_mat: Sequence[Sequence[str]], idxs: Sequence[int]) -> list[list[str]]:
    return [list(ans_mat[int(i)]) for i in idxs]


def _task_level_outcomes(
    team: tuple[int, ...],
    corr_mat: np.ndarray,
    ans_id_mat: np.ndarray,
    conf_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-task binary arrays (pass_vec, vote_vec) for McNemar exact paired tests."""
    n_tasks = int(corr_mat.shape[0])
    if n_tasks == 0 or not team:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    idx = list(team)
    k = len(idx)
    sub_c = corr_mat[:, idx] > 0
    sub_a = ans_id_mat[:, idx]
    sub_cf = np.ones((n_tasks, k), dtype=np.float64) if conf_mat is None else np.asarray(conf_mat[:, idx], dtype=np.float64)

    pass_vec = np.any(sub_c, axis=1).astype(np.int32)
    valid = sub_a >= 0
    eq = (sub_a[:, :, None] == sub_a[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    tri_prev = np.tril(np.ones((k, k), dtype=bool), k=-1)
    is_rep = valid & (~np.any(eq & tri_prev[None, :, :], axis=2))
    counts_rep = np.where(is_rep, eq.sum(axis=2), 0)
    max_c = counts_rep.max(axis=1)
    has_any = max_c > 0
    is_tied_top = is_rep & (counts_rep == max_c[:, None]) & has_any[:, None]
    ans_ok = np.any(eq & sub_c[:, None, :], axis=2)
    conf_sum = (eq * sub_cf[:, None, :]).sum(axis=2)
    pos_eps = np.arange(k, dtype=np.float64)[None, :] * 1e-12
    win_slot = np.argmax(np.where(is_tied_top, conf_sum - pos_eps, -1e18), axis=1)
    vote_vec = (ans_ok[np.arange(n_tasks), win_slot] & has_any).astype(np.int32)
    return pass_vec, vote_vec


def _mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
    b_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    c_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n_disc = b_cnt + c_cnt
    p = float(binomtest(min(b_cnt, c_cnt), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"wins_a": b_cnt, "wins_b": c_cnt, "p_value": p}


def _median_iqr(vals: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(med), float(q75 - q25)


def _run_so_evoteam(
    tr_corr: np.ndarray,
    tr_ans_id: np.ndarray,
    policies: Sequence[dict[str, Any]],
    k: int,
    pop_size: int = 48,
    generations: int = 60,
    seed: int = 0,
    tr_conf: np.ndarray | None = None,
) -> tuple[int, ...]:
    """Single-objective scalarized EA using SoftPass@K + SmoothVote@K + Disagree + Balance."""
    rng = np.random.default_rng(seed)
    m = tr_corr.shape[1]
    k_eff = min(k, m)
    delta = 1.0 / float(max(2, k_eff))
    mode_bins = np.array([int(p.get("stratum_mode", j % 3)) for j, p in enumerate(policies)], dtype=int)
    n_modes = int(mode_bins.max()) + 1 if mode_bins.size else 1

    bmat = tr_corr > 0
    pair_dis = np.zeros((m, m), dtype=np.float64)
    for a in range(m):
        for b in range(a + 1, m):
            d = float(np.mean(bmat[:, a] != bmat[:, b]))
            pair_dis[a, b] = d
            pair_dis[b, a] = d

    memo: dict[tuple[int, ...], float] = {}

    def _fit(team: tuple[int, ...]) -> float:
        cached = memo.get(team)
        if cached is not None:
            return cached
        vm = vectorized_team_metrics(team, tr_corr, tr_ans_id, tr_conf, delta=delta)
        if len(team) < 2:
            pdiv = 0.0
        else:
            tot = 0.0
            cnt = 0
            for ia in range(len(team)):
                for ib in range(ia + 1, len(team)):
                    tot += float(pair_dis[team[ia], team[ib]])
                    cnt += 1
            pdiv = tot / max(1, cnt)
        bal = marginal_balance_score(team, mode_bins, n_strata=n_modes)
        val = 0.55 * vm["soft_pass_at_k"] + 0.25 * vm["smooth_vote_at_k"] + 0.15 * pdiv + 0.05 * bal
        memo[team] = val
        return val

    pop_set: set[tuple[int, ...]] = set()
    att = 0
    while len(pop_set) < pop_size and att < pop_size * 10:
        pop_set.add(tuple(sorted(int(x) for x in rng.choice(m, size=k_eff, replace=False))))
        att += 1
    pop = list(pop_set)
    fits = [_fit(t) for t in pop]
    for _ in range(generations):
        children = []
        seen = set(pop)
        for _ in range(pop_size):
            i1, i2 = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
            p1 = pop[i1 if fits[i1] >= fits[i2] else i2]
            i3, i4 = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
            p2 = pop[i3 if fits[i3] >= fits[i4] else i4]
            if rng.random() < 0.7:
                union = sorted(set(p1) | set(p2))
                ch = tuple(sorted(int(x) for x in rng.choice(union, size=k_eff, replace=False)))
            else:
                ch = p1
            if rng.random() < 0.8:
                t = list(ch)
                avail = [j for j in range(m) if j not in t]
                if avail:
                    t[int(rng.integers(0, k_eff))] = int(avail[int(rng.integers(0, len(avail)))])
                    ch = tuple(sorted(t))
            if ch not in seen:
                seen.add(ch)
                children.append(ch)
        if not children:
            continue
        comb = pop + children
        cfits = fits + [_fit(c) for c in children]
        order = np.argsort(-np.asarray(cfits))[:pop_size]
        pop = [comb[int(i)] for i in order]
        fits = [cfits[int(i)] for i in order]
    return pop[0]


def _hv_2d_max(pairs_pass_vote: Sequence[tuple[float, float]]) -> float:
    if not pairs_pass_vote:
        return 0.0
    pts_min = np.array([[-p, -v] for p, v in pairs_pass_vote], dtype=float)
    return float(hypervolume_2d(pts_min, ref_point=(0.0, 0.0)))


def _stratified_split(task_domains: np.ndarray, split_seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(split_seed)
    tr_idx, te_idx = [], []
    for dom in sorted(set(task_domains.tolist())):
        idxs = rng.permutation(np.flatnonzero(task_domains == dom)).tolist()
        h = max(1, len(idxs) // 2)
        tr_idx.extend(idxs[:h])
        te_idx.extend(idxs[h:] if len(idxs) > 1 else idxs[:1])
    return tr_idx, te_idx


def _eval_single_split(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one stratified train/test split deterministically (picklable for ProcessPool)."""
    sp = int(payload["sp"])
    data = payload["data"]
    k = int(payload["k"])
    n_seeds = int(payload["n_seeds"])
    pop_size = int(payload["pop_size"])
    generations = int(payload["generations"])
    include_full_ablations = bool(payload["include_full_ablations"])
    method_names = payload["method_names"]
    hv_keys = payload["hv_keys"]
    pooled_keys = payload["pooled_keys"]
    stoch_methods = payload["stoch_methods"]
    def_idx = int(payload["def_idx"])

    policies = data["policies"]
    corr = data["corr_mat"]
    ans = data["ans_mat"]
    ans_id = data["ans_id_mat"]
    conf = data["conf_mat"]
    ose_corr = data["ose_corr_mat"]
    ose_ans_id = data["ose_ans_id_mat"]
    ose_conf = data["ose_conf_mat"]
    doms = data["task_domains"]
    m_pol = corr.shape[1]
    n_ose = ose_corr.shape[1]

    out_pass: dict[str, float] = {}
    out_vote: dict[str, float] = {}
    out_zvote: dict[str, float] = {}
    out_shv: dict[str, float] = {}
    out_tie: dict[str, float] = {}
    out_hv_full: dict[str, float] = {}
    out_hv_3pt: dict[str, float] = {}
    pooled_pass: dict[str, list[int]] = {mn: [] for mn in pooled_keys}
    pooled_vote: dict[str, list[int]] = {mn: [] for mn in pooled_keys}
    eval_counts: dict[str, list[int]] = {"mo_evoteam": []}
    if include_full_ablations:
        eval_counts["scalarized_sweep"] = []
        eval_counts["random_pareto"] = []

    tr_idx, te_idx = _stratified_split(doms, sp)
    tr_c, te_c = corr[tr_idx], corr[te_idx]
    tr_a = _slice_ans(ans, tr_idx)
    tr_aid, te_aid = ans_id[tr_idx], ans_id[te_idx]
    tr_cf, te_cf = conf[tr_idx], conf[te_idx]
    te_cf_z = zscore_conf_matrix(te_cf, ref_conf_mat=tr_cf)

    tr_ocf = ose_conf[tr_idx]
    te_oc, te_oaid, te_ocf = ose_corr[te_idx], ose_ans_id[te_idx], ose_conf[te_idx]
    te_ocf_z = zscore_conf_matrix(te_ocf, ref_conf_mat=tr_ocf)

    def _rec_det(name: str, team: tuple[int, ...], hv_key: str | None = None) -> None:
        vm = vectorized_team_metrics(team, te_c, te_aid, te_cf)
        vm_z = vectorized_team_metrics(team, te_c, te_aid, te_cf_z)
        out_pass[name] = vm["pass_at_k"]
        out_vote[name] = vm["vote_at_k"]
        out_zvote[name] = vm_z["vote_at_k"]
        out_shv[name] = vm["pass_at_k"] * vm["vote_at_k"]
        out_tie[name] = vm["tie_rate"]
        if hv_key is not None:
            hv_val = _hv_2d_max([(vm["pass_at_k"], vm["vote_at_k"])])
            out_hv_full[hv_key] = hv_val
            out_hv_3pt[hv_key] = hv_val
        if name in pooled_pass:
            pv, vv = _task_level_outcomes(team, te_c, te_aid, te_cf)
            pooled_pass[name].extend(pv.tolist())
            pooled_vote[name].extend(vv.tolist())

    _rec_det("greedy_default_k1", (def_idx,))
    ms = float(te_c.mean())
    out_pass["mean_single_k1"] = ms
    out_vote["mean_single_k1"] = ms
    out_zvote["mean_single_k1"] = ms
    out_shv["mean_single_k1"] = ms * ms
    out_tie["mean_single_k1"] = 0.0
    bs = float(te_c.mean(axis=0).max())
    out_pass["best_single_oracle_k1"] = bs
    out_vote["best_single_oracle_k1"] = bs
    out_zvote["best_single_oracle_k1"] = bs
    out_shv["best_single_oracle_k1"] = bs * bs
    out_tie["best_single_oracle_k1"] = 0.0

    _rec_det(f"topk_indiv_k{k}", best_k_indiv_team(tr_c, k), "topk_indiv")
    _rec_det(f"greedy_submod_k{k}", greedy_diversity_team(tr_c, k), "greedy_submod")
    _rec_det(f"dpp_k{k}", dpp_k_team(tr_c, k), "dpp")
    _rec_det(f"antithetic_k{k}", antithetic_factorial_team(policies, k), "antithetic")

    sp_p: dict[str, list[float]] = {m: [] for m in stoch_methods}
    sp_v: dict[str, list[float]] = {m: [] for m in stoch_methods}
    sp_zv: dict[str, list[float]] = {m: [] for m in stoch_methods}
    sp_shv: dict[str, list[float]] = {m: [] for m in stoch_methods}
    sp_t: dict[str, list[float]] = {m: [] for m in stoch_methods}

    hv_full_buf: dict[str, list[float]] = {hk: [] for hk in hv_keys if hk not in ("topk_indiv", "greedy_submod", "dpp", "antithetic")}
    hv_3pt_buf: dict[str, list[float]] = {hk: [] for hk in hv_full_buf}

    for sd in range(n_seeds):
        seed_val = sd + sp * 100

        ose_team = random_k_team(n_ose, min(k, n_ose), seed=seed_val)
        v_ose = vectorized_team_metrics(ose_team, te_oc, te_oaid, te_ocf)
        v_ose_z = vectorized_team_metrics(ose_team, te_oc, te_oaid, te_ocf_z)
        sp_p[f"ose_k{k}"].append(v_ose["pass_at_k"])
        sp_v[f"ose_k{k}"].append(v_ose["vote_at_k"])
        sp_zv[f"ose_k{k}"].append(v_ose_z["vote_at_k"])
        sp_shv[f"ose_k{k}"].append(v_ose["pass_at_k"] * v_ose["vote_at_k"])
        sp_t[f"ose_k{k}"].append(v_ose["tie_rate"])
        h_ose = _hv_2d_max([(v_ose["pass_at_k"], v_ose["vote_at_k"])])
        hv_full_buf["ose"].append(h_ose)
        hv_3pt_buf["ose"].append(h_ose)

        rb_team = random_k_team(m_pol, k, seed=seed_val)
        v_rb = vectorized_team_metrics(rb_team, te_c, te_aid, te_cf)
        v_rb_z = vectorized_team_metrics(rb_team, te_c, te_aid, te_cf_z)
        sp_p[f"random_bank_k{k}"].append(v_rb["pass_at_k"])
        sp_v[f"random_bank_k{k}"].append(v_rb["vote_at_k"])
        sp_zv[f"random_bank_k{k}"].append(v_rb_z["vote_at_k"])
        sp_shv[f"random_bank_k{k}"].append(v_rb["pass_at_k"] * v_rb["vote_at_k"])
        sp_t[f"random_bank_k{k}"].append(v_rb["tie_rate"])
        h_rb = _hv_2d_max([(v_rb["pass_at_k"], v_rb["vote_at_k"])])
        hv_full_buf["random_bank"].append(h_rb)
        hv_3pt_buf["random_bank"].append(h_rb)

        t_so = _run_so_evoteam(tr_c, tr_aid, policies, k=k, pop_size=pop_size, generations=generations, seed=seed_val, tr_conf=tr_cf)
        v_so = vectorized_team_metrics(t_so, te_c, te_aid, te_cf)
        v_so_z = vectorized_team_metrics(t_so, te_c, te_aid, te_cf_z)
        sp_p[f"so_evoteam_k{k}"].append(v_so["pass_at_k"])
        sp_v[f"so_evoteam_k{k}"].append(v_so["vote_at_k"])
        sp_zv[f"so_evoteam_k{k}"].append(v_so_z["vote_at_k"])
        sp_shv[f"so_evoteam_k{k}"].append(v_so["pass_at_k"] * v_so["vote_at_k"])
        sp_t[f"so_evoteam_k{k}"].append(v_so["tie_rate"])
        h_so = _hv_2d_max([(v_so["pass_at_k"], v_so["vote_at_k"])])
        hv_full_buf["so_evoteam"].append(h_so)
        hv_3pt_buf["so_evoteam"].append(h_so)

        v1 = run_mo_evoteam_nsga2(
            tr_c, tr_a, policies, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=False, use_smooth_vote=False, f3_mode="legacy",
            use_memetic=False, knee_3d=False, train_conf_mat=tr_cf, seed=seed_val,
            train_ans_id_mat=tr_aid,
        )
        t_v1_k = tuple(v1["knee_team"])
        v_v1 = vectorized_team_metrics(t_v1_k, te_c, te_aid, te_cf)
        v_v1_z = vectorized_team_metrics(t_v1_k, te_c, te_aid, te_cf_z)
        sp_p[f"mo_v1_legacy_k{k}_knee"].append(v_v1["pass_at_k"])
        sp_v[f"mo_v1_legacy_k{k}_knee"].append(v_v1["vote_at_k"])
        sp_zv[f"mo_v1_legacy_k{k}_knee"].append(v_v1_z["vote_at_k"])
        sp_shv[f"mo_v1_legacy_k{k}_knee"].append(v_v1["pass_at_k"] * v_v1["vote_at_k"])
        sp_t[f"mo_v1_legacy_k{k}_knee"].append(v_v1["tie_rate"])
        v1_pts_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in v1["pareto_teams"]]
        hv_full_buf["mo_v1_legacy"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in v1_pts_f]))
        v1_pts_3 = [vectorized_team_metrics(tuple(v1[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
        hv_3pt_buf["mo_v1_legacy"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in v1_pts_3]))

        nof3 = run_mo_evoteam_nsga2(
            tr_c, tr_a, policies, k=k, pop_size=pop_size, generations=generations,
            use_f3=False, use_soft_pass=True, use_smooth_vote=True, use_memetic=True,
            knee_3d=False, train_conf_mat=tr_cf, seed=seed_val, train_ans_id_mat=tr_aid,
        )
        v_nf = vectorized_team_metrics(tuple(nof3["knee_team"]), te_c, te_aid, te_cf)
        v_nf_z = vectorized_team_metrics(tuple(nof3["knee_team"]), te_c, te_aid, te_cf_z)
        sp_p[f"mo_wo_f3_k{k}_knee"].append(v_nf["pass_at_k"])
        sp_v[f"mo_wo_f3_k{k}_knee"].append(v_nf["vote_at_k"])
        sp_zv[f"mo_wo_f3_k{k}_knee"].append(v_nf_z["vote_at_k"])
        sp_shv[f"mo_wo_f3_k{k}_knee"].append(v_nf["pass_at_k"] * v_nf["vote_at_k"])
        sp_t[f"mo_wo_f3_k{k}_knee"].append(v_nf["tie_rate"])
        nf_pts_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in nof3["pareto_teams"]]
        hv_full_buf["mo_wo_f3"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in nf_pts_f]))
        nf_pts_3 = [vectorized_team_metrics(tuple(nof3[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
        hv_3pt_buf["mo_wo_f3"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in nf_pts_3]))

        mo = run_mo_evoteam_nsga2(
            tr_c, tr_a, policies, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd",
            use_memetic=True, knee_3d=True, train_conf_mat=tr_cf, seed=seed_val,
            train_ans_id_mat=tr_aid,
        )
        eval_counts["mo_evoteam"].append(int(mo["n_evals"]))
        pts_3_mo = []
        for tag, t_key in (("knee", "knee_team"), ("cov", "cov_team"), ("vote", "vote_team")):
            tm = tuple(mo[t_key])
            vm = vectorized_team_metrics(tm, te_c, te_aid, te_cf)
            vm_z = vectorized_team_metrics(tm, te_c, te_aid, te_cf_z)
            mname = f"mo_evoteam_k{k}_{tag}"
            sp_p[mname].append(vm["pass_at_k"])
            sp_v[mname].append(vm["vote_at_k"])
            sp_zv[mname].append(vm_z["vote_at_k"])
            sp_shv[mname].append(vm["pass_at_k"] * vm["vote_at_k"])
            sp_t[mname].append(vm["tie_rate"])
            pts_3_mo.append((vm["pass_at_k"], vm["vote_at_k"]))
        mo_pts_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in mo["pareto_teams"]]
        hv_full_buf["mo_evoteam"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in mo_pts_f]))
        hv_3pt_buf["mo_evoteam"].append(_hv_2d_max(pts_3_mo))

        if include_full_ablations:
            sw = run_scalarized_so_sweep(
                tr_c, tr_aid, k=k, weights=(0.0, 0.25, 0.5, 0.75, 1.0),
                pop_size=max(24, pop_size // 2), generations=max(30, generations // 2),
                seed=seed_val, train_conf_mat=tr_cf,
            )
            eval_counts["scalarized_sweep"].append(int(sw["n_evals"]))
            v_sw = vectorized_team_metrics(tuple(sw["knee_team"]), te_c, te_aid, te_cf)
            v_sw_z = vectorized_team_metrics(tuple(sw["knee_team"]), te_c, te_aid, te_cf_z)
            sp_p[f"scalarized_sweep_k{k}_knee"].append(v_sw["pass_at_k"])
            sp_v[f"scalarized_sweep_k{k}_knee"].append(v_sw["vote_at_k"])
            sp_zv[f"scalarized_sweep_k{k}_knee"].append(v_sw_z["vote_at_k"])
            sp_shv[f"scalarized_sweep_k{k}_knee"].append(v_sw["pass_at_k"] * v_sw["vote_at_k"])
            sp_t[f"scalarized_sweep_k{k}_knee"].append(v_sw["tie_rate"])
            sw_pts = [(vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf)["pass_at_k"],
                       vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf)["vote_at_k"]) for t in sw["pareto_teams"]]
            sw_hv = _hv_2d_max(sw_pts)
            hv_full_buf["scalarized_sweep"].append(sw_hv)
            hv_3pt_buf["scalarized_sweep"].append(sw_hv)

            rp = run_random_pareto_search(
                tr_c, tr_aid, k=k, n_evals=max(300, int(mo["n_evals"])),
                seed=seed_val, train_conf_mat=tr_cf,
            )
            eval_counts["random_pareto"].append(int(rp["n_evals"]))
            v_rp = vectorized_team_metrics(tuple(rp["knee_team"]), te_c, te_aid, te_cf)
            v_rp_z = vectorized_team_metrics(tuple(rp["knee_team"]), te_c, te_aid, te_cf_z)
            sp_p[f"random_pareto_k{k}_knee"].append(v_rp["pass_at_k"])
            sp_v[f"random_pareto_k{k}_knee"].append(v_rp["vote_at_k"])
            sp_zv[f"random_pareto_k{k}_knee"].append(v_rp_z["vote_at_k"])
            sp_shv[f"random_pareto_k{k}_knee"].append(v_rp["pass_at_k"] * v_rp["vote_at_k"])
            sp_t[f"random_pareto_k{k}_knee"].append(v_rp["tie_rate"])
            rp_pts = [(vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf)["pass_at_k"],
                       vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf)["vote_at_k"]) for t in rp["pareto_teams"]]
            rp_hv = _hv_2d_max(rp_pts)
            hv_full_buf["random_pareto"].append(rp_hv)
            hv_3pt_buf["random_pareto"].append(rp_hv)

            for hk, mname, kwargs in (
                ("mo_wo_softpass", f"mo_wo_softpass_k{k}_knee", dict(use_soft_pass=False, use_smooth_vote=True, f3_mode="sqd", use_memetic=True, knee_3d=True)),
                ("mo_wo_smoothvote", f"mo_wo_smoothvote_k{k}_knee", dict(use_soft_pass=True, use_smooth_vote=False, f3_mode="sqd", use_memetic=True, knee_3d=True)),
                ("mo_wo_memetic", f"mo_wo_memetic_k{k}_knee", dict(use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd", use_memetic=False, knee_3d=True)),
            ):
                ab = run_mo_evoteam_nsga2(
                    tr_c, tr_a, policies, k=k, pop_size=pop_size, generations=generations,
                    use_f3=True, train_conf_mat=tr_cf, seed=seed_val, train_ans_id_mat=tr_aid, **kwargs,
                )
                v_ab = vectorized_team_metrics(tuple(ab["knee_team"]), te_c, te_aid, te_cf)
                v_ab_z = vectorized_team_metrics(tuple(ab["knee_team"]), te_c, te_aid, te_cf_z)
                sp_p[mname].append(v_ab["pass_at_k"])
                sp_v[mname].append(v_ab["vote_at_k"])
                sp_zv[mname].append(v_ab_z["vote_at_k"])
                sp_shv[mname].append(v_ab["pass_at_k"] * v_ab["vote_at_k"])
                sp_t[mname].append(v_ab["tie_rate"])
                ab_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in ab["pareto_teams"]]
                hv_full_buf[hk].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in ab_f]))
                ab_3 = [vectorized_team_metrics(tuple(ab[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
                hv_3pt_buf[hk].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in ab_3]))

            asq = run_mo_evoteam_nsga2(
                tr_c, tr_a, policies, k=k, pop_size=pop_size, generations=generations,
                use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="asqd",
                alpha_wrong=0.35, use_memetic=True, knee_3d=True, train_conf_mat=tr_cf,
                seed=seed_val, train_ans_id_mat=tr_aid,
            )
            for tag, t_key in (("knee", "knee_team"), ("vote", "vote_team")):
                tm = tuple(asq[t_key])
                va = vectorized_team_metrics(tm, te_c, te_aid, te_cf)
                va_z = vectorized_team_metrics(tm, te_c, te_aid, te_cf_z)
                mn = f"mo_asqd_k{k}_{tag}"
                sp_p[mn].append(va["pass_at_k"])
                sp_v[mn].append(va["vote_at_k"])
                sp_zv[mn].append(va_z["vote_at_k"])
                sp_shv[mn].append(va["pass_at_k"] * va["vote_at_k"])
                sp_t[mn].append(va["tie_rate"])
            asq_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in asq["pareto_teams"]]
            hv_full_buf["mo_asqd"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in asq_f]))
            asq_3 = [vectorized_team_metrics(tuple(asq[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
            hv_3pt_buf["mo_asqd"].append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in asq_3]))

        if sd == 0:
            for mname, t_use, c_m, aid_m, cf_m in (
                (f"mo_evoteam_k{k}_knee", tuple(mo["knee_team"]), te_c, te_aid, te_cf),
                (f"mo_v1_legacy_k{k}_knee", t_v1_k, te_c, te_aid, te_cf),
                (f"ose_k{k}", ose_team, te_oc, te_oaid, te_ocf),
                (f"random_bank_k{k}", rb_team, te_c, te_aid, te_cf),
            ):
                pv, vv = _task_level_outcomes(t_use, c_m, aid_m, cf_m)
                pooled_pass[mname].extend(pv.tolist())
                pooled_vote[mname].extend(vv.tolist())

    for mname in stoch_methods:
        out_pass[mname] = float(np.mean(sp_p[mname]))
        out_vote[mname] = float(np.mean(sp_v[mname]))
        out_zvote[mname] = float(np.mean(sp_zv[mname]))
        out_shv[mname] = float(np.mean(sp_shv[mname]))
        out_tie[mname] = float(np.mean(sp_t[mname]))
    for hk in hv_full_buf:
        out_hv_full[hk] = float(np.mean(hv_full_buf[hk]))
        out_hv_3pt[hk] = float(np.mean(hv_3pt_buf[hk]))

    return {
        "sp": sp,
        "split_pass": out_pass,
        "split_vote": out_vote,
        "split_zvote": out_zvote,
        "split_shv": out_shv,
        "split_tie": out_tie,
        "split_hv_full": out_hv_full,
        "split_hv_3pt": out_hv_3pt,
        "pooled_pass": pooled_pass,
        "pooled_vote": pooled_vote,
        "eval_counts": eval_counts,
    }


def _evaluate_in_model(
    data: dict[str, Any],
    k: int,
    n_splits: int,
    n_seeds: int,
    pop_size: int = 48,
    generations: int = 60,
    include_full_ablations: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    policies = data["policies"]
    corr = data["corr_mat"]
    ose_corr = data["ose_corr_mat"]
    ose_ans_id = data["ose_ans_id_mat"]
    ose_conf = data["ose_conf_mat"]
    doms = data["task_domains"]
    n_ose = ose_corr.shape[1]

    core_methods = [
        "greedy_default_k1", "mean_single_k1", "best_single_oracle_k1",
        f"ose_k{k}", f"random_bank_k{k}",
        f"topk_indiv_k{k}", f"greedy_submod_k{k}", f"dpp_k{k}", f"antithetic_k{k}",
        f"so_evoteam_k{k}", f"mo_v1_legacy_k{k}_knee", f"mo_wo_f3_k{k}_knee",
        f"mo_evoteam_k{k}_knee", f"mo_evoteam_k{k}_cov", f"mo_evoteam_k{k}_vote",
    ]
    abl_methods = [
        f"scalarized_sweep_k{k}_knee", f"random_pareto_k{k}_knee",
        f"mo_wo_softpass_k{k}_knee", f"mo_wo_smoothvote_k{k}_knee", f"mo_wo_memetic_k{k}_knee",
        f"mo_asqd_k{k}_knee", f"mo_asqd_k{k}_vote",
    ] if include_full_ablations else []
    method_names = core_methods + abl_methods

    hv_keys = ["mo_evoteam", "mo_v1_legacy", "mo_wo_f3", "so_evoteam", "ose", "random_bank", "topk_indiv", "greedy_submod", "dpp", "antithetic"]
    if include_full_ablations:
        hv_keys.extend(["mo_asqd", "scalarized_sweep", "random_pareto", "mo_wo_softpass", "mo_wo_smoothvote", "mo_wo_memetic"])

    pooled_keys = (
        f"mo_evoteam_k{k}_knee",
        f"ose_k{k}",
        f"random_bank_k{k}",
        f"topk_indiv_k{k}",
        f"greedy_submod_k{k}",
        f"dpp_k{k}",
        f"antithetic_k{k}",
        f"mo_v1_legacy_k{k}_knee",
    )
    def_idx = next(
        (p["policy_idx"] for p in policies if p.get("prior_name") == "uniform" and p.get("score_mode") == "confidence" and float(p.get("order_temp", 1.0)) == 0.0),
        0,
    )
    stoch_methods = [
        f"ose_k{k}", f"random_bank_k{k}", f"so_evoteam_k{k}",
        f"mo_v1_legacy_k{k}_knee", f"mo_wo_f3_k{k}_knee",
        f"mo_evoteam_k{k}_knee", f"mo_evoteam_k{k}_cov", f"mo_evoteam_k{k}_vote",
    ] + abl_methods

    payloads = [
        {
            "sp": sp,
            "data": data,
            "k": k,
            "n_seeds": n_seeds,
            "pop_size": pop_size,
            "generations": generations,
            "include_full_ablations": include_full_ablations,
            "method_names": method_names,
            "hv_keys": hv_keys,
            "pooled_keys": pooled_keys,
            "stoch_methods": stoch_methods,
            "def_idx": def_idx,
        }
        for sp in range(n_splits)
    ]
    if workers > 1 and n_splits > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), n_splits)) as pool:
            split_results = list(pool.map(_eval_single_split, payloads))
    else:
        split_results = [_eval_single_split(p) for p in payloads]
    split_results.sort(key=lambda r: r["sp"])

    split_pass: dict[str, list[float]] = {mn: [r["split_pass"][mn] for r in split_results] for mn in method_names}
    split_vote: dict[str, list[float]] = {mn: [r["split_vote"][mn] for r in split_results] for mn in method_names}
    split_zvote: dict[str, list[float]] = {mn: [r["split_zvote"][mn] for r in split_results] for mn in method_names}
    split_shv: dict[str, list[float]] = {mn: [r["split_shv"][mn] for r in split_results] for mn in method_names}
    split_tie: dict[str, list[float]] = {mn: [r["split_tie"][mn] for r in split_results] for mn in method_names}
    split_hv_full: dict[str, list[float]] = {hk: [r["split_hv_full"][hk] for r in split_results] for hk in hv_keys}
    split_hv_3pt: dict[str, list[float]] = {hk: [r["split_hv_3pt"][hk] for r in split_results] for hk in hv_keys}

    pooled_pass: dict[str, list[int]] = {mn: [] for mn in pooled_keys}
    pooled_vote: dict[str, list[int]] = {mn: [] for mn in pooled_keys}
    eval_counts: dict[str, list[int]] = {"mo_evoteam": []}
    if include_full_ablations:
        eval_counts["scalarized_sweep"] = []
        eval_counts["random_pareto"] = []
    for r in split_results:
        for mn in pooled_keys:
            pooled_pass[mn].extend(r["pooled_pass"][mn])
            pooled_vote[mn].extend(r["pooled_vote"][mn])
        for ek in eval_counts:
            eval_counts[ek].extend(r["eval_counts"][ek])

    ose_curve = {}
    for ko in (2, 4, 8, 12):
        if ko > n_ose:
            continue
        ps, vs, zvs = [], [], []
        for sp in range(n_splits):
            tr_idx, te_idx = _stratified_split(doms, sp)
            te_oc, te_oaid, te_ocf = ose_corr[te_idx], ose_ans_id[te_idx], ose_conf[te_idx]
            te_ocf_z = zscore_conf_matrix(te_ocf, ref_conf_mat=ose_conf[tr_idx])
            for sd in range(n_seeds):
                tm = random_k_team(n_ose, ko, seed=sd + sp * 100)
                vm = vectorized_team_metrics(tm, te_oc, te_oaid, te_ocf)
                vm_z = vectorized_team_metrics(tm, te_oc, te_oaid, te_ocf_z)
                ps.append(vm["pass_at_k"])
                vs.append(vm["vote_at_k"])
                zvs.append(vm_z["vote_at_k"])
        ose_curve[str(ko)] = {
            "pass_at_k": round(float(np.mean(ps)), 4),
            "vote_at_k": round(float(np.mean(vs)), 4),
            "zvote_at_k": round(float(np.mean(zvs)), 4),
        }

    knee_name = f"mo_evoteam_k{k}_knee"
    comp_targets = [f"ose_k{k}", f"random_bank_k{k}", f"topk_indiv_k{k}", f"greedy_submod_k{k}", f"dpp_k{k}", f"antithetic_k{k}", f"so_evoteam_k{k}", f"mo_v1_legacy_k{k}_knee"]
    hv_targets = [hk for hk in hv_keys if hk != "mo_evoteam"]

    hv_full_p_raw = [wilcoxon_signed_rank(split_hv_full["mo_evoteam"], split_hv_full[t])["p_value"] for t in hv_targets]
    hv_full_p_adj = holm_bonferroni(hv_full_p_raw)
    hv_3pt_p_raw = [wilcoxon_signed_rank(split_hv_3pt["mo_evoteam"], split_hv_3pt[t])["p_value"] for t in hv_targets]
    hv_3pt_p_adj = holm_bonferroni(hv_3pt_p_raw)

    pass_p_raw = [wilcoxon_signed_rank(split_pass[knee_name], split_pass[t])["p_value"] for t in comp_targets]
    pass_p_adj = holm_bonferroni(pass_p_raw)
    vote_p_raw = [wilcoxon_signed_rank(split_vote[knee_name], split_vote[t])["p_value"] for t in comp_targets]
    vote_p_adj = holm_bonferroni(vote_p_raw)
    shv_p_raw = [wilcoxon_signed_rank(split_shv[knee_name], split_shv[t])["p_value"] for t in comp_targets]
    shv_p_adj = holm_bonferroni(shv_p_raw)

    wilson_summary = {}
    mcnemar_summary = {}
    for mname in pooled_pass:
        pa, va = pooled_pass[mname], pooled_vote[mname]
        wilson_summary[mname] = {
            "n_pooled": len(pa),
            "pass": [round(x, 4) for x in wilson_ci(sum(pa), len(pa))],
            "vote": [round(x, 4) for x in wilson_ci(sum(va), len(va))],
        }
        if mname != knee_name:
            mcnemar_summary[mname] = {
                "pass": _mcnemar_exact(pooled_pass[knee_name], pa),
                "vote": _mcnemar_exact(pooled_vote[knee_name], va),
            }

    mo_knee_p = float(np.mean(split_pass[knee_name]))
    mo_vote_v = float(np.mean(split_vote[f"mo_evoteam_k{k}_vote"]))
    ecm_pass = next((int(ko) / k for ko in sorted(ose_curve, key=int) if ose_curve[ko]["pass_at_k"] >= mo_knee_p), None)
    ecm_vote = next((int(ko) / k for ko in sorted(ose_curve, key=int) if ose_curve[ko]["vote_at_k"] >= mo_vote_v), None)

    methods_out: dict[str, dict[str, float]] = {}
    for mn in method_names:
        p_med, p_iqr = _median_iqr(split_pass[mn])
        v_med, v_iqr = _median_iqr(split_vote[mn])
        methods_out[mn] = {
            "pass_mean": round(float(np.mean(split_pass[mn])), 4),
            "pass_std": round(float(np.std(split_pass[mn])), 4),
            "pass_median": round(p_med, 4),
            "pass_iqr": round(p_iqr, 4),
            "vote_mean": round(float(np.mean(split_vote[mn])), 4),
            "vote_std": round(float(np.std(split_vote[mn])), 4),
            "vote_median": round(v_med, 4),
            "vote_iqr": round(v_iqr, 4),
            "zvote_mean": round(float(np.mean(split_zvote[mn])), 4),
            "zvote_std": round(float(np.std(split_zvote[mn])), 4),
            "single_hv_mean": round(float(np.mean(split_shv[mn])), 4),
            "single_hv_std": round(float(np.std(split_shv[mn])), 4),
            "tie_rate": round(float(np.mean(split_tie[mn])), 4),
        }

    return {
        "k": k,
        "n_tasks_total": int(corr.shape[0]),
        "oracle_bank_pass_at_M": round(float(np.mean(np.any(corr > 0, axis=1))), 4),
        "oracle_ose_pass_at_M": round(float(np.mean(np.any(ose_corr > 0, axis=1))), 4),
        "mean_evals": {ek: round(float(np.mean(ev)), 1) for ek, ev in eval_counts.items() if ev},
        "methods": methods_out,
        "hypervolume_2d_test": {
            t: {"mean": round(float(np.mean(split_hv_full[t])), 4), "std": round(float(np.std(split_hv_full[t])), 4)}
            for t in hv_keys
        },
        "hypervolume_3pt_test": {
            t: {"mean": round(float(np.mean(split_hv_3pt[t])), 4), "std": round(float(np.std(split_hv_3pt[t])), 4)}
            for t in hv_keys
        },
        "ose_scaling_curve": ose_curve,
        "ecm_pass_vs_ose": ecm_pass if ecm_pass is not None else f">{max(map(int, ose_curve))/k:.1f}x",
        "ecm_vote_vs_ose": ecm_vote if ecm_vote is not None else f">{max(map(int, ose_curve))/k:.1f}x",
        "wilcoxon_hv_mo_vs": {t: {"p_raw": round(pr, 5), "p_holm": round(pa, 5)} for t, pr, pa in zip(hv_targets, hv_full_p_raw, hv_full_p_adj)},
        "wilcoxon_hv3_mo_vs": {t: {"p_raw": round(pr, 5), "p_holm": round(pa, 5)} for t, pr, pa in zip(hv_targets, hv_3pt_p_raw, hv_3pt_p_adj)},
        "wilcoxon_pass_knee_vs": {t: {"p_raw": round(pr, 5), "p_holm": round(pa, 5)} for t, pr, pa in zip(comp_targets, pass_p_raw, pass_p_adj)},
        "wilcoxon_vote_knee_vs": {t: {"p_raw": round(pr, 5), "p_holm": round(pa, 5)} for t, pr, pa in zip(comp_targets, vote_p_raw, vote_p_adj)},
        "wilcoxon_shv_knee_vs": {t: {"p_raw": round(pr, 5), "p_holm": round(pa, 5)} for t, pr, pa in zip(comp_targets, shv_p_raw, shv_p_adj)},
        "wilson_95_ci": wilson_summary,
        "mcnemar_knee_vs": mcnemar_summary,
    }


def _eval_subbank_split(payload: dict[str, Any]) -> tuple[int, float, float, float, float]:
    sp = int(payload["sp"])
    sub_c = payload["sub_c"]
    sub_a = payload["sub_a"]
    sub_aid = payload["sub_aid"]
    sub_cf = payload["sub_cf"]
    sub_pols = payload["sub_pols"]
    doms = payload["doms"]
    k = int(payload["k"])
    n_seeds = int(payload["n_seeds"])
    pop_size = int(payload["pop_size"])
    generations = int(payload["generations"])
    tr_idx, te_idx = _stratified_split(doms, sp)
    tr_c, te_c = sub_c[tr_idx], sub_c[te_idx]
    tr_aid, te_aid = sub_aid[tr_idx], sub_aid[te_idx]
    tr_cf, te_cf = sub_cf[tr_idx], sub_cf[te_idx]
    tr_a = _slice_ans(sub_a, tr_idx)
    skp, skv, svp, svv = [], [], [], []
    for sd in range(n_seeds):
        mo = run_mo_evoteam_nsga2(
            tr_c, tr_a, sub_pols, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd",
            use_memetic=True, knee_3d=True, train_conf_mat=tr_cf,
            seed=sd + sp * 100, train_ans_id_mat=tr_aid,
        )
        vk = vectorized_team_metrics(tuple(mo["knee_team"]), te_c, te_aid, te_cf)
        vv_m = vectorized_team_metrics(tuple(mo["vote_team"]), te_c, te_aid, te_cf)
        skp.append(vk["pass_at_k"])
        skv.append(vk["vote_at_k"])
        svp.append(vv_m["pass_at_k"])
        svv.append(vv_m["vote_at_k"])
    return sp, float(np.mean(skp)), float(np.mean(skv)), float(np.mean(svp)), float(np.mean(svv))


def _evaluate_subbank_ablation(
    data: dict[str, Any],
    k: int = 4,
    n_splits: int = 10,
    n_seeds: int = 5,
    pop_size: int = 48,
    generations: int = 60,
    workers: int = 1,
) -> dict[str, dict[str, Any]]:
    """RQ5 search-space ablation: full M=24 vs mode-only vs prior-only vs deterministic-only."""
    policies = data["policies"]
    subsets = {
        "full_24": [p["policy_idx"] for p in policies],
        "mode_only_uniform": [p["policy_idx"] for p in policies if p.get("prior_name") == "uniform"],
        "prior_only_conf": [p["policy_idx"] for p in policies if p.get("score_mode") == "confidence"],
        "temp0_only": [p["policy_idx"] for p in policies if float(p.get("order_temp", 1.0)) == 0.0],
    }
    out: dict[str, dict[str, Any]] = {}
    corr = data["corr_mat"]
    ans = data["ans_mat"]
    ans_id = data["ans_id_mat"]
    conf = data["conf_mat"]
    doms = data["task_domains"]

    for sname, idxs in subsets.items():
        if len(idxs) < k:
            continue
        sub_pols = [dict(policies[j], policy_idx=i) for i, j in enumerate(idxs)]
        sub_c = corr[:, idxs]
        sub_aid = ans_id[:, idxs]
        sub_cf = conf[:, idxs]
        sub_a = [[row[j] for j in idxs] for row in ans]
        payloads = [
            {
                "sp": sp, "sub_c": sub_c, "sub_a": sub_a, "sub_aid": sub_aid,
                "sub_cf": sub_cf, "sub_pols": sub_pols, "doms": doms,
                "k": k, "n_seeds": n_seeds, "pop_size": pop_size, "generations": generations,
            }
            for sp in range(n_splits)
        ]
        if workers > 1 and n_splits > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), n_splits)) as pool:
                rows = list(pool.map(_eval_subbank_split, payloads))
        else:
            rows = [_eval_subbank_split(p) for p in payloads]
        rows.sort(key=lambda r: r[0])
        kp = [r[1] for r in rows]
        kv = [r[2] for r in rows]
        vp = [r[3] for r in rows]
        vv = [r[4] for r in rows]
        shv_k = [p * v for p, v in zip(kp, kv)]
        out[sname] = {
            "m_policies": len(idxs),
            "oracle_pass": round(float(np.mean(np.any(sub_c > 0, axis=1))), 4),
            "knee_pass": round(float(np.mean(kp)), 4),
            "knee_vote": round(float(np.mean(kv)), 4),
            "knee_single_hv": round(float(np.mean(shv_k)), 4),
            "vote_pass": round(float(np.mean(vp)), 4),
            "vote_vote": round(float(np.mean(vv)), 4),
        }
    return out


def _cross_model_transfer(
    src: dict[str, Any],
    tgt: dict[str, Any],
    k: int = 4,
    n_seeds: int = 5,
    pop_size: int = 48,
    generations: int = 60,
) -> dict[str, Any]:
    policies = src["policies"]
    sc, sa, said, scf = src["corr_mat"], src["ans_mat"], src["ans_id_mat"], src["conf_mat"]
    tc, taid, tcf = tgt["corr_mat"], tgt["ans_id_mat"], tgt["conf_mat"]
    toc, toaid, tocf = tgt["ose_corr_mat"], tgt["ose_ans_id_mat"], tgt["ose_conf_mat"]
    # Strictly unsupervised target standardization (0 labels on target!).
    tcf_z = zscore_conf_matrix(tcf, ref_conf_mat=None)
    tocf_z = zscore_conf_matrix(tocf, ref_conf_mat=None)

    buf: dict[str, list[dict[str, float]]] = {
        key: [] for key in (
            "mo_evoteam_knee", "mo_evoteam_cov", "mo_evoteam_vote",
            "mo_asqd_knee", "mo_asqd_vote",
            "mo_v1_legacy_knee", "so_evoteam", "ose_k4", "ose_k8", "random_bank_k4",
        )
    }
    hv_mo_f, hv_mo_3, hv_asq_3, hv_v1_f, hv_so = [], [], [], [], []

    for sd in range(n_seeds):
        mo = run_mo_evoteam_nsga2(
            sc, sa, policies, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd",
            use_memetic=True, knee_3d=True, train_conf_mat=scf, seed=sd, train_ans_id_mat=said,
        )
        pts3 = []
        for tag, t_key in (("knee", "knee_team"), ("cov", "cov_team"), ("vote", "vote_team")):
            vm = vectorized_team_metrics(tuple(mo[t_key]), tc, taid, tcf)
            vm_z = vectorized_team_metrics(tuple(mo[t_key]), tc, taid, tcf_z)
            buf[f"mo_evoteam_{tag}"].append({"pass_at_k": vm["pass_at_k"], "vote_at_k": vm["vote_at_k"], "zvote_at_k": vm_z["vote_at_k"]})
            pts3.append((vm["pass_at_k"], vm["vote_at_k"]))
        hv_mo_3.append(_hv_2d_max(pts3))
        mo_pts = [vectorized_team_metrics(tuple(t), tc, taid, tcf) for t in mo["pareto_teams"]]
        hv_mo_f.append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in mo_pts]))

        asq = run_mo_evoteam_nsga2(
            sc, sa, policies, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="asqd",
            alpha_wrong=0.35, use_memetic=True, knee_3d=True, train_conf_mat=scf, seed=sd, train_ans_id_mat=said,
        )
        for tag, t_key in (("knee", "knee_team"), ("vote", "vote_team")):
            vm = vectorized_team_metrics(tuple(asq[t_key]), tc, taid, tcf)
            vm_z = vectorized_team_metrics(tuple(asq[t_key]), tc, taid, tcf_z)
            buf[f"mo_asqd_{tag}"].append({"pass_at_k": vm["pass_at_k"], "vote_at_k": vm["vote_at_k"], "zvote_at_k": vm_z["vote_at_k"]})
        asq3 = [vectorized_team_metrics(tuple(asq[tk]), tc, taid, tcf) for tk in ("knee_team", "cov_team", "vote_team")]
        hv_asq_3.append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in asq3]))

        v1 = run_mo_evoteam_nsga2(
            sc, sa, policies, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=False, use_smooth_vote=False, f3_mode="legacy",
            use_memetic=False, knee_3d=False, train_conf_mat=scf, seed=sd, train_ans_id_mat=said,
        )
        vv1 = vectorized_team_metrics(tuple(v1["knee_team"]), tc, taid, tcf)
        vv1_z = vectorized_team_metrics(tuple(v1["knee_team"]), tc, taid, tcf_z)
        buf["mo_v1_legacy_knee"].append({"pass_at_k": vv1["pass_at_k"], "vote_at_k": vv1["vote_at_k"], "zvote_at_k": vv1_z["vote_at_k"]})
        v1_pts = [vectorized_team_metrics(tuple(t), tc, taid, tcf) for t in v1["pareto_teams"]]
        hv_v1_f.append(_hv_2d_max([(x["pass_at_k"], x["vote_at_k"]) for x in v1_pts]))

        so_t = _run_so_evoteam(sc, said, policies, k=k, pop_size=pop_size, generations=generations, seed=sd, tr_conf=scf)
        v_so = vectorized_team_metrics(so_t, tc, taid, tcf)
        v_so_z = vectorized_team_metrics(so_t, tc, taid, tcf_z)
        buf["so_evoteam"].append({"pass_at_k": v_so["pass_at_k"], "vote_at_k": v_so["vote_at_k"], "zvote_at_k": v_so_z["vote_at_k"]})
        hv_so.append(_hv_2d_max([(v_so["pass_at_k"], v_so["vote_at_k"])]))

        tm_o4 = random_k_team(toc.shape[1], min(k, toc.shape[1]), seed=sd)
        vo4 = vectorized_team_metrics(tm_o4, toc, toaid, tocf)
        vo4_z = vectorized_team_metrics(tm_o4, toc, toaid, tocf_z)
        buf["ose_k4"].append({"pass_at_k": vo4["pass_at_k"], "vote_at_k": vo4["vote_at_k"], "zvote_at_k": vo4_z["vote_at_k"]})

        tm_o8 = random_k_team(toc.shape[1], min(k * 2, toc.shape[1]), seed=sd)
        vo8 = vectorized_team_metrics(tm_o8, toc, toaid, tocf)
        vo8_z = vectorized_team_metrics(tm_o8, toc, toaid, tocf_z)
        buf["ose_k8"].append({"pass_at_k": vo8["pass_at_k"], "vote_at_k": vo8["vote_at_k"], "zvote_at_k": vo8_z["vote_at_k"]})

        tm_rb = random_k_team(tc.shape[1], k, seed=sd)
        vrb = vectorized_team_metrics(tm_rb, tc, taid, tcf)
        vrb_z = vectorized_team_metrics(tm_rb, tc, taid, tcf_z)
        buf["random_bank_k4"].append({"pass_at_k": vrb["pass_at_k"], "vote_at_k": vrb["vote_at_k"], "zvote_at_k": vrb_z["vote_at_k"]})

    def _agg(lst: list[dict[str, float]]) -> dict[str, float]:
        pm = float(np.mean([x["pass_at_k"] for x in lst]))
        vm = float(np.mean([x["vote_at_k"] for x in lst]))
        zm = float(np.mean([x["zvote_at_k"] for x in lst]))
        return {"pass": round(pm, 4), "vote": round(vm, 4), "zvote": round(zm, 4), "single_hv": round(pm * vm, 4)}

    def _det(team: tuple[int, ...]) -> dict[str, float]:
        v = vectorized_team_metrics(team, tc, taid, tcf)
        vz = vectorized_team_metrics(team, tc, taid, tcf_z)
        return {
            "pass": round(v["pass_at_k"], 4),
            "vote": round(v["vote_at_k"], 4),
            "zvote": round(vz["vote_at_k"], 4),
            "single_hv": round(v["pass_at_k"] * v["vote_at_k"], 4),
        }

    rho, pval = spearmanr(sc.mean(axis=0), tc.mean(axis=0))
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(pval), 5),
        "tgt_oracle_24": round(float(np.mean(np.any(tc > 0, axis=1))), 4),
        "tgt_mean_single": round(float(tc.mean()), 4),
        "mo_evoteam_knee": _agg(buf["mo_evoteam_knee"]),
        "mo_evoteam_cov": _agg(buf["mo_evoteam_cov"]),
        "mo_evoteam_vote": _agg(buf["mo_evoteam_vote"]),
        "mo_evoteam_hv": round(float(np.mean(hv_mo_f)), 4),
        "mo_evoteam_hv3": round(float(np.mean(hv_mo_3)), 4),
        "mo_asqd_knee": _agg(buf["mo_asqd_knee"]),
        "mo_asqd_vote": _agg(buf["mo_asqd_vote"]),
        "mo_asqd_hv3": round(float(np.mean(hv_asq_3)), 4),
        "mo_v1_legacy_knee": _agg(buf["mo_v1_legacy_knee"]),
        "mo_v1_legacy_hv": round(float(np.mean(hv_v1_f)), 4),
        "so_evoteam": _agg(buf["so_evoteam"]),
        "so_evoteam_hv": round(float(np.mean(hv_so)), 4),
        "topk_indiv": _det(best_k_indiv_team(sc, k)),
        "greedy_submod": _det(greedy_diversity_team(sc, k)),
        "dpp": _det(dpp_k_team(sc, k)),
        "antithetic": _det(antithetic_factorial_team(policies, k)),
        "ose_k4": _agg(buf["ose_k4"]),
        "ose_k8": _agg(buf["ose_k8"]),
        "random_bank_k4": _agg(buf["random_bank_k4"]),
    }


def _main_effects(bank: dict[str, Any]) -> dict[str, dict[str, float]]:
    corr = np.asarray(bank["corr_mat"], dtype=float)
    pols = bank["policies"]
    out: dict[str, dict[str, float]] = {}
    for factor in ("score_mode", "prior_name", "order_temp"):
        groups: dict[str, list[float]] = {}
        for j, p in enumerate(pols):
            groups.setdefault(str(p[factor]), []).append(float(corr[:, j].mean()))
        out[factor] = {k: round(float(np.mean(v)), 4) for k, v in sorted(groups.items())}
    return out


def _render_markdown(results: dict[str, Any]) -> str:
    cfg = results["config"]
    lines = [
        "# MO-EvoTeam v2 (GECCO 2027) — Complete Benchmark Results Summary",
        "",
        f"- **Protocol:** `{cfg['n_splits']} stratified splits × {cfg['n_seeds']} seeds`, `pop={cfg['pop_size']}`, `gen={cfg['generations']}`, `wall={results.get('wall_clock_seconds', 0.0):.1f}s`",
        "",
    ]

    if results.get("extraction_provenance"):
        lines.append("## Extraction Provenance & Efficiency")
        lines.append("| Model / Domain | N | `L / T` | `NaN` | Peak VRAM (GiB) | Wall (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for key, pv in results["extraction_provenance"].items():
            lines.append(f"| `{key}` | {pv['n_tasks']} | `{pv['gen_len']} / {pv['gen_steps']}` | {pv['nan_count']} | {pv['peak_vram_gib']:.2f} | {pv['wall_clock_seconds']:.1f} |")
        lines.append("")

    for mtag, mres in results.get("in_model", {}).items():
        comb = mres.get("combined_k4", {})
        if not comb:
            continue
        lines.append(f"## In-Model Combined (`{mtag}`, K=4, {cfg['n_splits']} splits × {cfg['n_seeds']} seeds)")
        lines.append(
            f"- **Tasks:** `{comb['n_tasks_total']}` · **Oracle(24):** `{comb['oracle_bank_pass_at_M']}` · "
            f"**Oracle(OSE):** `{comb['oracle_ose_pass_at_M']}` · **ECM Pass:** `{comb['ecm_pass_vs_ose']}` · "
            f"**ECM Vote:** `{comb['ecm_vote_vs_ose']}` · **Mean Evals:** `{comb.get('mean_evals', {})}`"
        )
        lines.append("")
        lines.append("| Method | `Pass@4` (±std) | `Vote@4` (±std) | `Z-Vote@4` | `SingleHV` | `Med[IQR]` (P / V) | Tie |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for mn, mv in comb["methods"].items():
            lines.append(
                f"| `{mn}` | {mv['pass_mean']:.4f} ± {mv['pass_std']:.4f} | "
                f"{mv['vote_mean']:.4f} ± {mv['vote_std']:.4f} | {mv['zvote_mean']:.4f} | "
                f"{mv['single_hv_mean']:.4f} | {mv['pass_median']:.3f}[{mv['pass_iqr']:.3f}] / {mv['vote_median']:.3f}[{mv['vote_iqr']:.3f}] | "
                f"{mv['tie_rate']:.3f} |"
            )
        lines.append("")
        lines.append("**Full-Front 2D Test HV:** " + ", ".join(f"`{k}={v['mean']:.4f}`" for k, v in comb["hypervolume_2d_test"].items()))
        lines.append("")
        lines.append("**3-Point Test HV (fair low-cardinality):** " + ", ".join(f"`{k}={v['mean']:.4f}`" for k, v in comb["hypervolume_3pt_test"].items()))
        lines.append("")
        lines.append("**OSE Scaling Curve:** " + ", ".join(f"`K={k}: P={v['pass_at_k']:.4f}/V={v['vote_at_k']:.4f}/ZV={v['zvote_at_k']:.4f}`" for k, v in comb["ose_scaling_curve"].items()))
        lines.append("")
        lines.append("**Wilcoxon `p_holm` (`MO-EvoTeam` Full-Front HV vs):** " + ", ".join(f"`{k}={v['p_holm']:.4f}`" for k, v in comb["wilcoxon_hv_mo_vs"].items()))
        lines.append("")
        lines.append("**Wilcoxon `p_holm` (`MO-EvoTeam` 3-Point HV vs):** " + ", ".join(f"`{k}={v['p_holm']:.4f}`" for k, v in comb["wilcoxon_hv3_mo_vs"].items()))
        lines.append("")
        lines.append("**Wilcoxon `p_holm` (`MO-Knee` SingleHV vs):** " + ", ".join(f"`{k}={v['p_holm']:.4f}`" for k, v in comb["wilcoxon_shv_knee_vs"].items()))
        lines.append("")

        # Scaling K=2, K=8 brief summary
        lines.append(f"### Budget Scaling (`{mtag}`, K ∈ {{2, 4, 8}})")
        lines.append("| K | `MO-Knee` (P/V) | `MO-Vote` (P/V) | `MO-v1` (P/V) | `DPP` (P/V) | `GDiv` (P/V) | `OSE` (P/V) | HV3 (`MO`/`DPP`/`GDiv`/`OSE`) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k_val in (2, 4, 8):
            ck = mres.get(f"combined_k{k_val}")
            if not ck:
                continue
            ms = ck["methods"]
            h3 = ck["hypervolume_3pt_test"]
            lines.append(
                f"| {k_val} | {ms[f'mo_evoteam_k{k_val}_knee']['pass_mean']:.3f}/{ms[f'mo_evoteam_k{k_val}_knee']['vote_mean']:.3f} | "
                f"{ms[f'mo_evoteam_k{k_val}_vote']['pass_mean']:.3f}/{ms[f'mo_evoteam_k{k_val}_vote']['vote_mean']:.3f} | "
                f"{ms[f'mo_v1_legacy_k{k_val}_knee']['pass_mean']:.3f}/{ms[f'mo_v1_legacy_k{k_val}_knee']['vote_mean']:.3f} | "
                f"{ms[f'dpp_k{k_val}']['pass_mean']:.3f}/{ms[f'dpp_k{k_val}']['vote_mean']:.3f} | "
                f"{ms[f'greedy_submod_k{k_val}']['pass_mean']:.3f}/{ms[f'greedy_submod_k{k_val}']['vote_mean']:.3f} | "
                f"{ms[f'ose_k{k_val}']['pass_mean']:.3f}/{ms[f'ose_k{k_val}']['vote_mean']:.3f} | "
                f"{h3['mo_evoteam']['mean']:.3f}/{h3['dpp']['mean']:.3f}/{h3['greedy_submod']['mean']:.3f}/{h3['ose']['mean']:.3f} |"
            )
        lines.append("")

        if mres.get("per_domain_k4"):
            lines.append(f"### Per-Domain (`{mtag}`, K=4)")
            lines.append("| Domain | `MO-Knee` (P/V) | `MO-Vote` (P/V) | `MO-v1` (P/V) | `DPP` (P/V) | `GDiv` (P/V) | `OSE-K4` (P/V) | HV Full (`MO`/`DPP`/`OSE`) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for dom, dv in mres["per_domain_k4"].items():
                ms = dv["methods"]
                hf = dv["hypervolume_2d_test"]
                lines.append(
                    f"| `{dom}` | {ms['mo_evoteam_k4_knee']['pass_mean']:.3f}/{ms['mo_evoteam_k4_knee']['vote_mean']:.3f} | "
                    f"{ms['mo_evoteam_k4_vote']['pass_mean']:.3f}/{ms['mo_evoteam_k4_vote']['vote_mean']:.3f} | "
                    f"{ms['mo_v1_legacy_k4_knee']['pass_mean']:.3f}/{ms['mo_v1_legacy_k4_knee']['vote_mean']:.3f} | "
                    f"{ms['dpp_k4']['pass_mean']:.3f}/{ms['dpp_k4']['vote_mean']:.3f} | "
                    f"{ms['greedy_submod_k4']['pass_mean']:.3f}/{ms['greedy_submod_k4']['vote_mean']:.3f} | "
                    f"{ms['ose_k4']['pass_mean']:.3f}/{ms['ose_k4']['vote_mean']:.3f} | "
                    f"{hf['mo_evoteam']['mean']:.3f}/{hf['dpp']['mean']:.3f}/{hf['ose']['mean']:.3f} |"
                )
            lines.append("")

    if results.get("subbank_ablation"):
        lines.append("## Sub-Bank Search-Space Ablation (RQ5, K=4)")
        lines.append("| Model | Sub-Bank | `M` | Oracle | `MO-Knee` (P/V) | `SingleHV` | `MO-Vote` (P/V) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for mtag, sb in results["subbank_ablation"].items():
            for sname, sv in sb.items():
                lines.append(f"| `{mtag}` | `{sname}` | {sv['m_policies']} | {sv['oracle_pass']:.3f} | {sv['knee_pass']:.3f}/{sv['knee_vote']:.3f} | {sv['knee_single_hv']:.4f} | {sv['vote_pass']:.3f}/{sv['vote_vote']:.3f} |")
        lines.append("")

    if results.get("cross_model_transfer"):
        lines.append("## Zero-Shot Cross-Model Transfer (K=4)")
        lines.append("| Direction | Spearman ρ (p) | `MO-v2 Knee` (P/V/ZV) | `A-SQD Knee` (P/V/ZV) | `MO-v1` (P/V) | `DPP` (P/V) | `GDiv` (P/V) | `Top-K` (P/V) | `OSE-K4` (P/V) | `OSE-K8` (P/V) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for dkey, dv in results["cross_model_transfer"].items():
            lines.append(
                f"| `{dkey}` | {dv['spearman_rho']:.3f} ({dv['spearman_p']:.3f}) | "
                f"{dv['mo_evoteam_knee']['pass']:.3f}/{dv['mo_evoteam_knee']['vote']:.3f}/{dv['mo_evoteam_knee']['zvote']:.3f} | "
                f"{dv['mo_asqd_knee']['pass']:.3f}/{dv['mo_asqd_knee']['vote']:.3f}/{dv['mo_asqd_knee']['zvote']:.3f} | "
                f"{dv['mo_v1_legacy_knee']['pass']:.3f}/{dv['mo_v1_legacy_knee']['vote']:.3f} | "
                f"{dv['dpp']['pass']:.3f}/{dv['dpp']['vote']:.3f} | "
                f"{dv['greedy_submod']['pass']:.3f}/{dv['greedy_submod']['vote']:.3f} | "
                f"{dv['topk_indiv']['pass']:.3f}/{dv['topk_indiv']['vote']:.3f} | "
                f"{dv['ose_k4']['pass']:.3f}/{dv['ose_k4']['vote']:.3f} | "
                f"{dv['ose_k8']['pass']:.3f}/{dv['ose_k8']['vote']:.3f} |"
            )
        lines.append("")

    if results.get("leave_one_domain_out"):
        lines.append("## Leave-One-Domain-Out Transfer (K=4)")
        lines.append("| Model / Holdout | ρ | `MO-v2 Knee` (P/V) | `A-SQD Knee` (P/V) | `MO-v1` (P/V) | `DPP` (P/V) | `GDiv` (P/V) | `Top-K` (P/V) | `OSE-K4` (P/V) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        fold_rows = []
        for mt, lmap in results["leave_one_domain_out"].items():
            for hk, dv in lmap.items():
                fold_rows.append(dv)
                lines.append(
                    f"| `{mt}/{hk}` | {dv['spearman_rho']:.3f} | "
                    f"{dv['mo_evoteam_knee']['pass']:.3f}/{dv['mo_evoteam_knee']['vote']:.3f} | "
                    f"{dv['mo_asqd_knee']['pass']:.3f}/{dv['mo_asqd_knee']['vote']:.3f} | "
                    f"{dv['mo_v1_legacy_knee']['pass']:.3f}/{dv['mo_v1_legacy_knee']['vote']:.3f} | "
                    f"{dv['dpp']['pass']:.3f}/{dv['dpp']['vote']:.3f} | "
                    f"{dv['greedy_submod']['pass']:.3f}/{dv['greedy_submod']['vote']:.3f} | "
                    f"{dv['topk_indiv']['pass']:.3f}/{dv['topk_indiv']['vote']:.3f} | "
                    f"{dv['ose_k4']['pass']:.3f}/{dv['ose_k4']['vote']:.3f} |"
                )
        if fold_rows:
            def _av(k1: str, k2: str) -> float:
                return float(np.mean([r[k1][k2] for r in fold_rows]))
            lines.append(
                f"| **`AVERAGE ({len(fold_rows)} folds)`** | — | "
                f"**{_av('mo_evoteam_knee','pass'):.3f}/{_av('mo_evoteam_knee','vote'):.3f}** | "
                f"**{_av('mo_asqd_knee','pass'):.3f}/{_av('mo_asqd_knee','vote'):.3f}** | "
                f"{_av('mo_v1_legacy_knee','pass'):.3f}/{_av('mo_v1_legacy_knee','vote'):.3f} | "
                f"{_av('dpp','pass'):.3f}/{_av('dpp','vote'):.3f} | "
                f"{_av('greedy_submod','pass'):.3f}/{_av('greedy_submod','vote'):.3f} | "
                f"{_av('topk_indiv','pass'):.3f}/{_av('topk_indiv','vote'):.3f} | "
                f"{_av('ose_k4','pass'):.3f}/{_av('ose_k4','vote'):.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate MO-EvoTeam v2 across extracted banks")
    ap.add_argument("--banks-dir", default="output/paper_d2/banks")
    ap.add_argument("--out-dir", default="output/paper_d2")
    ap.add_argument("--models", default="llada,dream")
    ap.add_argument("--domains", default="sudoku_hard,countdown3,gsm8k")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--pop-size", type=int, default=48)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    banks_dir = Path(args.banks_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tags = [m.strip() for m in args.models.split(",") if m.strip()]
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]

    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    for mt in model_tags:
        bs = _load_banks(banks_dir, mt, domains)
        if bs:
            loaded[mt] = bs
            for dom, b in bs.items():
                provenance[f"{mt}__{dom}"] = {
                    "n_tasks": int(b.get("n_tasks", 0)),
                    "gen_len": int(b.get("gen_len", 0)),
                    "gen_steps": int(b.get("gen_steps", 0)),
                    "nan_count": int(b.get("nan_count", 0)),
                    "peak_vram_gib": float(b.get("peak_vram_gib", 0.0)),
                    "wall_clock_seconds": float(b.get("wall_clock_seconds", 0.0)),
                }

    results: dict[str, Any] = {
        "version": "mo_evoteam_v2",
        "config": {
            "models": list(loaded.keys()),
            "domains": domains,
            "n_splits": args.n_splits,
            "n_seeds": args.n_seeds,
            "pop_size": args.pop_size,
            "generations": args.generations,
        },
        "extraction_provenance": provenance,
        "in_model": {},
        "subbank_ablation": {},
        "main_effects": {},
        "cross_model_transfer": {},
        "leave_one_domain_out": {},
    }

    combined_by_model: dict[str, dict[str, Any]] = {}
    for mt, bs in loaded.items():
        dom_list = [d for d in domains if d in bs]
        comb = _concat_banks(bs, dom_list)
        combined_by_model[mt] = comb
        m_out: dict[str, Any] = {"domains_loaded": dom_list, "per_domain_k4": {}}
        for k in (2, 4, 8):
            ts = time.perf_counter()
            m_out[f"combined_k{k}"] = _evaluate_in_model(
                comb, k=k, n_splits=args.n_splits, n_seeds=args.n_seeds,
                pop_size=args.pop_size, generations=args.generations,
                include_full_ablations=(k == 4), workers=args.workers,
            )
            print(f"[EVAL] {mt} combined_k{k} done ({time.perf_counter() - ts:.1f}s)", flush=True)
        for dom in dom_list:
            ts = time.perf_counter()
            sub = _concat_banks(bs, [dom])
            m_out["per_domain_k4"][dom] = _evaluate_in_model(
                sub, k=4, n_splits=args.n_splits, n_seeds=args.n_seeds,
                pop_size=args.pop_size, generations=args.generations,
                include_full_ablations=False, workers=args.workers,
            )
            results["main_effects"][f"{mt}__{dom}"] = _main_effects(bs[dom])
            print(f"[EVAL] {mt} per_domain_k4/{dom} done ({time.perf_counter() - ts:.1f}s)", flush=True)
        results["in_model"][mt] = m_out
        ts = time.perf_counter()
        results["subbank_ablation"][mt] = _evaluate_subbank_ablation(
            comb, k=4, n_splits=args.n_splits, n_seeds=min(5, args.n_seeds),
            pop_size=args.pop_size, generations=args.generations, workers=args.workers,
        )
        print(f"[EVAL] {mt} subbank_ablation done ({time.perf_counter() - ts:.1f}s)", flush=True)

        if len(dom_list) >= 2:
            ts = time.perf_counter()
            lodo: dict[str, Any] = {}
            for held in dom_list:
                tr_doms = [d for d in dom_list if d != held]
                lodo[f"holdout_{held}"] = _cross_model_transfer(
                    _concat_banks(bs, tr_doms), _concat_banks(bs, [held]),
                    k=4, n_seeds=min(5, args.n_seeds), pop_size=args.pop_size, generations=args.generations,
                )
            results["leave_one_domain_out"][mt] = lodo
            print(f"[EVAL] {mt} leave_one_domain_out done ({time.perf_counter() - ts:.1f}s)", flush=True)

    m_keys = list(combined_by_model.keys())
    if len(m_keys) >= 2:
        ts = time.perf_counter()
        m0, m1 = m_keys[0], m_keys[1]
        shared = [d for d in domains if d in loaded[m0] and d in loaded[m1]]
        if shared:
            c0 = _concat_banks(loaded[m0], shared)
            c1 = _concat_banks(loaded[m1], shared)
            n_tr_seeds = min(5, args.n_seeds)
            results["cross_model_transfer"][f"{m0}_to_{m1}_combined"] = _cross_model_transfer(c0, c1, k=4, n_seeds=n_tr_seeds, pop_size=args.pop_size, generations=args.generations)
            results["cross_model_transfer"][f"{m1}_to_{m0}_combined"] = _cross_model_transfer(c1, c0, k=4, n_seeds=n_tr_seeds, pop_size=args.pop_size, generations=args.generations)
            for dom in shared:
                results["cross_model_transfer"][f"{m0}_to_{m1}_{dom}"] = _cross_model_transfer(_concat_banks(loaded[m0], [dom]), _concat_banks(loaded[m1], [dom]), k=4, n_seeds=n_tr_seeds, pop_size=args.pop_size, generations=args.generations)
                results["cross_model_transfer"][f"{m1}_to_{m0}_{dom}"] = _cross_model_transfer(_concat_banks(loaded[m1], [dom]), _concat_banks(loaded[m0], [dom]), k=4, n_seeds=n_tr_seeds, pop_size=args.pop_size, generations=args.generations)
        print(f"[EVAL] cross_model_transfer done ({time.perf_counter() - ts:.1f}s)", flush=True)

    results["wall_clock_seconds"] = round(time.perf_counter() - t0, 3)
    res_path = out_dir / "full_results.json"
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_dir / "PAPER_TABLES_SUMMARY.md"
    md_path.write_text(_render_markdown(results), encoding="utf-8")
    print(f"Wrote {res_path} and {md_path} in {results['wall_clock_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
