"""GECCO 2027 v3 Unified Evaluation & Statistical Audit (5-Fold Unique CV, Nadeau-Bengio, Exact-PF, M=48, Confirmatory, INT8)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, spearmanr, t as student_t

from pilots.common.stats import (
    holm_bonferroni,
    hypervolume_2d,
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
    run_exact_pareto_enum,
    run_mo_evoteam_nsga2,
    run_random_pareto_search,
    run_scalarized_so_sweep,
    select_alpha_wrong_inner_cv,
    vectorized_team_metrics,
    zscore_conf_matrix,
)


def _hv2(pts: Sequence[tuple[float, float]]) -> float:
    if not pts:
        return 0.0
    arr = np.array([[-p, -v] for p, v in pts], dtype=np.float64)
    return float(hypervolume_2d(arr, ref_point=(0.0, 0.0)))


def piecewise_linear_ecm(target: float, ose_curve: dict[str, dict[str, float]], metric_key: str, base_k: int) -> float | str:
    """Exact piecewise-linear Effective Compute Multiplier vs OSE scaling curve (never rounds up)."""
    pts = sorted((int(ko), float(ose_curve[ko][metric_key])) for ko in ose_curve)
    if not pts:
        return "N/A"
    if target <= pts[0][1]:
        return round(pts[0][0] / float(base_k), 2)
    for (k0, v0), (k1, v1) in zip(pts[:-1], pts[1:]):
        if v0 <= target <= v1:
            if abs(v1 - v0) <= 1e-12:
                return round(k0 / float(base_k), 2)
            k_eq = k0 + (target - v0) * (k1 - k0) / (v1 - v0)
            return round(k_eq / float(base_k), 2)
    return f">{pts[-1][0] / float(base_k):.2f}x"


def nadeau_bengio_ttest(a: Sequence[float], b: Sequence[float], n_train: int, n_test: int) -> dict[str, float]:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for overlapping CV/split resamples."""
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    j = da.size
    mean_d = float(da.mean())
    if j < 2:
        return {"mean_diff": round(mean_d, 5), "t_stat": 0.0, "p_value": 1.0}
    s2 = float(np.var(da, ddof=1))
    var_corr = (1.0 / float(j) + float(n_test) / max(1.0, float(n_train))) * s2
    if var_corr <= 1e-18:
        return {"mean_diff": round(mean_d, 5), "t_stat": 0.0, "p_value": 1.0 if abs(mean_d) <= 1e-12 else 0.0}
    t_stat = mean_d / float(np.sqrt(var_corr))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=j - 1))
    return {"mean_diff": round(mean_d, 5), "t_stat": round(t_stat, 4), "p_value": round(p_val, 5)}


def _mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
    b_cnt = int(sum(1 for x, y in zip(a, b) if int(x) == 1 and int(y) == 0))
    c_cnt = int(sum(1 for x, y in zip(a, b) if int(x) == 0 and int(y) == 1))
    n_disc = b_cnt + c_cnt
    p = float(binomtest(min(b_cnt, c_cnt), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"wins_a": b_cnt, "wins_b": c_cnt, "p_value": round(p, 5)}


def _task_vectors(team: tuple[int, ...], corr: np.ndarray, aid: np.ndarray, conf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = int(corr.shape[0])
    if n == 0 or not team:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    idx = list(team)
    k = len(idx)
    sc = corr[:, idx] > 0
    sa = aid[:, idx]
    scf = np.ones((n, k), dtype=np.float64) if conf is None else np.asarray(conf[:, idx], dtype=np.float64)
    pvec = np.any(sc, axis=1).astype(np.int32)
    valid = sa >= 0
    eq = (sa[:, :, None] == sa[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    tri = np.tril(np.ones((k, k), dtype=bool), k=-1)
    is_rep = valid & (~np.any(eq & tri[None, :, :], axis=2))
    cnt = np.where(is_rep, eq.sum(axis=2), 0)
    mx = cnt.max(axis=1)
    has_any = mx > 0
    tied = is_rep & (cnt == mx[:, None]) & has_any[:, None]
    ok = np.any(eq & sc[:, None, :], axis=2)
    csum = (eq * scf[:, None, :]).sum(axis=2)
    win = np.argmax(np.where(tied, csum - np.arange(k, dtype=np.float64)[None, :] * 1e-12, -1e18), axis=1)
    vvec = (ok[np.arange(n), win] & has_any).astype(np.int32)
    return pvec, vvec


def _stratified_kfolds(task_domains: np.ndarray, n_folds: int = 5, seed: int = 0) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for dom in sorted(set(task_domains.tolist())):
        idxs = rng.permutation(np.flatnonzero(task_domains == dom)).tolist()
        for pos, idx in enumerate(idxs):
            folds[pos % n_folds].append(int(idx))
    all_set = set(range(len(task_domains)))
    return [(sorted(all_set - set(te)), sorted(te)) for te in folds]


def _stratified_split(task_domains: np.ndarray, split_seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(split_seed)
    tr_idx, te_idx = [], []
    for dom in sorted(set(task_domains.tolist())):
        idxs = rng.permutation(np.flatnonzero(task_domains == dom)).tolist()
        h = max(1, len(idxs) // 2)
        tr_idx.extend(idxs[:h])
        te_idx.extend(idxs[h:] if len(idxs) > 1 else idxs[:1])
    return tr_idx, te_idx


def _load_banks_by_suffix(banks_dir: Path, model_tag: str, domains: Sequence[str], suffix: str = "") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for dom in domains:
        p = banks_dir / f"bank_{model_tag}_{dom}{suffix}.json"
        if p.exists():
            out[dom] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _concat_banks(banks: dict[str, dict[str, Any]], domains: Sequence[str]) -> dict[str, Any]:
    corr_p, ose_cp, conf_p, ose_cfp = [], [], [], []
    ans_all: list[list[str]] = []
    ose_ans_all: list[list[str]] = []
    task_doms: list[str] = []
    task_ids: list[str] = []
    extra_keys: set[str] | None = None
    policies = None
    for dom in domains:
        b = banks[dom]
        policies = b["policies"]
        corr_p.append(np.asarray(b["corr_mat"], dtype=np.int32))
        conf_p.append(np.asarray(b["conf_mat"], dtype=np.float32))
        ose_cp.append(np.asarray(b["ose_corr_mat"], dtype=np.int32))
        ose_cfp.append(np.asarray(b["ose_conf_mat"], dtype=np.float32))
        ans_all.extend(b["ans_mat"])
        ose_ans_all.extend(b["ose_ans_mat"])
        task_doms.extend([dom] * int(b["n_tasks"]))
        task_ids.extend(b["task_ids"])
        ek = set((b.get("extra_baselines") or {}).keys())
        extra_keys = ek if extra_keys is None else (extra_keys & ek)

    extras: dict[str, dict[str, Any]] = {}
    for ek in sorted(extra_keys or ()):
        ec, ecf, ea, nfes = [], [], [], []
        for dom in domains:
            eb = banks[dom]["extra_baselines"][ek]
            ec.append(np.asarray(eb["corr_mat"], dtype=np.int32))
            ecf.append(np.asarray(eb["conf_mat"], dtype=np.float32))
            ea.extend(eb["ans_mat"])
            nfes.append(float(eb.get("mean_nfe", banks[dom].get("gen_steps", 20))))
        extras[ek] = {
            "corr_mat": np.vstack(ec),
            "conf_mat": np.vstack(ecf),
            "ans_mat": ea,
            "ans_id_mat": encode_answer_matrix(ea),
            "mean_nfe": round(float(np.mean(nfes)), 3),
        }

    return {
        "policies": policies,
        "task_domains": np.asarray(task_doms),
        "task_ids": task_ids,
        "corr_mat": np.vstack(corr_p),
        "ans_mat": ans_all,
        "ans_id_mat": encode_answer_matrix(ans_all),
        "conf_mat": np.vstack(conf_p),
        "ose_corr_mat": np.vstack(ose_cp),
        "ose_ans_mat": ose_ans_all,
        "ose_ans_id_mat": encode_answer_matrix(ose_ans_all),
        "ose_conf_mat": np.vstack(ose_cfp),
        "extra_baselines": extras,
    }


def _slice_ans(ans_mat: Sequence[Sequence[str]], idxs: Sequence[int]) -> list[list[str]]:
    return [list(ans_mat[int(i)]) for i in idxs]


def _run_so_evoteam(
    tr_corr: np.ndarray,
    tr_aid: np.ndarray,
    k: int,
    pop_size: int = 48,
    generations: int = 60,
    seed: int = 0,
    tr_conf: np.ndarray | None = None,
) -> tuple[int, ...]:
    """Documented SO-EvoTeam baseline: f = 0.50 * SoftPass@K + 0.50 * SmoothVote@K."""
    rng = np.random.default_rng(seed)
    m = int(tr_corr.shape[1])
    k_eff = min(k, m)
    delta = 1.0 / float(max(2, k_eff))
    memo: dict[tuple[int, ...], float] = {}

    def _fit(t: tuple[int, ...]) -> float:
        v = memo.get(t)
        if v is None:
            vm = vectorized_team_metrics(t, tr_corr, tr_aid, tr_conf, delta=delta)
            v = 0.50 * vm["soft_pass_at_k"] + 0.50 * vm["smooth_vote_at_k"]
            memo[t] = v
        return v

    pop_set: set[tuple[int, ...]] = set()
    att = 0
    while len(pop_set) < pop_size and att < pop_size * 10:
        pop_set.add(tuple(sorted(int(x) for x in rng.choice(m, size=k_eff, replace=False))))
        att += 1
    pop = list(pop_set)
    fits = [_fit(t) for t in pop]
    for _ in range(generations):
        children, seen = [], set(pop)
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
                tl = list(ch)
                avail = [j for j in range(m) if j not in tl]
                if avail:
                    tl[int(rng.integers(0, k_eff))] = int(avail[int(rng.integers(0, len(avail)))])
                    ch = tuple(sorted(tl))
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


def _pick_ose_tuned_key(data: dict[str, Any], tr_idx: Sequence[int], k: int = 4) -> str:
    """Select best OSE temperature in {0.10, 0.20, 0.35, 0.50} strictly on train."""
    cands: list[tuple[float, str]] = []
    # Default 0.35 pool
    oc = data["ose_corr_mat"][tr_idx]
    oa = data["ose_ans_id_mat"][tr_idx]
    ocf = data["ose_conf_mat"][tr_idx]
    m_o = oc.shape[1]
    scores_35 = []
    for sd in range(min(4, max(1, m_o))):
        tm = random_k_team(m_o, min(k, m_o), seed=sd)
        vm = vectorized_team_metrics(tm, oc, oa, ocf)
        scores_35.append(vm["pass_at_k"] * vm["vote_at_k"])
    cands.append((float(np.mean(scores_35)), "ose_t35"))
    for key in ("ose_t10", "ose_t20", "ose_t50"):
        eb = data["extra_baselines"].get(key)
        if eb is None:
            continue
        tm = tuple(range(min(k, eb["corr_mat"].shape[1])))
        vm = vectorized_team_metrics(tm, eb["corr_mat"][tr_idx], eb["ans_id_mat"][tr_idx], eb["conf_mat"][tr_idx])
        cands.append((vm["pass_at_k"] * vm["vote_at_k"], key))
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def _eval_extra_key(data: dict[str, Any], key: str, te_idx: Sequence[int], k: int = 4, ref_idx: Sequence[int] | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (pass_vec, vote_vec, zvote_mean) for OSE temperature / ReMDM / EB-Sampler."""
    if key == "ose_t35":
        c = data["ose_corr_mat"]
        a = data["ose_ans_id_mat"]
        cf = data["ose_conf_mat"]
        tm = random_k_team(c.shape[1], min(k, c.shape[1]), seed=seed)
    else:
        eb = data["extra_baselines"][key]
        c = eb["corr_mat"]
        a = eb["ans_id_mat"]
        cf = eb["conf_mat"]
        tm = tuple(range(min(k, c.shape[1])))
    pv, vv = _task_vectors(tm, c[te_idx], a[te_idx], cf[te_idx])
    cf_z = zscore_conf_matrix(cf[te_idx], ref_conf_mat=cf[ref_idx] if ref_idx is not None else cf[te_idx])
    zv = vectorized_team_metrics(tm, c[te_idx], a[te_idx], cf_z)["vote_at_k"]
    return pv, vv, float(zv)


def _eval_5fold_worker(payload: dict[str, Any]) -> dict[str, Any]:
    fi = int(payload["fi"])
    tr_idx, te_idx = payload["tr_idx"], payload["te_idx"]
    data = payload["data"]
    k = int(payload["k"])
    pop_size = int(payload["pop_size"])
    generations = int(payload["generations"])
    n_seeds = int(payload["n_seeds"])
    run_exact = bool(payload["run_exact"])
    run_memetic_abl = bool(payload["run_memetic_abl"])
    run_unified_cv = bool(payload["run_unified_cv"])

    pols = data["policies"]
    tr_c, te_c = data["corr_mat"][tr_idx], data["corr_mat"][te_idx]
    tr_a = _slice_ans(data["ans_mat"], tr_idx)
    tr_aid, te_aid = data["ans_id_mat"][tr_idx], data["ans_id_mat"][te_idx]
    tr_cf, te_cf = data["conf_mat"][tr_idx], data["conf_mat"][te_idx]
    te_cf_z = zscore_conf_matrix(te_cf, ref_conf_mat=tr_cf)

    def_idx = next(
        (p["policy_idx"] for p in pols if p.get("prior_name") == "uniform" and p.get("score_mode") == "confidence" and float(p.get("order_temp", 1.0)) == 0.0),
        0,
    )

    pvecs: dict[str, np.ndarray] = {}
    vvecs: dict[str, np.ndarray] = {}
    fold_p: dict[str, float] = {}
    fold_v: dict[str, float] = {}
    fold_zv: dict[str, float] = {}
    fold_hv3: dict[str, float] = {}
    fold_hvf: dict[str, float] = {}
    fold_pf_sz: dict[str, float] = {}
    fold_tie: dict[str, float] = {}

    def _rec(name: str, team: tuple[int, ...]) -> None:
        pv, vv = _task_vectors(team, te_c, te_aid, te_cf)
        vm = vectorized_team_metrics(team, te_c, te_aid, te_cf)
        vz = vectorized_team_metrics(team, te_c, te_aid, te_cf_z)["vote_at_k"]
        pvecs[name] = pv
        vvecs[name] = vv
        fold_p[name] = vm["pass_at_k"]
        fold_v[name] = vm["vote_at_k"]
        fold_zv[name] = vz
        fold_hv3[name] = vm["pass_at_k"] * vm["vote_at_k"]
        fold_hvf[name] = vm["pass_at_k"] * vm["vote_at_k"]
        fold_pf_sz[name] = 1.0
        fold_tie[name] = vm["tie_rate"]

    _rec("greedy_default_k1", (def_idx,))
    _rec(f"topk_indiv_k{k}", best_k_indiv_team(tr_c, k))
    _rec(f"greedy_submod_k{k}", greedy_diversity_team(tr_c, k))
    _rec(f"dpp_k{k}", dpp_k_team(tr_c, k))
    _rec(f"antithetic_k{k}", antithetic_factorial_team(pols, k))

    # OSE default (0.35), Random-Bank, and tuned/extra dLLM baselines
    tm_ose = random_k_team(data["ose_corr_mat"].shape[1], min(k, data["ose_corr_mat"].shape[1]), seed=fi)
    pv_o, vv_o = _task_vectors(tm_ose, data["ose_corr_mat"][te_idx], data["ose_ans_id_mat"][te_idx], data["ose_conf_mat"][te_idx])
    oz = zscore_conf_matrix(data["ose_conf_mat"][te_idx], ref_conf_mat=data["ose_conf_mat"][tr_idx])
    vm_o = vectorized_team_metrics(tm_ose, data["ose_corr_mat"][te_idx], data["ose_ans_id_mat"][te_idx], data["ose_conf_mat"][te_idx])
    pvecs[f"ose_k{k}"] = pv_o; vvecs[f"ose_k{k}"] = vv_o
    fold_p[f"ose_k{k}"] = vm_o["pass_at_k"]; fold_v[f"ose_k{k}"] = vm_o["vote_at_k"]
    fold_zv[f"ose_k{k}"] = vectorized_team_metrics(tm_ose, data["ose_corr_mat"][te_idx], data["ose_ans_id_mat"][te_idx], oz)["vote_at_k"]
    fold_hv3[f"ose_k{k}"] = vm_o["pass_at_k"] * vm_o["vote_at_k"]
    fold_hvf[f"ose_k{k}"] = vm_o["pass_at_k"] * vm_o["vote_at_k"]
    fold_pf_sz[f"ose_k{k}"] = 1.0; fold_tie[f"ose_k{k}"] = vm_o["tie_rate"]

    if data.get("extra_baselines") and k == 4:
        best_ok = _pick_ose_tuned_key(data, tr_idx, k=k)
        pv_ot, vv_ot, zv_ot = _eval_extra_key(data, best_ok, te_idx, k=k, ref_idx=tr_idx, seed=fi)
        pvecs[f"ose_tuned_k{k}"] = pv_ot; vvecs[f"ose_tuned_k{k}"] = vv_ot
        fold_p[f"ose_tuned_k{k}"] = float(pv_ot.mean()); fold_v[f"ose_tuned_k{k}"] = float(vv_ot.mean())
        fold_zv[f"ose_tuned_k{k}"] = zv_ot
        fold_hv3[f"ose_tuned_k{k}"] = float(pv_ot.mean() * vv_ot.mean())
        fold_hvf[f"ose_tuned_k{k}"] = fold_hv3[f"ose_tuned_k{k}"]
        fold_pf_sz[f"ose_tuned_k{k}"] = 1.0; fold_tie[f"ose_tuned_k{k}"] = 0.0
        for ek in ("remdm_k4", "eb_sampler_k4", "ose_t10", "ose_t20", "ose_t50"):
            if ek in data["extra_baselines"]:
                pve, vve, zve = _eval_extra_key(data, ek, te_idx, k=k, ref_idx=tr_idx, seed=fi)
                pvecs[ek] = pve; vvecs[ek] = vve
                fold_p[ek] = float(pve.mean()); fold_v[ek] = float(vve.mean()); fold_zv[ek] = zve
                fold_hv3[ek] = float(pve.mean() * vve.mean()); fold_hvf[ek] = fold_hv3[ek]
                fold_pf_sz[ek] = 1.0; fold_tie[ek] = 0.0

    # Seed-averaged stochastic optimizers
    _rec(f"random_bank_k{k}", random_k_team(tr_c.shape[1], k, seed=fi))

    # Optional Exact-PF (exhaustive enumeration when C(M, K) <= 25,000)
    if run_exact:
        ex = run_exact_pareto_enum(tr_c, tr_aid, k=k, f3_mode="sqd", train_conf_mat=tr_cf, penalize_invalid=False)
        for tag, tk in (("knee", "knee_team"), ("cov", "cov_team"), ("vote", "vote_team")):
            _rec(f"exact_pf_k{k}_{tag}", tuple(ex[tk]))
        ex_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in ex["pareto_teams"]]
        ex_3 = [vectorized_team_metrics(tuple(ex[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
        fold_hv3[f"exact_pf_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in ex_3])
        fold_hvf[f"exact_pf_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in ex_f])
        fold_pf_sz[f"exact_pf_k{k}_knee"] = float(len(ex["pareto_teams"]))

    # Main MO-EvoTeam (unified SQD + valid-aware quality, no redundant memetic by default)
    mo_evals = []
    hv3_buf, hvf_buf, pf_buf = [], [], []
    kp_buf, kv_buf, kzv_buf, kt_buf = [], [], [], []
    vp_buf, vv_buf, vzv_buf, vt_buf = [], [], [], []
    cp_buf, cv_buf, czv_buf, ct_buf = [], [], [], []
    traces_mo = []
    for sd in range(n_seeds):
        mo = run_mo_evoteam_nsga2(
            tr_c, tr_a, pols, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd",
            use_memetic=False, knee_3d=True, penalize_invalid=False,
            train_conf_mat=tr_cf, train_ans_id_mat=tr_aid, seed=fi * 100 + sd,
            record_trace=(sd == 0),
        )
        mo_evals.append(int(mo["n_evals"]))
        if sd == 0:
            traces_mo = mo["hv_trace"]
            pvk, vvk = _task_vectors(tuple(mo["knee_team"]), te_c, te_aid, te_cf)
            pvecs[f"mo_evoteam_k{k}_knee"] = pvk; vvecs[f"mo_evoteam_k{k}_knee"] = vvk
            pvv, vvv = _task_vectors(tuple(mo["vote_team"]), te_c, te_aid, te_cf)
            pvecs[f"mo_evoteam_k{k}_vote"] = pvv; vvecs[f"mo_evoteam_k{k}_vote"] = vvv
        mk = vectorized_team_metrics(tuple(mo["knee_team"]), te_c, te_aid, te_cf)
        mkz = vectorized_team_metrics(tuple(mo["knee_team"]), te_c, te_aid, te_cf_z)["vote_at_k"]
        mc = vectorized_team_metrics(tuple(mo["cov_team"]), te_c, te_aid, te_cf)
        mcz = vectorized_team_metrics(tuple(mo["cov_team"]), te_c, te_aid, te_cf_z)["vote_at_k"]
        mv = vectorized_team_metrics(tuple(mo["vote_team"]), te_c, te_aid, te_cf)
        mvz = vectorized_team_metrics(tuple(mo["vote_team"]), te_c, te_aid, te_cf_z)["vote_at_k"]
        kp_buf.append(mk["pass_at_k"]); kv_buf.append(mk["vote_at_k"]); kzv_buf.append(mkz); kt_buf.append(mk["tie_rate"])
        cp_buf.append(mc["pass_at_k"]); cv_buf.append(mc["vote_at_k"]); czv_buf.append(mcz); ct_buf.append(mc["tie_rate"])
        vp_buf.append(mv["pass_at_k"]); vv_buf.append(mv["vote_at_k"]); vzv_buf.append(mvz); vt_buf.append(mv["tie_rate"])
        mf = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in mo["pareto_teams"]]
        hv3_buf.append(_hv2([(mk["pass_at_k"], mk["vote_at_k"]), (mc["pass_at_k"], mc["vote_at_k"]), (mv["pass_at_k"], mv["vote_at_k"])]))
        hvf_buf.append(_hv2([(x["pass_at_k"], x["vote_at_k"]) for x in mf]))
        pf_buf.append(len(mo["pareto_teams"]))

    fold_p[f"mo_evoteam_k{k}_knee"] = float(np.mean(kp_buf)); fold_v[f"mo_evoteam_k{k}_knee"] = float(np.mean(kv_buf))
    fold_zv[f"mo_evoteam_k{k}_knee"] = float(np.mean(kzv_buf)); fold_tie[f"mo_evoteam_k{k}_knee"] = float(np.mean(kt_buf))
    fold_hv3[f"mo_evoteam_k{k}_knee"] = float(np.mean(hv3_buf)); fold_hvf[f"mo_evoteam_k{k}_knee"] = float(np.mean(hvf_buf))
    fold_pf_sz[f"mo_evoteam_k{k}_knee"] = float(np.mean(pf_buf))
    fold_p[f"mo_evoteam_k{k}_cov"] = float(np.mean(cp_buf)); fold_v[f"mo_evoteam_k{k}_cov"] = float(np.mean(cv_buf))
    fold_zv[f"mo_evoteam_k{k}_cov"] = float(np.mean(czv_buf)); fold_tie[f"mo_evoteam_k{k}_cov"] = float(np.mean(ct_buf))
    fold_hv3[f"mo_evoteam_k{k}_cov"] = float(np.mean(cp_buf) * np.mean(cv_buf))
    fold_hvf[f"mo_evoteam_k{k}_cov"] = fold_hv3[f"mo_evoteam_k{k}_cov"]
    fold_pf_sz[f"mo_evoteam_k{k}_cov"] = 1.0
    fold_p[f"mo_evoteam_k{k}_vote"] = float(np.mean(vp_buf)); fold_v[f"mo_evoteam_k{k}_vote"] = float(np.mean(vv_buf))
    fold_zv[f"mo_evoteam_k{k}_vote"] = float(np.mean(vzv_buf)); fold_tie[f"mo_evoteam_k{k}_vote"] = float(np.mean(vt_buf))
    fold_hv3[f"mo_evoteam_k{k}_vote"] = float(np.mean(vp_buf) * np.mean(vv_buf))
    fold_hvf[f"mo_evoteam_k{k}_vote"] = fold_hv3[f"mo_evoteam_k{k}_vote"]
    fold_pf_sz[f"mo_evoteam_k{k}_vote"] = 1.0

    # Fair matched-budget Random-Pareto with TRUE 3-point HV3 != HV Full!
    rp = run_random_pareto_search(tr_c, tr_aid, k=k, n_evals=max(300, int(np.mean(mo_evals))), seed=fi * 100, train_conf_mat=tr_cf, record_trace=True)
    _rec(f"random_pareto_k{k}_knee", tuple(rp["knee_team"]))
    rp_3 = [vectorized_team_metrics(tuple(rp[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
    rp_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in rp["pareto_teams"]]
    fold_hv3[f"random_pareto_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in rp_3])
    fold_hvf[f"random_pareto_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in rp_f])
    fold_pf_sz[f"random_pareto_k{k}_knee"] = float(len(rp["pareto_teams"]))

    # Fair Scalarized-SO-Sweep with TRUE 3-point HV3 != HV Full!
    sw = run_scalarized_so_sweep(tr_c, tr_aid, k=k, pop_size=max(24, pop_size // 2), generations=max(30, generations // 2), seed=fi * 100, train_conf_mat=tr_cf)
    _rec(f"scalarized_sweep_k{k}_knee", tuple(sw["knee_team"]))
    sw_3 = [vectorized_team_metrics(tuple(sw[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
    sw_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in sw["pareto_teams"]]
    fold_hv3[f"scalarized_sweep_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in sw_3])
    fold_hvf[f"scalarized_sweep_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in sw_f])
    fold_pf_sz[f"scalarized_sweep_k{k}_knee"] = float(len(sw["pareto_teams"]))

    # SO-EvoTeam, Legacy v1, w/o f3, optional Memetic & inner-CV unified A-SQD
    t_so = _run_so_evoteam(tr_c, tr_aid, k=k, pop_size=pop_size, generations=generations, seed=fi * 100, tr_conf=tr_cf)
    _rec(f"so_evoteam_k{k}", t_so)

    v1 = run_mo_evoteam_nsga2(tr_c, tr_a, pols, k=k, pop_size=pop_size, generations=generations, use_f3=True, use_soft_pass=False, use_smooth_vote=False, f3_mode="legacy", use_memetic=False, knee_3d=False, train_conf_mat=tr_cf, train_ans_id_mat=tr_aid, seed=fi * 100)
    _rec(f"mo_v1_legacy_k{k}_knee", tuple(v1["knee_team"]))
    v1_3 = [vectorized_team_metrics(tuple(v1[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
    v1_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in v1["pareto_teams"]]
    fold_hv3[f"mo_v1_legacy_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in v1_3])
    fold_hvf[f"mo_v1_legacy_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in v1_f])
    fold_pf_sz[f"mo_v1_legacy_k{k}_knee"] = float(len(v1["pareto_teams"]))

    nf = run_mo_evoteam_nsga2(tr_c, tr_a, pols, k=k, pop_size=pop_size, generations=generations, use_f3=False, use_soft_pass=True, use_smooth_vote=True, use_memetic=False, knee_3d=False, train_conf_mat=tr_cf, train_ans_id_mat=tr_aid, seed=fi * 100)
    _rec(f"mo_wo_f3_k{k}_knee", tuple(nf["knee_team"]))
    nf_3 = [vectorized_team_metrics(tuple(nf[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
    nf_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in nf["pareto_teams"]]
    fold_hv3[f"mo_wo_f3_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in nf_3])
    fold_hvf[f"mo_wo_f3_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in nf_f])
    fold_pf_sz[f"mo_wo_f3_k{k}_knee"] = float(len(nf["pareto_teams"]))

    if run_memetic_abl:
        mm = run_mo_evoteam_nsga2(tr_c, tr_a, pols, k=k, pop_size=pop_size, generations=generations, use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd", use_memetic=True, knee_3d=True, penalize_invalid=False, train_conf_mat=tr_cf, train_ans_id_mat=tr_aid, seed=fi * 100)
        _rec(f"mo_memetic_k{k}_knee", tuple(mm["knee_team"]))
        mm_3 = [vectorized_team_metrics(tuple(mm[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
        mm_f = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in mm["pareto_teams"]]
        fold_hv3[f"mo_memetic_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in mm_3])
        fold_hvf[f"mo_memetic_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in mm_f])
        fold_pf_sz[f"mo_memetic_k{k}_knee"] = float(len(mm["pareto_teams"]))

    alpha_chosen = 0.0
    if run_unified_cv:
        alpha_chosen = select_alpha_wrong_inner_cv(
            tr_c, tr_a, tr_aid, pols, k=k, candidates=(0.0, 0.15, 0.35),
            n_inner_folds=3, pop_size=max(24, pop_size // 2), generations=max(25, generations // 2),
            seed=fi * 100, train_conf_mat=tr_cf, penalize_invalid=False,
        )
        asq = run_mo_evoteam_nsga2(
            tr_c, tr_a, pols, k=k, pop_size=pop_size, generations=generations,
            use_f3=True, use_soft_pass=True, use_smooth_vote=True,
            f3_mode=("asqd" if alpha_chosen > 0.0 else "sqd"), alpha_wrong=alpha_chosen,
            use_memetic=False, knee_3d=True, penalize_invalid=False,
            train_conf_mat=tr_cf, train_ans_id_mat=tr_aid, seed=fi * 100,
        )
        _rec(f"mo_unified_cv_k{k}_knee", tuple(asq["knee_team"]))
        a3 = [vectorized_team_metrics(tuple(asq[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
        af = [vectorized_team_metrics(tuple(t), te_c, te_aid, te_cf) for t in asq["pareto_teams"]]
        fold_hv3[f"mo_unified_cv_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in a3])
        fold_hvf[f"mo_unified_cv_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in af])
        fold_pf_sz[f"mo_unified_cv_k{k}_knee"] = float(len(asq["pareto_teams"]))

    return {
        "fi": fi,
        "te_idx": te_idx,
        "pvecs": pvecs,
        "vvecs": vvecs,
        "fold_p": fold_p,
        "fold_v": fold_v,
        "fold_zv": fold_zv,
        "fold_hv3": fold_hv3,
        "fold_hvf": fold_hvf,
        "fold_pf_sz": fold_pf_sz,
        "fold_tie": fold_tie,
        "mo_evals": float(np.mean(mo_evals)),
        "rp_evals": float(rp["n_evals"]),
        "sw_evals": float(sw["n_evals"]),
        "alpha_chosen": alpha_chosen,
        "trace_mo": traces_mo,
        "trace_rp": rp["hv_trace"],
    }


def evaluate_5fold_cv(
    data: dict[str, Any],
    k: int = 4,
    n_folds: int = 5,
    n_seeds: int = 5,
    pop_size: int = 48,
    generations: int = 60,
    run_exact: bool = False,
    run_memetic_abl: bool = False,
    run_unified_cv: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Primary statistically valid evaluation: non-overlapping stratified 5-fold CV (N=150 unique)."""
    n_tasks = int(data["corr_mat"].shape[0])
    folds = _stratified_kfolds(data["task_domains"], n_folds=n_folds, seed=0)
    payloads = [
        {
            "fi": fi, "tr_idx": tr, "te_idx": te, "data": data, "k": k,
            "pop_size": pop_size, "generations": generations, "n_seeds": n_seeds,
            "run_exact": run_exact, "run_memetic_abl": run_memetic_abl, "run_unified_cv": run_unified_cv,
        }
        for fi, (tr, te) in enumerate(folds)
    ]
    if workers > 1 and n_folds > 1:
        with ProcessPoolExecutor(max_workers=min(workers, n_folds)) as pool:
            rows = list(pool.map(_eval_5fold_worker, payloads))
    else:
        rows = [_eval_5fold_worker(p) for p in payloads]
    rows.sort(key=lambda r: r["fi"])

    methods = sorted(rows[0]["fold_p"].keys())
    oof_p: dict[str, np.ndarray] = {m: np.zeros(n_tasks, dtype=np.int32) for m in rows[0]["pvecs"]}
    oof_v: dict[str, np.ndarray] = {m: np.zeros(n_tasks, dtype=np.int32) for m in rows[0]["vvecs"]}
    for r in rows:
        te = r["te_idx"]
        for m in oof_p:
            oof_p[m][te] = r["pvecs"][m]
            oof_v[m][te] = r["vvecs"][m]

    # OSE scaling curve on full unique tasks
    ose_curve: dict[str, dict[str, float]] = {}
    n_ose = int(data["ose_corr_mat"].shape[1])
    for ko in (2, 4, 8, 12):
        if ko > n_ose:
            continue
        ps, vs = [], []
        for sd in range(5):
            tm = random_k_team(n_ose, ko, seed=sd)
            vm = vectorized_team_metrics(tm, data["ose_corr_mat"], data["ose_ans_id_mat"], data["ose_conf_mat"])
            ps.append(vm["pass_at_k"]); vs.append(vm["vote_at_k"])
        ose_curve[str(ko)] = {"pass_at_k": round(float(np.mean(ps)), 4), "vote_at_k": round(float(np.mean(vs)), 4)}

    summary: dict[str, Any] = {}
    for m in methods:
        pm = float(np.mean([r["fold_p"][m] for r in rows]))
        vm = float(np.mean([r["fold_v"][m] for r in rows]))
        zm = float(np.mean([r["fold_zv"][m] for r in rows]))
        hv3 = float(np.mean([r["fold_hv3"][m] for r in rows]))
        hvf = float(np.mean([r["fold_hvf"][m] for r in rows]))
        pfs = float(np.mean([r["fold_pf_sz"][m] for r in rows]))
        tie = float(np.mean([r["fold_tie"][m] for r in rows]))
        entry: dict[str, Any] = {
            "pass_mean": round(pm, 4),
            "vote_mean": round(vm, 4),
            "zvote_mean": round(zm, 4),
            "single_hv": round(pm * vm, 4),
            "hv3": round(hv3, 4),
            "hv_full": round(hvf, 4),
            "pf_size": round(pfs, 2),
            "tie_rate": round(tie, 4),
        }
        if m in oof_p:
            ok_p = int(oof_p[m].sum())
            ok_v = int(oof_v[m].sum())
            entry["oof_pass"] = round(ok_p / float(n_tasks), 4)
            entry["oof_vote"] = round(ok_v / float(n_tasks), 4)
            entry["wilson_pass_95"] = [round(float(x), 4) for x in wilson_ci(ok_p, n_tasks)[1:]]
            entry["wilson_vote_95"] = [round(float(x), 4) for x in wilson_ci(ok_v, n_tasks)[1:]]
        summary[m] = entry

    # Exact McNemar on UNIQUE N=150 out-of-fold tasks (zero pseudo-replication!)
    target_key = f"mo_evoteam_k{k}_knee"
    mcnemar_vs: dict[str, Any] = {}
    comp_keys = [m for m in oof_p if m != target_key]
    for m in comp_keys:
        mcnemar_vs[m] = {
            "pass": _mcnemar_exact(oof_p[target_key], oof_p[m]),
            "vote": _mcnemar_exact(oof_v[target_key], oof_v[m]),
        }
    p_raw_p = [mcnemar_vs[m]["pass"]["p_value"] for m in comp_keys]
    p_adj_p = holm_bonferroni(p_raw_p)
    p_raw_v = [mcnemar_vs[m]["vote"]["p_value"] for m in comp_keys]
    p_adj_v = holm_bonferroni(p_raw_v)
    for m, hp, hv in zip(comp_keys, p_adj_p, p_adj_v):
        mcnemar_vs[m]["pass"]["p_holm"] = round(float(hp), 5)
        mcnemar_vs[m]["vote"]["p_holm"] = round(float(hv), 5)

    # Exact piecewise-linear ECM (no rounding up!)
    mk = summary[target_key]
    mv_key = f"mo_evoteam_k{k}_vote"
    ecm_pass = piecewise_linear_ecm(mk["pass_mean"], ose_curve, "pass_at_k", k)
    ecm_vote = piecewise_linear_ecm(summary[mv_key]["vote_mean"], ose_curve, "vote_at_k", k)

    return {
        "k": k,
        "n_unique_tasks": n_tasks,
        "n_folds": n_folds,
        "oracle_bank_pass": round(float(np.mean(np.any(data["corr_mat"] > 0, axis=1))), 4),
        "oracle_ose_pass": round(float(np.mean(np.any(data["ose_corr_mat"] > 0, axis=1))), 4),
        "mean_evals": {
            "mo_evoteam": round(float(np.mean([r["mo_evals"] for r in rows])), 1),
            "random_pareto": round(float(np.mean([r["rp_evals"] for r in rows])), 1),
            "scalarized_sweep": round(float(np.mean([r["sw_evals"] for r in rows])), 1),
        },
        "alpha_wrong_inner_cv_choices": [round(r["alpha_chosen"], 3) for r in rows],
        "methods": summary,
        "ose_scaling_curve": ose_curve,
        "ecm_pass_linear": ecm_pass,
        "ecm_vote_linear": ecm_vote,
        "mcnemar_unique_oof_knee_vs": mcnemar_vs,
        "sample_trace_mo": rows[0]["trace_mo"],
        "sample_trace_rp": rows[0]["trace_rp"],
    }


def _eval_nb_split(payload: dict[str, Any]) -> dict[str, Any]:
    sp = int(payload["sp"])
    data = payload["data"]
    k = int(payload["k"])
    tr_idx, te_idx = _stratified_split(data["task_domains"], sp)
    tr_c, te_c = data["corr_mat"][tr_idx], data["corr_mat"][te_idx]
    tr_a = _slice_ans(data["ans_mat"], tr_idx)
    tr_aid, te_aid = data["ans_id_mat"][tr_idx], data["ans_id_mat"][te_idx]
    tr_cf, te_cf = data["conf_mat"][tr_idx], data["conf_mat"][te_idx]
    pols = data["policies"]

    mo = run_mo_evoteam_nsga2(tr_c, tr_a, pols, k=k, pop_size=48, generations=60, use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd", use_memetic=False, knee_3d=True, penalize_invalid=False, train_conf_mat=tr_cf, train_ans_id_mat=tr_aid, seed=sp * 100)
    mk = vectorized_team_metrics(tuple(mo["knee_team"]), te_c, te_aid, te_cf)
    mc = vectorized_team_metrics(tuple(mo["cov_team"]), te_c, te_aid, te_cf)
    mv = vectorized_team_metrics(tuple(mo["vote_team"]), te_c, te_aid, te_cf)
    mo_hv3 = _hv2([(mk["pass_at_k"], mk["vote_at_k"]), (mc["pass_at_k"], mc["vote_at_k"]), (mv["pass_at_k"], mv["vote_at_k"])])

    rp = run_random_pareto_search(tr_c, tr_aid, k=k, n_evals=max(300, mo["n_evals"]), seed=sp * 100, train_conf_mat=tr_cf)
    rp_3 = [vectorized_team_metrics(tuple(rp[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
    rp_hv3 = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in rp_3])

    sw = run_scalarized_so_sweep(tr_c, tr_aid, k=k, pop_size=24, generations=30, seed=sp * 100, train_conf_mat=tr_cf)
    sw_3 = [vectorized_team_metrics(tuple(sw[tk]), te_c, te_aid, te_cf) for tk in ("knee_team", "cov_team", "vote_team")]
    sw_hv3 = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in sw_3])

    dpp_m = vectorized_team_metrics(dpp_k_team(tr_c, k), te_c, te_aid, te_cf)
    gdiv_m = vectorized_team_metrics(greedy_diversity_team(tr_c, k), te_c, te_aid, te_cf)
    ose_t = random_k_team(data["ose_corr_mat"].shape[1], min(k, data["ose_corr_mat"].shape[1]), seed=sp)
    ose_m = vectorized_team_metrics(ose_t, data["ose_corr_mat"][te_idx], data["ose_ans_id_mat"][te_idx], data["ose_conf_mat"][te_idx])
    return {
        "n_tr": len(tr_idx), "n_te": len(te_idx),
        "hv3": {"mo": mo_hv3, "rp": rp_hv3, "sw": sw_hv3, "dpp": dpp_m["pass_at_k"] * dpp_m["vote_at_k"], "gdiv": gdiv_m["pass_at_k"] * gdiv_m["vote_at_k"], "ose": ose_m["pass_at_k"] * ose_m["vote_at_k"]},
        "vote": {"mo": mk["vote_at_k"], "dpp": dpp_m["vote_at_k"], "gdiv": gdiv_m["vote_at_k"], "ose": ose_m["vote_at_k"]},
        "pass": {"mo": mk["pass_at_k"], "dpp": dpp_m["pass_at_k"], "gdiv": gdiv_m["pass_at_k"], "ose": ose_m["pass_at_k"]},
    }


def evaluate_nadeau_bengio_10splits(data: dict[str, Any], k: int = 4, n_splits: int = 10, workers: int = 1) -> dict[str, Any]:
    payloads = [{"sp": sp, "data": data, "k": k} for sp in range(n_splits)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, n_splits)) as pool:
            rows = list(pool.map(_eval_nb_split, payloads))
    else:
        rows = [_eval_nb_split(p) for p in payloads]
    n_tr, n_te = rows[0]["n_tr"], rows[0]["n_te"]
    return {
        "n_splits": n_splits, "n_tr": n_tr, "n_te": n_te,
        "hv3_mo_vs": {t: nadeau_bengio_ttest([r["hv3"]["mo"] for r in rows], [r["hv3"][t] for r in rows], n_tr, n_te) for t in ("rp", "sw", "dpp", "gdiv", "ose")},
        "pass_mo_vs": {t: nadeau_bengio_ttest([r["pass"]["mo"] for r in rows], [r["pass"][t] for r in rows], n_tr, n_te) for t in ("dpp", "gdiv", "ose")},
        "vote_mo_vs": {t: nadeau_bengio_ttest([r["vote"]["mo"] for r in rows], [r["vote"][t] for r in rows], n_tr, n_te) for t in ("dpp", "gdiv", "ose")},
    }


def evaluate_transfer_with_tests(src: dict[str, Any], tgt: dict[str, Any], k: int = 4, seed: int = 0) -> dict[str, Any]:
    """Zero-shot transfer (Cross-Model or LODO) with exact McNemar & Wilson 95% CIs on unique target tasks."""
    pols = src["policies"]
    sc, sa, said, scf = src["corr_mat"], src["ans_mat"], src["ans_id_mat"], src["conf_mat"]
    tc, taid, tcf = tgt["corr_mat"], tgt["ans_id_mat"], tgt["conf_mat"]
    n_tgt = int(tc.shape[0])
    # Strictly non-transductive Z-Vote: normalize using ONLY source-train stats!
    tcf_z_src = zscore_conf_matrix(tcf, ref_conf_mat=scf)

    mo = run_mo_evoteam_nsga2(sc, sa, pols, k=k, pop_size=48, generations=60, use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd", use_memetic=False, knee_3d=True, penalize_invalid=False, train_conf_mat=scf, train_ans_id_mat=said, seed=seed)
    aw_cv = select_alpha_wrong_inner_cv(sc, sa, said, pols, k=k, candidates=(0.0, 0.15, 0.35), n_inner_folds=3, pop_size=32, generations=35, seed=seed, train_conf_mat=scf, penalize_invalid=False)
    mo_u = run_mo_evoteam_nsga2(sc, sa, pols, k=k, pop_size=48, generations=60, use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode=("asqd" if aw_cv > 0 else "sqd"), alpha_wrong=aw_cv, use_memetic=False, knee_3d=True, penalize_invalid=False, train_conf_mat=scf, train_ans_id_mat=said, seed=seed)

    teams = {
        "mo_evoteam_knee": tuple(mo["knee_team"]),
        "mo_unified_cv": tuple(mo_u["knee_team"]),
        "dpp": dpp_k_team(sc, k),
        "greedy_submod": greedy_diversity_team(sc, k),
        "topk_indiv": best_k_indiv_team(sc, k),
        "antithetic": antithetic_factorial_team(pols, k),
    }
    pvecs, vvecs, out_m = {}, {}, {}
    for nm, tm in teams.items():
        pv, vv = _task_vectors(tm, tc, taid, tcf)
        zv = vectorized_team_metrics(tm, tc, taid, tcf_z_src)["vote_at_k"]
        pvecs[nm] = pv; vvecs[nm] = vv
        out_m[nm] = {
            "pass": round(float(pv.mean()), 4),
            "vote": round(float(vv.mean()), 4),
            "zvote_nontrans": round(float(zv), 4),
            "wilson_pass_95": [round(float(x), 4) for x in wilson_ci(int(pv.sum()), n_tgt)[1:]],
            "wilson_vote_95": [round(float(x), 4) for x in wilson_ci(int(vv.sum()), n_tgt)[1:]],
            "team": list(tm),
        }

    # OSE default (0.35), OSE-Tuned, ReMDM, EB-Sampler on target
    tm_o4 = random_k_team(tgt["ose_corr_mat"].shape[1], min(k, tgt["ose_corr_mat"].shape[1]), seed=seed)
    pvo, vvo = _task_vectors(tm_o4, tgt["ose_corr_mat"], tgt["ose_ans_id_mat"], tgt["ose_conf_mat"])
    pvecs["ose_k4"] = pvo; vvecs["ose_k4"] = vvo
    out_m["ose_k4"] = {
        "pass": round(float(pvo.mean()), 4), "vote": round(float(vvo.mean()), 4),
        "wilson_pass_95": [round(float(x), 4) for x in wilson_ci(int(pvo.sum()), n_tgt)[1:]],
        "wilson_vote_95": [round(float(x), 4) for x in wilson_ci(int(vvo.sum()), n_tgt)[1:]],
    }
    if src.get("extra_baselines") and tgt.get("extra_baselines"):
        best_ok = _pick_ose_tuned_key(src, list(range(sc.shape[0])), k=k)
        pvot, vvot, _ = _eval_extra_key(tgt, best_ok, list(range(n_tgt)), k=k, seed=seed)
        pvecs["ose_tuned_k4"] = pvot; vvecs["ose_tuned_k4"] = vvot
        out_m["ose_tuned_k4"] = {"source_best_key": best_ok, "pass": round(float(pvot.mean()), 4), "vote": round(float(vvot.mean()), 4)}
        for ek in ("remdm_k4", "eb_sampler_k4"):
            if ek in tgt["extra_baselines"]:
                pve, vve, _ = _eval_extra_key(tgt, ek, list(range(n_tgt)), k=k, seed=seed)
                pvecs[ek] = pve; vvecs[ek] = vve
                out_m[ek] = {"pass": round(float(pve.mean()), 4), "vote": round(float(vve.mean()), 4)}

    mcnemar = {
        nm: {"pass": _mcnemar_exact(pvecs["mo_evoteam_knee"], pvecs[nm]), "vote": _mcnemar_exact(vvecs["mo_evoteam_knee"], vvecs[nm])}
        for nm in pvecs if nm != "mo_evoteam_knee"
    }
    rho, pval = spearmanr(sc.mean(axis=0), tc.mean(axis=0))
    return {
        "n_target_tasks": n_tgt,
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(pval), 5),
        "inner_cv_alpha_wrong": round(float(aw_cv), 3),
        "methods": out_m,
        "mcnemar_knee_vs": mcnemar,
    }


def _slice_bank_policies(bank: dict[str, Any], m_keep: int) -> dict[str, Any]:
    """Return a shallow copy of a concatenated bank sliced to its first m_keep policies."""
    out = dict(bank)
    out["policies"] = list(bank["policies"][:m_keep])
    out["corr_mat"] = bank["corr_mat"][:, :m_keep]
    out["ans_mat"] = [row[:m_keep] for row in bank["ans_mat"]]
    out["ans_id_mat"] = bank["ans_id_mat"][:, :m_keep]
    out["conf_mat"] = bank["conf_mat"][:, :m_keep]
    return out


def evaluate_quantization_audit(banks_dir: Path, models: Sequence[str], domains: Sequence[str]) -> dict[str, Any]:
    """Compare 4-bit NF4 vs 8-bit INT8 on shared tasks (Spearman rank, invalid rate, inversions)."""
    out: dict[str, Any] = {}
    for mt in models:
        m_res: dict[str, Any] = {}
        nf4_all, int8_all = [], []
        nf4_inv, int8_inv = [], []
        for dom in domains:
            b4_p = banks_dir / f"bank_{mt}_{dom}.json"
            b8_p = banks_dir / f"bank_{mt}_{dom}_int8.json"
            if not (b4_p.exists() and b8_p.exists()):
                continue
            b4 = json.loads(b4_p.read_text(encoding="utf-8"))
            b8 = json.loads(b8_p.read_text(encoding="utf-8"))
            id4 = {tid: i for i, tid in enumerate(b4["task_ids"])}
            shared = [(id4[tid], j) for j, tid in enumerate(b8["task_ids"]) if tid in id4]
            if not shared:
                continue
            i4 = [x[0] for x in shared]
            i8 = [x[1] for x in shared]
            c4 = np.asarray(b4["corr_mat"], dtype=np.int32)[i4]
            c8 = np.asarray(b8["corr_mat"], dtype=np.int32)[i8]
            m_pol = min(c4.shape[1], c8.shape[1])
            c4, c8 = c4[:, :m_pol], c8[:, :m_pol]
            a4 = c4.mean(axis=0); a8 = c8.mean(axis=0)
            rho, pv = spearmanr(a4, a8)
            inv4 = float(np.mean([[1 if b4["ans_mat"][r][j] == "__INVALID__" else 0 for j in range(m_pol)] for r in i4]))
            inv8 = float(np.mean([[1 if b8["ans_mat"][r][j] == "__INVALID__" else 0 for j in range(m_pol)] for r in i8]))
            nf4_all.append(c4); int8_all.append(c8); nf4_inv.append(inv4); int8_inv.append(inv8)
            m_res[dom] = {
                "n_shared": len(shared),
                "nf4_mean": round(float(a4.mean()), 4), "int8_mean": round(float(a8.mean()), 4),
                "nf4_invalid": round(inv4, 4), "int8_invalid": round(inv8, 4),
                "spearman_rho": round(float(rho), 4), "spearman_p": round(float(pv), 5),
                "exact_agreement": round(float(np.mean(c4 == c8)), 4),
            }
        if nf4_all:
            c4_all = np.vstack(nf4_all); c8_all = np.vstack(int8_all)
            rho, pv = spearmanr(c4_all.mean(axis=0), c8_all.mean(axis=0))
            m_res["combined"] = {
                "n_shared": int(c4_all.shape[0]),
                "nf4_mean": round(float(c4_all.mean()), 4), "int8_mean": round(float(c8_all.mean()), 4),
                "nf4_invalid": round(float(np.mean(nf4_inv)), 4), "int8_invalid": round(float(np.mean(int8_inv)), 4),
                "spearman_rho": round(float(rho), 4), "spearman_p": round(float(pv), 5),
                "exact_agreement": round(float(np.mean(c4_all == c8_all)), 4),
            }
            out[mt] = m_res
    return out


def evaluate_precision_comparison(
    hi_dir: Path,
    nf4_dir: Path,
    models: Sequence[str],
    domains: Sequence[str],
) -> dict[str, Any]:
    """Compare unquantized FP16/BF16 banks against 4-bit NF4 banks on shared tasks (first 24 policies)."""
    out: dict[str, Any] = {}
    for mt in models:
        m_res: dict[str, Any] = {}
        hi_all, nf4_all = [], []
        hi_inv_list, nf4_inv_list = [], []
        hi_dtype = "unknown"
        center_idx: int | None = None
        for dom in domains:
            # Prefer _m48 bank in hi_dir if present, else plain M=24 bank.
            bh_p = hi_dir / f"bank_{mt}_{dom}_m48.json"
            if not bh_p.exists():
                bh_p = hi_dir / f"bank_{mt}_{dom}.json"
            b4_p = nf4_dir / f"bank_{mt}_{dom}.json"
            if not b4_p.exists():
                b4_p = nf4_dir / f"bank_{mt}_{dom}_m48.json"
            if not (bh_p.exists() and b4_p.exists()):
                continue
            bh = json.loads(bh_p.read_text(encoding="utf-8"))
            b4 = json.loads(b4_p.read_text(encoding="utf-8"))
            hi_dtype = str(bh.get("dtype", "unknown"))
            id4 = {tid: i for i, tid in enumerate(b4["task_ids"])}
            shared = [(id4[tid], j) for j, tid in enumerate(bh["task_ids"]) if tid in id4]
            if not shared:
                continue
            i4 = [x[0] for x in shared]
            ih = [x[1] for x in shared]
            ch = np.asarray(bh["corr_mat"], dtype=np.int32)[ih]
            c4 = np.asarray(b4["corr_mat"], dtype=np.int32)[i4]
            m_pol = min(24, ch.shape[1], c4.shape[1])
            ch, c4 = ch[:, :m_pol], c4[:, :m_pol]
            ah = ch.mean(axis=0)
            a4 = c4.mean(axis=0)
            rho, pv = spearmanr(a4, ah)
            invh = float(np.mean([[1 if bh["ans_mat"][r][j] == "__INVALID__" else 0 for j in range(m_pol)] for r in ih]))
            inv4 = float(np.mean([[1 if b4["ans_mat"][r][j] == "__INVALID__" else 0 for j in range(m_pol)] for r in i4]))
            if center_idx is None:
                center_idx = next(
                    (idx for idx, p in enumerate(bh["policies"][:m_pol]) if p.get("policy_name") == "center_out__margin__t00"),
                    None,
                )
            dom_entry: dict[str, Any] = {
                "n_shared": len(shared),
                "hi_dtype": hi_dtype,
                "nf4_mean": round(float(a4.mean()), 4),
                "hi_mean": round(float(ah.mean()), 4),
                "nf4_invalid": round(inv4, 4),
                "hi_invalid": round(invh, 4),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": round(float(pv), 5),
                "exact_agreement": round(float(np.mean(c4 == ch)), 4),
            }
            if center_idx is not None:
                dom_entry["center_out_margin_t00_nf4"] = round(float(a4[center_idx]), 4)
                dom_entry["center_out_margin_t00_hi"] = round(float(ah[center_idx]), 4)
            m_res[dom] = dom_entry
            hi_all.append(ch); nf4_all.append(c4)
            hi_inv_list.append(invh); nf4_inv_list.append(inv4)
        if hi_all:
            ch_all = np.vstack(hi_all); c4_all = np.vstack(nf4_all)
            rho, pv = spearmanr(c4_all.mean(axis=0), ch_all.mean(axis=0))
            comb: dict[str, Any] = {
                "n_shared": int(ch_all.shape[0]),
                "hi_dtype": hi_dtype,
                "nf4_mean": round(float(c4_all.mean()), 4),
                "hi_mean": round(float(ch_all.mean()), 4),
                "nf4_invalid": round(float(np.mean(nf4_inv_list)), 4),
                "hi_invalid": round(float(np.mean(hi_inv_list)), 4),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": round(float(pv), 5),
                "exact_agreement": round(float(np.mean(c4_all == ch_all)), 4),
            }
            if center_idx is not None:
                comb["center_out_margin_t00_nf4"] = round(float(c4_all[:, center_idx].mean()), 4)
                comb["center_out_margin_t00_hi"] = round(float(ch_all[:, center_idx].mean()), 4)
            m_res["combined"] = comb
            out[mt] = m_res
    return out


def compute_amortized_breakeven(n_train_tasks: int, m_policies: int, k: int, ose_k_equiv: float) -> dict[str, Any]:
    """Compute exact test-query count N* where Stage-1 extraction cost is amortized vs OSE-K_equiv."""
    if ose_k_equiv <= float(k):
        return {"offline_trajectories": n_train_tasks * m_policies, "savings_per_query_trajectories": 0.0, "breakeven_queries": "inf"}
    offline = n_train_tasks * m_policies
    gain = ose_k_equiv - float(k)
    return {
        "offline_trajectories": int(offline),
        "savings_per_query_trajectories": round(float(gain), 2),
        "breakeven_queries": int(np.ceil(offline / gain)),
    }


def _render_v3_md(results: dict[str, Any]) -> str:
    lines = ["# MO-EvoTeam v3 (GECCO 2027) — Final Verified Experimental Summary", ""]
    for label in ("m24", "m48"):
        block = results.get(label)
        if not block:
            continue
        lines.append(f"## Bank `{label.upper()}` — Non-Overlapping 5-Fold Unique CV (N=150, Zero Pseudo-Replication)")
        for mt, mv in block.items():
            if not isinstance(mv, dict) or "cv5_k4" not in mv:
                continue
            c4 = mv["cv5_k4"]
            lines.append(f"### `{mt}` (`K=4`, `Oracle={c4['oracle_bank_pass']:.3f}`, `ECM Pass={c4['ecm_pass_linear']}`, `ECM Vote={c4['ecm_vote_linear']}`, `Evals={c4['mean_evals']}`)")
            lines.append("| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
            for mn, sv in c4["methods"].items():
                ci = f"[{sv['wilson_vote_95'][0]:.3f}, {sv['wilson_vote_95'][1]:.3f}]" if "wilson_vote_95" in sv else "—"
                lines.append(f"| `{mn}` | {sv['pass_mean']:.4f} | {sv['vote_mean']:.4f} | {sv['zvote_mean']:.4f} | {sv['single_hv']:.4f} | {sv['hv3']:.4f} | {sv['hv_full']:.4f} | {sv['pf_size']:.1f} | {ci} |")
            lines.append("")
            if mv.get("nadeau_bengio_10splits"):
                nb = mv["nadeau_bengio_10splits"]
                lines.append("**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** " + ", ".join(f"`{t}: HV3 p={v['p_value']:.4f}`" for t, v in nb["hv3_mo_vs"].items()))
                lines.append("")
    if results.get("confirmatory"):
        lines.append("## Untouched Confirmatory Held-Out Test Set (0% Prompt Overlap with Dev!)")
        for mt, cv in results["confirmatory"].items():
            lines.append(f"### `{mt}` (`N_conf = {cv['n_target_tasks']}`, `inner-CV alpha_w = {cv['inner_cv_alpha_wrong']}`)")
            lines.append("| Method | `Pass@4` | `Vote@4` | McNemar `p` vs `MO-Knee` (P / V) |")
            lines.append("|---|---:|---:|---:|")
            for mn, sv in cv["methods"].items():
                mc = cv["mcnemar_knee_vs"].get(mn)
                mc_s = f"{mc['pass']['p_value']:.4f} / {mc['vote']['p_value']:.4f}" if mc else "—"
                lines.append(f"| `{mn}` | {sv['pass']:.4f} | {sv['vote']:.4f} | {mc_s} |")
            lines.append("")
    if results.get("quantization_int8_audit"):
        lines.append("## Precision-Robustness Audit (`4-bit NF4` vs `8-bit INT8`)")
        for mt, qv in results["quantization_int8_audit"].items():
            comb = qv.get("combined", {})
            lines.append(f"- **`{mt}` (`N={comb.get('n_shared', 0)}`):** NF4 mean `{comb.get('nf4_mean')}` vs INT8 `{comb.get('int8_mean')}` | inv `{comb.get('nf4_invalid')}` vs `{comb.get('int8_invalid')}` | Spearman `ρ={comb.get('spearman_rho')}` (`p={comb.get('spearman_p')}`) | exact_agree `{comb.get('exact_agreement')}`")
        lines.append("")
    if results.get("precision_comparison_audit"):
        lines.append("## Precision-Robustness Audit (`4-bit NF4` vs Unquantized High-Precision)")
        for mt, qv in results["precision_comparison_audit"].items():
            comb = qv.get("combined", {})
            dt = str(comb.get("hi_dtype", "hi")).upper()
            lines.append(
                f"- **`{mt}` (`N={comb.get('n_shared', 0)}`):** NF4 mean `{comb.get('nf4_mean')}` vs {dt} `{comb.get('hi_mean')}` "
                f"| inv `{comb.get('nf4_invalid')}` vs `{comb.get('hi_invalid')}` "
                f"| Spearman `ρ={comb.get('spearman_rho')}` (`p={comb.get('spearman_p')}`) "
                f"| exact_agree `{comb.get('exact_agreement')}` "
                f"| `center_out·margin·t0`: `{comb.get('center_out_margin_t00_nf4')}` vs `{comb.get('center_out_margin_t00_hi')}`"
            )
            for dom, dv in qv.items():
                if dom == "combined":
                    continue
                lines.append(
                    f"  - `{dom}` (`N={dv['n_shared']}`): NF4 `{dv['nf4_mean']}` vs {dt} `{dv['hi_mean']}` "
                    f"| inv `{dv['nf4_invalid']}` vs `{dv['hi_invalid']}` "
                    f"| `ρ={dv['spearman_rho']}` | `center_out·margin·t0`: `{dv.get('center_out_margin_t00_nf4')}` vs `{dv.get('center_out_margin_t00_hi')}`"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GECCO 2027 v3 Unified Evaluation Harness")
    ap.add_argument("--banks-dir", default="output/paper_d2/banks")
    ap.add_argument("--out-dir", default="output/paper_d2/v3_final")
    ap.add_argument("--models", default="llada,dream")
    ap.add_argument("--domains", default="sudoku_hard,countdown3,gsm8k")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--pop-size", type=int, default=48)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--run-m24", action="store_true")
    ap.add_argument("--run-m48", action="store_true")
    ap.add_argument("--run-confirmatory", action="store_true")
    ap.add_argument("--run-quant-audit", action="store_true")
    ap.add_argument("--compare-nf4-dir", default="", help="Optional reference dir with 4-bit NF4 banks for FP16/BF16 vs NF4 audit")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    banks_dir = Path(args.banks_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]

    results: dict[str, Any] = {"version": "mo_evoteam_v3", "config": vars(args)}

    if args.run_m24:
        m24_out: dict[str, Any] = {}
        loaded_24: dict[str, dict[str, Any]] = {}
        for mt in models:
            bs = _load_banks_by_suffix(banks_dir, mt, domains, "")
            sliced_from_m48 = False
            if not bs:
                bs = _load_banks_by_suffix(banks_dir, mt, domains, "_m48")
                sliced_from_m48 = bool(bs)
            if not bs:
                continue
            dl = [d for d in domains if d in bs]
            comb = _concat_banks(bs, dl)
            if sliced_from_m48 or int(comb["corr_mat"].shape[1]) > 24:
                comb = _slice_bank_policies(comb, min(24, int(comb["corr_mat"].shape[1])))
            loaded_24[mt] = comb
            ts = time.perf_counter()
            cv5 = evaluate_5fold_cv(comb, k=4, n_folds=5, n_seeds=args.n_seeds, pop_size=args.pop_size, generations=args.generations, run_exact=True, run_memetic_abl=True, run_unified_cv=True, workers=args.workers)
            nb10 = evaluate_nadeau_bengio_10splits(comb, k=4, n_splits=10, workers=args.workers)
            m24_out[mt] = {"cv5_k4": cv5, "nadeau_bengio_10splits": nb10}
            print(f"[V3] M24 {mt} done ({time.perf_counter() - ts:.1f}s)", flush=True)
        if len(loaded_24) >= 2:
            m0, m1 = list(loaded_24.keys())[:2]
            m24_out["cross_model"] = {
                f"{m0}_to_{m1}": evaluate_transfer_with_tests(loaded_24[m0], loaded_24[m1], k=4),
                f"{m1}_to_{m0}": evaluate_transfer_with_tests(loaded_24[m1], loaded_24[m0], k=4),
            }
        results["m24"] = m24_out
        (out_dir / "full_results_m24.json").write_text(json.dumps(m24_out, indent=2), encoding="utf-8")

    if args.run_m48:
        m48_out: dict[str, Any] = {}
        loaded_48: dict[str, dict[str, Any]] = {}
        loaded_48_bs: dict[str, dict[str, dict[str, Any]]] = {}
        for mt in models:
            bs = _load_banks_by_suffix(banks_dir, mt, domains, "_m48")
            if not bs:
                continue
            dl = [d for d in domains if d in bs]
            comb = _concat_banks(bs, dl)
            loaded_48[mt] = comb
            loaded_48_bs[mt] = bs
            ts = time.perf_counter()
            cv5_4 = evaluate_5fold_cv(comb, k=4, n_folds=5, n_seeds=args.n_seeds, pop_size=args.pop_size, generations=args.generations, run_exact=False, run_memetic_abl=True, run_unified_cv=True, workers=args.workers)
            cv5_8 = evaluate_5fold_cv(comb, k=8, n_folds=5, n_seeds=min(3, args.n_seeds), pop_size=args.pop_size, generations=args.generations, run_exact=False, run_memetic_abl=False, run_unified_cv=False, workers=args.workers)
            nb10 = evaluate_nadeau_bengio_10splits(comb, k=4, n_splits=10, workers=args.workers)
            lodo = {}
            if len(dl) >= 2:
                for held in dl:
                    tr_d = [d for d in dl if d != held]
                    lodo[f"holdout_{held}"] = evaluate_transfer_with_tests(_concat_banks(bs, tr_d), _concat_banks(bs, [held]), k=4)
            m48_out[mt] = {"cv5_k4": cv5_4, "cv5_k8": cv5_8, "nadeau_bengio_10splits": nb10, "leave_one_domain_out": lodo}
            print(f"[V3] M48 {mt} done ({time.perf_counter() - ts:.1f}s)", flush=True)
        if len(loaded_48) >= 2:
            m0, m1 = list(loaded_48.keys())[:2]
            m48_out["cross_model"] = {
                f"{m0}_to_{m1}": evaluate_transfer_with_tests(loaded_48[m0], loaded_48[m1], k=4),
                f"{m1}_to_{m0}": evaluate_transfer_with_tests(loaded_48[m1], loaded_48[m0], k=4),
            }
        results["m48"] = m48_out
        (out_dir / "full_results_m48.json").write_text(json.dumps(m48_out, indent=2), encoding="utf-8")

    if args.run_confirmatory:
        conf_out: dict[str, Any] = {}
        for mt in models:
            dev_bs = _load_banks_by_suffix(banks_dir, mt, domains, "_m48") or _load_banks_by_suffix(banks_dir, mt, domains, "")
            conf_bs = _load_banks_by_suffix(banks_dir, mt, domains, "_conf")
            shared = [d for d in domains if d in dev_bs and d in conf_bs]
            if not shared:
                continue
            dev_c = _concat_banks(dev_bs, shared)
            conf_c = _concat_banks(conf_bs, shared)
            # Align policy count if confirmatory extracted a smaller bank mode (e.g., M=48 dev vs M=24 conf)
            m_shared = min(int(dev_c["corr_mat"].shape[1]), int(conf_c["corr_mat"].shape[1]))
            dev_c = _slice_bank_policies(dev_c, m_shared)
            conf_c = _slice_bank_policies(conf_c, m_shared)
            assert [p["policy_name"] for p in dev_c["policies"]] == [p["policy_name"] for p in conf_c["policies"]], (
                f"Policy mismatch between dev and confirmatory banks for {mt}"
            )
            conf_out[mt] = evaluate_transfer_with_tests(dev_c, conf_c, k=4)
        results["confirmatory"] = conf_out
        (out_dir / "confirmatory_results.json").write_text(json.dumps(conf_out, indent=2), encoding="utf-8")

    if args.run_quant_audit:
        q_out = evaluate_quantization_audit(banks_dir, models, domains)
        results["quantization_int8_audit"] = q_out
        (out_dir / "quantization_int8_audit.json").write_text(json.dumps(q_out, indent=2), encoding="utf-8")

    if args.compare_nf4_dir.strip():
        nf4_dir = Path(args.compare_nf4_dir.strip())
        if nf4_dir.exists():
            p_out = evaluate_precision_comparison(banks_dir, nf4_dir, models, domains)
            results["precision_comparison_audit"] = p_out
            (out_dir / "precision_comparison_audit.json").write_text(json.dumps(p_out, indent=2), encoding="utf-8")

    results["wall_clock_seconds"] = round(time.perf_counter() - t0, 3)
    md_path = out_dir / "PAPER_TABLES_V3_SUMMARY.md"
    md_path.write_text(_render_v3_md(results), encoding="utf-8")
    print(f"Wrote {md_path} in {results['wall_clock_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
