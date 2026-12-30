"""Remediated Stage-1 discovery algorithms + full-predicate replay + nested CMA-ES regret challengers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from twin_qd.accounting import ComputeLedger
from twin_qd.env_adapter import DinoWMAdapter
from twin_qd.splits import sample_split_seeds
from twin_qd.witness import (
    DiagnosticFunnel,
    HallOfFame,
    WitnessArchive,
    WitnessCandidate,
    canonicalize_orientation,
    check_hard_predicates,
    compute_minimax_regret_from_matrix,
    compute_search_score,
    wilson_ci_95,
)


def _sample_action_pair(rng: np.random.Generator, ad: DinoWMAdapter) -> np.ndarray:
    dim = 2 * ad.block_horizon * ad.action_dim
    lo = np.tile(ad.action_low, 2 * ad.block_horizon)
    hi = np.tile(ad.action_high, 2 * ad.block_horizon)
    return rng.uniform(lo, hi, size=dim).astype(np.float32)


def _unpack_action_pair(vec: np.ndarray, ad: DinoWMAdapter) -> tuple[np.ndarray, np.ndarray]:
    half = ad.block_horizon * ad.action_dim
    u = np.clip(np.asarray(vec[:half], dtype=np.float32).reshape(ad.block_horizon, ad.action_dim), ad.action_low, ad.action_high)
    v = np.clip(np.asarray(vec[half : 2 * half], dtype=np.float32).reshape(ad.block_horizon, ad.action_dim), ad.action_low, ad.action_high)
    return u, v


def _sample_suffix_pair(rng: np.random.Generator, ad: DinoWMAdapter, sfx_blocks: int = 2) -> np.ndarray:
    dim = 2 * sfx_blocks * ad.action_dim
    lo = np.tile(ad.action_low, 2 * sfx_blocks)
    hi = np.tile(ad.action_high, 2 * sfx_blocks)
    return rng.uniform(lo, hi, size=dim).astype(np.float32)


def _unpack_suffix_pair(vec: np.ndarray, ad: DinoWMAdapter, sfx_blocks: int = 2) -> tuple[np.ndarray, np.ndarray]:
    half = sfx_blocks * ad.action_dim
    s1 = np.clip(np.asarray(vec[:half], dtype=np.float32).reshape(sfx_blocks, ad.action_dim), ad.action_low, ad.action_high)
    s2 = np.clip(np.asarray(vec[half : 2 * half], dtype=np.float32).reshape(sfx_blocks, ad.action_dim), ad.action_low, ad.action_high)
    return s1, s2


def build_shared_anchor_pool(
    ad: DinoWMAdapter,
    split_name: str,
    n_anchors: int,
    rng_seed: int,
    ledger: ComputeLedger,
) -> list[dict[str, Any]]:
    """Build deterministic interaction-zone anchors shared across ALL compared methods."""
    seeds = sample_split_seeds(split_name, n_anchors, rng_seed=rng_seed)
    anchors: list[dict[str, Any]] = []
    for sd in seeds:
        snap, goal_s = ad.sample_interaction_anchor(split_name=split_name, seed=sd, ledger=ledger)
        goal_key = ad._current_goal_key
        g_obs = ad.render_goal_obs(goal_s, snap, ledger=ledger)
        zg = ad.encode_obs_batch([[g_obs]], ledger=ledger, goal_keys=[goal_key])
        anchors.append({
            "seed": int(sd),
            "snap": snap,
            "goal_state": goal_s,
            "goal_key": goal_key,
            "z_goal": {"visual": zg["visual"].cpu(), "proprio": zg["proprio"].cpu()},
        })
    return anchors


def _infer_category(ad: DinoWMAdapter, s1: np.ndarray, s2: np.ndarray, c1: int, c2: int) -> str:
    if ad.env_name == "pusht":
        return "contact" if (c1 > 0 or c2 > 0) else "free_space"
    return "near_wall" if min(abs(float(s1[0]) - 32.0), abs(float(s2[0]) - 32.0)) < 8.0 else "open_room"


def _construct_pair(
    ad: DinoWMAdapter,
    anchor: dict[str, Any],
    sfx_vec: np.ndarray,
    ledger: ComputeLedger,
    funnel: DiagnosticFunnel,
    sfx_blocks: int = 2,
):
    s1, s2 = _unpack_suffix_pair(sfx_vec, ad, sfx_blocks=sfx_blocks)
    h1_hist, h1_acts, h1_snap = ad.build_history_obs(anchor["snap"], s1, ledger=ledger)
    h2_hist, h2_acts, h2_snap = ad.build_history_obs(anchor["snap"], s2, ledger=ledger)
    funnel.constructed_pairs += 1
    if not (ad.is_valid_state(h1_snap) and ad.is_valid_state(h2_snap)):
        funnel.invalid_physics += 1
        return None
    gk = anchor["goal_key"]
    zs = ad.encode_obs_batch([h1_hist, h2_hist], ledger=ledger, goal_keys=[gk, gk])
    z1 = {"visual": zs["visual"][0:1], "proprio": zs["proprio"][0:1]}
    z2 = {"visual": zs["visual"][1:2], "proprio": zs["proprio"][1:2]}
    d0 = float(ad.latent_distance(z1, z2)[0])
    return s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0


def _evaluate_atomic_tuple(
    ad: DinoWMAdapter,
    anchor: dict[str, Any],
    sfx1: np.ndarray,
    sfx2: np.ndarray,
    h1_hist: list[dict[str, Any]],
    h1_acts: np.ndarray,
    h1_snap: dict[str, Any],
    h2_hist: list[dict[str, Any]],
    h2_acts: np.ndarray,
    h2_snap: dict[str, Any],
    z1: dict[str, Any],
    z2: dict[str, Any],
    d0: float,
    u: np.ndarray,
    v: np.ndarray,
    tau0: float,
    eps_pred: float,
    method: str,
    ledger: ComputeLedger,
    prov_pool: WitnessArchive,
    funnel: DiagnosticFunnel,
) -> WitnessCandidate:
    """Execute 1 atomic 4-continuation interaction with REAL hist_actions & alpha=1 objective."""
    o1u, _, _ = ad.rollout_blocks(h1_snap, u, ledger=ledger)
    o1v, _, _ = ad.rollout_blocks(h1_snap, v, ledger=ledger)
    o2u, _, _ = ad.rollout_blocks(h2_snap, u, ledger=ledger)
    o2v, _, _ = ad.rollout_blocks(h2_snap, v, ledger=ledger)
    ledger.add(atomic_interactions=1)
    funnel.atomic_interactions += 1

    g_s = anchor["goal_state"]
    j1_u = ad.compute_return(o1u[-1]["state"], g_s)
    j1_v = ad.compute_return(o1v[-1]["state"], g_s)
    j2_u = ad.compute_return(o2u[-1]["state"], g_s)
    j2_v = ad.compute_return(o2v[-1]["state"], g_s)

    zg = {"visual": anchor["z_goal"]["visual"].to(ad.device), "proprio": anchor["z_goal"]["proprio"].to(ad.device)}
    uv_batch = np.stack([u, v], axis=0)
    jh1, _ = ad.predict_final_return_batch(z1, zg, uv_batch, hist_actions=h1_acts if ad.num_hist > 1 else None, ledger=ledger)
    jh2, _ = ad.predict_final_return_batch(z2, zg, uv_batch, hist_actions=h2_acts if ad.num_hist > 1 else None, ledger=ledger)

    swapped, m1, m2, mh1, mh2 = canonicalize_orientation(
        j1_u, j1_v, j2_u, j2_v,
        float(jh1[0]), float(jh1[1]), float(jh2[0]), float(jh2[1]),
    )
    if swapped:
        u_can, v_can = v.copy(), u.copy()
        j1_u, j1_v, j2_u, j2_v = j1_v, j1_u, j2_v, j2_u
        jh1_u, jh1_v, jh2_u, jh2_v = float(jh1[1]), float(jh1[0]), float(jh2[1]), float(jh2[0])
    else:
        u_can, v_can = u.copy(), v.copy()
        jh1_u, jh1_v, jh2_u, jh2_v = float(jh1[0]), float(jh1[1]), float(jh2[0]), float(jh2[1])

    # Enforce consistent m1 >= m2 canonical ordering across (h1, h2).
    if m2 > m1:
        m1, m2 = m2, m1
        mh1, mh2 = mh2, mh1
        j1_u, j1_v, j2_u, j2_v = j2_v, j2_u, j1_v, j1_u
        jh1_u, jh1_v, jh2_u, jh2_v = jh2_v, jh2_u, jh1_v, jh1_u
        u_can, v_can = v_can.copy(), u_can.copy()
        h1_hist, h2_hist = h2_hist, h1_hist
        h1_acts, h2_acts = h2_acts, h1_acts
        h1_snap, h2_snap = h2_snap, h1_snap
        sfx1, sfx2 = sfx2, sfx1

    score = compute_search_score(m1, m2, mh1, mh2, d0, tau0=tau0, eps_pred=eps_pred)

    # Fix M12/M13: measure TWIN divergence under the SAME action using unit-safe physical distance.
    t_div_frac = 1.0
    div_thresh = 0.25 if ad.env_name == "pusht" else 2.5
    for b_idx in range(1, len(o1u)):
        du = ad.twin_state_distance(o1u[b_idx]["state"], o2u[b_idx]["state"])
        dv = ad.twin_state_distance(o1v[b_idx]["state"], o2v[b_idx]["state"])
        if max(du, dv) > div_thresh:
            t_div_frac = float(b_idx) / float(max(1, len(o1u) - 1))
            break

    c1 = int(h1_hist[-1].get("n_contacts", 0))
    c2 = int(h2_hist[-1].get("n_contacts", 0))
    preds = check_hard_predicates(d0, m1, m2, mh1, mh2, tau0=tau0, eps_pred=eps_pred, gamma=0.10)
    if preds["latent_proximity"]:
        funnel.latent_ok += 1
    if preds["physical_reversal"]:
        funnel.physical_ok += 1
    if preds["predicted_blindness"]:
        funnel.blindness_ok += 1
    if preds["latent_proximity"] and preds["physical_reversal"]:
        funnel.latent_and_physical_ok += 1
    if preds["all_pass"]:
        funnel.all_three_predicates_ok += 1

    # Record bounded diagnostic distribution samples (cap 2000 for tiny JSON).
    if len(funnel.d0_samples) < 2000:
        funnel.d0_samples.append(float(d0))
        funnel.min_m_samples.append(float(min(m1, m2)))
        funnel.min_mhat_samples.append(float(min(mh1, mh2)))

    cand = WitnessCandidate(
        env_name=ad.env_name,
        method=method,
        anchor_seed=int(anchor["seed"]),
        h1_state=np.asarray(h1_hist[-1]["state"], dtype=np.float32).copy(),
        h2_state=np.asarray(h2_hist[-1]["state"], dtype=np.float32).copy(),
        goal_state=np.asarray(g_s, dtype=np.float32).copy(),
        u_actions=u_can,
        v_actions=v_can,
        d0=float(d0),
        j1_u=j1_u,
        j1_v=j1_v,
        j2_u=j2_u,
        j2_v=j2_v,
        jhat1_u=jh1_u,
        jhat1_v=jh1_v,
        jhat2_u=jh2_u,
        jhat2_v=jh2_v,
        m1=m1,
        m2=m2,
        mhat1=mh1,
        mhat2=mh2,
        score=score,
        t_div_frac=t_div_frac,
        category=_infer_category(ad, h1_hist[-1]["state"], h2_hist[-1]["state"], c1, c2),
        meta={
            "anchor_snap": anchor["snap"],
            "goal_key": anchor["goal_key"],
            "z_goal": anchor["z_goal"],
            "sfx1": sfx1.copy(),
            "sfx2": sfx2.copy(),
            "h1_hist": h1_hist,
            "h2_hist": h2_hist,
            "h1_acts": h1_acts.copy(),
            "h2_acts": h2_acts.copy(),
            "h1_snap": h1_snap,
            "h2_snap": h2_snap,
        },
    )
    if preds["all_pass"]:
        prov_pool.try_insert(cand, tau0=tau0)
    return cand


def _sample_partners_unique(
    active: list[np.ndarray],
    hof: HallOfFame,
    n_p: int,
    sample_rand_fn,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Select n_p partners: up to 4 active (no replacement) + 2 HoF + remaining random."""
    chosen: list[np.ndarray] = []
    if active:
        k_act = min(4, len(active))
        idxs = rng.choice(len(active), size=k_act, replace=False)
        chosen.extend(active[int(i)].copy() for i in idxs)
    chosen.extend(hof.sample(min(2, max(0, n_p - len(chosen))), rng))
    while len(chosen) < n_p:
        chosen.append(sample_rand_fn())
    return chosen[:n_p]


_VIT_MILESTONES: tuple[int, ...] = (1000, 2500, 5000, 10000)


def _record_vit_milestones(
    milestones: dict[str, dict[str, int]],
    ledger: ComputeLedger,
    funnel: DiagnosticFunnel,
    prov_pool: WitnessArchive,
) -> None:
    vit_now = int(ledger.cache_adjusted_vit_encodes)
    for thr in _VIT_MILESTONES:
        key = str(thr)
        if key not in milestones and vit_now >= thr:
            milestones[key] = {
                "atomic_interactions": int(funnel.atomic_interactions),
                "vit_encodes": vit_now,
                "all3": int(funnel.all_three_predicates_ok),
                "prov_cells": int(prov_pool.num_unique_cells()),
            }


def _safe_archive_tell(
    arch: Any,
    emit: Any,
    xs: Any,
    objs: np.ndarray,
    meas: np.ndarray,
    fallback_x0: np.ndarray,
    rebuild_emitter_fn: Any,
) -> Any:
    """Add batch to pyribs GridArchive and safely rebuild ES emitter on empty-archive restart."""
    info = arch.add(xs, objs, meas)
    try:
        emit.tell(xs, objs, meas, info)
        return emit
    except IndexError:
        if len(arch) == 0:
            return rebuild_emitter_fn(np.asarray(fallback_x0, dtype=np.float64))
        raise


def run_twin_qd_coev(
    ad: DinoWMAdapter,
    anchors: list[dict[str, Any]],
    tau0: float,
    eps_pred: float,
    budget_interactions: int,
    rng_seed: int = 0,
    n_p: int = 4,
    g_alt: int = 5,
    sfx_blocks: int = 2,
    alpha_mae: float = 0.05,
) -> dict[str, Any]:
    """Anchor-bound 2-population pyribs CMA-MAE coevolution with matched anchor schedule."""
    from ribs.archives import GridArchive
    from ribs.emitters import EvolutionStrategyEmitter

    ad.clear_cache()
    rng = np.random.default_rng(int(rng_seed) + 101)
    ledger = ComputeLedger()
    ledger.start_timer()
    funnel = DiagnosticFunnel()
    prov_pool = WitnessArchive(per_cell_cap=5)
    vit_milestones: dict[str, dict[str, int]] = {}

    dim_a = 2 * sfx_blocks * ad.action_dim
    dim_b = 2 * ad.block_horizon * ad.action_dim
    lo_a = np.tile(ad.action_low, 2 * sfx_blocks).astype(np.float64)
    hi_a = np.tile(ad.action_high, 2 * sfx_blocks).astype(np.float64)
    lo_b = np.tile(ad.action_low, 2 * ad.block_horizon).astype(np.float64)
    hi_b = np.tile(ad.action_high, 2 * ad.block_horizon).astype(np.float64)
    half_r = float(np.mean(0.5 * (ad.action_high - ad.action_low)))
    sigma0_a = 0.25 * half_r
    sigma0_b = 0.45 * half_r
    max_act_norm = float(np.linalg.norm(ad.action_high))

    n_anch = max(1, len(anchors))
    # Divide budget evenly per anchor in exact multiples of n_p so every candidate gets complete partner groups!
    per_anchor_raw = max(n_p * 2, budget_interactions // n_anch)
    opt_cells_a = 0
    opt_cells_b = 0
    used_total = 0

    for a_idx, anchor in enumerate(anchors):
        rem_budget = budget_interactions - used_total
        if rem_budget <= 0:
            break
        anc_budget = rem_budget if a_idx == n_anch - 1 else min(rem_budget, per_anchor_raw)
        half_a = anc_budget // 2
        half_b = anc_budget - half_a
        ua, ub = 0, 0

        arch_a = GridArchive(solution_dim=dim_a, dims=[8, 4], ranges=[(0.0, 1.0), (0.0, 1.0)], learning_rate=alpha_mae, threshold_min=-0.5, seed=int(rng_seed) + a_idx * 100 + 1)
        arch_b = GridArchive(solution_dim=dim_b, dims=[8, 4], ranges=[(0.0, max_act_norm), (0.0, max_act_norm)], learning_rate=alpha_mae, threshold_min=-2.0, seed=int(rng_seed) + a_idx * 100 + 2)
        emit_a_restarts = [0]
        emit_b_restarts = [0]

        def _make_emit_a(x0: np.ndarray) -> Any:
            emit_a_restarts[0] += 1
            return EvolutionStrategyEmitter(
                arch_a,
                x0=np.clip(np.asarray(x0, dtype=np.float64), lo_a, hi_a),
                sigma0=sigma0_a,
                ranker="imp",
                es="cma_es",
                bounds=np.stack([lo_a, hi_a], axis=1),
                batch_size=4,
                seed=int(rng_seed) + a_idx * 100 + 3 + emit_a_restarts[0] * 1009,
            )

        def _make_emit_b(x0: np.ndarray) -> Any:
            emit_b_restarts[0] += 1
            return EvolutionStrategyEmitter(
                arch_b,
                x0=np.clip(np.asarray(x0, dtype=np.float64), lo_b, hi_b),
                sigma0=sigma0_b,
                ranker="imp",
                es="cma_es",
                bounds=np.stack([lo_b, hi_b], axis=1),
                batch_size=4,
                seed=int(rng_seed) + a_idx * 100 + 4 + emit_b_restarts[0] * 1009,
            )

        emit_a = _make_emit_a(np.zeros(dim_a))
        emit_b = _make_emit_b(np.zeros(dim_b))

        hof_a = HallOfFame(cap=64)
        hof_b = HallOfFame(cap=64)
        for _ in range(8):
            hof_a.add(np.clip(rng.normal(0.0, 0.25 * (hi_a - lo_a), size=dim_a), lo_a, hi_a))
            hof_b.add(_sample_action_pair(rng, ad))
        active_a = [np.clip(rng.normal(0.0, 0.25 * (hi_a - lo_a), size=dim_a), lo_a, hi_a).astype(np.float64) for _ in range(6)]
        active_b = [_sample_action_pair(rng, ad).astype(np.float64) for _ in range(6)]

        gen = 0
        while (ua + ub) < anc_budget and used_total < budget_interactions:
            if ua >= half_a:
                upd_a = False
            elif ub >= half_b:
                upd_a = True
            else:
                upd_a = ((gen // max(1, g_alt)) % 2) == 0

            if upd_a:
                xs = emit_a.ask()
                objs, meas, valid_x = [], [], []
                gen_elites: list[tuple[bool, float, float, np.ndarray]] = []
                for va in xs:
                    if ua + n_p > half_a and ua > 0:
                        break
                    va_f = np.clip(np.asarray(va, dtype=np.float64), lo_a, hi_a)
                    pair = _construct_pair(ad, anchor, va_f, ledger, funnel, sfx_blocks=sfx_blocks)
                    if pair is None:
                        # Record infeasible solution below threshold_min (-0.5) so arch_a rejects insertion cleanly!
                        valid_x.append(va)
                        objs.append(-2.0)
                        meas.append([0.999, 0.999])
                        continue
                    s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0 = pair
                    d_ratio = d0 / max(tau0, 1e-8)
                    # Deterministic latent pre-screen at 1.5 * tau0.
                    if d0 > 1.5 * tau0:
                        funnel.prescreen_rejected += 1
                        valid_x.append(va)
                        objs.append(-0.5 - min(1.5, float(d_ratio) - 1.0))
                        meas.append([0.999, 0.999])
                        continue
                    partners = _sample_partners_unique(active_b, hof_b, n_p, lambda: _sample_action_pair(rng, ad), rng)
                    best_sc, best_tdiv = -2.0, 1.0
                    for vb in partners:
                        if used_total >= budget_interactions or ua >= half_a:
                            break
                        u, v = _unpack_action_pair(vb, ad)
                        c = _evaluate_atomic_tuple(
                            ad, anchor, s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0, u, v,
                            tau0=tau0, eps_pred=eps_pred, method="twin_qd_coev", ledger=ledger, prov_pool=prov_pool, funnel=funnel,
                        )
                        ua += 1
                        used_total += 1
                        _record_vit_milestones(vit_milestones, ledger, funnel, prov_pool)
                        if c.score > best_sc:
                            best_sc, best_tdiv = c.score, c.t_div_frac
                    sc_cl = float(np.clip(best_sc, -2.0, 2.0))
                    tdiv_cl = float(np.clip(best_tdiv, 0.0, 0.999))
                    valid_x.append(va)
                    is_feas = bool(d0 <= tau0)
                    if is_feas:
                        objs.append(sc_cl)
                        meas.append([float(np.clip(d_ratio, 0.0, 0.999)), tdiv_cl])
                    else:
                        # Keep smooth gradient toward d0 <= tau0 while blocking insertion into feasible arch_a!
                        objs.append(min(sc_cl, -0.51))
                        meas.append([0.999, tdiv_cl])
                    gen_elites.append((is_feas, sc_cl, -float(d0), va_f))
                if len(valid_x) == len(xs):
                    objs_a = np.asarray(objs, dtype=np.float64)
                    meas_a = np.asarray(meas, dtype=np.float64)
                    if gen_elites:
                        gen_elites.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                        fb_a = gen_elites[0][3]
                    else:
                        fb_a = np.zeros(dim_a, dtype=np.float64)
                    emit_a = _safe_archive_tell(arch_a, emit_a, xs, objs_a, meas_a, fb_a, _make_emit_a)
                elif ua >= half_a or ua + n_p > half_a:
                    ua = half_a  # close out partial tail cleanly
                if gen_elites:
                    gen_elites.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                    active_a = [x[3] for x in gen_elites[:2]] + active_a[:4]
                    if gen_elites[0][0] or (gen % 3 == 0):
                        hof_a.add(gen_elites[0][3])
            else:
                xs = emit_b.ask()
                objs, meas = [], []
                gen_elites_b: list[tuple[float, np.ndarray]] = []
                n_eval_b = 0
                for vb in xs:
                    if ub + n_p > half_b and ub > 0:
                        break
                    vb_f = np.clip(np.asarray(vb, dtype=np.float64), lo_b, hi_b)
                    u, v = _unpack_action_pair(vb_f, ad)
                    m_u = float(np.clip(np.mean(np.linalg.norm(u, axis=-1)), 0.0, max_act_norm - 1e-4))
                    m_v = float(np.clip(np.mean(np.linalg.norm(v, axis=-1)), 0.0, max_act_norm - 1e-4))
                    partners_a = _sample_partners_unique(active_a, hof_a, n_p, lambda: np.clip(rng.normal(0.0, 0.25 * (hi_a - lo_a), size=dim_a), lo_a, hi_a), rng)
                    best_sc = -2.0
                    for va in partners_a:
                        if used_total >= budget_interactions or ub >= half_b:
                            break
                        pair = _construct_pair(ad, anchor, va, ledger, funnel, sfx_blocks=sfx_blocks)
                        if pair is None:
                            continue
                        s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0 = pair
                        c = _evaluate_atomic_tuple(
                            ad, anchor, s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0, u, v,
                            tau0=tau0, eps_pred=eps_pred, method="twin_qd_coev", ledger=ledger, prov_pool=prov_pool, funnel=funnel,
                        )
                        ub += 1
                        used_total += 1
                        _record_vit_milestones(vit_milestones, ledger, funnel, prov_pool)
                        best_sc = max(best_sc, c.score)
                    sc_cl = float(np.clip(best_sc, -2.0, 2.0))
                    objs.append(sc_cl)
                    meas.append([m_u, m_v])
                    n_eval_b += 1
                    gen_elites_b.append((sc_cl, vb_f))
                if n_eval_b == len(xs):
                    objs_b = np.asarray(objs, dtype=np.float64)
                    meas_b = np.asarray(meas, dtype=np.float64)
                    if gen_elites_b:
                        gen_elites_b.sort(key=lambda x: -x[0])
                        fb_b = gen_elites_b[0][1]
                    else:
                        fb_b = np.zeros(dim_b, dtype=np.float64)
                    emit_b = _safe_archive_tell(arch_b, emit_b, xs, objs_b, meas_b, fb_b, _make_emit_b)
                elif ub >= half_b or ub + n_p > half_b:
                    ub = half_b
                if gen_elites_b:
                    gen_elites_b.sort(key=lambda x: -x[0])
                    active_b = [x[1] for x in gen_elites_b[:2]] + active_b[:4]
                    if gen % 3 == 0:
                        hof_b.add(gen_elites_b[0][1])
            gen += 1
            if gen > 300:
                break

        opt_cells_a += len(arch_a)
        opt_cells_b += len(arch_b)

    funnel.provisional_unique_cells = prov_pool.num_unique_cells()
    ledger.stop_timer()
    return {
        "method": "twin_qd_coev",
        "prov_pool": prov_pool,
        "funnel": funnel,
        "ledger": ledger,
        "opt_archive_a_cells": opt_cells_a,
        "opt_archive_b_cells": opt_cells_b,
        "vit_milestones": vit_milestones,
    }


def run_joint_cem(
    ad: DinoWMAdapter,
    anchors: list[dict[str, Any]],
    tau0: float,
    eps_pred: float,
    budget_interactions: int,
    rng_seed: int = 0,
    sfx_blocks: int = 2,
) -> dict[str, Any]:
    """Anchor-bound Joint CEM (separate Gaussian per shared anchor so elites never mix tasks!)."""
    ad.clear_cache()
    rng = np.random.default_rng(int(rng_seed) + 202)
    ledger = ComputeLedger()
    ledger.start_timer()
    funnel = DiagnosticFunnel()
    prov_pool = WitnessArchive(per_cell_cap=5)
    vit_milestones: dict[str, dict[str, int]] = {}

    dim_a = 2 * sfx_blocks * ad.action_dim
    dim_b = 2 * ad.block_horizon * ad.action_dim
    lo = np.concatenate([np.tile(ad.action_low, 2 * sfx_blocks), np.tile(ad.action_low, 2 * ad.block_horizon)]).astype(np.float64)
    hi = np.concatenate([np.tile(ad.action_high, 2 * sfx_blocks), np.tile(ad.action_high, 2 * ad.block_horizon)]).astype(np.float64)

    n_anch = max(1, len(anchors))
    per_anchor = max(8, budget_interactions // n_anch)
    used_total = 0

    for a_idx, anchor in enumerate(anchors):
        rem = budget_interactions - used_total
        if rem <= 0:
            break
        anc_budget = rem if a_idx == n_anch - 1 else min(rem, per_anchor)
        mu = np.zeros(dim_a + dim_b, dtype=np.float64)
        sig = 0.5 * (hi - lo)
        used_a = 0
        while used_a < anc_budget and used_total < budget_interactions:
            k = min(16, anc_budget - used_a, budget_interactions - used_total)
            vecs = np.clip(mu[None, :] + sig[None, :] * rng.normal(size=(k, dim_a + dim_b)), lo, hi)
            scores, ok_vecs = [], []
            for row in vecs:
                pair = _construct_pair(ad, anchor, row[:dim_a], ledger, funnel, sfx_blocks=sfx_blocks)
                if pair is None:
                    continue
                s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0 = pair
                u, v = _unpack_action_pair(row[dim_a:], ad)
                c = _evaluate_atomic_tuple(
                    ad, anchor, s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0, u, v,
                    tau0=tau0, eps_pred=eps_pred, method="joint_cem", ledger=ledger, prov_pool=prov_pool, funnel=funnel,
                )
                scores.append(c.score)
                ok_vecs.append(row)
                used_a += 1
                used_total += 1
                _record_vit_milestones(vit_milestones, ledger, funnel, prov_pool)
            if len(scores) >= 4:
                el_i = np.argsort(scores)[-max(2, len(scores) // 4) :]
                elites = np.stack([ok_vecs[i] for i in el_i], axis=0)
                mu = 0.6 * mu + 0.4 * elites.mean(axis=0)
                sig = np.maximum(elites.std(axis=0), 0.08)

    funnel.provisional_unique_cells = prov_pool.num_unique_cells()
    ledger.stop_timer()
    return {"method": "joint_cem", "prov_pool": prov_pool, "funnel": funnel, "ledger": ledger, "vit_milestones": vit_milestones}


def run_alt_br_cmaes(
    ad: DinoWMAdapter,
    anchors: list[dict[str, Any]],
    tau0: float,
    eps_pred: float,
    budget_interactions: int,
    rng_seed: int = 0,
    sfx_blocks: int = 2,
) -> dict[str, Any]:
    """Bounded Alternating Best-Response CMA-ES across ALL shared anchors cleanly."""
    import cma

    ad.clear_cache()
    rng = np.random.default_rng(int(rng_seed) + 303)
    ledger = ComputeLedger()
    ledger.start_timer()
    funnel = DiagnosticFunnel()
    prov_pool = WitnessArchive(per_cell_cap=5)
    vit_milestones: dict[str, dict[str, int]] = {}

    lo_a = np.tile(ad.action_low, 2 * sfx_blocks).tolist()
    hi_a = np.tile(ad.action_high, 2 * sfx_blocks).tolist()
    lo_b = np.tile(ad.action_low, 2 * ad.block_horizon).tolist()
    hi_b = np.tile(ad.action_high, 2 * ad.block_horizon).tolist()
    half_r = float(np.mean(0.5 * (ad.action_high - ad.action_low)))

    n_anch = max(1, len(anchors))
    per_anchor = max(12, budget_interactions // n_anch)
    used_total = 0

    for a_idx, anchor in enumerate(anchors):
        rem = budget_interactions - used_total
        if rem <= 0:
            break
        anc_budget = rem if a_idx == n_anch - 1 else min(rem, per_anchor)
        cur_va = _sample_suffix_pair(rng, ad, sfx_blocks=sfx_blocks).astype(np.float64)
        cur_vb = _sample_action_pair(rng, ad).astype(np.float64)
        used_a = 0
        phase = 0
        while used_a < anc_budget and used_total < budget_interactions:
            if phase % 2 == 0:
                pair = _construct_pair(ad, anchor, cur_va, ledger, funnel, sfx_blocks=sfx_blocks)
                if pair is None:
                    cur_va = _sample_suffix_pair(rng, ad, sfx_blocks=sfx_blocks).astype(np.float64)
                    phase += 1
                    continue
                s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0 = pair
                es = cma.CMAEvolutionStrategy(cur_vb, 0.4 * half_r, {"seed": int(rng_seed + a_idx * 97 + phase * 17 + 1), "verbose": -9, "popsize": 6, "bounds": [lo_b, hi_b]})
                best_sc, best_x = -1e9, cur_vb
                for _ in range(3):
                    if used_a >= anc_budget or used_total >= budget_interactions:
                        break
                    xs = es.ask()
                    fits = []
                    for x in xs:
                        if used_a >= anc_budget or used_total >= budget_interactions:
                            break
                        u, v = _unpack_action_pair(x, ad)
                        c = _evaluate_atomic_tuple(
                            ad, anchor, s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0, u, v,
                            tau0=tau0, eps_pred=eps_pred, method="alt_br_cmaes", ledger=ledger, prov_pool=prov_pool, funnel=funnel,
                        )
                        fits.append(-c.score)
                        used_a += 1
                        used_total += 1
                        _record_vit_milestones(vit_milestones, ledger, funnel, prov_pool)
                        if c.score > best_sc:
                            best_sc, best_x = c.score, np.asarray(x, dtype=np.float64)
                    if len(fits) == len(xs):
                        es.tell(xs, fits)
                cur_vb = best_x
            else:
                u, v = _unpack_action_pair(cur_vb, ad)
                es = cma.CMAEvolutionStrategy(cur_va, 0.4 * half_r, {"seed": int(rng_seed + a_idx * 97 + phase * 17 + 2), "verbose": -9, "popsize": 6, "bounds": [lo_a, hi_a]})
                best_sc, best_x = -1e9, cur_va
                for _ in range(3):
                    if used_a >= anc_budget or used_total >= budget_interactions:
                        break
                    xs = es.ask()
                    fits = []
                    for x in xs:
                        if used_a >= anc_budget or used_total >= budget_interactions:
                            break
                        pair = _construct_pair(ad, anchor, x, ledger, funnel, sfx_blocks=sfx_blocks)
                        if pair is None:
                            fits.append(10.0)
                            continue
                        s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0 = pair
                        c = _evaluate_atomic_tuple(
                            ad, anchor, s1, s2, h1_hist, h1_acts, h1_snap, h2_hist, h2_acts, h2_snap, z1, z2, d0, u, v,
                            tau0=tau0, eps_pred=eps_pred, method="alt_br_cmaes", ledger=ledger, prov_pool=prov_pool, funnel=funnel,
                        )
                        fits.append(-c.score)
                        used_a += 1
                        used_total += 1
                        _record_vit_milestones(vit_milestones, ledger, funnel, prov_pool)
                        if c.score > best_sc:
                            best_sc, best_x = c.score, np.asarray(x, dtype=np.float64)
                    if len(fits) == len(xs):
                        es.tell(xs, fits)
                cur_va = best_x
            phase += 1

    funnel.provisional_unique_cells = prov_pool.num_unique_cells()
    ledger.stop_timer()
    return {"method": "alt_br_cmaes", "prov_pool": prov_pool, "funnel": funnel, "ledger": ledger, "vit_milestones": vit_milestones}


def run_natural_nn_opt(
    ad: DinoWMAdapter,
    anchors: list[dict[str, Any]],
    tau0: float,
    eps_pred: float,
    budget_interactions: int,
    rng_seed: int = 0,
    sfx_blocks: int = 2,
) -> dict[str, Any]:
    """Same-anchor natural nearest-neighbor retrieval + REAL CMA-ES action optimization (M10/M11/M29)."""
    import cma

    ad.clear_cache()
    rng = np.random.default_rng(int(rng_seed) + 404)
    ledger = ComputeLedger()
    ledger.start_timer()
    funnel = DiagnosticFunnel()
    prov_pool = WitnessArchive(per_cell_cap=5)
    vit_milestones: dict[str, dict[str, int]] = {}

    lo_b = np.tile(ad.action_low, 2 * ad.block_horizon).tolist()
    hi_b = np.tile(ad.action_high, 2 * ad.block_horizon).tolist()
    n_anch = max(1, len(anchors))
    per_anchor = max(12, budget_interactions // n_anch)
    used_total = 0

    for a_idx, anchor in enumerate(anchors):
        rem = budget_interactions - used_total
        if rem <= 0:
            break
        anc_budget = rem if a_idx == n_anch - 1 else min(rem, per_anchor)
        gk = anchor["goal_key"]
        # Build natural rollout pool on THIS anchor & goal (zero target overlay mismatch!).
        pool_n = 16
        sfxs, hists, hacts, snaps = [], [], [], []
        for _ in range(pool_n):
            sfx = rng.uniform(ad.action_low, ad.action_high, size=(sfx_blocks, ad.action_dim)).astype(np.float32)
            h, ha, sn = ad.build_history_obs(anchor["snap"], sfx, ledger=ledger)
            funnel.constructed_pairs += 1
            if ad.is_valid_state(sn):
                sfxs.append(sfx)
                hists.append(h)
                hacts.append(ha)
                snaps.append(sn)
            else:
                funnel.invalid_physics += 1
        if len(hists) < 2:
            continue
        zs = ad.encode_obs_batch(hists, ledger=ledger, goal_keys=[gk] * len(hists))
        # Deduplicated unordered nearest-neighbor pairs by full-context latent_distance.
        pair_dists = []
        seen_pairs: set[tuple[int, int]] = set()
        for i in range(len(hists)):
            zi = {"visual": zs["visual"][i : i + 1].expand(len(hists), -1, -1, -1), "proprio": zs["proprio"][i : i + 1].expand(len(hists), -1, -1)}
            di = ad.latent_distance(zi, zs)
            di[i] = np.inf
            j = int(np.argmin(di))
            key = (min(i, j), max(i, j))
            if key not in seen_pairs:
                seen_pairs.add(key)
                pair_dists.append((float(di[j]), key[0], key[1]))
        pair_dists.sort(key=lambda x: x[0])

        used_a = 0
        for p_idx, (d0, i, j) in enumerate(pair_dists):
            if used_a >= anc_budget or used_total >= budget_interactions:
                break
            z1 = {"visual": zs["visual"][i : i + 1], "proprio": zs["proprio"][i : i + 1]}
            z2 = {"visual": zs["visual"][j : j + 1], "proprio": zs["proprio"][j : j + 1]}
            x0 = _sample_action_pair(rng, ad).astype(np.float64)
            half_r = float(np.mean(0.5 * (ad.action_high - ad.action_low)))
            es = cma.CMAEvolutionStrategy(x0, 0.45 * half_r, {"seed": int(rng_seed + a_idx * 53 + p_idx * 13), "verbose": -9, "popsize": 6, "bounds": [lo_b, hi_b]})
            for _ in range(3):
                if used_a >= anc_budget or used_total >= budget_interactions:
                    break
                xs = es.ask()
                fits = []
                for x in xs:
                    if used_a >= anc_budget or used_total >= budget_interactions:
                        break
                    u, v = _unpack_action_pair(x, ad)
                    c = _evaluate_atomic_tuple(
                        ad, anchor, sfxs[i], sfxs[j], hists[i], hacts[i], snaps[i], hists[j], hacts[j], snaps[j],
                        z1, z2, d0, u, v, tau0=tau0, eps_pred=eps_pred, method="natural_nn_opt",
                        ledger=ledger, prov_pool=prov_pool, funnel=funnel,
                    )
                    fits.append(-c.score)
                    used_a += 1
                    used_total += 1
                    _record_vit_milestones(vit_milestones, ledger, funnel, prov_pool)
                if len(fits) == len(xs):
                    es.tell(xs, fits)

    funnel.provisional_unique_cells = prov_pool.num_unique_cells()
    ledger.stop_timer()
    return {"method": "natural_nn_opt", "prov_pool": prov_pool, "funnel": funnel, "ledger": ledger, "vit_milestones": vit_milestones}


def confirm_witness_robustness_and_regret(
    ad: DinoWMAdapter,
    cand: WitnessCandidate,
    tau0: float,
    eps_pred: float,
    m_rep: int = 20,
    n_regret_pop: int = 6,
    n_regret_gens: int = 3,
    rng_seed: int = 0,
    ledger: ComputeLedger | None = None,
) -> dict[str, Any]:
    """Full-predicate perturbation replay (ViT re-encode!) + nested CMA-ES regret challengers (P0.7 & P0.8)."""
    import cma

    anchor_snap = cand.meta["anchor_snap"]
    goal_key = cand.meta["goal_key"]
    zg = {"visual": cand.meta["z_goal"]["visual"].to(ad.device), "proprio": cand.meta["z_goal"]["proprio"].to(ad.device)}
    sfx1 = cand.meta["sfx1"]
    sfx2 = cand.meta["sfx2"]
    h1_snap = cand.meta["h1_snap"]
    h2_snap = cand.meta["h2_snap"]
    g_s = cand.goal_state

    half_r = float(np.mean(0.5 * (ad.action_high - ad.action_low)))
    rep_sigma = 0.04 * half_r

    def _run_full_predicate_replay(n_trials: int, seed_offset: int) -> tuple[int, tuple[float, float]]:
        rr = np.random.default_rng(int(rng_seed) + seed_offset + cand.anchor_seed * 17)
        hits = 0
        for _ in range(n_trials):
            # Perturb suffix actions proportionally to action half-range (guaranteed valid k-frame histories!).
            p_sfx1 = np.clip(sfx1 + rr.normal(0.0, rep_sigma, size=sfx1.shape).astype(np.float32), ad.action_low, ad.action_high)
            p_sfx2 = np.clip(sfx2 + rr.normal(0.0, rep_sigma, size=sfx2.shape).astype(np.float32), ad.action_low, ad.action_high)
            h1p, ha1p, sn1p = ad.build_history_obs(anchor_snap, p_sfx1, ledger=ledger)
            h2p, ha2p, sn2p = ad.build_history_obs(anchor_snap, p_sfx2, ledger=ledger)
            if not (ad.is_valid_state(sn1p) and ad.is_valid_state(sn2p)):
                continue
            zp = ad.encode_obs_batch([h1p, h2p], ledger=ledger, use_cache=False, goal_keys=[goal_key, goal_key])
            z1p = {"visual": zp["visual"][0:1], "proprio": zp["proprio"][0:1]}
            z2p = {"visual": zp["visual"][1:2], "proprio": zp["proprio"][1:2]}
            d0p = float(ad.latent_distance(z1p, z2p)[0])
            uv = np.stack([cand.u_actions, cand.v_actions], axis=0)
            jh1p, _ = ad.predict_final_return_batch(z1p, zg, uv, hist_actions=ha1p if ad.num_hist > 1 else None, ledger=ledger)
            jh2p, _ = ad.predict_final_return_batch(z2p, zg, uv, hist_actions=ha2p if ad.num_hist > 1 else None, ledger=ledger)

            o1u, _, _ = ad.rollout_blocks(sn1p, cand.u_actions, ledger=ledger)
            o1v, _, _ = ad.rollout_blocks(sn1p, cand.v_actions, ledger=ledger)
            o2u, _, _ = ad.rollout_blocks(sn2p, cand.u_actions, ledger=ledger)
            o2v, _, _ = ad.rollout_blocks(sn2p, cand.v_actions, ledger=ledger)
            m1p = ad.compute_return(o1u[-1]["state"], g_s) - ad.compute_return(o1v[-1]["state"], g_s)
            m2p = ad.compute_return(o2v[-1]["state"], g_s) - ad.compute_return(o2u[-1]["state"], g_s)
            mh1p = float(jh1p[0] - jh1p[1])
            mh2p = float(jh2p[1] - jh2p[0])
            if check_hard_predicates(d0p, m1p, m2p, mh1p, mh2p, tau0=tau0, eps_pred=eps_pred, gamma=0.10)["all_pass"]:
                hits += 1
        return hits, wilson_ci_95(hits, n_trials)

    hits1, ci1 = _run_full_predicate_replay(m_rep, 1001)
    hits2, ci2 = _run_full_predicate_replay(m_rep, 9001)

    lo_seq = np.tile(ad.action_low, ad.block_horizon).tolist()
    hi_seq = np.tile(ad.action_high, ad.block_horizon).tolist()

    def _eval_seq(snap: dict[str, Any], seq: np.ndarray) -> float:
        o, _, _ = ad.rollout_blocks(snap, seq, ledger=ledger)
        return ad.compute_return(o[-1]["state"], g_s)

    def _opt_v(snap: dict[str, Any], seed_seq: np.ndarray, s_off: int) -> tuple[float, np.ndarray]:
        best_j = _eval_seq(snap, seed_seq)
        best_w = seed_seq.copy()
        es = cma.CMAEvolutionStrategy(seed_seq.reshape(-1).tolist(), 0.35 * half_r, {"seed": int(rng_seed + s_off + cand.anchor_seed), "verbose": -9, "popsize": n_regret_pop, "bounds": [lo_seq, hi_seq]})
        for _ in range(n_regret_gens):
            xs = es.ask()
            fits = []
            for x in xs:
                w = np.clip(np.asarray(x, dtype=np.float32).reshape(ad.block_horizon, ad.action_dim), ad.action_low, ad.action_high)
                j = _eval_seq(snap, w)
                fits.append(-j)
                if j > best_j:
                    best_j, best_w = j, w.copy()
            es.tell(xs, fits)
        return float(best_j), best_w

    # 1. Independently freeze V1, V2 via CMA-ES.
    v1, w_v1 = _opt_v(h1_snap, cand.u_actions, 3001)
    v2, w_v2 = _opt_v(h2_snap, cand.v_actions, 4001)

    # 2. Nested shared-action library ALWAYS includes {u, v, w_v1, w_v2} + CMA-ES challenger minimizing max(V1-J1, V2-J2).
    shared_seqs = [cand.u_actions.copy(), cand.v_actions.copy(), w_v1.copy(), w_v2.copy()]
    j1_sh = [_eval_seq(h1_snap, w) for w in shared_seqs]
    j2_sh = [_eval_seq(h2_snap, w) for w in shared_seqs]
    v1 = max(v1, max(j1_sh))
    v2 = max(v2, max(j2_sh))

    es_sh = cma.CMAEvolutionStrategy(((cand.u_actions + cand.v_actions) * 0.5).reshape(-1).tolist(), 0.4 * half_r, {"seed": int(rng_seed + 5001 + cand.anchor_seed), "verbose": -9, "popsize": n_regret_pop, "bounds": [lo_seq, hi_seq]})
    for _ in range(n_regret_gens):
        xs = es_sh.ask()
        fits = []
        for x in xs:
            w = np.clip(np.asarray(x, dtype=np.float32).reshape(ad.block_horizon, ad.action_dim), ad.action_low, ad.action_high)
            j1 = _eval_seq(h1_snap, w)
            j2 = _eval_seq(h2_snap, w)
            v1 = max(v1, j1)
            v2 = max(v2, j2)
            shared_seqs.append(w.copy())
            j1_sh.append(j1)
            j2_sh.append(j2)
            fits.append(max(v1 - j1, v2 - j2))
        es_sh.tell(xs, fits)

    r_shared, sh_idx = compute_minimax_regret_from_matrix(v1, v2, np.asarray(j1_sh), np.asarray(j2_sh))
    w_shared = shared_seqs[sh_idx]

    # 3. Closed-loop first-block regret R_first using NESTED continuations (guarantees 0 <= R_first <= R_shared!).
    rr_f = np.random.default_rng(int(rng_seed) + 6001 + cand.anchor_seed)
    first_pool: list[np.ndarray] = [cand.u_actions[0].copy(), cand.v_actions[0].copy(), w_v1[0].copy(), w_v2[0].copy(), w_shared[0].copy()]
    for _ in range(4):
        first_pool.append(rr_f.uniform(ad.action_low, ad.action_high, size=ad.action_dim).astype(np.float32))

    # Build nested continuation suffixes from full library.
    cont_len = max(0, ad.block_horizon - 1)
    q1_vals, q2_vals = [], []
    # Also compute exact Q_i(u[0]) and Q_i(v[0]) for Stage-2 risk labels!
    q_map: dict[str, float] = {}
    for b_idx, b0 in enumerate(first_pool):
        if cont_len == 0:
            q1_b = _eval_seq(h1_snap, b0[None, :])
            q2_b = _eval_seq(h2_snap, b0[None, :])
        else:
            cont_cands = [w[1:].copy() for w in (cand.u_actions, cand.v_actions, w_v1, w_v2, w_shared)]
            for _ in range(2):
                cont_cands.append(rr_f.uniform(ad.action_low, ad.action_high, size=(cont_len, ad.action_dim)).astype(np.float32))
            q1_b, q2_b = -1e9, -1e9
            for cont in cont_cands:
                seq = np.vstack([b0[None, :], cont])
                j1 = _eval_seq(h1_snap, seq)
                j2 = _eval_seq(h2_snap, seq)
                q1_b = max(q1_b, j1)
                q2_b = max(q2_b, j2)
        v1 = max(v1, q1_b)
        v2 = max(v2, q2_b)
        q1_vals.append(q1_b)
        q2_vals.append(q2_b)
        if b_idx == 0:
            q_map["Q1_u"], q_map["Q2_u"] = float(q1_b), float(q2_b)
        elif b_idx == 1:
            q_map["Q1_v"], q_map["Q2_v"] = float(q1_b), float(q2_b)

    # Recompute R_shared against finalized frozen (v1, v2).
    # For every w in shared_seqs, playing w[0] then w[1:] is a feasible closed-loop policy,
    # so Q_i(w[0]) >= J_i(w). Taking the union guarantees 0 <= R_first <= R_shared even when
    # step 3 raises v1 or v2 and shifts the minimizing sequence w' in shared_seqs.
    r_shared, _ = compute_minimax_regret_from_matrix(v1, v2, np.asarray(j1_sh), np.asarray(j2_sh))
    r_first, _ = compute_minimax_regret_from_matrix(
        v1, v2, np.asarray(q1_vals + j1_sh), np.asarray(q2_vals + j2_sh)
    )
    assert r_first <= r_shared + 1e-6, f"Nested regret violated: R_first={r_first} > R_shared={r_shared}"
    r_first = min(r_first, r_shared)

    min_hits = int(math.ceil(0.8 * m_rep))
    p1_ok = hits1 >= min_hits
    p2_ok = hits2 >= min_hits
    sh_ok = r_shared >= 0.08
    fi_ok = r_first >= 0.05
    return {
        "confirmed": bool(p1_ok and p2_ok and sh_ok and fi_ok),
        "primary_replay_pass": bool(p1_ok),
        "fresh_replay_pass": bool(p2_ok),
        "shared_regret_pass": bool(sh_ok),
        "first_block_regret_pass": bool(fi_ok),
        "hits_primary": int(hits1),
        "ci_primary": list(ci1),
        "hits_fresh": int(hits2),
        "ci_fresh": list(ci2),
        "V1": float(v1),
        "V2": float(v2),
        "R_shared": float(r_shared),
        "R_first": float(r_first),
        **q_map,
    }
