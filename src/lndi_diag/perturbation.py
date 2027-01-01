"""Shared local-perturbation calibration and confirmation utilities (Plan v2.1).

Replaces the duplicated all-prefix 0.08 Gaussian perturbation in Step 1 and Step 3A
with a single outcome-blind-calibrated last-executed-block perturbation helper.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch

from lndi_diag.accounting import LndiComputeLedger
from lndi_diag.env_adapter import LndiDinoWMAdapter, deserialize_snap
from lndi_diag.stats import (
    WM_RANKING_CATEGORIES,
    classify_wm_ranking,
    is_wm_ranking_failure_strict,
    wilson_ci_95,
)


def _as_snap(obj: dict[str, Any]) -> dict[str, Any]:
    """Accept either serialized JSON snap dicts or live deserialized snap dicts."""
    if not isinstance(obj, dict):
        return obj
    if obj.get("env") == "pusht" and isinstance(obj.get("goal_pose"), list):
        return deserialize_snap(obj)
    if obj.get("env") == "wall" and isinstance(obj.get("dot_pos"), list):
        return deserialize_snap(obj)
    return obj


def _as_prefix_array(prefix: Any, action_dim: int) -> np.ndarray:
    arr = np.asarray(prefix, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, int(action_dim)), dtype=np.float32)
    return arr.reshape(-1, int(action_dim)).copy()


def _perturb_prefix_detail(
    prefix_actions: np.ndarray,
    rng: np.random.Generator,
    sigma: np.ndarray,
    action_low: np.ndarray | float,
    action_high: np.ndarray | float,
    pert_mode: str = "last_block",
    boundary_tol: float = 1e-4,
) -> tuple[np.ndarray, bool, bool]:
    """Return (perturbed_prefix, any_clipped, interior_clipped).

    `interior_clipped` only flags clipping on coordinates that were NOT already
    saturated within `boundary_tol` of [action_low, action_high].
    """
    if prefix_actions.size == 0:
        return prefix_actions.copy(), False, False
    lo = np.asarray(action_low, dtype=np.float64)
    hi = np.asarray(action_high, dtype=np.float64)
    out = prefix_actions.copy()
    if pert_mode == "last_block":
        base = out[-1].astype(np.float64)
        raw = base + rng.normal(0.0, sigma, size=base.shape)
        clip_mask = (raw < lo) | (raw > hi)
        interior_mask = (base > lo + boundary_tol) & (base < hi - boundary_tol)
        out[-1] = np.clip(raw, lo, hi).astype(np.float32)
        return out, bool(np.any(clip_mask)), bool(np.any(clip_mask & interior_mask))
    if pert_mode == "all_prefix":
        base = out.astype(np.float64)
        raw = base + rng.normal(0.0, sigma, size=base.shape)
        clip_mask = (raw < lo) | (raw > hi)
        interior_mask = (base > lo + boundary_tol) & (base < hi - boundary_tol)
        return np.clip(raw, lo, hi).astype(np.float32), bool(np.any(clip_mask)), bool(np.any(clip_mask & interior_mask))
    raise ValueError(f"Unsupported pert_mode={pert_mode!r}; expected 'last_block' or 'all_prefix'.")


def _perturb_prefix(
    prefix_actions: np.ndarray,
    rng: np.random.Generator,
    sigma: np.ndarray,
    action_low: np.ndarray | float,
    action_high: np.ndarray | float,
    pert_mode: str = "last_block",
) -> tuple[np.ndarray, bool]:
    """Return perturbed copy of prefix_actions and whether any coordinate clipped."""
    out, clipped, _ = _perturb_prefix_detail(
        prefix_actions, rng, sigma, action_low, action_high, pert_mode=pert_mode
    )
    return out, clipped


def _replay_nominal_state(
    adapter: LndiDinoWMAdapter,
    init_snap: dict[str, Any],
    prefix_actions: np.ndarray,
    use_prefix_replay: bool = True,
    ledger: LndiComputeLedger | None = None,
) -> tuple[np.ndarray, int]:
    """Replay unperturbed prefix deterministically from init_snap and return (obs_state, max_contacts)."""
    if use_prefix_replay:
        adapter.load_state_fast(init_snap, ledger=ledger)
        if ledger is not None:
            ledger.add(prefix_replays=1)
        max_c = 0
        for b in range(prefix_actions.shape[0]):
            act = np.clip(prefix_actions[b], adapter.action_low, adapter.action_high)
            for _ in range(adapter.frameskip):
                _, nc = adapter.step_physics_only(act)
                if nc > max_c:
                    max_c = nc
            if ledger is not None:
                ledger.add(physics_only_transitions=adapter.frameskip)
        return adapter.get_current_obs_state().copy(), int(max_c)
    adapter.load_state_fast(init_snap, ledger=ledger)
    return adapter.get_current_obs_state().copy(), 0


def calibrate_local_perturbation_sigma(
    adapter: LndiDinoWMAdapter,
    calib_records: Sequence[dict[str, Any]],
    candidate_sigmas: Sequence[float] = (0.005, 0.010, 0.015, 0.020),
    max_disp_ratio: float = 0.07,
    max_clip_rate: float = 0.05,
    n_probes: int = 32,
    reps: int = 6,
    seed: int = 2027,
    use_prefix_replay: bool = True,
    ledger: LndiComputeLedger | None = None,
) -> dict[str, Any]:
    """Outcome-blind calibration of last-block perturbation sigma strictly on B_cal.

    Selects the largest candidate sigma_frac whose median realized displacement divided
    by natural one-block displacement <= max_disp_ratio AND interior_clip_rate <= max_clip_rate
    (ignoring coordinates already saturated at [action_low, action_high]).
    Never inspects reversals, WM scores, proximity retention, or Gate 1 outcomes.
    """
    sigmas = [float(s) for s in candidate_sigmas]
    if not sigmas or any(s <= 0.0 for s in sigmas):
        raise ValueError(f"candidate_sigmas must be positive and non-empty, got {candidate_sigmas!r}")

    eligible = []
    for rec in calib_records:
        pfx = _as_prefix_array(rec.get("prefix_actions", []), adapter.action_dim)
        if pfx.shape[0] >= 1:
            eligible.append((rec, pfx))

    if not eligible:
        return {
            "selected_sigma_frac": float(min(sigmas)),
            "pert_mode": "last_block",
            "max_disp_ratio_rule": float(max_disp_ratio),
            "max_clip_rate_rule": float(max_clip_rate),
            "n_probes": 0,
            "reps_per_probe": int(reps),
            "zero_noise_parity_max_err": 0.0,
            "zero_noise_parity_ok": True,
            "candidates": [],
        }

    rng = np.random.default_rng(int(seed) + (11 if adapter.env_name == "pusht" else 29))
    pick_n = min(len(eligible), int(n_probes))
    chosen_idxs = rng.choice(len(eligible), size=pick_n, replace=False)

    # Precompute unperturbed nominal state, natural one-block displacement, and parity error.
    probes: list[tuple[dict[str, Any], np.ndarray, np.ndarray, float, bool]] = []
    max_parity_err = 0.0
    # Perturbation of prefix_actions MUST always replay deterministically from init_snap!
    replay_pfx = True
    for idx in chosen_idxs:
        rec, pfx = eligible[int(idx)]
        init_s = _as_snap(rec["init_snap"])
        st_nom, c_nom = _replay_nominal_state(adapter, init_s, pfx, use_prefix_replay=replay_pfx, ledger=ledger)
        if "cur_state" in rec and rec["cur_state"] is not None:
            perr = float(adapter.physical_state_distance(st_nom, np.asarray(rec["cur_state"], dtype=np.float64)))
            if perr > max_parity_err:
                max_parity_err = perr
        st_prev, _ = _replay_nominal_state(adapter, init_s, pfx[:-1], use_prefix_replay=replay_pfx, ledger=ledger)
        d_nat = float(adapter.physical_state_distance(st_prev, st_nom))
        probes.append((init_s, pfx, st_nom, max(d_nat, 1e-6), bool(c_nom > 0)))

    lo_arr = np.asarray(adapter.action_low, dtype=np.float64)
    hi_arr = np.asarray(adapter.action_high, dtype=np.float64)
    span = hi_arr - lo_arr
    cand_reports: list[dict[str, Any]] = []
    feasible: list[float] = []

    for sf in sorted(sigmas):
        sigma = float(sf) * span
        crng = np.random.default_rng(int(seed * 31 + round(sf * 100000)))
        disps: list[float] = []
        ratios: list[float] = []
        n_clip = 0
        n_int_clip = 0
        n_cflip = 0
        n_tot = 0
        for init_s, pfx, st_nom, d_nat, had_c_nom in probes:
            for _ in range(int(reps)):
                p_pert, clipped, int_clipped = _perturb_prefix_detail(
                    pfx, crng, sigma, lo_arr, hi_arr, pert_mode="last_block"
                )
                st_p, c_p = _replay_nominal_state(
                    adapter, init_s, p_pert, use_prefix_replay=replay_pfx, ledger=ledger
                )
                d_val = float(adapter.physical_state_distance(st_nom, st_p))
                disps.append(d_val)
                ratios.append(d_val / d_nat)
                if clipped:
                    n_clip += 1
                if int_clipped:
                    n_int_clip += 1
                if bool(c_p > 0) != had_c_nom:
                    n_cflip += 1
                n_tot += 1

        med_disp = float(np.median(disps)) if disps else 0.0
        med_ratio = float(np.median(ratios)) if ratios else 0.0
        clip_rate = float(n_clip / max(1, n_tot))
        int_clip_rate = float(n_int_clip / max(1, n_tot))
        cflip_rate = float(n_cflip / max(1, n_tot))
        ok = bool(med_ratio <= float(max_disp_ratio) and int_clip_rate <= float(max_clip_rate))
        if ok:
            feasible.append(float(sf))
        cand_reports.append({
            "sigma_frac": float(sf),
            "median_disp": med_disp,
            "median_disp_ratio": med_ratio,
            "clip_rate": clip_rate,
            "interior_clip_rate": int_clip_rate,
            "contact_flip_rate": cflip_rate,
            "satisfies_rule": ok,
        })

    selected = max(feasible) if feasible else min(sigmas)
    return {
        "selected_sigma_frac": float(selected),
        "pert_mode": "last_block",
        "max_disp_ratio_rule": float(max_disp_ratio),
        "max_clip_rate_rule": float(max_clip_rate),
        "n_probes": int(pick_n),
        "reps_per_probe": int(reps),
        "zero_noise_parity_max_err": float(max_parity_err),
        "zero_noise_parity_ok": bool(max_parity_err <= 1e-3),
        "candidates": cand_reports,
    }


def confirm_pair_local_perturbations(
    adapter: LndiDinoWMAdapter,
    r1: dict[str, Any],
    r2: dict[str, Any],
    u_plan: np.ndarray,
    v_plan: np.ndarray,
    goal_state: np.ndarray,
    zg: dict[str, torch.Tensor],
    tau_p5_obs: float,
    tau_p10_obs: float,
    tau_p5_in: float,
    gamma_phys: float,
    eps_pred: float,
    pert_sigma_frac: float = 0.015,
    pert_mode: str = "last_block",
    n_batches: int = 2,
    reps_per_batch: int = 20,
    min_pass_per_batch: int = 16,
    use_prefix_replay: bool = True,
    seed: int = 0,
    ledger: LndiComputeLedger | None = None,
) -> dict[str, Any]:
    """Shared 2x20 local-perturbation confirmation across Step 1 and Step 3A (Plan v2.1).

    Checks zero-noise replay parity first, perturbs only the final executed prefix block
    independently per side (unless pert_mode='all_prefix' for sensitivity tests), and logs
    strict metric-specific flags (obs p5, obs p10 sensitivity, in p5 sensitivity) from the
    exact same draws.
    """
    init1 = _as_snap(r1["init_snap"])
    init2 = _as_snap(r2["init_snap"])
    pfx1 = _as_prefix_array(r1.get("prefix_actions", []), adapter.action_dim)
    pfx2 = _as_prefix_array(r2.get("prefix_actions", []), adapter.action_dim)
    lo_arr = np.asarray(adapter.action_low, dtype=np.float64)
    hi_arr = np.asarray(adapter.action_high, dtype=np.float64)
    span = hi_arr - lo_arr
    sigma = float(pert_sigma_frac) * span

    # Perturbing prefix_actions ALWAYS requires replaying from init_snap (even when wall uses snap for nominal rollouts!).
    replay_pfx = True
    # Zero-noise replay parity gate BEFORE noisy draws.
    nom_st1, nom_c1 = _replay_nominal_state(adapter, init1, pfx1, use_prefix_replay=replay_pfx, ledger=ledger)
    nom_st2, nom_c2 = _replay_nominal_state(adapter, init2, pfx2, use_prefix_replay=replay_pfx, ledger=ledger)
    parity_errs = []
    if r1.get("cur_state") is not None:
        parity_errs.append(float(adapter.physical_state_distance(nom_st1, np.asarray(r1["cur_state"], dtype=np.float64))))
    if r2.get("cur_state") is not None:
        parity_errs.append(float(adapter.physical_state_distance(nom_st2, np.asarray(r2["cur_state"], dtype=np.float64))))
    zero_noise_parity_err = max(parity_errs) if parity_errs else 0.0
    zero_noise_parity_ok = bool(zero_noise_parity_err <= 1e-3)

    phys_batch_passes: list[int] = []
    near_rev_obs_batch_passes: list[int] = []
    near_rev_in_batch_passes: list[int] = []
    joint_obs_batch_passes: list[int] = []
    joint_obs_p10_batch_passes: list[int] = []
    joint_in_batch_passes: list[int] = []

    rep_records: list[dict[str, Any]] = []
    cat_counts_all = {c: 0 for c in WM_RANKING_CATEGORIES}
    d_obs_all, d_in_all, min_m_all, disp_all = [], [], [], []
    n_clip_draws = 0
    n_cflip_draws = 0
    uv_stack = np.stack([u_plan, v_plan], axis=0)

    for b_i in range(int(n_batches)):
        rng = np.random.default_rng(int(seed + b_i * 7919))
        h1_obs_batch, h2_obs_batch = [], []
        ha1_batch, ha2_batch = [], []
        phys_stats: list[tuple[float, float]] = []

        for _r_i in range(int(reps_per_batch)):
            p1_pert, clip1 = _perturb_prefix(pfx1, rng, sigma, lo_arr, hi_arr, pert_mode=pert_mode)
            p2_pert, clip2 = _perturb_prefix(pfx2, rng, sigma, lo_arr, hi_arr, pert_mode=pert_mode)
            if clip1 or clip2:
                n_clip_draws += 1

            h1_o, ha1, _, _, c1_p = adapter.rollout_history_obs(init1, p1_pert, use_prefix_replay=replay_pfx, ledger=ledger)
            h2_o, ha2, _, _, c2_p = adapter.rollout_history_obs(init2, p2_pert, use_prefix_replay=replay_pfx, ledger=ledger)
            if (bool(c1_p > 0) != bool(nom_c1 > 0)) or (bool(c2_p > 0) != bool(nom_c2 > 0)):
                n_cflip_draws += 1

            d1_phys = float(adapter.physical_state_distance(nom_st1, h1_o[-1]["state"]))
            d2_phys = float(adapter.physical_state_distance(nom_st2, h2_o[-1]["state"]))
            disp_all.append(0.5 * (d1_phys + d2_phys))

            h1_obs_batch.append(h1_o)
            h2_obs_batch.append(h2_o)
            ha1_batch.append(ha1)
            ha2_batch.append(ha2)

            j1u = adapter.compute_primary_utility(adapter.rollout_blocks_fast(init1, u_plan, prefix_actions=p1_pert, use_prefix_replay=replay_pfx, render_mode="none", ledger=ledger)["final_state"], goal_state)
            j1v = adapter.compute_primary_utility(adapter.rollout_blocks_fast(init1, v_plan, prefix_actions=p1_pert, use_prefix_replay=replay_pfx, render_mode="none", ledger=ledger)["final_state"], goal_state)
            j2u = adapter.compute_primary_utility(adapter.rollout_blocks_fast(init2, u_plan, prefix_actions=p2_pert, use_prefix_replay=replay_pfx, render_mode="none", ledger=ledger)["final_state"], goal_state)
            j2v = adapter.compute_primary_utility(adapter.rollout_blocks_fast(init2, v_plan, prefix_actions=p2_pert, use_prefix_replay=replay_pfx, render_mode="none", ledger=ledger)["final_state"], goal_state)
            phys_stats.append((j1u - j1v, j2v - j2u))

        z1_b = adapter.encode_obs_batch(h1_obs_batch, ledger=ledger)
        z2_b = adapter.encode_obs_batch(h2_obs_batch, ledger=ledger)
        ha1_arr = np.stack(ha1_batch, axis=0) if adapter.num_hist > 1 else None
        ha2_arr = np.stack(ha2_batch, axis=0) if adapter.num_hist > 1 else None
        prox = adapter.compute_proximity_metrics(z1_b, ha1_arr, z2_b, ha2_arr)

        phys_b = nro_b = nri_b = jo_b = jop10_b = ji_b = 0
        for r_i in range(int(reps_per_batch)):
            z1_one = {"visual": z1_b["visual"][r_i : r_i + 1], "proprio": z1_b["proprio"][r_i : r_i + 1]}
            z2_one = {"visual": z2_b["visual"][r_i : r_i + 1], "proprio": z2_b["proprio"][r_i : r_i + 1]}
            s1, _ = adapter.predict_final_return_batch(z1_one, zg, uv_stack, hist_actions=(ha1_batch[r_i] if adapter.num_hist > 1 else None), ledger=ledger)
            s2, _ = adapter.predict_final_return_batch(z2_one, zg, uv_stack, hist_actions=(ha2_batch[r_i] if adapter.num_hist > 1 else None), ledger=ledger)
            m1, m2 = phys_stats[r_i]
            mh1, mh2 = float(s1[0] - s1[1]), float(s2[1] - s2[0])
            wm_cat = classify_wm_ranking(mh1, mh2, eps_pred)
            d_o = float(prox["d_obs"][r_i])
            d_i = float(prox["d_in"][r_i])
            phys_ok = bool(min(m1, m2) >= gamma_phys)
            near_obs = bool(d_o <= tau_p5_obs)
            near_obs_p10 = bool(d_o <= tau_p10_obs)
            near_in = bool(d_i <= tau_p5_in)
            wm_fail_s = is_wm_ranking_failure_strict(wm_cat)
            j_obs = bool(phys_ok and near_obs and wm_fail_s)
            j_obs_p10 = bool(phys_ok and near_obs_p10 and wm_fail_s)
            j_in = bool(phys_ok and near_in and wm_fail_s)

            if phys_ok:
                phys_b += 1
            if phys_ok and near_obs:
                nro_b += 1
            if phys_ok and near_in:
                nri_b += 1
            if j_obs:
                jo_b += 1
            if j_obs_p10:
                jop10_b += 1
            if j_in:
                ji_b += 1
            cat_counts_all[wm_cat] += 1
            d_obs_all.append(d_o)
            d_in_all.append(d_i)
            min_m_all.append(min(m1, m2))
            rep_records.append({
                "batch": b_i,
                "rep": r_i,
                "m1": m1,
                "m2": m2,
                "mhat1": mh1,
                "mhat2": mh2,
                "d_obs": d_o,
                "d_in": d_i,
                "d_vis": float(prox["d_vis"][r_i]),
                "d_pro": float(prox["d_pro"][r_i]),
                "wm_cat": wm_cat,
                "phys_ok": phys_ok,
                "near_ok_obs": near_obs,
                "near_ok_obs_p10": near_obs_p10,
                "near_ok_in": near_in,
                "wm_fail_strict": wm_fail_s,
                "joint_ok_obs": j_obs,
                "joint_ok_obs_p10": j_obs_p10,
                "joint_ok_in": j_in,
            })

        phys_batch_passes.append(phys_b)
        near_rev_obs_batch_passes.append(nro_b)
        near_rev_in_batch_passes.append(nri_b)
        joint_obs_batch_passes.append(jo_b)
        joint_obs_p10_batch_passes.append(jop10_b)
        joint_in_batch_passes.append(ji_b)

    total_reps = max(1, int(n_batches * reps_per_batch))
    phys_total = sum(phys_batch_passes)
    jo_total = sum(joint_obs_batch_passes)
    jop10_total = sum(joint_obs_p10_batch_passes)
    ji_total = sum(joint_in_batch_passes)
    nro_total = sum(near_rev_obs_batch_passes)
    nri_total = sum(near_rev_in_batch_passes)

    p_lo, p_hi = wilson_ci_95(phys_total, total_reps)
    jo_lo, jo_hi = wilson_ci_95(jo_total, total_reps)
    ji_lo, ji_hi = wilson_ci_95(ji_total, total_reps)

    thr = int(min_pass_per_batch)
    c_phys = bool(zero_noise_parity_ok and all(p >= thr for p in phys_batch_passes))
    c_nro = bool(zero_noise_parity_ok and all(p >= thr for p in near_rev_obs_batch_passes))
    c_nri = bool(zero_noise_parity_ok and all(p >= thr for p in near_rev_in_batch_passes))
    c_jo = bool(zero_noise_parity_ok and all(p >= thr for p in joint_obs_batch_passes))
    c_jop10 = bool(zero_noise_parity_ok and all(p >= thr for p in joint_obs_p10_batch_passes))
    c_ji = bool(zero_noise_parity_ok and all(p >= thr for p in joint_in_batch_passes))

    return {
        "pert_mode": str(pert_mode),
        "pert_sigma_frac": float(pert_sigma_frac),
        "zero_noise_parity_ok": zero_noise_parity_ok,
        "zero_noise_parity_err": float(zero_noise_parity_err),
        "confirmed_phys": c_phys,
        "confirmed": c_phys,  # legacy alias
        "confirmed_near_rev_obs": c_nro,
        "confirmed_near_rev_in": c_nri,
        "confirmed_joint_obs": c_jo,
        "confirmed_joint": c_jo,  # legacy primary alias
        "confirmed_joint_obs_p10": c_jop10,
        "confirmed_joint_in": c_ji,
        "batch_passes": phys_batch_passes,
        "near_rev_obs_batch_passes": near_rev_obs_batch_passes,
        "near_rev_in_batch_passes": near_rev_in_batch_passes,
        "joint_obs_batch_passes": joint_obs_batch_passes,
        "joint_obs_p10_batch_passes": joint_obs_p10_batch_passes,
        "joint_in_batch_passes": joint_in_batch_passes,
        "batch_wilson_cis": [list(wilson_ci_95(p, reps_per_batch)) for p in phys_batch_passes],
        "joint_obs_batch_wilson_cis": [list(wilson_ci_95(p, reps_per_batch)) for p in joint_obs_batch_passes],
        "reps_per_batch": int(reps_per_batch),
        "min_pass_per_batch": thr,
        "total_pass": int(phys_total),
        "total_joint_obs_pass": int(jo_total),
        "total_joint_obs_p10_pass": int(jop10_total),
        "total_joint_in_pass": int(ji_total),
        "total_reps": int(total_reps),
        "phys_ok_rate": float(phys_total / total_reps),
        "near_ok_obs_rate": float(np.mean([r["near_ok_obs"] for r in rep_records])) if rep_records else 0.0,
        "near_ok_obs_p10_rate": float(np.mean([r["near_ok_obs_p10"] for r in rep_records])) if rep_records else 0.0,
        "near_ok_in_rate": float(np.mean([r["near_ok_in"] for r in rep_records])) if rep_records else 0.0,
        "wm_fail_rate": float(np.mean([r["wm_fail_strict"] for r in rep_records])) if rep_records else 0.0,
        "near_rev_obs_rate": float(nro_total / total_reps),
        "near_rev_in_rate": float(nri_total / total_reps),
        "joint_ok_obs_rate": float(jo_total / total_reps),
        "joint_ok_obs_p10_rate": float(jop10_total / total_reps),
        "joint_ok_in_rate": float(ji_total / total_reps),
        "wilson_ci_low": float(p_lo),
        "wilson_ci_high": float(p_hi),
        "joint_obs_wilson_ci_low": float(jo_lo),
        "joint_obs_wilson_ci_high": float(jo_hi),
        "joint_in_wilson_ci_low": float(ji_lo),
        "joint_in_wilson_ci_high": float(ji_hi),
        "mean_phys_disp": float(np.mean(disp_all)) if disp_all else 0.0,
        "clip_rate": float(n_clip_draws / total_reps),
        "contact_flip_rate": float(n_cflip_draws / total_reps),
        "d_obs_median": float(np.median(d_obs_all)) if d_obs_all else None,
        "d_in_median": float(np.median(d_in_all)) if d_in_all else None,
        "min_m_median": float(np.median(min_m_all)) if min_m_all else None,
        "wm_cat_counts": cat_counts_all,
        "reps": rep_records,
    }
