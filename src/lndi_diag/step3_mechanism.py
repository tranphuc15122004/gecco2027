"""Step 3 — Localize LNDI mechanisms via confirmed cohort, exact raw antisymmetry & leak-free probes.

Fixes:
- P0-16: Real enrichment cohort uses 2-start CMA-ES + exact reversal selector + 2-batch perturbation confirmation
         (explicitly retaining BOTH WM-failed AND WM-correctly-discriminated confirmed reversals!) + matched controls.
- P0-17: ONE shared candidate action scaler fitted on concat(u_tr, v_tr) inside each fold and applied identically
         to both slots; raw-input swap & self-zero tests run THROUGH full preprocessing + model!
- P0-18: Goal-level folds assigned FIRST; T3_repeat, T3_shuf, and T3_cross constructed STRICTLY inside each
         partition (zero cross-fold or same-episode donor leakage!) transforming RGB, proprio, AND extended actions.
- P0-19: Sentinels (`-1` / `eval_count`) verify every item receives exactly one OOF prediction per tier;
         refuses attribution when goals/cohort are underpowered.
- P0-20: Preserves full spatial+temporal frozen latent grid for T1 (Conv2d+MLP) matching T2/T3 capacity/optim;
         saves pooled T1 as explicit sensitivity tier; requires beating `leakage_gu` baseline!
- P1-03/04: Goal-clustered sign-flip tests + full 2x2 Mechanism-C contingency (incl. error cancellations).
- P2-08: Master report certifies Set C lock from ACTUAL loaded seed manifests!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lndi_diag.accounting import LndiComputeLedger
from lndi_diag.env_adapter import (
    REPO_ROOT,
    ContinuousEpisodeSession,
    LndiDinoWMAdapter,
)
from lndi_diag.manifest import (
    atomic_publish_bundle,
    atomic_write_json,
    atomic_write_npy,
    atomic_write_text,
    compute_code_fingerprint,
    validate_env_list,
    verify_bundle_marker,
    verify_manifest_set_c_locked,
)
from lndi_diag.perturbation import confirm_pair_local_perturbations
from lndi_diag.planners import RateMatchedCEMPlanner, propose_physical_cmaes_plans
from lndi_diag.splits import allocate_goal_seeds
from lndi_diag.stats import (
    classify_wm_ranking,
    goal_clustered_bootstrap_ci,
    goal_clustered_sign_flip_test,
    holm_bonferroni_adjust,
    is_wm_ranking_failure_strict,
    mcnemar_exact_test,
    select_best_physical_reversal,
)


def _step3_dir(out_dir: Path) -> Path:
    d = Path(out_dir) / "step3"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check_gates_1_2(
    out_dir: Path,
    env_name: str,
    allow_ungated: bool,
    allow_proximity_qualified: bool,
    smoke: bool,
) -> str:
    if allow_ungated and smoke:
        return "SMOKE"
    if allow_ungated and not smoke:
        raise RuntimeError("--allow-ungated is restricted strictly to --smoke mode (P0-24).")
    p1 = Path(out_dir) / "step1" / "step1_report.json"
    p2 = Path(out_dir) / "step2" / "step2_report.json"
    if not p1.exists() or not p2.exists():
        raise RuntimeError("Step 3 requires Gate 1 & Gate 2 reports.")
    r1 = json.loads(p1.read_text(encoding="utf-8"))
    r2 = json.loads(p2.read_text(encoding="utf-8"))
    v1, v2 = r1.get("gate1_verdict"), r2.get("gate2_verdict")
    if v1 == "PASS" and v2 == "PASS":
        return "FULL_PASS"
    if allow_proximity_qualified:
        e1 = r1.get("envs", {}).get(env_name, {})
        e2 = r2.get("envs", {}).get(env_name, {})
        if bool(e1.get("step2_proximity_qualified", False)) and bool(e2.get("step3_eligible", False)):
            return str(e1.get("qualification_tier", "PROXIMITY_RISK_UNIDENTIFIED_EXCESS"))
        raise RuntimeError(
            f"Step 3 blocked for {env_name}: g1_qual={e1.get('step2_proximity_qualified')!r}, "
            f"g2_verdict={e2.get('env_verdict')!r}, step3_eligible={e2.get('step3_eligible')!r}."
        )
    raise RuntimeError(f"Step 3 blocked: Gate1={v1!r}, Gate2={v2!r}.")


def _resize_rgb_u8(visual: np.ndarray, size: int = 64) -> np.ndarray:
    t = torch.from_numpy(np.asarray(visual, dtype=np.float32))
    if t.ndim == 3 and t.shape[-1] == 3:
        t = t.permute(2, 0, 1)
    if t.numel() > 0 and t.max().item() <= 1.5:
        t = t * 255.0
    t = F.interpolate(t.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)
    return t.clamp(0.0, 255.0).to(torch.uint8).numpy()


def _latent_to_spatial_grid(zv: np.ndarray) -> np.ndarray:
    """Preserve FULL temporal & spatial frozen token grid [k, D, H, W] as float16 (P0-20!)."""
    k_len, n_p, d_v = zv.shape
    side = int(round(math.sqrt(n_p)))
    if side * side == n_p:
        grid = zv.reshape(k_len, side, side, d_v).transpose(0, 3, 1, 2)  # [k, D, H, W]
    else:
        grid = zv.transpose(0, 2, 1)[:, :, :, None]
    return grid.astype(np.float16)


def run_step3a_enrich(
    env_name: str,
    out_dir: Path,
    shard_id: int = 0,
    num_shards: int = 1,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    target_rev: int = 200,
    target_ctrl: int = 200,
    n_goals_max: int = 120,
    n_eps: int = 8,
    n_blocks: int = 10,
    diag_blocks: tuple[int, ...] = (4, 5, 6, 7),
    delta_k: int = 3,
    rgb_size: int = 64,
    allow_ungated: bool = False,
    allow_proximity_qualified: bool = False,
    smoke: bool = False,
    require_cuda: bool = False,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
) -> dict[str, Any]:
    """Step 3A: 4-cohort goal-balanced enrichment using shared local-perturbation helper (Plan v2.1)."""
    qual_tier = _check_gates_1_2(
        out_dir, env_name, allow_ungated=allow_ungated,
        allow_proximity_qualified=allow_proximity_qualified, smoke=smoke,
    )
    s1_dir = Path(out_dir) / "step1"
    s3_dir = _step3_dir(out_dir)
    shard_dir = s3_dir / f"enrich_shards_{env_name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    code_fp = compute_code_fingerprint(REPO_ROOT)

    calib = json.loads((s1_dir / f"step1_calib_{env_name}.json").read_text(encoding="utf-8"))
    eps_pred = float(calib["eps_pred"])
    gamma_phys = float(calib["gamma_phys"])
    tau_p5_obs = float(calib["d_obs_p5"])
    tau_p10_obs = float(calib["d_obs_p10"])
    tau_p5_in = float(calib["d_in_p5"])
    pert_sigma_frac = float(calib.get("pert_sigma_frac", 0.015))
    pert_mode = str(calib.get("pert_mode", "last_block"))

    # Four explicit cohorts: near_rev_wm_fail, near_rev_wm_ok, far_rev_phys, non_rev_ctrl.
    rev_per_cohort = max(1, int(math.ceil(target_rev / (3.0 * float(num_shards)))))
    ctrl_cap = max(1, int(math.ceil(target_ctrl / float(num_shards))))
    cohort_caps = {
        "near_rev_wm_fail": rev_per_cohort,
        "near_rev_wm_ok": rev_per_cohort,
        "far_rev_phys": rev_per_cohort,
        "non_rev_ctrl": ctrl_cap,
    }
    cohort_counts = {k: 0 for k in cohort_caps}

    goal_seeds = allocate_goal_seeds("B_enrich", n_goals_max, env_name=env_name)
    my_goals = [gs for idx, gs in enumerate(goal_seeds) if idx % int(num_shards) == int(shard_id)]
    per_goal_cap = {
        k: (max(2, int(math.ceil(v / max(1.0, len(my_goals) * 0.5)))) if my_goals else v)
        for k, v in cohort_caps.items()
    }

    cma_starts = 1 if smoke else 2
    cma_pop = 4 if smoke else 8
    cma_gens = 2 if smoke else 4
    reps_per_batch = 4 if smoke else 20
    min_pass = 3 if smoke else 16

    screening_stats = {
        "n_pairs_screened": 0,
        "n_nom_rev": 0,
        "n_dropped_unconfirmed": 0,
        "n_dropped_quota_or_goal_cap": 0,
        "cohort_pair_counts": cohort_counts,
    }

    ledger = LndiComputeLedger()
    ledger.start_timer()
    items_meta: list[dict[str, Any]] = []
    t0_list, t1_grid_list, t1_pool_list, t1_pro_list, t1_ha_list = [], [], [], [], []
    t2_rgb_list, t2_pro_list, t2_act_list = [], [], []
    t3_rgb_list, t3_pro_list, t3_act_list = [], [], []
    t4_list, g_list, u_list, v_list = [], [], [], []

    if my_goals:
        adapter = LndiDinoWMAdapter(
            env_name=env_name, device=device, use_sdpa=use_sdpa,
            vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
            load_wm=True, require_cuda=require_cuda,
        )
        ledger.record_init_time(adapter.init_wall_clock_sec)
        planner = RateMatchedCEMPlanner(adapter, horizon_blocks=adapter.block_horizon, num_samples=16 if smoke else 32, opt_steps=2 if smoke else 3, topk=4 if smoke else 8)
        rng = np.random.default_rng(26000 + shard_id * 997 + (1 if env_name == "pusht" else 2))
        ext_len = adapter.num_hist + int(delta_k)

        for gs in my_goals:
            if all(cohort_counts[k] >= cohort_caps[k] for k in cohort_caps):
                break
            g_cohort_cnt = {k: 0 for k in cohort_caps}
            grp = adapter.sample_shared_goal_group(gs, n_episodes=n_eps, layout_regime="in_dist", ledger=ledger)
            zg = adapter.encode_obs_batch([[grp["goal_obs"]]], ledger=ledger)
            goal_state = grp["goal_state"]

            ep_snaps = []
            for ep_idx, init_s in enumerate(grp["start_snaps"]):
                sess = ContinuousEpisodeSession(adapter, init_s, ledger=ledger)
                ep_data: dict[int, dict[str, Any]] = {}
                for t in range(n_blocks):
                    h_obs, h_acts = sess.get_wm_history()
                    zh = adapter.encode_obs_batch([h_obs], ledger=ledger)
                    plan, _, _, _ = planner.plan(zh, h_acts if adapter.num_hist > 1 else None, zg, seed=gs * 131 + ep_idx * 17 + t, ledger=ledger)
                    if t in diag_blocks:
                        ext_obs, ext_acts = sess.get_extended_history(ext_len)
                        k_obs = ext_obs[-adapter.num_hist :]
                        k_acts = ext_acts[-(adapter.num_hist - 1) :] if adapter.num_hist > 1 else np.zeros((0, adapter.action_dim), dtype=np.float32)
                        zv_np = zh["visual"].squeeze(0).cpu().numpy().astype(np.float32)
                        zp_np = zh["proprio"].squeeze(0).cpu().numpy().astype(np.float32)
                        ha_emb = adapter.encode_hist_actions(h_acts if adapter.num_hist > 1 else None, batch_size=1).squeeze(0).cpu().numpy().astype(np.float32)
                        ep_data[t] = {
                            "ep_idx": ep_idx,
                            "ep_id": f"{env_name}_enr_g{gs}_e{ep_idx}",
                            "init_snap": init_s,
                            "state_snap": sess.current_snap(),
                            "prefix_actions": sess.prefix_actions_array().copy(),
                            "hist_actions": h_acts.copy(),
                            "cur_state": sess.state_history[-1].copy(),
                            "actual_collision": bool(any(c > 0 for c in sess.contact_history[-adapter.num_hist :])),
                            "full_state": sess.full_state_history[-1].copy(),
                            "zv": zv_np,
                            "zp": zp_np,
                            "ha_emb": ha_emb,
                            "k_rgb": np.stack([_resize_rgb_u8(o["visual"], rgb_size) for o in k_obs], axis=0),
                            "ext_rgb": np.stack([_resize_rgb_u8(o["visual"], rgb_size) for o in ext_obs], axis=0),
                            "k_pro": np.stack([np.asarray(o["proprio"], dtype=np.float32) for o in k_obs], axis=0),
                            "ext_pro": np.stack([np.asarray(o["proprio"], dtype=np.float32) for o in ext_obs], axis=0),
                            "k_act": k_acts.astype(np.float32),
                            "ext_act": ext_acts.astype(np.float32),
                            "cem_plan": plan[: adapter.block_horizon].copy(),
                        }
                    sess.step_block(plan[0])
                ep_snaps.append(ep_data)

            for t in diag_blocks:
                if all(cohort_counts[k] >= cohort_caps[k] for k in cohort_caps):
                    break
                cands_t = [ep_snaps[e][t] for e in range(len(ep_snaps)) if t in ep_snaps[e]]
                for a in range(len(cands_t)):
                    for b in range(a + 1, len(cands_t)):
                        if all(cohort_counts[k] >= cohort_caps[k] for k in cohort_caps):
                            break
                        d1, d2 = cands_t[a], cands_t[b]
                        screening_stats["n_pairs_screened"] += 1

                        # Compute proximity metrics upfront (exact parity with Step 1).
                        dv = (d1["zv"] - d2["zv"]).reshape(-1).astype(np.float64)
                        dp = (d1["zp"] - d2["zp"]).reshape(-1).astype(np.float64)
                        d_vis = math.sqrt(max(0.0, float(np.mean(dv * dv))))
                        d_pro = math.sqrt(max(0.0, float(np.mean(dp * dp))))
                        d_obs = math.sqrt(d_vis * d_vis + adapter.retrieval_alpha_proprio * d_pro * d_pro)
                        d_act = 0.0
                        if adapter.num_hist > 1:
                            da = (d1["ha_emb"] - d2["ha_emb"]).reshape(-1).astype(np.float64)
                            d_act = math.sqrt(max(0.0, float(np.mean(da * da))))
                        d_in = math.sqrt(d_obs * d_obs + adapter.retrieval_alpha_action * d_act * d_act)
                        is_p5_obs = bool(d_obs <= tau_p5_obs)
                        # Early skip BEFORE expensive CMA-ES/rollouts when no reachable cohort has remaining quota (15-20x speedup!).
                        if is_p5_obs:
                            reachable = ("near_rev_wm_fail", "near_rev_wm_ok", "non_rev_ctrl")
                        else:
                            reachable = ("far_rev_phys", "non_rev_ctrl")
                        if not any(
                            cohort_counts[c] < cohort_caps[c] and g_cohort_cnt[c] < per_goal_cap[c]
                            for c in reachable
                        ):
                            screening_stats["n_dropped_quota_or_goal_cap"] += 1
                            continue
                        phys_sep = float(adapter.physical_state_distance(d1["cur_state"], d2["cur_state"]))

                        p1, _ = propose_physical_cmaes_plans(
                            adapter, d1["init_snap"], d1["prefix_actions"], d1["state_snap"], goal_state,
                            horizon_blocks=adapter.block_horizon, n_starts=cma_starts, popsize=cma_pop, maxiter=cma_gens,
                            seed=gs * 71 + a * 13 + b + t, use_prefix_replay=True, ledger=ledger,
                        )
                        p2, _ = propose_physical_cmaes_plans(
                            adapter, d2["init_snap"], d2["prefix_actions"], d2["state_snap"], goal_state,
                            horizon_blocks=adapter.block_horizon, n_starts=cma_starts, popsize=cma_pop, maxiter=cma_gens,
                            seed=gs * 71 + b * 13 + a + t + 500, use_prefix_replay=True, ledger=ledger,
                        )
                        pool = np.concatenate([p1, p2, d1["cem_plan"][None, ...], d2["cem_plan"][None, ...]], axis=0)
                        j1_p = np.array([adapter.compute_primary_utility(adapter.rollout_blocks_fast(d1["init_snap"], sq, prefix_actions=d1["prefix_actions"], use_prefix_replay=True, render_mode="none", ledger=ledger)["final_state"], goal_state) for sq in pool], dtype=np.float64)
                        j2_p = np.array([adapter.compute_primary_utility(adapter.rollout_blocks_fast(d2["init_snap"], sq, prefix_actions=d2["prefix_actions"], use_prefix_replay=True, render_mode="none", ledger=ledger)["final_state"], goal_state) for sq in pool], dtype=np.float64)
                        iu, iv, m1, m2 = select_best_physical_reversal(j1_p, j2_p)
                        is_rev_nom = bool(min(m1, m2) >= gamma_phys)
                        if is_rev_nom:
                            screening_stats["n_nom_rev"] += 1
                        u_seq, v_seq = pool[iu], pool[iv]

                        # Evaluate WM scores upfront to check exact cohort & goal cap BEFORE expensive replay.
                        z1_t = {"visual": torch.from_numpy(d1["zv"]).unsqueeze(0).to(adapter.device), "proprio": torch.from_numpy(d1["zp"]).unsqueeze(0).to(adapter.device)}
                        z2_t = {"visual": torch.from_numpy(d2["zv"]).unsqueeze(0).to(adapter.device), "proprio": torch.from_numpy(d2["zp"]).unsqueeze(0).to(adapter.device)}
                        s1_wm, _ = adapter.predict_final_return_batch(z1_t, zg, np.stack([u_seq, v_seq], axis=0), hist_actions=d1["hist_actions"] if adapter.num_hist > 1 else None, ledger=ledger)
                        s2_wm, _ = adapter.predict_final_return_batch(z2_t, zg, np.stack([u_seq, v_seq], axis=0), hist_actions=d2["hist_actions"] if adapter.num_hist > 1 else None, ledger=ledger)
                        wm_cat = classify_wm_ranking(float(s1_wm[0] - s1_wm[1]), float(s2_wm[1] - s2_wm[0]), eps_pred)
                        wm_fail_s = is_wm_ranking_failure_strict(wm_cat)

                        if not is_rev_nom:
                            cohort = "non_rev_ctrl"
                        elif is_p5_obs and wm_fail_s:
                            cohort = "near_rev_wm_fail"
                        elif is_p5_obs and not wm_fail_s:
                            cohort = "near_rev_wm_ok"
                        else:
                            cohort = "far_rev_phys"

                        if cohort_counts[cohort] >= cohort_caps[cohort] or g_cohort_cnt[cohort] >= per_goal_cap[cohort]:
                            screening_stats["n_dropped_quota_or_goal_cap"] += 1
                            continue

                        # Shared local last-block perturbation confirmation (Plan v2.1!).
                        confirmed_rev = False
                        confirmed_near_obs = False
                        if is_rev_nom:
                            rep_info = confirm_pair_local_perturbations(
                                adapter=adapter, r1=d1, r2=d2, u_plan=u_seq, v_plan=v_seq,
                                goal_state=goal_state, zg=zg,
                                tau_p5_obs=tau_p5_obs, tau_p10_obs=tau_p10_obs, tau_p5_in=tau_p5_in,
                                gamma_phys=gamma_phys, eps_pred=eps_pred,
                                pert_sigma_frac=pert_sigma_frac, pert_mode=pert_mode,
                                n_batches=2, reps_per_batch=reps_per_batch, min_pass_per_batch=min_pass,
                                use_prefix_replay=True, seed=gs * 1009 + a * 31 + b * 17 + t, ledger=ledger,
                            )
                            confirmed_rev = bool(rep_info["confirmed_phys"])
                            confirmed_near_obs = bool(rep_info["confirmed_near_rev_obs"])
                            if is_p5_obs and not (confirmed_rev and confirmed_near_obs):
                                screening_stats["n_dropped_unconfirmed"] += 1
                                continue
                            if (not is_p5_obs) and not confirmed_rev:
                                screening_stats["n_dropped_unconfirmed"] += 1
                                continue

                        pair_id_str = f"{env_name}_enr_g{gs}_t{t}_e{d1['ep_idx']}_e{d2['ep_idx']}"
                        emitted_this_pair = 0
                        for s_idx, (dd, j_u, j_v, jh_u, jh_v) in enumerate((
                            (d1, float(j1_p[iu]), float(j1_p[iv]), float(s1_wm[0]), float(s1_wm[1])),
                            (d2, float(j2_p[iu]), float(j2_p[iv]), float(s2_wm[0]), float(s2_wm[1])),
                        )):
                            if abs(j_u - j_v) < 1e-6:
                                continue
                            # Mechanism-C Bridge: J_hat_pred -> J_hat_real -> J_phys
                            end_u = adapter.rollout_blocks_fast(dd["init_snap"], u_seq, prefix_actions=dd["prefix_actions"], use_prefix_replay=True, render_mode="last", ledger=ledger)
                            end_v = adapter.rollout_blocks_fast(dd["init_snap"], v_seq, prefix_actions=dd["prefix_actions"], use_prefix_replay=True, render_mode="last", ledger=ledger)
                            zr_both = adapter.encode_obs_batch([end_u["obs_list"], end_v["obs_list"]], ledger=ledger)
                            jr = adapter.score_latents_against_goal(zr_both, zg, step_idx=-1).detach().cpu().numpy()

                            flip = bool(rng.random() < 0.5)
                            if not flip:
                                ca, cb = u_seq, v_seq
                                y_lbl = 1 if j_u > j_v else 0
                                t0_vec = np.array([jh_u, jh_v], dtype=np.float32)
                                j_real_p = [float(jr[0]), float(jr[1])]
                                j_phys_p = [j_u, j_v]
                            else:
                                ca, cb = v_seq, u_seq
                                y_lbl = 1 if j_v > j_u else 0
                                t0_vec = np.array([jh_v, jh_u], dtype=np.float32)
                                j_real_p = [float(jr[1]), float(jr[0])]
                                j_phys_p = [j_v, j_u]

                            items_meta.append({
                                "item_id": f"{pair_id_str}_s{s_idx}",
                                "pair_id": pair_id_str,
                                "cohort": cohort,
                                "goal_id": int(gs),
                                "ep_id": dd["ep_id"],
                                "ep_idx": int(dd["ep_idx"]),
                                "block_t": int(t),
                                "layout_regime": "in_dist",
                                "actual_collision": bool(dd["actual_collision"]),
                                "side": int(s_idx + 1),
                                "is_reversal": bool(confirmed_rev),
                                "is_p5_obs": is_p5_obs,
                                "confirmed_near_rev_obs": bool(is_p5_obs and confirmed_near_obs),
                                "d_obs": float(d_obs),
                                "d_in": float(d_in),
                                "d_vis": float(d_vis),
                                "d_pro": float(d_pro),
                                "phys_sep": phys_sep,
                                "min_m": float(min(m1, m2)),
                                "wm_category": wm_cat,
                                "flipped": flip,
                                "label": int(y_lbl),
                                "j_hat_pred": [float(t0_vec[0]), float(t0_vec[1])],
                                "j_hat_real": j_real_p,
                                "j_phys": j_phys_p,
                                "pred_correct": bool((t0_vec[0] > t0_vec[1]) == (y_lbl == 1)),
                                "real_latent_correct": bool((j_real_p[0] > j_real_p[1]) == (y_lbl == 1)),
                            })
                            t0_list.append(t0_vec)
                            t1_grid_list.append(_latent_to_spatial_grid(dd["zv"]))
                            t1_pool_list.append(dd["zv"].mean(axis=(0, 1)).astype(np.float32))
                            t1_pro_list.append(dd["zp"].reshape(-1).astype(np.float32))
                            t1_ha_list.append(dd["ha_emb"].reshape(-1).astype(np.float32))
                            t2_rgb_list.append(dd["k_rgb"])
                            t2_pro_list.append(dd["k_pro"].reshape(-1).astype(np.float32))
                            t2_act_list.append(dd["k_act"].reshape(-1).astype(np.float32))
                            t3_rgb_list.append(dd["ext_rgb"])
                            t3_pro_list.append(dd["ext_pro"].reshape(-1).astype(np.float32))
                            t3_act_list.append(dd["ext_act"].reshape(-1).astype(np.float32))
                            t4_list.append(dd["full_state"].astype(np.float32))
                            g_list.append(goal_state.astype(np.float32))
                            u_list.append(ca.reshape(-1).astype(np.float32))
                            v_list.append(cb.reshape(-1).astype(np.float32))
                            emitted_this_pair += 1

                        if emitted_this_pair > 0:
                            cohort_counts[cohort] += 1
                            g_cohort_cnt[cohort] += 1
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    stem = f"shard_{shard_id:03d}"
    n_rev_tot = cohort_counts["near_rev_wm_fail"] + cohort_counts["near_rev_wm_ok"] + cohort_counts["far_rev_phys"]
    meta = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "qualification_tier": qual_tier,
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "n_rev_pairs": int(n_rev_tot),
        "n_ctrl_pairs": int(cohort_counts["non_rev_ctrl"]),
        "cohort_pair_counts": cohort_counts,
        "screening_stats": screening_stats,
        "n_probe_items": len(items_meta),
        "delta_k": int(delta_k),
        "goal_seeds_used": sorted({int(it["goal_id"]) for it in items_meta}),
        "items": items_meta,
        "ledger": ledger.to_dict(),
    }
    writers = [(shard_dir / f"{stem}.json", lambda p: atomic_write_json(p, meta, indent=None))]
    if items_meta:
        arr_map = {
            "t0": np.stack(t0_list, axis=0),
            "t1_grid": np.stack(t1_grid_list, axis=0),
            "t1_pool": np.stack(t1_pool_list, axis=0),
            "t1_pro": np.stack(t1_pro_list, axis=0),
            "t1_ha": np.stack(t1_ha_list, axis=0),
            "t2_rgb": np.stack(t2_rgb_list, axis=0),
            "t2_pro": np.stack(t2_pro_list, axis=0),
            "t2_act": np.stack(t2_act_list, axis=0),
            "t3_rgb": np.stack(t3_rgb_list, axis=0),
            "t3_pro": np.stack(t3_pro_list, axis=0),
            "t3_act": np.stack(t3_act_list, axis=0),
            "t4": np.stack(t4_list, axis=0),
            "g": np.stack(g_list, axis=0),
            "u": np.stack(u_list, axis=0),
            "v": np.stack(v_list, axis=0),
        }
        for k, arr in arr_map.items():
            writers.append((shard_dir / f"{stem}_{k}.npy", lambda p, a=arr: atomic_write_npy(p, a)))

    atomic_publish_bundle(
        marker_path=shard_dir / f".{stem}.done.json",
        file_writers=writers,
        manifest_meta={"env_name": env_name, "experiment_fingerprint": code_fp, "shard_id": shard_id, "num_shards": num_shards, "n_items": len(items_meta)},
    )
    return {k: v for k, v in meta.items() if k != "items"}


class AntisymmetricVectorProbe(nn.Module):
    """Exact antisymmetric preference probe: logit = f(x, g, u) - f(x, g, v)."""

    def __init__(self, x_dim: int, g_dim: int, a_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + g_dim + a_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def score_one(self, x: torch.Tensor, g: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, g, a], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, g: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.score_one(x, g, u) - self.score_one(x, g, v)


class AntisymmetricSpatialProbe(nn.Module):
    """Matched-capacity Conv2d + antisymmetric head shared by T1_grid, T2_rgb, and T3_rgb (P0-20!)."""

    def __init__(self, in_ch: int, extra_dim: int, g_dim: int, a_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        self.head = AntisymmetricVectorProbe(48 * 4 + extra_dim, g_dim, a_dim, hidden=hidden)

    def forward(self, grid: torch.Tensor, extra: torch.Tensor, g: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(grid)
        x = torch.cat([feat, extra], dim=-1)
        return self.head(x, g, u, v)


def _fit_shared_scaler(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = arr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(arr.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def _apply_scaler(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((arr - mu) / sd).astype(np.float32)


def _fit_shared_action_scaler(u_tr: np.ndarray, v_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ONE shared candidate scaler preserving exact raw-input antisymmetry L(u,v) == -L(v,u) (P0-17!)."""
    both = np.concatenate([u_tr, v_tr], axis=0)
    return _fit_shared_scaler(both)


def _build_partition_temporal_controls(
    indices: np.ndarray,
    items: list[dict[str, Any]],
    t3_rgb: np.ndarray,
    t3_pro: np.ndarray,
    t3_act: np.ndarray,
    k_frames: int,
    delta_k: int,
    rng: np.random.Generator,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    """Build T3_repeat, T3_shuf, T3_cross STRICTLY inside `indices` transforming RGB + proprio + actions (P0-18!)."""
    sub_rgb = np.asarray(t3_rgb[indices], dtype=np.uint8)       # [N, k+dk, 3, H, W]
    n = len(indices)
    p_per_f = t3_pro.shape[1] // (k_frames + delta_k)
    sub_pro = np.asarray(t3_pro[indices], dtype=np.float32).reshape(n, k_frames + delta_k, p_per_f)
    n_act_tot = k_frames + delta_k - 1
    a_dim = t3_act.shape[1] // max(1, n_act_tot) if t3_act.shape[1] > 0 else 0
    sub_act = np.asarray(t3_act[indices], dtype=np.float32).reshape(n, n_act_tot, a_dim) if a_dim > 0 else np.zeros((n, n_act_tot, 0), dtype=np.float32)

    # 1. Repeat current tail frame (zero extra temporal info across ALL modalities!).
    rep_rgb = np.concatenate([np.repeat(sub_rgb[:, delta_k : delta_k + 1], delta_k, axis=1), sub_rgb[:, delta_k:]], axis=1)
    rep_pro = np.concatenate([np.repeat(sub_pro[:, delta_k : delta_k + 1], delta_k, axis=1), sub_pro[:, delta_k:]], axis=1)
    rep_act = np.concatenate([np.zeros_like(sub_act[:, :delta_k]), sub_act[:, delta_k:]], axis=1)

    # 2. Within-episode shuffled extra prefix across ALL modalities consistently.
    shuf_rgb = sub_rgb.copy()
    shuf_pro = sub_pro.copy()
    shuf_act = sub_act.copy()
    for i in range(n):
        perm = rng.permutation(delta_k)
        shuf_rgb[i, :delta_k] = sub_rgb[i, perm]
        shuf_pro[i, :delta_k] = sub_pro[i, perm]
        if a_dim > 0:
            shuf_act[i, :delta_k] = sub_act[i, perm]

    # 3. Cross-episode matched donor STRICTLY inside this partition (NEVER same episode, matched block_t!).
    cross_rgb = sub_rgb.copy()
    cross_pro = sub_pro.copy()
    cross_act = sub_act.copy()
    leaks = 0
    part_set = set(int(x) for x in indices)
    for i in range(n):
        gi = int(indices[i])
        it_i = items[gi]
        donors = [
            j for j in range(n)
            if j != i
            and items[int(indices[j])]["ep_id"] != it_i["ep_id"]
            and int(items[int(indices[j])]["block_t"]) == int(it_i["block_t"])
        ]
        if not donors:
            donors = [j for j in range(n) if items[int(indices[j])]["ep_id"] != it_i["ep_id"]]
        if donors:
            dj = int(donors[int(rng.integers(0, len(donors)))])
            if int(indices[dj]) not in part_set:
                leaks += 1
            cross_rgb[i, :delta_k] = sub_rgb[dj, :delta_k]
            cross_pro[i, :delta_k] = sub_pro[dj, :delta_k]
            if a_dim > 0:
                cross_act[i, :delta_k] = sub_act[dj, :delta_k]
        else:
            # Fallback to repeat_current if partition has only 1 episode (never leak outside partition!).
            cross_rgb[i, :delta_k] = rep_rgb[i, :delta_k]
            cross_pro[i, :delta_k] = rep_pro[i, :delta_k]
            if a_dim > 0:
                cross_act[i, :delta_k] = rep_act[i, :delta_k]

    def _pack(rgb, pro, act):
        return (rgb, pro.reshape(n, -1), act.reshape(n, -1))

    return {
        "T3_real": _pack(sub_rgb, sub_pro, sub_act),
        "T3_repeat": _pack(rep_rgb, rep_pro, rep_act),
        "T3_shuf": _pack(shuf_rgb, shuf_pro, shuf_act),
        "T3_cross": _pack(cross_rgb, cross_pro, cross_act),
    }, leaks


def _train_eval_vector_probe_shared_scaler(
    x_tr, g_tr, u_tr, v_tr, y_tr,
    x_te, g_te, u_te, v_te,
    device: torch.device, epochs: int = 30, seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    torch.manual_seed(int(seed))
    xmu, xsd = _fit_shared_scaler(x_tr)
    gmu, gsd = _fit_shared_scaler(g_tr)
    amu, asd = _fit_shared_action_scaler(u_tr, v_tr)

    model = AntisymmetricVectorProbe(x_tr.shape[1], g_tr.shape[1], u_tr.shape[1], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    xt = torch.from_numpy(_apply_scaler(x_tr, xmu, xsd)).to(device)
    gt = torch.from_numpy(_apply_scaler(g_tr, gmu, gsd)).to(device)
    ut = torch.from_numpy(_apply_scaler(u_tr, amu, asd)).to(device)
    vt = torch.from_numpy(_apply_scaler(v_tr, amu, asd)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    model.train()
    for _ in range(int(epochs)):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(xt, gt, ut, vt), yt)
        loss.backward()
        opt.step()

    model.eval()
    def _infer_raw(xr, gr, ur, vr):
        with torch.inference_mode():
            return model(
                torch.from_numpy(_apply_scaler(xr, xmu, xsd)).to(device),
                torch.from_numpy(_apply_scaler(gr, gmu, gsd)).to(device),
                torch.from_numpy(_apply_scaler(ur, amu, asd)).to(device),
                torch.from_numpy(_apply_scaler(vr, amu, asd)).to(device),
            )
    lg = _infer_raw(x_te, g_te, u_te, v_te)
    lg_sw = _infer_raw(x_te, g_te, v_te, u_te)
    lg_self = _infer_raw(x_te, g_te, u_te, u_te)
    swap_err = float((lg + lg_sw).abs().max().item())
    self_err = float(lg_self.abs().max().item())
    return (lg >= 0.0).cpu().numpy().astype(np.int64), swap_err, self_err


def _train_eval_spatial_probe_shared_scaler(
    grid_tr, ex_tr, g_tr, u_tr, v_tr, y_tr,
    grid_te, ex_te, g_te, u_te, v_te,
    device: torch.device, epochs: int = 25, seed: int = 0, is_u8_rgb: bool = True,
) -> tuple[np.ndarray, float, float]:
    torch.manual_seed(int(seed))
    emu, esd = _fit_shared_scaler(ex_tr)
    gmu, gsd = _fit_shared_scaler(g_tr)
    amu, asd = _fit_shared_action_scaler(u_tr, v_tr)

    in_ch = grid_tr.shape[1]
    model = AntisymmetricSpatialProbe(in_ch, ex_tr.shape[1], g_tr.shape[1], u_tr.shape[1], hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

    scale = 255.0 if is_u8_rgb else 1.0
    gtr_t = torch.from_numpy(grid_tr.astype(np.float32) / scale).to(device)
    etr_t = torch.from_numpy(_apply_scaler(ex_tr, emu, esd)).to(device)
    gg_t = torch.from_numpy(_apply_scaler(g_tr, gmu, gsd)).to(device)
    ut_t = torch.from_numpy(_apply_scaler(u_tr, amu, asd)).to(device)
    vt_t = torch.from_numpy(_apply_scaler(v_tr, amu, asd)).to(device)
    yt_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    bs = min(64, max(8, len(y_tr)))
    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(len(y_tr), device=device)
        for s0 in range(0, len(y_tr), bs):
            idx = perm[s0 : s0 + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(gtr_t[idx], etr_t[idx], gg_t[idx], ut_t[idx], vt_t[idx]), yt_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    gte_t = torch.from_numpy(grid_te.astype(np.float32) / scale).to(device)
    ete_t = torch.from_numpy(_apply_scaler(ex_te, emu, esd)).to(device)
    gge_t = torch.from_numpy(_apply_scaler(g_te, gmu, gsd)).to(device)
    ute_t = torch.from_numpy(_apply_scaler(u_te, amu, asd)).to(device)
    vte_t = torch.from_numpy(_apply_scaler(v_te, amu, asd)).to(device)
    with torch.inference_mode():
        lg = model(gte_t, ete_t, gge_t, ute_t, vte_t)
        lg_sw = model(gte_t, ete_t, gge_t, vte_t, ute_t)
        lg_self = model(gte_t, ete_t, gge_t, ute_t, ute_t)
    swap_err = float((lg + lg_sw).abs().max().item())
    self_err = float(lg_self.abs().max().item())
    return (lg >= 0.0).cpu().numpy().astype(np.int64), swap_err, self_err


def run_step3b_probes(
    env_name: str,
    out_dir: Path,
    device: str = "cuda:0",
    n_folds: int = 5,
    epochs_vec: int = 30,
    epochs_spatial: int = 25,
    allow_ungated: bool = False,
    allow_proximity_qualified: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Step 3B: Nested factorial modality probes + raw antisymmetry + Holm-Bonferroni + pair-level accuracy."""
    qual_tier = _check_gates_1_2(
        out_dir, env_name, allow_ungated=allow_ungated,
        allow_proximity_qualified=allow_proximity_qualified, smoke=smoke,
    )
    s3_dir = _step3_dir(out_dir)
    shard_dir = s3_dir / f"enrich_shards_{env_name}"
    code_fp = compute_code_fingerprint(REPO_ROOT)

    markers = sorted(shard_dir.glob(".shard_*.done.json"))
    if not markers:
        raise FileNotFoundError(f"No committed Step 3A shards in {shard_dir}")
    items: list[dict[str, Any]] = []
    seen_item_ids: set[str] = set()
    seen_sids: set[int] = set()
    expected_ns: int | None = None
    arr_parts: dict[str, list[np.ndarray]] = {}
    delta_k = 3
    for mk in markers:
        stem = mk.name[1:].replace(".done.json", "")
        ok, reason, meta = verify_bundle_marker(mk, expected_fingerprint=(None if smoke else code_fp), required_files=[f"{stem}.json"])
        if not ok:
            raise RuntimeError(f"Invalid Step 3A shard {mk}: {reason}")
        if meta.get("num_shards") is not None:
            ns = int(meta["num_shards"])
            if expected_ns is None:
                expected_ns = ns
            elif expected_ns != ns:
                raise RuntimeError("Inconsistent num_shards in Step 3A shards")
        if meta.get("shard_id") is not None:
            seen_sids.add(int(meta["shard_id"]))
        d = json.loads((shard_dir / f"{stem}.json").read_text(encoding="utf-8"))
        delta_k = int(d.get("delta_k", 3))
        if not d["items"]:
            continue
        for it in d["items"]:
            iid = str(it["item_id"])
            if iid in seen_item_ids:
                raise RuntimeError(f"Duplicate item_id in Step 3A shards: {iid}")
            seen_item_ids.add(iid)
            items.append(it)
        for k in ("t0", "t1_grid", "t1_pool", "t1_pro", "t1_ha", "t2_rgb", "t2_pro", "t2_act", "t3_rgb", "t3_pro", "t3_act", "t4", "g", "u", "v"):
            arr_parts.setdefault(k, []).append(np.load(shard_dir / f"{stem}_{k}.npy", mmap_mode="r"))

    if expected_ns is not None and len(seen_sids) != expected_ns:
        raise RuntimeError(f"Missing Step 3A shards: got {sorted(seen_sids)}, expected {expected_ns}")

    n_items = len(items)
    uniq_goals = sorted({int(it["goal_id"]) for it in items})
    n_rev_items = sum(1 for it in items if it["is_reversal"])
    n_ctrl_items = n_items - n_rev_items
    uniq_rev_pairs = sorted({str(it.get("pair_id", it["item_id"])) for it in items if it["is_reversal"]})
    if len(uniq_goals) < 2 or ((not smoke) and (len(uniq_goals) < 20 or len(uniq_rev_pairs) < 50 or n_ctrl_items < 100)):
        res = {
            "env_name": env_name,
            "qualification_tier": qual_tier,
            "status": "UNDERPOWERED",
            "n_probe_items": n_items,
            "n_unique_goals": len(uniq_goals),
            "n_unique_rev_pairs": len(uniq_rev_pairs),
            "n_reversal_items": n_rev_items,
            "n_ctrl_items": n_ctrl_items,
            "goal_seeds_used": uniq_goals,
            "mechanism_assignment": "underpowered",
        }
        atomic_write_json(s3_dir / f"step3_report_{env_name}.json", res, indent=2)
        return res

    data = {k: np.concatenate([np.asarray(x) for x in v], axis=0) for k, v in arr_parts.items()}
    y = np.array([int(it["label"]) for it in items], dtype=np.int64)
    gids = np.array([int(it["goal_id"]) for it in items], dtype=np.int64)
    k_frames = int(data["t2_rgb"].shape[1])
    k_folds = max(2, min(int(n_folds), len(uniq_goals)))

    dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    tiers = [
        "leakage_gu", "T0_wm_score",
        "M0_ha_only", "M1_z_pro", "M2_z_vis", "T1_grid", "T1_pooled",
        "M4_raw_pro", "M5_raw_vis", "M6_raw_vp_zha",
        "T2_rgb", "T3_real", "T3_repeat", "T3_shuf", "T3_cross", "T4_full_state",
    ]
    oof_preds = {t: np.full(n_items, -1, dtype=np.int64) for t in tiers}
    eval_counts = {t: np.zeros(n_items, dtype=np.int64) for t in tiers}
    swap_errs: list[float] = []
    self_errs: list[float] = []
    donor_leaks = 0

    x_zero = np.zeros((n_items, 1), dtype=np.float32)
    ha_dim = int(data["t1_ha"].shape[1])
    t1_ha_safe = data["t1_ha"] if ha_dim > 0 else x_zero
    t2_act_safe = data["t2_act"] if data["t2_act"].shape[1] > 0 else np.zeros((n_items, 0), dtype=np.float32)

    t1_grid_flat = data["t1_grid"].reshape(n_items, -1, data["t1_grid"].shape[-2], data["t1_grid"].shape[-1])
    t1_ex = np.concatenate([data["t1_pro"], t1_ha_safe], axis=-1) if ha_dim > 0 else data["t1_pro"]
    t1_pooled_x = np.concatenate([data["t1_pool"], t1_ex], axis=-1)
    m1_z_pro_x = np.concatenate([data["t1_pro"], t1_ha_safe], axis=-1) if ha_dim > 0 else data["t1_pro"]
    m2_z_vis_ex = t1_ha_safe
    m4_raw_pro_ex = np.concatenate([data["t2_pro"], t1_ha_safe], axis=-1) if ha_dim > 0 else data["t2_pro"]
    m5_raw_vis_ex = np.concatenate([data["t1_pro"], t1_ha_safe], axis=-1) if ha_dim > 0 else data["t1_pro"]
    m6_raw_vp_ex = np.concatenate([data["t2_pro"], t1_ha_safe], axis=-1) if ha_dim > 0 else data["t2_pro"]
    t2_rgb_flat = data["t2_rgb"].reshape(n_items, -1, data["t2_rgb"].shape[-2], data["t2_rgb"].shape[-1])
    t2_ex = np.concatenate([data["t2_pro"], t2_act_safe], axis=-1) if t2_act_safe.shape[1] > 0 else data["t2_pro"]

    for fi in range(k_folds):
        te_goals = {g for gi, g in enumerate(uniq_goals) if gi % k_folds == fi}
        te_idx = np.where(np.array([int(g) in te_goals for g in gids], dtype=bool))[0]
        tr_idx = np.where(~np.array([int(g) in te_goals for g in gids], dtype=bool))[0]
        if tr_idx.size == 0 or te_idx.size == 0:
            raise RuntimeError(f"Empty train/test split in fold {fi}")

        # T0
        oof_preds["T0_wm_score"][te_idx] = (data["t0"][te_idx, 0] > data["t0"][te_idx, 1]).astype(np.int64)
        eval_counts["T0_wm_score"][te_idx] += 1

        # Vector tiers (shared action scaler!)
        for tn, xarr, sd_off in (
            ("leakage_gu", x_zero, 1),
            ("M0_ha_only", t1_ha_safe, 2),
            ("M1_z_pro", m1_z_pro_x, 3),
            ("T1_pooled", t1_pooled_x, 4),
            ("T4_full_state", data["t4"], 5),
        ):
            pr, sw, sf = _train_eval_vector_probe_shared_scaler(
                xarr[tr_idx], data["g"][tr_idx], data["u"][tr_idx], data["v"][tr_idx], y[tr_idx],
                xarr[te_idx], data["g"][te_idx], data["u"][te_idx], data["v"][te_idx],
                device=dev, epochs=epochs_vec, seed=fi * 31 + sd_off,
            )
            oof_preds[tn][te_idx] = pr
            eval_counts[tn][te_idx] += 1
            swap_errs.append(sw)
            self_errs.append(sf)

        # Nested spatial modality probes (identical Conv2d+head capacity, shared scaler!)
        for tn, g_arr, ex_arr, is_rgb, sd_off in (
            ("M2_z_vis", t1_grid_flat, m2_z_vis_ex, False, 6),
            ("T1_grid", t1_grid_flat, t1_ex, False, 7),
            ("M4_raw_pro", t1_grid_flat, m4_raw_pro_ex, False, 8),
            ("M5_raw_vis", t2_rgb_flat, m5_raw_vis_ex, True, 9),
            ("M6_raw_vp_zha", t2_rgb_flat, m6_raw_vp_ex, True, 10),
            ("T2_rgb", t2_rgb_flat, t2_ex, True, 11),
        ):
            pr, sw, sf = _train_eval_spatial_probe_shared_scaler(
                g_arr[tr_idx], ex_arr[tr_idx], data["g"][tr_idx], data["u"][tr_idx], data["v"][tr_idx], y[tr_idx],
                g_arr[te_idx], ex_arr[te_idx], data["g"][te_idx], data["u"][te_idx], data["v"][te_idx],
                device=dev, epochs=epochs_spatial, seed=fi * 31 + sd_off, is_u8_rgb=is_rgb,
            )
            oof_preds[tn][te_idx] = pr
            eval_counts[tn][te_idx] += 1
            swap_errs.append(sw)
            self_errs.append(sf)

        # T3 temporal controls built STRICTLY INSIDE train and test partitions (P0-18!)
        tr_ctrl, lk1 = _build_partition_temporal_controls(
            tr_idx, items, data["t3_rgb"], data["t3_pro"], data["t3_act"],
            k_frames=k_frames, delta_k=delta_k, rng=np.random.default_rng(fi * 101 + 1),
        )
        te_ctrl, lk2 = _build_partition_temporal_controls(
            te_idx, items, data["t3_rgb"], data["t3_pro"], data["t3_act"],
            k_frames=k_frames, delta_k=delta_k, rng=np.random.default_rng(fi * 101 + 2),
        )
        donor_leaks += lk1 + lk2
        for tname in ("T3_real", "T3_repeat", "T3_shuf", "T3_cross"):
            r_tr, p_tr, a_tr = tr_ctrl[tname]
            r_te, p_te, a_te = te_ctrl[tname]
            r_tr_f = r_tr.reshape(len(tr_idx), -1, r_tr.shape[-2], r_tr.shape[-1])
            r_te_f = r_te.reshape(len(te_idx), -1, r_te.shape[-2], r_te.shape[-1])
            ex_tr_t3 = np.concatenate([p_tr, a_tr], axis=-1) if a_tr.shape[1] > 0 else p_tr
            ex_te_t3 = np.concatenate([p_te, a_te], axis=-1) if a_te.shape[1] > 0 else p_te
            pr, sw, sf = _train_eval_spatial_probe_shared_scaler(
                r_tr_f, ex_tr_t3, data["g"][tr_idx], data["u"][tr_idx], data["v"][tr_idx], y[tr_idx],
                r_te_f, ex_te_t3, data["g"][te_idx], data["u"][te_idx], data["v"][te_idx],
                device=dev, epochs=epochs_spatial, seed=fi * 31 + 12, is_u8_rgb=True,
            )
            oof_preds[tname][te_idx] = pr
            eval_counts[tname][te_idx] += 1
            swap_errs.append(sw)
            self_errs.append(sf)

    # STRICT ASSERTIONS (P0-17, P0-18, P0-19)!
    if donor_leaks > 0:
        raise AssertionError(f"Cross-fold donor leakage detected: {donor_leaks}")
    if not swap_errs or max(swap_errs) > 1e-4 or max(self_errs) > 1e-4:
        raise AssertionError(f"Antisymmetry check failed: max_swap={max(swap_errs) if swap_errs else None}, max_self={max(self_errs) if self_errs else None}")
    for t in tiers:
        if not np.all(eval_counts[t] == 1) or not np.all(oof_preds[t] >= 0):
            raise AssertionError(f"Incomplete OOF predictions for tier {t}")

    correct = {t: (oof_preds[t] == y).astype(np.float64) for t in tiers}
    tier_stats = {}
    for t in tiers:
        gm: dict[int, list[float]] = {}
        for idx, g in enumerate(gids):
            gm.setdefault(int(g), []).append(float(correct[t][idx]))
        tier_stats[t] = goal_clustered_bootstrap_ci(gm, stat_fn=np.mean, n_boot=1000, seed=7)

    # Cohort-stratified both-sides-correct reversal pair accuracy!
    rev_pairs_map: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        if it.get("is_reversal", False):
            rev_pairs_map.setdefault(str(it.get("pair_id", it["item_id"])), []).append(idx)
    pair_both_correct: dict[str, dict[str, Any]] = {}
    for t in tiers:
        cohort_gm: dict[str, dict[int, list[float]]] = {
            "all_revs": {},
            "near_rev_all": {},
            "near_rev_wm_fail": {},
            "far_rev_phys": {},
        }
        for pid_s, idxs in rev_pairs_map.items():
            if len(idxs) < 2:
                continue
            both_ok = float(all(correct[t][i] > 0.5 for i in idxs))
            gid_p = int(items[idxs[0]]["goal_id"])
            coh = str(items[idxs[0]].get("cohort", "all_revs"))
            cohort_gm["all_revs"].setdefault(gid_p, []).append(both_ok)
            if coh in ("near_rev_wm_fail", "near_rev_wm_ok"):
                cohort_gm["near_rev_all"].setdefault(gid_p, []).append(both_ok)
            if coh == "near_rev_wm_fail":
                cohort_gm["near_rev_wm_fail"].setdefault(gid_p, []).append(both_ok)
            if coh == "far_rev_phys":
                cohort_gm["far_rev_phys"].setdefault(gid_p, []).append(both_ok)
        pair_both_correct[t] = {
            ck: goal_clustered_bootstrap_ci(gm, stat_fn=np.mean, n_boot=500, seed=13)
            for ck, gm in cohort_gm.items()
        }

    def _pair_stats(a_t: str, b_t: str) -> dict[str, Any]:
        ca = correct[a_t] > 0.5
        cb = correct[b_t] > 0.5
        gd: dict[int, list[float]] = {}
        for idx, g in enumerate(gids):
            gd.setdefault(int(g), []).append(float(cb[idx]) - float(ca[idx]))
        return {
            "mcnemar_descriptive": mcnemar_exact_test(int(np.sum(cb & ~ca)), int(np.sum(ca & ~cb))),
            "goal_clustered_diff_ci": goal_clustered_bootstrap_ci(gd, stat_fn=np.mean, n_boot=1000, seed=19),
            "goal_clustered_sign_flip": goal_clustered_sign_flip_test(gd, n_perm=2000, seed=23, equal_goal_weight=False),
        }

    paired = {
        "T1_grid_vs_leakage": _pair_stats("leakage_gu", "T1_grid"),
        "T0_to_T1_grid": _pair_stats("T0_wm_score", "T1_grid"),
        "M0_to_M1_z_pro": _pair_stats("M0_ha_only", "M1_z_pro"),
        "M0_to_M2_z_vis": _pair_stats("M0_ha_only", "M2_z_vis"),
        "M1_to_T1_add_z_vis": _pair_stats("M1_z_pro", "T1_grid"),
        "M2_to_T1_add_z_pro": _pair_stats("M2_z_vis", "T1_grid"),
        "T1_to_M4_raw_pro": _pair_stats("T1_grid", "M4_raw_pro"),
        "T1_to_M5_raw_vis": _pair_stats("T1_grid", "M5_raw_vis"),
        "T1_to_M6_raw_vp_zha": _pair_stats("T1_grid", "M6_raw_vp_zha"),
        "M6_to_T2_raw_hist_act": _pair_stats("M6_raw_vp_zha", "T2_rgb"),
        "T1_grid_to_T2": _pair_stats("T1_grid", "T2_rgb"),
        "T2_to_T3_real": _pair_stats("T2_rgb", "T3_real"),
        "T3_real_vs_repeat": _pair_stats("T3_repeat", "T3_real"),
        "T3_real_vs_shuf": _pair_stats("T3_shuf", "T3_real"),
        "T3_real_vs_cross": _pair_stats("T3_cross", "T3_real"),
        "T3_real_to_T4": _pair_stats("T3_real", "T4_full_state"),
    }

    # Holm-Bonferroni correction across the predeclared modality & mechanism contrasts.
    predeclared_p = {
        k: paired[k]["goal_clustered_sign_flip"]["p_greater"]
        for k in (
            "T0_to_T1_grid",
            "T1_to_M4_raw_pro",
            "T1_to_M5_raw_vis",
            "T1_to_M6_raw_vp_zha",
            "M6_to_T2_raw_hist_act",
            "T2_to_T3_real",
        )
    }
    holm_p = holm_bonferroni_adjust(predeclared_p)
    for k, adj_p in holm_p.items():
        paired[k]["holm_adjusted_p_greater"] = adj_p

    # Complete 2x2 Mechanism-C contingency (incl. error cancellations, P1-04!).
    pok = np.array([bool(it["pred_correct"]) for it in items], dtype=bool)
    rok = np.array([bool(it["real_latent_correct"]) for it in items], dtype=bool)
    bridge = {
        "pred_ok_real_ok": int(np.sum(pok & rok)),
        "pred_ok_real_fail_cancellation": int(np.sum(pok & ~rok)),
        "pred_fail_real_ok_dynamics": int(np.sum(~pok & rok)),
        "pred_fail_real_fail_joint_dyn_or_cost": int(np.sum(~pok & ~rok)),
        "pred_ranking_accuracy": float(np.mean(pok)),
        "realized_latent_ranking_accuracy": float(np.mean(rok)),
    }

    def _beats_clustered_holm(key: str) -> bool:
        ci = paired[key]["goal_clustered_diff_ci"]
        adj_p = paired[key].get("holm_adjusted_p_greater")
        ci_ok = bool(ci["ci_valid"] and ci["ci_low"] is not None and ci["ci_low"] > 0.0)
        if adj_p is not None:
            return bool(ci_ok and float(adj_p) < 0.05)
        return ci_ok

    # Cautious descriptive attribution tags (Plan v2.1: avoid overclaiming encoder loss from confounded deltas!).
    mechs = []
    if _beats_clustered_holm("T1_grid_vs_leakage") and _beats_clustered_holm("T0_to_T1_grid"):
        mechs.append("unused_latent_info")
    if _beats_clustered_holm("T1_to_M5_raw_vis"):
        mechs.append("incremental_visual_decodability")
    if _beats_clustered_holm("T1_to_M4_raw_pro"):
        mechs.append("incremental_proprio_decodability")
    if _beats_clustered_holm("T1_to_M6_raw_vp_zha"):
        mechs.append("incremental_obs_decodability")
    if _beats_clustered_holm("M6_to_T2_raw_hist_act"):
        mechs.append("incremental_action_history_encoding")
    if (
        _beats_clustered_holm("T2_to_T3_real")
        and _beats_clustered_holm("T3_real_vs_repeat")
        and _beats_clustered_holm("T3_real_vs_shuf")
        and _beats_clustered_holm("T3_real_vs_cross")
    ):
        mechs.append("extended_history_gain")
    mech_label = "unresolved" if not mechs else (mechs[0] if len(mechs) == 1 else "mixed:" + "+".join(mechs))

    res = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "qualification_tier": qual_tier,
        "status": "SMOKE_NON_SCIENTIFIC" if smoke else "COMPLETE",
        "ha_dim": ha_dim,
        "n_probe_items": n_items,
        "n_unique_goals": len(uniq_goals),
        "n_unique_rev_pairs": len(uniq_rev_pairs),
        "k_folds": int(k_folds),
        "n_reversal_items": n_rev_items,
        "n_wm_correct_reversal_items": int(sum(1 for it in items if it["is_reversal"] and it["pred_correct"])),
        "cohort_item_counts": {
            c: int(sum(1 for it in items if it.get("cohort") == c))
            for c in ("near_rev_wm_fail", "near_rev_wm_ok", "far_rev_phys", "non_rev_ctrl")
        },
        "cross_fold_donor_leaks": int(donor_leaks),
        "max_raw_antisymmetry_swap_error": float(max(swap_errs)),
        "max_raw_antisymmetry_self_error": float(max(self_errs)),
        "goal_seeds_used": uniq_goals,
        "tier_accuracies": tier_stats,
        "pair_both_correct_accuracies": pair_both_correct,
        "paired_tests": paired,
        "holm_adjusted_p_greater": holm_p,
        "mechanism_c_bridge": bridge,
        "mechanism_assignment": mech_label,
    }
    atomic_write_json(s3_dir / f"step3_report_{env_name}.json", res, indent=2)
    return res


def _fmt_num(val: Any, spec: str = ".3f") -> str:
    if val is None:
        return "-"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(fv):
        return "-"
    return format(fv, spec)


def run_step3_aggregate(envs: list[str], out_dir: Path) -> dict[str, Any]:
    clean_envs = validate_env_list(envs)
    s3_dir = _step3_dir(out_dir)
    env_reps = {e: json.loads((s3_dir / f"step3_report_{e}.json").read_text(encoding="utf-8")) for e in clean_envs}
    rep = {"plan_version": "v2.1", "envs": env_reps}
    atomic_write_json(s3_dir / "step3_report.json", rep, indent=2)
    lines = [
        "# LNDI Step 3 — Mechanism Localization Report (Plan v2.1)",
        "",
        "| Env | Status | Tier | RevPairs | Goals | Mechanism | Swap Err | `T0` | `M1_zp` | `M2_zv` | `T1_grid` | `M4_rp` | `M5_rv` | `T2_rgb` | `T3_real` | `T4` |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e, er in env_reps.items():
        if er.get("status") == "UNDERPOWERED":
            lines.append(f"| `{e}` | `UNDERPOWERED` | `{er.get('qualification_tier','?')}` | {er.get('n_unique_rev_pairs','-')} | {er['n_unique_goals']} | `underpowered` | - | - | - | - | - | - | - | - | - | - |")
            continue
        ta = er.get("tier_accuracies", {})
        lines.append(
            f"| `{e}` | `{er['status']}` | `{er.get('qualification_tier','?')}` | {er.get('n_unique_rev_pairs','-')} | {er['n_unique_goals']} | `{er['mechanism_assignment']}` | "
            f"{_fmt_num(er.get('max_raw_antisymmetry_swap_error'), '.2e')} | {_fmt_num(ta.get('T0_wm_score', {}).get('estimate'))} | "
            f"{_fmt_num(ta.get('M1_z_pro', {}).get('estimate'))} | {_fmt_num(ta.get('M2_z_vis', {}).get('estimate'))} | "
            f"{_fmt_num(ta.get('T1_grid', {}).get('estimate'))} | {_fmt_num(ta.get('M4_raw_pro', {}).get('estimate'))} | {_fmt_num(ta.get('M5_raw_vis', {}).get('estimate'))} | "
            f"{_fmt_num(ta.get('T2_rgb', {}).get('estimate'))} | {_fmt_num(ta.get('T3_real', {}).get('estimate'))} | {_fmt_num(ta.get('T4_full_state', {}).get('estimate'))} |"
        )
    atomic_write_text(s3_dir / "step3_report.md", "\n".join(lines) + "\n")
    return rep


def generate_master_report(out_dir: Path, envs: list[str]) -> dict[str, Any]:
    """Consolidate matching-fingerprint Steps 0-3 and certify Set C lock from actual recorded seeds (incl. Step 2B!)."""
    base = Path(out_dir)
    clean_envs = validate_env_list(envs)
    code_fp = compute_code_fingerprint(REPO_ROOT)
    master: dict[str, Any] = {"plan_version": "v2.1", "envs": clean_envs, "code_fingerprint": code_fp}
    all_seeds: list[int] = []
    stale_skipped: list[str] = []

    for key, rel, fp_field in (
        ("step0", "step0/step0_report.json", "code_fingerprint"),
        ("step1", "step1/step1_report.json", None),
        ("step2", "step2/step2_report.json", None),
        ("step3", "step3/step3_report.json", None),
    ):
        p = base / rel
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        if fp_field and obj.get(fp_field) not in (None, code_fp):
            stale_skipped.append(f"{key}:{obj.get(fp_field)}")
            continue
        master[key] = obj
        if key == "step1":
            for er in obj.get("envs", {}).values():
                all_seeds.extend(er.get("calib", {}).get("goal_seeds", []))
                all_seeds.extend(er.get("goal_seeds_used", []))
        elif key == "step2":
            for er in obj.get("envs", {}).values():
                all_seeds.extend(er.get("goal_seeds_used", []))
        elif key == "step3":
            for er in obj.get("envs", {}).values():
                all_seeds.extend(er.get("goal_seeds_used", []))

    set_c_audit = verify_manifest_set_c_locked(all_seeds)
    master["set_c_audit"] = set_c_audit
    master["stale_reports_skipped"] = stale_skipped
    atomic_write_json(base / "prob_phase_master_report.json", master, indent=2)

    lines = [
        "# LNDI Prob Phase — Master Diagnostic Summary (Plan v2.1)",
        "",
        f"- **Code Fingerprint:** `{code_fp}`",
        f"- **Step 0 Parity:** `{master.get('step0', {}).get('overall_pass', 'NOT_RUN')}`",
        f"- **Gate 1 (Prevalence):** `{master.get('step1', {}).get('gate1_verdict', 'NOT_RUN')}`",
        f"- **Gate 2 (Operational Impact):** `{master.get('step2', {}).get('gate2_verdict', 'NOT_RUN')}`",
        f"- **Set C Lock Audit (from actual manifests across Steps 1/2B/3):** `{set_c_audit['set_c_locked_verified']}` (`{set_c_audit['n_seeds_checked']}` seeds checked, `{set_c_audit['n_set_c_violations']}` violations)",
    ]
    if "step1" in master:
        lines.append("")
        lines.append("| Env | Gate 1 Verdict | Qualification Tier | Gate 2 Verdict | Step 3 Mechanism |")
        lines.append("|---|---|---|---|---|")
        for e in clean_envs:
            e1 = master.get("step1", {}).get("envs", {}).get(e, {})
            e2 = master.get("step2", {}).get("envs", {}).get(e, {})
            e3 = master.get("step3", {}).get("envs", {}).get(e, {})
            lines.append(
                f"| `{e}` | `{e1.get('env_verdict', 'NOT_RUN')}` | `{e1.get('qualification_tier', 'N/A')}` | "
                f"`{e2.get('env_verdict', 'NOT_RUN')}` | `{e3.get('mechanism_assignment', 'NOT_RUN')}` |"
            )
    if stale_skipped:
        lines.append(f"- **Stale Reports Excluded:** `{stale_skipped}`")
    atomic_write_text(base / "prob_phase_master_report.md", "\n".join(lines) + "\n")
    return master
