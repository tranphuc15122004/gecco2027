"""Step 1 — Estimate natural LNDI prevalence across distance deciles (remediated post-Codex audit).

Fixes:
- P0-05: Exact argmax_{u,v} min(J1(u)-J1(v), J2(v)-J2(u)) reversal selector.
- P0-06: Per-repetition joint (phys_ok & is_near_in & wm_fail_strict) logging and 2-batch confirmation.
- P0-07: Exact-stratum + caliper matched-control excess estimator (no PASS without matched controls).
- P0-08: Fail-closed Gate 1 requiring >=2 validated envs, full-frame goal support & rare-event upper bounds.
- P0-09: Strict 5-category WM ranking taxonomy (separates strict_ambiguity from asymmetric_low_margin).
- P0-23: Immutable experiment_fingerprint, hidden temp files, atomic bundle markers, stable work IDs.
- P0-24: Step 0 verification, primary-first representative 50-pair benchmark (no fake /32 projection).
- P1-01/02: Full-frame HT + Hajek ratio estimators across both d_in & d_obs deciles.
- P1-06/07: Full horizon_blocks saved (no H5 truncation!) + CEM top candidate bank saved.
- P1-12/14: Read-only mmap .npy latents, chunked pairwise distances, batched perturbation confirmation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lndi_diag.accounting import LndiComputeLedger
from lndi_diag.env_adapter import (
    REPO_ROOT,
    ContinuousEpisodeSession,
    LndiDinoWMAdapter,
    deserialize_snap,
    serialize_snap,
)
from lndi_diag.manifest import (
    ExperimentLock,
    atomic_publish_bundle,
    atomic_write_json,
    atomic_write_npy,
    atomic_write_text,
    compute_code_fingerprint,
    file_sha256_fast,
    validate_env_list,
    verify_bundle_marker,
)
from lndi_diag.perturbation import (
    calibrate_local_perturbation_sigma,
    confirm_pair_local_perturbations,
)
from lndi_diag.planners import RateMatchedCEMPlanner, propose_physical_cmaes_plans
from lndi_diag.splits import allocate_goal_seeds
from lndi_diag.stats import (
    WM_RANKING_CATEGORIES,
    classify_wm_ranking,
    evaluate_2eta_bridge,
    is_wm_ranking_failure_broad,
    is_wm_ranking_failure_strict,
    match_controls_and_estimate_excess,
    overlap_weighted_excess_and_ci,
    select_best_physical_reversal,
    survey_rate_and_clustered_ci,
)


def _step1_dir(out_dir: Path) -> Path:
    d = Path(out_dir) / "step1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _verify_step0_ready(out_dir: Path, smoke: bool = False) -> dict[str, Any]:
    p = Path(out_dir) / "step0" / "step0_report.json"
    if not p.exists():
        if smoke:
            return {"envs": {}}
        raise RuntimeError(f"Step 1 requires passed Step 0 report at {p}")
    rep = json.loads(p.read_text(encoding="utf-8"))
    if not rep.get("overall_pass", False):
        raise RuntimeError("Step 1 blocked: Step 0 overall_pass is False.")
    cur_fp = compute_code_fingerprint(REPO_ROOT)
    if (not smoke) and rep.get("code_fingerprint") != cur_fp:
        raise RuntimeError(
            f"Step 1 blocked: Step 0 code_fingerprint={rep.get('code_fingerprint')} != current={cur_fp}. Re-run Step 0."
        )
    return rep


def _run_continuous_goal_group(
    adapter: LndiDinoWMAdapter,
    goal_seed: int,
    n_episodes: int,
    n_blocks: int,
    diag_blocks: tuple[int, ...],
    horizon_blocks: int,
    cem_samples: int,
    cem_iters: int,
    cem_topk: int,
    layout_regime: str,
    same_start: bool,
    stratum_tag: str,
    ledger: LndiComputeLedger,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grp = adapter.sample_shared_goal_group(
        goal_seed=goal_seed, n_episodes=n_episodes,
        layout_regime=layout_regime, same_start=same_start, ledger=ledger,
    )
    zg = adapter.encode_obs_batch([[grp["goal_obs"]]], ledger=ledger)
    planner = RateMatchedCEMPlanner(
        adapter, horizon_blocks=horizon_blocks, num_samples=cem_samples,
        opt_steps=cem_iters, topk=cem_topk,
    )
    episodes_meta: list[dict[str, Any]] = []
    diag_records: list[dict[str, Any]] = []

    for ep_idx, init_snap in enumerate(grp["start_snaps"]):
        sess = ContinuousEpisodeSession(adapter, init_snap, ledger=ledger)
        ep_id = f"{adapter.env_name}_{stratum_tag}_g{goal_seed}_e{ep_idx}"
        ep_coll_any = False
        ep_diag_tmp: list[dict[str, Any]] = []
        ep_actions: list[list[float]] = []

        for t in range(n_blocks):
            hist_obs, hist_acts = sess.get_wm_history()
            zh = adapter.encode_obs_batch([hist_obs], ledger=ledger)
            plan_seed = int(goal_seed * 10007 + ep_idx * 131 + t * 17)
            best_plan, best_score, c_bank, c_scores = planner.plan(
                zh, hist_acts if adapter.num_hist > 1 else None, zg, seed=plan_seed, ledger=ledger
            )
            if t in diag_blocks:
                ha_emb = adapter.encode_hist_actions(hist_acts if adapter.num_hist > 1 else None, batch_size=1)
                cur_snap = sess.current_snap()
                had_c = any(c > 0 for c in sess.contact_history[-adapter.num_hist :])
                geom_clr = adapter.compute_geometric_clearance(cur_snap)
                cur_st = sess.state_history[-1]
                progress = adapter.compute_primary_utility(cur_st, grp["goal_state"])
                top_idx = np.argsort(c_scores)[-min(8, len(c_scores)) :]
                ep_diag_tmp.append({
                    "rec_id": f"{ep_id}_t{t}",
                    "goal_id": int(goal_seed),
                    "ep_id": ep_id,
                    "ep_idx": int(ep_idx),
                    "block_t": int(t),
                    "horizon_blocks": int(horizon_blocks),
                    "stratum": stratum_tag,
                    "layout_regime": layout_regime,
                    "same_start": bool(same_start),
                    "init_snap": serialize_snap(init_snap),
                    "state_snap": serialize_snap(cur_snap),
                    "prefix_actions": sess.prefix_actions_array().tolist(),
                    "hist_actions": hist_acts.tolist(),
                    "goal_state": [float(x) for x in grp["goal_state"].tolist()],
                    "cur_state": [float(x) for x in cur_st.tolist()],
                    "cur_full_state": [float(x) for x in sess.full_state_history[-1].tolist()],
                    "cem_plan": best_plan.tolist(),  # FULL horizon preserved (P1-06)!
                    "cem_score": float(best_score),
                    "cem_top_plans": c_bank[top_idx].tolist(),
                    "cem_top_scores": [float(x) for x in c_scores[top_idx].tolist()],
                    "actual_collision": bool(had_c),
                    "geometric_clearance": float(geom_clr),
                    "progress": float(progress),
                    "zv": zh["visual"].squeeze(0).cpu().numpy().astype(np.float32),
                    "zp": zh["proprio"].squeeze(0).cpu().numpy().astype(np.float32),
                    "ha_emb": ha_emb.squeeze(0).cpu().numpy().astype(np.float32),
                })

            ep_actions.append([float(x) for x in best_plan[0].tolist()])
            obs_next = sess.step_block(best_plan[0])
            if obs_next["n_contacts"] > 0:
                ep_coll_any = True

        final_st = sess.state_history[-1]
        succ = adapter.compute_benchmark_success(final_st, grp["goal_state"])
        u_fin = adapter.compute_primary_utility(final_st, grp["goal_state"])
        iou_fin = adapter.compute_secondary_iou(final_st, grp["goal_state"])
        episodes_meta.append({
            "ep_id": ep_id,
            "ep_idx": int(ep_idx),
            "goal_id": int(goal_seed),
            "stratum": stratum_tag,
            "success": bool(succ),
            "final_utility": float(u_fin),
            "final_iou": float(iou_fin),
            "actual_collision": bool(ep_coll_any),
            "n_blocks": int(n_blocks),
            "executed_actions": ep_actions,
        })
        for rec in ep_diag_tmp:
            rec["ep_success"] = bool(succ)
            rec["ep_final_utility"] = float(u_fin)
            rec["ep_final_iou"] = float(iou_fin)
            diag_records.append(rec)

    meta = {
        "goal_id": int(goal_seed),
        "env_name": adapter.env_name,
        "stratum": stratum_tag,
        "layout_regime": layout_regime,
        "same_start": bool(same_start),
        "wall_x": grp["wall_x"],
        "hole_y": grp["hole_y"],
        "goal_state": [float(x) for x in grp["goal_state"].tolist()],
        "episodes": episodes_meta,
    }
    return meta, diag_records


def _publish_latent_records_npy(
    target_dir: Path,
    stem: str,
    metas: list[dict[str, Any]],
    recs: list[dict[str, Any]],
    manifest_meta: dict[str, Any],
) -> None:
    """Publish uncompressed .npy latents (mmap-ready) + JSON metadata + commit marker LAST (P0-23, P1-12)."""
    json_recs = []
    zv_list, zp_list, ha_list = [], [], []
    for idx, r in enumerate(recs):
        jr = {k: v for k, v in r.items() if k not in ("zv", "zp", "ha_emb")}
        jr["arr_idx"] = idx
        json_recs.append(jr)
        zv_list.append(r["zv"])
        zp_list.append(r["zp"])
        ha_list.append(r["ha_emb"])
    zv_arr = np.stack(zv_list, axis=0) if zv_list else np.zeros((0,), dtype=np.float32)
    zp_arr = np.stack(zp_list, axis=0) if zp_list else np.zeros((0,), dtype=np.float32)
    ha_arr = np.stack(ha_list, axis=0) if ha_list else np.zeros((0,), dtype=np.float32)

    p_zv = target_dir / f"{stem}_zv.npy"
    p_zp = target_dir / f"{stem}_zp.npy"
    p_ha = target_dir / f"{stem}_ha.npy"
    p_js = target_dir / f"{stem}.json"
    p_mk = target_dir / f".{stem}.done.json"

    atomic_publish_bundle(
        marker_path=p_mk,
        file_writers=[
            (p_zv, lambda p: atomic_write_npy(p, zv_arr)),
            (p_zp, lambda p: atomic_write_npy(p, zp_arr)),
            (p_ha, lambda p: atomic_write_npy(p, ha_arr)),
            (p_js, lambda p: atomic_write_json(p, {"groups": metas, "records": json_recs}, indent=None)),
        ],
        manifest_meta=manifest_meta,
    )


def _pairwise_distances_chunked_mmap(
    zv: np.ndarray,
    zp: np.ndarray,
    ha_emb: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    alpha_p: float = 1.0,
    alpha_a: float = 1.0,
    chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Chunked vectorized distances over read-only mmap arrays (prevents 15 GiB float64 OOM, P1-12!)."""
    n = int(len(idx1))
    d_vis = np.empty(n, dtype=np.float64)
    d_pro = np.empty(n, dtype=np.float64)
    d_act = np.empty(n, dtype=np.float64)
    d_obs = np.empty(n, dtype=np.float64)
    d_in = np.empty(n, dtype=np.float64)
    has_act = (ha_emb.ndim >= 2 and ha_emb.shape[1] > 0)

    for s0 in range(0, n, int(chunk_size)):
        s1 = min(n, s0 + int(chunk_size))
        a = idx1[s0:s1]
        b = idx2[s0:s1]
        dv = (np.asarray(zv[a], dtype=np.float32) - np.asarray(zv[b], dtype=np.float32)).reshape(s1 - s0, -1)
        dp = (np.asarray(zp[a], dtype=np.float32) - np.asarray(zp[b], dtype=np.float32)).reshape(s1 - s0, -1)
        rv = np.sqrt(np.maximum(np.mean(dv * dv, axis=-1, dtype=np.float64), 0.0))
        rp = np.sqrt(np.maximum(np.mean(dp * dp, axis=-1, dtype=np.float64), 0.0))
        d_o = np.sqrt(rv * rv + alpha_p * rp * rp)
        if has_act:
            da = (np.asarray(ha_emb[a], dtype=np.float32) - np.asarray(ha_emb[b], dtype=np.float32)).reshape(s1 - s0, -1)
            ra = np.sqrt(np.maximum(np.mean(da * da, axis=-1, dtype=np.float64), 0.0))
        else:
            ra = np.zeros(s1 - s0, dtype=np.float64)
        d_i = np.sqrt(d_o * d_o + alpha_a * ra * ra)
        d_vis[s0:s1] = rv
        d_pro[s0:s1] = rp
        d_act[s0:s1] = ra
        d_obs[s0:s1] = d_o
        d_in[s0:s1] = d_i
    return {"d_vis": d_vis, "d_pro": d_pro, "d_act": d_act, "d_obs": d_obs, "d_in": d_in}


def _enumerate_same_goal_pairs(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    by_bucket: dict[tuple[str, int, int, int], list[int]] = {}
    for i, r in enumerate(records):
        key = (str(r["stratum"]), int(r["horizon_blocks"]), int(r["goal_id"]), int(r["block_t"]))
        by_bucket.setdefault(key, []).append(i)
    i1, i2 = [], []
    for key in sorted(by_bucket.keys()):
        idxs = by_bucket[key]
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i1.append(idxs[a])
                i2.append(idxs[b])
    return np.asarray(i1, dtype=np.int64), np.asarray(i2, dtype=np.int64)


def run_step1_calib(
    env_name: str,
    out_dir: Path,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    n_goals: int = 20,
    n_eps: int = 8,
    n_blocks: int = 10,
    diag_blocks: tuple[int, ...] = (4, 5, 6, 7),
    horizon_blocks: int = 3,
    cem_samples: int = 32,
    cem_iters: int = 3,
    cem_topk: int = 8,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
    smoke: bool = False,
    require_cuda: bool = False,
) -> dict[str, Any]:
    _verify_step0_ready(out_dir, smoke=smoke)
    s1_dir = _step1_dir(out_dir)
    ledger = LndiComputeLedger()
    ledger.start_timer()
    code_fp = compute_code_fingerprint(REPO_ROOT)

    adapter = LndiDinoWMAdapter(
        env_name=env_name, device=device, use_sdpa=use_sdpa,
        vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
        load_wm=True, require_cuda=require_cuda,
    )
    ledger.record_init_time(adapter.init_wall_clock_sec)
    goal_seeds = allocate_goal_seeds("B_cal", n_goals, env_name=env_name)
    all_recs: list[dict[str, Any]] = []
    goal_obs_by_id: dict[int, dict[str, Any]] = {}
    for gs in goal_seeds:
        grp_meta, recs = _run_continuous_goal_group(
            adapter=adapter, goal_seed=gs, n_episodes=n_eps, n_blocks=n_blocks,
            diag_blocks=diag_blocks, horizon_blocks=horizon_blocks,
            cem_samples=cem_samples, cem_iters=cem_iters, cem_topk=cem_topk,
            layout_regime="in_dist", same_start=False, stratum_tag="primary", ledger=ledger,
        )
        all_recs.extend(recs)
        g_st = np.asarray(grp_meta["goal_state"], dtype=np.float32)
        lsnap = {"wall_x": grp_meta["wall_x"], "hole_y": grp_meta["hole_y"]} if env_name == "wall" else None
        goal_obs_by_id[int(gs)] = adapter.render_goal_obs(g_st, layout_snap=lsnap, ledger=ledger)

    zv = np.stack([r["zv"] for r in all_recs], axis=0)
    zp = np.stack([r["zp"] for r in all_recs], axis=0)
    ha = np.stack([r["ha_emb"] for r in all_recs], axis=0)
    idx1, idx2 = _enumerate_same_goal_pairs(all_recs)
    dists = _pairwise_distances_chunked_mmap(
        zv, zp, ha, idx1, idx2,
        alpha_p=adapter.retrieval_alpha_proprio, alpha_a=adapter.retrieval_alpha_action,
    )

    rng = np.random.default_rng(20099 + (1 if env_name == "pusht" else 2))
    sample_idx = rng.choice(len(all_recs), size=min(len(all_recs), 64), replace=False)
    pos_margins: list[float] = []
    for ri in sample_idx:
        rec = all_recs[int(ri)]
        zh = {
            "visual": torch.from_numpy(rec["zv"]).unsqueeze(0).to(adapter.device),
            "proprio": torch.from_numpy(rec["zp"]).unsqueeze(0).to(adapter.device),
        }
        zg = adapter.encode_obs_batch([[goal_obs_by_id[int(rec["goal_id"])]]], ledger=ledger)
        u_a = rng.uniform(adapter.action_low, adapter.action_high, size=(4, adapter.block_horizon, adapter.action_dim)).astype(np.float32)
        v_a = rng.uniform(adapter.action_low, adapter.action_high, size=(4, adapter.block_horizon, adapter.action_dim)).astype(np.float32)
        ha_r = np.asarray(rec["hist_actions"], dtype=np.float32) if adapter.num_hist > 1 else None
        ju, _ = adapter.predict_final_return_batch(zh, zg, u_a, hist_actions=ha_r, ledger=ledger)
        jv, _ = adapter.predict_final_return_batch(zh, zg, v_a, hist_actions=ha_r, ledger=ledger)
        diff = np.abs(ju - jv)
        pos_margins.extend(diff[diff > 0].tolist())

    d_obs, d_in = dists["d_obs"], dists["d_in"]
    d_vis, d_pro = dists["d_vis"], dists["d_pro"]
    p_arr = np.asarray(pos_margins, dtype=np.float64) if pos_margins else np.array([1e-5], dtype=np.float64)

    # Outcome-blind local last-block perturbation calibration strictly on B_cal (Plan v2.1).
    cand_sigmas = (0.015,) if smoke else (0.005, 0.010, 0.015, 0.020)
    local_pert_cal = calibrate_local_perturbation_sigma(
        adapter=adapter,
        calib_records=all_recs,
        candidate_sigmas=cand_sigmas,
        max_disp_ratio=0.07,
        max_clip_rate=0.05,
        n_probes=8 if smoke else 32,
        reps=3 if smoke else 6,
        seed=2027,
        use_prefix_replay=True,
        ledger=ledger,
    )
    ledger.stop_timer()

    calib = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "smoke": bool(smoke),
        "block": "B_cal",
        "primary_distance_metric": "d_obs",
        "goal_seeds": [int(x) for x in goal_seeds],
        "n_goals": int(n_goals),
        "n_eps_per_goal": int(n_eps),
        "n_diag_records": int(len(all_recs)),
        "n_pairs": int(len(idx1)),
        "d_obs_p1": float(np.quantile(d_obs, 0.01)),
        "d_obs_p5": float(np.quantile(d_obs, 0.05)),
        "d_obs_p10": float(np.quantile(d_obs, 0.10)),
        "d_obs_deciles": [float(np.quantile(d_obs, q)) for q in np.linspace(0.1, 0.9, 9)],
        "d_in_p1": float(np.quantile(d_in, 0.01)),
        "d_in_p5": float(np.quantile(d_in, 0.05)),
        "d_in_p10": float(np.quantile(d_in, 0.10)),
        "d_in_deciles": [float(np.quantile(d_in, q)) for q in np.linspace(0.1, 0.9, 9)],
        "d_vis_p1": float(np.quantile(d_vis, 0.01)),
        "d_vis_p5": float(np.quantile(d_vis, 0.05)),
        "d_vis_p10": float(np.quantile(d_vis, 0.10)),
        "d_vis_deciles": [float(np.quantile(d_vis, q)) for q in np.linspace(0.1, 0.9, 9)],
        "d_pro_p1": float(np.quantile(d_pro, 0.01)),
        "d_pro_p5": float(np.quantile(d_pro, 0.05)),
        "d_pro_p10": float(np.quantile(d_pro, 0.10)),
        "d_pro_deciles": [float(np.quantile(d_pro, q)) for q in np.linspace(0.1, 0.9, 9)],
        "eps_pred": float(max(np.quantile(p_arr, 0.10), 1e-6)),
        "pred_margin_median": float(np.median(p_arr)),
        "pred_margin_p90": float(np.quantile(p_arr, 0.90)),
        "gamma_phys": 0.10,
        "pert_mode": str(local_pert_cal["pert_mode"]),
        "pert_sigma_frac": float(local_pert_cal["selected_sigma_frac"]),
        "local_pert_calibration": local_pert_cal,
        "retrieval_alpha_proprio": float(adapter.retrieval_alpha_proprio),
        "retrieval_alpha_action": float(adapter.retrieval_alpha_action),
        "planning_alpha_proprio": float(adapter.planning_alpha_proprio),
        "ledger": ledger.to_dict(),
    }
    atomic_write_json(s1_dir / f"step1_calib_{env_name}.json", calib, indent=2)
    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return calib


def run_step1_collect(
    env_name: str,
    out_dir: Path,
    shard_id: int = 0,
    num_shards: int = 1,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    n_goals: int = 60,
    n_eps: int = 8,
    n_blocks: int = 10,
    diag_blocks: tuple[int, ...] = (4, 5, 6, 7),
    horizon_blocks: int = 3,
    cem_samples: int = 32,
    cem_iters: int = 3,
    cem_topk: int = 8,
    n_same_start_goals: int = 12,
    include_ood_wall: bool = False,
    n_ood_wall_goals: int = 15,
    run_horizon_sensitivity: bool = False,
    prev_goal_offset: int = 0,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
    smoke: bool = False,
    require_cuda: bool = False,
) -> dict[str, Any]:
    _verify_step0_ready(out_dir, smoke=smoke)
    s1_dir = _step1_dir(out_dir)
    shard_dir = s1_dir / f"collect_shards_{env_name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    code_fp = compute_code_fingerprint(REPO_ROOT)
    calib_path = s1_dir / f"step1_calib_{env_name}.json"
    calib_hash = file_sha256_fast(calib_path) if calib_path.exists() else None

    base_off = int(prev_goal_offset)
    jobs: list[tuple[str, int, str, bool, int, int, int]] = []
    for gs in allocate_goal_seeds("B_prev", n_goals, env_name=env_name, offset=base_off):
        jobs.append(("primary", gs, "in_dist", False, horizon_blocks, cem_samples, cem_iters))
    if env_name == "pusht" and n_same_start_goals > 0:
        for gs in allocate_goal_seeds("B_prev", n_same_start_goals, env_name=env_name, offset=base_off + 200):
            jobs.append(("same_start", gs, "in_dist", True, horizon_blocks, cem_samples, cem_iters))
    if env_name == "wall" and include_ood_wall and n_ood_wall_goals > 0:
        for gs in allocate_goal_seeds("B_prev", n_ood_wall_goals, env_name=env_name, offset=base_off + 400):
            jobs.append(("ood_shifted", gs, "ood_shifted", False, horizon_blocks, cem_samples, cem_iters))
    if run_horizon_sensitivity:
        n_s = min(10, max(2, n_goals // 6))
        for gs in allocate_goal_seeds("B_prev", n_s, env_name=env_name, offset=base_off + 600):
            jobs.append(("sens_h5", gs, "in_dist", False, 5, cem_samples * 2, cem_iters))

    my_jobs = [jb for idx, jb in enumerate(jobs) if idx % int(num_shards) == int(shard_id)]
    ledger = LndiComputeLedger()
    ledger.start_timer()
    metas: list[dict[str, Any]] = []
    recs: list[dict[str, Any]] = []

    if my_jobs:
        adapter = LndiDinoWMAdapter(
            env_name=env_name, device=device, use_sdpa=use_sdpa,
            vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
            load_wm=True, require_cuda=require_cuda,
        )
        ledger.record_init_time(adapter.init_wall_clock_sec)
        for tag, gs, lreg, sstart, hb, cs, ci in my_jobs:
            m, rs = _run_continuous_goal_group(
                adapter=adapter, goal_seed=gs, n_episodes=n_eps, n_blocks=n_blocks,
                diag_blocks=diag_blocks, horizon_blocks=hb, cem_samples=cs, cem_iters=ci,
                cem_topk=max(cem_topk, cs // 4), layout_regime=lreg, same_start=sstart,
                stratum_tag=tag, ledger=ledger,
            )
            metas.append(m)
            recs.extend(rs)
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    summary = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "calib_hash": calib_hash,
        "prev_goal_offset": base_off,
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "n_groups": len(metas),
        "n_records": len(recs),
        "ledger": ledger.to_dict(),
    }
    _publish_latent_records_npy(shard_dir, f"shard_{shard_id:03d}", metas, recs, manifest_meta=summary)
    return summary


def run_step1_sample_pairs(
    env_name: str,
    out_dir: Path,
    controls_per_decile: int = 60,
    seed: int = 2027,
    smoke: bool = False,
) -> dict[str, Any]:
    s1_dir = _step1_dir(out_dir)
    with ExperimentLock(s1_dir, f".sample_{env_name}.lock"):
        calib_path = s1_dir / f"step1_calib_{env_name}.json"
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        calib_hash = file_sha256_fast(calib_path)
        code_fp = compute_code_fingerprint(REPO_ROOT)
        shard_dir = s1_dir / f"collect_shards_{env_name}"
        markers = sorted(shard_dir.glob(".shard_*.done.json"))
        if not markers:
            raise FileNotFoundError(f"No committed collect shard markers found in {shard_dir}")

        all_groups: list[dict[str, Any]] = []
        all_records: list[dict[str, Any]] = []
        zv_parts, zp_parts, ha_parts = [], [], []
        offset = 0
        expected_num_shards: int | None = None
        seen_shard_ids: set[int] = set()

        for mk in markers:
            stem = mk.name[1:].replace(".done.json", "")
            ok, reason, meta = verify_bundle_marker(
                mk, expected_fingerprint=(None if smoke else code_fp),
                required_files=[f"{stem}.json", f"{stem}_zv.npy", f"{stem}_zp.npy", f"{stem}_ha.npy"],
            )
            if not ok:
                raise RuntimeError(f"Invalid collect shard {mk}: {reason}")
            sid = int(meta["shard_id"])
            ns = int(meta["num_shards"])
            if expected_num_shards is None:
                expected_num_shards = ns
            elif expected_num_shards != ns:
                raise RuntimeError(f"Inconsistent num_shards across collect shards: {expected_num_shards} vs {ns}")
            seen_shard_ids.add(sid)

            data = json.loads((shard_dir / f"{stem}.json").read_text(encoding="utf-8"))
            all_groups.extend(data["groups"])
            recs = data["records"]
            if recs:
                zv_parts.append(np.load(shard_dir / f"{stem}_zv.npy", mmap_mode="r"))
                zp_parts.append(np.load(shard_dir / f"{stem}_zp.npy", mmap_mode="r"))
                ha_parts.append(np.load(shard_dir / f"{stem}_ha.npy", mmap_mode="r"))
                for r in recs:
                    r["global_idx"] = offset + int(r["arr_idx"])
                    all_records.append(r)
                offset += len(recs)

        if expected_num_shards is not None and len(seen_shard_ids) != expected_num_shards:
            raise RuntimeError(f"Missing collect shards: got {sorted(seen_shard_ids)}, expected {expected_num_shards}")

        zv = np.concatenate([np.asarray(x, dtype=np.float32) for x in zv_parts], axis=0)
        zp = np.concatenate([np.asarray(x, dtype=np.float32) for x in zp_parts], axis=0)
        ha = np.concatenate([np.asarray(x, dtype=np.float32) for x in ha_parts], axis=0)

        merged_stem = f"step1_collect_{env_name}"
        collect_meta = {
            "env_name": env_name,
            "experiment_fingerprint": code_fp,
            "n_groups": len(all_groups),
            "n_records": len(all_records),
            "num_shards_merged": len(seen_shard_ids),
        }
        atomic_publish_bundle(
            marker_path=s1_dir / f".{merged_stem}.done.json",
            file_writers=[
                (s1_dir / f"{merged_stem}_zv.npy", lambda p: atomic_write_npy(p, zv)),
                (s1_dir / f"{merged_stem}_zp.npy", lambda p: atomic_write_npy(p, zp)),
                (s1_dir / f"{merged_stem}_ha.npy", lambda p: atomic_write_npy(p, ha)),
                (s1_dir / f"{merged_stem}.json", lambda p: atomic_write_json(p, {"groups": all_groups, "records": all_records}, indent=None)),
            ],
            manifest_meta=collect_meta,
        )

        # Chunked pairwise distances over all same-goal time-matched pairs (bounded RAM!).
        idx1, idx2 = _enumerate_same_goal_pairs(all_records)
        dists = _pairwise_distances_chunked_mmap(
            zv, zp, ha, idx1, idx2,
            alpha_p=float(calib["retrieval_alpha_proprio"]),
            alpha_a=float(calib["retrieval_alpha_action"]),
        )
        dec_edges_in = np.asarray(calib["d_in_deciles"], dtype=np.float64)
        dec_edges_obs = np.asarray(calib["d_obs_deciles"], dtype=np.float64)
        p5_in = float(calib["d_in_p5"])
        p5_obs = float(calib["d_obs_p5"])
        p5_vis = float(calib.get("d_vis_p5", calib["d_obs_p5"]))
        alpha_a = float(calib["retrieval_alpha_action"])

        rng = np.random.default_rng(int(seed) + (11 if env_name == "pusht" else 29))
        selected_pairs: list[dict[str, Any]] = []
        by_stratum_idx: dict[str, list[int]] = {}
        for pi in range(len(idx1)):
            by_stratum_idx.setdefault(str(all_records[int(idx1[pi])]["stratum"]), []).append(pi)

        # Put "primary" stratum FIRST so representative bench50 comes strictly from primary (P0-24)!
        ordered_strata = (["primary"] if "primary" in by_stratum_idx else []) + sorted(k for k in by_stratum_idx if k != "primary")
        stratum_stats: dict[str, Any] = {}
        pair_id = 0

        for st in ordered_strata:
            p_arr = np.asarray(by_stratum_idx[st], dtype=np.int64)
            st_din = dists["d_in"][p_arr]
            st_dobs = dists["d_obs"][p_arr]
            st_dvis = dists["d_vis"][p_arr]
            st_dact = dists["d_act"][p_arr]
            dec_in = np.searchsorted(dec_edges_in, st_din, side="right")
            dec_obs = np.searchsorted(dec_edges_obs, st_dobs, side="right")
            is_p5_in = st_din <= p5_in
            is_p5_obs = st_dobs <= p5_obs
            is_p5_vis = st_dvis <= p5_vis

            picked_local: dict[int, tuple[str, float]] = {}
            # Preserve exact census (inclusion_prob = 1.0) of the UNION (p5_obs | p5_in)!
            for loc in range(len(p_arr)):
                if bool(is_p5_obs[loc]) or bool(is_p5_in[loc]):
                    picked_local[loc] = ("p5_all", 1.0)

            # Allocate remaining controls uniformly across d_obs deciles (primary metric in Plan v2.1!).
            ctrl_cap = int(controls_per_decile) if st == "primary" else max(4, int(controls_per_decile) // 4)
            dec_counts = {}
            for d_bin in range(10):
                rem = [loc for loc in range(len(p_arr)) if int(dec_obs[loc]) == d_bin and loc not in picked_local]
                n_rem = len(rem)
                dec_counts[str(d_bin)] = {
                    "n_total": int(np.sum(dec_obs == d_bin)),
                    "n_total_obs": int(np.sum(dec_obs == d_bin)),
                    "n_total_in": int(np.sum(dec_in == d_bin)),
                    "n_non_p5": n_rem,
                }
                if n_rem == 0:
                    continue
                k_pick = min(ctrl_cap, n_rem)
                inc_p = float(k_pick) / float(n_rem)
                for loc in rng.choice(rem, size=k_pick, replace=False):
                    picked_local[int(loc)] = (f"ctrl_d{d_bin}", inc_p)

            for loc, (stype, inc_p) in sorted(picked_local.items()):
                pi = int(p_arr[loc])
                i1, i2 = int(idx1[pi]), int(idx2[pi])
                r1, r2 = all_records[i1], all_records[i2]
                work_id = f"{r1['rec_id']}__{r2['rec_id']}"
                di_val = float(dists["d_in"][pi])
                da_val = float(dists["d_act"][pi])
                d_act_share = float((alpha_a * da_val * da_val) / max(di_val * di_val, 1e-12))
                selected_pairs.append({
                    "pair_id": int(pair_id),
                    "work_id": work_id,
                    "env_name": env_name,
                    "stratum": st,
                    "horizon_blocks": int(r1["horizon_blocks"]),
                    "layout_regime": str(r1["layout_regime"]),
                    "sample_type": stype,
                    "goal_id": int(r1["goal_id"]),
                    "block_t": int(r1["block_t"]),
                    "idx1": i1,
                    "idx2": i2,
                    "ep_id_1": r1["ep_id"],
                    "ep_id_2": r2["ep_id"],
                    "d_obs": float(dists["d_obs"][pi]),
                    "d_in": di_val,
                    "d_vis": float(dists["d_vis"][pi]),
                    "d_pro": float(dists["d_pro"][pi]),
                    "d_act": da_val,
                    "d_act_share": d_act_share,
                    "decile_in": int(dec_in[loc]),
                    "decile_obs": int(dec_obs[loc]),
                    "is_p5_in": bool(is_p5_in[loc]),
                    "is_p5_obs": bool(is_p5_obs[loc]),
                    "is_p5_vis": bool(is_p5_vis[loc]),
                    "inclusion_prob": float(inc_p),
                    "inv_inclusion_prob": float(1.0 / max(inc_p, 1e-12)),
                })
                pair_id += 1
            stratum_stats[st] = {
                "n_total_pairs": int(len(p_arr)),
                "n_p5_in": int(np.sum(is_p5_in)),
                "n_p5_obs": int(np.sum(is_p5_obs)),
                "n_p5_union": int(np.sum(is_p5_in | is_p5_obs)),
                "n_p5_vis": int(np.sum(is_p5_vis)),
                "n_selected": int(len(picked_local)),
                "goal_ids": sorted({int(all_records[int(idx1[pi])]["goal_id"]) for pi in p_arr}),
                "decile_counts": dec_counts,
            }

        manifest_path = s1_dir / f"step1_pair_manifest_{env_name}.json"
        manifest = {
            "env_name": env_name,
            "experiment_fingerprint": code_fp,
            "calib_hash": calib_hash,
            "primary_distance_metric": "d_obs",
            "n_total_pairs": int(len(idx1)),
            "n_selected_pairs": int(len(selected_pairs)),
            "controls_per_decile": int(controls_per_decile),
            "stratum_stats": stratum_stats,
            "pairs": selected_pairs,
        }
        atomic_write_json(manifest_path, manifest, indent=None)
        return {k: v for k, v in manifest.items() if k != "pairs"}


def _confirm_pair_perturbations(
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
    n_batches: int = 2,
    reps_per_batch: int = 20,
    min_pass_per_batch: int = 16,
    pert_sigma_frac: float = 0.015,
    pert_mode: str = "last_block",
    use_prefix_replay: bool = True,
    seed: int = 0,
    ledger: LndiComputeLedger | None = None,
) -> dict[str, Any]:
    """Thin wrapper delegating to the shared Plan v2.1 local perturbation helper."""
    return confirm_pair_local_perturbations(
        adapter=adapter,
        r1=r1,
        r2=r2,
        u_plan=u_plan,
        v_plan=v_plan,
        goal_state=goal_state,
        zg=zg,
        tau_p5_obs=tau_p5_obs,
        tau_p10_obs=tau_p10_obs,
        tau_p5_in=tau_p5_in,
        gamma_phys=gamma_phys,
        eps_pred=eps_pred,
        pert_sigma_frac=pert_sigma_frac,
        pert_mode=pert_mode,
        n_batches=n_batches,
        reps_per_batch=reps_per_batch,
        min_pass_per_batch=min_pass_per_batch,
        use_prefix_replay=use_prefix_replay,
        seed=seed,
        ledger=ledger,
    )


def run_step1_label(
    env_name: str,
    out_dir: Path,
    shard_id: int = 0,
    num_shards: int = 1,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    limit_pairs: int | None = None,
    cma_starts: int = 2,
    cma_pop: int = 8,
    cma_gens: int = 4,
    reps_per_batch: int = 20,
    min_pass_per_batch: int = 16,
    confirm_controls_cap: int = 24,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
    smoke: bool = False,
    require_cuda: bool = False,
) -> dict[str, Any]:
    s0 = _verify_step0_ready(out_dir, smoke=smoke)
    s1_dir = _step1_dir(out_dir)
    calib_path = s1_dir / f"step1_calib_{env_name}.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    calib_hash = file_sha256_fast(calib_path)
    manifest_path = s1_dir / f"step1_pair_manifest_{env_name}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not smoke) and manifest.get("calib_hash") not in (None, calib_hash):
        raise RuntimeError(f"Manifest calib_hash mismatch for {env_name}; re-run step1_sample.")
    manifest_hash = file_sha256_fast(manifest_path)
    code_fp = compute_code_fingerprint(REPO_ROOT)

    collect_stem = f"step1_collect_{env_name}"
    ok, reason, _ = verify_bundle_marker(
        s1_dir / f".{collect_stem}.done.json",
        expected_fingerprint=(None if smoke else code_fp),
        required_files=[f"{collect_stem}.json", f"{collect_stem}_zv.npy", f"{collect_stem}_zp.npy"],
    )
    if not ok:
        raise RuntimeError(f"Invalid merged collect bundle for {env_name}: {reason}")
    records = json.loads((s1_dir / f"{collect_stem}.json").read_text(encoding="utf-8"))["records"]
    zv_all = np.load(s1_dir / f"{collect_stem}_zv.npy", mmap_mode="r")
    zp_all = np.load(s1_dir / f"{collect_stem}_zp.npy", mmap_mode="r")

    pairs = manifest["pairs"]
    if limit_pairs is not None:
        # Select representative PRIMARY pairs (P0-24: never accidentally pick OOD shifted pairs!).
        prim_pairs = [p for p in pairs if p["stratum"] == "primary"]
        if len(prim_pairs) >= int(limit_pairs):
            step = np.linspace(0, len(prim_pairs) - 1, int(limit_pairs)).astype(int)
            pairs = [prim_pairs[int(i)] for i in step]
        else:
            pairs = prim_pairs[: int(limit_pairs)]
        shard_dir = s1_dir / f"bench50_{env_name}"
    else:
        shard_dir = s1_dir / f"label_shards_{env_name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stem = f"shard_{shard_id:03d}"
    out_json = shard_dir / f"{stem}.json"
    out_marker = shard_dir / f".{stem}.done.json"

    my_pairs = [p for idx, p in enumerate(pairs) if idx % int(num_shards) == int(shard_id)]
    done_results: list[dict[str, Any]] = []
    done_work_ids: set[str] = set()
    prior_ledger = LndiComputeLedger()

    if limit_pairs is None and out_marker.exists():
        mok, _, mmeta = verify_bundle_marker(out_marker, expected_fingerprint=code_fp, required_files=[f"{stem}.json"])
        if mok and mmeta.get("manifest_hash") == manifest_hash:
            prev = json.loads(out_json.read_text(encoding="utf-8"))
            done_results = prev.get("results", [])
            done_work_ids = {str(r["work_id"]) for r in done_results}
            if "ledger" in prev:
                prior_ledger = LndiComputeLedger.from_dict(prev["ledger"])
        else:
            raise RuntimeError(f"Stale/incompatible resume state at {out_marker}; clean {shard_dir} to restart cleanly.")

    use_prefix_replay = bool(s0.get("envs", {}).get(env_name, {}).get("recommend_prefix_replay", True))
    eps_pred = float(calib["eps_pred"])
    gamma_phys = float(calib["gamma_phys"])
    tau_p5_obs = float(calib["d_obs_p5"])
    tau_p10_obs = float(calib["d_obs_p10"])
    tau_p5_in = float(calib["d_in_p5"])
    pert_sigma_frac = float(calib.get("pert_sigma_frac", 0.015))
    pert_mode = str(calib.get("pert_mode", "last_block"))

    ledger = LndiComputeLedger()
    ledger.merge(prior_ledger, parallel=False)
    ledger.start_timer()

    pending = [p for p in my_pairs if str(p["work_id"]) not in done_work_ids]
    if pending:
        adapter = LndiDinoWMAdapter(
            env_name=env_name, device=device, use_sdpa=use_sdpa,
            vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
            load_wm=True, require_cuda=require_cuda,
        )
        ledger.record_init_time(adapter.init_wall_clock_sec)
        goal_z_cache: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        controls_confirmed = sum(1 for r in done_results if (not r["is_physical_reversal"]) and r.get("replay") is not None)

        for local_i, pair in enumerate(pending):
            pid = int(pair["pair_id"])
            hb = int(pair["horizon_blocks"])  # Evaluate at exact collected horizon (P1-06)!
            r1 = records[int(pair["idx1"])]
            r2 = records[int(pair["idx2"])]
            goal_state = np.asarray(r1["goal_state"], dtype=np.float32)
            gkey = (int(r1["goal_id"]), str(r1["stratum"]))
            if gkey not in goal_z_cache:
                lsnap = deserialize_snap(r1["init_snap"]) if env_name == "wall" else None
                g_obs = adapter.render_goal_obs(goal_state, layout_snap=lsnap, ledger=ledger)
                goal_z_cache[gkey] = adapter.encode_obs_batch([[g_obs]], ledger=ledger)
            zg = goal_z_cache[gkey]

            init1, ssnap1 = deserialize_snap(r1["init_snap"]), deserialize_snap(r1["state_snap"])
            init2, ssnap2 = deserialize_snap(r2["init_snap"]), deserialize_snap(r2["state_snap"])
            pfx1 = np.asarray(r1["prefix_actions"], dtype=np.float32)
            pfx2 = np.asarray(r2["prefix_actions"], dtype=np.float32)
            ha1 = np.asarray(r1["hist_actions"], dtype=np.float32) if adapter.num_hist > 1 else None
            ha2 = np.asarray(r2["hist_actions"], dtype=np.float32) if adapter.num_hist > 1 else None

            p1, _ = propose_physical_cmaes_plans(
                adapter, init1, pfx1, ssnap1, goal_state, horizon_blocks=hb,
                n_starts=cma_starts, popsize=cma_pop, maxiter=cma_gens,
                seed=pid * 31 + 1, use_prefix_replay=use_prefix_replay, ledger=ledger,
            )
            p2, _ = propose_physical_cmaes_plans(
                adapter, init2, pfx2, ssnap2, goal_state, horizon_blocks=hb,
                n_starts=cma_starts, popsize=cma_pop, maxiter=cma_gens,
                seed=pid * 31 + 2, use_prefix_replay=use_prefix_replay, ledger=ledger,
            )
            cem1 = np.asarray(r1["cem_plan"], dtype=np.float32).reshape(1, hb, adapter.action_dim)
            cem2 = np.asarray(r2["cem_plan"], dtype=np.float32).reshape(1, hb, adapter.action_dim)
            pool = np.concatenate([p1, p2, cem1, cem2], axis=0)

            n_pool = pool.shape[0]
            j1_phys = np.empty(n_pool, dtype=np.float64)
            j2_phys = np.empty(n_pool, dtype=np.float64)
            j1_iou = np.empty(n_pool, dtype=np.float64)
            j2_iou = np.empty(n_pool, dtype=np.float64)
            for k_i in range(n_pool):
                o1 = adapter.rollout_blocks_fast(init1, pool[k_i], prefix_actions=pfx1, use_prefix_replay=use_prefix_replay, state_snap=ssnap1, render_mode="none", ledger=ledger)
                o2 = adapter.rollout_blocks_fast(init2, pool[k_i], prefix_actions=pfx2, use_prefix_replay=use_prefix_replay, state_snap=ssnap2, render_mode="none", ledger=ledger)
                j1_phys[k_i] = adapter.compute_primary_utility(o1["final_state"], goal_state)
                j2_phys[k_i] = adapter.compute_primary_utility(o2["final_state"], goal_state)
                j1_iou[k_i] = adapter.compute_secondary_iou(o1["final_state"], goal_state)
                j2_iou[k_i] = adapter.compute_secondary_iou(o2["final_state"], goal_state)

            z1 = {
                "visual": torch.from_numpy(np.asarray(zv_all[int(r1["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
                "proprio": torch.from_numpy(np.asarray(zp_all[int(r1["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
            }
            z2 = {
                "visual": torch.from_numpy(np.asarray(zv_all[int(r2["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
                "proprio": torch.from_numpy(np.asarray(zp_all[int(r2["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
            }
            s1_wm, _ = adapter.predict_final_return_batch(z1, zg, pool, hist_actions=ha1, ledger=ledger)
            s2_wm, _ = adapter.predict_final_return_batch(z2, zg, pool, hist_actions=ha2, ledger=ledger)
            bridge_2eta = evaluate_2eta_bridge(s1_wm, s2_wm)

            # Exact ordered-pair physical reversal selector (P0-05)!
            idx_u, idx_v, m1, m2 = select_best_physical_reversal(j1_phys, j2_phys)
            mh1 = float(s1_wm[idx_u] - s1_wm[idx_v])
            mh2 = float(s2_wm[idx_v] - s2_wm[idx_u])
            u_plan, v_plan = pool[idx_u], pool[idx_v]
            is_rev = bool(min(m1, m2) >= gamma_phys)
            wm_cat = classify_wm_ranking(mh1, mh2, eps_pred)
            wm_fail_strict = is_wm_ranking_failure_strict(wm_cat)
            wm_fail_broad = is_wm_ranking_failure_broad(wm_cat)
            m1_iou = float(j1_iou[idx_u] - j1_iou[idx_v])
            m2_iou = float(j2_iou[idx_v] - j2_iou[idx_u])

            # Instrument the 4 chosen witness rollouts with clearance & collision flags (Plan v2.1).
            w1u = adapter.rollout_blocks_fast(init1, u_plan, prefix_actions=pfx1, use_prefix_replay=use_prefix_replay, state_snap=ssnap1, render_mode="none", track_clearance=True, ledger=ledger)
            w1v = adapter.rollout_blocks_fast(init1, v_plan, prefix_actions=pfx1, use_prefix_replay=use_prefix_replay, state_snap=ssnap1, render_mode="none", track_clearance=True, ledger=ledger)
            w2u = adapter.rollout_blocks_fast(init2, u_plan, prefix_actions=pfx2, use_prefix_replay=use_prefix_replay, state_snap=ssnap2, render_mode="none", track_clearance=True, ledger=ledger)
            w2v = adapter.rollout_blocks_fast(init2, v_plan, prefix_actions=pfx2, use_prefix_replay=use_prefix_replay, state_snap=ssnap2, render_mode="none", track_clearance=True, ledger=ledger)
            c1u, c1v, c2u, c2v = bool(w1u["had_collision"]), bool(w1v["had_collision"]), bool(w2u["had_collision"]), bool(w2v["had_collision"])
            w_min_clr = min(
                float(w1u["min_clearance"]), float(w1v["min_clearance"]),
                float(w2u["min_clearance"]), float(w2v["min_clearance"]),
            )
            phys_components = adapter.physical_state_components(
                r1["cur_state"], r2["cur_state"],
                full1=r1.get("cur_full_state"), full2=r2.get("cur_full_state"),
                wall_x=init1.get("wall_x") if env_name == "wall" else None,
            )

            replay_info = None
            if is_rev:
                replay_info = _confirm_pair_perturbations(
                    adapter, r1, r2, u_plan, v_plan, goal_state, zg,
                    tau_p5_obs=tau_p5_obs, tau_p10_obs=tau_p10_obs, tau_p5_in=tau_p5_in,
                    gamma_phys=gamma_phys, eps_pred=eps_pred,
                    pert_sigma_frac=pert_sigma_frac, pert_mode=pert_mode,
                    n_batches=2, reps_per_batch=reps_per_batch, min_pass_per_batch=min_pass_per_batch,
                    use_prefix_replay=use_prefix_replay, seed=pid * 101 + 7, ledger=ledger,
                )
            elif controls_confirmed < int(confirm_controls_cap) and pair["sample_type"].startswith("ctrl_"):
                replay_info = _confirm_pair_perturbations(
                    adapter, r1, r2, u_plan, v_plan, goal_state, zg,
                    tau_p5_obs=tau_p5_obs, tau_p10_obs=tau_p10_obs, tau_p5_in=tau_p5_in,
                    gamma_phys=gamma_phys, eps_pred=eps_pred,
                    pert_sigma_frac=pert_sigma_frac, pert_mode=pert_mode,
                    n_batches=2, reps_per_batch=max(4, reps_per_batch // 2),
                    min_pass_per_batch=max(3, min_pass_per_batch // 2),
                    use_prefix_replay=use_prefix_replay, seed=pid * 101 + 9, ledger=ledger,
                )
                controls_confirmed += 1

            conf_phys = bool(is_rev and replay_info is not None and replay_info["confirmed_phys"])
            conf_near_rev_obs = bool(pair["is_p5_obs"] and is_rev and replay_info is not None and replay_info["confirmed_near_rev_obs"])
            conf_near_rev_in = bool(pair["is_p5_in"] and is_rev and replay_info is not None and replay_info["confirmed_near_rev_in"])
            nom_lndi_obs = bool(pair["is_p5_obs"] and is_rev and wm_fail_strict)
            conf_joint_obs = bool(nom_lndi_obs and replay_info is not None and replay_info["confirmed_joint_obs"])
            conf_joint_obs_p10 = bool(nom_lndi_obs and replay_info is not None and replay_info["confirmed_joint_obs_p10"])
            conf_joint_in = bool(pair["is_p5_in"] and is_rev and wm_fail_strict and replay_info is not None and replay_info["confirmed_joint_in"])
            sh_best_idx = int(np.argmin(np.maximum(j1_phys.max() - j1_phys, j2_phys.max() - j2_phys)))

            done_results.append({
                **pair,
                "eta": float(bridge_2eta["eta"]),
                "bridge_2eta": bridge_2eta,
                "n_pool": int(n_pool),
                "j1_u": float(j1_phys[idx_u]), "j1_v": float(j1_phys[idx_v]),
                "j2_u": float(j2_phys[idx_u]), "j2_v": float(j2_phys[idx_v]),
                "jhat1_u": float(s1_wm[idx_u]), "jhat1_v": float(s1_wm[idx_v]),
                "jhat2_u": float(s2_wm[idx_u]), "jhat2_v": float(s2_wm[idx_v]),
                "m1": float(m1), "m2": float(m2), "min_m": float(min(m1, m2)),
                "mhat1": float(mh1), "mhat2": float(mh2), "min_mhat": float(min(mh1, mh2)),
                "m1_iou": float(m1_iou), "m2_iou": float(m2_iou),
                "is_physical_reversal": is_rev,
                "is_physical_reversal_iou": bool(min(m1_iou, m2_iou) >= gamma_phys),
                "wm_category": wm_cat,
                "wm_ranking_failure": wm_fail_strict,
                "wm_ranking_failure_strict": wm_fail_strict,
                "wm_ranking_failure_broad": wm_fail_broad,
                "confirmed_phys": conf_phys,
                "confirmed_reversal": conf_phys,
                "confirmed_near_rev_obs": conf_near_rev_obs,
                "confirmed_near_rev_in": conf_near_rev_in,
                "confirmed_phys_rev_nominal_wm_fail": bool(conf_phys and wm_fail_strict),
                "nominal_lndi_obs": nom_lndi_obs,
                "persistent_lndi_obs": conf_joint_obs,
                "persistent_lndi_obs_p10": conf_joint_obs_p10,
                "persistent_lndi_in": conf_joint_in,
                "persistent_lndi": conf_joint_obs,
                "replay": replay_info,
                "actual_collision_either": bool(r1["actual_collision"] or r2["actual_collision"]),
                "witness_collision_1u": c1u,
                "witness_collision_1v": c1v,
                "witness_collision_2u": c2u,
                "witness_collision_2v": c2v,
                "witness_collision_any": bool(c1u or c1v or c2u or c2v),
                "witness_collision_diff": bool((c1u != c2u) or (c1v != c2v)),
                "witness_min_clearance": float(w_min_clr),
                "clearance_mean": float(0.5 * (float(r1["geometric_clearance"]) + float(r2["geometric_clearance"]))),
                "progress_mean": float(0.5 * (float(r1["progress"]) + float(r2["progress"]))),
                "phys_sep": float(adapter.physical_state_distance(r1["cur_state"], r2["cur_state"])),
                "phys_components": phys_components,
                "u_plan": u_plan.tolist(),
                "v_plan": v_plan.tolist(),
                "shared_best_plan": pool[sh_best_idx].tolist(),
                "pool_plans": pool[:20].tolist(),
                "j1_pool_top": [float(x) for x in j1_phys[:20].tolist()],
                "j2_pool_top": [float(x) for x in j2_phys[:20].tolist()],
            })
            done_work_ids.add(str(pair["work_id"]))
            if (local_i + 1) % 10 == 0 and limit_pairs is None:
                atomic_publish_bundle(
                    marker_path=out_marker,
                    file_writers=[(out_json, lambda p: atomic_write_json(p, {"env_name": env_name, "shard_id": shard_id, "results": done_results, "ledger": ledger.to_dict()}, indent=None))],
                    manifest_meta={"env_name": env_name, "experiment_fingerprint": code_fp, "calib_hash": calib_hash, "manifest_hash": manifest_hash, "shard_id": shard_id, "num_shards": num_shards, "n_labeled": len(done_results), "complete": False},
                )
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    payload = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "manifest_hash": manifest_hash,
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "n_labeled": len(done_results),
        "ledger": ledger.to_dict(),
        "results": done_results,
    }
    atomic_publish_bundle(
        marker_path=out_marker,
        file_writers=[(out_json, lambda p: atomic_write_json(p, payload, indent=None))],
        manifest_meta={"env_name": env_name, "experiment_fingerprint": code_fp, "calib_hash": calib_hash, "manifest_hash": manifest_hash, "shard_id": shard_id, "num_shards": num_shards, "n_labeled": len(done_results), "complete": True},
    )

    if limit_pairs is not None:
        ld = payload["ledger"]
        tot_trans = max(1, ld["primitive_transitions"] + ld["physics_only_transitions"])
        compute_sec = max(1e-6, ld["wall_clock_sec"] - ld["init_wall_clock_sec"])
        bench = {
            "env_name": env_name,
            "experiment_fingerprint": code_fp,
            "n_bench_pairs": len(done_results),
            "expected_bench_pairs": int(limit_pairs),
            "all_primary_stratum": all(r["stratum"] == "primary" for r in done_results),
            "wall_clock_sec": ld["wall_clock_sec"],
            "compute_wall_clock_sec": round(compute_sec, 4),
            "init_wall_clock_sec": ld["init_wall_clock_sec"],
            "ms_per_transition_1w": round((compute_sec * 1000.0) / float(tot_trans), 4),
            "pairs_per_sec_1w": round(float(len(done_results)) / compute_sec, 4),
            "peak_vram_alloc_mib": ld["peak_vram_alloc_mib"],
            "peak_vram_reserved_mib": ld["peak_vram_reserved_mib"],
            "host_rss_mib": ld["host_rss_mib"],
            "total_manifest_pairs": int(manifest["n_selected_pairs"]),
            "note": "Single-worker measured rate ONLY; run B200 concurrency sweep (1/2/4/8 workers/GPU) before projecting multi-GPU ETA.",
            "ledger": ld,
        }
        atomic_write_json(s1_dir / f"step1_bench50_{env_name}.json", bench, indent=2)
        return bench
    return {k: v for k, v in payload.items() if k != "results"}


def _summarize_step1_env(env_name: str, out_dir: Path, n_boot: int = 2000, smoke: bool = False) -> dict[str, Any]:
    s1_dir = _step1_dir(out_dir)
    calib_path = s1_dir / f"step1_calib_{env_name}.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    calib_hash = file_sha256_fast(calib_path)
    manifest = json.loads((s1_dir / f"step1_pair_manifest_{env_name}.json").read_text(encoding="utf-8"))
    manifest_hash = file_sha256_fast(s1_dir / f"step1_pair_manifest_{env_name}.json")
    code_fp = compute_code_fingerprint(REPO_ROOT)

    shard_dir = s1_dir / f"label_shards_{env_name}"
    markers = sorted(shard_dir.glob(".shard_*.done.json"))
    if not markers:
        raise FileNotFoundError(f"No committed label shards in {shard_dir}")

    all_res: list[dict[str, Any]] = []
    seen_work_ids: set[str] = set()
    merged_ledger = LndiComputeLedger()
    expected_ns = None
    seen_sids: set[int] = set()

    for mk in markers:
        stem = mk.name[1:].replace(".done.json", "")
        ok, reason, meta = verify_bundle_marker(mk, expected_fingerprint=(None if smoke else code_fp), required_files=[f"{stem}.json"])
        if not ok or (not smoke and meta.get("manifest_hash") != manifest_hash):
            raise RuntimeError(f"Invalid/stale label shard {mk}: {reason}")
        if (not smoke) and meta.get("calib_hash") not in (None, calib_hash):
            raise RuntimeError(f"Stale calib_hash in label shard {mk}")
        if not meta.get("complete", False):
            raise RuntimeError(f"Incomplete label shard {mk}")
        ns = int(meta["num_shards"])
        if expected_ns is None:
            expected_ns = ns
        elif expected_ns != ns:
            raise RuntimeError("Inconsistent num_shards in label shards")
        seen_sids.add(int(meta["shard_id"]))
        d = json.loads((shard_dir / f"{stem}.json").read_text(encoding="utf-8"))
        for r in d.get("results", []):
            wid = str(r["work_id"])
            if wid in seen_work_ids:
                raise RuntimeError(f"Duplicate work_id in label shards: {wid}")
            seen_work_ids.add(wid)
            all_res.append(r)
        if "ledger" in d:
            merged_ledger.merge(LndiComputeLedger.from_dict(d["ledger"]), parallel=True)

    if expected_ns is not None and len(seen_sids) != expected_ns:
        raise RuntimeError(f"Missing label shards: got {sorted(seen_sids)}, expected {expected_ns}")

    prim = [r for r in all_res if r["stratum"] == "primary"]
    prim_goals = manifest.get("stratum_stats", {}).get("primary", {}).get("goal_ids", sorted({r["goal_id"] for r in prim}))
    pop_prim = float(manifest.get("stratum_stats", {}).get("primary", {}).get("n_total_pairs", len(prim)))

    # Primary proximity cohort = d_obs p5; retain d_in p5 as mandatory sensitivity (Plan v2.1).
    p5_obs_recs = [r for r in prim if r["is_p5_obs"]]
    non_p5_obs_recs = [r for r in prim if not r["is_p5_obs"]]
    p5_in_recs = [r for r in prim if r["is_p5_in"]]

    p5_obs_lndi = survey_rate_and_clustered_ci(p5_obs_recs, "persistent_lndi_obs", all_goal_ids=prim_goals, n_boot=n_boot, seed=1)
    p5_obs_lndi_p10 = survey_rate_and_clustered_ci(p5_obs_recs, "persistent_lndi_obs_p10", all_goal_ids=prim_goals, n_boot=n_boot, seed=2)
    p5_in_lndi = survey_rate_and_clustered_ci(p5_in_recs, "persistent_lndi_in", all_goal_ids=prim_goals, n_boot=n_boot, seed=3)
    p5_obs_near_rev = survey_rate_and_clustered_ci(p5_obs_recs, "confirmed_near_rev_obs", all_goal_ids=prim_goals, n_boot=n_boot, seed=4)
    p5_obs_nom_lndi = survey_rate_and_clustered_ci(p5_obs_recs, "nominal_lndi_obs", all_goal_ids=prim_goals, n_boot=n_boot, seed=5)
    p5_obs_conf_phys = survey_rate_and_clustered_ci(p5_obs_recs, "confirmed_phys", all_goal_ids=prim_goals, n_boot=n_boot, seed=6)
    overall_lndi = survey_rate_and_clustered_ci(prim, "persistent_lndi_obs", all_goal_ids=prim_goals, population_size=pop_prim, n_boot=n_boot, seed=7)

    # Decile curves for both d_obs (primary) and d_in (sensitivity).
    decile_in, decile_obs = {}, {}
    for d in range(10):
        ri = [r for r in prim if int(r["decile_in"]) == d]
        ro = [r for r in prim if int(r["decile_obs"]) == d]
        decile_in[str(d)] = {
            "rev": survey_rate_and_clustered_ci(ri, "is_physical_reversal", all_goal_ids=prim_goals, n_boot=n_boot, seed=10 + d),
            "lndi": survey_rate_and_clustered_ci(ri, "persistent_lndi_in", all_goal_ids=prim_goals, n_boot=n_boot, seed=30 + d),
            "wm_fail_strict_given_rev": survey_rate_and_clustered_ci([x for x in ri if x["is_physical_reversal"]], "wm_ranking_failure_strict", all_goal_ids=prim_goals, n_boot=n_boot, seed=50 + d),
            "wm_cats": {c: sum(1 for x in ri if x["wm_category"] == c) for c in WM_RANKING_CATEGORIES},
        }
        decile_obs[str(d)] = {
            "rev": survey_rate_and_clustered_ci(ro, "is_physical_reversal", all_goal_ids=prim_goals, n_boot=n_boot, seed=70 + d),
            "lndi": survey_rate_and_clustered_ci(ro, "persistent_lndi_obs", all_goal_ids=prim_goals, n_boot=n_boot, seed=90 + d),
            "wm_fail_strict_given_rev": survey_rate_and_clustered_ci([x for x in ro if x["is_physical_reversal"]], "wm_ranking_failure_strict", all_goal_ids=prim_goals, n_boot=n_boot, seed=110 + d),
            "wm_cats": {c: sum(1 for x in ro if x["wm_category"] == c) for c in WM_RANKING_CATEGORIES},
        }

    # Crossed p5_obs x p5_in diagnostics + d_act share + high-margin + witness collision stats.
    n_oo = sum(1 for r in prim if r["is_p5_obs"] and r["is_p5_in"])
    n_on = sum(1 for r in prim if r["is_p5_obs"] and not r["is_p5_in"])
    n_no = sum(1 for r in prim if not r["is_p5_obs"] and r["is_p5_in"])
    n_nn = sum(1 for r in prim if not r["is_p5_obs"] and not r["is_p5_in"])
    jaccard_obs_in = float(n_oo / max(1, n_oo + n_on + n_no))
    act_shares = [float(r.get("d_act_share", 0.0)) for r in prim]
    d_act_share_stats = {
        "median": float(np.median(act_shares)) if act_shares else 0.0,
        "p90": float(np.quantile(act_shares, 0.90)) if act_shares else 0.0,
        "p5_obs_and_in": n_oo,
        "p5_obs_only": n_on,
        "p5_in_only": n_no,
        "neither_p5": n_nn,
        "jaccard_obs_in": jaccard_obs_in,
    }

    prim_revs = [r for r in prim if r["is_physical_reversal"]]
    p5_revs = [r for r in prim_revs if r["is_p5_obs"]]
    far_revs = [r for r in prim_revs if not r["is_p5_obs"]]
    hi_revs = [r for r in prim_revs if float(r.get("min_m", 0.0)) >= 0.20]
    hi_p5 = [r for r in hi_revs if r["is_p5_obs"]]
    hi_far = [r for r in hi_revs if not r["is_p5_obs"]]
    high_margin_summary = {
        "n_high_margin": len(hi_revs),
        "n_p5_obs": len(hi_p5),
        "n_non_p5_obs": len(hi_far),
        "p5_obs_wm_fail_rate": (float(np.mean([r["wm_ranking_failure_strict"] for r in hi_p5])) if hi_p5 else None),
        "non_p5_obs_wm_fail_rate": (float(np.mean([r["wm_ranking_failure_strict"] for r in hi_far])) if hi_far else None),
    }

    witness_diag = {
        "n_revs": len(prim_revs),
        "witness_collision_any_rate": (float(np.mean([bool(r.get("witness_collision_any", False)) for r in prim_revs])) if prim_revs else None),
        "witness_collision_diff_rate": (float(np.mean([bool(r.get("witness_collision_diff", False)) for r in prim_revs])) if prim_revs else None),
        "p5_obs_witness_collision_any_rate": (float(np.mean([bool(r.get("witness_collision_any", False)) for r in p5_revs])) if p5_revs else None),
        "p5_obs_witness_collision_diff_rate": (float(np.mean([bool(r.get("witness_collision_diff", False)) for r in p5_revs])) if p5_revs else None),
    }

    # Replay diagnostics (continuous rates across p5_obs reversals).
    p5_revs_rep = [r["replay"] for r in p5_revs if r.get("replay") is not None]
    replay_diag = {
        "n_replayed_p5_obs_revs": len(p5_revs_rep),
        "mean_phys_ok_rate": (float(np.mean([rp["phys_ok_rate"] for rp in p5_revs_rep])) if p5_revs_rep else None),
        "mean_near_ok_obs_rate": (float(np.mean([rp["near_ok_obs_rate"] for rp in p5_revs_rep])) if p5_revs_rep else None),
        "mean_near_ok_obs_p10_rate": (float(np.mean([rp["near_ok_obs_p10_rate"] for rp in p5_revs_rep])) if p5_revs_rep else None),
        "mean_wm_fail_rate": (float(np.mean([rp["wm_fail_rate"] for rp in p5_revs_rep])) if p5_revs_rep else None),
        "mean_joint_ok_obs_rate": (float(np.mean([rp["joint_ok_obs_rate"] for rp in p5_revs_rep])) if p5_revs_rep else None),
        "mean_phys_disp": (float(np.mean([rp["mean_phys_disp"] for rp in p5_revs_rep])) if p5_revs_rep else None),
        "mean_clip_rate": (float(np.mean([rp["clip_rate"] for rp in p5_revs_rep])) if p5_revs_rep else None),
    }

    # PRIMARY controlled excess estimator: design-weighted overlap weighting (Plan v2.1).
    ow_covs = ("phys_sep", "min_m", "progress_mean", "block_t", "actual_collision_either", "clearance_mean", "witness_collision_any")
    controlled_excess_ow = overlap_weighted_excess_and_ci(
        records=prim_revs,
        treated_key="is_p5_obs",
        outcome_key="wm_ranking_failure_strict",
        cov_keys=ow_covs,
        quad_keys=("phys_sep", "min_m"),
        weight_key="inv_inclusion_prob",
        group_key="goal_id",
        l2=0.05,
        min_overlap_retention=(0.10 if smoke else 0.70),
        min_goals=(1 if smoke else 20),
        max_abs_smd=(1.0 if smoke else 0.10),
        min_ess=(2.0 if smoke else 25.0),
        n_boot=n_boot,
        seed=301,
    )

    # Sensitivity #1: standardized-caliper 1:1 matched excess on d_obs p5.
    matched_excess = match_controls_and_estimate_excess(
        treated=p5_revs, controls=far_revs, value_key="wm_ranking_failure_strict",
        exact_keys=("layout_regime", "horizon_blocks", "actual_collision_either"),
        cont_keys=("phys_sep", "min_m", "progress_mean"),
        calipers=(0.5, 0.5, 0.5),
        standardize_calipers=True,
        min_matched=(1 if smoke else 10),
        min_goals=(1 if smoke else 5),
        n_boot=n_boot, seed=302,
    )

    # Sensitivity #2: secondary visual-only d_vis p5 overlap weighting (CANNOT rescue primary Gate 1!).
    controlled_excess_d_vis_ow = overlap_weighted_excess_and_ci(
        records=prim_revs,
        treated_key="is_p5_vis",
        outcome_key="wm_ranking_failure_strict",
        cov_keys=ow_covs,
        quad_keys=("phys_sep", "min_m"),
        weight_key="inv_inclusion_prob",
        group_key="goal_id",
        l2=0.05,
        min_overlap_retention=(0.10 if smoke else 0.70),
        min_goals=(1 if smoke else 20),
        max_abs_smd=(1.0 if smoke else 0.10),
        min_ess=(2.0 if smoke else 25.0),
        n_boot=n_boot,
        seed=303,
    )

    wm_breakdown_rev = {c: sum(1 for r in prim if r["is_physical_reversal"] and r["wm_category"] == c) for c in WM_RANKING_CATEGORIES}
    wm_breakdown_conf = {c: sum(1 for r in prim if r["confirmed_reversal"] and r["wm_category"] == c) for c in WM_RANKING_CATEGORIES}
    bridge_violations = sum(1 for r in all_res if r.get("bridge_2eta", {}).get("violation", False))
    bridge_premise_rate = float(np.mean([bool(r.get("bridge_2eta", {}).get("premise_holds_any", False)) for r in all_res])) if all_res else 0.0
    replay_parity_failures = sum(1 for r in all_res if r.get("replay") is not None and not r["replay"].get("zero_noise_parity_ok", True))

    n_unique_goals = len({int(r["goal_id"]) for r in prim})
    n_unique_histories = len({(r["ep_id_1"], r["block_t"]) for r in prim} | {(r["ep_id_2"], r["block_t"]) for r in prim})
    n_unique_episodes = len({r["ep_id_1"] for r in prim} | {r["ep_id_2"] for r in prim})

    # UNIFIED per-env Gate 1 logic (ZERO env-specific escape clauses, Plan v2.1!).
    est = p5_obs_lndi["unweighted_rate"]
    lo = p5_obs_lndi["unweighted_ci_low"]
    hi = p5_obs_lndi["unweighted_ci_high"]
    integrity_ok = bool(bridge_violations == 0 and replay_parity_failures == 0)
    support_ok = bool(n_unique_goals >= (2 if smoke else 20) and p5_obs_lndi["ci_valid"])
    prevalence_pass = bool(support_ok and est is not None and lo is not None and est >= 0.05 and lo > 0.02)
    overlap_balance_ok = bool(controlled_excess_ow["overlap_ok"] and controlled_excess_ow["balance_ok"])
    excess_pass = bool(
        overlap_balance_ok
        and controlled_excess_ow["ci_valid"]
        and controlled_excess_ow["excess_ci_low"] is not None
        and controlled_excess_ow["excess_ci_low"] > 0.0
    )

    if smoke:
        env_verdict = "SMOKE_NON_SCIENTIFIC"
    elif not integrity_ok:
        env_verdict = "INCONCLUSIVE"
    elif not support_ok:
        env_verdict = "UNDERPOWERED"
    elif prevalence_pass and excess_pass:
        env_verdict = "PASS"
    elif prevalence_pass and not overlap_balance_ok:
        env_verdict = "INSUFFICIENT_OVERLAP"
    elif support_ok and hi is not None and hi < 0.02:
        env_verdict = "STOP"
    else:
        env_verdict = "INCONCLUSIVE"

    env_pass = bool(env_verdict == "PASS")
    env_stop = bool(env_verdict == "STOP")
    step2_proximity_qualified = bool(integrity_ok and prevalence_pass and env_verdict in ("PASS", "INSUFFICIENT_OVERLAP"))
    qualification_tier = (
        "FULL_PASS" if env_pass else ("PROXIMITY_RISK_UNIDENTIFIED_EXCESS" if step2_proximity_qualified else "BLOCKED")
    )

    atomic_write_json(s1_dir / f"step1_labeled_{env_name}.json", {"env_name": env_name, "experiment_fingerprint": code_fp, "calib_hash": calib_hash, "results": all_res}, indent=None)

    return {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "calib_hash": calib_hash,
        "primary_distance_metric": "d_obs",
        "pert_mode": str(calib.get("pert_mode", "last_block")),
        "pert_sigma_frac": float(calib.get("pert_sigma_frac", 0.015)),
        "n_labeled_total": len(all_res),
        "n_primary": len(prim),
        "n_unique_goals": n_unique_goals,
        "n_unique_episodes": n_unique_episodes,
        "n_unique_histories": n_unique_histories,
        "n_unique_pairs": len({r["work_id"] for r in prim}),
        "goal_seeds_used": sorted({int(r["goal_id"]) for r in all_res}),
        "calib": {k: v for k, v in calib.items() if k != "ledger"},
        "overall_lndi_ht_hajek": overall_lndi,
        "p5_obs_lndi": p5_obs_lndi,
        "p5_obs_lndi_p10": p5_obs_lndi_p10,
        "p5_in_lndi": p5_in_lndi,
        "p5_obs_confirmed_near_rev": p5_obs_near_rev,
        "p5_obs_nominal_lndi": p5_obs_nom_lndi,
        "p5_in_confirmed_rev": p5_obs_conf_phys,
        "d_obs_vs_d_in_diag": d_act_share_stats,
        "high_margin_summary": high_margin_summary,
        "witness_collision_diag": witness_diag,
        "replay_diag_p5_obs_revs": replay_diag,
        "controlled_excess_ow": controlled_excess_ow,
        "controlled_excess_d_vis_ow": controlled_excess_d_vis_ow,
        "matched_excess_wm_failure": matched_excess,
        "wm_breakdown_all_revs": wm_breakdown_rev,
        "wm_breakdown_confirmed_revs": wm_breakdown_conf,
        "bridge_2eta_violations": int(bridge_violations),
        "bridge_2eta_premise_holds_rate": bridge_premise_rate,
        "replay_parity_failures": int(replay_parity_failures),
        "decile_curve_d_in": decile_in,
        "decile_curve_d_obs": decile_obs,
        "integrity_ok": integrity_ok,
        "support_ok": support_ok,
        "prevalence_pass": prevalence_pass,
        "overlap_balance_ok": overlap_balance_ok,
        "excess_pass": excess_pass,
        "env_verdict": env_verdict,
        "env_gate1_pass": env_pass,
        "env_gate1_stop": env_stop,
        "step2_eligible": env_pass,
        "step2_proximity_qualified": step2_proximity_qualified,
        "qualification_tier": qualification_tier,
        "ledger": merged_ledger.to_dict(),
    }


def run_step1_aggregate(envs: list[str], out_dir: Path, n_boot: int = 2000, smoke: bool = False) -> dict[str, Any]:
    clean_envs = validate_env_list(envs)
    s1_dir = _step1_dir(out_dir)
    env_summaries = {e: _summarize_step1_env(e, out_dir, n_boot=n_boot, smoke=smoke) for e in clean_envs}
    verdicts = [v["env_verdict"] for v in env_summaries.values()]
    n_pass = sum(1 for vd in verdicts if vd == "PASS")
    any_integrity_bad = any(not v["integrity_ok"] for v in env_summaries.values())

    if smoke:
        verdict = "SMOKE_NON_SCIENTIFIC"
    elif any_integrity_bad:
        verdict = "INCONCLUSIVE"
    elif len(clean_envs) >= 2 and n_pass == len(clean_envs):
        verdict = "PASS"
    elif all(vd == "STOP" for vd in verdicts):
        verdict = "STOP"
    elif all(vd in ("PASS", "INSUFFICIENT_OVERLAP") for vd in verdicts) and any(vd == "INSUFFICIENT_OVERLAP" for vd in verdicts):
        verdict = "INSUFFICIENT_OVERLAP"
    elif any(vd == "UNDERPOWERED" for vd in verdicts):
        verdict = "UNDERPOWERED"
    else:
        verdict = "INCONCLUSIVE"

    report = {
        "plan_version": "v2.1",
        "primary_distance_metric": "d_obs",
        "gate1_verdict": verdict,
        "smoke": bool(smoke),
        "n_envs_passed": int(n_pass),
        "n_envs_total": len(clean_envs),
        "envs": env_summaries,
    }
    atomic_write_json(s1_dir / "step1_report.json", report, indent=2)

    lines = [
        "# LNDI Step 1 — Natural Prevalence Report (Gate 1, Plan v2.1)",
        "",
        f"- **Gate 1 Verdict:** **`{verdict}`** (`{n_pass}/{len(clean_envs)}` envs passed; `primary_metric=d_obs`; `smoke={smoke}`)",
        "",
        "| Env | Verdict | Tier | Goals | Primary | `sigma` | `p5_obs` Joint LNDI [95% CI] | OW Excess [95% CI] | Overlap / Max\\|SMD\\| | `2η` Viol |",
        "|---|---|---|---:|---:|---:|---|---|---|---:|",
    ]
    for e, es in env_summaries.items():
        lndi = es["p5_obs_lndi"]
        ow = es["controlled_excess_ow"]
        ret_s = f"{ow['overlap_retention_frac']:.2f}" if ow.get("overlap_retention_frac") is not None else "-"
        smd_s = f"{ow['max_abs_smd_post']:.3f}" if ow.get("max_abs_smd_post") is not None else "-"
        lines.append(
            f"| `{e}` | `{es['env_verdict']}` | `{es['qualification_tier']}` | {es['n_unique_goals']} | {es['n_primary']} | "
            f"{es['pert_sigma_frac']:.3f} | {lndi['unweighted_rate']} [{lndi['unweighted_ci_low']}, {lndi['unweighted_ci_high']}] | "
            f"{ow['excess_rate']} [{ow['excess_ci_low']}, {ow['excess_ci_high']}] | "
            f"{ret_s} / {smd_s} | {es['bridge_2eta_violations']} |"
        )
    atomic_write_text(s1_dir / "step1_report.md", "\n".join(lines) + "\n")
    return report
