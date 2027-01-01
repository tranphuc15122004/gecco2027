"""Step 0 — Prerequisite validation, simulator safety, & production-batch VRAM profiler (remediated).

Fixes:
- P0-02: Validates zero Push-T agent/block geometric overlap across sampled B_prev goals & starts.
- P0-03: Validates zero Push-T canonical-goal vs rendered-goal position/velocity disagreement
         and verifies isolated renderer does not mutate active contact session.
- P0-04: Validates parametric Wall collision solver on vertical & doorway-edge cases; rejects NaNs.
- P1-10: Checks PointMaze seq_lengths.pth & reports explicit unsupported status if deps absent.
- P1-13: Profiles VRAM at production batch sizes (B=32, 64, 130, H=5, 8-restart Adam).
- P1-16: Tracks real compute ledger counts across all Step 0 checks.
- P0-23: Writes code_fingerprint atomically with strict JSON (zero NaNs).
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
    CKPT_ROOT,
    REPO_ROOT,
    WALL_PRIMARY_LAYOUT,
    LndiDinoWMAdapter,
    ensure_dino_wm_on_path,
)
from lndi_diag.manifest import (
    assert_finite_scalar,
    atomic_write_json,
    atomic_write_text,
    compute_code_fingerprint,
)
from lndi_diag.planners import DifferentiableBlockTiedAdamPlanner
from lndi_diag.splits import SET_B_BLOCKS, allocate_goal_seeds, assert_blocks_disjoint, guard_set_c
from lndi_diag.wall_physics import WALL_PHYSICS_VERSION, check_wall_intersect_parametric


def check_split_governance() -> dict[str, Any]:
    disjoint_ok = assert_blocks_disjoint()
    set_c_blocked = False
    try:
        guard_set_c("C", allow_set_c=False)
    except RuntimeError:
        set_c_blocked = True
    sets = {name: set(allocate_goal_seeds(name, 60, env_name="pusht")) for name in SET_B_BLOCKS}
    names = list(sets.keys())
    cross_overlap = sum(len(sets[names[i]] & sets[names[j]]) for i in range(len(names)) for j in range(i + 1, len(names)))
    return {
        "pass": bool(disjoint_ok and set_c_blocked and cross_overlap == 0),
        "disjoint_ranges": bool(disjoint_ok),
        "set_c_locked": bool(set_c_blocked),
        "cross_block_seed_overlap": int(cross_overlap),
        "blocks": {k: list(v) for k, v in SET_B_BLOCKS.items()},
    }


def check_pointmaze_compatibility_gate() -> dict[str, Any]:
    """PointMaze gate (P1-10): explicitly marks unsupported when deps/dataset missing."""
    ckpt_dir = CKPT_ROOT / "point_maze"
    dset_dir = REPO_ROOT / "data_cache" / "dino_wm" / "datasets" / "point_maze"
    ckpt_ok = (ckpt_dir / "hydra.yaml").exists() and (ckpt_dir / "checkpoints" / "model_latest.pth").exists()
    dset_ok = all((dset_dir / fn).exists() for fn in ("states.pth", "actions.pth", "seq_lengths.pth"))
    deps_ok = False
    reasons: list[str] = []
    if not ckpt_ok:
        reasons.append("Missing point_maze checkpoint")
    if not dset_ok:
        reasons.append(f"Missing PointMaze dataset files (states/actions/seq_lengths.pth) at {dset_dir}")
    try:
        ensure_dino_wm_on_path()
        import d4rl  # noqa: F401
        import mujoco_py  # noqa: F401
        from env.pointmaze.point_maze_wrapper import PointMazeWrapper  # noqa: F401

        deps_ok = True
    except Exception as exc:
        reasons.append(f"Missing PointMaze simulator deps: {type(exc).__name__}: {exc}")

    return {
        "status": "DROPPED_UNSUPPORTED_RUNTIME_CHECK_NOT_IMPLEMENTED" if (ckpt_ok and dset_ok and deps_ok) else "DROPPED_UNSUPPORTED_DEPS_MISSING",
        "checks": {"ckpt_present": ckpt_ok, "dataset_present": dset_ok, "deps_d4rl_mujoco": deps_ok},
        "reasons": reasons,
        "note": "Active release supports Push-T + Wall. Upstream conf/plan_point_maze.yaml sets alpha=0 on terminal proprio cost.",
    }


def _check_wall_geometry_and_physics(adapter: LndiDinoWMAdapter) -> dict[str, Any]:
    wall_x, hole_y = WALL_PRIMARY_LAYOUT
    adapter.set_wall_layout(wall_x, hole_y)
    door_space = int(adapter.env.wall_config.door_space)
    mismatches = 0
    for y in range(hole_y - door_space - 2, hole_y + door_space + 3):
        snap = {"env": "wall", "dot_pos": np.array([float(wall_x), float(y)], dtype=np.float32), "wall_x": wall_x, "hole_y": hole_y}
        pred_valid = adapter.is_valid_state(snap)
        img_free = float(adapter.env.wall_img[y, wall_x].item()) < 0.5
        if pred_valid != img_free:
            mismatches += 1
    edge_snap = {"env": "wall", "dot_pos": np.array([float(wall_x), float(hole_y + door_space)], dtype=np.float32), "wall_x": wall_x, "hole_y": hole_y}
    edge_valid = adapter.is_valid_state(edge_snap)

    # Verify exact Codex P0-04 repro cases under parametric collision solver!
    repro_cases = [
        ("vertical_border", (20.0, 58.0), (20.0, 61.0), True),
        ("doorway_edge_vertical", (31.0, 33.0), (31.0, 35.0), True),
        ("doorway_boundary_start", (32.0, 34.0), (32.0, 36.0), True),
        ("doorway_free_pass", (28.0, 30.0), (36.0, 30.0), False),
    ]
    repro_results = {}
    repro_ok = True
    for name, p1, p2, expect_hit in repro_cases:
        inter, reb = check_wall_intersect_parametric(np.array(p1), np.array(p2), wall_x=32.0, hole_y=30.0)
        got_hit = inter is not None
        finite_ok = (not got_hit) or (np.all(np.isfinite(inter)) and np.all(np.isfinite(reb)))
        valid_pos = True
        if got_hit:
            rx, ry = float(reb[0]), float(reb[1])
            valid_pos = 4.0 <= rx <= 60.0 and 4.0 <= ry <= 60.0
        ok = bool(got_hit == expect_hit and finite_ok and valid_pos)
        repro_results[name] = {
            "expect_hit": expect_hit,
            "got_hit": got_hit,
            "finite_ok": bool(finite_ok),
            "rebound": [float(reb[0]), float(reb[1])] if got_hit else None,
            "pass": ok,
        }
        if not ok:
            repro_ok = False

    wall_dset = REPO_ROOT / "data_cache" / "dino_wm" / "datasets" / "wall_single"
    return {
        "pass": bool(mismatches == 0 and edge_valid and door_space == 4 and repro_ok),
        "wall_physics_version": WALL_PHYSICS_VERSION,
        "primary_layout": [wall_x, hole_y],
        "door_space": door_space,
        "aperture_edge_valid": bool(edge_valid),
        "wall_img_mismatches": int(mismatches),
        "stats_from_disk": bool((wall_dset / "actions.pth").exists() and (wall_dset / "states.pth").exists()),
        "parametric_repro_checks": repro_results,
        "action_mean": [float(x) for x in adapter.action_mean],
        "action_std": [float(x) for x in adapter.action_std],
        "proprio_mean": [float(x) for x in adapter.proprio_mean],
        "proprio_std": [float(x) for x in adapter.proprio_std],
    }


def _check_fast_physics_parity(adapter: LndiDinoWMAdapter, ledger: LndiComputeLedger, n_trials: int = 40, seed: int = 123) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    grp = adapter.sample_shared_goal_group(goal_seed=20001, n_episodes=2, layout_regime="in_dist", ledger=ledger)
    snap = grp["start_snaps"][0]
    max_diff = 0.0
    n_checked = 0
    for _ in range(int(n_trials)):
        seq = rng.uniform(adapter.action_low, adapter.action_high, size=(3, adapter.action_dim)).astype(np.float32)
        if adapter.env_name == "wall":
            # Avoid upstream slope-division NaNs during oblique reference check.
            seq[:, 0] = np.where(np.abs(seq[:, 0]) < 0.08, 0.25, seq[:, 0])
        adapter.load_state_fast(snap)
        for b in range(seq.shape[0]):
            for _ in range(adapter.frameskip):
                if adapter.env_name == "pusht":
                    _, _, _, info = adapter.env.step(seq[b])
                    st_ref = np.asarray(info["state"], dtype=np.float32)
                else:
                    _, _, _, info = adapter.env.step(torch.tensor(seq[b], dtype=torch.float32))
                    st_ref = info["state"].detach().cpu().numpy().astype(np.float32)
        if not np.all(np.isfinite(st_ref)):
            continue
        res = adapter.rollout_blocks_fast(snap, seq, render_mode="none", ledger=ledger)
        if adapter.env_name == "wall" and res["max_contacts"] > 0:
            # Wall collision intentionally differs (parametric_v1 fixes upstream NaN/edge bugs).
            continue
        d = assert_finite_scalar(float(np.max(np.abs(res["final_state"] - st_ref))), f"{adapter.env_name}_physics_diff")
        max_diff = max(max_diff, d)
        n_checked += 1
    return {
        "pass": bool(n_checked > 0 and max_diff < 1e-6),
        "n_trials_requested": int(n_trials),
        "n_trials_free_space_compared": int(n_checked),
        "max_state_diff": float(max_diff),
    }


def _check_pusht_sampling_and_goal_consistency(
    adapter: LndiDinoWMAdapter,
    ledger: LndiComputeLedger,
    n_goals: int = 60,
    n_eps: int = 8,
) -> dict[str, Any]:
    """Audit Push-T geometric clearance (P0-02) & canonical goal consistency (P0-03)."""
    seeds = allocate_goal_seeds("B_prev", n_goals, env_name="pusht", offset=0)
    n_overlaps = 0
    n_goal_vel_mismatch = 0
    n_goal_pos_mismatch = 0
    total_starts = 0
    for gs in seeds:
        grp = adapter.sample_shared_goal_group(gs, n_episodes=n_eps, layout_regime="in_dist", ledger=ledger)
        g_st = np.asarray(grp["goal_state"], dtype=np.float64)
        g_ren = np.asarray(grp["goal_obs"]["state"], dtype=np.float64)
        if float(np.max(np.abs(g_st[5:7] - g_ren[5:7]))) > 1e-4 or float(np.max(np.abs(g_st[5:7]))) > 1e-4:
            n_goal_vel_mismatch += 1
        if float(np.max(np.abs(g_st[:5] - g_ren[:5]))) > 1e-3:
            n_goal_pos_mismatch += 1
        for sn in grp["start_snaps"]:
            total_starts += 1
            if not adapter.is_valid_state(sn, require_agent_clearance=True):
                n_overlaps += 1

    # Verify isolated render_goal_obs does NOT disturb active physics solver.
    g0 = adapter.sample_shared_goal_group(seeds[0], n_episodes=1, layout_regime="in_dist", ledger=ledger)
    adapter.load_state_fast(g0["start_snaps"][0])
    before = adapter.save_state()
    _ = adapter.render_goal_obs(g0["goal_state"], ledger=ledger)
    after = adapter.save_state()
    render_isolated = (before["block_pos"] == after["block_pos"] and before["agent_pos"] == after["agent_pos"])

    return {
        "pass": bool(n_overlaps == 0 and n_goal_vel_mismatch == 0 and n_goal_pos_mismatch == 0 and render_isolated),
        "n_goals_checked": int(n_goals),
        "n_starts_checked": int(total_starts),
        "n_overlapping_or_oob_starts": int(n_overlaps),
        "n_goal_vel_mismatches": int(n_goal_vel_mismatch),
        "n_goal_pos_mismatches": int(n_goal_pos_mismatch),
        "render_env_isolated": bool(render_isolated),
    }


def _check_pusht_objectives(adapter: LndiDinoWMAdapter) -> dict[str, Any]:
    s_goal = np.array([250.0, 250.0, 256.0, 256.0, 0.5, 0.0, 0.0], dtype=np.float32)
    s_far = np.array([50.0, 50.0, 400.0, 400.0, 2.5, 0.0, 0.0], dtype=np.float32)
    succ_exact = adapter.compute_benchmark_success(s_goal, s_goal)
    succ_far = adapter.compute_benchmark_success(s_far, s_goal)
    u_exact = adapter.compute_primary_utility(s_goal, s_goal)
    u_far = adapter.compute_primary_utility(s_far, s_goal)
    iou_exact = adapter.compute_secondary_iou(s_goal, s_goal)
    return {
        "pass": bool(succ_exact and not succ_far and abs(u_exact - 1.0) < 1e-6 and abs(iou_exact - 1.0) < 1e-6 and u_far < u_exact),
        "succ_exact": bool(succ_exact),
        "succ_far": bool(succ_far),
        "u_exact": float(u_exact),
        "u_far": float(u_far),
        "iou_exact": float(iou_exact),
    }


def _check_sdpa_and_wm_parity(adapter: LndiDinoWMAdapter, ledger: LndiComputeLedger) -> dict[str, Any]:
    grp = adapter.sample_shared_goal_group(goal_seed=20002, n_episodes=1, layout_regime="in_dist", ledger=ledger)
    init_snap = grp["start_snaps"][0]
    goal_obs = grp["goal_obs"]
    rng = np.random.default_rng(7)
    pfx = rng.uniform(adapter.action_low, adapter.action_high, size=(max(1, adapter.num_hist - 1), adapter.action_dim)).astype(np.float32)
    hist_obs, hist_acts, _, _, _ = adapter.rollout_history_obs(init_snap, pfx, use_prefix_replay=True, ledger=ledger)
    zh = adapter.encode_obs_batch([hist_obs], ledger=ledger)
    zg = adapter.encode_obs_batch([[goal_obs]], ledger=ledger)
    cands = rng.uniform(adapter.action_low, adapter.action_high, size=(12, 3, adapter.action_dim)).astype(np.float32)
    j_sdpa, _ = adapter.predict_final_return_batch(zh, zg, cands, hist_actions=hist_acts if adapter.num_hist > 1 else None, ledger=ledger)

    saved_fwds = []
    for block in adapter.wm.predictor.transformer.layers:
        attn_mod = block[0]
        if hasattr(attn_mod, "_lndi_orig_forward"):
            saved_fwds.append((attn_mod, attn_mod.forward))
            attn_mod.forward = attn_mod._lndi_orig_forward
    try:
        vis0 = torch.stack([adapter._obs_to_tensor(o["visual"]) for o in hist_obs], dim=0).unsqueeze(0).to(adapter.device)
        pro0 = torch.from_numpy(np.stack([adapter._norm_proprio(o["proprio"]) for o in hist_obs], axis=0)).unsqueeze(0).to(adapter.device)
        j_refs = []
        with torch.inference_mode():
            for i in range(cands.shape[0]):
                act_seq = np.concatenate([hist_acts, cands[i]], axis=0) if adapter.num_hist > 1 else cands[i]
                z_ref, _ = adapter.wm.rollout({"visual": vis0, "proprio": pro0}, adapter._pack_wm_action_np(act_seq[None, ...]))
                j_refs.append(adapter.score_latents_against_goal(z_ref, zg, step_idx=-1).item())
        j_ref = np.asarray(j_refs, dtype=np.float64)
    finally:
        for attn_mod, f in saved_fwds:
            attn_mod.forward = f

    max_diff = assert_finite_scalar(float(np.max(np.abs(j_sdpa - j_ref))), "sdpa_diff")
    max_rel_diff = assert_finite_scalar(
        float(np.max(np.abs(j_sdpa - j_ref) / np.maximum(np.abs(j_ref), 1.0))),
        "sdpa_rel_diff",
    )
    return {
        "pass": bool(max_diff < 5e-3 and max_rel_diff < 2e-3),
        "sdpa_layers_patched": int(adapter.sdpa_layers_patched),
        "max_score_diff_vs_upstream": max_diff,
        "max_rel_diff_vs_upstream": max_rel_diff,
        "n_candidates": int(cands.shape[0]),
    }


def _check_diff_adam(adapter: LndiDinoWMAdapter, ledger: LndiComputeLedger) -> dict[str, Any]:
    grp = adapter.sample_shared_goal_group(goal_seed=20003, n_episodes=1, layout_regime="in_dist", ledger=ledger)
    rng = np.random.default_rng(19)
    pfx = rng.uniform(adapter.action_low, adapter.action_high, size=(max(1, adapter.num_hist - 1), adapter.action_dim)).astype(np.float32)
    hist_obs, hist_acts, _, _, _ = adapter.rollout_history_obs(grp["start_snaps"][0], pfx, use_prefix_replay=True, ledger=ledger)
    zh = adapter.encode_obs_batch([hist_obs], ledger=ledger)
    zg = adapter.encode_obs_batch([[grp["goal_obs"]]], ledger=ledger)

    test_a = rng.uniform(adapter.action_low, adapter.action_high, size=(4, 3, adapter.action_dim)).astype(np.float32)
    j_inf, _ = adapter.predict_final_return_batch(zh, zg, test_a, hist_actions=hist_acts if adapter.num_hist > 1 else None, ledger=ledger)
    test_t = torch.tensor(test_a, device=adapter.device, dtype=torch.float32, requires_grad=True)
    with torch.enable_grad():
        j_diff = adapter.predict_final_return_differentiable(zh, zg, test_t, hist_actions=hist_acts if adapter.num_hist > 1 else None, ledger=ledger)
        j_diff.sum().backward()
    j_diff_np = j_diff.detach().cpu().numpy()
    fwd_diff = assert_finite_scalar(float(np.max(np.abs(j_diff_np - j_inf))), "diff_adam_fwd")
    fwd_rel_diff = assert_finite_scalar(
        float(np.max(np.abs(j_diff_np - j_inf) / np.maximum(np.abs(j_inf), 1.0))),
        "diff_adam_fwd_rel",
    )
    grad_ok = bool(test_t.grad is not None and torch.isfinite(test_t.grad).all() and float(test_t.grad.norm().item()) > 0.0)

    planner = DifferentiableBlockTiedAdamPlanner(adapter, horizon_blocks=3, n_restarts=4, opt_steps=12, lr=0.15)
    _, _, info = planner.plan(zh, hist_acts if adapter.num_hist > 1 else None, zg, seed=42, ledger=ledger)
    improved = bool(info["final_best_score"] >= info["init_best_score"] - 1e-6)
    return {
        "pass": bool(fwd_diff < 5e-3 and fwd_rel_diff < 2e-3 and grad_ok and improved and info["completed_all_steps"]),
        "forward_parity_diff": fwd_diff,
        "forward_parity_rel_diff": fwd_rel_diff,
        "grad_finite_nonzero": grad_ok,
        "grad_norm_first": float(info["grad_norm_first"]),
        "init_best_score": float(info["init_best_score"]),
        "final_best_score": float(info["final_best_score"]),
        "completed_all_steps": bool(info["completed_all_steps"]),
    }


def _profile_production_vram(adapter: LndiDinoWMAdapter, ledger: LndiComputeLedger, smoke: bool = False) -> dict[str, Any]:
    """Profile VRAM at real production pool sizes (B=32, 64, 130, H=5, 8-restart Adam, P1-13)."""
    if not torch.cuda.is_available() or adapter.device.type != "cuda":
        return {"skipped": True, "reason": "cuda_unavailable"}
    grp = adapter.sample_shared_goal_group(goal_seed=20004, n_episodes=1, layout_regime="in_dist", ledger=ledger)
    rng = np.random.default_rng(101)
    pfx = rng.uniform(adapter.action_low, adapter.action_high, size=(max(1, adapter.num_hist - 1), adapter.action_dim)).astype(np.float32)
    hist_obs, hist_acts, _, _, _ = adapter.rollout_history_obs(grp["start_snaps"][0], pfx, use_prefix_replay=True, ledger=ledger)
    zh = adapter.encode_obs_batch([hist_obs], ledger=ledger)
    zg = adapter.encode_obs_batch([[grp["goal_obs"]]], ledger=ledger)

    configs = [(32, 3), (64, 3)] if smoke else [(32, 3), (64, 3), (130, 3), (64, 5)]
    profiles: dict[str, Any] = {}
    for bsz, hb in configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cands = rng.uniform(adapter.action_low, adapter.action_high, size=(bsz, hb, adapter.action_dim)).astype(np.float32)
        adapter.predict_final_return_batch(zh, zg, cands, hist_actions=hist_acts if adapter.num_hist > 1 else None, ledger=ledger)
        torch.cuda.synchronize()
        profiles[f"pred_b{bsz}_h{hb}"] = {
            "peak_alloc_mib": round(float(torch.cuda.max_memory_allocated() / 1024**2), 2),
            "peak_reserved_mib": round(float(torch.cuda.max_memory_reserved() / 1024**2), 2),
        }
    # 8-restart Adam (4 restarts in smoke)
    n_r = 4 if smoke else 8
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pl = DifferentiableBlockTiedAdamPlanner(adapter, horizon_blocks=3, n_restarts=n_r, opt_steps=2, lr=0.1)
    pl.plan(zh, hist_acts if adapter.num_hist > 1 else None, zg, seed=1, ledger=ledger)
    torch.cuda.synchronize()
    profiles[f"diff_adam_r{n_r}_h3"] = {
        "peak_alloc_mib": round(float(torch.cuda.max_memory_allocated() / 1024**2), 2),
        "peak_reserved_mib": round(float(torch.cuda.max_memory_reserved() / 1024**2), 2),
    }
    return profiles


def _check_100_trajectory_restore_parity(
    adapter: LndiDinoWMAdapter,
    ledger: LndiComputeLedger,
    n_trajectories: int = 100,
    prefix_blocks: int = 5,
    cont_blocks: int = 3,
    seed: int = 20270,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    snap_state_diffs: dict[str, list[float]] = {"contact": [], "no_contact": []}
    snap_util_diffs: dict[str, list[float]] = {"contact": [], "no_contact": []}
    pfx_state_diffs: dict[str, list[float]] = {"contact": [], "no_contact": []}
    pfx_util_diffs: dict[str, list[float]] = {"contact": [], "no_contact": []}

    goal_seeds = allocate_goal_seeds("B_cal", 10, env_name=adapter.env_name, offset=50)
    groups = [adapter.sample_shared_goal_group(gs, n_episodes=2, layout_regime="in_dist", ledger=ledger) for gs in goal_seeds]

    for i in range(int(n_trajectories)):
        grp = groups[i % len(groups)]
        init_snap = grp["start_snaps"][i % len(grp["start_snaps"])]
        goal_state = grp["goal_state"]
        pfx_acts = rng.uniform(adapter.action_low, adapter.action_high, size=(prefix_blocks, adapter.action_dim)).astype(np.float32)
        cont_acts = rng.uniform(adapter.action_low, adapter.action_high, size=(cont_blocks, adapter.action_dim)).astype(np.float32)

        adapter.load_state_fast(init_snap, ledger=ledger)
        had_coll = False
        for b in range(prefix_blocks):
            for _ in range(adapter.frameskip):
                _, nc = adapter.step_physics_only(pfx_acts[b])
                had_coll = had_coll or (nc > 0)
        mid_snap = adapter.save_state()
        for b in range(cont_blocks):
            for _ in range(adapter.frameskip):
                st_cont, nc = adapter.step_physics_only(cont_acts[b])
                had_coll = had_coll or (nc > 0)
        ledger.add(physics_only_transitions=(prefix_blocks + cont_blocks) * adapter.frameskip)
        u_cont = adapter.compute_primary_utility(st_cont, goal_state)

        res_snap = adapter.rollout_blocks_fast(init_snap, cont_acts, use_prefix_replay=False, state_snap=mid_snap, render_mode="none", ledger=ledger)
        res_pfx = adapter.rollout_blocks_fast(init_snap, cont_acts, prefix_actions=pfx_acts, use_prefix_replay=True, render_mode="none", ledger=ledger)
        u_snap = adapter.compute_primary_utility(res_snap["final_state"], goal_state)
        u_pfx = adapter.compute_primary_utility(res_pfx["final_state"], goal_state)

        stratum = "contact" if had_coll else "no_contact"
        snap_state_diffs[stratum].append(assert_finite_scalar(float(np.max(np.abs(res_snap["final_state"] - st_cont))), "snap_sd"))
        snap_util_diffs[stratum].append(assert_finite_scalar(float(abs(u_snap - u_cont)), "snap_ud"))
        pfx_state_diffs[stratum].append(assert_finite_scalar(float(np.max(np.abs(res_pfx["final_state"] - st_cont))), "pfx_sd"))
        pfx_util_diffs[stratum].append(assert_finite_scalar(float(abs(u_pfx - u_cont)), "pfx_ud"))

    def _summ(xs: list[float]) -> dict[str, Any]:
        if not xs:
            return {"n": 0, "max": 0.0, "p95": 0.0, "mean": 0.0}
        arr = np.asarray(xs, dtype=np.float64)
        return {"n": int(arr.size), "max": float(np.max(arr)), "p95": float(np.quantile(arr, 0.95)), "mean": float(np.mean(arr))}

    snap_max = max(_summ(snap_state_diffs["contact"])["max"], _summ(snap_state_diffs["no_contact"])["max"])
    pfx_max = max(_summ(pfx_state_diffs["contact"])["max"], _summ(pfx_state_diffs["no_contact"])["max"])
    return {
        "pass": bool(pfx_max <= 1e-4),
        "n_trajectories": int(n_trajectories),
        "snapshot_restore_state_diff": {k: _summ(v) for k, v in snap_state_diffs.items()},
        "snapshot_restore_util_diff": {k: _summ(v) for k, v in snap_util_diffs.items()},
        "prefix_replay_state_diff": {k: _summ(v) for k, v in pfx_state_diffs.items()},
        "prefix_replay_util_diff": {k: _summ(v) for k, v in pfx_util_diffs.items()},
        "recommend_prefix_replay": bool(snap_max > 1e-4),
        "execution_policy": "continuous_mpc + prefix_replay_branching" if snap_max > 1e-4 else "continuous_mpc + snapshot_or_prefix_branching",
    }


def run_step0(
    out_dir: Path,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    n_trajectories: int = 100,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
    smoke: bool = False,
    require_cuda: bool = False,
) -> dict[str, Any]:
    step0_dir = Path(out_dir) / "step0"
    step0_dir.mkdir(parents=True, exist_ok=True)
    ledger = LndiComputeLedger()
    ledger.start_timer()
    code_fp = compute_code_fingerprint(REPO_ROOT)

    report: dict[str, Any] = {
        "code_fingerprint": code_fp,
        "smoke": bool(smoke),
        "split_governance": check_split_governance(),
        "pointmaze_gate": check_pointmaze_compatibility_gate(),
        "envs": {},
    }

    overall_pass = bool(report["split_governance"]["pass"])
    active_envs: list[str] = []

    for env_name in ("pusht", "wall"):
        adapter = LndiDinoWMAdapter(
            env_name=env_name, device=device, use_sdpa=use_sdpa,
            vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
            load_wm=True, require_cuda=require_cuda,
        )
        ledger.record_init_time(adapter.init_wall_clock_sec)
        env_res: dict[str, Any] = {
            "fast_physics_parity": _check_fast_physics_parity(adapter, ledger=ledger),
            "sdpa_and_wm_parity": _check_sdpa_and_wm_parity(adapter, ledger=ledger),
            "differentiable_adam": _check_diff_adam(adapter, ledger=ledger),
            "trajectory_restore_parity": _check_100_trajectory_restore_parity(
                adapter, ledger=ledger, n_trajectories=n_trajectories
            ),
        }
        if env_name == "wall":
            env_res["wall_geometry_and_stats"] = _check_wall_geometry_and_physics(adapter)
        else:
            env_res["pusht_objectives"] = _check_pusht_objectives(adapter)
            env_res["pusht_sampling_and_goals"] = _check_pusht_sampling_and_goal_consistency(
                adapter, ledger=ledger, n_goals=6 if smoke else 60, n_eps=4 if smoke else 8
            )

        vram_prof = _profile_production_vram(adapter, ledger=ledger, smoke=smoke)
        env_pass = all(bool(v["pass"]) for v in env_res.values())
        env_res["vram_profile"] = vram_prof
        env_res["pass"] = env_pass
        env_res["recommend_prefix_replay"] = bool(env_res["trajectory_restore_parity"]["recommend_prefix_replay"])
        env_res["num_hist"] = int(adapter.num_hist)
        env_res["frameskip"] = int(adapter.frameskip)
        env_res["vit_grid_note"] = "DINOv2-ViT-S/14 receives 196x196 -> 14x14 patch grid (P2)"
        env_res["decoder_loaded"] = bool(adapter.wm.decoder is not None)
        report["envs"][env_name] = env_res
        if env_pass:
            active_envs.append(env_name)
        else:
            overall_pass = False
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    report["active_envs"] = active_envs
    report["overall_pass"] = bool(overall_pass)
    report["ledger"] = ledger.to_dict()

    atomic_write_json(step0_dir / "step0_report.json", report, indent=2)

    lines = [
        "# LNDI Step 0 — Prerequisite Validation & Code Parity Report",
        "",
        f"- **Overall Verdict:** `{'PASS' if overall_pass else 'FAIL'}` (`smoke={smoke}`)",
        f"- **Code Fingerprint:** `{code_fp}`",
        f"- **Active Environments:** `{active_envs}`",
        f"- **PointMaze Gate:** `{report['pointmaze_gate']['status']}`",
        f"- **Wall Clock:** `{report['ledger']['wall_clock_sec']:.2f}s` | **Peak Alloc VRAM:** `{report['ledger']['peak_vram_alloc_mib']:.1f} MiB` | **Host RSS:** `{report['ledger']['host_rss_mib']:.1f} MiB`",
        "",
        "| Env | Pass | Free-Space Physics | SDPA vs Ref | Diff Adam | 100-Traj `snap` / `pfx` | Prefix Replay | Decoder |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e, er in report["envs"].items():
        tr = er["trajectory_restore_parity"]
        ts = max(tr["snapshot_restore_state_diff"]["contact"]["max"], tr["snapshot_restore_state_diff"]["no_contact"]["max"])
        tp = max(tr["prefix_replay_state_diff"]["contact"]["max"], tr["prefix_replay_state_diff"]["no_contact"]["max"])
        lines.append(
            f"| `{e}` | `{er['pass']}` | `{er['fast_physics_parity']['max_state_diff']:.2e}` | "
            f"`{er['sdpa_and_wm_parity']['max_score_diff_vs_upstream']:.2e}` | `{er['differentiable_adam']['pass']}` | "
            f"`{ts:.2e}` / `{tp:.2e}` | `{tr['recommend_prefix_replay']}` | `{er['decoder_loaded']}` |"
        )
    atomic_write_text(step0_dir / "step0_report.md", "\n".join(lines) + "\n")
    return report
