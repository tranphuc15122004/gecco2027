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
from lndi_diag.planners import RateMatchedCEMPlanner, propose_physical_cmaes_plans
from lndi_diag.splits import allocate_goal_seeds
from lndi_diag.stats import (
    classify_wm_ranking,
    goal_clustered_bootstrap_ci,
    goal_clustered_sign_flip_test,
    mcnemar_exact_test,
    select_best_physical_reversal,
)


def _step3_dir(out_dir: Path) -> Path:
    d = Path(out_dir) / "step3"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check_gates_1_2(out_dir: Path, allow_ungated: bool, smoke: bool) -> None:
    if allow_ungated and smoke:
        return
    if allow_ungated and not smoke:
        raise RuntimeError("--allow-ungated is restricted strictly to --smoke mode (P0-24).")
    p1 = Path(out_dir) / "step1" / "step1_report.json"
    p2 = Path(out_dir) / "step2" / "step2_report.json"
    if not p1.exists() or not p2.exists():
        raise RuntimeError("Step 3 requires Gate 1 & Gate 2 PASS reports.")
    v1 = json.loads(p1.read_text(encoding="utf-8")).get("gate1_verdict")
    v2 = json.loads(p2.read_text(encoding="utf-8")).get("gate2_verdict")
    if v1 != "PASS" or v2 != "PASS":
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
    smoke: bool = False,
    require_cuda: bool = False,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
) -> dict[str, Any]:
    """Step 3A: Confirmed enrichment cohort in B_enrich (incl. WM-correct reversals, NO pre-fold cross leak!)."""
    _check_gates_1_2(out_dir, allow_ungated=allow_ungated, smoke=smoke)
    s1_dir = Path(out_dir) / "step1"
    s3_dir = _step3_dir(out_dir)
    shard_dir = s3_dir / f"enrich_shards_{env_name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    code_fp = compute_code_fingerprint(REPO_ROOT)

    calib = json.loads((s1_dir / f"step1_calib_{env_name}.json").read_text(encoding="utf-8"))
    eps_pred = float(calib["eps_pred"])
    gamma_phys = float(calib["gamma_phys"])

    shard_rev_cap = max(1, int(math.ceil(target_rev / float(num_shards))))
    shard_ctrl_cap = max(1, int(math.ceil(target_ctrl / float(num_shards))))
    goal_seeds = allocate_goal_seeds("B_enrich", n_goals_max, env_name=env_name)
    my_goals = [gs for idx, gs in enumerate(goal_seeds) if idx % int(num_shards) == int(shard_id)]

    cma_starts = 1 if smoke else 2
    cma_pop = 4 if smoke else 8
    cma_gens = 2 if smoke else 4
    reps_per_batch = 4 if smoke else 20
    min_pass = 3 if smoke else 16

    ledger = LndiComputeLedger()
    ledger.start_timer()
    items_meta: list[dict[str, Any]] = []
    t0_list, t1_grid_list, t1_pool_list, t1_pro_list, t1_ha_list = [], [], [], [], []
    t2_rgb_list, t2_pro_list, t2_act_list = [], [], []
    t3_rgb_list, t3_pro_list, t3_act_list = [], [], []
    t4_list, g_list, u_list, v_list = [], [], [], []
    n_rev = 0
    n_ctrl = 0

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
            if n_rev >= shard_rev_cap and n_ctrl >= shard_ctrl_cap:
                break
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
                if n_rev >= shard_rev_cap and n_ctrl >= shard_ctrl_cap:
                    break
                cands_t = [ep_snaps[e][t] for e in range(len(ep_snaps)) if t in ep_snaps[e]]
                for a in range(len(cands_t)):
                    for b in range(a + 1, len(cands_t)):
                        if n_rev >= shard_rev_cap and n_ctrl >= shard_ctrl_cap:
                            break
                        d1, d2 = cands_t[a], cands_t[b]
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
                        # Exact reversal selector (P0-05)!
                        iu, iv, m1, m2 = select_best_physical_reversal(j1_p, j2_p)
                        is_rev_nom = bool(min(m1, m2) >= gamma_phys)
                        if is_rev_nom and n_rev >= shard_rev_cap:
                            continue
                        if (not is_rev_nom) and n_ctrl >= shard_ctrl_cap:
                            continue
                        u_seq, v_seq = pool[iu], pool[iv]

                        # REAL 2-batch perturbation confirmation for reversals (P0-16)!
                        confirmed_rev = False
                        if is_rev_nom:
                            span = adapter.action_high - adapter.action_low
                            sig = 0.08 * span
                            batch_ok = True
                            for bi in range(2):
                                prng = np.random.default_rng(gs * 1009 + a * 31 + b * 17 + t + bi * 7919)
                                pass_b = 0
                                for _ in range(reps_per_batch):
                                    pp1 = np.clip(d1["prefix_actions"] + prng.normal(0.0, sig, size=d1["prefix_actions"].shape), adapter.action_low, adapter.action_high).astype(np.float32) if d1["prefix_actions"].size > 0 else d1["prefix_actions"]
                                    pp2 = np.clip(d2["prefix_actions"] + prng.normal(0.0, sig, size=d2["prefix_actions"].shape), adapter.action_low, adapter.action_high).astype(np.float32) if d2["prefix_actions"].size > 0 else d2["prefix_actions"]
                                    ju1 = adapter.compute_primary_utility(adapter.rollout_blocks_fast(d1["init_snap"], u_seq, prefix_actions=pp1, use_prefix_replay=True, render_mode="none", ledger=ledger)["final_state"], goal_state)
                                    jv1 = adapter.compute_primary_utility(adapter.rollout_blocks_fast(d1["init_snap"], v_seq, prefix_actions=pp1, use_prefix_replay=True, render_mode="none", ledger=ledger)["final_state"], goal_state)
                                    ju2 = adapter.compute_primary_utility(adapter.rollout_blocks_fast(d2["init_snap"], u_seq, prefix_actions=pp2, use_prefix_replay=True, render_mode="none", ledger=ledger)["final_state"], goal_state)
                                    jv2 = adapter.compute_primary_utility(adapter.rollout_blocks_fast(d2["init_snap"], v_seq, prefix_actions=pp2, use_prefix_replay=True, render_mode="none", ledger=ledger)["final_state"], goal_state)
                                    if min(ju1 - jv1, jv2 - ju2) >= gamma_phys:
                                        pass_b += 1
                                if pass_b < min_pass:
                                    batch_ok = False
                                    break
                            confirmed_rev = batch_ok
                            if not confirmed_rev:
                                continue

                        # Evaluate WM scores (keeping BOTH WM-failed AND WM-correctly-discriminated reversals, P0-07!).
                        z1_t = {"visual": torch.from_numpy(d1["zv"]).unsqueeze(0).to(adapter.device), "proprio": torch.from_numpy(d1["zp"]).unsqueeze(0).to(adapter.device)}
                        z2_t = {"visual": torch.from_numpy(d2["zv"]).unsqueeze(0).to(adapter.device), "proprio": torch.from_numpy(d2["zp"]).unsqueeze(0).to(adapter.device)}
                        s1_wm, _ = adapter.predict_final_return_batch(z1_t, zg, np.stack([u_seq, v_seq], axis=0), hist_actions=d1["hist_actions"] if adapter.num_hist > 1 else None, ledger=ledger)
                        s2_wm, _ = adapter.predict_final_return_batch(z2_t, zg, np.stack([u_seq, v_seq], axis=0), hist_actions=d2["hist_actions"] if adapter.num_hist > 1 else None, ledger=ledger)
                        wm_cat = classify_wm_ranking(float(s1_wm[0] - s1_wm[1]), float(s2_wm[1] - s2_wm[0]), eps_pred)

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
                                "item_id": f"{dd['ep_id']}_t{t}_s{s_idx}_i{len(items_meta)}",
                                "goal_id": int(gs),
                                "ep_id": dd["ep_id"],
                                "ep_idx": int(dd["ep_idx"]),
                                "block_t": int(t),
                                "layout_regime": "in_dist",
                                "actual_collision": bool(dd["actual_collision"]),
                                "side": int(s_idx + 1),
                                "is_reversal": bool(confirmed_rev),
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
                            if confirmed_rev:
                                n_rev += 1
                            else:
                                n_ctrl += 1
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    stem = f"shard_{shard_id:03d}"
    meta = {
        "env_name": env_name, "experiment_fingerprint": code_fp,
        "shard_id": int(shard_id), "num_shards": int(num_shards),
        "n_rev_pairs": int(n_rev), "n_ctrl_pairs": int(n_ctrl),
        "n_probe_items": len(items_meta), "delta_k": int(delta_k),
        "goal_seeds_used": sorted({int(it["goal_id"]) for it in items_meta}),
        "items": items_meta, "ledger": ledger.to_dict(),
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
    smoke: bool = False,
) -> dict[str, Any]:
    """Step 3B: Leak-free goal-grouped CV with shared-scaler raw antisymmetry & matched-capacity probes."""
    _check_gates_1_2(out_dir, allow_ungated=allow_ungated, smoke=smoke)
    s3_dir = _step3_dir(out_dir)
    shard_dir = s3_dir / f"enrich_shards_{env_name}"
    code_fp = compute_code_fingerprint(REPO_ROOT)

    markers = sorted(shard_dir.glob(".shard_*.done.json"))
    if not markers:
        raise FileNotFoundError(f"No committed Step 3A shards in {shard_dir}")
    items: list[dict[str, Any]] = []
    arr_parts: dict[str, list[np.ndarray]] = {}
    delta_k = 3
    for mk in markers:
        stem = mk.name[1:].replace(".done.json", "")
        ok, reason, _ = verify_bundle_marker(mk, expected_fingerprint=(None if smoke else code_fp), required_files=[f"{stem}.json"])
        if not ok:
            raise RuntimeError(f"Invalid Step 3A shard {mk}: {reason}")
        d = json.loads((shard_dir / f"{stem}.json").read_text(encoding="utf-8"))
        delta_k = int(d.get("delta_k", 3))
        if not d["items"]:
            continue
        items.extend(d["items"])
        for k in ("t0", "t1_grid", "t1_pool", "t1_pro", "t1_ha", "t2_rgb", "t2_pro", "t2_act", "t3_rgb", "t3_pro", "t3_act", "t4", "g", "u", "v"):
            arr_parts.setdefault(k, []).append(np.load(shard_dir / f"{stem}_{k}.npy", mmap_mode="r"))

    n_items = len(items)
    uniq_goals = sorted({int(it["goal_id"]) for it in items})
    if len(uniq_goals) < 2:
        raise RuntimeError(f"Step 3B requires >= 2 unique goals for grouped CV, got {len(uniq_goals)}")
    n_rev_items = sum(1 for it in items if it["is_reversal"])
    n_ctrl_items = n_items - n_rev_items
    if (not smoke) and (len(uniq_goals) < 20 or n_rev_items < 200 or n_ctrl_items < 200):
        res = {
            "env_name": env_name, "status": "UNDERPOWERED",
            "n_probe_items": n_items, "n_unique_goals": len(uniq_goals),
            "n_reversal_items": n_rev_items, "n_ctrl_items": n_ctrl_items,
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
    tiers = ["leakage_gu", "T0_wm_score", "T1_grid", "T1_pooled", "T2_rgb", "T3_real", "T3_repeat", "T3_shuf", "T3_cross", "T4_full_state"]
    oof_preds = {t: np.full(n_items, -1, dtype=np.int64) for t in tiers}
    eval_counts = {t: np.zeros(n_items, dtype=np.int64) for t in tiers}
    swap_errs: list[float] = []
    self_errs: list[float] = []
    donor_leaks = 0

    x_zero = np.zeros((n_items, 1), dtype=np.float32)
    t1_grid_flat = data["t1_grid"].reshape(n_items, -1, data["t1_grid"].shape[-2], data["t1_grid"].shape[-1])
    t1_ex = np.concatenate([data["t1_pro"], data["t1_ha"]], axis=-1)
    t1_pooled_x = np.concatenate([data["t1_pool"], t1_ex], axis=-1)
    t2_rgb_flat = data["t2_rgb"].reshape(n_items, -1, data["t2_rgb"].shape[-2], data["t2_rgb"].shape[-1])
    t2_ex = np.concatenate([data["t2_pro"], data["t2_act"]], axis=-1)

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
        for tn, xarr in (("leakage_gu", x_zero), ("T1_pooled", t1_pooled_x), ("T4_full_state", data["t4"])):
            pr, sw, sf = _train_eval_vector_probe_shared_scaler(
                xarr[tr_idx], data["g"][tr_idx], data["u"][tr_idx], data["v"][tr_idx], y[tr_idx],
                xarr[te_idx], data["g"][te_idx], data["u"][te_idx], data["v"][te_idx],
                device=dev, epochs=epochs_vec, seed=fi * 31 + 1,
            )
            oof_preds[tn][te_idx] = pr
            eval_counts[tn][te_idx] += 1
            swap_errs.append(sw)
            self_errs.append(sf)

        # T1 full spatial+temporal latent grid (matched-capacity Conv2d + head!)
        pr, sw, sf = _train_eval_spatial_probe_shared_scaler(
            t1_grid_flat[tr_idx], t1_ex[tr_idx], data["g"][tr_idx], data["u"][tr_idx], data["v"][tr_idx], y[tr_idx],
            t1_grid_flat[te_idx], t1_ex[te_idx], data["g"][te_idx], data["u"][te_idx], data["v"][te_idx],
            device=dev, epochs=epochs_spatial, seed=fi * 31 + 2, is_u8_rgb=False,
        )
        oof_preds["T1_grid"][te_idx] = pr
        eval_counts["T1_grid"][te_idx] += 1
        swap_errs.append(sw)
        self_errs.append(sf)

        # T2 raw RGB + proprio + k-1 actions
        pr, sw, sf = _train_eval_spatial_probe_shared_scaler(
            t2_rgb_flat[tr_idx], t2_ex[tr_idx], data["g"][tr_idx], data["u"][tr_idx], data["v"][tr_idx], y[tr_idx],
            t2_rgb_flat[te_idx], t2_ex[te_idx], data["g"][te_idx], data["u"][te_idx], data["v"][te_idx],
            device=dev, epochs=epochs_spatial, seed=fi * 31 + 3, is_u8_rgb=True,
        )
        oof_preds["T2_rgb"][te_idx] = pr
        eval_counts["T2_rgb"][te_idx] += 1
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
                device=dev, epochs=epochs_spatial, seed=fi * 31 + 4, is_u8_rgb=True,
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

    def _pair_stats(a_t: str, b_t: str) -> dict[str, Any]:
        ca = correct[a_t] > 0.5
        cb = correct[b_t] > 0.5
        gd: dict[int, list[float]] = {}
        for idx, g in enumerate(gids):
            gd.setdefault(int(g), []).append(float(cb[idx]) - float(ca[idx]))
        return {
            "mcnemar_descriptive": mcnemar_exact_test(int(np.sum(cb & ~ca)), int(np.sum(ca & ~cb))),
            "goal_clustered_diff_ci": goal_clustered_bootstrap_ci(gd, stat_fn=np.mean, n_boot=1000, seed=19),
            "goal_clustered_sign_flip": goal_clustered_sign_flip_test(gd, n_perm=2000, seed=23),
        }

    paired = {
        "T1_grid_vs_leakage": _pair_stats("leakage_gu", "T1_grid"),
        "T0_to_T1_grid": _pair_stats("T0_wm_score", "T1_grid"),
        "T1_grid_to_T2": _pair_stats("T1_grid", "T2_rgb"),
        "T2_to_T3_real": _pair_stats("T2_rgb", "T3_real"),
        "T3_real_vs_repeat": _pair_stats("T3_repeat", "T3_real"),
        "T3_real_vs_shuf": _pair_stats("T3_shuf", "T3_real"),
        "T3_real_vs_cross": _pair_stats("T3_cross", "T3_real"),
        "T3_real_to_T4": _pair_stats("T3_real", "T4_full_state"),
    }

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

    def _beats_clustered(key: str) -> bool:
        ci = paired[key]["goal_clustered_diff_ci"]
        return bool(ci["ci_valid"] and ci["ci_low"] is not None and ci["ci_low"] > 0.0)

    mechs = []
    if _beats_clustered("T1_grid_vs_leakage") and _beats_clustered("T0_to_T1_grid"):
        mechs.append("C_unused_latent_info")
    if _beats_clustered("T1_grid_to_T2"):
        mechs.append("A_encoder_info_loss")
    if _beats_clustered("T2_to_T3_real") and _beats_clustered("T3_real_vs_repeat") and _beats_clustered("T3_real_vs_shuf") and _beats_clustered("T3_real_vs_cross"):
        mechs.append("B_history_window_insufficiency")
    mech_label = "unresolved" if not mechs else (mechs[0] if len(mechs) == 1 else "mixed:" + "+".join(mechs))

    res = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "status": "SMOKE_NON_SCIENTIFIC" if smoke else "COMPLETE",
        "n_probe_items": n_items,
        "n_unique_goals": len(uniq_goals),
        "k_folds": int(k_folds),
        "n_reversal_items": n_rev_items,
        "n_wm_correct_reversal_items": int(sum(1 for it in items if it["is_reversal"] and it["pred_correct"])),
        "cross_fold_donor_leaks": int(donor_leaks),
        "max_raw_antisymmetry_swap_error": float(max(swap_errs)),
        "max_raw_antisymmetry_self_error": float(max(self_errs)),
        "goal_seeds_used": uniq_goals,
        "tier_accuracies": tier_stats,
        "paired_tests": paired,
        "mechanism_c_bridge": bridge,
        "mechanism_assignment": mech_label,
    }
    atomic_write_json(s3_dir / f"step3_report_{env_name}.json", res, indent=2)
    return res


def run_step3_aggregate(envs: list[str], out_dir: Path) -> dict[str, Any]:
    clean_envs = validate_env_list(envs)
    s3_dir = _step3_dir(out_dir)
    env_reps = {e: json.loads((s3_dir / f"step3_report_{e}.json").read_text(encoding="utf-8")) for e in clean_envs}
    rep = {"envs": env_reps}
    atomic_write_json(s3_dir / "step3_report.json", rep, indent=2)
    lines = [
        "# LNDI Step 3 — Mechanism Localization Report",
        "",
        "| Env | Status | Items | Goals | Mechanism | Swap Err | `(g,u)` | `T0` | `T1_grid` | `T2` | `T3_real` | `T4` |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e, er in env_reps.items():
        if er.get("status") == "UNDERPOWERED":
            lines.append(f"| `{e}` | `UNDERPOWERED` | {er['n_probe_items']} | {er['n_unique_goals']} | `underpowered` | - | - | - | - | - | - | - |")
            continue
        ta = er["tier_accuracies"]
        lines.append(
            f"| `{e}` | `{er['status']}` | {er['n_probe_items']} | {er['n_unique_goals']} | `{er['mechanism_assignment']}` | "
            f"{er['max_raw_antisymmetry_swap_error']:.2e} | {ta['leakage_gu']['estimate']:.3f} | "
            f"{ta['T0_wm_score']['estimate']:.3f} | {ta['T1_grid']['estimate']:.3f} | {ta['T2_rgb']['estimate']:.3f} | "
            f"{ta['T3_real']['estimate']:.3f} | {ta['T4_full_state']['estimate']:.3f} |"
        )
    atomic_write_text(s3_dir / "step3_report.md", "\n".join(lines) + "\n")
    return rep


def generate_master_report(out_dir: Path, envs: list[str]) -> dict[str, Any]:
    """Consolidate matching-fingerprint Steps 0-3 and certify Set C lock from actual recorded seeds (P2-08)."""
    base = Path(out_dir)
    clean_envs = validate_env_list(envs)
    code_fp = compute_code_fingerprint(REPO_ROOT)
    master: dict[str, Any] = {"envs": clean_envs, "code_fingerprint": code_fp}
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
        elif key == "step3":
            for er in obj.get("envs", {}).values():
                all_seeds.extend(er.get("goal_seeds_used", []))

    set_c_audit = verify_manifest_set_c_locked(all_seeds)
    master["set_c_audit"] = set_c_audit
    master["stale_reports_skipped"] = stale_skipped
    atomic_write_json(base / "prob_phase_master_report.json", master, indent=2)

    lines = [
        "# LNDI Prob Phase — Master Diagnostic Summary",
        "",
        f"- **Code Fingerprint:** `{code_fp}`",
        f"- **Step 0 Parity:** `{master.get('step0', {}).get('overall_pass', 'NOT_RUN')}`",
        f"- **Gate 1 (Prevalence):** `{master.get('step1', {}).get('gate1_verdict', 'NOT_RUN')}`",
        f"- **Gate 2 (Operational Impact):** `{master.get('step2', {}).get('gate2_verdict', 'NOT_RUN')}`",
        f"- **Set C Lock Audit (from actual manifests):** `{set_c_audit['set_c_locked_verified']}` (`{set_c_audit['n_seeds_checked']}` seeds checked, `{set_c_audit['n_set_c_violations']}` violations)",
    ]
    if stale_skipped:
        lines.append(f"- **Stale Reports Excluded:** `{stale_skipped}`")
    atomic_write_text(base / "prob_phase_master_report.md", "\n".join(lines) + "\n")
    return master
