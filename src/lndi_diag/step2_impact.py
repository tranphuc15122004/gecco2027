"""Step 2 — Establish operational impact of LNDI (remediated post-Codex audit).

Fixes:
- P0-01: Step 2B runs EVERY baseline episode completely independently (zero simulator interleaving!)
         and asserts exact replayed full-state equality before branching Arms 2/3/4.
- P0-10: Step 2A groups all evaluated plans by EXACT deduplicated first block and takes componentwise
         continuation maxima Q_i(b) before computing shared V_i, R_shared, and R_first.
- P0-11: Evaluates ALL confirmed near reversals (no 120 cap), draws true random 25% convergence subset
         after cohort construction, EXTENDS the 32x32 menu to nested 64x64, and gates on convergence!
- P0-12: Step 2C computes TRUE closed-loop first-block realized regret V_i - Q_i(b_pi) (unclamped!)
         under identical continuation budget, augmenting the shared menu with all planner first blocks.
- P0-13: Runs explicit finite-library 2*eta bridge verification over common candidate banks.
- P0-14: Immutable fork records keyed by (goal_id, ep_idx, block_t), matched Arm 4 partner on
         (goal_id, block_t, actual_collision) + progress caliper, and CRN post-override MPC seeds!
- P0-15: Fail-closed Gate 2 requiring complete planner CIs, passed convergence, passed nested invariant,
         adequate support (N_eligible >= 235), and positive primary BENCHMARK SUCCESS effect.
- P1-08: Uses centralized build_standard_planners() and checks diff_adam completed_all_steps.
- P1-14: Step 2A uses load_wm=False (pure CPU, zero GPU VRAM!).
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
)
from lndi_diag.manifest import (
    atomic_publish_bundle,
    atomic_write_json,
    atomic_write_text,
    compute_code_fingerprint,
    validate_env_list,
    verify_bundle_marker,
)
from lndi_diag.planners import build_standard_planners
from lndi_diag.splits import allocate_goal_seeds
from lndi_diag.stats import (
    compute_minimax_regret_from_arrays,
    evaluate_2eta_bridge,
    goal_clustered_bootstrap_ci,
    goal_clustered_sign_flip_test,
    match_controls_and_estimate_excess,
    mcnemar_exact_test,
    paired_clustered_diff_ci,
    ratio_of_aggregates_bootstrap_ci,
)


def _step2_dir(out_dir: Path) -> Path:
    d = Path(out_dir) / "step2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check_gate1(
    out_dir: Path,
    env_name: str,
    allow_ungated: bool,
    allow_proximity_qualified: bool,
    smoke: bool,
) -> str:
    """Strict Gate 1 check returning explicit qualification tier (Plan v2.1)."""
    if allow_ungated and smoke:
        return "SMOKE"
    if allow_ungated and not smoke:
        raise RuntimeError("--allow-ungated is restricted strictly to --smoke mode (P0-24).")
    p = Path(out_dir) / "step1" / "step1_report.json"
    if not p.exists():
        raise RuntimeError("Step 2 requires Step 1 Gate 1 report.")
    rep = json.loads(p.read_text(encoding="utf-8"))
    verdict = rep.get("gate1_verdict")
    if verdict == "PASS":
        return "FULL_PASS"
    if allow_proximity_qualified:
        es = rep.get("envs", {}).get(env_name, {})
        if bool(es.get("step2_proximity_qualified", False)) and bool(es.get("integrity_ok", False)):
            return str(es.get("qualification_tier", "PROXIMITY_RISK_UNIDENTIFIED_EXCESS"))
        raise RuntimeError(
            f"Step 2 blocked for {env_name}: env_verdict={es.get('env_verdict')!r}, "
            f"step2_proximity_qualified={es.get('step2_proximity_qualified')!r}, "
            f"integrity_ok={es.get('integrity_ok')!r}."
        )
    raise RuntimeError(f"Step 2 blocked: Gate 1 verdict is {verdict!r} (expected 'PASS').")


def _load_prefix_replay_flag(out_dir: Path, env_name: str) -> bool:
    p = Path(out_dir) / "step0" / "step0_report.json"
    if not p.exists():
        return True
    try:
        return bool(json.loads(p.read_text(encoding="utf-8"))["envs"][env_name]["recommend_prefix_replay"])
    except Exception:
        return True


def _block_key(b_act: np.ndarray) -> tuple[float, ...]:
    return tuple(float(round(x, 6)) for x in np.asarray(b_act, dtype=np.float64).reshape(-1).tolist())


def compute_grouped_menu_regret(
    evals_by_block: dict[tuple[float, ...], dict[str, Any]],
    shared_seq_j1: list[float],
    shared_seq_j2: list[float],
) -> dict[str, Any]:
    """Exact componentwise Q_i(b) grouping by deduplicated first block (P0-10!)."""
    if not evals_by_block or not shared_seq_j1:
        raise ValueError("Empty finite menu in compute_grouped_menu_regret")
    q1_list = [max(v["j1_vals"]) for v in evals_by_block.values()]
    q2_list = [max(v["j2_vals"]) for v in evals_by_block.values()]
    q1_arr = np.asarray(q1_list, dtype=np.float64)
    q2_arr = np.asarray(q2_list, dtype=np.float64)
    j1_sh = np.asarray(shared_seq_j1, dtype=np.float64)
    j2_sh = np.asarray(shared_seq_j2, dtype=np.float64)
    v1 = float(max(np.max(q1_arr), np.max(j1_sh)))
    v2 = float(max(np.max(q2_arr), np.max(j2_sh)))
    r_shared, sh_idx = compute_minimax_regret_from_arrays(v1, v2, j1_sh, j2_sh)
    r_first, fi_idx = compute_minimax_regret_from_arrays(v1, v2, q1_arr, q2_arr)
    if not (0.0 <= r_first <= r_shared + 1e-9 and r_shared <= 1.0 + 1e-9):
        raise AssertionError(f"Regret invariant violated: R_first={r_first}, R_shared={r_shared}")
    return {
        "v1_hat": v1,
        "v2_hat": v2,
        "r_shared": float(r_shared),
        "r_first": float(r_first),
        "shared_best_idx": int(sh_idx),
        "first_best_idx": int(fi_idx),
        "n_unique_first_blocks": int(len(evals_by_block)),
        "n_shared_seqs": int(len(j1_sh)),
    }


def _eval_nested_first_block_menu(
    adapter: LndiDinoWMAdapter,
    r1: dict[str, Any],
    r2: dict[str, Any],
    pair: dict[str, Any],
    base_first: int,
    base_cont: int,
    extend_to_2x: bool,
    use_prefix_replay: bool,
    seed: int,
    ledger: LndiComputeLedger,
) -> dict[str, Any]:
    """Build ONE deduplicated finite menu keyed by exact first block; optionally extend to nested 2x superset."""
    rng = np.random.default_rng(int(seed))
    init1, ssnap1 = deserialize_snap(r1["init_snap"]), deserialize_snap(r1["state_snap"])
    init2, ssnap2 = deserialize_snap(r2["init_snap"]), deserialize_snap(r2["state_snap"])
    pfx1 = np.asarray(r1["prefix_actions"], dtype=np.float32)
    pfx2 = np.asarray(r2["prefix_actions"], dtype=np.float32)
    goal_state = np.asarray(r1["goal_state"], dtype=np.float32)

    hb = int(pair.get("horizon_blocks", adapter.block_horizon))
    rem_h = max(1, hb - 1)
    u_plan = np.asarray(pair["u_plan"], dtype=np.float32).reshape(hb, adapter.action_dim)
    v_plan = np.asarray(pair["v_plan"], dtype=np.float32).reshape(hb, adapter.action_dim)
    sh_plan = np.asarray(pair["shared_best_plan"], dtype=np.float32).reshape(hb, adapter.action_dim)
    cem1 = np.asarray(r1["cem_plan"], dtype=np.float32).reshape(hb, adapter.action_dim)
    cem2 = np.asarray(r2["cem_plan"], dtype=np.float32).reshape(hb, adapter.action_dim)

    def _roll_one(init_s, pfx, ssnap, seq):
        o = adapter.rollout_blocks_fast(
            init_s, seq, prefix_actions=pfx, use_prefix_replay=use_prefix_replay,
            state_snap=ssnap, render_mode="none", ledger=ledger,
        )
        return float(adapter.compute_primary_utility(o["final_state"], goal_state))

    evals_by_block: dict[tuple[float, ...], dict[str, Any]] = {}
    shared_j1: list[float] = []
    shared_j2: list[float] = []
    seen_seqs: set[tuple[float, ...]] = set()

    def _add_eval(seq: np.ndarray, is_shared: bool) -> None:
        s_key = _block_key(seq)
        bk = _block_key(seq[0])
        if bk not in evals_by_block:
            evals_by_block[bk] = {"action": seq[0].copy().tolist(), "j1_vals": [], "j2_vals": []}
        if s_key in seen_seqs:
            return
        seen_seqs.add(s_key)
        j1 = _roll_one(init1, pfx1, ssnap1, seq)
        j2 = _roll_one(init2, pfx2, ssnap2, seq)
        evals_by_block[bk]["j1_vals"].append(j1)
        evals_by_block[bk]["j2_vals"].append(j2)
        if is_shared:
            shared_j1.append(j1)
            shared_j2.append(j2)

    # Always include exact witness & CEM plans in shared library (and grouped under their exact first block!).
    seed_seqs = [u_plan, v_plan, sh_plan, cem1, cem2]
    for sq in seed_seqs:
        _add_eval(sq, is_shared=True)

    def _expand_to(target_first: int, target_cont: int) -> None:
        # Ensure at least target_first UNIQUE first blocks exist.
        while len(evals_by_block) < int(target_first):
            fb = rng.uniform(adapter.action_low, adapter.action_high, size=(1, adapter.action_dim)).astype(np.float32)
            cont = rng.uniform(adapter.action_low, adapter.action_high, size=(rem_h, adapter.action_dim)).astype(np.float32)
            _add_eval(np.concatenate([fb, cont], axis=0), is_shared=True)
        # Ensure at least target_cont continuations per first block for first `target_first` blocks.
        keys_snapshot = list(evals_by_block.keys())[: int(target_first)]
        for bk in keys_snapshot:
            fb_arr = np.asarray(evals_by_block[bk]["action"], dtype=np.float32).reshape(1, adapter.action_dim)
            while len(evals_by_block[bk]["j1_vals"]) < int(target_cont):
                cont = rng.uniform(adapter.action_low, adapter.action_high, size=(rem_h, adapter.action_dim)).astype(np.float32)
                _add_eval(np.concatenate([fb_arr, cont], axis=0), is_shared=True)

    _expand_to(base_first, base_cont)
    res_base = compute_grouped_menu_regret(evals_by_block, shared_j1, shared_j2)
    conv = None
    if extend_to_2x:
        # STRICT NESTED SUPERSET extension (32x32 -> 64x64 keeping ALL original candidates!).
        _expand_to(base_first * 2, base_cont * 2)
        res_2x = compute_grouped_menu_regret(evals_by_block, shared_j1, shared_j2)
        conv = {
            "r_first_2x": res_2x["r_first"],
            "r_shared_2x": res_2x["r_shared"],
            "delta_r_first": float(abs(res_2x["r_first"] - res_base["r_first"])),
            "delta_r_shared": float(abs(res_2x["r_shared"] - res_base["r_shared"])),
            "n_unique_first_blocks_2x": res_2x["n_unique_first_blocks"],
            "n_shared_seqs_2x": res_2x["n_shared_seqs"],
        }
        # Report both base & extended v_hat cleanly.
        res_base["v1_hat_2x"] = res_2x["v1_hat"]
        res_base["v2_hat_2x"] = res_2x["v2_hat"]

    # Compact per-first-block table (for Step 2C augmentation!).
    first_bank_actions = [v["action"] for v in evals_by_block.values()]
    first_q1 = [max(v["j1_vals"]) for v in evals_by_block.values()]
    first_q2 = [max(v["j2_vals"]) for v in evals_by_block.values()]
    return {
        **res_base,
        "convergence_2x": conv,
        "first_bank_actions": first_bank_actions[:64],
        "first_q1": first_q1[:64],
        "first_q2": first_q2[:64],
    }


def run_step2a_regret(
    env_name: str,
    out_dir: Path,
    shard_id: int = 0,
    num_shards: int = 1,
    device: str = "cpu",
    use_sdpa: bool = True,
    n_first: int = 32,
    n_cont: int = 32,
    allow_ungated: bool = False,
    allow_proximity_qualified: bool = False,
    smoke: bool = False,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
) -> dict[str, Any]:
    """Step 2A: Pure-CPU exact grouped-first-block regret with rematched confirmed controls + stratified 2x conv."""
    qual_tier = _check_gate1(
        out_dir, env_name, allow_ungated=allow_ungated,
        allow_proximity_qualified=allow_proximity_qualified, smoke=smoke,
    )
    s1_dir = Path(out_dir) / "step1"
    s2_dir = _step2_dir(out_dir)
    shard_dir = s2_dir / f"regret_shards_{env_name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    code_fp = compute_code_fingerprint(REPO_ROOT)

    labeled = json.loads((s1_dir / f"step1_labeled_{env_name}.json").read_text(encoding="utf-8"))["results"]
    collect = json.loads((s1_dir / f"step1_collect_{env_name}.json").read_text(encoding="utf-8"))["records"]
    prim = [r for r in labeled if r["stratum"] == "primary"]

    # Primary cohort: ALL confirmed d_obs-near reversals (Plan v2.1!).
    near_rev = [
        r for r in prim
        if r.get("is_p5_obs", False) and r.get("confirmed_near_rev_obs", r.get("confirmed_reversal", False))
    ]
    if not near_rev and smoke:
        near_rev = [r for r in prim if r["is_physical_reversal"]][:4]
    near_rev_ids = {int(r["pair_id"]) for r in near_rev}

    # Rematch physically confirmed non-near reversals explicitly (never borrow stale nominal controls or duplicate near_rev!).
    ctrl_cand = [
        r for r in prim
        if int(r["pair_id"]) not in near_rev_ids
        and (not r.get("is_p5_obs", False))
        and r.get("confirmed_phys", r.get("confirmed_reversal", False))
    ]
    match_res = match_controls_and_estimate_excess(
        treated=near_rev,
        controls=ctrl_cand,
        value_key="wm_ranking_failure_strict",
        exact_keys=("layout_regime", "horizon_blocks", "actual_collision_either"),
        cont_keys=("phys_sep", "min_m", "progress_mean"),
        calipers=(0.5, 0.5, 0.5),
        standardize_calipers=True,
        min_matched=(1 if smoke else 10),
        min_goals=(1 if smoke else 5),
        n_boot=200,
        seed=201,
    )
    pair_by_id = {int(r["pair_id"]): r for r in prim}
    partner_of_near: dict[int, int] = {}
    partner_of_ctrl: dict[int, int] = {}
    ctrl_pool: list[dict[str, Any]] = []
    seen_ctrl: set[int] = set()
    for tid, cid in match_res.get("matched_pair_ids", []):
        partner_of_near[int(tid)] = int(cid)
        partner_of_ctrl[int(cid)] = int(tid)
        if int(cid) not in seen_ctrl and int(cid) in pair_by_id:
            seen_ctrl.add(int(cid))
            ctrl_pool.append(pair_by_id[int(cid)])
    if not ctrl_pool and smoke:
        ctrl_pool = [
            r for r in prim
            if int(r["pair_id"]) not in near_rev_ids
            and (not r.get("is_p5_obs", False))
            and not r.get("confirmed_reversal", False)
        ][: max(2, len(near_rev))]

    # Stratify 25% nested 2x convergence check separately across near_rev and ctrl!
    rng_sub = np.random.default_rng(22027 + (1 if env_name == "pusht" else 2))
    selected: list[dict[str, Any]] = []
    for kind, lst in (("near_rev", near_rev), ("ctrl", ctrl_pool)):
        n_c = max(1, int(math.ceil(0.25 * len(lst)))) if lst else 0
        c_set = set(int(i) for i in rng_sub.choice(len(lst), size=n_c, replace=False)) if n_c > 0 else set()
        for idx, p in enumerate(lst):
            pid = int(p["pair_id"])
            partner_id = partner_of_near.get(pid) if kind == "near_rev" else partner_of_ctrl.get(pid)
            selected.append({"kind": kind, "pair": p, "do_conv_2x": (idx in c_set), "matched_partner_id": partner_id})

    my_items = [it for idx, it in enumerate(selected) if idx % int(num_shards) == int(shard_id)]
    use_prefix_replay = _load_prefix_replay_flag(out_dir, env_name)
    ledger = LndiComputeLedger()
    ledger.start_timer(sync_cuda=False)
    out_items: list[dict[str, Any]] = []

    if my_items:
        # Pure CPU physics-only adapter (ZERO GPU VRAM allocated, P1-14!).
        adapter = LndiDinoWMAdapter(env_name=env_name, device="cpu", load_wm=False)
        ledger.record_init_time(adapter.init_wall_clock_sec)
        for it in my_items:
            p = it["pair"]
            pid = int(p["pair_id"])
            res = _eval_nested_first_block_menu(
                adapter, collect[int(p["idx1"])], collect[int(p["idx2"])], p,
                base_first=n_first, base_cont=n_cont, extend_to_2x=bool(it["do_conv_2x"]),
                use_prefix_replay=use_prefix_replay, seed=pid * 19 + 3, ledger=ledger,
            )
            out_items.append({
                "kind": it["kind"],
                "pair_id": pid,
                "matched_partner_id": it["matched_partner_id"],
                "work_id": str(p.get("work_id", f"p{pid}")),
                "goal_id": int(p["goal_id"]),
                "idx1": int(p["idx1"]),
                "idx2": int(p["idx2"]),
                "horizon_blocks": int(p.get("horizon_blocks", adapter.block_horizon)),
                "persistent_lndi": bool(p.get("persistent_lndi_obs", p.get("persistent_lndi", False))),
                "do_conv_2x": bool(it["do_conv_2x"]),
                "regret": res,
            })

    ledger.stop_timer(sync_cuda=False)
    stem = f"shard_{shard_id:03d}"
    payload = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "qualification_tier": qual_tier,
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "step2a_match_support_ok": bool(match_res["common_support_ok"]),
        "step2a_n_matched_controls": int(match_res["n_matched"]),
        "items": out_items,
        "ledger": ledger.to_dict(),
    }
    atomic_publish_bundle(
        marker_path=shard_dir / f".{stem}.done.json",
        file_writers=[(shard_dir / f"{stem}.json", lambda p: atomic_write_json(p, payload, indent=None))],
        manifest_meta={"env_name": env_name, "experiment_fingerprint": code_fp, "shard_id": shard_id, "num_shards": num_shards, "n_items": len(out_items)},
    )
    return {k: v for k, v in payload.items() if k != "items"}


def run_step2b_fork(
    env_name: str,
    out_dir: Path,
    shard_id: int = 0,
    num_shards: int = 1,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    n_goals_int: int = 200,
    n_eps: int = 8,
    n_blocks: int = 10,
    diag_blocks: tuple[int, ...] = (4, 5, 6, 7),
    horizon_blocks: int = 3,
    override_candidates: int = 32,
    allow_ungated: bool = False,
    allow_proximity_qualified: bool = False,
    smoke: bool = False,
    require_cuda: bool = False,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
) -> dict[str, Any]:
    """Step 2B: ISOLATED baseline episodes + verified prefix replay + d_obs exposure + CRN + matched Arm 4."""
    qual_tier = _check_gate1(
        out_dir, env_name, allow_ungated=allow_ungated,
        allow_proximity_qualified=allow_proximity_qualified, smoke=smoke,
    )
    s1_dir = Path(out_dir) / "step1"
    s2_dir = _step2_dir(out_dir)
    shard_dir = s2_dir / f"fork_shards_{env_name}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    code_fp = compute_code_fingerprint(REPO_ROOT)

    calib = json.loads((s1_dir / f"step1_calib_{env_name}.json").read_text(encoding="utf-8"))
    tau_p5_obs = float(calib["d_obs_p5"])
    goal_seeds = allocate_goal_seeds("B_int", n_goals_int, env_name=env_name)
    my_goals = [gs for idx, gs in enumerate(goal_seeds) if idx % int(num_shards) == int(shard_id)]

    ledger = LndiComputeLedger()
    ledger.start_timer()
    fork_records: list[dict[str, Any]] = []
    n_screened_eps = 0
    n_unmatched_arm4 = 0

    if my_goals:
        adapter = LndiDinoWMAdapter(
            env_name=env_name, device=device, use_sdpa=use_sdpa,
            vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
            load_wm=True, require_cuda=require_cuda,
        )
        ledger.record_init_time(adapter.init_wall_clock_sec)
        pl_std = build_standard_planners(adapter, horizon_blocks=horizon_blocks, smoke=smoke)
        cem1x, cem4x = pl_std["cem_1x"], pl_std["cem_4x"]

        def _crn_seed(gs: int, ei: int, t: int) -> int:
            return int(gs * 10007 + ei * 131 + t * 17)

        def _finish_arm(init_snap, prefix_acts, expected_full_state, first_block_override, goal_state, zg, planner, gs, ei):
            sess = ContinuousEpisodeSession(adapter, init_snap, ledger=ledger)
            for b_i in range(len(prefix_acts)):
                sess.step_block(prefix_acts[b_i])
            # STRICT INVARIANT (P0-01): replayed fork state MUST match recorded baseline full state!
            rep_diff = float(np.max(np.abs(sess.full_state_history[-1] - expected_full_state)))
            if rep_diff > 1e-4:
                raise RuntimeError(f"Fork replay state mismatch at g={gs}, e={ei}: diff={rep_diff:.6e}")
            t_start = len(prefix_acts)
            for t in range(t_start, n_blocks):
                if t == t_start and first_block_override is not None:
                    sess.step_block(first_block_override)
                else:
                    h_obs, h_acts = sess.get_wm_history()
                    zh = adapter.encode_obs_batch([h_obs], ledger=ledger)
                    act_seq, _, _, _ = planner.plan(
                        zh, h_acts if adapter.num_hist > 1 else None, zg,
                        seed=_crn_seed(gs, ei, t), ledger=ledger,
                    )
                    sess.step_block(act_seq[0])
            fst = sess.state_history[-1]
            return {
                "success": bool(adapter.compute_benchmark_success(fst, goal_state)),
                "utility": float(adapter.compute_primary_utility(fst, goal_state)),
                "iou": float(adapter.compute_secondary_iou(fst, goal_state)),
            }

        def _sim_best_first_block(init_snap, prefix_acts, goal_state, seed_val):
            rng = np.random.default_rng(int(seed_val))
            cands = rng.uniform(adapter.action_low, adapter.action_high, size=(override_candidates, horizon_blocks, adapter.action_dim)).astype(np.float32)
            best_u = -1e9
            best_b0 = cands[0, 0]
            for ci in range(cands.shape[0]):
                res = adapter.rollout_blocks_fast(
                    init_snap=init_snap, block_actions=cands[ci], prefix_actions=prefix_acts,
                    use_prefix_replay=True, render_mode="none", ledger=ledger,
                )
                u = adapter.compute_primary_utility(res["final_state"], goal_state)
                if u > best_u:
                    best_u = u
                    best_b0 = cands[ci, 0].copy()
            return best_b0

        for gs in my_goals:
            grp = adapter.sample_shared_goal_group(gs, n_episodes=n_eps, layout_regime="in_dist", ledger=ledger)
            zg = adapter.encode_obs_batch([[grp["goal_obs"]]], ledger=ledger)
            goal_state = grp["goal_state"]

            # 1. Run EVERY baseline episode COMPLETELY INDEPENDENTLY (ZERO simulator interleaving, P0-01!).
            ep_baselines: list[dict[str, Any]] = []
            opps_by_t: dict[int, list[dict[str, Any]]] = {t: [] for t in diag_blocks}

            for ei, init_s in enumerate(grp["start_snaps"]):
                sess = ContinuousEpisodeSession(adapter, init_s, ledger=ledger)
                n_screened_eps += 1
                for t in range(n_blocks):
                    h_obs, h_acts = sess.get_wm_history()
                    zh = adapter.encode_obs_batch([h_obs], ledger=ledger)
                    if t in diag_blocks:
                        ha_emb = adapter.encode_hist_actions(h_acts if adapter.num_hist > 1 else None, batch_size=1)
                        opps_by_t[t].append({
                            "key": (int(gs), int(ei), int(t)),
                            "ep_idx": int(ei),
                            "block_t": int(t),
                            "init_snap": init_s,
                            "prefix_actions": sess.prefix_actions_array().copy(),
                            "full_state": sess.full_state_history[-1].copy(),
                            "actual_collision": bool(any(c > 0 for c in sess.contact_history[-adapter.num_hist :])),
                            "progress": float(adapter.compute_primary_utility(sess.state_history[-1], goal_state)),
                            "zv": zh["visual"].squeeze(0).cpu().numpy(),
                            "zp": zh["proprio"].squeeze(0).cpu().numpy(),
                            "ha_emb": ha_emb.squeeze(0).cpu().numpy(),
                        })
                    act_seq, _, _, _ = cem1x.plan(
                        zh, h_acts if adapter.num_hist > 1 else None, zg,
                        seed=_crn_seed(gs, ei, t), ledger=ledger,
                    )
                    sess.step_block(act_seq[0])
                fst = sess.state_history[-1]
                ep_baselines.append({
                    "success": bool(adapter.compute_benchmark_success(fst, goal_state)),
                    "utility": float(adapter.compute_primary_utility(fst, goal_state)),
                    "iou": float(adapter.compute_secondary_iou(fst, goal_state)),
                })

            # 2. Screen d_obs proximity exposure prospectively (Plan v2.1: exact parity with compute_proximity_metrics!).
            exposed_first: dict[int, dict[str, Any]] = {}
            exposed_any_at_t: dict[int, set[int]] = {t: set() for t in diag_blocks}
            for t in diag_blocks:
                opps = opps_by_t[t]
                for a in range(len(opps)):
                    for b in range(a + 1, len(opps)):
                        oa, ob = opps[a], opps[b]
                        dv = (oa["zv"] - ob["zv"]).reshape(-1).astype(np.float64)
                        dp = (oa["zp"] - ob["zp"]).reshape(-1).astype(np.float64)
                        rv = math.sqrt(max(0.0, float(np.mean(dv * dv))))
                        rp = math.sqrt(max(0.0, float(np.mean(dp * dp))))
                        d_obs = math.sqrt(rv * rv + adapter.retrieval_alpha_proprio * rp * rp)
                        if d_obs <= tau_p5_obs:
                            exposed_any_at_t[t].add(oa["ep_idx"])
                            exposed_any_at_t[t].add(ob["ep_idx"])
                            exposed_first.setdefault(oa["ep_idx"], oa)
                            exposed_first.setdefault(ob["ep_idx"], ob)

            # 3. Fork 4 arms from immutable (goal_id, ep_idx, block_t) records with CRN post-fork MPC!
            for ei in sorted(exposed_first.keys()):
                rec = exposed_first[ei]
                t_star = int(rec["block_t"])
                arm1 = ep_baselines[ei]
                arm2 = _finish_arm(rec["init_snap"], rec["prefix_actions"], rec["full_state"], None, goal_state, zg, cem4x, gs, ei)
                b0_ovr = _sim_best_first_block(rec["init_snap"], rec["prefix_actions"], goal_state, gs * 1009 + ei * 37 + t_star)
                arm3 = _finish_arm(rec["init_snap"], rec["prefix_actions"], rec["full_state"], b0_ovr, goal_state, zg, cem1x, gs, ei)

                # Matched non-LNDI control at exact same (goal_id, block_t, actual_collision) + nearest progress!
                cands_ctrl = [
                    o for o in opps_by_t[t_star]
                    if o["ep_idx"] not in exposed_any_at_t[t_star]
                    and o["actual_collision"] == rec["actual_collision"]
                    and abs(o["progress"] - rec["progress"]) <= 0.30
                ]
                arm4 = None
                if cands_ctrl:
                    cands_ctrl.sort(key=lambda o: abs(o["progress"] - rec["progress"]))
                    crec = cands_ctrl[0]
                    cei = int(crec["ep_idx"])
                    b0_ctrl = _sim_best_first_block(crec["init_snap"], crec["prefix_actions"], goal_state, gs * 1009 + cei * 37 + t_star + 500)
                    ctrl_ovr = _finish_arm(crec["init_snap"], crec["prefix_actions"], crec["full_state"], b0_ctrl, goal_state, zg, cem1x, gs, cei)
                    arm4 = {
                        "partner_ep_idx": cei,
                        "block_t": t_star,
                        "baseline": ep_baselines[cei],
                        "override": ctrl_ovr,
                    }
                else:
                    n_unmatched_arm4 += 1

                fork_records.append({
                    "fork_id": f"{env_name}_g{gs}_e{ei}_t{t_star}",
                    "goal_id": int(gs),
                    "ep_idx": int(ei),
                    "fork_block_t": t_star,
                    "exposure_type": "proximity_exposure_d_obs_p5",
                    "arm1_cem1x": arm1,
                    "arm2_cem4x": arm2,
                    "arm3_sim_override": arm3,
                    "arm4_non_lndi_ctrl": arm4,
                })
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    stem = f"shard_{shard_id:03d}"
    payload = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "qualification_tier": qual_tier,
        "exposure_type": "proximity_exposure_d_obs_p5",
        "goal_seeds_used": sorted(int(g) for g in my_goals),
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "n_screened_episodes": int(n_screened_eps),
        "n_forked_episodes": len(fork_records),
        "n_unmatched_arm4": int(n_unmatched_arm4),
        "forks": fork_records,
        "ledger": ledger.to_dict(),
    }
    atomic_publish_bundle(
        marker_path=shard_dir / f".{stem}.done.json",
        file_writers=[(shard_dir / f"{stem}.json", lambda p: atomic_write_json(p, payload, indent=None))],
        manifest_meta={"env_name": env_name, "experiment_fingerprint": code_fp, "shard_id": shard_id, "num_shards": num_shards, "n_forks": len(fork_records)},
    )
    return {k: v for k, v in payload.items() if k != "forks"}


def _goal_balanced_select(items: list[dict[str, Any]], max_items: int, seed: int = 22091) -> list[dict[str, Any]]:
    """Seeded goal-balanced round-robin selection so Step 2C never truncates in shard order."""
    if len(items) <= int(max_items):
        return list(items)
    rng = np.random.default_rng(int(seed))
    by_goal: dict[int, list[dict[str, Any]]] = {}
    for it in items:
        by_goal.setdefault(int(it["goal_id"]), []).append(it)
    g_keys = sorted(by_goal.keys())
    rng.shuffle(g_keys)
    for g in g_keys:
        rng.shuffle(by_goal[g])
    picked: list[dict[str, Any]] = []
    pos = 0
    while len(picked) < int(max_items):
        added = False
        for g in g_keys:
            lst = by_goal[g]
            if pos < len(lst):
                picked.append(lst[pos])
                added = True
                if len(picked) >= int(max_items):
                    break
        if not added:
            break
        pos += 1
    return picked


def run_step2c_planners(
    env_name: str,
    out_dir: Path,
    shard_id: int = 0,
    num_shards: int = 1,
    device: str = "cuda:0",
    use_sdpa: bool = True,
    n_seeds: int = 5,
    max_pairs: int = 40,
    n_cont_eval: int = 16,
    allow_ungated: bool = False,
    allow_proximity_qualified: bool = False,
    smoke: bool = False,
    require_cuda: bool = False,
    vit_batch_size: int = 128,
    pred_batch_size: int = 256,
) -> dict[str, Any]:
    """Step 2C: TRUE closed-loop first-block realized regret over symmetric common bank + 2*eta bridge."""
    qual_tier = _check_gate1(
        out_dir, env_name, allow_ungated=allow_ungated,
        allow_proximity_qualified=allow_proximity_qualified, smoke=smoke,
    )
    s1_dir = Path(out_dir) / "step1"
    s2_dir = _step2_dir(out_dir)
    reg_dir = s2_dir / f"regret_shards_{env_name}"
    out_dir_2c = s2_dir / f"planners_shards_{env_name}"
    out_dir_2c.mkdir(parents=True, exist_ok=True)
    code_fp = compute_code_fingerprint(REPO_ROOT)

    reg_items, _, _ = _load_committed_shards(reg_dir, "items", smoke, code_fp, id_key="pair_id")

    collect_stem = f"step1_collect_{env_name}"
    records = json.loads((s1_dir / f"{collect_stem}.json").read_text(encoding="utf-8"))["records"]
    zv_all = np.load(s1_dir / f"{collect_stem}_zv.npy", mmap_mode="r")
    zp_all = np.load(s1_dir / f"{collect_stem}_zp.npy", mmap_mode="r")

    def _effective_rf(it: dict[str, Any]) -> float:
        conv = it["regret"].get("convergence_2x")
        if conv and conv.get("r_first_2x") is not None:
            return float(conv["r_first_2x"])
        return float(it["regret"]["r_first"])

    severe = [it for it in reg_items if it["kind"] == "near_rev" and _effective_rf(it) >= 0.08]
    if not severe and smoke:
        severe = sorted(reg_items, key=lambda it: -_effective_rf(it))
    severe = _goal_balanced_select(severe, max_items=int(max_pairs), seed=22091 + (1 if env_name == "pusht" else 2))
    my_items = [it for idx, it in enumerate(severe) if idx % int(num_shards) == int(shard_id)]
    use_prefix_replay = _load_prefix_replay_flag(out_dir, env_name)

    ledger = LndiComputeLedger()
    ledger.start_timer()
    results: list[dict[str, Any]] = []

    if my_items:
        adapter = LndiDinoWMAdapter(
            env_name=env_name, device=device, use_sdpa=use_sdpa,
            vit_batch_size=vit_batch_size, pred_batch_size=pred_batch_size,
            load_wm=True, require_cuda=require_cuda,
        )
        ledger.record_init_time(adapter.init_wall_clock_sec)
        planners = build_standard_planners(adapter, smoke=smoke)
        goal_z_cache: dict[int, dict[str, torch.Tensor]] = {}

        for it in my_items:
            pid = int(it["pair_id"])
            hb = int(it.get("horizon_blocks", adapter.block_horizon))
            rem_h = max(1, hb - 1)
            r1 = records[int(it["idx1"])]
            r2 = records[int(it["idx2"])]
            goal_state = np.asarray(r1["goal_state"], dtype=np.float32)
            gid = int(r1["goal_id"])
            if gid not in goal_z_cache:
                lsnap = deserialize_snap(r1["init_snap"]) if env_name == "wall" else None
                g_obs = adapter.render_goal_obs(goal_state, layout_snap=lsnap, ledger=ledger)
                goal_z_cache[gid] = adapter.encode_obs_batch([[g_obs]], ledger=ledger)
            zg = goal_z_cache[gid]

            v1_ref = float(it["regret"].get("v1_hat_2x", it["regret"]["v1_hat"]))
            v2_ref = float(it["regret"].get("v2_hat_2x", it["regret"]["v2_hat"]))
            rng_c = np.random.default_rng(pid * 97 + 13)
            cont_bank = rng_c.uniform(adapter.action_low, adapter.action_high, size=(n_cont_eval, rem_h, adapter.action_dim)).astype(np.float32)

            # 1. Run ALL planners on both sides to gather ALL candidate plans & first blocks first.
            chosen: dict[tuple[str, int, int], dict[str, Any]] = {}
            all_bank_plans: list[np.ndarray] = []
            unique_first_blocks: dict[tuple[float, ...], np.ndarray] = {}
            incomplete_adam = 0

            for side_idx, rec in ((1, r1), (2, r2)):
                zh = {
                    "visual": torch.from_numpy(np.asarray(zv_all[int(rec["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
                    "proprio": torch.from_numpy(np.asarray(zp_all[int(rec["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
                }
                ha = np.asarray(rec["hist_actions"], dtype=np.float32) if adapter.num_hist > 1 else None
                for pname, pl in planners.items():
                    for sd in range(int(n_seeds)):
                        pseed = pid * 1009 + sd * 13
                        if pname == "diff_adam":
                            plan_act, wm_sc, info = pl.plan(zh, ha, zg, seed=pseed, ledger=ledger)
                            if not info.get("completed_all_steps", True):
                                incomplete_adam += 1
                        else:
                            plan_act, wm_sc, _, _ = pl.plan(zh, ha, zg, seed=pseed, ledger=ledger)
                        plan_np = np.asarray(plan_act, dtype=np.float32).reshape(hb, adapter.action_dim)
                        fb_key = _block_key(plan_np[0])
                        unique_first_blocks.setdefault(fb_key, plan_np[0].copy())
                        chosen[(pname, side_idx, sd)] = {
                            "side": side_idx, "seed": sd, "wm_score": float(wm_sc),
                            "plan_act": plan_np, "fb_key": fb_key,
                        }
                        all_bank_plans.append(plan_np)

            # 2. Evaluate deduplicated COMMON full-plan + (first_block x cont_bank) library symmetrically on BOTH sides!
            init1, st1, pfx1 = deserialize_snap(r1["init_snap"]), deserialize_snap(r1["state_snap"]), np.asarray(r1["prefix_actions"], dtype=np.float32)
            init2, st2, pfx2 = deserialize_snap(r2["init_snap"]), deserialize_snap(r2["state_snap"]), np.asarray(r2["prefix_actions"], dtype=np.float32)

            plan_cache: dict[tuple[float, ...], tuple[float, float]] = {}
            q_by_fb_s1: dict[tuple[float, ...], float] = {k: -1e9 for k in unique_first_blocks}
            q_by_fb_s2: dict[tuple[float, ...], float] = {k: -1e9 for k in unique_first_blocks}

            def _eval_both(seq: np.ndarray) -> tuple[float, float]:
                sk = _block_key(seq)
                if sk in plan_cache:
                    return plan_cache[sk]
                o1 = adapter.rollout_blocks_fast(init1, seq, prefix_actions=pfx1, use_prefix_replay=use_prefix_replay, state_snap=st1, render_mode="none", ledger=ledger)
                o2 = adapter.rollout_blocks_fast(init2, seq, prefix_actions=pfx2, use_prefix_replay=use_prefix_replay, state_snap=st2, render_mode="none", ledger=ledger)
                val = (
                    float(adapter.compute_primary_utility(o1["final_state"], goal_state)),
                    float(adapter.compute_primary_utility(o2["final_state"], goal_state)),
                )
                plan_cache[sk] = val
                return val

            # Full chosen plans on both sides.
            for pseq in all_bank_plans:
                j1, j2 = _eval_both(pseq)
                fk = _block_key(pseq[0])
                q_by_fb_s1[fk] = max(q_by_fb_s1[fk], j1)
                q_by_fb_s2[fk] = max(q_by_fb_s2[fk], j2)
                v1_ref = max(v1_ref, j1)
                v2_ref = max(v2_ref, j2)

            # Shared continuation bank paired with EVERY unique planner first block on BOTH sides.
            for fk, fb_arr in unique_first_blocks.items():
                fb_2d = fb_arr.reshape(1, adapter.action_dim)
                for ci in range(cont_bank.shape[0]):
                    seq = np.concatenate([fb_2d, cont_bank[ci]], axis=0)
                    j1, j2 = _eval_both(seq)
                    q_by_fb_s1[fk] = max(q_by_fb_s1[fk], j1)
                    q_by_fb_s2[fk] = max(q_by_fb_s2[fk], j2)
                    v1_ref = max(v1_ref, j1)
                    v2_ref = max(v2_ref, j2)

            # Evaluate 2*eta bridge across unique planner-discovered plans!
            bridge_res = None
            if len(all_bank_plans) >= 2:
                bank_arr = np.stack(all_bank_plans, axis=0)
                z1_t = {"visual": torch.from_numpy(np.asarray(zv_all[int(r1["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
                        "proprio": torch.from_numpy(np.asarray(zp_all[int(r1["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device)}
                z2_t = {"visual": torch.from_numpy(np.asarray(zv_all[int(r2["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device),
                        "proprio": torch.from_numpy(np.asarray(zp_all[int(r2["global_idx"])], dtype=np.float32)).unsqueeze(0).to(adapter.device)}
                s1_b, _ = adapter.predict_final_return_batch(z1_t, zg, bank_arr, hist_actions=(np.asarray(r1["hist_actions"], dtype=np.float32) if adapter.num_hist > 1 else None), ledger=ledger)
                s2_b, _ = adapter.predict_final_return_batch(z2_t, zg, bank_arr, hist_actions=(np.asarray(r2["hist_actions"], dtype=np.float32) if adapter.num_hist > 1 else None), ledger=ledger)
                bridge_res = evaluate_2eta_bridge(s1_b, s2_b)

            by_planner: dict[str, list[dict[str, Any]]] = {k: [] for k in planners}
            for (pname, side_idx, sd), rec_p in chosen.items():
                j1_ol, j2_ol = plan_cache[_block_key(rec_p["plan_act"])]
                j_ol = j1_ol if side_idx == 1 else j2_ol
                q_fb = q_by_fb_s1[rec_p["fb_key"]] if side_idx == 1 else q_by_fb_s2[rec_p["fb_key"]]
                v_use = v1_ref if side_idx == 1 else v2_ref
                reg_fb = float(v_use - q_fb)
                if reg_fb < -1e-9:
                    raise AssertionError(f"Negative realized regret after symmetric menu augmentation: {reg_fb}")
                by_planner[pname].append({
                    "side": side_idx,
                    "seed": sd,
                    "wm_score": rec_p["wm_score"],
                    "open_loop_utility": j_ol,
                    "q_first_block": q_fb,
                    "realized_regret": reg_fb,
                })

            results.append({
                "pair_id": pid,
                "goal_id": gid,
                "r_first": float(it["regret"]["r_first"]),
                "r_shared": float(it["regret"]["r_shared"]),
                "v1_augmented": float(v1_ref),
                "v2_augmented": float(v2_ref),
                "n_unique_first_blocks_common": int(len(unique_first_blocks)),
                "incomplete_adam_runs": int(incomplete_adam),
                "bridge_2eta": bridge_res,
                "planners": by_planner,
            })
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ledger.stop_timer()
    stem = f"shard_{shard_id:03d}"
    payload = {
        "env_name": env_name,
        "experiment_fingerprint": code_fp,
        "qualification_tier": qual_tier,
        "shard_id": int(shard_id),
        "num_shards": int(num_shards),
        "results": results,
        "ledger": ledger.to_dict(),
    }
    atomic_publish_bundle(
        marker_path=out_dir_2c / f".{stem}.done.json",
        file_writers=[(out_dir_2c / f"{stem}.json", lambda p: atomic_write_json(p, payload, indent=None))],
        manifest_meta={"env_name": env_name, "experiment_fingerprint": code_fp, "shard_id": shard_id, "num_shards": num_shards, "n_results": len(results)},
    )
    return {k: v for k, v in payload.items() if k != "results"}


def _load_committed_shards(
    shard_dir: Path,
    list_key: str,
    smoke: bool,
    code_fp: str,
    id_key: str | None = None,
) -> tuple[list[dict[str, Any]], int, LndiComputeLedger]:
    markers = sorted(shard_dir.glob(".shard_*.done.json"))
    if not markers:
        return [], 0, LndiComputeLedger()
    out: list[dict[str, Any]] = []
    ledger = LndiComputeLedger()
    expected_ns: int | None = None
    seen_sids: set[int] = set()
    seen_ids: set[Any] = set()
    for mk in markers:
        stem = mk.name[1:].replace(".done.json", "")
        ok, reason, meta = verify_bundle_marker(mk, expected_fingerprint=(None if smoke else code_fp), required_files=[f"{stem}.json"])
        if not ok:
            raise RuntimeError(f"Invalid shard {mk}: {reason}")
        if meta.get("num_shards") is not None:
            ns = int(meta["num_shards"])
            if expected_ns is None:
                expected_ns = ns
            elif expected_ns != ns:
                raise RuntimeError(f"Inconsistent num_shards in {shard_dir}: {expected_ns} vs {ns}")
        if meta.get("shard_id") is not None:
            seen_sids.add(int(meta["shard_id"]))
        d = json.loads((shard_dir / f"{stem}.json").read_text(encoding="utf-8"))
        for item in d.get(list_key, []):
            if id_key is not None and id_key in item:
                iv = item[id_key]
                if iv in seen_ids:
                    raise RuntimeError(f"Duplicate {id_key}={iv!r} in {shard_dir}")
                seen_ids.add(iv)
            out.append(item)
        if "ledger" in d:
            ledger.merge(LndiComputeLedger.from_dict(d["ledger"]), parallel=True)
    if expected_ns is not None and len(seen_sids) != expected_ns:
        raise RuntimeError(f"Missing shards in {shard_dir}: got {sorted(seen_sids)}, expected {expected_ns}")
    return out, len(markers), ledger


def run_step2_aggregate(envs: list[str], out_dir: Path, n_boot: int = 2000, smoke: bool = False) -> dict[str, Any]:
    clean_envs = validate_env_list(envs)
    s2_dir = _step2_dir(out_dir)
    s1_rep_p = Path(out_dir) / "step1" / "step1_report.json"
    s1_rep = json.loads(s1_rep_p.read_text(encoding="utf-8")) if s1_rep_p.exists() else {}
    code_fp = compute_code_fingerprint(REPO_ROOT)
    env_summaries: dict[str, Any] = {}

    for e in clean_envs:
        qual_tier = s1_rep.get("envs", {}).get(e, {}).get("qualification_tier", "UNKNOWN")
        reg_items, _, l_2a = _load_committed_shards(s2_dir / f"regret_shards_{e}", "items", smoke, code_fp, id_key="pair_id")
        near_items = [it for it in reg_items if it["kind"] == "near_rev"]
        ctrl_items = [it for it in reg_items if it["kind"] == "ctrl"]
        ctrl_by_id = {int(it["pair_id"]): it for it in ctrl_items if "pair_id" in it}

        r_first_vals = [float(it["regret"]["r_first"]) for it in near_items]
        r_shared_vals = [float(it["regret"]["r_shared"]) for it in near_items]
        inv_ok = bool(reg_items) and all(
            0.0 <= float(it["regret"]["r_first"]) <= float(it["regret"]["r_shared"]) + 1e-9
            for it in reg_items
        )
        conv_rf = [float(it["regret"]["convergence_2x"]["delta_r_first"]) for it in near_items if it["regret"].get("convergence_2x")]
        conv_rs = [float(it["regret"]["convergence_2x"]["delta_r_shared"]) for it in near_items if it["regret"].get("convergence_2x")]
        med_conv_rf = float(np.median(conv_rf)) if conv_rf else None
        med_conv_rs = float(np.median(conv_rs)) if conv_rs else None
        conv_pass = bool(med_conv_rf is not None and med_conv_rf < 0.02 and med_conv_rs is not None and med_conv_rs < 0.02)

        # Matched near_rev minus ctrl regret contrast (Plan v2.1).
        grp_reg_diff: dict[int, list[float]] = {}
        n_matched_reg = 0
        for it in near_items:
            cid = it.get("matched_partner_id")
            if cid is not None and int(cid) in ctrl_by_id:
                c_it = ctrl_by_id[int(cid)]
                grp_reg_diff.setdefault(int(it["goal_id"]), []).append(
                    float(it["regret"]["r_first"]) - float(c_it["regret"]["r_first"])
                )
                n_matched_reg += 1
        matched_reg_ci = paired_clustered_diff_ci(grp_reg_diff, n_boot=n_boot, seed=10, equal_goal_weight=False)
        s2a_ctrl_ok = bool(n_matched_reg >= (1 if smoke else 10) and matched_reg_ci["n_groups"] >= (1 if smoke else 5))

        fork_dir = s2_dir / f"fork_shards_{e}"
        forks, _, l_2b = _load_committed_shards(fork_dir, "forks", smoke, code_fp, id_key="fork_id")
        fork_goals_used: set[int] = set()
        for mk in sorted(fork_dir.glob(".shard_*.done.json")):
            stem = mk.name[1:].replace(".done.json", "")
            d_fk = json.loads((fork_dir / f"{stem}.json").read_text(encoding="utf-8"))
            fork_goals_used.update(int(g) for g in d_fk.get("goal_seeds_used", []))
        for fk in forks:
            fork_goals_used.add(int(fk["goal_id"]))

        grp_du: dict[int, list[float]] = {}
        grp_ds: dict[int, list[float]] = {}
        grp_a2_ds: dict[int, list[float]] = {}
        grp_a4_ds: dict[int, list[float]] = {}
        grp_spec_ds: dict[int, list[float]] = {}
        arm4_partners: set[tuple[int, int]] = set()
        b_only = a_only = rescue_cnt = harm_cnt = 0
        for fk in forks:
            gid = int(fk["goal_id"])
            s1 = int(fk["arm1_cem1x"]["success"])
            s3 = int(fk["arm3_sim_override"]["success"])
            du = float(fk["arm3_sim_override"]["utility"] - fk["arm1_cem1x"]["utility"])
            grp_du.setdefault(gid, []).append(du)
            grp_ds.setdefault(gid, []).append(float(s3 - s1))
            if fk.get("arm2_cem4x"):
                s2 = int(fk["arm2_cem4x"]["success"])
                grp_a2_ds.setdefault(gid, []).append(float(s2 - s1))
            if s3 == 1 and s1 == 0:
                b_only += 1
                rescue_cnt += 1
            elif s1 == 1 and s3 == 0:
                a_only += 1
                harm_cnt += 1
            if fk.get("arm4_non_lndi_ctrl"):
                a4 = fk["arm4_non_lndi_ctrl"]
                a4_ds = float(int(a4["override"]["success"]) - int(a4["baseline"]["success"]))
                grp_a4_ds.setdefault(gid, []).append(a4_ds)
                grp_spec_ds.setdefault(gid, []).append(float(s3 - s1) - a4_ds)
                arm4_partners.add((gid, int(a4["partner_ep_idx"])))

        delta_u_ci = paired_clustered_diff_ci(grp_du, n_boot=n_boot, seed=11, equal_goal_weight=False)
        delta_s_ci = paired_clustered_diff_ci(grp_ds, n_boot=n_boot, seed=12, equal_goal_weight=False)
        arm2_ds_ci = paired_clustered_diff_ci(grp_a2_ds, n_boot=n_boot, seed=15, equal_goal_weight=False)
        arm4_ds_ci = paired_clustered_diff_ci(grp_a4_ds, n_boot=n_boot, seed=13, equal_goal_weight=False)
        spec_ds_ci = paired_clustered_diff_ci(grp_spec_ds, n_boot=n_boot, seed=16, equal_goal_weight=False)
        sf_s = goal_clustered_sign_flip_test(grp_ds, n_perm=min(4000, max(500, n_boot * 2)), seed=14, equal_goal_weight=False)
        sf_spec = goal_clustered_sign_flip_test(grp_spec_ds, n_perm=min(4000, max(500, n_boot * 2)), seed=17, equal_goal_weight=False)
        mcn_s = mcnemar_exact_test(b_only, a_only)
        n_a4_matched = sum(len(v) for v in grp_a4_ds.values())
        arm4_cov = float(n_a4_matched / len(forks)) if forks else 0.0
        power_ok = bool(len(forks) >= 235)
        arm4_support_ok = bool(n_a4_matched >= (1 if smoke else 20) and arm4_cov >= (0.10 if smoke else 0.50) and spec_ds_ci["n_groups"] >= (1 if smoke else 10))

        p_res, _, l_2c = _load_committed_shards(s2_dir / f"planners_shards_{e}", "results", smoke, code_fp, id_key="pair_id")
        pnames = ["cem_1x", "cem_4x", "cmaes_wm", "diff_adam"]
        planner_means = {}
        abs_red = {}
        ratio_red = {}
        total_incomplete_adam = sum(int(pr.get("incomplete_adam_runs", 0)) for pr in p_res)

        for pn in pnames:
            g_map: dict[int, list[float]] = {}
            for pr in p_res:
                vals = [x["realized_regret"] for x in pr["planners"].get(pn, [])]
                if vals:
                    g_map.setdefault(int(pr["goal_id"]), []).append(float(np.mean(vals)))
            planner_means[pn] = goal_clustered_bootstrap_ci(g_map, stat_fn=np.mean, n_boot=n_boot, seed=41)
            if pn != "cem_1x":
                g_num: dict[int, list[float]] = {}
                g_den: dict[int, list[float]] = {}
                g_abs: dict[int, list[float]] = {}
                for pr in p_res:
                    bv = [x["realized_regret"] for x in pr["planners"].get("cem_1x", [])]
                    av = [x["realized_regret"] for x in pr["planners"].get(pn, [])]
                    if bv and av:
                        mb, ma = float(np.mean(bv)), float(np.mean(av))
                        gid_p = int(pr["goal_id"])
                        g_den.setdefault(gid_p, []).append(mb)
                        g_num.setdefault(gid_p, []).append(ma)
                        g_abs.setdefault(gid_p, []).append(mb - ma)
                abs_red[pn] = paired_clustered_diff_ci(g_abs, n_boot=n_boot, seed=50, equal_goal_weight=False)
                ratio_red[pn] = ratio_of_aggregates_bootstrap_ci(g_num, g_den, n_boot=n_boot, seed=51)

        bridge_violations = sum(1 for pr in p_res if pr.get("bridge_2eta") and pr["bridge_2eta"].get("violation", False))
        # FAIL-CLOSED stronger-search check using unbiased ratio-of-aggregates CI + zero incomplete Adam!
        min_p_goals = 1 if smoke else 10
        stronger_ok = bool(p_res) and total_incomplete_adam == 0 and all(
            (ratio_red[pn]["ci_valid"] and ratio_red[pn]["n_groups"] >= min_p_goals and ratio_red[pn]["ci_high"] is not None and ratio_red[pn]["ci_high"] < 0.20)
            for pn in ("cem_4x", "cmaes_wm", "diff_adam")
        )
        med_rf = float(np.median(r_first_vals)) if r_first_vals else None
        med_rs = float(np.median(r_shared_vals)) if r_shared_vals else None
        rf_ok = bool(med_rf is not None and med_rf >= 0.08)
        int_ok = bool(delta_s_ci["ci_valid"] and delta_s_ci["ci_low"] is not None and delta_s_ci["ci_low"] > 0.0)
        specificity_ok = bool(arm4_support_ok and spec_ds_ci["ci_valid"] and spec_ds_ci["ci_low"] is not None and spec_ds_ci["ci_low"] > 0.0)
        goal_support_ok = bool(delta_s_ci["n_groups"] >= (1 if smoke else 10))
        env_pass = bool(inv_ok and conv_pass and rf_ok and power_ok and goal_support_ok and int_ok and specificity_ok and stronger_ok and bridge_violations == 0)

        if smoke:
            env_verdict = "SMOKE_NON_SCIENTIFIC"
        elif (not inv_ok) or bridge_violations > 0:
            env_verdict = "INCONCLUSIVE"
        elif not conv_pass:
            env_verdict = "CONVERGENCE_FAIL"
        elif not power_ok or not goal_support_ok:
            env_verdict = "UNDERPOWERED"
        elif env_pass:
            env_verdict = "PASS"
        elif rf_ok and int_ok and stronger_ok and not arm4_support_ok:
            env_verdict = "INSUFFICIENT_CONTROL_SUPPORT"
        else:
            env_verdict = "PIVOT"

        env_summaries[e] = {
            "qualification_tier": qual_tier,
            "n_near_rev_pairs": len(near_items),
            "n_regret_pairs_total": len(reg_items),
            "n_matched_regret_pairs": n_matched_reg,
            "step2a_control_support_ok": s2a_ctrl_ok,
            "nested_invariant_ok": inv_ok,
            "median_r_first": med_rf,
            "median_r_shared": med_rs,
            "matched_regret_contrast_near_minus_ctrl": matched_reg_ci,
            "convergence_2x_delta_r_first": med_conv_rf,
            "convergence_2x_delta_r_shared": med_conv_rs,
            "convergence_2x_pass": conv_pass,
            "n_forked_episodes": len(forks),
            "goal_seeds_used": sorted(fork_goals_used),
            "power_ok_ge_235": power_ok,
            "rescue_rate": float(rescue_cnt / len(forks)) if forks else None,
            "harm_rate": float(harm_cnt / len(forks)) if forks else None,
            "fork_delta_success_arm3_minus_arm1": delta_s_ci,
            "fork_delta_success_arm2_minus_arm1": arm2_ds_ci,
            "fork_delta_utility_arm3_minus_arm1": delta_u_ci,
            "fork_arm4_non_lndi_delta_success": arm4_ds_ci,
            "fork_delta_specific_success": spec_ds_ci,
            "arm4_coverage_rate": arm4_cov,
            "n_unique_arm4_partners": len(arm4_partners),
            "arm4_support_ok": arm4_support_ok,
            "specificity_ok": specificity_ok,
            "fork_sign_flip_success": sf_s,
            "fork_sign_flip_specific_success": sf_spec,
            "fork_mcnemar_success": mcn_s,
            "n_planner_pairs": len(p_res),
            "total_incomplete_adam_runs": int(total_incomplete_adam),
            "planner_realized_regret": planner_means,
            "abs_regret_reduction_vs_cem1x": abs_red,
            "relative_regret_reduction_vs_cem1x": ratio_red,
            "stronger_search_bounded_ok": stronger_ok,
            "bridge_2eta_violations": int(bridge_violations),
            "env_verdict": env_verdict,
            "env_gate2_pass": env_pass,
            "step3_eligible": bool(env_verdict in ("PASS", "INSUFFICIENT_CONTROL_SUPPORT") and inv_ok and conv_pass and bridge_violations == 0),
            "ledgers": {"step2a": l_2a.to_dict(), "step2b": l_2b.to_dict(), "step2c": l_2c.to_dict()},
        }

    verdicts = [v["env_verdict"] for v in env_summaries.values()]
    n_pass = sum(1 for v in env_summaries.values() if v["env_gate2_pass"])
    if smoke:
        verdict = "SMOKE_NON_SCIENTIFIC"
    elif any(not v["nested_invariant_ok"] or v["bridge_2eta_violations"] > 0 for v in env_summaries.values()):
        verdict = "INCONCLUSIVE"
    elif len(clean_envs) >= 2 and n_pass == len(clean_envs):
        verdict = "PASS"
    elif len(clean_envs) == 1 and n_pass == 1:
        verdict = "SINGLE_ENV_PASS"
    elif any(vd == "CONVERGENCE_FAIL" for vd in verdicts):
        verdict = "CONVERGENCE_FAIL"
    elif all(vd in ("PASS", "INSUFFICIENT_CONTROL_SUPPORT") for vd in verdicts) and any(vd == "INSUFFICIENT_CONTROL_SUPPORT" for vd in verdicts):
        verdict = "INSUFFICIENT_CONTROL_SUPPORT"
    elif any(vd == "UNDERPOWERED" for vd in verdicts):
        verdict = "UNDERPOWERED"
    else:
        verdict = "PIVOT"

    report = {"plan_version": "v2.1", "gate2_verdict": verdict, "smoke": bool(smoke), "n_envs_passed": int(n_pass), "envs": env_summaries}
    atomic_write_json(s2_dir / "step2_report.json", report, indent=2)
    lines = [
        "# LNDI Step 2 — Operational Impact Report (Gate 2, Plan v2.1)",
        "",
        f"- **Gate 2 Verdict:** **`{verdict}`** (`smoke={smoke}`)",
        "",
        "| Env | Verdict | Tier | Med `R_first` | Conv OK | Fork `N` | ΔSucc (A3−A1) [95% CI] | ΔSpecific [95% CI] | Arm4 Cov | Stronger OK |",
        "|---|---|---|---:|---|---:|---|---|---:|---|",
    ]
    for e, es in env_summaries.items():
        ds = es["fork_delta_success_arm3_minus_arm1"]
        sp = es["fork_delta_specific_success"]
        lines.append(
            f"| `{e}` | `{es['env_verdict']}` | `{es['qualification_tier']}` | {es['median_r_first']} | `{es['convergence_2x_pass']}` | {es['n_forked_episodes']} | "
            f"{ds['estimate']} [{ds['ci_low']}, {ds['ci_high']}] | "
            f"{sp['estimate']} [{sp['ci_low']}, {sp['ci_high']}] | "
            f"{es['arm4_coverage_rate']:.2f} | `{es['stronger_search_bounded_ok']}` |"
        )
    atomic_write_text(s2_dir / "step2_report.md", "\n".join(lines) + "\n")
    return report
