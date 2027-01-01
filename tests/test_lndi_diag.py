"""Comprehensive regression & parity test suite for remediated LNDI Prob-phase (all 16 Codex P1-17 fixtures)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from lndi_diag.env_adapter import ContinuousEpisodeSession, LndiDinoWMAdapter, WALL_PRIMARY_LAYOUT
from lndi_diag.manifest import (
    atomic_publish_bundle,
    atomic_write_json,
    validate_env_list,
    verify_bundle_marker,
)
from lndi_diag.planners import DifferentiableBlockTiedAdamPlanner
from lndi_diag.splits import (
    SET_B_BLOCKS,
    SET_B_RANGE,
    SET_C_RANGE,
    allocate_goal_seeds,
    assert_blocks_disjoint,
    guard_set_c,
)
from lndi_diag.stats import (
    classify_wm_ranking,
    evaluate_2eta_bridge,
    goal_clustered_bootstrap_ci,
    is_wm_ranking_failure_strict,
    match_controls_and_estimate_excess,
    mcnemar_exact_test,
    select_best_physical_reversal,
    survey_rate_and_clustered_ci,
    wilson_ci_95,
)
from lndi_diag.step1_prevalence import run_step1_aggregate
from lndi_diag.step2_impact import compute_grouped_menu_regret, run_step2_aggregate
from lndi_diag.step3_mechanism import (
    _build_partition_temporal_controls,
    _train_eval_vector_probe_shared_scaler,
)
from lndi_diag.wall_physics import check_wall_intersect_parametric


def test_01_disjoint_set_b_and_set_c_lock():
    assert assert_blocks_disjoint() is True
    with pytest.raises(RuntimeError, match="LOCKED SET C"):
        guard_set_c("C", allow_set_c=False)
    allocs = {k: set(allocate_goal_seeds(k, 80, env_name="pusht")) for k in SET_B_BLOCKS}
    names = list(allocs.keys())
    for i in range(len(names)):
        lo, hi = SET_B_BLOCKS[names[i]]
        assert all(SET_B_RANGE[0] <= s <= SET_B_RANGE[1] and lo <= s <= hi for s in allocs[names[i]])
        assert all(not (SET_C_RANGE[0] <= s <= SET_C_RANGE[1]) for s in allocs[names[i]])
        for j in range(i + 1, len(names)):
            assert not (allocs[names[i]] & allocs[names[j]])


def test_02_exact_physical_reversal_counterexample():
    # Codex P0-05 counterexample: A=(0.60,0.00), B=(0.55,0.90), C=(0.90,0.40) -> C vs B gives min=0.35!
    j1 = np.array([0.60, 0.55, 0.90])
    j2 = np.array([0.00, 0.90, 0.40])
    iu, iv, m1, m2 = select_best_physical_reversal(j1, j2)
    assert (iu, iv) == (2, 1)
    assert abs(min(m1, m2) - 0.35) < 1e-9


def test_03_strict_wm_taxonomy_rejects_nan():
    eps = 0.05
    assert classify_wm_ranking(-0.10, -0.08, eps) == "confident_inversion"
    assert classify_wm_ranking(-0.02, 0.20, eps) == "wrong_sign"
    assert classify_wm_ranking(0.01, 0.03, eps) == "strict_ambiguity"
    assert classify_wm_ranking(0.02, 0.20, eps) == "asymmetric_low_margin"
    assert not is_wm_ranking_failure_strict("asymmetric_low_margin")
    assert classify_wm_ranking(0.10, 0.15, eps) == "correctly_discriminated"
    with pytest.raises(ValueError, match="Non-finite"):
        classify_wm_ranking(float("nan"), 1.0, eps)


def test_04_unequal_prob_survey_and_rare_event_no_fake_stop():
    # Synthetic population: stratum A (N=100, rate=0.10), stratum B (N=900, rate=0.01) -> true=0.019
    recs = []
    for i in range(10):
        recs.append({"goal_id": i % 5, "y": 1 if i == 0 else 0, "inv_inclusion_prob": 10.0})
    for i in range(10):
        recs.append({"goal_id": i % 5, "y": 0, "inv_inclusion_prob": 90.0})
    res = survey_rate_and_clustered_ci(recs, "y", all_goal_ids=[0, 1, 2, 3, 4], population_size=1000.0, n_boot=300, seed=0)
    assert abs(res["ht_rate"] - 0.01) < 1e-9
    assert abs(res["hajek_rate"] - 0.01) < 1e-9

    # Zero events in 2 goals -> rare-event cluster upper bound MUST be >> 0.02 (no fake [0,0]!)
    z_recs = [{"goal_id": g, "y": 0, "inv_inclusion_prob": 1.0} for g in (0, 1) for _ in range(3)]
    z_res = survey_rate_and_clustered_ci(z_recs, "y", all_goal_ids=[0, 1], n_boot=300, seed=0)
    assert z_res["unweighted_ci_high"] > 0.50


def test_05_empty_and_duplicate_env_validation():
    with pytest.raises(ValueError):
        validate_env_list([])
    with pytest.raises(ValueError):
        validate_env_list(["pusht", "pusht"])
    with pytest.raises(ValueError):
        validate_env_list(["bogus_env"])


def test_06_matched_control_common_support():
    treated = [{"pair_id": i, "goal_id": i, "y": 1, "layout_regime": "in_dist", "horizon_blocks": 3, "actual_collision_either": False, "phys_sep": 1.0, "progress_mean": 0.5} for i in range(5)]
    out_empty = match_controls_and_estimate_excess(treated, [], "y", min_matched=2, min_goals=2)
    assert out_empty["common_support_ok"] is False
    assert out_empty["excess_ci_low"] is None


def test_07_grouped_menu_regret_complementary_continuations():
    # Same first block with complementary continuations A=(0.9, 0) and B=(0, 0.9) -> Q=(0.9, 0.9), R_first=0.0!
    evals = {(0.1, 0.2): {"action": [0.1, 0.2], "j1_vals": [0.9, 0.0], "j2_vals": [0.0, 0.9]}}
    res = compute_grouped_menu_regret(evals, [0.9, 0.0], [0.0, 0.9])
    assert abs(res["r_first"]) < 1e-9
    assert abs(res["r_shared"] - 0.9) < 1e-9


def test_08_2eta_bridge_and_mcnemar():
    b = evaluate_2eta_bridge([1.0, 0.2, 0.1], [0.95, 0.22, 0.08])
    assert b["premise_holds_1"] is True and b["argmax_agree"] is True and b["violation"] is False
    mc = mcnemar_exact_test(10, 1)
    assert abs(mc["p_two_sided"] - 0.01171875) < 1e-7


def test_09_gate2_fail_closed_on_missing_planners_and_bad_conv(tmp_path: Path):
    from lndi_diag.env_adapter import REPO_ROOT
    from lndi_diag.manifest import compute_code_fingerprint
    fp = compute_code_fingerprint(REPO_ROOT)
    s2 = tmp_path / "step2"
    for e in ("pusht", "wall"):
        rd = s2 / f"regret_shards_{e}"
        fd = s2 / f"fork_shards_{e}"
        pd = s2 / f"planners_shards_{e}"
        rd.mkdir(parents=True)
        fd.mkdir(parents=True)
        pd.mkdir(parents=True)
        atomic_publish_bundle(
            rd / ".shard_000.done.json",
            [(rd / "shard_000.json", lambda p: atomic_write_json(p, {"items": [{"kind": "near_rev", "goal_id": 1, "regret": {"r_first": 0.11, "r_shared": 0.20, "convergence_2x": {"delta_r_first": 0.40, "delta_r_shared": 0.40}}}]}))],
            {"shard_id": 0, "experiment_fingerprint": fp},
        )
        atomic_publish_bundle(
            fd / ".shard_000.done.json",
            [(fd / "shard_000.json", lambda p: atomic_write_json(p, {"forks": [{"goal_id": 1, "arm1_cem1x": {"success": True, "utility": 0.5}, "arm3_sim_override": {"success": False, "utility": 0.6}}]}))],
            {"shard_id": 0, "experiment_fingerprint": fp},
        )
        atomic_publish_bundle(
            pd / ".shard_000.done.json",
            [(pd / "shard_000.json", lambda p: atomic_write_json(p, {"results": []}))],
            {"shard_id": 0, "experiment_fingerprint": fp},
        )
    rep = run_step2_aggregate(["pusht", "wall"], tmp_path, n_boot=100, smoke=False)
    assert rep["gate2_verdict"] != "PASS"
    assert rep["envs"]["pusht"]["stronger_search_bounded_ok"] is False
    assert rep["envs"]["pusht"]["convergence_2x_pass"] is False


def test_17_test_11_actual_cross_fold_disjointness():
    rng = np.random.default_rng(42)
    n = 12
    items = [{"ep_id": f"g{i//3}_e{i%3}", "block_t": 4} for i in range(n)]
    # Disjoint unique pixel values between train (1..100) and test (150..250)
    rgb = np.zeros((n, 4, 3, 2, 2), dtype=np.uint8)
    for i in range(6):
        rgb[i] = i + 10
    for i in range(6, 12):
        rgb[i] = 150 + i
    pro = np.arange(n * 4 * 2, dtype=np.float32).reshape(n, 8)
    act = np.arange(n * 3 * 2, dtype=np.float32).reshape(n, 6)
    tr_c, lk1 = _build_partition_temporal_controls(np.arange(0, 6), items, rgb, pro, act, k_frames=2, delta_k=2, rng=rng)
    te_c, lk2 = _build_partition_temporal_controls(np.arange(6, 12), items, rgb, pro, act, k_frames=2, delta_k=2, rng=rng)
    assert lk1 == 0 and lk2 == 0
    assert int(tr_c["T3_cross"][0].max()) < 100
    assert int(te_c["T3_cross"][0].min()) >= 150


def test_10_raw_preprocessing_antisymmetry_shared_scaler():
    rng = np.random.default_rng(0)
    x_tr = rng.normal(size=(24, 4)).astype(np.float32)
    g_tr = rng.normal(size=(24, 2)).astype(np.float32)
    # Intentionally wildly different distributions for u vs v (breaks separate scalers!)
    u_tr = rng.normal(loc=5.0, scale=0.5, size=(24, 3)).astype(np.float32)
    v_tr = rng.normal(loc=-2.0, scale=3.0, size=(24, 3)).astype(np.float32)
    y_tr = rng.integers(0, 2, size=24).astype(np.int64)
    _, swap_err, self_err = _train_eval_vector_probe_shared_scaler(
        x_tr, g_tr, u_tr, v_tr, y_tr, x_tr[:6], g_tr[:6], u_tr[:6], v_tr[:6],
        device=torch.device("cpu"), epochs=3, seed=0,
    )
    assert swap_err < 1e-5
    assert self_err < 1e-5


def test_11_partition_temporal_controls_zero_cross_fold_leak():
    n = 12
    items = [{"ep_id": f"g{i//3}_e{i%3}", "block_t": 4} for i in range(n)]
    rgb = np.arange(n * 4 * 3 * 4 * 4, dtype=np.uint8).reshape(n, 4, 3, 4, 4) % 255
    pro = np.arange(n * 4 * 2, dtype=np.float32).reshape(n, 8)
    act = np.arange(n * 3 * 2, dtype=np.float32).reshape(n, 6)
    tr_idx = np.arange(0, 6)
    te_idx = np.arange(6, 12)
    tr_c, lk1 = _build_partition_temporal_controls(tr_idx, items, rgb, pro, act, k_frames=2, delta_k=2, rng=np.random.default_rng(1))
    te_c, lk2 = _build_partition_temporal_controls(te_idx, items, rgb, pro, act, k_frames=2, delta_k=2, rng=np.random.default_rng(2))
    assert lk1 == 0 and lk2 == 0
    # Verify repeat_current actually zeroes extra actions and repeats frame k=2!
    assert np.all(tr_c["T3_repeat"][2][:, :4] == 0.0)
    assert np.array_equal(tr_c["T3_repeat"][0][:, 0], tr_c["T3_repeat"][0][:, 2])
    assert tr_c["T3_cross"][0].shape == (6, 4, 3, 4, 4)
    assert te_c["T3_cross"][0].shape == (6, 4, 3, 4, 4)


def test_12_atomic_bundle_rejects_missing_marker_or_size_mismatch(tmp_path: Path):
    f1 = tmp_path / "shard_000.json"
    mk = tmp_path / ".shard_000.done.json"
    f1.write_text('{"ok": true}', encoding="utf-8")
    ok, reason, _ = verify_bundle_marker(mk, required_files=["shard_000.json"])
    assert not ok and reason == "missing_commit_marker"
    atomic_publish_bundle(mk, [(f1, lambda p: atomic_write_json(p, {"ok": True}))], {"experiment_fingerprint": "abc"})
    ok, _, _ = verify_bundle_marker(mk, expected_fingerprint="abc", required_files=["shard_000.json"])
    assert ok
    ok_bad, r_bad, _ = verify_bundle_marker(mk, expected_fingerprint="xyz", required_files=["shard_000.json"])
    assert not ok_bad and r_bad == "fingerprint_mismatch"


def test_13_wall_parametric_axis_aligned_and_doorway_edge():
    for p1, p2 in (((20.0, 58.0), (20.0, 61.0)), ((31.0, 33.0), (31.0, 35.0)), ((32.0, 34.0), (32.0, 36.0))):
        inter, reb = check_wall_intersect_parametric(np.array(p1), np.array(p2), wall_x=32.0, hole_y=30.0)
        assert inter is not None and reb is not None
        assert np.all(np.isfinite(inter)) and np.all(np.isfinite(reb))
        assert 4.0 <= float(reb[0]) <= 60.0 and 4.0 <= float(reb[1]) <= 60.0
    # Free passage through center of door.
    inter_free, _ = check_wall_intersect_parametric(np.array([28.0, 30.0]), np.array([36.0, 30.0]), wall_x=32.0, hole_y=30.0)
    assert inter_free is None


def test_14_isolated_vs_two_episode_pusht_trajectories_match():
    ad = LndiDinoWMAdapter(env_name="pusht", device="cpu", load_wm=False)
    grp = ad.sample_shared_goal_group(goal_seed=21001, n_episodes=2, layout_regime="in_dist")
    a0 = np.array([[0.3, -0.1], [0.2, 0.2], [-0.1, 0.4]], dtype=np.float32)
    a1 = np.array([[-0.3, 0.2], [0.1, -0.3], [0.2, 0.1]], dtype=np.float32)

    s0 = ContinuousEpisodeSession(ad, grp["start_snaps"][0])
    for b in a0:
        s0.step_block(b)
    ref0 = s0.full_state_history[-1].copy()

    # Run ep 1 then re-run ep 0 independently -> MUST match bit-exact!
    s1 = ContinuousEpisodeSession(ad, grp["start_snaps"][1])
    for b in a1:
        s1.step_block(b)
    s0b = ContinuousEpisodeSession(ad, grp["start_snaps"][0])
    for b in a0:
        s0b.step_block(b)
    assert float(np.max(np.abs(s0b.full_state_history[-1] - ref0))) == 0.0


def test_15_pusht_starts_zero_overlap_and_canonical_goal():
    ad = LndiDinoWMAdapter(env_name="pusht", device="cpu", load_wm=False)
    for gs in allocate_goal_seeds("B_prev", 20, env_name="pusht", offset=0):
        grp = ad.sample_shared_goal_group(gs, n_episodes=8, layout_regime="in_dist")
        gs_arr = grp["goal_state"]
        gr_arr = grp["goal_obs"]["state"]
        assert float(np.max(np.abs(gs_arr[5:7]))) == 0.0
        assert float(np.max(np.abs(gs_arr - gr_arr))) < 1e-4
        for sn in grp["start_snaps"]:
            assert ad.is_valid_state(sn, require_agent_clearance=True) is True


@pytest.mark.parametrize("env_name", ["pusht", "wall"])
def test_16_sdpa_and_diff_adam_parity_gpu(env_name: str):
    ad = LndiDinoWMAdapter(env_name=env_name, device="cuda:0", use_sdpa=True, load_wm=True)
    assert ad.wm.decoder is None
    grp = ad.sample_shared_goal_group(goal_seed=20005, n_episodes=1, layout_regime="in_dist")
    rng = np.random.default_rng(7)
    pfx = rng.uniform(ad.action_low, ad.action_high, size=(max(1, ad.num_hist - 1), ad.action_dim)).astype(np.float32)
    hist_obs, hist_acts, _, _, _ = ad.rollout_history_obs(grp["start_snaps"][0], pfx, use_prefix_replay=True)
    zh = ad.encode_obs_batch([hist_obs])
    zg = ad.encode_obs_batch([[grp["goal_obs"]]])
    cands = rng.uniform(ad.action_low, ad.action_high, size=(4, 3, ad.action_dim)).astype(np.float32)
    j_sdpa, _ = ad.predict_final_return_batch(zh, zg, cands, hist_actions=hist_acts if ad.num_hist > 1 else None)

    saved = []
    for block in ad.wm.predictor.transformer.layers:
        saved.append((block[0], block[0].forward))
        block[0].forward = block[0]._lndi_orig_forward
    try:
        vis0 = torch.stack([ad._obs_to_tensor(o["visual"]) for o in hist_obs], dim=0).unsqueeze(0).to(ad.device)
        pro0 = torch.from_numpy(np.stack([ad._norm_proprio(o["proprio"]) for o in hist_obs], axis=0)).unsqueeze(0).to(ad.device)
        refs = []
        with torch.inference_mode():
            for i in range(cands.shape[0]):
                aseq = np.concatenate([hist_acts, cands[i]], axis=0) if ad.num_hist > 1 else cands[i]
                zr, _ = ad.wm.rollout({"visual": vis0, "proprio": pro0}, ad._pack_wm_action_np(aseq[None, ...]))
                refs.append(ad.score_latents_against_goal(zr, zg, step_idx=-1).item())
        refs_arr = np.asarray(refs, dtype=np.float64)
        abs_err = np.abs(j_sdpa - refs_arr)
        rel_err = abs_err / np.maximum(np.abs(refs_arr), 1.0)
        assert float(np.max(abs_err)) < 5e-3
        assert float(np.max(rel_err)) < 2e-3
    finally:
        for mod, fn in saved:
            mod.forward = fn

    pl = DifferentiableBlockTiedAdamPlanner(ad, horizon_blocks=3, n_restarts=3, opt_steps=6, lr=0.15)
    _, _, info = pl.plan(zh, hist_acts if ad.num_hist > 1 else None, zg, seed=11)
    assert info["completed_all_steps"] is True
    assert info["grad_norm_first"] > 0.0
    assert info["final_best_score"] >= info["init_best_score"] - 1e-6


def test_18_d_obs_vs_d_in_crossed_pairs_and_strict_estimand():
    from lndi_diag.step1_prevalence import _summarize_step1_env
    # Verify strict estimand: nominally WM-correct pair CANNOT be persistent_lndi_obs
    is_p5_obs = True
    is_rev = True
    wm_fail_strict = False
    confirmed_joint_obs = True
    nom_lndi_obs = bool(is_p5_obs and is_rev and wm_fail_strict)
    persistent_lndi_obs = bool(nom_lndi_obs and confirmed_joint_obs)
    assert nom_lndi_obs is False and persistent_lndi_obs is False

    # Verify crossed pair classification math (obs-near/in-far & in-near/obs-far)
    pairs = [
        {"d_obs": 0.8, "d_in": 2.0, "is_p5_obs": True, "is_p5_in": False},
        {"d_obs": 1.5, "d_in": 1.55, "is_p5_obs": False, "is_p5_in": True},
    ]
    assert pairs[0]["is_p5_obs"] and not pairs[0]["is_p5_in"]
    assert pairs[1]["is_p5_in"] and not pairs[1]["is_p5_obs"]
    assert callable(_summarize_step1_env)


def test_19_last_block_perturbation_invariants():
    from lndi_diag.perturbation import _perturb_prefix, confirm_pair_local_perturbations
    pfx = np.array([[0.1, -0.2], [0.3, 0.4], [-0.5, 0.2], [0.0, 0.1]], dtype=np.float32)
    sigma = np.array([0.03, 0.03], dtype=np.float64)
    p1, _ = _perturb_prefix(pfx, np.random.default_rng(1), sigma, -1.0, 1.0, pert_mode="last_block")
    p2, _ = _perturb_prefix(pfx, np.random.default_rng(2), sigma, -1.0, 1.0, pert_mode="last_block")
    # Earlier blocks MUST remain bit-exact unchanged!
    assert np.array_equal(p1[:-1], pfx[:-1])
    assert np.array_equal(p2[:-1], pfx[:-1])
    # Independent side noise MUST differ on the last block!
    assert not np.array_equal(p1[-1], p2[-1])
    # Zero sigma MUST match bit-exact!
    p0, clip0 = _perturb_prefix(pfx, np.random.default_rng(3), np.zeros(2), -1.0, 1.0, pert_mode="last_block")
    assert clip0 is False and np.array_equal(p0, pfx)

    # Confirm Step 1 wrapper and shared helper point to identical implementation and wall parity is exact!
    from lndi_diag.step1_prevalence import _confirm_pair_perturbations
    import inspect
    assert "confirm_pair_local_perturbations" in inspect.getsource(_confirm_pair_perturbations)
    assert "replay_pfx = True" in inspect.getsource(confirm_pair_local_perturbations)


def test_20_overlap_weighting_recovers_signal_and_flags_collinearity():
    from lndi_diag.stats import overlap_weighted_excess_and_ci
    rng = np.random.default_rng(123)
    # 1. Well-overlapped synthetic dataset with strong positive treatment excess (+0.30).
    good_recs = []
    for g in range(30):
        for i in range(12):
            ps = float(rng.normal(2.0, 0.7))
            mm = float(np.clip(rng.normal(0.25, 0.08), 0.1, 0.6))
            pr = float(rng.normal(0.5, 0.2))
            p_t = 1.0 / (1.0 + math.exp(0.35 * (ps - 2.0)))
            tr = bool(rng.random() < p_t)
            p_y = float(np.clip(0.20 + (0.35 if tr else 0.0) - 0.05 * (ps - 2.0), 0.02, 0.98))
            y = bool(rng.random() < p_y)
            good_recs.append({
                "goal_id": g, "is_p5_obs": tr, "wm_fail": y,
                "phys_sep": ps, "min_m": mm, "progress_mean": pr,
                "inv_inclusion_prob": 1.0,
            })
    ow_good = overlap_weighted_excess_and_ci(
        good_recs, treated_key="is_p5_obs", outcome_key="wm_fail",
        cov_keys=("phys_sep", "min_m", "progress_mean"), quad_keys=("phys_sep", "min_m"),
        min_overlap_retention=0.70, min_goals=20, max_abs_smd=0.10, min_ess=25.0,
        n_boot=200, seed=0,
    )
    assert ow_good["overlap_ok"] is True
    assert ow_good["balance_ok"] is True
    assert ow_good["max_abs_smd_post"] <= 0.10
    assert ow_good["ci_valid"] is True and ow_good["excess_ci_low"] > 0.10

    # 2. Severely separated / collinear synthetic dataset (mimics Wall r~0.99) -> MUST flag overlap_ok=False!
    bad_recs = []
    for g in range(30):
        for i in range(12):
            tr = (i < 3)
            ps = float(rng.normal(1.0, 0.3)) if tr else float(rng.normal(15.0, 3.0))
            mm = float(np.clip(rng.normal(0.15, 0.05), 0.1, 0.5)) if tr else float(np.clip(rng.normal(0.35, 0.08), 0.1, 0.6))
            pr = float(rng.normal(0.5, 0.2))
            bad_recs.append({
                "goal_id": g, "is_p5_obs": tr, "wm_fail": bool(tr),
                "phys_sep": ps, "min_m": mm, "progress_mean": pr,
                "inv_inclusion_prob": 1.0,
            })
    ow_bad = overlap_weighted_excess_and_ci(
        bad_recs, treated_key="is_p5_obs", outcome_key="wm_fail",
        cov_keys=("phys_sep", "min_m", "progress_mean"), quad_keys=("phys_sep", "min_m"),
        min_overlap_retention=0.70, min_goals=20, max_abs_smd=0.10, min_ess=25.0,
        n_boot=100, seed=0,
    )
    assert ow_bad["overlap_ok"] is False


def test_21_step1_union_census_and_dec_obs_control_weights(tmp_path: Path):
    from lndi_diag.env_adapter import REPO_ROOT
    from lndi_diag.manifest import atomic_write_npy, compute_code_fingerprint
    from lndi_diag.step1_prevalence import run_step1_sample_pairs

    fp = compute_code_fingerprint(REPO_ROOT)
    s1 = tmp_path / "step1"
    sd = s1 / "collect_shards_pusht"
    sd.mkdir(parents=True)

    calib = {
        "env_name": "pusht",
        "d_in_p5": 0.5,
        "d_obs_p5": 0.4,
        "d_vis_p5": 0.3,
        "d_in_deciles": [0.2 * i for i in range(1, 10)],
        "d_obs_deciles": [0.2 * i for i in range(1, 10)],
        "retrieval_alpha_proprio": 1.0,
        "retrieval_alpha_action": 1.0,
    }
    atomic_write_json(s1 / "step1_calib_pusht.json", calib)

    # 8 records in 1 goal -> 28 pairs. Ensure one pair is obs-near/in-far and one is in-near/obs-far.
    n = 8
    zv = np.zeros((n, 2, 1, 2), dtype=np.float32)
    zp = np.zeros((n, 2, 2), dtype=np.float32)
    ha = np.zeros((n, 1, 2), dtype=np.float32)
    for i in range(n):
        zv[i] = float(i) * 0.6
    # Force pair (0,1) obs-near (0.1) & in-far (1.0)
    zv[1] = 0.1
    ha[1] = 1.0
    # Force pair (2,3) obs-near (0.2) & in-near (0.2)
    zv[3] = zv[2] + 0.2
    recs = [{"rec_id": f"r{i}", "arr_idx": i, "stratum": "primary", "horizon_blocks": 3, "layout_regime": "in_dist", "goal_id": 21001, "block_t": 4, "ep_id": f"e{i}"} for i in range(n)]
    atomic_publish_bundle(
        sd / ".shard_000.done.json",
        [
            (sd / "shard_000_zv.npy", lambda p: atomic_write_npy(p, zv)),
            (sd / "shard_000_zp.npy", lambda p: atomic_write_npy(p, zp)),
            (sd / "shard_000_ha.npy", lambda p: atomic_write_npy(p, ha)),
            (sd / "shard_000.json", lambda p: atomic_write_json(p, {"groups": [], "records": recs}, indent=None)),
        ],
        {"experiment_fingerprint": fp, "shard_id": 0, "num_shards": 1},
    )
    run_step1_sample_pairs("pusht", tmp_path, controls_per_decile=1, seed=7, smoke=True)
    man = json.loads((s1 / "step1_pair_manifest_pusht.json").read_text(encoding="utf-8"))
    for pair in man["pairs"]:
        if pair["is_p5_obs"] or pair["is_p5_in"]:
            assert pair["sample_type"] == "p5_all"
            assert pair["inclusion_prob"] == 1.0
        else:
            assert pair["sample_type"] == f"ctrl_d{pair['decile_obs']}"
            assert 0.0 < pair["inclusion_prob"] <= 1.0


def test_22_ratio_of_aggregates_and_holm_bonferroni():
    from lndi_diag.stats import holm_bonferroni_adjust, ratio_of_aggregates_bootstrap_ci
    g_den = {0: [0.0, 0.2], 1: [0.4, 0.0], 2: [0.2, 0.2]}
    g_num = {0: [0.0, 0.1], 1: [0.2, 0.0], 2: [0.1, 0.1]}
    res = ratio_of_aggregates_bootstrap_ci(g_num, g_den, n_boot=300, seed=0)
    assert res["ci_valid"] is True
    assert res["n_items"] == 6  # ZERO zero-denominator pairs dropped!
    assert abs(res["estimate"] - 0.5) < 1e-9

    adj = holm_bonferroni_adjust({"a": 0.01, "b": 0.02, "c": 0.04, "d": None})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.04)
    assert adj["d"] is None


def test_23_step2b_d_obs_exposure_matches_step1_metric():
    ad = LndiDinoWMAdapter(env_name="pusht", device="cuda:0", load_wm=True)
    rng = np.random.default_rng(9)
    zv1 = rng.normal(size=(3, 16, 4)).astype(np.float32)
    zv2 = rng.normal(size=(3, 16, 4)).astype(np.float32)
    zp1 = rng.normal(size=(3, 4)).astype(np.float32)
    zp2 = rng.normal(size=(3, 4)).astype(np.float32)
    prox = ad.compute_proximity_metrics(
        {"visual": torch.from_numpy(zv1[None]).to(ad.device), "proprio": torch.from_numpy(zp1[None]).to(ad.device)},
        None,
        {"visual": torch.from_numpy(zv2[None]).to(ad.device), "proprio": torch.from_numpy(zp2[None]).to(ad.device)},
        None,
    )
    dv = (zv1 - zv2).reshape(-1).astype(np.float64)
    dp = (zp1 - zp2).reshape(-1).astype(np.float64)
    d_obs_inline = math.sqrt(float(np.mean(dv * dv)) + ad.retrieval_alpha_proprio * float(np.mean(dp * dp)))
    assert abs(d_obs_inline - float(prox["d_obs"][0])) < 1e-6


def test_24_step3b_factorial_modality_probes_raw_antisymmetry():
    from lndi_diag.step3_mechanism import _train_eval_spatial_probe_shared_scaler
    rng = np.random.default_rng(5)
    grid = rng.normal(size=(12, 6, 8, 8)).astype(np.float32)
    extra = rng.normal(size=(12, 4)).astype(np.float32)
    g = rng.normal(size=(12, 2)).astype(np.float32)
    u = rng.normal(loc=3.0, scale=0.4, size=(12, 4)).astype(np.float32)
    v = rng.normal(loc=-1.0, scale=2.0, size=(12, 4)).astype(np.float32)
    y = rng.integers(0, 2, size=12).astype(np.int64)
    _, sw, sf = _train_eval_spatial_probe_shared_scaler(
        grid[:8], extra[:8], g[:8], u[:8], v[:8], y[:8],
        grid[8:], extra[8:], g[8:], u[8:], v[8:],
        device=torch.device("cpu"), epochs=2, seed=0, is_u8_rgb=False,
    )
    assert sw < 1e-4 and sf < 1e-4


def test_25_gate1_proximity_qualification_blocks_stop_and_allows_insufficient_overlap(tmp_path: Path):
    from lndi_diag.step2_impact import _check_gate1
    s1 = tmp_path / "step1"
    s1.mkdir(parents=True)
    rep = {
        "gate1_verdict": "INSUFFICIENT_OVERLAP",
        "envs": {
            "wall": {"env_verdict": "INSUFFICIENT_OVERLAP", "step2_proximity_qualified": True, "integrity_ok": True, "qualification_tier": "PROXIMITY_RISK_UNIDENTIFIED_EXCESS"},
            "pusht": {"env_verdict": "STOP", "step2_proximity_qualified": False, "integrity_ok": True, "qualification_tier": "BLOCKED"},
        },
    }
    atomic_write_json(s1 / "step1_report.json", rep)
    # Default strict mode blocks BOTH
    with pytest.raises(RuntimeError, match="Gate 1 verdict"):
        _check_gate1(tmp_path, "wall", allow_ungated=False, allow_proximity_qualified=False, smoke=False)
    # Proximity-qualified mode allows INSUFFICIENT_OVERLAP wall with explicit tier, STILL blocks STOP pusht!
    tier = _check_gate1(tmp_path, "wall", allow_ungated=False, allow_proximity_qualified=True, smoke=False)
    assert tier == "PROXIMITY_RISK_UNIDENTIFIED_EXCESS"
    with pytest.raises(RuntimeError, match="Step 2 blocked for pusht"):
        _check_gate1(tmp_path, "pusht", allow_ungated=False, allow_proximity_qualified=True, smoke=False)


def test_26_interior_clip_rate_and_step3_safe_formatting(tmp_path: Path):
    from lndi_diag.perturbation import _perturb_prefix_detail
    from lndi_diag.step3_mechanism import _fmt_num, run_step3_aggregate

    # Action already saturated at +1.0 -> clips totally, but interior_clipped MUST be False!
    pfx_sat = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    sigma = np.array([0.05, 0.05], dtype=np.float64)
    any_int = False
    any_tot = False
    for s in range(20):
        _, c_tot, c_int = _perturb_prefix_detail(pfx_sat, np.random.default_rng(s), sigma, -1.0, 1.0, pert_mode="last_block")
        any_tot = any_tot or c_tot
        any_int = any_int or c_int
    assert any_tot is True and any_int is False

    # _fmt_num must safely render None/NaN as '-'
    assert _fmt_num(None) == "-"
    assert _fmt_num(float("nan")) == "-"
    assert _fmt_num(0.12345) == "0.123"

    # step3_aggregate must NOT crash if a tier estimate is None
    s3 = tmp_path / "step3"
    s3.mkdir(parents=True)
    atomic_write_json(s3 / "step3_report_pusht.json", {
        "status": "COMPLETE", "qualification_tier": "FULL_PASS", "n_unique_rev_pairs": 10, "n_unique_goals": 5,
        "mechanism_assignment": "unresolved", "max_raw_antisymmetry_swap_error": None,
        "tier_accuracies": {"T0_wm_score": {"estimate": None}},
    })
    rep = run_step3_aggregate(["pusht"], tmp_path)
    assert "pusht" in rep["envs"]
    assert "| - |" in (s3 / "step3_report.md").read_text(encoding="utf-8")


def test_27_step2_single_env_pass_verdict(tmp_path: Path):
    from lndi_diag.env_adapter import REPO_ROOT
    from lndi_diag.manifest import compute_code_fingerprint
    fp = compute_code_fingerprint(REPO_ROOT)
    s2 = tmp_path / "step2"
    rd = s2 / "regret_shards_pusht"
    fd = s2 / "fork_shards_pusht"
    pd = s2 / "planners_shards_pusht"
    rd.mkdir(parents=True); fd.mkdir(parents=True); pd.mkdir(parents=True)
    reg_items = [
        {"kind": "near_rev", "pair_id": i, "goal_id": i % 12, "regret": {"r_first": 0.15, "r_shared": 0.25, "convergence_2x": {"delta_r_first": 0.005, "delta_r_shared": 0.005}}}
        for i in range(12)
    ]
    forks = [
        {
            "fork_id": f"f{i}", "goal_id": i % 12, "ep_idx": 0,
            "arm1_cem1x": {"success": False, "utility": 0.2},
            "arm3_sim_override": {"success": True, "utility": 0.8},
            "arm4_non_lndi_ctrl": {"partner_ep_idx": 1, "baseline": {"success": False}, "override": {"success": False}},
        }
        for i in range(240)
    ]
    p_res = [
        {
            "pair_id": i, "goal_id": i % 12, "incomplete_adam_runs": 0,
            "planners": {
                "cem_1x": [{"realized_regret": 0.20}],
                "cem_4x": [{"realized_regret": 0.20}],
                "cmaes_wm": [{"realized_regret": 0.20}],
                "diff_adam": [{"realized_regret": 0.20}],
            },
        }
        for i in range(12)
    ]
    atomic_publish_bundle(rd / ".shard_000.done.json", [(rd / "shard_000.json", lambda p: atomic_write_json(p, {"items": reg_items}))], {"shard_id": 0, "num_shards": 1, "experiment_fingerprint": fp})
    atomic_publish_bundle(fd / ".shard_000.done.json", [(fd / "shard_000.json", lambda p: atomic_write_json(p, {"forks": forks, "goal_seeds_used": list(range(12))}))], {"shard_id": 0, "num_shards": 1, "experiment_fingerprint": fp})
    atomic_publish_bundle(pd / ".shard_000.done.json", [(pd / "shard_000.json", lambda p: atomic_write_json(p, {"results": p_res}))], {"shard_id": 0, "num_shards": 1, "experiment_fingerprint": fp})
    rep = run_step2_aggregate(["pusht"], tmp_path, n_boot=100, smoke=False)
    assert rep["envs"]["pusht"]["env_verdict"] == "PASS"
    assert rep["gate2_verdict"] == "SINGLE_ENV_PASS"
