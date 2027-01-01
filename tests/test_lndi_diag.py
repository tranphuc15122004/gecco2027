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
