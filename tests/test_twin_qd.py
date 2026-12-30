"""Comprehensive unit & integration parity tests for remediated Paper 2 (Twin-QD)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from twin_qd.accounting import ComputeLedger
from twin_qd.env_adapter import DinoWMAdapter
from twin_qd.risk_head import TwinRiskEnsemble
from twin_qd.search_algorithms import _safe_archive_tell, confirm_witness_robustness_and_regret
from twin_qd.splits import SET_A_RANGE, SET_B_RANGE, SET_C_RANGE, guard_set_c, sample_split_seeds
from twin_qd.witness import (
    HallOfFame,
    WitnessArchive,
    WitnessCandidate,
    canonicalize_orientation,
    check_hard_predicates,
    compute_minimax_regret_from_matrix,
    compute_search_score,
    wilson_ci_95,
)


def test_set_c_guard_and_disjoint_seed_ranges():
    assert guard_set_c("A") == "A"
    assert guard_set_c("B") == "B"
    with pytest.raises(RuntimeError, match="LOCKED SET C"):
        guard_set_c("C", allow_set_c=False)
    sa = set(sample_split_seeds("A", 100, rng_seed=0))
    sb = set(sample_split_seeds("B", 100, rng_seed=0))
    sc = set(sample_split_seeds("C", 100, rng_seed=0, allow_set_c=True))
    assert not (sa & sb) and not (sa & sc) and not (sb & sc)
    assert all(SET_A_RANGE[0] <= x <= SET_A_RANGE[1] for x in sa)
    assert all(SET_B_RANGE[0] <= x <= SET_B_RANGE[1] for x in sb)
    assert all(SET_C_RANGE[0] <= x <= SET_C_RANGE[1] for x in sc)


def test_canonicalize_orientation_and_minimax_regret():
    swapped, m1, m2, mh1, mh2 = canonicalize_orientation(0.2, 0.8, 0.9, 0.3, 0.5, 0.4, 0.4, 0.6)
    assert swapped is True
    assert abs(m1 - 0.6) < 1e-9 and abs(m2 - 0.6) < 1e-9
    assert abs(mh1 + 0.1) < 1e-9 and abs(mh2 + 0.2) < 1e-9
    reg, idx = compute_minimax_regret_from_matrix(1.0, 0.5, np.array([0.80, 0.55]), np.array([0.40, 0.50]))
    assert idx == 0 and abs(reg - 0.20) < 1e-9
    lo, hi = wilson_ci_95(16, 20)
    assert 0.57 <= lo <= 0.60 and 0.90 <= hi <= 0.93


def test_archive_top_k_provisional_and_hof():
    hof = HallOfFame(cap=4)
    for i in range(6):
        hof.add(np.array([float(i)]))
    assert len(hof) == 4 and float(hof.items[0][0]) == 2.0
    arch = WitnessArchive(per_cell_cap=2)
    base = dict(
        env_name="wall", method="coev", anchor_seed=1,
        h1_state=np.zeros(2), h2_state=np.zeros(2), goal_state=np.zeros(2),
        u_actions=np.zeros((3, 2)), v_actions=np.zeros((3, 2)),
        d0=0.05, j1_u=0.8, j1_v=0.2, j2_u=0.2, j2_v=0.8,
        jhat1_u=0.5, jhat1_v=0.5, jhat2_u=0.5, jhat2_v=0.5,
        m1=0.6, m2=0.6, mhat1=0.0, mhat2=0.0, score=0.6,
        t_div_frac=0.4, category="near_wall",
    )
    arch.try_insert(WitnessCandidate(**base), tau0=0.10)
    arch.try_insert(WitnessCandidate(**{**base, "m1": 0.5, "m2": 0.5, "score": 0.5}), tau0=0.10)
    assert arch.num_unique_cells() == 1
    assert len(arch.all_witnesses()) == 2  # keeps top-2 in cell!


def test_pusht_pure_iou_and_contact_restore_invariance():
    """Astra P0.1/P0.2/M35: angle-first fresh-space restore & pure shapely IoU."""
    ad = DinoWMAdapter(env_name="pusht", device="cuda:0")
    # 1. Exact pose identity under varying previous angles.
    for prev_ang in (0.0, math.pi / 2.0, -math.pi / 2.0, 1.23):
        s_prev = {
            "env": "pusht", "agent_pos": (200.0, 200.0), "agent_vel": (0.0, 0.0),
            "block_pos": (256.0, 256.0), "block_angle": prev_ang, "block_vel": (0.0, 0.0), "block_ang_vel": 0.0,
            "goal_pose": np.array([256.0, 256.0, math.pi / 2.0], dtype=np.float32),
        }
        ad.load_state(s_prev)
        s_tgt = {
            "env": "pusht", "agent_pos": (230.0, 240.0), "agent_vel": (5.0, -2.0),
            "block_pos": (256.0, 256.0), "block_angle": math.pi / 2.0, "block_vel": (1.0, 1.0), "block_ang_vel": 0.1,
            "goal_pose": np.array([256.0, 256.0, math.pi / 2.0], dtype=np.float32),
        }
        obs = ad.load_state(s_tgt)
        assert abs(float(obs["state"][2]) - 256.0) < 1e-3
        assert abs(float(obs["state"][3]) - 256.0) < 1e-3
        iou = ad.compute_return(obs["state"], np.array([0, 0, 256.0, 256.0, math.pi / 2.0], dtype=np.float32))
        assert abs(iou - 1.0) < 1e-6

    # 2. Pure IoU does NOT mutate live env state!
    snap_before = ad.save_state()
    _ = ad.compute_return(np.array([0, 0, 120.0, 130.0, 0.5], dtype=np.float32), np.array([0, 0, 300.0, 310.0, -0.4], dtype=np.float32))
    snap_after = ad.save_state()
    assert snap_before["block_pos"] == snap_after["block_pos"] and snap_before["block_angle"] == snap_after["block_angle"]

    # 3. 4-branch permutation invariance on a contact-rich interaction anchor!
    anc_snap, goal_s = ad.sample_interaction_anchor("B", seed=20005)
    u = np.array([[0.6, 0.2], [0.4, -0.2], [0.2, 0.3]], dtype=np.float32)
    v = np.array([[-0.5, 0.3], [0.1, 0.5], [-0.3, -0.4]], dtype=np.float32)
    o_u1, _, _ = ad.rollout_blocks(anc_snap, u)
    o_v1, _, _ = ad.rollout_blocks(anc_snap, v)
    o_u2, _, _ = ad.rollout_blocks(anc_snap, u)
    o_v2, _, _ = ad.rollout_blocks(anc_snap, v)
    assert np.max(np.abs(o_u1[-1]["state"] - o_u2[-1]["state"])) < 1e-5
    assert np.max(np.abs(o_v1[-1]["state"] - o_v2[-1]["state"])) < 1e-5
    assert abs(ad.compute_return(o_u1[-1]["state"], goal_s) - ad.compute_return(o_u2[-1]["state"], goal_s)) < 1e-7


@pytest.mark.parametrize("env_name", ["wall", "pusht"])
def test_upstream_wm_rollout_and_objective_parity(env_name: str):
    """Astra P0.4/P0.5: Exact numerical parity against official wm.rollout() + create_objective_fn(alpha=1)."""
    ad = DinoWMAdapter(env_name=env_name, device="cuda:0")
    anc_snap, goal_s = ad.sample_interaction_anchor("B", seed=20010)
    sfx = np.array([[0.3, -0.2], [-0.1, 0.4]], dtype=np.float32)
    hist, hist_acts, _ = ad.build_history_obs(anc_snap, sfx)
    g_obs = ad.render_goal_obs(goal_s, anc_snap)
    cand = np.array([[0.4, 0.1], [-0.2, 0.5], [0.1, -0.3]], dtype=np.float32)

    zh = ad.encode_obs_batch([hist], use_cache=False)
    zg = ad.encode_obs_batch([[g_obs]], use_cache=False)
    j_ours, z_ours = ad.predict_final_return_batch(zh, zg, cand[None, ...], hist_actions=hist_acts if ad.num_hist > 1 else None)

    # Run official upstream wm.rollout() directly!
    vis0 = torch.stack([ad._obs_to_tensor(o["visual"]) for o in hist], dim=0).unsqueeze(0).to(ad.device)
    pro0 = torch.from_numpy(np.stack([ad._norm_proprio(o["proprio"]) for o in hist], axis=0)).unsqueeze(0).to(ad.device)
    if ad.num_hist > 1:
        act_seq = np.concatenate([hist_acts, cand], axis=0)
    else:
        act_seq = cand
    act_t = ad._pack_wm_action(act_seq[None, ...])
    with torch.inference_mode():
        z_ref, _ = ad.wm.rollout({"visual": vis0, "proprio": pro0}, act_t)
        loss_vis = ((z_ref["visual"][:, -1:] - zg["visual"][:, -1:]) ** 2).mean(dim=(1, 2, 3))
        loss_pro = ((z_ref["proprio"][:, -1:] - zg["proprio"][:, -1:]) ** 2).mean(dim=(1, 2))
        j_ref = -(loss_vis + 1.0 * loss_pro).cpu().numpy()

    assert float(np.max(np.abs(j_ours - j_ref))) < 1e-5, f"{env_name} parity diff: {np.abs(j_ours - j_ref)}"


@pytest.mark.parametrize("env_name", ["wall", "pusht"])
def test_zero_risk_paired_null_equality(env_name: str):
    """Astra P0.3: Untrained/zero-risk head must match nominal planner BIT-EXACTLY."""
    ad = DinoWMAdapter(env_name=env_name, device="cuda:0")
    anc_snap, goal_s = ad.sample_interaction_anchor("B", seed=20020)
    sfx = np.zeros((max(1, ad.num_hist - 1), ad.action_dim), dtype=np.float32)
    hist, hist_acts, end_s = ad.build_history_obs(anc_snap, sfx)
    g_obs = ad.render_goal_obs(goal_s, anc_snap)
    zh = ad.encode_obs_batch([hist], use_cache=False)
    zg = ad.encode_obs_batch([[g_obs]], use_cache=False)

    empty_risk = TwinRiskEnsemble(n_models=3, hidden=32, device="cuda:0")
    fit_info = empty_risk.fit(np.zeros((0, 1)), np.zeros((0,)), n_independent_witnesses=0)
    assert fit_info["trained"] is False and fit_info["train_mse"] is None

    p_nom, v_nom = ad.cma_mae_plan_step(zh, hist_acts if ad.num_hist > 1 else None, zg, horizon_blocks=3, num_samples=24, topk=6, opt_steps=2, seed=7)
    p_r0, v_r0 = ad.cma_mae_plan_step(zh, hist_acts if ad.num_hist > 1 else None, zg, horizon_blocks=3, num_samples=24, topk=6, opt_steps=2, seed=7, risk_head=empty_risk, beta_risk=0.25)
    assert np.allclose(p_nom, p_r0, atol=1e-7) and abs(v_nom - v_r0) < 1e-7
    o_nom, _, _ = ad.rollout_blocks(end_s, p_nom)
    o_r0, _, _ = ad.rollout_blocks(end_s, p_r0)
    assert abs(ad.compute_return(o_nom[-1]["state"], goal_s) - ad.compute_return(o_r0[-1]["state"], goal_s)) < 1e-8


def test_pyribs_empty_archive_restart_does_not_crash():
    """Pure-CPU regression test for pyribs IndexError when restart fires on empty archive."""
    from ribs.archives import GridArchive
    from ribs.emitters import EvolutionStrategyEmitter

    dim = 8
    lo = np.full(dim, -0.5, dtype=np.float64)
    hi = np.full(dim, 0.5, dtype=np.float64)
    arch = GridArchive(solution_dim=dim, dims=[8, 4], ranges=[(0.0, 1.0), (0.0, 1.0)], learning_rate=0.05, threshold_min=-0.5, seed=0)
    rebuilds = [0]

    def _rebuild(x0: np.ndarray):
        rebuilds[0] += 1
        return EvolutionStrategyEmitter(
            arch,
            x0=np.clip(np.asarray(x0, dtype=np.float64), lo, hi),
            sigma0=0.125,
            ranker="imp",
            es="cma_es",
            bounds=np.stack([lo, hi], axis=1),
            batch_size=4,
            seed=100 + rebuilds[0] * 1009,
        )

    emit = _rebuild(np.zeros(dim))
    for g in range(12):
        xs = emit.ask()
        # All objectives strictly below threshold_min=-0.5 -> archive stays empty and triggers restart!
        objs = np.full(len(xs), -1.5 - 0.01 * g, dtype=np.float64)
        meas = np.full((len(xs), 2), 0.999, dtype=np.float64)
        emit = _safe_archive_tell(arch, emit, xs, objs, meas, xs[0], _rebuild)
        assert len(arch) == 0
    assert rebuilds[0] >= 2, "Expected empty-archive restart to trigger at least once"
    xs_next = emit.ask()
    assert xs_next.shape == (4, dim) and np.all(np.isfinite(xs_next))


def test_nested_regret_invariant_when_v_updates():
    """Union over first_pool Q(b) and shared_seqs J(w) guarantees R_first <= R_shared even after V updates."""
    # Initially V1=0.60, V2=0.50: w0=(0.45, 0.40) wins with regret 0.15 over w1=(0.30, 0.48) regret 0.30.
    j1_sh = [0.45, 0.30]
    j2_sh = [0.40, 0.48]
    r_mid, idx_mid = compute_minimax_regret_from_matrix(0.60, 0.50, np.array(j1_sh), np.array(j2_sh))
    assert idx_mid == 0 and abs(r_mid - 0.15) < 1e-9

    # Step 3 raises V2 to 0.85! Now w1=(0.30, 0.48) has regret max(0.30, 0.37)=0.37 < w0 regret 0.45!
    # A first_pool that only contained w0[0] gives q=(0.45, 0.40) -> regret 0.45 > 0.37 (the v3 crash!).
    q1_vals = [0.45]
    q2_vals = [0.40]
    r_shared, _ = compute_minimax_regret_from_matrix(0.60, 0.85, np.array(j1_sh), np.array(j2_sh))
    r_bad, _ = compute_minimax_regret_from_matrix(0.60, 0.85, np.array(q1_vals), np.array(q2_vals))
    assert r_bad > r_shared  # reproduces the exact bug!

    r_fixed, _ = compute_minimax_regret_from_matrix(
        0.60, 0.85, np.array(q1_vals + j1_sh), np.array(q2_vals + j2_sh)
    )
    assert r_fixed <= r_shared + 1e-12
    assert abs(r_fixed - 0.37) < 1e-9
