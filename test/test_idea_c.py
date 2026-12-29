"""Unit tests for Idea C (BCS-ME)."""

from __future__ import annotations

import numpy as np

from pilots.idea_c.bcs_me import ResidualBiasGP, compare_idea_c_methods
from pilots.idea_c.synthetic_bias import (
    SyntheticBiasedLandscape,
    compute_morans_i,
    verify_proposition_1,
)


def test_proposition_1_monotonic_elite_bias_under_resampling() -> None:
    prop1 = verify_proposition_1(sigma_b=0.25, sigma_eps=0.10, k_list=(1, 8, 64, 256), n_resamples=16, n_trials=250, seed=0)
    vals = prop1["elite_bias_resampled"]
    assert vals[-1] > vals[1] > vals[0]
    assert vals[-1] > 0.45


def test_morans_i_smooth_vs_nonsmooth_and_bcs_me_comparison() -> None:
    rng = np.random.default_rng(0)
    land_s = SyntheticBiasedLandscape(n_bins=6, sigma_b=0.35, lengthscale=0.35, non_smooth=False, seed=0)
    xs = rng.uniform(0.0, 1.0, size=(120, 2))
    bs_smooth = np.array([land_s.bias(x) for x in xs])
    assert compute_morans_i(xs, bs_smooth) > 0.25

    land_ns = SyntheticBiasedLandscape(n_bins=6, sigma_b=0.35, non_smooth=True, seed=0)
    bs_ns = np.array([land_ns.bias(x) for x in xs])
    assert abs(compute_morans_i(xs, bs_ns)) < 0.25

    cands = [(x, land_s.cell(x), land_s.draft_eval(x, rng), land_s.true_fitness(x), land_s.judge_features(x)) for x in xs]
    res = compare_idea_c_methods(cands, n_cells_total=36, oracle_budget=24, tau=0.15, seed=0, draft_resample_fn=land_s.draft_eval)
    assert res["bcs_me"]["oracle_used"] <= 24
    assert res["mf_fitness_gp"]["oracle_used"] <= 24
    assert res["judge_only"]["oracle_used"] == 0
    assert 0.0 <= res["bcs_me"]["ier"] <= 1.0


def test_residual_bias_gp_fits_cleanly() -> None:
    gp = ResidualBiasGP()
    rng = np.random.default_rng(0)
    for _ in range(12):
        f = rng.uniform(0.0, 1.0, size=3)
        gp.add(f, f_tilde=0.5 + 0.3 * f[0], f_star=0.5)
    gp.fit()
    mu, sd = gp.predict(np.array([1.0, 0.5, 0.5]))
    assert mu > 0.15 and sd > 0.0


def test_4d_synthetic_landscape_illusions_and_bcs_me() -> None:
    rng = np.random.default_rng(0)
    land_s = SyntheticBiasedLandscape(n_bins=6, sigma_b=0.32, lengthscale=0.45, non_smooth=False, seed=0)
    xs = rng.uniform(0.0, 1.0, size=(320, 4))
    cands = [(x, land_s.cell(x), land_s.draft_eval(x, rng), land_s.true_fitness(x), land_s.judge_features(x)) for x in xs]
    res = compare_idea_c_methods(cands, n_cells_total=36, oracle_budget=48, tau=0.15, seed=0, draft_resample_fn=land_s.draft_eval)
    assert res["judge_only"]["ier"] >= 0.15
    assert res["resampling_extract_qd"]["ier"] >= 0.15
    assert res["bcs_me"]["ier"] < res["resampling_extract_qd"]["ier"]
    assert res["bcs_me"]["verified_qd_score"] > res["resampling_extract_qd"]["verified_qd_score"]
    # On smooth additive unit-scale bias, MF-GP (delta = f_star - rho*f_tilde) nearly matches ResidualBiasGP;
    # confirm parity within small tolerance rather than overclaiming a single-seed margin.
    assert res["bcs_me"]["verified_qd_score"] >= res["mf_fitness_gp"]["verified_qd_score"] - 0.5


def test_oracle_cache_extract_and_reload_roundtrip(tmp_path) -> None:
    from pilots.idea_c.run_pilot import main as idea_c_main

    oracle_db = tmp_path / "oracle_7b.sqlite"
    draft_db = tmp_path / "draft_3b.sqlite"
    out_dir = tmp_path / "out"
    rc1 = idea_c_main([
        "--domain", "vlm_mf",
        "--extract-oracle-cache",
        "--mock",
        "--n-candidates", "24",
        "--cache-path", str(oracle_db),
        "--out-dir", str(out_dir / "ext"),
        "--seeds", "0",
    ])
    assert rc1 == 0 and oracle_db.exists() and oracle_db.with_suffix(".jsonl").exists()

    rc2 = idea_c_main([
        "--rung", "r5",
        "--domain", "vlm_mf",
        "--mock",
        "--n-candidates", "24",
        "--oracle-cache", str(oracle_db),
        "--cache-path", str(draft_db),
        "--out-dir", str(out_dir / "run"),
        "--seeds", "0",
    ])
    assert rc2 == 0
    assert (out_dir / "run" / "summary.json").exists()
