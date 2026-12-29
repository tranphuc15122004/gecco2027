"""Unit tests for MO-EvoTeam (factorial bank, verifier-free Vote@K, DPP, NSGA-II, pipeline)."""

from __future__ import annotations

import json

import numpy as np

from pilots.idea_d.eval_mo_evoteam import main as eval_main
from pilots.idea_d.evo_team import (
    antithetic_factorial_team,
    build_factorial_policy_bank,
    build_spectral_qd_kernel,
    dpp_k_team,
    encode_answer_matrix,
    plurality_vote_metrics,
    run_mo_evoteam_nsga2,
    run_random_pareto_search,
    run_scalarized_so_sweep,
    vectorized_team_metrics,
    zscore_conf_matrix,
)
from pilots.idea_d.extract_bank import main as extract_main
from pilots.idea_d.tasks import (
    extract_canonical_answer,
    format_sudoku_grid,
    generate_countdown_3,
    generate_sudoku_4x4,
    TaskInstance,
)


def test_verifier_free_canonical_answer_extractor() -> None:
    s_task = generate_sudoku_4x4(n=1, n_blanks=9, seed=0, task_type="sudoku_hard")[0]
    sol = format_sudoku_grid(np.array(s_task.answer_meta["solution"]))
    ext = extract_canonical_answer(s_task, f"Solution:\n{sol}\n")
    assert len(ext) == 16 and ext.isdigit()
    # Wrong grid still extracts canonically (verifier-free!).
    wrong_ext = extract_canonical_answer(s_task, "1 1 1 1\n2 2 2 2\n3 3 3 3\n4 4 4 4")
    assert wrong_ext == "1111222233334444"
    assert extract_canonical_answer(s_task, "too short 1 2") == "__INVALID__"

    c_task = generate_countdown_3(n=1, seed=0)[0]
    assert extract_canonical_answer(c_task, "Expression: (2 + 3) * 4 = 20") == "(2+3)*4"
    # Even wrong numbers extract cleanly without checking puzzle constraints.
    assert extract_canonical_answer(c_task, "9 + 9") == "9+9"
    assert extract_canonical_answer(c_task, "__import__('os').system('x')") == "__INVALID__"

    g_task = TaskInstance("gsm8k_0", "gsm8k", "Q", {"gold": "42"})
    assert extract_canonical_answer(g_task, "Steps... #### 42.0") == "42"
    assert extract_canonical_answer(g_task, "So the answer is 1,234") == "1234"
    assert extract_canonical_answer(g_task, "no numbers here") == "__INVALID__"


def test_factorial_bank_plurality_vote_dpp_and_nsga2() -> None:
    pols = build_factorial_policy_bank(gen_len=64)
    assert len(pols) == 24
    assert len({p["policy_name"] for p in pols}) == 24
    assert {p["score_mode"] for p in pols} == {"confidence", "margin", "neg_entropy"}
    assert {p["prior_name"] for p in pols} == {"uniform", "ltr", "center_out", "second_half"}
    assert {p["order_temp"] for p in pols} == {0.0, 0.25}
    assert all(len(p["order_bias"]) == 64 for p in pols)

    # Plurality vote: 2 matching correct beat 2 DISTINCT wrong answers!
    corr = np.array([[1, 1, 0, 0], [0, 1, 0, 0]], dtype=np.int32)
    ans = [["42", "42", "10", "11"], ["1", "2", "3", "4"]]
    conf = np.array([[0.8, 0.8, 0.9, 0.9], [0.5, 0.95, 0.4, 0.4]], dtype=np.float32)
    vm = plurality_vote_metrics((0, 1, 2, 3), corr, ans, conf)
    assert vm["pass_at_k"] == 1.0
    # Task 0: "42" wins plurality (2 vs 1 vs 1) -> correct.
    # Task 1: 4-way tie -> highest conf "2" wins -> correct.
    assert vm["vote_at_k"] == 1.0
    assert vm["tie_rate"] == 0.5

    anti = antithetic_factorial_team(pols, k=4)
    assert len(anti) == 4 and len(set(anti)) == 4
    assert {pols[j]["score_mode"] for j in anti} == {"confidence", "margin", "neg_entropy"}

    rng = np.random.default_rng(0)
    mat = np.zeros((32, 24), dtype=np.int32)
    ans_mat = []
    for i in range(32):
        fam = i % 4
        row = []
        for j in range(24):
            ok = int((j % 4) == fam and rng.random() < 0.85)
            mat[i, j] = ok
            row.append("GOLD" if ok else f"W{j % 6}")
        ans_mat.append(row)

    dpp = dpp_k_team(mat, k=4)
    assert len(dpp) == 4 and len(set(dpp)) == 4

    mo = run_mo_evoteam_nsga2(mat, ans_mat, pols, k=4, pop_size=24, generations=20, seed=0)
    assert len(mo["pareto_teams"]) >= 1
    assert len(mo["knee_team"]) == 4 and len(mo["cov_team"]) == 4 and len(mo["vote_team"]) == 4


def test_extract_bank_and_eval_mo_evoteam_end_to_end(tmp_path) -> None:
    banks_dir = tmp_path / "banks"
    out_dir = tmp_path / "eval"
    # R2 cal mock
    rc_cal = extract_main([
        "--mock", "--domain", "sudoku_hard", "--gen-len", "16", "--gen-steps", "4",
        "--r2-cal-only", "--out-dir", str(tmp_path / "r2"),
    ])
    assert rc_cal == 0
    assert (tmp_path / "r2" / "r2_cal_sudoku_hard.json").exists()

    # Full mock bank extraction for 2 domains (small N)
    for dom in ("sudoku_hard", "countdown3"):
        rc = extract_main([
            "--mock", "--domain", dom, "--n-tasks", "8",
            "--gen-len", "16", "--gen-steps", "4", "--ose-draws", "8",
            "--out-dir", str(banks_dir),
        ])
        assert rc == 0
        assert (banks_dir / f"bank_mock_{dom}.json").exists()

    # Copy mock banks as pseudo-llada & pseudo-dream to test full cross-model + LODO pipeline.
    import shutil
    for dom in ("sudoku_hard", "countdown3"):
        shutil.copy(banks_dir / f"bank_mock_{dom}.json", banks_dir / f"bank_llada_{dom}.json")
        shutil.copy(banks_dir / f"bank_mock_{dom}.json", banks_dir / f"bank_dream_{dom}.json")

    rc_ev = eval_main([
        "--banks-dir", str(banks_dir), "--out-dir", str(out_dir),
        "--models", "llada,dream", "--domains", "sudoku_hard,countdown3",
        "--n-splits", "2", "--n-seeds", "2", "--pop-size", "16", "--generations", "12",
    ])
    assert rc_ev == 0
    res = json.loads((out_dir / "full_results.json").read_text())
    assert res["version"] == "mo_evoteam_v2"
    assert "llada" in res["in_model"] and "dream" in res["in_model"]
    comb4 = res["in_model"]["llada"]["combined_k4"]
    assert "hypervolume_3pt_test" in comb4
    assert "scalarized_sweep_k4_knee" in comb4["methods"]
    assert "random_pareto_k4_knee" in comb4["methods"]
    assert "mo_asqd_k4_knee" in comb4["methods"]
    assert "mo_v1_legacy_k4_knee" in comb4["methods"]
    assert "zvote_mean" in comb4["methods"]["mo_evoteam_k4_knee"]
    assert "subbank_ablation" in res and "llada" in res["subbank_ablation"]
    assert "llada_to_dream_combined" in res["cross_model_transfer"]
    assert (out_dir / "PAPER_TABLES_SUMMARY.md").exists()


def test_vectorized_parity_psd_kernels_and_v2_baselines() -> None:
    rng = np.random.default_rng(7)
    n_tasks, m_pol = 28, 12
    corr = (rng.random((n_tasks, m_pol)) < 0.45).astype(np.int32)
    ans = []
    for i in range(n_tasks):
        row = []
        for j in range(m_pol):
            if corr[i, j]:
                row.append("GOLD")
            else:
                pick = int(rng.integers(0, 4))
                row.append("__INVALID__" if pick == 0 else f"W{pick}")
        ans.append(row)
    conf = np.round(rng.uniform(0.5, 1.0, size=(n_tasks, m_pol)), 4).astype(np.float32)
    # Inject exact confidence tie to exercise deterministic first_pos tie-breaker.
    conf[0, :] = 0.8
    aid = encode_answer_matrix(ans)

    for team in ((0, 1, 2, 3), (2, 5, 7, 11), (1, 4, 9), (0, 3, 5, 6, 8, 10)):
        ref = plurality_vote_metrics(team, corr, ans, conf)
        got = vectorized_team_metrics(team, corr, aid, conf)
        assert abs(got["pass_at_k"] - ref["pass_at_k"]) < 1e-12
        assert abs(got["vote_at_k"] - ref["vote_at_k"]) < 1e-12
        assert abs(got["tie_rate"] - ref["tie_rate"]) < 1e-12
        assert 0.0 <= got["soft_pass_at_k"] <= got["pass_at_k"] + 1e-12
        assert 0.0 <= got["smooth_vote_at_k"] <= 1.0 + 1e-12

    # SoftPass@K monotonicity with respect to number of correct members (fixed team size).
    c_mono = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int32)
    a_mono = np.full((4, 4), 0, dtype=np.int32)
    sp_vals = [vectorized_team_metrics((0, 1, 2, 3), c_mono[i:i+1], a_mono[i:i+1])["soft_pass_at_k"] for i in range(4)]
    assert sp_vals[0] == 0.0 and sp_vals[0] < sp_vals[1] < sp_vals[2] < sp_vals[3] <= 1.0

    # Guaranteed PSD Spectral QD kernels for both alpha_wrong=0 and alpha_wrong=0.35.
    for aw in (0.0, 0.35):
        kern = build_spectral_qd_kernel(corr, aid, alpha_wrong=aw)
        assert kern.shape == (m_pol, m_pol)
        assert float(np.linalg.eigvalsh(kern).min()) > 0.0

    # Z-score standardization produces zero mean / unit std on reference.
    zc = zscore_conf_matrix(conf)
    assert np.allclose(zc.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(zc.std(axis=0), 1.0, atol=1e-4)

    # All v2 modes & fair multi-point baselines execute cleanly.
    pols = build_factorial_policy_bank(gen_len=16)[:m_pol]
    for mode, mem in (("sqd", True), ("asqd", True), ("sqd", False), ("legacy", False)):
        out = run_mo_evoteam_nsga2(
            corr, ans, pols, k=4, pop_size=16, generations=10,
            use_f3=True, use_soft_pass=(mode != "legacy"), use_smooth_vote=(mode != "legacy"),
            f3_mode=mode, use_memetic=mem, knee_3d=(mode != "legacy"),
            train_conf_mat=conf, train_ans_id_mat=aid, seed=3,
        )
        assert len(out["pareto_teams"]) >= 1
        assert len(out["knee_team"]) == 4 and len(set(out["knee_team"])) == 4
        assert out["n_evals"] > 0

    sw = run_scalarized_so_sweep(corr, aid, k=4, pop_size=12, generations=10, seed=1, train_conf_mat=conf)
    assert len(sw["pareto_teams"]) >= 1 and len(sw["knee_team"]) == 4
    rp = run_random_pareto_search(corr, aid, k=4, n_evals=120, seed=2, train_conf_mat=conf)
    assert len(rp["pareto_teams"]) >= 1 and len(rp["knee_team"]) == 4 and rp["n_evals"] == 120
    assert len(rp["cov_team"]) == 4 and len(rp["vote_team"]) == 4
    assert len(sw["cov_team"]) == 4 and len(sw["vote_team"]) == 4


def test_v3_upgrades_limits_disjoint_baselines_exact_pf_and_nb() -> None:
    from pilots.idea_d.dllm_backend import MockDiffusionBackend
    from pilots.idea_d.eval_mo_evoteam_v3 import (
        compute_amortized_breakeven,
        nadeau_bengio_ttest,
        piecewise_linear_ecm,
    )
    from pilots.idea_d.evo_team import (
        build_extended_policy_bank,
        run_exact_pareto_enum,
        select_alpha_wrong_inner_cv,
    )
    from pilots.idea_d.tasks import load_domain_tasks

    # 1. Normalized SoftPass@K exact limits: delta -> 0+ = Pass@K, delta -> 1- = mean(m_i/K)
    corr = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.int32)
    aid = np.zeros_like(corr, dtype=np.int32)
    m0 = vectorized_team_metrics((0, 1, 2, 3), corr, aid, delta=0.0)
    m1 = vectorized_team_metrics((0, 1, 2, 3), corr, aid, delta=1.0)
    assert abs(m0["soft_pass_at_k"] - 0.75) < 1e-12
    assert abs(m1["soft_pass_at_k"] - (0 + 1 + 2 + 4) / 16.0) < 1e-12

    # 2. Invalid abstentions (-1) collide positively in W_psd rather than appearing orthogonal!
    c_inv = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1], [1, 0, 1]], dtype=np.int32)
    a_inv = np.array([[-1, -1, 2], [-1, -1, 3], [-1, -1, 0], [0, 5, 0]], dtype=np.int32)
    k_no_pen = build_spectral_qd_kernel(c_inv, a_inv, alpha_wrong=0.5, penalize_invalid=False)
    k_pen = build_spectral_qd_kernel(c_inv, a_inv, alpha_wrong=0.5, penalize_invalid=True)
    assert float(np.linalg.eigvalsh(k_pen).min()) > 0.0
    # Valid-aware quality strictly lowers broken policy 0/1 diagonal vs clean policy 2.
    assert k_pen[0, 0] < k_no_pen[0, 0] and k_pen[1, 1] < k_no_pen[1, 1]

    # 3. M=48 bank is an exact superset of M=24 (indices 0..23 match 100%).
    p24 = build_factorial_policy_bank(gen_len=64)
    p48 = build_extended_policy_bank(gen_len=64)
    assert len(p48) == 48 and len({p["policy_name"] for p in p48}) == 48
    for j in range(24):
        assert p48[j]["policy_name"] == p24[j]["policy_name"]
        assert p48[j]["order_bias"] == p24[j]["order_bias"]
        assert p48[j]["policy_seed"] == p24[j]["policy_seed"]

    # 4. Disjoint confirmatory task splits have 0% prompt overlap with dev.
    for dom in ("sudoku_hard", "countdown3"):
        d_dev = load_domain_tasks(dom, n_tasks=20, split_tag="dev", seed=0)
        d_conf = load_domain_tasks(dom, n_tasks=20, split_tag="confirmatory", seed=0)
        assert len(d_conf) == 20
        assert len({t.prompt for t in d_dev} & {t.prompt for t in d_conf}) == 0

    # 5. Mock ReMDM & EB-Sampler obey nfe <= steps.
    mb = MockDiffusionBackend(seed=0)
    r_rm = mb.generate_remdm_batch("prompt", gen_len=16, steps=6, seeds=[0, 1, 2, 3])
    r_eb = mb.generate_eb_sampler_batch("prompt", gen_len=16, steps=6, seeds=[0, 1, 2, 3])
    assert len(r_rm) == 4 and all(x["nfe"] <= 6 for x in r_rm)
    assert len(r_eb) == 4 and all(x["nfe"] <= 6 for x in r_eb)

    # 6. Exact-PF enum, inner-CV alpha selection, piecewise ECM & Nadeau-Bengio t-test.
    rng = np.random.default_rng(11)
    cm = (rng.random((16, 8)) < 0.45).astype(np.int32)
    am = [["G" if cm[i, j] else f"W{j % 3}" for j in range(8)] for i in range(16)]
    aid_m = encode_answer_matrix(am)
    ex = run_exact_pareto_enum(cm, aid_m, k=4, f3_mode="sqd", penalize_invalid=True)
    assert ex["n_evals"] == 70 and len(ex["knee_team"]) == 4
    aw = select_alpha_wrong_inner_cv(cm, am, aid_m, p48[:8], k=4, candidates=(0.0, 0.35), pop_size=12, generations=8, seed=0)
    assert aw in (0.0, 0.35)

    curve = {"2": {"pass_at_k": 0.40}, "4": {"pass_at_k": 0.50}, "8": {"pass_at_k": 0.70}}
    assert abs(float(piecewise_linear_ecm(0.60, curve, "pass_at_k", 4)) - 1.5) < 1e-6
    assert piecewise_linear_ecm(0.80, curve, "pass_at_k", 4) == ">2.00x"
    nb = nadeau_bengio_ttest([0.6, 0.62, 0.61, 0.63], [0.5, 0.51, 0.52, 0.50], 75, 75)
    assert nb["mean_diff"] > 0.0 and 0.0 <= nb["p_value"] <= 1.0
    be = compute_amortized_breakeven(75, 24, 4, 8.0)
    assert be["breakeven_queries"] == 450


def test_v3_confirmatory_policy_alignment_and_k8_extra_guard() -> None:
    """Confirm M=48 dev -> M=24 conf policy slicing preserves extra_baselines and k=8 skips 4-draw extras."""
    from pilots.idea_d.eval_mo_evoteam_v3 import _slice_bank_policies, evaluate_5fold_cv, evaluate_transfer_with_tests
    from pilots.idea_d.evo_team import build_extended_policy_bank, encode_answer_matrix

    rng = np.random.default_rng(7)
    p48 = build_extended_policy_bank(gen_len=32)

    def _make_bank(n_t: int, m_p: int) -> dict:
        cm = (rng.random((n_t, m_p)) < 0.45).astype(np.int32)
        am = [["G" if cm[i, j] else f"W{j % 3}" for j in range(m_p)] for i in range(n_t)]
        cf = rng.uniform(0.5, 0.99, size=(n_t, m_p)).astype(np.float64)
        oc = (rng.random((n_t, 8)) < 0.35).astype(np.int32)
        oa = encode_answer_matrix([["G" if oc[i, j] else f"O{j}" for j in range(8)] for i in range(n_t)])
        ocf = rng.uniform(0.5, 0.99, size=(n_t, 8)).astype(np.float64)
        eb = {}
        for ek in ("ose_t10", "ose_t20", "ose_t50", "remdm_k4", "eb_sampler_k4"):
            ec = (rng.random((n_t, 4)) < 0.35).astype(np.int32)
            ea = encode_answer_matrix([["G" if ec[i, j] else f"E{j}" for j in range(4)] for i in range(n_t)])
            ecf = rng.uniform(0.5, 0.99, size=(n_t, 4)).astype(np.float64)
            eb[ek] = {"corr_mat": ec, "ans_id_mat": ea, "conf_mat": ecf}
        return {
            "policies": p48[:m_p],
            "task_domains": np.array(["sudoku_hard"] * (n_t // 2) + ["countdown3"] * (n_t - n_t // 2)),
            "task_ids": [f"t{i}" for i in range(n_t)],
            "corr_mat": cm,
            "ans_mat": am,
            "ans_id_mat": encode_answer_matrix(am),
            "conf_mat": cf,
            "ose_corr_mat": oc,
            "ose_ans_id_mat": oa,
            "ose_conf_mat": ocf,
            "extra_baselines": eb,
        }

    dev48 = _make_bank(20, 48)
    conf24 = _make_bank(16, 24)
    m_shared = min(int(dev48["corr_mat"].shape[1]), int(conf24["corr_mat"].shape[1]))
    dev_s = _slice_bank_policies(dev48, m_shared)
    conf_s = _slice_bank_policies(conf24, m_shared)
    assert dev_s["corr_mat"].shape == (20, 24)
    assert conf_s["corr_mat"].shape == (16, 24)
    assert len(dev_s["ans_mat"][0]) == 24
    assert "remdm_k4" in dev_s["extra_baselines"] and "eb_sampler_k4" in conf_s["extra_baselines"]
    assert [p["policy_name"] for p in dev_s["policies"]] == [p["policy_name"] for p in conf_s["policies"]]

    tr = evaluate_transfer_with_tests(dev_s, conf_s, k=4, seed=0)
    assert "ose_tuned_k4" in tr["methods"] and "remdm_k4" in tr["methods"] and "eb_sampler_k4" in tr["methods"]

    # k=8 must skip 4-draw extra baselines cleanly
    cv8 = evaluate_5fold_cv(dev48, k=8, n_folds=2, n_seeds=1, pop_size=12, generations=5, run_unified_cv=False, workers=1)
    for bad in ("ose_tuned_k4", "remdm_k4", "eb_sampler_k4", "ose_t10", "ose_t20", "ose_t50"):
        assert bad not in cv8["methods"]


def test_offline_gsm8k_splits_no_datasets(monkeypatch) -> None:
    """Frozen GSM8K splits must load 50 dev + 50 disjoint conf tasks with `datasets` unavailable."""
    import sys
    from pilots.idea_d.tasks import load_domain_tasks

    monkeypatch.setitem(sys.modules, "datasets", None)
    dev = load_domain_tasks("gsm8k", n_tasks=50, split_tag="dev", seed=0)
    conf = load_domain_tasks("gsm8k", n_tasks=50, split_tag="confirmatory", seed=0)
    assert len(dev) == 50 and len(conf) == 50
    assert len({t.task_id for t in dev} & {t.task_id for t in conf}) == 0
    assert len({t.prompt for t in dev} & {t.prompt for t in conf}) == 0


def test_v3_m24_slice_from_m48_and_precision_comparison(tmp_path) -> None:
    """eval_mo_evoteam_v3 --run-m24 must slice _m48 cleanly and compute FP16 vs NF4 audit."""
    import json
    from pilots.idea_d.eval_mo_evoteam_v3 import evaluate_precision_comparison, main as eval_main
    from pilots.idea_d.evo_team import build_extended_policy_bank

    rng = np.random.default_rng(19)
    p48 = build_extended_policy_bank(gen_len=32)
    pol_meta = [{k: v for k, v in p.items() if k != "order_bias"} for p in p48]
    hi_dir = tmp_path / "banks_fp16"
    nf4_dir = tmp_path / "banks_nf4"
    out_dir = tmp_path / "out_fp16"
    hi_dir.mkdir(); nf4_dir.mkdir()

    for dom in ("sudoku_hard", "countdown3"):
        n_t = 15
        c_nf4 = (rng.random((n_t, 24)) < 0.4).astype(np.int32)
        c_hi = np.zeros((n_t, 48), dtype=np.int32)
        c_hi[:, :24] = c_nf4.copy()
        c_hi[0, 0] = 1 - c_hi[0, 0]
        c_hi[:, 24:] = (rng.random((n_t, 24)) < 0.35).astype(np.int32)
        ans_nf4 = [["G" if c_nf4[i, j] else ("__INVALID__" if j == 23 else f"W{j%2}") for j in range(24)] for i in range(n_t)]
        ans_hi = [["G" if c_hi[i, j] else f"W{j%2}" for j in range(48)] for i in range(n_t)]
        oc = (rng.random((n_t, 4)) < 0.3).astype(np.int32)
        oans = [["G" if oc[i, j] else f"O{j}" for j in range(4)] for i in range(n_t)]
        ocf = rng.uniform(0.5, 0.99, (n_t, 4)).tolist()
        tids = [f"{dom}_{i}" for i in range(n_t)]
        (nf4_dir / f"bank_llada_{dom}.json").write_text(json.dumps({
            "dtype": "nf4", "task_ids": tids, "policies": pol_meta[:24],
            "corr_mat": c_nf4.tolist(), "ans_mat": ans_nf4,
            "conf_mat": rng.uniform(0.5, 0.99, (n_t, 24)).tolist(),
            "ose_corr_mat": oc.tolist(), "ose_ans_mat": oans, "ose_conf_mat": ocf,
        }))
        (hi_dir / f"bank_llada_{dom}_m48.json").write_text(json.dumps({
            "dtype": "fp16", "n_tasks": n_t, "task_ids": tids, "policies": pol_meta,
            "corr_mat": c_hi.tolist(), "ans_mat": ans_hi,
            "conf_mat": rng.uniform(0.5, 0.99, (n_t, 48)).tolist(),
            "ose_corr_mat": oc.tolist(), "ose_ans_mat": oans, "ose_conf_mat": ocf,
        }))

    pc = evaluate_precision_comparison(hi_dir, nf4_dir, ["llada"], ["sudoku_hard", "countdown3"])
    assert pc["llada"]["combined"]["n_shared"] == 30
    assert pc["llada"]["combined"]["hi_dtype"] == "fp16"
    assert pc["llada"]["combined"]["spearman_rho"] > 0.9
    assert pc["llada"]["combined"]["exact_agreement"] > 0.95
    assert pc["llada"]["combined"]["nf4_invalid"] > pc["llada"]["combined"]["hi_invalid"]
    assert "center_out_margin_t00_hi" in pc["llada"]["combined"]

    rc = eval_main([
        "--banks-dir", str(hi_dir), "--out-dir", str(out_dir),
        "--models", "llada", "--domains", "sudoku_hard,countdown3",
        "--n-seeds", "1", "--pop-size", "12", "--generations", "6",
        "--run-m24", "--compare-nf4-dir", str(nf4_dir),
    ])
    assert rc == 0
    assert (out_dir / "full_results_m24.json").exists()
    assert (out_dir / "precision_comparison_audit.json").exists()
    md = (out_dir / "PAPER_TABLES_V3_SUMMARY.md").read_text()
    assert "FP16" in md
