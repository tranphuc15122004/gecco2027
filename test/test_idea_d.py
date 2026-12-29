"""Unit tests for Idea D (dLLM-Evo: D1 MaskCross & D2 EvoTeam)."""

from __future__ import annotations

import numpy as np

from pilots.idea_d.dllm_backend import MockDiffusionBackend
from pilots.idea_d.evo_team import (
    antithetic_order_team,
    evaluate_team_on_test,
    greedy_diversity_team,
    marginal_balance_score,
    run_evoteam_subset_ea,
)
from pilots.idea_d.mask_cross import (
    SRC_CONSENSUS,
    SRC_MASKED,
    align_and_crossover,
    compute_dual_parent_inheritance,
    run_two_parent_rescue_pilot,
    single_parent_remask_mutation,
)
from pilots.idea_d.tasks import (
    format_sudoku_grid,
    generate_countdown,
    generate_sudoku_4x4,
    verify_countdown,
    verify_sudoku_4x4,
)


def test_sudoku_and_safe_ast_countdown_verifiers() -> None:
    tasks = generate_sudoku_4x4(n=5, n_blanks=6, seed=0)
    for t in tasks:
        sol_txt = format_sudoku_grid(np.array(t.answer_meta["solution"]))
        ok, _ = verify_sudoku_4x4(t.answer_meta["puzzle"], sol_txt)
        assert ok is True
        ok_bad, _ = verify_sudoku_4x4(t.answer_meta["puzzle"], "1 1 1 1\n2 2 2 2\n3 3 3 3\n4 4 4 4")
        assert ok_bad is False

    cd = generate_countdown(n=8, seed=0)
    assert len(cd) == 8
    for t in cd:
        assert verify_countdown(t.answer_meta["numbers"], t.answer_meta["target"], t.answer_meta["example_solution"])
    # Safe AST must reject arbitrary Python calls / imports / wrong multiset!
    assert verify_countdown([1, 2, 3, 4], 10, "__import__('os').system('echo hi')") is False
    assert verify_countdown([1, 2, 3, 4], 10, "10") is False
    assert verify_countdown([1, 2, 3, 4], 10, "1 + 2 + 3 + 4") is True
    assert verify_countdown([1, 2, 3, 4], 10, "(1 + 2 + 3 + 4) = 10") is True


def test_maskcross_alignment_inheritance_and_rescue() -> None:
    pa = [10, 11, 12, 13, 10, 11, 12, 13]
    pb = [10, 11, 13, 12, 10, 12, 11, 13]
    ca = [0.9, 0.9, 0.95, 0.2, 0.9, 0.1, 0.85, 0.9]
    cb = [0.9, 0.9, 0.1, 0.8, 0.9, 0.9, 0.2, 0.9]
    canvas, m_bool, smap = align_and_crossover(pa, pb, ca, cb, mask_token_id=999, mode="positional", strategy="confidence_hybrid", keep_nonconsensus_frac=0.5)
    assert canvas[0] == 10 and smap[0] == SRC_CONSENSUS and not m_bool[0]
    assert sum(m_bool) == sum(1 for s in smap if s == SRC_MASKED)

    inh = compute_dual_parent_inheritance(canvas, pa, pb, smap)
    assert inh["frac_consensus"] > 0.4
    assert 0.0 <= inh["dual_inheritance_score"] <= 1.0

    # LCS mode check on unequal-length sequences.
    c_lcs, m_lcs, _ = align_and_crossover([1, 2, 3, 4, 5], [1, 9, 2, 3, 5], [0.5]*5, [0.5]*5, 999, mode="lcs", strategy="consensus")
    assert sum(not m for m in m_lcs) >= 3  # matches 1, 2, 3, 5

    # Matched mask-count single-parent mutation.
    mc, mm = single_parent_remask_mutation(pa, ca, mask_token_id=999, target_mask_count=3)
    assert sum(mm) == 3 and mc.count(999) == 3

    backend = MockDiffusionBackend(seed=0)
    res = run_two_parent_rescue_pilot(backend, generate_sudoku_4x4(n=6, seed=0), gen_len=16, gen_steps=4, repair_steps=2, seed=0)
    assert 0.0 <= res["maskcross_rescue_rate"] <= 1.0


def test_evoteam_subset_ea_and_baselines() -> None:
    rng = np.random.default_rng(0)
    n_tasks, m_orders = 40, 12
    # Create complementary task families interleaved across train and test splits.
    corr = np.zeros((n_tasks, m_orders), dtype=np.int32)
    for i in range(n_tasks):
        fam = i % 4
        for j in range(m_orders):
            if (j % 4) == fam:
                corr[i, j] = int(rng.random() < 0.90)
    sigs = np.linspace(0.0, 1.0, m_orders)
    out = run_evoteam_subset_ea(corr[:24], sigs, k=4, pop_size=24, generations=40, seed=0)
    assert len(out["best_team"]) == 4 and len(set(out["best_team"])) == 4
    assert out["marginal_balance"] >= 0.75
    ev = evaluate_team_on_test(tuple(out["best_team"]), corr[24:])
    assert ev["pass_at_k"] >= 0.6

    bins = np.arange(m_orders) % 4
    assert marginal_balance_score((0, 1, 2, 3), bins, n_strata=4) == 1.0
    assert len(antithetic_order_team(sigs, 4)) == 4
    assert len(greedy_diversity_team(corr[:24], 4)) == 4


def test_maskcross_cache_and_random_span_and_runner_baselines(tmp_path) -> None:
    import json
    from pilots.common.cache import EvalCache
    from pilots.idea_d.run_pilot import main as idea_d_main

    class CountingBackend(MockDiffusionBackend):
        def __init__(self) -> None:
            super().__init__(seed=0)
            self.calls = 0

        def generate_with_order(self, *args, **kwargs):
            self.calls += 1
            return super().generate_with_order(*args, **kwargs)

        def repair_masked_sequence(self, *args, **kwargs):
            self.calls += 1
            return super().repair_masked_sequence(*args, **kwargs)

    tasks = generate_sudoku_4x4(n=4, seed=0)
    db = tmp_path / "d_cache.sqlite"
    with EvalCache(db) as cache:
        b = CountingBackend()
        r1 = run_two_parent_rescue_pilot(b, tasks, gen_len=16, gen_steps=4, repair_steps=2, seed=0, cache=cache)
        assert "random_span_rescue_rate" in r1
        c1 = b.calls
        assert c1 > 0
        r2 = run_two_parent_rescue_pilot(b, tasks, gen_len=16, gen_steps=4, repair_steps=2, seed=0, cache=cache)
        assert b.calls == c1  # 100% cache hit on replay!
        assert r1 == r2

    out_dir = tmp_path / "d_out"
    rc = idea_d_main([
        "--rung", "r4", "--branch", "both", "--mock", "--tasks", "sudoku",
        "--cache-path", str(tmp_path / "d_runner.sqlite"),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    d1 = summary["primary_metrics"]["d1_maskcross"]
    d2 = summary["primary_metrics"]["d2_evoteam"]
    assert "random_span_rescue_rate" in d1
    assert "per_task_type" in d1 and "sudoku" in d1["per_task_type"]
    assert "identical_wrong_pairs" in d1 and "mean_disagree_frac" in d1
    assert "antithetic_k4_test_pass" in d2
    assert "greedy_div_k4_test_pass" in d2
    assert "topk_indiv_k4_test_pass" in d2
    assert "oracle_bank_pass_at_M" in d2 and "n_nontrivial_tasks" in d2


def test_preamble_hardened_verifiers_and_policy_bank() -> None:
    from pilots.idea_d.evo_team import best_k_indiv_team, build_order_policy_bank

    s_task = generate_sudoku_4x4(n=1, n_blanks=6, seed=7)[0]
    sol_txt = format_sudoku_grid(np.array(s_task.answer_meta["solution"]))
    preamble_txt = f"Here is the 4x4 Sudoku solution:\n{sol_txt}\nDone!"
    ok, cand = verify_sudoku_4x4(s_task.answer_meta["puzzle"], preamble_txt)
    assert ok is True and cand is not None and len(cand) == 16

    bad_preamble = f"Here is the 4x4 Sudoku:\n1 1 1 1\n2 2 2 2\n3 3 3 3\n4 4 4 4"
    ok_bad, _ = verify_sudoku_4x4(s_task.answer_meta["puzzle"], bad_preamble)
    assert ok_bad is False

    cd_task = generate_countdown(n=1, seed=7)[0]
    expr = cd_task.answer_meta["example_solution"]
    nums, tgt = cd_task.answer_meta["numbers"], cd_task.answer_meta["target"]
    assert verify_countdown(nums, tgt, f"Let's solve it.\nExpression:\n{expr} = {tgt}\n")
    assert verify_countdown(nums, tgt, f"Expression: {tgt} = {expr}")
    assert not verify_countdown(nums, tgt, "Expression:\n__import__('os').system('ls')\n")

    policies = build_order_policy_bank(n_orders=16, gen_len=48)
    assert len(policies) == 16
    assert len({p["policy_name"] for p in policies}) == 16
    assert all(len(p["order_bias"]) == 48 for p in policies)
    assert {p["score_mode"] for p in policies} == {"confidence", "margin", "neg_entropy"}
    assert len(build_order_policy_bank(n_orders=20, gen_len=16)) == 20

    mat = np.array([
        [0, 1, 0, 1, 1],
        [0, 1, 0, 0, 1],
        [1, 0, 0, 1, 1],
    ], dtype=np.int32)
    assert best_k_indiv_team(mat, 2) == (1, 4)


def test_batched_unmask_parity_and_r2_calibration(tmp_path) -> None:
    import json
    from types import SimpleNamespace
    import torch
    from pilots.idea_d.dllm_backend import MaskedDiffusionBackend
    from pilots.idea_d.evo_team import build_order_policy_bank
    from pilots.idea_d.run_pilot import main as idea_d_main

    # Mock backend batch parity.
    mock = MockDiffusionBackend(seed=3)
    p = "Solve 4x4 Sudoku:"
    seeds = [10, 11, 12, 13]
    ots = [0.0, 0.12, 0.25, 0.35]
    pols = build_order_policy_bank(4, 16)
    singles = [
        mock.generate_with_order(
            p, gen_len=16, steps=6, order_temp=ots[i], seed=seeds[i],
            order_bias=pols[i]["order_bias"], score_mode=pols[i]["score_mode"],
        )
        for i in range(4)
    ]
    batched = mock.generate_batch_same_prompt(
        p, gen_len=16, steps=6, order_temps=ots, seeds=seeds,
        order_biases=[pl["order_bias"] for pl in pols],
        score_modes=[pl["score_mode"] for pl in pols],
        batch_size=2,
    )
    assert [s["token_ids"] for s in singles] == [b["token_ids"] for b in batched]

    # Real tensor MaskedDiffusionBackend._unmask_loop vs _unmask_loop_batch parity + mask suppression.
    class _ToyModel:
        def __call__(self, input_ids):
            bsz, slen = input_ids.shape
            vocab = 16
            g = torch.Generator(device=input_ids.device)
            logits = torch.zeros((bsz, slen, vocab), dtype=torch.float32, device=input_ids.device)
            for b in range(bsz):
                row_seed = int(input_ids[b].sum().item()) * 17 + 5
                g.manual_seed(row_seed)
                logits[b] = torch.randn((slen, vocab), generator=g, dtype=torch.float32)
            # Make mask_token_id=15 dominate logits to prove suppression works!
            logits[..., 15] = 100.0
            return SimpleNamespace(logits=logits)

    be = MaskedDiffusionBackend.__new__(MaskedDiffusionBackend)
    be._torch = torch
    be.device = "cpu"
    be.is_dream = False
    be.mask_token_id = 15
    be.model = _ToyModel()
    be.decode = lambda ids: " ".join(str(x) for x in ids)

    prompt_ids = [1, 2, 3, 4]
    gen_len = 12
    pol_b = build_order_policy_bank(4, gen_len)
    s_res = [
        be._unmask_loop(
            prompt_ids, [15] * gen_len, np.ones(gen_len, dtype=bool), steps=5,
            order_temp=ots[i], seed=seeds[i],
            order_bias=pol_b[i]["order_bias"], score_mode=pol_b[i]["score_mode"],
        )
        for i in range(4)
    ]
    b_res = be._unmask_loop_batch(
        prompt_ids, [[15] * gen_len] * 4, [[True] * gen_len] * 4, steps=5,
        order_temps=ots, seeds=seeds,
        order_biases=[pl["order_bias"] for pl in pol_b],
        score_modes=[pl["score_mode"] for pl in pol_b],
    )
    for sr, br in zip(s_res, b_res):
        assert sr["token_ids"] == br["token_ids"]
        assert 15 not in br["token_ids"]
        assert not br["has_nan"]
        assert np.allclose(sr["per_token_conf"], br["per_token_conf"], atol=1e-6)

    # Heterogeneous repair mask lengths in one batch.
    r_masks = [[True, False, True, False] * 3, [True] * 2 + [False] * 10]
    r_c = [[2] * gen_len, [3] * gen_len]
    rs_1 = [be.repair_masked_sequence(prompt_ids, r_c[i], r_masks[i], repair_steps=4, seed=20 + i) for i in range(2)]
    rs_b = be.repair_batch_same_prompt(prompt_ids, r_c, r_masks, repair_steps=4, seeds=[20, 21], batch_size=2)
    assert [x["token_ids"] for x in rs_1] == [x["token_ids"] for x in rs_b]
    assert [x["nfe"] for x in rs_1] == [x["nfe"] for x in rs_b]

    # R2 mock CLI emits parity and calibration diagnostics.
    r2_dir = tmp_path / "d_r2"
    rc = idea_d_main(["--rung", "r2", "--mock", "--out-dir", str(r2_dir)])
    assert rc == 0
    r2 = json.loads((r2_dir / "summary.json").read_text())
    pm = r2["primary_metrics"]
    assert pm["batch_parity_exact_token_match_frac"] == 1.0
    assert pm["batch_parity_max_conf_diff"] == 0.0
    cal = pm["calibration"]
    assert len(cal["sudoku_digit_counts"]) == 4
    assert len(cal["sample_previews"]) == 4


def test_llada_meta_init_loader_restores_init(monkeypatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace
    import transformers
    import transformers.dynamic_module_utils as dmu
    from pilots.idea_d.dllm_backend import MaskedDiffusionBackend

    seen: dict[str, object] = {}

    class _FakeLLaDAModel:
        def __init__(self, model_config, init_params=True):
            seen["init_device"] = model_config.init_device
            seen["init_params"] = init_params

    orig_init = _FakeLLaDAModel.__init__

    class _FakeLLaDALM:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen["path"] = path
            seen["kwargs"] = kwargs
            mc = SimpleNamespace(init_device="cpu")
            _FakeLLaDAModel(mc, init_params=True)
            return "fake_llada_lm"

    fake_mod = ModuleType("_fake_modeling_llada")
    fake_mod.LLaDAModel = _FakeLLaDAModel
    _FakeLLaDALM.__module__ = fake_mod.__name__
    monkeypatch.setitem(sys.modules, fake_mod.__name__, fake_mod)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(auto_map={"AutoModel": "modeling_llada.LLaDAModelLM"}),
    )
    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda *a, **kw: _FakeLLaDALM)

    be = MaskedDiffusionBackend.__new__(MaskedDiffusionBackend)
    be.resolved_path = "/fake/llada"
    model = be._load_model(
        object(), "GSAI-ML/LLaDA-8B-Instruct", True,
        {"device_map": {"": 0}, "low_cpu_mem_usage": True}, {"local_files_only": True},
    )
    assert model == "fake_llada_lm"
    assert seen["init_device"] == "meta"
    assert seen["init_params"] is False
    assert _FakeLLaDAModel.__init__ is orig_init

    # Non-4bit or non-LLaDA falls back cleanly to AutoModel.from_pretrained.
    class _FakeAuto:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return ("auto", path)

    assert be._load_model(_FakeAuto, "Dream-org/Dream-v0-Instruct-7B", True, {}, {}) == ("auto", "/fake/llada")
    assert be._load_model(_FakeAuto, "GSAI-ML/LLaDA-8B-Instruct", False, {}, {}) == ("auto", "/fake/llada")


def test_sweetspot_tasks_balanced_crossover_and_cross_model_transfer(tmp_path) -> None:
    import json
    from pilots.idea_d.evo_team import evaluate_cross_model_transfer
    from pilots.idea_d.run_pilot import main as idea_d_main
    from pilots.idea_d.tasks import generate_countdown_3, verify_task_output

    sh = generate_sudoku_4x4(n=5, n_blanks=9, seed=1, task_type="sudoku_hard")
    assert all(t.task_type == "sudoku_hard" and t.task_id.startswith("sudoku_hard_") for t in sh)
    assert all(sum(v == 0 for row in t.answer_meta["puzzle"] for v in row) == 9 for t in sh)
    for t in sh:
        assert verify_task_output(t, format_sudoku_grid(np.array(t.answer_meta["solution"])))

    c3 = generate_countdown_3(n=8, seed=1)
    assert len(c3) == 8
    for t in c3:
        assert t.task_type == "countdown3" and len(t.answer_meta["numbers"]) == 3
        assert verify_task_output(t, t.answer_meta["example_solution"])

    # Even when Parent A strictly dominates confidence everywhere, balanced crossover preserves dual inheritance >= 0.8.
    pa = [10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13]
    pb = [10, 12, 13, 11, 11, 12, 13, 10, 12, 13, 10, 11]
    ca = [0.95] * 12
    cb = [0.20] * 12
    canvas, m_bool, smap = align_and_crossover(
        pa, pb, ca, cb, mask_token_id=999, mode="positional",
        strategy="confidence_hybrid", keep_nonconsensus_frac=0.6,
    )
    inh = compute_dual_parent_inheritance(canvas, pa, pb, smap)
    assert inh["dual_inheritance_score"] >= 0.8

    # R5 mock with --d2-splits 3 writes d2_bank_matrix.json & std metrics.
    out_dir = tmp_path / "d_sweet"
    rc = idea_d_main([
        "--rung", "r5", "--branch", "both", "--mock",
        "--tasks", "sudoku_hard,countdown3",
        "--n-per-task", "6", "--n-orders", "8",
        "--gen-len", "16", "--gen-steps", "4", "--repair-steps", "2",
        "--seeds", "0", "--d2-splits", "3",
        "--cache-path", str(tmp_path / "d_sweet.sqlite"),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert "mean_dual_inheritance_all_pairs" in summary["primary_metrics"]["d1_maskcross"]
    d2 = summary["primary_metrics"]["d2_evoteam"]
    assert d2["n_splits"] == 3 and "antithetic_minus_ose4_pp" in d2
    bm = json.loads((out_dir / "d2_bank_matrix.json").read_text())
    mat = np.asarray(bm["corr_mat"], dtype=np.int32)
    sigs = np.asarray(bm["order_sigs"], dtype=np.float64)
    xfer = evaluate_cross_model_transfer(mat, mat, sigs, k=4, seeds=(0, 1))
    assert 0.0 <= xfer["evoteam_transfer_pass"] <= 1.0
    assert 0.0 <= xfer["antithetic_k4_pass"] <= 1.0
