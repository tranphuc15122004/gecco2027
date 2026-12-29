"""Unit & integration tests for Idea A (CF-ParetoVision)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from pilots.common.cache import StrictRevealCache
from pilots.idea_a.datasets import (
    ActiveVisionSample,
    build_synthetic_active_vision,
    extract_hrbench_view,
    extract_pano_view,
    image_content_scene_id,
    parse_panoenv_question,
    split_by_scene,
)
from pilots.idea_a.shared_tree_emo import (
    ObservationTreeEnv,
    evaluate_policies_on_split,
    evaluate_static_and_oracle_baselines,
    obs_node_key,
    run_es_linear_policy,
    run_mo_racing_baseline,
    run_shared_tree_emo,
    run_vanilla_nsga2_no_sharing,
    run_weighted_sum_ga,
)
from pilots.idea_a.stgp import mutate_program, random_program, subtree_crossover
from pilots.idea_a.world_model import BeliefTransition, CounterfactualWorldModelEnsemble


def test_view_extractors_and_scene_split() -> None:
    rng = np.random.default_rng(0)
    erp = Image.fromarray(rng.integers(0, 255, (128, 256, 3), dtype=np.uint8), mode="RGB")
    v0, _ = extract_pano_view(erp, (), out_size=64)
    v2, hint = extract_pano_view(erp, (0, 2), out_size=64)
    assert v0.size == (64, 64) and v2.width > v0.width and "tilt-up" in hint

    hi = Image.fromarray(rng.integers(0, 255, (512, 512, 3), dtype=np.uint8), mode="RGB")
    c0, _ = extract_hrbench_view(hi, (), thumb_size=64, crop_size=96)
    c2, chint = extract_hrbench_view(hi, (1, 3), thumb_size=64, crop_size=96)
    assert c0.size == (64, 64) and c2.width > c0.width and "top-right" in chint

    samples, _ = build_synthetic_active_vision(n_questions=36, seed=0)
    tr, va, te = split_by_scene(samples, seed=0)
    assert set(s.scene_id for s in tr).isdisjoint(s.scene_id for s in va)
    assert set(s.scene_id for s in tr).isdisjoint(s.scene_id for s in te)
    assert set(s.scene_id for s in va).isdisjoint(s.scene_id for s in te)


def test_world_model_and_stgp_type_safety() -> None:
    rng = np.random.default_rng(1)
    trs = []
    for _ in range(40):
        a = int(rng.integers(0, 4))
        emb = rng.normal(0.0, 0.2, size=8)
        emb[a] += 1.5
        p0 = np.array([0.4, 0.3, 0.2, 0.1])
        p1 = np.array([0.05, 0.05, 0.05, 0.85]) if a == 0 else np.array([0.3, 0.3, 0.2, 0.2])
        trs.append(BeliefTransition(emb, p0, 1.2, 0, a, p1, 0.5, int(a == 0)))
    wm = CounterfactualWorldModelEnsemble(n_members=3, seed=0)
    wm.fit(trs)
    assert wm.is_fitted
    cal = wm.calibration_metrics(trs)
    assert 0.0 <= cal["brier_score"] <= 1.0 and cal["flip_auroc"] >= 0.6

    p1 = random_program(rng, max_depth=5)
    p2 = random_program(rng, max_depth=5)
    child = subtree_crossover(p1, p2, rng, max_depth=6)
    mut = mutate_program(child, rng, max_depth=6)
    assert mut.depth() <= 6
    ctx = {
        "entropy_now": 0.9, "top2_margin": 0.1, "max_prob": 0.4,
        "step_t": 0.0, "tokens_ratio": 0.2, "budget_rem": 2.0, "cost_next": 0.35,
        "can_step": True, "has_budget": True,
        "spatial_prior": np.ones(4), "unvisited_mask": np.ones(4),
        "wm_flip_prob": np.array([0.1, 0.8, 0.2, 0.1]),
        "wm_info_gain": np.array([0.1, 0.7, 0.2, 0.1]),
        "wm_epistemic": np.array([0.1, 0.2, 0.3, 0.1]),
    }
    act = mut.evaluate(ctx)
    assert act is None or (0 <= act < 4)


def test_shared_tree_anti_leakage_and_pipeline() -> None:
    samples, tree = build_synthetic_active_vision(n_questions=36, seed=0)
    backing = {obs_node_key(sid, p): v for (sid, p), v in tree.items()}
    tr, va, te = split_by_scene(samples, seed=0)

    stat = evaluate_static_and_oracle_baselines(te, backing)
    assert stat["oracle_headroom_pp"] > 10.0

    sc = StrictRevealCache(backing)
    res = run_shared_tree_emo(ObservationTreeEnv(tr, sc), tr, query_budget=60, pop_size=8, generations=3, seed=0)
    # Strict query ceiling honored!
    assert res["queries_used"] <= 60
    assert len(res["pareto_programs"]) >= 1
    ev = evaluate_policies_on_split(res["pareto_programs"], te, backing, res["world_model"])
    assert 0.0 <= ev["hv"] <= 1.0

    sc_v = StrictRevealCache(backing)
    res_v = run_vanilla_nsga2_no_sharing(ObservationTreeEnv(tr, sc_v), tr, query_budget=60, pop_size=8, generations=3, seed=0)
    assert res_v["queries_used"] <= 60


def test_panoenv_parser_all_subcategories() -> None:
    objs = [
        {"label": "grass"},
        {"label": "pipe"},
        {"label": "truck"},
        {"label": "grass"},  # duplicate label for skip test
    ]
    # true_false
    assert parse_panoenv_question({"question_type": "true_false", "answer": "Yes"}, objs) == (["Yes", "No"], 0)
    assert parse_panoenv_question({"question_type": "true_false", "answer": "No"}, objs) == (["Yes", "No"], 1)
    # primary_view & seam_attribution (6-way)
    res_pv = parse_panoenv_question({"question_type": "multiple_choice", "sub_category": "primary_view", "answer": "Back"}, objs)
    assert res_pv == (["Front", "Back", "Left", "Right", "Top", "Bottom"], 1)
    # env_confusable_pair
    res_cp = parse_panoenv_question({
        "question_type": "multiple_choice",
        "sub_category": "env_confusable_pair",
        "question": "Which environment is a better fit for the image: AbandonedCable or Sewerage?",
        "answer": "AbandonedCable",
    }, objs)
    assert res_cp == (["AbandonedCable", "Sewerage"], 0)
    # env_mcq (4-way)
    res_mcq = parse_panoenv_question({
        "question_type": "multiple_choice",
        "sub_category": "env_mcq",
        "question": "Based on the image containing truck (boundingbox: [1, 2, 3, 4]), which fits best: ModularNeighborhoodIntExt, CarWelding, AbandonedFactory2, AbandonedCable?",
        "answer": "AbandonedCable",
    }, objs)
    assert res_mcq == (["ModularNeighborhoodIntExt", "CarWelding", "AbandonedFactory2", "AbandonedCable"], 3)
    # env_category_identification (3-way)
    res_cat = parse_panoenv_question({
        "question_type": "multiple_choice",
        "sub_category": "env_category_identification",
        "question": "To which general classification does this scene belong: Rural, Infra, Urban?",
        "answer": "Infra",
    }, objs)
    assert res_cat == (["Rural", "Infra", "Urban"], 1)
    # object comparison (volume_comparison)
    res_obj = parse_panoenv_question({
        "question_type": "multiple_choice",
        "sub_category": "volume_comparison",
        "related_object_ids": [0, 1],
        "answer": "The pipe",
    }, objs)
    assert res_obj == (["The grass", "The pipe"], 1)
    # duplicate label must return None
    assert parse_panoenv_question({
        "question_type": "multiple_choice",
        "sub_category": "volume_comparison",
        "related_object_ids": [0, 3],
        "answer": "The grass",
    }, objs) is None


def test_hrbench_image_hash_anti_leakage() -> None:
    img_a = b"identical-4k-image-bytes-abc"
    img_b = b"different-4k-image-bytes-xyz"
    img_c = b"third-4k-image-bytes-123"
    assert image_content_scene_id(img_a) == image_content_scene_id(img_a)
    assert image_content_scene_id(img_a) != image_content_scene_id(img_b)
    samples = [
        ActiveVisionSample("q1", image_content_scene_id(img_a), "hrbench_4k", "Q1", ["a", "b"], 0),
        ActiveVisionSample("q2", image_content_scene_id(img_a), "hrbench_4k", "Q2", ["a", "b"], 1),
        ActiveVisionSample("q3", image_content_scene_id(img_b), "hrbench_4k", "Q3", ["a", "b"], 0),
        ActiveVisionSample("q4", image_content_scene_id(img_c), "hrbench_4k", "Q4", ["a", "b"], 1),
    ]
    tr, va, te = split_by_scene(samples, seed=0)
    splits_of_a = {
        name for name, sp in (("tr", tr), ("va", va), ("te", te))
        if any(s.sample_id in ("q1", "q2") for s in sp)
    }
    assert len(splits_of_a) == 1
    p_prompt = ActiveVisionSample("p6", "s0", "panoenv", "Which view?", ["Front", "Back", "Left", "Right", "Top", "Bottom"], 1).format_prompt()
    assert "(F) Bottom" in p_prompt and "A/B/C/D/E/F" in p_prompt


def test_shared_tree_beats_vanilla_nsga2_and_new_baselines() -> None:
    samples, tree = build_synthetic_active_vision(n_questions=60, seed=0)
    backing = {obs_node_key(sid, p): v for (sid, p), v in tree.items()}
    tr, va, te = split_by_scene(samples, seed=0)
    budget = 240

    res_sh = run_shared_tree_emo(ObservationTreeEnv(tr, StrictRevealCache(backing)), tr, query_budget=budget, pop_size=12, generations=4, seed=0)
    ev_sh = evaluate_policies_on_split(res_sh["pareto_programs"], te, backing, res_sh["world_model"], use_wm=True)
    assert any(e.mean_depth > 0.1 for e in ev_sh["evals"]), "Expected non-trivial adaptive policies!"

    res_va = run_vanilla_nsga2_no_sharing(ObservationTreeEnv(tr, StrictRevealCache(backing)), tr, query_budget=budget, pop_size=12, generations=4, seed=0)
    ev_va = evaluate_policies_on_split(res_va["pareto_programs"], te, backing, res_va["world_model"], use_wm=False)
    assert ev_sh["hv"] > ev_va["hv"], f"Expected SharedTree HV ({ev_sh['hv']:.4f}) > Vanilla NSGA-II HV ({ev_va['hv']:.4f})"

    res_ws = run_weighted_sum_ga(ObservationTreeEnv(tr, StrictRevealCache(backing)), tr, query_budget=budget, pop_size=6, generations=3, seed=0)
    res_es = run_es_linear_policy(ObservationTreeEnv(tr, StrictRevealCache(backing)), tr, query_budget=budget, mu=3, lam=6, generations=3, seed=0)
    res_rc = run_mo_racing_baseline(ObservationTreeEnv(tr, StrictRevealCache(backing)), tr, query_budget=budget, pop_size=10, seed=0)
    assert res_ws["queries_used"] <= budget
    assert res_es["queries_used"] <= budget
    assert res_rc["queries_used"] <= budget
    assert len(res_ws["pareto_programs"]) >= 1
    assert len(res_es["pareto_programs"]) >= 1
    assert len(res_rc["pareto_programs"]) >= 1


def test_lazy_load_image_and_manifest_roundtrip(tmp_path) -> None:
    import io
    import json
    from pilots.common.cache import EvalCache
    from pilots.idea_a.run_pilot import _load_manifest, _populate_real_cache, _save_manifest, main as idea_a_main
    from pilots.common.vlm_backend import MockVLMBackend

    img = Image.new("RGB", (64, 64), (120, 40, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    p_file = tmp_path / "scene.png"
    img.save(p_file)

    s_bytes = ActiveVisionSample("sb1", "sc_a", "hrbench_4k", "Q?", ["a", "b", "c", "d"], 1, image_data=None, image_bytes=buf.getvalue())
    s_path = ActiveVisionSample("sp1", "sc_b", "panoenv", "Q?", ["Yes", "No"], 0, image_data=None, image_path=str(p_file))
    s_c = ActiveVisionSample("sp2", "sc_c", "panoenv", "Q?", ["Yes", "No"], 1, image_data=None, image_path=str(p_file))
    assert s_bytes.load_image().size == (64, 64)
    assert s_path.load_image().size == (64, 64)

    cache_db = tmp_path / "a_lazy.sqlite"
    man_path = cache_db.with_suffix(".manifest.json")
    _save_manifest(man_path, [s_bytes, s_path, s_c])
    assert len(_load_manifest(man_path)) == 3
    with EvalCache(cache_db) as cache:
        added, n_sel_nan, n_vocab_nan = _populate_real_cache([s_bytes, s_path, s_c], MockVLMBackend(0), cache, n_actions=4, max_depth=2, batch_size=4)
        assert added == 63 and n_sel_nan == 0 and n_vocab_nan == 0

    out_dir = tmp_path / "a_out"
    rc = idea_a_main([
        "--rung", "r4", "--from-cache-only",
        "--cache-path", str(cache_db),
        "--out-dir", str(out_dir),
        "--seeds", "0",
    ])
    assert rc == 0
    rep = json.loads((out_dir / "summary.json").read_text())
    assert rep["highest_green_rung"] == "R4"
