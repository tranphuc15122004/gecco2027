"""Exhaustive proof tests and integration tests for Idea B (CertReject-ME)."""

from __future__ import annotations

import itertools

import numpy as np

from pilots.idea_b.bounds import (
    bin_index_exact,
    cell_feasible_interval,
    check_joint_rejection,
    exact_cell_and_fitness,
    interval_distance,
    make_initial_state,
    reachable_cells_and_bounds,
)
from pilots.idea_b.cpu_domains import CPUControllerPanelDomain, SyntheticCorrelatedJudgePanel
from pilots.idea_b.map_elites import (
    run_batched_cert_reject_me,
    run_batched_exhaustive_me,
    run_cert_reject_me,
    run_dsage_surrogate_me,
    run_exhaustive_me,
    run_scalar_racing_me,
)
from pilots.idea_b.minigrid_domain import generate_minigrid_panel, random_genome, render_presentation
from pilots.idea_b.ordering import AdversarialBiasedOrderer, LearnedSurrogateOrderer, RandomOrderer


def test_exhaustive_bound_soundness_and_tightness() -> None:
    """Brute-force verify U_c(x) is BOTH sound AND strictly tight on ALL binary completions."""
    group_labels = [[0, 1, 1, 0], [1, 0, 0]]  # unbalanced sizes (4, 3), K=7
    n_bins = 3
    for obs_prefix_g0 in (0, 2, 4):
        for obs_prefix_g1 in (0, 1, 3):
            for obs_v0 in itertools.product((0, 1), repeat=obs_prefix_g0):
                for obs_v1 in itertools.product((0, 1), repeat=obs_prefix_g1):
                    st = make_initial_state(group_labels, n_bins)
                    for i, v in enumerate(obs_v0):
                        st.update(0, group_labels[0][i], v)
                    for i, v in enumerate(obs_v1):
                        st.update(1, group_labels[1][i], v)
                    bounds = dict(reachable_cells_and_bounds(st))

                    # Brute-force all completions of unobserved suffix.
                    best_per_cell: dict[tuple[int, ...], float] = {}
                    for rem_v0 in itertools.product((0, 1), repeat=4 - obs_prefix_g0):
                        for rem_v1 in itertools.product((0, 1), repeat=3 - obs_prefix_g1):
                            gv = [list(obs_v0) + list(rem_v0), list(obs_v1) + list(rem_v1)]
                            cell, fit = exact_cell_and_fitness(group_labels, gv, n_bins)
                            if cell not in best_per_cell or fit > best_per_cell[cell]:
                                best_per_cell[cell] = fit

                    assert set(bounds.keys()) == set(best_per_cell.keys()), "Reachable cell mismatch!"
                    for c, u_c in bounds.items():
                        assert abs(u_c - best_per_cell[c]) < 1e-12, f"Not tight at {c}: U={u_c} vs max={best_per_cell[c]}"


def test_numerical_example_joint_beats_scalar() -> None:
    """Verify heterogeneous cell ceilings allow joint rejection when scalar racing stalls."""
    # K=32 (16 per group, 8 pos + 8 neg each). Halfway: 2 errors, p_obs=4, n_neg=4 in each group.
    gl = [[1] * 8 + [0] * 8, [1] * 8 + [0] * 8]
    st = make_initial_state(gl, n_bins=4)
    # Group 0: 4 ones & 4 zeros, all correct (0 errors); Group 1: 1 FN + 1 FP (2 errors).
    for y, v in [(1, 1), (1, 1), (1, 1), (1, 1), (0, 0), (0, 0), (0, 0), (0, 0)]:
        st.update(0, y, v)
    for y, v in [(1, 1), (1, 1), (1, 1), (1, 0), (0, 1), (0, 0), (0, 0), (0, 0)]:
        st.update(1, y, v)
    assert st.e_obs == 2 and st.group_p_obs == [4, 4] and st.group_r == [8, 8] and st.group_n_neg == [4, 4]
    bounds = dict(reachable_cells_and_bounds(st))
    # Bin 0 is unreachable (already 4 positives); bin 3 needs k=8 => dist(4,[8,8])=4 => max_err_g=4
    assert (0, 0) not in bounds
    assert bounds[(3, 3)] == (2 + 4 + 4) / 32
    assert bounds[(2, 2)] == 18 / 32
    assert bounds[(1, 2)] == 17 / 32
    assert bounds[(1, 1)] == 16 / 32
    assert bounds[(2, 3)] == 14 / 32

    # Archive where scalar racing stalls (u_global=0.5625 > 0.45) yet joint rejects IMMEDIATELY!
    archive = {
        (2, 2): 0.58,
        (1, 2): 0.54,
        (2, 1): 0.54,
        (1, 1): 0.51,
        (1, 3): 0.45,
        (3, 1): 0.45,
        (2, 3): 0.45,
        (3, 2): 0.45,
        (3, 3): 0.45,
    }
    from pilots.idea_b.bounds import check_scalar_rejection
    assert check_scalar_rejection(st, archive) is False
    rej_joint, n_comp = check_joint_rejection(st, archive)
    assert rej_joint is True and n_comp == 0
    assert bin_index_exact(16, 16, 4) == 3
    assert cell_feasible_interval(4, 8, 16, 3, 4) == (8, 8)
    assert interval_distance(4, (7, 8)) == 3


def test_exact_archive_equivalence_across_all_orderers_and_cpu_domain() -> None:
    for panel in (
        SyntheticCorrelatedJudgePanel(K=24, n_groups=2, n_bins=4, seed=7),
        CPUControllerPanelDomain(K=24, n_bins=4, seed=3),
    ):
        gl = panel.group_labels
        ex = run_exhaustive_me(gl, panel.eval_item, n_bins=4, n_candidates=96, seed=0)
        sc = run_scalar_racing_me(gl, panel.eval_item, n_bins=4, n_candidates=96, seed=0, orderer=RandomOrderer(5), reference_history=ex["history"])
        jr = run_cert_reject_me(gl, panel.eval_item, n_bins=4, n_candidates=96, seed=0, orderer=RandomOrderer(5), reference_history=ex["history"])
        jl = run_cert_reject_me(gl, panel.eval_item, n_bins=4, n_candidates=96, seed=0, orderer=LearnedSurrogateOrderer(24, seed=0), reference_history=ex["history"])
        ja = run_cert_reject_me(gl, panel.eval_item, n_bins=4, n_candidates=96, seed=0, orderer=AdversarialBiasedOrderer(), reference_history=ex["history"])

        assert sc["exact_match_rate"] == 1.0
        assert jr["exact_match_rate"] == 1.0
        assert jl["exact_match_rate"] == 1.0
        assert ja["exact_match_rate"] == 1.0
        assert jr["total_evals"] <= sc["total_evals"] <= ex["total_evals"]

        # Smoke-check batched GPU wrapper path.
        def _batch_fn(reqs):
            return [panel.eval_item(g, gi, li) for g, gi, li in reqs]

        bat = run_batched_cert_reject_me(gl, _batch_fn, n_bins=4, n_candidates=48, batch_size=6, seed=0)
        assert bat["total_evals"] > 0 and bat["coverage"] > 0.0


def test_minigrid_panel_and_presentation_rendering() -> None:
    items = generate_minigrid_panel(("DoorKey", "LavaGap"), k_per_group=4, seed=0, frame_px=64)
    assert len(items) == 8
    assert sum(it.label for it in items) == 4
    g = random_genome(np.random.default_rng(0))
    img, prompt = render_presentation(items[0], g)
    assert img.width > 0 and img.height > 0 and "Yes" in prompt

    # Verify success vs failure final frames differ clearly (goal occupied vs untouched).
    for env_name in ("DoorKey", "LavaGap"):
        succ = [it for it in items if it.env_name == env_name and it.label == 1][0]
        fail = [it for it in items if it.env_name == env_name and it.label == 0][0]
        diff = np.mean(np.abs(np.asarray(succ.frames[-1], dtype=np.float32) - np.asarray(fail.frames[-1], dtype=np.float32)))
        assert diff > 2.0, f"{env_name} success/fail final frames look too similar (diff={diff})"


def test_dsage_and_batched_exhaustive_vs_cert_reject() -> None:
    panel = SyntheticCorrelatedJudgePanel(K=24, n_groups=2, n_bins=4, seed=11)
    gl = panel.group_labels
    ex = run_exhaustive_me(gl, panel.eval_item, n_bins=4, n_candidates=64, seed=0)
    ds = run_dsage_surrogate_me(gl, panel.eval_item, n_bins=4, n_candidates=64, eval_budget=900, seed=0, reference_archive=ex["archive"])
    assert ds["total_evals"] <= 900
    assert ds["archive_corruption_rate"] is not None and 0.0 <= ds["archive_corruption_rate"] <= 1.0

    def _batch_fn(reqs):
        return [panel.eval_item(g, gi, li) for g, gi, li in reqs]

    be = run_batched_exhaustive_me(gl, _batch_fn, n_bins=4, n_candidates=64, batch_size=8, seed=0)
    bc = run_batched_cert_reject_me(gl, _batch_fn, n_bins=4, n_candidates=64, batch_size=8, seed=0)
    assert bc["total_evals"] <= be["total_evals"]
    assert bc["coverage"] > 0.0


def test_panoenv_presentation_and_batched_exhaustive(tmp_path) -> None:
    from PIL import Image
    from pilots.idea_b.panoenv_domain import PanoEnvPanelItem, render_panoenv_presentation

    p_img = tmp_path / "erp.png"
    Image.new("RGB", (512, 256), (40, 120, 200)).save(p_img)
    it = PanoEnvPanelItem("p0", 0, "distance", "Is A closer than B?", 1, str(p_img))
    for layout in (0, 1, 2):
        g = (layout, 1, 0, 2, 1, 1, 1, layout, 0, 0)
        im, pr = render_panoenv_presentation(it, g)
        assert im.width > 0 and im.height > 0 and max(im.size) <= 672
        assert "Yes" in pr and "No" in pr and "Is A closer than B?" in pr

    panel = SyntheticCorrelatedJudgePanel(K=16, n_groups=2, n_bins=4, seed=5)
    gl = panel.group_labels
    ex1 = run_exhaustive_me(gl, panel.eval_item, n_bins=4, n_candidates=32, seed=0)
    ex2 = run_exhaustive_me(
        gl, panel.eval_item, n_bins=4, n_candidates=32, seed=0,
        eval_batch_fn=lambda reqs: [panel.eval_item(g, gi, li) for g, gi, li in reqs],
    )
    assert ex1["archive"] == ex2["archive"]
    assert ex1["total_evals"] == ex2["total_evals"]


def test_hrbench_presentation_renderer() -> None:
    import io
    from PIL import Image
    from pilots.idea_b.hrbench_domain import HRBenchPanelItem, render_hrbench_presentation

    buf = io.BytesIO()
    Image.new("RGB", (1200, 900), (60, 130, 190)).save(buf, format="PNG")
    it = HRBenchPanelItem(
        item_id="hrb_test_0",
        group_idx=0,
        category="single",
        question="What color is the sky in the upper area?",
        proposed_answer="Blue",
        label=1,
        image_bytes=buf.getvalue(),
    )
    # Cover all 4 layouts via (layout_raw, badge_i) combinations + borders/legends/templates.
    combos = [(0, 0), (1, 0), (2, 0), (2, 2)]
    for layout_raw, badge_i in combos:
        g = (layout_raw, 2, 1, 3, 2, badge_i, 1, layout_raw, 0, layout_raw % 2)
        im, pr = render_hrbench_presentation(it, g)
        assert im.width > 0 and im.height > 0 and max(im.size) <= 1024
        assert it.question in pr and it.proposed_answer in pr
        assert "Yes" in pr and "No" in pr
