"""Remediated Stage-0 unit & property tests for Paper 1 (Alibi-GP)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from alibi_gp.build_splits import DEFAULT_OUT_DIR, load_exposed_gsm8k_test_indices
from alibi_gp.grammar import (
    ALLOWED_K,
    MAX_DEPTH,
    MAX_TOTAL_COALITION,
    MAX_UNIQUE_NODES,
    ASTNode,
    Program,
    _contains_relational,
    evaluate_program,
    hoist_shrink,
    mutate_const,
    mutate_rewire,
    mutate_subtree,
    program_depth,
    random_program,
    subtree_crossover,
    unique_node_count,
)
from alibi_gp.graph import _categorize_token, _normalize_literal, build_token_graph
from alibi_gp.placebo import _smd, compute_mechanism_stats, match_placebos
from pilots.idea_d.dllm_backend import MockDiffusionBackend
from pilots.idea_d.tasks import TaskInstance, extract_canonical_answer, load_alibi_split, verify_countdown, verify_math, verify_task_output


def _make_mock_graph(length: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    vocab = ["42", "8", "50", "+", "=", "x2", "apple", "total", "is", "cost", "####", "50"]
    tok_ids = [int(rng.integers(0, len(vocab))) for _ in range(length)]

    def _dec(ids):
        return " ".join(vocab[i] for i in ids)

    h = rng.normal(size=(length, 16)).astype(np.float32)
    h /= np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8)
    traj = {
        "conf": rng.uniform(0.1, 0.99, size=length).astype(np.float32),
        "margin": rng.uniform(0.01, 0.95, size=length).astype(np.float32),
        "entropy": rng.uniform(0.0, 0.9, size=length).astype(np.float32),
        "rev_time": rng.uniform(0.0, 1.0, size=length).astype(np.float32),
        "flip_cnt": rng.uniform(0.0, 0.6, size=length).astype(np.float32),
        "hid_drift": rng.uniform(0.0, 0.5, size=length).astype(np.float32),
        "hid_curv": rng.uniform(0.0, 0.5, size=length).astype(np.float32),
        "final_hidden": h.astype(np.float16),
    }
    return build_token_graph(tok_ids, _dec, traj, answer_tail_len=12, k_deg=6, span_w=4)


def test_stgp_10k_closure_and_pointwise_invariant():
    rng = np.random.default_rng(42)
    graphs = [_make_mock_graph(length=44, seed=s) for s in range(4)]
    progs = []
    for i in range(10_000):
        p = random_program(rng, max_depth=4, allow_relational=True)
        assert program_depth(p) <= MAX_DEPTH
        assert unique_node_count(p) <= MAX_UNIQUE_NODES
        assert p.k_a in ALLOWED_K and p.k_b in ALLOWED_K
        g = graphs[i % len(graphs)]
        fired, set_a, set_b = evaluate_program(p, g)
        if fired:
            assert len(set_a) >= 2 and len(set_b) >= 2
            assert len(set_a) + len(set_b) <= MAX_TOTAL_COALITION
            assert not (set(set_a) & set(set_b))
            assert all(g.eligible_mask[idx] for idx in set_a + set_b)
        if i < 200:
            assert evaluate_program(p, g) == (fired, set_a, set_b)
            progs.append(p)

    # Strict pointwise-only closure across ALL variation operators (M13)!
    pw_progs = [random_program(rng, max_depth=3, allow_relational=False) for _ in range(50)]
    for j in range(300):
        p1 = pw_progs[j % len(pw_progs)]
        p2 = pw_progs[(j + 7) % len(pw_progs)]
        c = [
            subtree_crossover(p1, p2, rng, allow_relational=False),
            mutate_subtree(p1, rng, allow_relational=False),
            mutate_rewire(p1, rng, allow_relational=False),
            mutate_const(p1, rng),
            hoist_shrink(p1, rng),
        ][j % 5]
        assert not _contains_relational(c.gate)
        assert not _contains_relational(c.score_a)
        assert not _contains_relational(c.score_b)


def test_graph_identifier_eos_and_twohop_fixes():
    # M11: x2 must NOT collapse to '2' or be categorized as 'digit'!
    assert _normalize_literal("x2") == "x2" and _normalize_literal("2") == "2"
    assert _categorize_token("x2") == "alpha" and _categorize_token("42") == "digit"

    # M5 & M6: EOS tokens excluded; \boxed{...} marked as answer region!
    toks = [1, 2, 3, 4, 5, 6, 99, 99]
    txt_map = {1: "Step", 2: "2", 3: "=", 4: "\\boxed{", 5: "2", 6: "}", 99: "<EOS>"}
    g = build_token_graph(toks, lambda ids: "".join(txt_map[i] for i in ids), None, answer_tail_len=2, special_token_ids=[99])
    assert g.eos_mask[6] and g.eos_mask[7]
    assert not g.eligible_mask[6] and not g.eligible_mask[7]
    assert g.answer_mask[3] and g.answer_mask[4] and g.answer_mask[5]

    # M12: TwoHopMax must NOT let dead-end 0 beat negative genuine 2-hop values.
    from alibi_gp.grammar import _propagate

    vec = np.array([-3.0, -2.0, -5.0], dtype=np.float32)
    adj = [[1], [2], []]  # node 0 -> node 1 -> node 2 (dead end at 2)
    res = _propagate(vec, adj, mode="two_hop_max")
    assert abs(float(res[0]) - (-5.0)) < 1e-6


def test_math_verifier_and_countdown_alignment():
    assert verify_math("\\frac{3}{4}", "Thus the answer is \\boxed{\\dfrac{3}{4}}.")
    assert verify_math("0.75", "Result: \\boxed{\\frac{3}{4}}")
    assert not verify_math("42", "Unclosed \\boxed{42")
    t_math = TaskInstance("m1", "math", "p", {"gold": "1/2"})
    assert verify_task_output(t_math, "\\boxed{0.5}") is True
    assert extract_canonical_answer(t_math, "\\boxed{\\dfrac{1}{2}}") == "\\frac{1}{2}"

    # M20: Countdown verifies ONLY the first parseable expression (matching majority voting!).
    assert verify_countdown([2, 3, 4], 10, "2 + 3 + 4\n(2 * 3) + 4") is False
    assert verify_countdown([2, 3, 4], 10, "(2 * 3) + 4") is True


def test_smd_and_cluster_simultaneous_bootstrap():
    # M14: Unequal constant groups must NOT return SMD == 0.0!
    assert _smd(np.ones(5), np.zeros(5)) == float("inf")
    assert _smd(np.ones(5), np.ones(5)) == 0.0

    # P0.6: Clustered simultaneous bootstrap collapses repeated question rows!
    qids = [f"q{i // 2}" for i in range(40)]
    st = compute_mechanism_stats(
        i_vals=[0.1] * 40,
        d_ab_vals=[0.3] * 20 + [0.0] * 20,
        d_ba_vals=[0.0] * 20 + [0.3] * 20,
        question_ids=qids,
        strata=["gsm8k"] * 20 + ["math"] * 20,
        n_boot=1000,
        seed=0,
    )
    assert st["n_clusters"] == 20 and st["n_rows"] == 40
    assert abs(st["D_min_mean"] - 0.0) < 1e-9


def test_placebo_caliper1_feasible_fixture():
    # Guaranteed feasible fixture under strict caliper=1 (M15).
    toks = list(range(24))
    h = np.eye(24, dtype=np.float32)
    traj = {
        "conf": np.linspace(0.1, 0.9, 24, dtype=np.float32),
        "margin": np.linspace(0.1, 0.9, 24, dtype=np.float32),
        "entropy": np.linspace(0.1, 0.9, 24, dtype=np.float32),
        "rev_time": np.linspace(0.1, 0.9, 24, dtype=np.float32),
        "flip_cnt": np.zeros(24, dtype=np.float32),
        "hid_drift": np.zeros(24, dtype=np.float32),
        "hid_curv": np.zeros(24, dtype=np.float32),
        "final_hidden": h.astype(np.float16),
    }
    g = build_token_graph(toks, lambda ids: "42", traj, answer_tail_len=4)
    pm = match_placebos(g, [0, 1], [2, 3], n_bins=5, caliper=1)
    assert pm.matched is True
    f_set = set(int(i) for i in np.flatnonzero(g.answer_mask))
    assert not ((set([0, 1, 2, 3]) & set(pm.a0 + pm.b0)))
    assert not ((set([0, 1, 2, 3] + pm.a0 + pm.b0) & f_set))


def test_disjoint_splits_exclude_all_104_historical_ids():
    gsm_path = DEFAULT_OUT_DIR / "gsm8k.json"
    math_path = DEFAULT_OUT_DIR / "math.json"
    cd_path = DEFAULT_OUT_DIR / "countdown4.json"
    assert gsm_path.exists() and math_path.exists() and cd_path.exists()

    exposed = load_exposed_gsm8k_test_indices()
    assert len(exposed) >= 104
    gsm = json.loads(gsm_path.read_text(encoding="utf-8"))
    for r in gsm["confirmation"]:
        num = int(re.search(r"(\d+)$", r["task_id"]).group(1))
        assert num not in exposed, f"Contaminated GSM8K confirmation ID {num}!"

    names = ["train", "dev", "mechanism", "confirmation"]
    for data in (gsm, json.loads(math_path.read_text(encoding="utf-8"))):
        ids = {n: {r["task_id"] for r in data[n]} for n in names}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                assert not (ids[names[i]] & ids[names[j]])

    with pytest.raises(ValueError, match="Refusing to fall back"):
        load_alibi_split("missing_dom", "train", splits_dir=DEFAULT_OUT_DIR)
