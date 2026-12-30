"""Pure CPU unit tests for Alibi-GP Gate 1 mechanism runner."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from alibi_gp.graph import FEATURES, TokenGraph
from alibi_gp.mechanism import (
    evaluate_four_arms_on_draft,
    rewire_graph_degree_preserving,
    select_preregistered_seed_pair,
)
from alibi_gp.placebo import PlaceboMatch, compute_mechanism_stats
from pilots.idea_d.tasks import TaskInstance


def _make_synthetic_graph(n: int = 24, n_ans: int = 4, n_eos: int = 2) -> TokenGraph:
    rng = np.random.default_rng(7)
    eos_mask = np.zeros(n, dtype=bool)
    eos_mask[-n_eos:] = True
    ans_mask = np.zeros(n, dtype=bool)
    ans_mask[n - n_eos - n_ans : n - n_eos] = True
    elig_mask = (~eos_mask) & (~ans_mask)
    elig_idx = [int(i) for i in np.flatnonzero(elig_mask)]

    feat_map = {k: rng.uniform(0.0, 1.0, size=n).astype(np.float32) for k in FEATURES}
    # Force top instability at nodes 0, 1, 2.
    feat_map["flip_cnt"][:] = 0.05
    feat_map["entropy"][:] = 0.1
    feat_map["hid_drift"][:] = 0.1
    feat_map["flip_cnt"][[0, 1, 2]] = 0.9
    # Make nodes 10, 11, 12 strongly connected to 0, 1, 2 in E_hid / E_lex.
    hid_both: list[list[int]] = [[] for _ in range(n)]
    lex_both: list[list[int]] = [[] for _ in range(n)]
    span_both: list[list[int]] = [[] for _ in range(n)]
    # Plant a clean clique/ring of undirected edges so Maslov-Sneppen swaps succeed.
    hid_edges = [(0, 10), (1, 11), (2, 12), (3, 13), (4, 14), (5, 15), (6, 16), (7, 17)]
    lex_edges = [(0, 11), (1, 12), (2, 10), (3, 14), (4, 15), (5, 13)]
    for u, v in hid_edges:
        if u < n and v < n and elig_mask[u] and elig_mask[v]:
            hid_both[u].append(v)
            hid_both[v].append(u)
    for u, v in lex_edges:
        if u < n and v < n and elig_mask[u] and elig_mask[v]:
            lex_both[u].append(v)
            lex_both[v].append(u)
    for i in elig_idx:
        span_both[i] = [j for j in range(max(0, i - 2), min(n, i + 3)) if j != i and elig_mask[j]]

    def _split(both):
        both_s = [sorted(set(x)) for x in both]
        up = [[j for j in nbrs if j < i] for i, nbrs in enumerate(both_s)]
        down = [[j for j in nbrs if j > i] for i, nbrs in enumerate(both_s)]
        return {"both": both_s, "upstream": up, "downstream": down}

    node_feats = np.stack([feat_map[k] for k in FEATURES], axis=-1).astype(np.float32)
    return TokenGraph(
        token_ids=list(range(100, 100 + n)),
        token_texts=[f"t{i}" for i in range(n)],
        node_features=node_feats,
        feature_map=feat_map,
        eligible_mask=elig_mask,
        answer_mask=ans_mask,
        eos_mask=eos_mask,
        adj={"E_hid": _split(hid_both), "E_lex": _split(lex_both), "E_span": _split(span_both)},
        token_categories=["alpha"] * n,
        length=n,
    )


def test_select_preregistered_seed_pair_disjoint_and_neighbor_preferring():
    g = _make_synthetic_graph()
    a1, b1, meta1 = select_preregistered_seed_pair(g, k_a=3, k_b=3)
    a2, b2, _ = select_preregistered_seed_pair(g, k_a=3, k_b=3)
    assert a1 == a2 == [0, 1, 2]
    assert b1 == b2 == [10, 11, 12]
    assert set(a1).isdisjoint(b1)
    assert all(g.eligible_mask[i] for i in a1 + b1)
    assert meta1["direct_edges_ab"] >= 6

    # Insufficient eligible pool returns empty cleanly.
    small = _make_synthetic_graph(n=10, n_ans=4, n_eos=2)
    ea, eb, em = select_preregistered_seed_pair(small, k_a=3, k_b=3)
    assert ea == [] and eb == [] and em["reason"] == "insufficient_eligible"


def test_rewire_graph_preserves_exact_degrees_and_changes_edges():
    g = _make_synthetic_graph()
    gr = rewire_graph_degree_preserving(g, seed=42, swaps_per_edge=20)
    changed = False
    for rel in ("E_hid", "E_lex"):
        orig_deg = [len(nbrs) for nbrs in g.adj[rel]["both"]]
        rew_deg = [len(nbrs) for nbrs in gr.adj[rel]["both"]]
        assert rew_deg == orig_deg
        for i, nbrs in enumerate(gr.adj[rel]["both"]):
            assert i not in nbrs  # no self-loops
            assert len(nbrs) == len(set(nbrs))  # no multi-edges
            for j in nbrs:
                assert i in gr.adj[rel]["both"][j]  # undirected symmetry
                assert g.eligible_mask[i] and g.eligible_mask[j]
            if nbrs != g.adj[rel]["both"][i]:
                changed = True
    assert changed, "Expected Maslov-Sneppen rewiring to change at least one edge"
    assert gr.adj["E_span"] == g.adj["E_span"]


class _FakeTensor:
    """Minimal torch-like tensor wrapper for CPU synthetic 4-arm algebra testing."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = np.asarray(arr)

    @property
    def shape(self):
        return self.arr.shape

    def float(self):
        return _FakeTensor(self.arr.astype(np.float32))

    def clone(self):
        return _FakeTensor(self.arr.copy())

    def __getitem__(self, key):
        if isinstance(key, tuple):
            key = tuple(k.arr if isinstance(k, _FakeTensor) else k for k in key)
        elif isinstance(key, _FakeTensor):
            key = key.arr
        return _FakeTensor(self.arr[key])

    def __setitem__(self, key, val):
        self.arr[key] = val.arr if isinstance(val, _FakeTensor) else val

    def __neg__(self):
        return _FakeTensor(-self.arr)

    def __add__(self, other):
        o = other.arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self.arr + o)

    def mean(self):
        return _FakeTensor(np.array(float(np.mean(self.arr))))

    def item(self):
        return float(self.arr.item())


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeTorch:
    long = np.int64

    @staticmethod
    def tensor(data, dtype=None, device=None):
        return _FakeTensor(np.asarray(data, dtype=dtype if dtype is not None else np.float32))

    @staticmethod
    def isfinite(x: _FakeTensor):
        return _FakeTensor(np.isfinite(x.arr))

    @staticmethod
    def all():
        return None

    @staticmethod
    def nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0):
        return _FakeTensor(np.nan_to_num(x.arr, nan=nan, posinf=posinf, neginf=neginf))

    @staticmethod
    def log_softmax(x: _FakeTensor, dim: int = -1):
        m = np.max(x.arr, axis=dim, keepdims=True)
        e = np.exp(x.arr - m)
        return _FakeTensor((x.arr - m) - np.log(np.sum(e, axis=dim, keepdims=True)))


class _FakeBoolAll(_FakeTensor):
    def all(self):
        return _FakeTensor(np.array(bool(np.all(self.arr))))


class _FakeTorch2(_FakeTorch):
    @staticmethod
    def isfinite(x: _FakeTensor):
        return _FakeBoolAll(np.isfinite(x.arr))

    @staticmethod
    def inference_mode():
        return _NoGrad()


class _SyntheticAlibiBackend:
    """Deterministic backend simulating either true epistatic alibi OR Prop-1 threshold null."""

    def __init__(self, mode: str, set_a: list[int], set_b: list[int], orig_ids: list[int], vocab: int = 200) -> None:
        self.mode = mode
        self.set_a = set(set_a)
        self.set_b = set(set_b)
        self.orig_ids = list(orig_ids)
        self.mask_token_id = 199
        self.device = "cpu"
        self._torch = _FakeTorch2()
        self.vocab = vocab

    def inference_mode(self):
        return _NoGrad()

    def _forward_logits(self, seq: _FakeTensor) -> _FakeTensor:
        bsz, slen = seq.arr.shape
        logits = np.zeros((bsz, slen, self.vocab), dtype=np.float32)
        for r in range(bsz):
            for p in range(len(self.orig_ids)):
                # Higher logit on original token when partner set is unmasked (only in alibi mode).
                is_masked_b = any(int(seq.arr[r, j]) == self.mask_token_id for j in self.set_b)
                is_masked_a = any(int(seq.arr[r, j]) == self.mask_token_id for j in self.set_a)
                boost = 0.0
                if self.mode == "alibi":
                    if p in self.set_a and not is_masked_b:
                        boost = 4.0
                    elif p in self.set_b and not is_masked_a:
                        boost = 4.0
                logits[r, p, self.orig_ids[p]] = boost
        return _FakeTensor(logits)

    def repair_batch_same_prompt(
        self, prompt_ids, canvases_ids, mask_bools, repair_steps=12, order_temps=None,
        seeds=None, token_temps=None, batch_size=8,
    ):
        out = []
        for canvas, mask in zip(canvases_ids, mask_bools):
            masked_a = all(mask[i] for i in self.set_a)
            masked_b = all(mask[i] for i in self.set_b)
            ids = list(canvas)
            if self.mode == "alibi":
                # AB dissolves alibi -> fixes both A & B and answers #### 42.
                if masked_a and masked_b:
                    for i in self.set_a | self.set_b:
                        ids[i] = 1  # changed away from orig
                    txt = "fixed #### 42"
                else:
                    # Single-set mask reconstructs original erroneous tokens!
                    txt = "wrong #### 99"
            elif self.mode == "prop1":
                # Additive threshold null: masking A always fixes A (independent of B), and vice versa.
                if masked_a:
                    for i in self.set_a:
                        ids[i] = 1
                if masked_b:
                    for i in self.set_b:
                        ids[i] = 1
                txt = "fixed #### 42" if (masked_a and masked_b) else "wrong #### 99"
            else:
                raise ValueError(self.mode)
            out.append({"token_ids": ids, "text": txt, "nfe": repair_steps, "has_nan": False})
        return out


def test_four_arm_algebra_distinguishes_alibi_from_prop1_null():
    g = _make_synthetic_graph()
    task = TaskInstance("gsm8k_0001", "gsm8k", "q", {"gold": "42"})
    a, b, _ = select_preregistered_seed_pair(g, k_a=3, k_b=3)
    pm = PlaceboMatch(matched=True, a0=[3, 4, 5], b0=[6, 7, 8], reason="ok")
    draft = {"prompt_ids": [], "token_ids": list(g.token_ids)}

    b_alibi = _SyntheticAlibiBackend("alibi", a, b, g.token_ids)
    r_alibi = evaluate_four_arms_on_draft(b_alibi, task, draft, g, a, b, pm, s_rep=4)
    assert math.isclose(r_alibi["I"], 1.0)
    assert math.isclose(r_alibi["D_ab_exact"], 1.0)
    assert math.isclose(r_alibi["D_ba_exact"], 1.0)
    assert math.isclose(r_alibi["D_min_exact"], 1.0)
    assert r_alibi["D_ab_nll"] > 0.5 and r_alibi["D_ba_nll"] > 0.5

    b_prop1 = _SyntheticAlibiBackend("prop1", a, b, g.token_ids)
    r_prop1 = evaluate_four_arms_on_draft(b_prop1, task, draft, g, a, b, pm, s_rep=4)
    assert math.isclose(r_prop1["I"], 1.0)  # Prop 1 fooler gives I=+1!
    assert math.isclose(r_prop1["D_ab_exact"], 0.0)
    assert math.isclose(r_prop1["D_ba_exact"], 0.0)
    assert math.isclose(r_prop1["D_min_exact"], 0.0)
    assert math.isclose(r_prop1["D_ab_nll"], 0.0, abs_tol=1e-6)
    assert math.isclose(r_prop1["D_ba_nll"], 0.0, abs_tol=1e-6)

    stats = compute_mechanism_stats(
        [r_alibi["I"], r_prop1["I"]],
        [r_alibi["D_ab_exact"], r_prop1["D_ab_exact"]],
        [r_alibi["D_ba_exact"], r_prop1["D_ba_exact"]],
        question_ids=["q1", "q2"],
        strata=["gsm8k", "gsm8k"],
        n_boot=200,
        seed=0,
    )
    assert math.isclose(stats["I_mean"], 1.0)
    assert math.isclose(stats["D_min_mean"], 0.5)


def test_bundled_splits_countdown_auto_tail_and_merge_caches(tmp_path):
    import json
    from pathlib import Path
    from alibi_gp.graph import build_token_graph
    from alibi_gp.mechanism import _resolve_answer_tail_len, merge_mechanism_caches
    from pilots.idea_d.tasks import load_alibi_split

    # 1. Bundled splits inside src/alibi_gp/data/splits/ work with zero data_cache dependency.
    bundled_dir = Path(__file__).resolve().parents[1] / "src" / "alibi_gp" / "data" / "splits"
    for dom in ("gsm8k", "countdown4", "math"):
        rows = load_alibi_split(dom, "train", splits_dir=bundled_dir, n_limit=3)
        assert len(rows) == 3

    # 2. Countdown-4 auto answer_tail_len=0 preserves short arithmetic expression tokens as eligible.
    assert _resolve_answer_tail_len("countdown4", -1) == 0
    assert _resolve_answer_tail_len("gsm8k", -1) == 16
    assert _resolve_answer_tail_len("math", -1) == 16
    toks = [1, 2, 3, 4, 5, 6, 7, 8] + [99] * 8
    g_c4 = build_token_graph(
        toks,
        lambda ids: "x" if ids[0] != 99 else "",
        trajectory=None,
        answer_tail_len=_resolve_answer_tail_len("countdown4", -1),
        special_token_ids=[99],
    )
    assert int(g_c4.eligible_mask.sum()) == 8
    assert int(g_c4.answer_mask.sum()) == 0

    # 3. merge_mechanism_caches pools parallel single-domain caches cleanly.
    c1 = tmp_path / "gsm8k_mech.json"
    c2 = tmp_path / "math_mech.json"
    base_row = {
        "I": 0.25, "D_ab_exact": 0.5, "D_ba_exact": 0.5, "D_min_exact": 0.5,
        "D_ab_tok": 0.2, "D_ba_tok": 0.2, "D_min_tok": 0.2,
        "D_ab_nll": 0.1, "D_ba_nll": 0.1, "D_min_nll": 0.1,
        "smd_pos": 0.1, "smd_conf": 0.1, "smd_rev": 0.1,
    }
    for path, dom in ((c1, "gsm8k"), (c2, "math")):
        payload = {
            "model_id": "test-model",
            "precision": "fp16",
            "config": {"k_a": 3, "k_b": 3, "s_rep": 16, "gen_len": 128, "draft_steps": 32, "repair_steps": 12, "caliper": 1, "answer_tail_len": -1},
            "wall_clock_s": 12.5,
            "summary": {
                "domain": dom, "n_scanned": 4, "base_draft_acc": 0.5, "caliper_coverage": 0.75,
                "excluded_acc": 0.5, "n_wrong_eval": 2, "n_correct_eval": 2, "n_rewired_matched": 2, "n_nan_total": 0,
            },
            "wrong": [{**base_row, "task_id": f"{dom}_w{i}", "domain": dom} for i in range(2)],
            "correct": [{**base_row, "I": 0.0, "D_ab_exact": 0.0, "D_ba_exact": 0.0, "D_min_exact": 0.0, "task_id": f"{dom}_c{i}", "domain": dom} for i in range(2)],
            "rewired_wrong": [{**base_row, "I": 0.0, "D_ab_exact": 0.0, "D_ba_exact": 0.0, "D_min_exact": 0.0, "task_id": f"{dom}_w{i}", "domain": dom} for i in range(2)],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
    merged = merge_mechanism_caches([c1, c2], out_dir=tmp_path, out_prefix="merged_test", n_boot=200, seed=0)
    assert merged["gate1_verdict"]["pass"] is True
    assert merged["pooled"]["exact"]["wrong"]["n_clusters"] == 4
    assert (tmp_path / "merged_test.md").exists()
