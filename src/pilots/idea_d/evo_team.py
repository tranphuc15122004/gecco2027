"""Branch D2: EvoTeam-dLLM (Marginal-Preserving Complementary Unmasking Teams)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _eval_team(
    team: tuple[int, ...],
    correct_mat: np.ndarray,  # (N_tasks, M_orders) bool/0-1
    ans_mat: np.ndarray | None = None,  # (N_tasks, M_orders) int/str answer IDs
) -> tuple[float, float]:
    """Return (pass_at_k, majority_vote_acc) for a team of order indices."""
    sub = correct_mat[:, list(team)]
    pass_k = float(np.mean(np.any(sub > 0, axis=1)))
    if ans_mat is None:
        maj = float(np.mean(np.mean(sub, axis=1) > 0.5))
    else:
        n_tasks = correct_mat.shape[0]
        hits = 0
        for i in range(n_tasks):
            vals = [ans_mat[i, j] for j in team]
            # Majority vote; break ties deterministically with first element.
            best_v = max(vals, key=lambda v: vals.count(v))
            idx_best = vals.index(best_v)
            hits += int(sub[i, idx_best] > 0)
        maj = hits / max(1, n_tasks)
    return pass_k, maj


def marginal_balance_score(team: tuple[int, ...], order_bins: np.ndarray, n_strata: int = 4) -> float:
    """1.0 if team covers strata evenly (preserving uniform bank marginal), lower otherwise."""
    if n_strata <= 1 or len(team) == 0:
        return 1.0
    counts = np.zeros(n_strata, dtype=np.float64)
    for idx in team:
        counts[int(order_bins[idx]) % n_strata] += 1.0
    ideal = len(team) / float(n_strata)
    tv = 0.5 * float(np.sum(np.abs(counts - ideal))) / max(1.0, float(len(team)))
    return float(max(0.0, 1.0 - tv))


def build_order_policy_bank(n_orders: int, gen_len: int) -> list[dict[str, Any]]:
    """Build structured, reusable unmasking order policies that generalize across tasks."""
    idx = np.arange(max(1, gen_len), dtype=np.float64)
    t = np.linspace(0.0, 1.0, max(1, gen_len)) if gen_len > 1 else np.array([0.0], dtype=np.float64)
    zeros = np.zeros_like(t)
    patterns: list[tuple[str, np.ndarray]] = [
        ("uniform", zeros),
        ("ltr", 0.18 * (1.0 - 2.0 * t)),
        ("rtl", 0.18 * (2.0 * t - 1.0)),
        ("center_out", 0.18 * (1.0 - 4.0 * np.abs(t - 0.5))),
        ("edges_in", 0.18 * (4.0 * np.abs(t - 0.5) - 1.0)),
        ("first_half", np.where(t < 0.5, 0.18, -0.18)),
        ("second_half", np.where(t >= 0.5, 0.18, -0.18)),
        ("cos1", 0.18 * np.cos(np.pi * t)),
        ("sin1", 0.18 * (2.0 * np.sin(np.pi * t) - 1.0)),
        ("cos2", 0.18 * np.cos(2.0 * np.pi * t)),
        ("sin2", 0.18 * np.sin(2.0 * np.pi * t)),
        ("checker_even", np.where(idx % 2 == 0, 0.18, -0.18)),
        ("checker_odd", np.where(idx % 2 == 1, 0.18, -0.18)),
        ("quarter_blocks_a", np.where(((idx * 4) // max(1, gen_len)) % 2 == 0, 0.18, -0.18)),
        ("quarter_blocks_b", np.where(((idx * 4) // max(1, gen_len)) % 2 == 1, 0.18, -0.18)),
        ("mild_ltr", 0.09 * (1.0 - 2.0 * t)),
    ]
    score_modes = ("confidence", "margin", "neg_entropy")
    order_temps = (0.0, 0.12, 0.25)

    policies: list[dict[str, Any]] = []
    for j in range(n_orders):
        base_name, arr = patterns[j % len(patterns)]
        name = base_name if j < len(patterns) else f"{base_name}_{j}"
        bias = [round(float(v), 6) for v in arr[:gen_len]]
        policies.append({
            "policy_idx": int(j),
            "policy_name": name,
            "order_bias": bias,
            "score_mode": score_modes[j % len(score_modes)],
            "order_temp": float(order_temps[(j // len(score_modes)) % len(order_temps)]),
            "policy_seed": int(1000 + j),
            "sig": float(j) / max(1, n_orders - 1),
        })
    return policies


def best_k_indiv_team(correct_mat: np.ndarray, k: int) -> tuple[int, ...]:
    """Select top-k policies ranked solely by individual training accuracy."""
    accs = np.mean(correct_mat > 0, axis=0)
    top = np.argsort(-accs, kind="stable")[:min(k, correct_mat.shape[1])]
    return tuple(sorted(int(x) for x in top))


def random_k_team(m_orders: int, k: int, seed: int = 0) -> tuple[int, ...]:
    rng = np.random.default_rng(seed)
    return tuple(sorted(int(x) for x in rng.choice(m_orders, size=min(k, m_orders), replace=False)))


def antithetic_order_team(order_temps_or_scores: np.ndarray, k: int) -> tuple[int, ...]:
    """Select evenly spaced quantiles across order diversity signature."""
    order = np.argsort(order_temps_or_scores)
    idxs = np.linspace(0, len(order) - 1, num=min(k, len(order)), dtype=int)
    return tuple(sorted(int(order[i]) for i in idxs))


def greedy_diversity_team(correct_mat: np.ndarray, k: int) -> tuple[int, ...]:
    """Submodular greedy set-cover selection maximizing Pass@k on training matrix."""
    n_tasks, m = correct_mat.shape
    covered = np.zeros(n_tasks, dtype=bool)
    chosen: list[int] = []
    for _ in range(min(k, m)):
        best_j = -1
        best_gain = -1
        for j in range(m):
            if j in chosen:
                continue
            gain = int(np.sum((~covered) & (correct_mat[:, j] > 0)))
            if gain > best_gain:
                best_gain = gain
                best_j = j
        if best_j < 0:
            break
        chosen.append(best_j)
        covered |= correct_mat[:, best_j] > 0
    return tuple(sorted(chosen))


def _pairwise_disagreement(team: tuple[int, ...], correct_mat: np.ndarray) -> float:
    """Mean pairwise behavioral disagreement across team members."""
    if len(team) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for idx_a in range(len(team)):
        col_a = correct_mat[:, team[idx_a]] > 0
        for idx_b in range(idx_a + 1, len(team)):
            col_b = correct_mat[:, team[idx_b]] > 0
            total += float(np.mean(col_a != col_b))
            pairs += 1
    return total / max(1, pairs)


def run_evoteam_subset_ea(
    train_correct_mat: np.ndarray,
    order_sigs: np.ndarray,
    k: int = 4,
    pop_size: int = 36,
    generations: int = 60,
    n_strata: int = 4,
    marginal_penalty: float = 0.05,
    div_weight: float = 0.15,
    seed: int = 0,
    train_ans_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evolve a marginal-preserving complementary team of K unmasking orders on CPU."""
    rng = np.random.default_rng(seed)
    n_tasks, m = train_correct_mat.shape
    assert m >= k, f"Need at least k={k} orders in bank, got {m}"
    # Assign orders into equal-size strata based on order signature quantiles.
    ranks = np.argsort(np.argsort(order_sigs))
    order_bins = (ranks * n_strata) // max(1, m)

    def _fitness(team: tuple[int, ...]) -> float:
        pk, maj = _eval_team(team, train_correct_mat, train_ans_mat)
        bal = marginal_balance_score(team, order_bins, n_strata=n_strata)
        pair_div = _pairwise_disagreement(team, train_correct_mat)
        return 0.55 * pk + 0.25 * maj + div_weight * pair_div + marginal_penalty * bal

    def _rand_team() -> tuple[int, ...]:
        return tuple(sorted(int(x) for x in rng.choice(m, size=k, replace=False)))

    def _mutate(team: tuple[int, ...]) -> tuple[int, ...]:
        t = list(team)
        avail = [j for j in range(m) if j not in t]
        if not avail:
            return team
        pos = int(rng.integers(0, k))
        t[pos] = int(avail[int(rng.integers(0, len(avail)))])
        return tuple(sorted(t))

    def _crossover(t1: tuple[int, ...], t2: tuple[int, ...]) -> tuple[int, ...]:
        union = sorted(set(t1) | set(t2))
        pick = rng.choice(union, size=k, replace=False)
        return tuple(sorted(int(x) for x in pick))

    pop = [_rand_team() for _ in range(pop_size)]
    fits = [_fitness(t) for t in pop]

    for _ in range(generations):
        children = []
        for _ in range(pop_size):
            i1, i2 = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
            p1 = pop[i1 if fits[i1] >= fits[i2] else i2]
            i3, i4 = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
            p2 = pop[i3 if fits[i3] >= fits[i4] else i4]
            ch = _crossover(p1, p2) if rng.random() < 0.6 else p1
            if rng.random() < 0.8:
                ch = _mutate(ch)
            children.append(ch)
        comb = pop + children
        c_fits = fits + [_fitness(c) for c in children]
        order = np.argsort(-np.asarray(c_fits))[:pop_size]
        pop = [comb[int(i)] for i in order]
        fits = [c_fits[int(i)] for i in order]

    best_team = pop[0]
    pk, maj = _eval_team(best_team, train_correct_mat, train_ans_mat)
    bal = marginal_balance_score(best_team, order_bins, n_strata=n_strata)
    return {
        "best_team": list(best_team),
        "train_pass_at_k": pk,
        "train_majority_acc": maj,
        "marginal_balance": bal,
        "order_bins": order_bins.tolist(),
    }


def evaluate_team_on_test(
    team: tuple[int, ...],
    test_correct_mat: np.ndarray,
    test_ans_mat: np.ndarray | None = None,
) -> dict[str, float]:
    pk, maj = _eval_team(team, test_correct_mat, test_ans_mat)
    return {"pass_at_k": pk, "majority_acc": maj}


def evaluate_cross_model_transfer(
    src_mat: np.ndarray,
    tgt_mat: np.ndarray,
    order_sigs: np.ndarray,
    k: int = 4,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """Zero-shot transfer of policy teams selected on source model to target model."""
    m = tgt_mat.shape[1]
    evo_p, evo_m = [], []
    ose4_p, ose4_m, ose8_p = [], [], []
    for s in seeds:
        evo = run_evoteam_subset_ea(src_mat, order_sigs, k=k, pop_size=24, generations=30, seed=s)
        ev_evo = evaluate_team_on_test(tuple(evo["best_team"]), tgt_mat)
        ev_r4 = evaluate_team_on_test(random_k_team(m, k, seed=s), tgt_mat)
        ev_r8 = evaluate_team_on_test(random_k_team(m, min(k * 2, m), seed=s), tgt_mat)
        evo_p.append(ev_evo["pass_at_k"])
        evo_m.append(ev_evo["majority_acc"])
        ose4_p.append(ev_r4["pass_at_k"])
        ose4_m.append(ev_r4["majority_acc"])
        ose8_p.append(ev_r8["pass_at_k"])

    ev_topk = evaluate_team_on_test(best_k_indiv_team(src_mat, k), tgt_mat)
    ev_gdiv = evaluate_team_on_test(greedy_diversity_team(src_mat, k), tgt_mat)
    ev_anti = evaluate_team_on_test(antithetic_order_team(order_sigs, k), tgt_mat)
    return {
        "evoteam_transfer_pass": round(float(np.mean(evo_p)), 4),
        "evoteam_transfer_maj": round(float(np.mean(evo_m)), 4),
        "topk_transfer_pass": round(float(ev_topk["pass_at_k"]), 4),
        "topk_transfer_maj": round(float(ev_topk["majority_acc"]), 4),
        "greedy_div_transfer_pass": round(float(ev_gdiv["pass_at_k"]), 4),
        "greedy_div_transfer_maj": round(float(ev_gdiv["majority_acc"]), 4),
        "antithetic_k4_pass": round(float(ev_anti["pass_at_k"]), 4),
        "antithetic_k4_maj": round(float(ev_anti["majority_acc"]), 4),
        "ose_k4_pass": round(float(np.mean(ose4_p)), 4),
        "ose_k4_maj": round(float(np.mean(ose4_m)), 4),
        "ose_k8_pass": round(float(np.mean(ose8_p)), 4),
        "tgt_oracle_pass_at_M": round(float(np.mean(np.any(tgt_mat > 0, axis=1))), 4),
        "tgt_mean_single_acc": round(float(np.mean(tgt_mat > 0)), 4),
    }


# ---------------------------------------------------------------------------
# Full Paper MO-EvoTeam (Factorial M=24 Bank, Verifier-Free Vote@K, DPP, NSGA-II)
# ---------------------------------------------------------------------------

def build_factorial_policy_bank(gen_len: int) -> list[dict[str, Any]]:
    """Build M=24 full-factorial unmasking policy bank (4 priors x 3 score modes x 2 temps)."""
    t = np.linspace(0.0, 1.0, max(1, gen_len)) if gen_len > 1 else np.array([0.0], dtype=np.float64)
    priors: list[tuple[str, np.ndarray]] = [
        ("uniform", np.zeros_like(t)),
        ("ltr", 0.18 * (1.0 - 2.0 * t)),
        ("center_out", 0.18 * (1.0 - 4.0 * np.abs(t - 0.5))),
        ("second_half", np.where(t >= 0.5, 0.18, -0.18)),
    ]
    score_modes = ("confidence", "margin", "neg_entropy")
    order_temps = (0.0, 0.25)

    policies: list[dict[str, Any]] = []
    j = 0
    for p_idx, (prior_name, bias_arr) in enumerate(priors):
        bias = [round(float(v), 6) for v in bias_arr[:gen_len]]
        for m_idx, mode in enumerate(score_modes):
            for temp in order_temps:
                policies.append({
                    "policy_idx": int(j),
                    "policy_name": f"{prior_name}__{mode}__t{int(round(temp * 100)):02d}",
                    "prior_name": prior_name,
                    "score_mode": mode,
                    "order_temp": float(temp),
                    "order_bias": bias,
                    "policy_seed": int(2000 + j),
                    "stratum_mode": int(m_idx),
                    "stratum_prior": int(p_idx),
                    "sig": float(j) / 23.0,
                })
                j += 1
    return policies


def build_extended_policy_bank(gen_len: int) -> list[dict[str, Any]]:
    """Build M=48 non-enumerable superset bank (0..23 exact M=24 + high-temp + rtl/edges_in)."""
    base = build_factorial_policy_bank(gen_len=gen_len)
    t = np.linspace(0.0, 1.0, max(1, gen_len)) if gen_len > 1 else np.array([0.0], dtype=np.float64)
    base_priors: list[tuple[str, np.ndarray]] = [
        ("uniform", np.zeros_like(t)),
        ("ltr", 0.18 * (1.0 - 2.0 * t)),
        ("center_out", 0.18 * (1.0 - 4.0 * np.abs(t - 0.5))),
        ("second_half", np.where(t >= 0.5, 0.18, -0.18)),
    ]
    extra_priors: list[tuple[str, np.ndarray]] = [
        ("rtl", 0.18 * (2.0 * t - 1.0)),
        ("edges_in", 0.18 * (4.0 * np.abs(t - 0.5) - 1.0)),
    ]
    score_modes = ("confidence", "margin", "neg_entropy")
    policies = list(base)
    j = len(policies)

    # Indices 24..35: existing 4 priors x 3 score_modes x higher temp=0.40
    for p_idx, (prior_name, bias_arr) in enumerate(base_priors):
        bias = [round(float(v), 6) for v in bias_arr[:gen_len]]
        for m_idx, mode in enumerate(score_modes):
            policies.append({
                "policy_idx": int(j),
                "policy_name": f"{prior_name}__{mode}__t40",
                "prior_name": prior_name,
                "score_mode": mode,
                "order_temp": 0.40,
                "order_bias": bias,
                "policy_seed": int(2000 + j),
                "stratum_mode": int(m_idx),
                "stratum_prior": int(p_idx),
                "sig": float(j) / 47.0,
            })
            j += 1

    # Indices 36..47: 2 new priors (rtl, edges_in) x 3 score_modes x {0.0, 0.25}
    for offset, (prior_name, bias_arr) in enumerate(extra_priors):
        p_idx = 4 + offset
        bias = [round(float(v), 6) for v in bias_arr[:gen_len]]
        for m_idx, mode in enumerate(score_modes):
            for temp in (0.0, 0.25):
                policies.append({
                    "policy_idx": int(j),
                    "policy_name": f"{prior_name}__{mode}__t{int(round(temp * 100)):02d}",
                    "prior_name": prior_name,
                    "score_mode": mode,
                    "order_temp": float(temp),
                    "order_bias": bias,
                    "policy_seed": int(2000 + j),
                    "stratum_mode": int(m_idx),
                    "stratum_prior": int(p_idx),
                    "sig": float(j) / 47.0,
                })
                j += 1
    return policies


def plurality_vote_metrics(
    team: tuple[int, ...],
    correct_mat: np.ndarray,
    ans_mat: Sequence[Sequence[str]],
    conf_mat: np.ndarray | None = None,
) -> dict[str, float]:
    """True verifier-free plurality voting metrics (Pass@K, Vote@K, Tie Rate)."""
    n_tasks = int(correct_mat.shape[0])
    if n_tasks == 0 or not team:
        return {"pass_at_k": 0.0, "vote_at_k": 0.0, "tie_rate": 0.0}
    pass_hits = 0
    vote_hits = 0
    ties = 0
    for i in range(n_tasks):
        if any(correct_mat[i, j] > 0 for j in team):
            pass_hits += 1
        valid = [
            (ans_mat[i][j], int(correct_mat[i, j] > 0), float(conf_mat[i, j]) if conf_mat is not None else 1.0, pos)
            for pos, j in enumerate(team)
            if ans_mat[i][j] != "__INVALID__"
        ]
        if not valid:
            continue
        counts: dict[str, int] = {}
        conf_sum: dict[str, float] = {}
        first_pos: dict[str, int] = {}
        is_corr: dict[str, int] = {}
        for ans, c_ok, cf, pos in valid:
            counts[ans] = counts.get(ans, 0) + 1
            conf_sum[ans] = conf_sum.get(ans, 0.0) + cf
            if ans not in first_pos:
                first_pos[ans] = pos
                is_corr[ans] = c_ok
            elif c_ok:
                is_corr[ans] = 1
        max_c = max(counts.values())
        tied = [a for a, v in counts.items() if v == max_c]
        if len(tied) > 1:
            ties += 1
        winner = max(tied, key=lambda a: (conf_sum[a], -first_pos[a]))
        vote_hits += is_corr[winner]
    return {
        "pass_at_k": pass_hits / float(n_tasks),
        "vote_at_k": vote_hits / float(n_tasks),
        "tie_rate": ties / float(n_tasks),
    }


def dpp_k_team(train_corr_mat: np.ndarray, k: int, eps: float = 1e-4) -> tuple[int, ...]:
    """Greedy MAP k-DPP selection over binary correctness matrix columns."""
    arr = np.asarray(train_corr_mat, dtype=np.float64)
    m = arr.shape[1]
    k_eff = min(k, m)
    q = 0.05 + arr.mean(axis=0)
    norms = np.linalg.norm(arr, axis=0)
    sim_mat = np.eye(m, dtype=np.float64)
    for a in range(m):
        for b in range(a + 1, m):
            denom = norms[a] * norms[b]
            val = float(np.dot(arr[:, a], arr[:, b]) / denom) if denom > 0.0 else 0.0
            sim_mat[a, b] = val
            sim_mat[b, a] = val
    L = (q[:, None] * q[None, :]) * sim_mat + eps * np.eye(m, dtype=np.float64)
    chosen: list[int] = []
    for _ in range(k_eff):
        best_j, best_ld = -1, -1e18
        for j in range(m):
            if j in chosen:
                continue
            cand = chosen + [j]
            sign, ld = np.linalg.slogdet(L[np.ix_(cand, cand)])
            sc = float(ld) if sign > 0 else -1e17
            if sc > best_ld:
                best_ld = sc
                best_j = j
        if best_j < 0:
            break
        chosen.append(best_j)
    return tuple(sorted(chosen))


def antithetic_factorial_team(policies: Sequence[dict[str, Any]], k: int) -> tuple[int, ...]:
    """Deterministic label-free stratified team covering score modes, priors & temps evenly."""
    n = len(policies)
    k_eff = min(k, n)
    if k_eff == 0:
        return ()
    chosen: list[int] = []
    mode_cnt: dict[int, int] = {}
    prior_cnt: dict[int, int] = {}
    temp_cnt: dict[float, int] = {}
    for _ in range(k_eff):
        best_idx = -1
        best_key = None
        for idx, p in enumerate(policies):
            if idx in chosen:
                continue
            sm = int(p.get("stratum_mode", idx % 3))
            sp = int(p.get("stratum_prior", idx % 4))
            tp = float(p.get("order_temp", 0.0))
            # Pick policy from least-covered mode, then least-covered prior, then least-covered temp.
            key = (mode_cnt.get(sm, 0), prior_cnt.get(sp, 0), temp_cnt.get(tp, 0), idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        chosen.append(best_idx)
        p = policies[best_idx]
        sm = int(p.get("stratum_mode", best_idx % 3))
        sp = int(p.get("stratum_prior", best_idx % 4))
        tp = float(p.get("order_temp", 0.0))
        mode_cnt[sm] = mode_cnt.get(sm, 0) + 1
        prior_cnt[sp] = prior_cnt.get(sp, 0) + 1
        temp_cnt[tp] = temp_cnt.get(tp, 0) + 1
    return tuple(sorted(chosen))


def _fast_nondominated_sort(objs_min: np.ndarray) -> list[list[int]]:
    n = objs_min.shape[0]
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        le = np.all(objs_min[p] <= objs_min, axis=1)
        lt = np.any(objs_min[p] < objs_min, axis=1)
        dominated = np.flatnonzero(le & lt)
        dom_sets[p] = dominated.tolist()
        for q in dom_sets[p]:
            dom_count[q] += 1
    for p in range(n):
        if dom_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return fronts


def _crowding_distance(objs_min: np.ndarray, front: list[int]) -> dict[int, float]:
    if not front:
        return {}
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    n_obj = objs_min.shape[1]
    for m in range(n_obj):
        ordered = sorted(front, key=lambda idx: objs_min[idx, m])
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        lo = float(objs_min[ordered[0], m])
        hi = float(objs_min[ordered[-1], m])
        span = hi - lo
        if span <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            dist[ordered[pos]] += float(objs_min[ordered[pos + 1], m] - objs_min[ordered[pos - 1], m]) / span
    return dist


_TRI_PREV_CACHE: dict[int, np.ndarray] = {}


def _get_tri_prev(k: int) -> np.ndarray:
    mask = _TRI_PREV_CACHE.get(k)
    if mask is None:
        mask = np.tril(np.ones((k, k), dtype=bool), k=-1)
        _TRI_PREV_CACHE[k] = mask
    return mask


def encode_answer_matrix(ans_mat: Sequence[Sequence[str]]) -> np.ndarray:
    """Encode per-task canonical answer strings into compact (N, M) int32 IDs (-1 for __INVALID__)."""
    n_tasks = len(ans_mat)
    if n_tasks == 0:
        return np.zeros((0, 0), dtype=np.int32)
    n_pol = len(ans_mat[0])
    out = np.full((n_tasks, n_pol), -1, dtype=np.int32)
    for i in range(n_tasks):
        row = ans_mat[i]
        mapping: dict[str, int] = {}
        nxt = 0
        for j in range(n_pol):
            ans = row[j]
            if ans == "__INVALID__":
                continue
            cid = mapping.get(ans)
            if cid is None:
                cid = nxt
                mapping[ans] = nxt
                nxt += 1
            out[i, j] = cid
    return out


def zscore_conf_matrix(conf_mat: np.ndarray, ref_conf_mat: np.ndarray | None = None) -> np.ndarray:
    """Unsupervised per-policy z-score standardization of confidence scores (zero labels)."""
    arr = np.asarray(conf_mat, dtype=np.float64)
    ref = arr if ref_conf_mat is None else np.asarray(ref_conf_mat, dtype=np.float64)
    mu = ref.mean(axis=0, keepdims=True)
    sd = np.maximum(ref.std(axis=0, keepdims=True), 1e-6)
    return (arr - mu) / sd


def vectorized_team_metrics(
    team: tuple[int, ...],
    correct_mat: np.ndarray,
    ans_id_mat: np.ndarray,
    conf_mat: np.ndarray | None = None,
    delta: float | None = None,
) -> dict[str, float]:
    """Bit-exact vectorized metrics matching plurality_vote_metrics plus SoftPass@K & SmoothVote@K."""
    n_tasks = int(correct_mat.shape[0])
    if n_tasks == 0 or not team:
        return {
            "pass_at_k": 0.0,
            "soft_pass_at_k": 0.0,
            "vote_at_k": 0.0,
            "smooth_vote_at_k": 0.0,
            "tie_rate": 0.0,
        }
    idx = list(team)
    k = len(idx)
    if delta is None:
        delta = 1.0 / float(max(2, k))

    sub_c = correct_mat[:, idx] > 0
    sub_a = ans_id_mat[:, idx]
    sub_cf = np.ones((n_tasks, k), dtype=np.float64) if conf_mat is None else np.asarray(conf_mat[:, idx], dtype=np.float64)

    m_i = sub_c.sum(axis=1)
    pass_k = float(np.mean(m_i > 0))
    # Properly normalized SoftPass@K: lim_{delta->0+} = Pass@K, lim_{delta->1-} = mean_i(m_i/K).
    d_val = float(delta)
    if d_val <= 1e-12:
        soft_pass_k = pass_k
    elif d_val >= 1.0 - 1e-12:
        soft_pass_k = float(np.mean(m_i / float(k)))
    else:
        norm_denom = 1.0 - (d_val ** k)
        soft_pass_k = float(np.mean((1.0 - np.power(d_val, m_i)) / norm_denom))

    valid = sub_a >= 0
    eq = (sub_a[:, :, None] == sub_a[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    tri_prev = _get_tri_prev(k)
    has_earlier = np.any(eq & tri_prev[None, :, :], axis=2)
    is_rep = valid & (~has_earlier)

    counts = eq.sum(axis=2)
    counts_rep = np.where(is_rep, counts, 0)
    max_c = counts_rep.max(axis=1)
    has_any = max_c > 0
    is_tied_top = is_rep & (counts_rep == max_c[:, None]) & has_any[:, None]

    ans_ok = np.any(eq & sub_c[:, None, :], axis=2)
    n_tied = is_tied_top.sum(axis=1)
    tie_rate = float(np.mean(n_tied > 1))

    ok_tied = (is_tied_top & ans_ok).sum(axis=1)
    smooth_vote_k = float(np.mean(np.where(n_tied > 0, ok_tied / np.maximum(1, n_tied), 0.0)))

    conf_sum = (eq * sub_cf[:, None, :]).sum(axis=2)
    pos_eps = np.arange(k, dtype=np.float64)[None, :] * 1e-12
    score = np.where(is_tied_top, conf_sum - pos_eps, -1e18)
    win_slot = np.argmax(score, axis=1)
    vote_k = float(np.mean(ans_ok[np.arange(n_tasks), win_slot] & has_any))

    return {
        "pass_at_k": pass_k,
        "soft_pass_at_k": soft_pass_k,
        "vote_at_k": vote_k,
        "smooth_vote_at_k": smooth_vote_k,
        "tie_rate": tie_rate,
    }


def build_spectral_qd_kernel(
    train_corr_mat: np.ndarray,
    train_ans_id_mat: np.ndarray | None = None,
    alpha_wrong: float = 0.0,
    eps: float = 1e-4,
    penalize_invalid: bool = False,
) -> np.ndarray:
    """Build guaranteed-PSD (Answer-Aware) Spectral Quality-Diversity kernel L.

    When train_ans_id_mat is provided and alpha_wrong > 0, invalid abstentions
    (aid == -1) are treated as an explicit shared failure mode so broken policies
    collide positively rather than appearing orthogonal in W_psd.
    """
    arr = np.asarray(train_corr_mat > 0, dtype=np.float64)
    m = arr.shape[1]
    acc = arr.mean(axis=0)
    if penalize_invalid and train_ans_id_mat is not None:
        valid_rate = np.mean(train_ans_id_mat >= 0, axis=0)
        q = (0.05 + acc) * np.sqrt(np.clip(valid_rate, 0.0, 1.0))
    else:
        q = 0.05 + acc
    norms = np.linalg.norm(arr, axis=0)
    s_corr = np.eye(m, dtype=np.float64)
    for a in range(m):
        for b in range(a + 1, m):
            denom = norms[a] * norms[b]
            val = float(np.dot(arr[:, a], arr[:, b]) / denom) if denom > 0.0 else 0.0
            s_corr[a, b] = val
            s_corr[b, a] = val

    if alpha_wrong > 0.0 and train_ans_id_mat is not None:
        # Wrong-answer (including shared __INVALID__ == -1) collision Gram W (exact PSD).
        w_mat = np.zeros((m, m), dtype=np.float64)
        wrong_mask = train_corr_mat == 0
        for a in range(m):
            w_mat[a, a] = float(np.mean(wrong_mask[:, a]))
            for b in range(a + 1, m):
                both = wrong_mask[:, a] & wrong_mask[:, b] & (train_ans_id_mat[:, a] == train_ans_id_mat[:, b])
                val = float(np.mean(both))
                w_mat[a, b] = val
                w_mat[b, a] = val
        w_psd = w_mat + np.diag(np.maximum(0.0, 1.0 - np.diag(w_mat)))
        aw = float(min(1.0, max(0.0, alpha_wrong)))
        s_mat = (1.0 - aw) * s_corr + aw * w_psd
    else:
        s_mat = s_corr

    return (q[:, None] * q[None, :]) * s_mat + float(eps) * np.eye(m, dtype=np.float64)


def _select_front_3d(
    p_teams: list[list[int]],
    p_objs: np.ndarray,
) -> tuple[int, int, int]:
    """Select (knee, cov, vote) indices on 3D train Rank-0 Pareto front."""
    mins = p_objs.min(axis=0)
    maxs = p_objs.max(axis=0)
    spans = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
    norm = np.where(maxs > mins, (p_objs - mins) / spans, 1.0)
    d_knee = np.sqrt((1.0 - norm[:, 0]) ** 2 + (1.0 - norm[:, 1]) ** 2 + (1.0 - norm[:, 2]) ** 2)
    d_cov = np.sqrt(2.0 * (1.0 - norm[:, 0]) ** 2 + 0.5 * (1.0 - norm[:, 1]) ** 2 + 1.0 * (1.0 - norm[:, 2]) ** 2)
    d_vote = np.sqrt(0.5 * (1.0 - norm[:, 0]) ** 2 + 2.0 * (1.0 - norm[:, 1]) ** 2 + 1.0 * (1.0 - norm[:, 2]) ** 2)
    return int(np.argmin(d_knee)), int(np.argmin(d_cov)), int(np.argmin(d_vote))


def _select_front_2d(
    p_objs: Sequence[Sequence[float]],
) -> tuple[int, int, int]:
    """Select (knee, cov, vote) indices on 2D (f1, f2) train Rank-0 Pareto front."""
    p_vals = np.array([o[0] for o in p_objs], dtype=np.float64)
    v_vals = np.array([o[1] for o in p_objs], dtype=np.float64)
    p_span = max(1e-12, float(p_vals.max() - p_vals.min()))
    v_span = max(1e-12, float(v_vals.max() - v_vals.min()))
    p_norm = (p_vals - p_vals.min()) / p_span if p_vals.max() > p_vals.min() else np.ones_like(p_vals)
    v_norm = (v_vals - v_vals.min()) / v_span if v_vals.max() > v_vals.min() else np.ones_like(v_vals)
    dists = np.sqrt((1.0 - p_norm) ** 2 + (1.0 - v_norm) ** 2)
    knee_pos = int(np.argmin(dists))
    cov_pos = max(range(len(p_objs)), key=lambda idx: (p_objs[idx][0], p_objs[idx][1]))
    vote_pos = max(range(len(p_objs)), key=lambda idx: (p_objs[idx][1], p_objs[idx][0]))
    return knee_pos, cov_pos, vote_pos


def run_mo_evoteam_nsga2(
    train_corr_mat: np.ndarray,
    train_ans_mat: Sequence[Sequence[str]],
    policies: Sequence[dict[str, Any]],
    k: int = 4,
    pop_size: int = 64,
    generations: int = 100,
    div_weight: float = 0.5,
    use_f3: bool = True,
    train_conf_mat: np.ndarray | None = None,
    seed: int = 0,
    use_soft_pass: bool = True,
    use_smooth_vote: bool = True,
    f3_mode: str = "sqd",
    alpha_wrong: float = 0.0,
    use_memetic: bool = False,
    knee_3d: bool = True,
    train_ans_id_mat: np.ndarray | None = None,
    penalize_invalid: bool = False,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Fixed-cardinality Memetic NSGA-II (MO-EvoTeam v2) with legacy v1 ablation support."""
    rng = np.random.default_rng(seed)
    m = int(train_corr_mat.shape[1])
    k_eff = min(k, m)
    aid_mat = encode_answer_matrix(train_ans_mat) if train_ans_id_mat is None else train_ans_id_mat
    delta = 1.0 / float(max(2, k_eff))

    f3_kind = f3_mode.strip().lower()
    if f3_kind not in ("sqd", "asqd", "legacy"):
        raise ValueError(f"Unsupported f3_mode: {f3_mode!r}")
    eff_alpha = alpha_wrong
    if f3_kind == "asqd" and eff_alpha <= 0.0:
        eff_alpha = 0.35

    mode_bins = np.array([int(p.get("stratum_mode", j % 3)) for j, p in enumerate(policies)], dtype=int)
    prior_bins = np.array([int(p.get("stratum_prior", j % 4)) for j, p in enumerate(policies)], dtype=int)
    n_modes = int(mode_bins.max()) + 1 if mode_bins.size else 1
    n_priors = int(prior_bins.max()) + 1 if prior_bins.size else 1

    pair_dis: np.ndarray | None = None
    kernel_l: np.ndarray | None = None
    if use_f3:
        if f3_kind == "legacy":
            bmat = train_corr_mat > 0
            pair_dis = np.zeros((m, m), dtype=np.float64)
            for a in range(m):
                for b in range(a + 1, m):
                    d = float(np.mean(bmat[:, a] != bmat[:, b]))
                    pair_dis[a, b] = d
                    pair_dis[b, a] = d
        else:
            kernel_l = build_spectral_qd_kernel(
                train_corr_mat,
                train_ans_id_mat=aid_mat if (f3_kind == "asqd" or penalize_invalid) else None,
                alpha_wrong=eff_alpha if f3_kind == "asqd" else 0.0,
                penalize_invalid=penalize_invalid,
            )

    eval_memo: dict[tuple[int, ...], tuple[float, ...]] = {}

    def _eval_objs_min(team: tuple[int, ...]) -> tuple[float, ...]:
        cached = eval_memo.get(team)
        if cached is not None:
            return cached
        vm = vectorized_team_metrics(team, train_corr_mat, aid_mat, train_conf_mat, delta=delta)
        f1 = vm["soft_pass_at_k"] if use_soft_pass else vm["pass_at_k"]
        f2 = vm["smooth_vote_at_k"] if use_smooth_vote else vm["vote_at_k"]
        if use_f3:
            if f3_kind == "legacy":
                assert pair_dis is not None
                if len(team) < 2:
                    pdiv = 0.0
                else:
                    tot = 0.0
                    cnt = 0
                    for ia in range(len(team)):
                        for ib in range(ia + 1, len(team)):
                            tot += float(pair_dis[team[ia], team[ib]])
                            cnt += 1
                    pdiv = tot / max(1, cnt)
                bal_m = marginal_balance_score(team, mode_bins, n_strata=n_modes)
                bal_p = marginal_balance_score(team, prior_bins, n_strata=n_priors)
                f3 = float(div_weight) * pdiv + (1.0 - float(div_weight)) * (0.5 * bal_m + 0.5 * bal_p)
            else:
                assert kernel_l is not None
                sign, ld = np.linalg.slogdet(kernel_l[np.ix_(team, team)])
                f3 = float(ld) / float(max(1, len(team))) if sign > 0 else -20.0
            res: tuple[float, ...] = (-f1, -f2, -f3)
        else:
            res = (-f1, -f2)
        eval_memo[team] = res
        return res

    def _rand_team() -> tuple[int, ...]:
        return tuple(sorted(int(x) for x in rng.choice(m, size=k_eff, replace=False)))

    def _crossover(t1: tuple[int, ...], t2: tuple[int, ...]) -> tuple[int, ...]:
        inter = sorted(set(t1) & set(t2))
        sym = sorted(set(t1) ^ set(t2))
        need = k_eff - len(inter)
        if need <= 0:
            return tuple(inter[:k_eff])
        pick = rng.choice(sym, size=min(need, len(sym)), replace=False).tolist() if sym else []
        out = inter + [int(x) for x in pick]
        if len(out) < k_eff:
            avail = [j for j in range(m) if j not in out]
            extra = rng.choice(avail, size=k_eff - len(out), replace=False).tolist()
            out.extend(int(x) for x in extra)
        return tuple(sorted(out))

    def _mutate(team: tuple[int, ...]) -> tuple[int, ...]:
        t = list(team)
        n_swaps = 2 if (f3_kind == "legacy" and k_eff >= 4 and rng.random() < 0.25) else 1
        for _ in range(n_swaps):
            avail = [j for j in range(m) if j not in t]
            if not avail:
                break
            pos = int(rng.integers(0, k_eff))
            if f3_kind == "legacy" and rng.random() < 0.5:
                counts = np.zeros(n_modes, dtype=int)
                for idx_cur, val in enumerate(t):
                    if idx_cur != pos:
                        counts[mode_bins[val]] += 1
                min_c = int(counts.min())
                cand = [j for j in avail if counts[mode_bins[j]] == min_c]
                pool = cand if cand else avail
            else:
                pool = avail
            t[pos] = int(pool[int(rng.integers(0, len(pool)))])
        return tuple(sorted(t))

    pop_set: set[tuple[int, ...]] = set()
    attempts = 0
    while len(pop_set) < pop_size and attempts < pop_size * 10:
        pop_set.add(_rand_team())
        attempts += 1
    pop = list(pop_set)
    objs = np.array([_eval_objs_min(t) for t in pop], dtype=np.float64)
    hv_trace: list[tuple[int, float]] = []

    def _record_hv_point() -> None:
        if not record_trace:
            return
        from pilots.common.stats import hypervolume_2d
        fr0 = _fast_nondominated_sort(objs)[0]
        pts = np.asarray(objs[fr0, :2], dtype=np.float64)
        hv_trace.append((len(eval_memo), float(hypervolume_2d(pts, ref_point=(0.0, 0.0)))))

    _record_hv_point()
    for gen_idx in range(generations):
        fronts = _fast_nondominated_sort(objs)
        rank = [0] * len(pop)
        crowd: dict[int, float] = {}
        for r_idx, fr in enumerate(fronts):
            for idx in fr:
                rank[idx] = r_idx
            crowd.update(_crowding_distance(objs, fr))

        def _tourn() -> tuple[int, ...]:
            i1 = int(rng.integers(0, len(pop)))
            i2 = int(rng.integers(0, len(pop)))
            if rank[i1] < rank[i2]:
                return pop[i1]
            if rank[i2] < rank[i1]:
                return pop[i2]
            return pop[i1] if crowd.get(i1, 0.0) >= crowd.get(i2, 0.0) else pop[i2]

        children: list[tuple[int, ...]] = []
        seen = set(pop)
        for _ in range(pop_size):
            p1, p2 = _tourn(), _tourn()
            ch = _crossover(p1, p2) if rng.random() < 0.7 else p1
            if rng.random() < 0.8:
                ch = _mutate(ch)
            if ch not in seen:
                seen.add(ch)
                children.append(ch)
        if not children:
            continue
        comb = pop + children
        comb_objs = np.vstack([objs, np.array([_eval_objs_min(c) for c in children], dtype=np.float64)])
        c_fronts = _fast_nondominated_sort(comb_objs)
        next_idx: list[int] = []
        for fr in c_fronts:
            if len(next_idx) + len(fr) <= pop_size:
                next_idx.extend(fr)
            else:
                cd = _crowding_distance(comb_objs, fr)
                fr_sorted = sorted(fr, key=lambda idx: cd.get(idx, 0.0), reverse=True)
                next_idx.extend(fr_sorted[: pop_size - len(next_idx)])
                break
        pop = [comb[idx] for idx in next_idx]
        objs = comb_objs[next_idx]
        if record_trace and ((gen_idx + 1) % 5 == 0 or (gen_idx + 1) == generations):
            _record_hv_point()

    final_fronts = _fast_nondominated_sort(objs)
    f0 = final_fronts[0] if final_fronts else [0]

    # Optional lightweight Memetic 1-Swap local refinement on train Rank-0 front.
    if use_memetic and f3_kind != "legacy":
        extra: list[tuple[int, ...]] = []
        seen = set(pop)
        for idx in f0[:6]:
            base = list(pop[idx])
            for pos in range(k_eff):
                for cand in range(m):
                    if cand in base:
                        continue
                    nb = list(base)
                    nb[pos] = cand
                    t_nb = tuple(sorted(nb))
                    if t_nb not in seen:
                        seen.add(t_nb)
                        extra.append(t_nb)
        if extra:
            comb = pop + extra
            comb_objs = np.vstack([objs, np.array([_eval_objs_min(c) for c in extra], dtype=np.float64)])
            f0 = _fast_nondominated_sort(comb_objs)[0]
            pop = comb
            objs = comb_objs

    pareto_teams = [list(pop[idx]) for idx in f0]
    pareto_objs_arr = np.array([[-float(objs[idx, d]) for d in range(objs.shape[1])] for idx in f0], dtype=np.float64)
    pareto_objs = pareto_objs_arr.tolist()

    # Select deployment points strictly from train rank-0 Pareto front (zero test leakage).
    if knee_3d and use_f3 and f3_kind != "legacy" and pareto_objs_arr.shape[1] >= 3:
        knee_pos, cov_pos, vote_pos = _select_front_3d(pareto_teams, pareto_objs_arr)
    else:
        knee_pos, cov_pos, vote_pos = _select_front_2d(pareto_objs)

    return {
        "pareto_teams": pareto_teams,
        "pareto_train_objs": pareto_objs,
        "knee_team": pareto_teams[knee_pos],
        "cov_team": pareto_teams[cov_pos],
        "vote_team": pareto_teams[vote_pos],
        "n_evals": len(eval_memo),
        "hv_trace": hv_trace,
    }


def run_exact_pareto_enum(
    train_corr_mat: np.ndarray,
    train_ans_id_mat: np.ndarray,
    k: int = 4,
    f3_mode: str = "sqd",
    alpha_wrong: float = 0.0,
    train_conf_mat: np.ndarray | None = None,
    use_soft_pass: bool = True,
    use_smooth_vote: bool = True,
    penalize_invalid: bool = False,
    max_combos: int = 25000,
) -> dict[str, Any]:
    """Exhaustive enumeration of exact training Pareto front when C(M, K) <= max_combos."""
    from itertools import combinations
    from math import comb as n_choose_k

    m = int(train_corr_mat.shape[1])
    k_eff = min(k, m)
    total = n_choose_k(m, k_eff)
    if total > max_combos:
        raise ValueError(f"C({m}, {k_eff}) = {total} exceeds max_combos={max_combos}")
    delta = 1.0 / float(max(2, k_eff))
    f3_kind = f3_mode.strip().lower()
    eff_alpha = 0.35 if (f3_kind == "asqd" and alpha_wrong <= 0.0) else float(alpha_wrong)
    kernel_l = build_spectral_qd_kernel(
        train_corr_mat,
        train_ans_id_mat=train_ans_id_mat if (f3_kind == "asqd" or penalize_invalid) else None,
        alpha_wrong=eff_alpha if f3_kind == "asqd" else 0.0,
        penalize_invalid=penalize_invalid,
    )
    all_t = list(combinations(range(m), k_eff))
    objs_min = np.zeros((len(all_t), 3), dtype=np.float64)
    for i, t in enumerate(all_t):
        vm = vectorized_team_metrics(t, train_corr_mat, train_ans_id_mat, train_conf_mat, delta=delta)
        f1 = vm["soft_pass_at_k"] if use_soft_pass else vm["pass_at_k"]
        f2 = vm["smooth_vote_at_k"] if use_smooth_vote else vm["vote_at_k"]
        sign, ld = np.linalg.slogdet(kernel_l[np.ix_(t, t)])
        f3 = float(ld) / float(max(1, k_eff)) if sign > 0 else -20.0
        objs_min[i, 0] = -f1
        objs_min[i, 1] = -f2
        objs_min[i, 2] = -f3
    f0 = _fast_nondominated_sort(objs_min)[0]
    p_teams = [list(all_t[i]) for i in f0]
    p_objs_arr = np.array([[-float(objs_min[i, d]) for d in range(3)] for i in f0], dtype=np.float64)
    knee_pos, cov_pos, vote_pos = _select_front_3d(p_teams, p_objs_arr)
    return {
        "pareto_teams": p_teams,
        "pareto_train_objs": p_objs_arr.tolist(),
        "knee_team": p_teams[knee_pos],
        "cov_team": p_teams[cov_pos],
        "vote_team": p_teams[vote_pos],
        "n_evals": len(all_t),
    }


def select_alpha_wrong_inner_cv(
    train_corr_mat: np.ndarray,
    train_ans_mat: Sequence[Sequence[str]],
    train_ans_id_mat: np.ndarray,
    policies: Sequence[dict[str, Any]],
    k: int = 4,
    candidates: Sequence[float] = (0.0, 0.15, 0.35),
    n_inner_folds: int = 3,
    pop_size: int = 32,
    generations: int = 35,
    seed: int = 0,
    train_conf_mat: np.ndarray | None = None,
    penalize_invalid: bool = False,
) -> float:
    """Strictly train-only inner CV selecting unified alpha_wrong without test leakage."""
    n = int(train_corr_mat.shape[0])
    if n < max(6, n_inner_folds * 2):
        return float(candidates[0])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    folds = [sorted(perm[f::n_inner_folds]) for f in range(n_inner_folds)]
    all_idx = set(range(n))
    best_aw = float(candidates[0])
    best_sc = -1.0
    for aw in candidates:
        scores = []
        for f_idx, val_idx in enumerate(folds):
            tr_idx = sorted(all_idx - set(val_idx))
            tr_a = [list(train_ans_mat[i]) for i in tr_idx]
            mode = "asqd" if aw > 0.0 else "sqd"
            mo = run_mo_evoteam_nsga2(
                train_corr_mat[tr_idx], tr_a, policies, k=k,
                pop_size=pop_size, generations=generations,
                use_f3=True, use_soft_pass=True, use_smooth_vote=True,
                f3_mode=mode, alpha_wrong=float(aw), use_memetic=False,
                knee_3d=True, train_conf_mat=train_conf_mat[tr_idx] if train_conf_mat is not None else None,
                seed=seed + f_idx * 17, train_ans_id_mat=train_ans_id_mat[tr_idx],
                penalize_invalid=penalize_invalid,
            )
            vm = vectorized_team_metrics(
                tuple(mo["knee_team"]), train_corr_mat[val_idx], train_ans_id_mat[val_idx],
                train_conf_mat[val_idx] if train_conf_mat is not None else None,
            )
            scores.append(vm["pass_at_k"] * vm["vote_at_k"])
        mean_sc = float(np.mean(scores))
        if mean_sc > best_sc + 1e-12:
            best_sc = mean_sc
            best_aw = float(aw)
    return best_aw


def run_scalarized_so_sweep(
    train_corr_mat: np.ndarray,
    train_ans_id_mat: np.ndarray,
    k: int = 4,
    weights: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    pop_size: int = 32,
    generations: int = 40,
    seed: int = 0,
    train_conf_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fair multi-point baseline: scalarized SO-EA sweep over convex weights w*f1 + (1-w)*f2."""
    rng = np.random.default_rng(seed)
    m = int(train_corr_mat.shape[1])
    k_eff = min(k, m)
    delta = 1.0 / float(max(2, k_eff))
    metric_memo: dict[tuple[int, ...], tuple[float, float]] = {}

    def _get_f12(team: tuple[int, ...]) -> tuple[float, float]:
        val = metric_memo.get(team)
        if val is None:
            vm = vectorized_team_metrics(team, train_corr_mat, train_ans_id_mat, train_conf_mat, delta=delta)
            val = (vm["soft_pass_at_k"], vm["smooth_vote_at_k"])
            metric_memo[team] = val
        return val

    cand_teams: dict[tuple[int, ...], tuple[float, float]] = {}
    for w_idx, w in enumerate(weights):
        pop_set: set[tuple[int, ...]] = set()
        att = 0
        while len(pop_set) < pop_size and att < pop_size * 10:
            pop_set.add(tuple(sorted(int(x) for x in rng.choice(m, size=k_eff, replace=False))))
            att += 1
        pop = list(pop_set)
        fits = [float(w) * _get_f12(t)[0] + (1.0 - float(w)) * _get_f12(t)[1] for t in pop]
        for _ in range(generations):
            children: list[tuple[int, ...]] = []
            seen = set(pop)
            for _ in range(pop_size):
                i1, i2 = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
                p1 = pop[i1 if fits[i1] >= fits[i2] else i2]
                i3, i4 = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
                p2 = pop[i3 if fits[i3] >= fits[i4] else i4]
                if rng.random() < 0.7:
                    union = sorted(set(p1) | set(p2))
                    ch = tuple(sorted(int(x) for x in rng.choice(union, size=k_eff, replace=False)))
                else:
                    ch = p1
                if rng.random() < 0.8:
                    t = list(ch)
                    avail = [j for j in range(m) if j not in t]
                    if avail:
                        t[int(rng.integers(0, k_eff))] = int(avail[int(rng.integers(0, len(avail)))])
                        ch = tuple(sorted(t))
                if ch not in seen:
                    seen.add(ch)
                    children.append(ch)
            if not children:
                continue
            comb = pop + children
            cfits = fits + [float(w) * _get_f12(c)[0] + (1.0 - float(w)) * _get_f12(c)[1] for c in children]
            order = np.argsort(-np.asarray(cfits))[:pop_size]
            pop = [comb[int(i)] for i in order]
            fits = [cfits[int(i)] for i in order]
        best_t = pop[0]
        cand_teams[best_t] = _get_f12(best_t)
        # Keep runner-up if distinct for slightly richer sweep coverage.
        if len(pop) > 1 and pop[1] not in cand_teams:
            cand_teams[pop[1]] = _get_f12(pop[1])
        _ = w_idx

    all_t = list(cand_teams.keys())
    objs_min = np.array([[-cand_teams[t][0], -cand_teams[t][1]] for t in all_t], dtype=np.float64)
    f0 = _fast_nondominated_sort(objs_min)[0]
    p_teams = [list(all_t[i]) for i in f0]
    p_objs = [list(cand_teams[all_t[i]]) for i in f0]
    knee_pos, cov_pos, vote_pos = _select_front_2d(p_objs)
    return {
        "pareto_teams": p_teams,
        "pareto_train_objs": p_objs,
        "knee_team": p_teams[knee_pos],
        "cov_team": p_teams[cov_pos],
        "vote_team": p_teams[vote_pos],
        "n_evals": len(metric_memo),
    }


def run_random_pareto_search(
    train_corr_mat: np.ndarray,
    train_ans_id_mat: np.ndarray,
    k: int = 4,
    n_evals: int = 1200,
    seed: int = 0,
    train_conf_mat: np.ndarray | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Matched-budget random Pareto search baseline over unique fixed-cardinality subsets."""
    from math import comb as n_choose_k

    rng = np.random.default_rng(seed)
    m = int(train_corr_mat.shape[1])
    k_eff = min(k, m)
    delta = 1.0 / float(max(2, k_eff))
    target = min(int(n_evals), n_choose_k(m, k_eff))
    teams_set: set[tuple[int, ...]] = set()
    attempts = 0
    max_attempts = max(target * 5, 100)
    while len(teams_set) < target and attempts < max_attempts:
        teams_set.add(tuple(sorted(int(x) for x in rng.choice(m, size=k_eff, replace=False))))
        attempts += 1
    teams = list(teams_set)
    objs_min = np.zeros((len(teams), 2), dtype=np.float64)
    hv_trace: list[tuple[int, float]] = []
    step_pts = max(1, len(teams) // 10)
    for i, t in enumerate(teams):
        vm = vectorized_team_metrics(t, train_corr_mat, train_ans_id_mat, train_conf_mat, delta=delta)
        objs_min[i, 0] = -vm["soft_pass_at_k"]
        objs_min[i, 1] = -vm["smooth_vote_at_k"]
        if record_trace and ((i + 1) % step_pts == 0 or (i + 1) == len(teams)):
            from pilots.common.stats import hypervolume_2d
            sub = objs_min[: i + 1]
            fr0 = _fast_nondominated_sort(sub)[0]
            hv_trace.append((i + 1, float(hypervolume_2d(sub[fr0], ref_point=(0.0, 0.0)))))
    f0 = _fast_nondominated_sort(objs_min)[0]
    p_teams = [list(teams[i]) for i in f0]
    p_objs = [[-float(objs_min[i, 0]), -float(objs_min[i, 1])] for i in f0]
    knee_pos, cov_pos, vote_pos = _select_front_2d(p_objs)
    return {
        "pareto_teams": p_teams,
        "pareto_train_objs": p_objs,
        "knee_team": p_teams[knee_pos],
        "cov_team": p_teams[cov_pos],
        "vote_team": p_teams[vote_pos],
        "n_evals": len(teams),
        "hv_trace": hv_trace,
    }
