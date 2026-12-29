"""Shared Counterfactual Observation Tree EMO and baselines for Idea A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pilots.common.cache import StrictRevealCache, make_cache_key
from pilots.common.stats import nondominated_indices, normalized_hypervolume

from .datasets import ActiveVisionSample
from .stgp import (
    GPProgram,
    GreedyInfoGainPolicy,
    StaticPolicy,
    ThresholdLinearPolicy,
    mutate_program,
    random_program,
    subtree_crossover,
)
from .world_model import BeliefTransition, CounterfactualWorldModelEnsemble


@dataclass
class PolicyEval:
    """Evaluated policy performance (for minimization: 1-acc, tokens, latency)."""

    acc: float
    mean_tokens: float
    mean_latency_ms: float
    mean_depth: float
    early_stop_rate: float
    verified: bool
    size: int = 1
    verified_frac: float = 1.0

    def obj_min(self) -> np.ndarray:
        return np.array([1.0 - self.acc, self.mean_tokens, self.mean_latency_ms], dtype=np.float64)


def obs_node_key(sample_id: str, path: tuple[int, ...]) -> str:
    return make_cache_key({"idea": "a", "sample_id": sample_id, "path": list(path)})


class ObservationTreeEnv:
    """Enforces strict paid revelation of (sample_id, action_path) VLM states."""

    def __init__(
        self,
        samples: list[ActiveVisionSample],
        strict_cache: StrictRevealCache,
        n_actions: int = 4,
        max_depth: int = 2,
    ) -> None:
        self.samples = {s.sample_id: s for s in samples}
        self.strict_cache = strict_cache
        self.n_actions = int(n_actions)
        self.max_depth = int(max_depth)
        self.root_cost_paid = False

    def reveal_roots(self, sample_list: list[ActiveVisionSample]) -> None:
        """Pay once for step-0 thumbnail/front observations (shared by all policies)."""
        for s in sample_list:
            key = obs_node_key(s.sample_id, ())
            self.strict_cache.reveal(key, cost=1.0)
        self.root_cost_paid = True

    def peek(self, sample_id: str, path: tuple[int, ...]) -> dict[str, Any] | None:
        return self.strict_cache.peek_if_revealed(obs_node_key(sample_id, path))

    def reveal(self, sample_id: str, path: tuple[int, ...]) -> dict[str, Any]:
        return self.strict_cache.reveal(obs_node_key(sample_id, path), cost=1.0)

    def collect_revealed_transitions(self, sample_list: list[ActiveVisionSample]) -> list[BeliefTransition]:
        trs: list[BeliefTransition] = []
        for s in sample_list:
            root = self.peek(s.sample_id, ())
            if root is None:
                continue
            for a1 in range(self.n_actions):
                n1 = self.peek(s.sample_id, (a1,))
                if n1 is None:
                    continue
                trs.append(
                    BeliefTransition(
                        embedding=np.asarray(root.get("embedding", np.zeros(16)), dtype=np.float64),
                        probs_t=np.asarray(root["probs"], dtype=np.float64),
                        entropy_t=float(root["entropy"]),
                        step_t=0,
                        action=a1,
                        probs_next=np.asarray(n1["probs"], dtype=np.float64),
                        entropy_next=float(n1["entropy"]),
                        answer_flipped=int(int(n1["pred_idx"]) != int(root["pred_idx"])),
                    )
                )
                if self.max_depth >= 2:
                    for a2 in range(self.n_actions):
                        n2 = self.peek(s.sample_id, (a1, a2))
                        if n2 is None:
                            continue
                        trs.append(
                            BeliefTransition(
                                embedding=np.asarray(n1.get("embedding", np.zeros(16)), dtype=np.float64),
                                probs_t=np.asarray(n1["probs"], dtype=np.float64),
                                entropy_t=float(n1["entropy"]),
                                step_t=1,
                                action=a2,
                                probs_next=np.asarray(n2["probs"], dtype=np.float64),
                                entropy_next=float(n2["entropy"]),
                                answer_flipped=int(int(n2["pred_idx"]) != int(n1["pred_idx"])),
                            )
                        )
        return trs


def _make_ctx(
    obs: dict[str, Any],
    step_t: int,
    cum_tokens: float,
    visited: np.ndarray,
    wm: CounterfactualWorldModelEnsemble,
    max_depth: int,
    use_wm: bool,
    use_2step: bool,
) -> dict[str, Any]:
    probs = np.asarray(obs["probs"], dtype=np.float64)
    ent = float(obs["entropy"])
    emb = np.asarray(obs.get("embedding", np.zeros(16)), dtype=np.float64)
    unvisited = (1.0 - visited.astype(np.float64))
    n_a = visited.size
    spatial_prior = np.linspace(1.0, 0.7, n_a)
    if use_wm:
        wmf = wm.predict_action_features(emb, probs, ent, step_t, visited, use_2step=use_2step)
    else:
        z = np.zeros(n_a, dtype=np.float64)
        wmf = {"wm_flip_prob": z, "wm_info_gain": z, "wm_epistemic": z}
    return {
        "entropy_now": ent,
        "top2_margin": float(obs["top2_margin"]),
        "max_prob": float(np.max(probs)),
        "step_t": float(step_t),
        "tokens_ratio": float(cum_tokens / 1200.0),
        "budget_rem": float(max_depth - step_t),
        "cost_next": 0.35 + 0.15 * step_t,
        "can_step": bool(step_t < max_depth),
        "has_budget": bool(cum_tokens < 1500.0),
        "spatial_prior": spatial_prior,
        "unvisited_mask": unvisited,
        **wmf,
    }


def _simulate_policy_on_env(
    policy: Any,
    samples: list[ActiveVisionSample],
    env: ObservationTreeEnv,
    wm: CounterfactualWorldModelEnsemble,
    use_wm: bool,
    use_2step: bool,
    reveal_on_demand: bool = False,
    budget_limit: int | None = None,
) -> tuple[PolicyEval, list[tuple[str, tuple[int, ...]]]]:
    """Simulate a policy across `samples`. Returns (eval, frontier_nodes_hit)."""
    correct = 0.0
    tot_tok = 0.0
    tot_lat = 0.0
    tot_depth = 0.0
    early_stops = 0
    verified_all = True
    n_steps_total = 0
    n_steps_revealed = 0
    frontiers: list[tuple[str, tuple[int, ...]]] = []

    for s in samples:
        path: tuple[int, ...] = ()
        n_steps_total += 1
        obs = env.peek(s.sample_id, path)
        if obs is None:
            if reveal_on_demand and (budget_limit is None or env.strict_cache.total_queries < budget_limit):
                obs = env.reveal(s.sample_id, path)
            else:
                verified_all = False
                continue
        n_steps_revealed += 1
        cur_tok = float(obs["visual_tokens"])
        cur_lat = float(obs["latency_ms"])
        visited = np.zeros(env.n_actions, dtype=bool)
        stopped_early = False
        pred_correct = float(int(obs["pred_idx"]) == s.answer_idx)

        for step_t in range(env.max_depth):
            ctx = _make_ctx(obs, step_t, cur_tok, visited, wm, env.max_depth, use_wm, use_2step)
            act = policy.evaluate(ctx)
            if act is None:
                stopped_early = step_t == 0
                break
            act = int(act) % env.n_actions
            visited[act] = True
            next_path = path + (act,)
            n_steps_total += 1
            nxt = env.peek(s.sample_id, next_path)
            if nxt is None:
                if reveal_on_demand and (budget_limit is None or env.strict_cache.total_queries < budget_limit):
                    nxt = env.reveal(s.sample_id, next_path)
                else:
                    verified_all = False
                    frontiers.append((s.sample_id, next_path))
                    # Impute from World Model while node remains hidden!
                    wm_pred = wm.predict_next_distribution(
                        np.asarray(obs.get("embedding", np.zeros(16)), dtype=np.float64),
                        np.asarray(obs["probs"], dtype=np.float64),
                        float(obs["entropy"]),
                        step_t,
                        act,
                    )
                    p_hat = wm_pred["mean_probs"]
                    pred_correct = float(p_hat[s.answer_idx]) if s.answer_idx < len(p_hat) else pred_correct
                    cur_tok += 320.0 + 128.0 * step_t
                    cur_lat += 220.0 + 90.0 * step_t
                    path = next_path
                    break
            n_steps_revealed += 1
            obs = nxt
            path = next_path
            cur_tok += float(obs["visual_tokens"])
            cur_lat += float(obs["latency_ms"])
            pred_correct = float(int(obs["pred_idx"]) == s.answer_idx)

        correct += pred_correct
        tot_tok += cur_tok
        tot_lat += cur_lat
        tot_depth += len(path)
        early_stops += int(stopped_early)

    n = max(1, len(samples))
    size = policy.size() if hasattr(policy, "size") else 1
    return (
        PolicyEval(
            acc=correct / n,
            mean_tokens=tot_tok / n,
            mean_latency_ms=tot_lat / n,
            mean_depth=tot_depth / n,
            early_stop_rate=early_stops / n,
            verified=verified_all,
            size=size,
            verified_frac=n_steps_revealed / max(1, n_steps_total),
        ),
        frontiers,
    )


def _nsga2_select(evals: list[PolicyEval], pop_size: int) -> list[int]:
    """Fast nondominated sorting + crowding distance selection."""
    if len(evals) <= pop_size:
        return list(range(len(evals)))
    objs = np.vstack([e.obj_min() for e in evals])
    remaining = list(range(len(evals)))
    selected: list[int] = []
    while len(selected) < pop_size and remaining:
        sub = objs[remaining]
        nd_local = nondominated_indices(sub)
        front = [remaining[i] for i in nd_local]
        if len(selected) + len(front) <= pop_size:
            selected.extend(front)
            front_set = set(front)
            remaining = [r for r in remaining if r not in front_set]
        else:
            # Crowding distance tie-breaker.
            f_obj = objs[front]
            crowd = np.zeros(len(front), dtype=np.float64)
            for m in range(f_obj.shape[1]):
                order = np.argsort(f_obj[:, m])
                span = float(f_obj[order[-1], m] - f_obj[order[0], m])
                crowd[order[0]] = float("inf")
                crowd[order[-1]] = float("inf")
                if span > 1e-12:
                    for k in range(1, len(order) - 1):
                        crowd[order[k]] += (f_obj[order[k + 1], m] - f_obj[order[k - 1], m]) / span
            need = pop_size - len(selected)
            pick = np.argsort(-crowd)[:need]
            selected.extend([front[int(i)] for i in pick])
            break
    return selected


def _hv_of_evals(evals: list[PolicyEval], max_tokens: float = 1200.0, max_latency: float = 900.0) -> float:
    if not evals:
        return 0.0
    pts = np.vstack([
        [1.0 - e.acc, e.mean_tokens / max_tokens, e.mean_latency_ms / max_latency]
        for e in evals
    ])
    return normalized_hypervolume(pts, ideal_point=[0.0, 0.0, 0.0], ref_point=[1.05, 1.05, 1.05])


def _extract_pareto_front(
    pop: list[Any],
    evals: list[PolicyEval],
    min_verified_frac: float = 0.75,
) -> tuple[list[Any], list[PolicyEval]]:
    if not pop:
        return [], []
    high_ver = [(p, e) for p, e in zip(pop, evals) if e.verified_frac >= min_verified_frac]
    pool = high_ver if high_ver else list(zip(pop, evals))
    # Deduplicate identical objective vectors (keep smaller policy size).
    dedup: dict[tuple[float, float, float], tuple[Any, PolicyEval]] = {}
    for p, e in pool:
        key = (round(e.acc, 6), round(e.mean_tokens, 2), round(e.mean_latency_ms, 2))
        if key not in dedup or e.size < dedup[key][1].size:
            dedup[key] = (p, e)
    unique_pool = list(dedup.values())
    objs = np.vstack([e.obj_min() for _, e in unique_pool])
    idx = nondominated_indices(objs)
    return [unique_pool[int(i)][0] for i in idx], [unique_pool[int(i)][1] for i in idx]


def _n_classes_for(samples: list[ActiveVisionSample]) -> int:
    return max(4, max((len(s.choices) for s in samples), default=4))


def run_shared_tree_emo(
    env: ObservationTreeEnv,
    train_samples: list[ActiveVisionSample],
    query_budget: int,
    pop_size: int = 24,
    generations: int = 8,
    batch_reveal: int = 32,
    seed: int = 0,
    use_world_model: bool = True,
    use_2step: bool = True,
) -> dict[str, Any]:
    """Shared Counterfactual Observation Tree EMO with population-level branch allocation."""
    rng = np.random.default_rng(seed)
    env.strict_cache.reset_accounting()
    env.reveal_roots(train_samples)

    verify_reserve = max(12, int(0.20 * query_budget))
    search_budget = max(len(train_samples), query_budget - verify_reserve)

    wm = CounterfactualWorldModelEnsemble(
        n_members=5,
        n_classes=_n_classes_for(train_samples),
        n_actions=env.n_actions,
        seed=seed,
    )
    pop = [random_program(rng, max_depth=5, n_actions=env.n_actions, allow_wm=use_world_model) for _ in range(pop_size)]

    # Bootstrap a few diverse transitions before evolution if WM enabled.
    if use_world_model:
        boot_n = min(len(train_samples), max(6, batch_reveal // 2))
        for s in train_samples[:boot_n]:
            if env.strict_cache.total_queries >= search_budget:
                break
            a = int(rng.integers(0, env.n_actions))
            env.reveal(s.sample_id, (a,))
        wm.fit(env.collect_revealed_transitions(train_samples))

    hv_curve: list[dict[str, float]] = []
    map_elites: dict[tuple[int, int], tuple[float, GPProgram]] = {}
    depth_elites: dict[int, tuple[float, GPProgram]] = {}

    for gen in range(generations):
        # 1. Simulate population on revealed tree and tally frontier branch dependents.
        evals: list[PolicyEval] = []
        branch_dependents: dict[tuple[str, tuple[int, ...]], set[int]] = {}
        for p_idx, prog in enumerate(pop):
            ev, fr = _simulate_policy_on_env(prog, train_samples, env, wm, use_world_model, use_2step)
            evals.append(ev)
            for node in fr:
                branch_dependents.setdefault(node, set()).add(p_idx)

        # 2. Population-level allocation: maximize expected Pareto uncertainty reduction / cost.
        if branch_dependents and env.strict_cache.total_queries < search_budget:
            objs = np.vstack([e.obj_min() for e in evals])
            nd_set = set(int(i) for i in nondominated_indices(objs))
            scored: list[tuple[float, tuple[str, tuple[int, ...]]]] = []
            for node, deps in branch_dependents.items():
                sid, path = node
                parent_obs = env.peek(sid, path[:-1])
                cost = 1.0 + 0.25 * (len(path) - 1)
                if use_world_model and parent_obs is not None and wm.is_fitted:
                    pred = wm.predict_next_distribution(
                        np.asarray(parent_obs.get("embedding", np.zeros(16)), dtype=np.float64),
                        np.asarray(parent_obs["probs"], dtype=np.float64),
                        float(parent_obs["entropy"]),
                        len(path) - 1,
                        path[-1],
                    )
                    # Branches shared by more near-Pareto policies with higher epistemic/flip gain win.
                    unc_weight = 0.5 + pred["epistemic"] + 0.5 * pred["flip_prob"]
                else:
                    unc_weight = 1.0
                nd_share = sum(1.5 if d in nd_set else 1.0 for d in deps)
                score = (nd_share * unc_weight) / cost
                scored.append((score, node))
            scored.sort(key=lambda x: x[0], reverse=True)
            k_rev = min(batch_reveal, max(0, search_budget - env.strict_cache.total_queries))
            for _, (sid, path) in scored[:k_rev]:
                env.reveal(sid, path)
            if use_world_model:
                wm.fit(env.collect_revealed_transitions(train_samples))
            # Re-simulate after revealing new nodes.
            evals = [
                _simulate_policy_on_env(prog, train_samples, env, wm, use_world_model, use_2step)[0]
                for prog in pop
            ]

        # Record MAP-Elites side archive and depth-diverse elites (never drop adaptive depths).
        for prog, ev in zip(pop, evals):
            d_bin = min(env.max_depth, int(round(ev.mean_depth)))
            if d_bin not in depth_elites or ev.acc > depth_elites[d_bin][0]:
                depth_elites[d_bin] = (ev.acc, prog.copy())
            if ev.verified_frac >= 0.75:
                b_d = min(3, int(ev.mean_depth / max(1, env.max_depth) * 4))
                b_s = min(3, int(ev.early_stop_rate * 4))
                key = (b_d, b_s)
                if key not in map_elites or ev.acc > map_elites[key][0]:
                    map_elites[key] = (ev.acc, prog)

        hv_curve.append({
            "gen": gen,
            "queries": env.strict_cache.total_queries,
            "train_hv": _hv_of_evals(evals),
        })

        # 3. NSGA-II survival + STGP variation.
        if gen < generations - 1:
            children: list[GPProgram] = []
            while len(children) < pop_size:
                i1, i2 = int(rng.integers(0, len(pop))), int(rng.integers(0, len(pop)))
                if rng.random() < 0.7:
                    ch = subtree_crossover(pop[i1], pop[i2], rng, max_depth=6)
                else:
                    ch = pop[i1].copy()
                if rng.random() < 0.65:
                    ch = mutate_program(ch, rng, max_depth=6, allow_wm=use_world_model)
                children.append(ch)
            comb_pop = pop + children
            comb_evals = evals + [
                _simulate_policy_on_env(ch, train_samples, env, wm, use_world_model, use_2step)[0]
                for ch in children
            ]
            keep = _nsga2_select(comb_evals, pop_size)
            pop = [comb_pop[i] for i in keep]

    # Spend reserved verification budget revealing unvisited paths of candidate Pareto front!
    cand_pool = list(pop) + [p for _, p in depth_elites.values()]
    cand_evals = [
        _simulate_policy_on_env(prog, train_samples, env, wm, use_world_model, use_2step)[0]
        for prog in cand_pool
    ]
    pre_pf_progs, _ = _extract_pareto_front(cand_pool, cand_evals, min_verified_frac=0.0)
    for prog in pre_pf_progs:
        if env.strict_cache.total_queries >= query_budget:
            break
        _simulate_policy_on_env(
            prog, train_samples, env, wm, use_world_model, use_2step,
            reveal_on_demand=True, budget_limit=query_budget,
        )
    if use_world_model:
        wm.fit(env.collect_revealed_transitions(train_samples))
    final_evals = [
        _simulate_policy_on_env(prog, train_samples, env, wm, use_world_model, use_2step)[0]
        for prog in cand_pool
    ]
    pf_progs, pf_evals = _extract_pareto_front(cand_pool, final_evals, min_verified_frac=0.75)
    return {
        "pareto_programs": pf_progs,
        "pareto_train_evals": pf_evals,
        "world_model": wm,
        "queries_used": env.strict_cache.total_queries,
        "hv_curve": hv_curve,
        "map_elites_coverage": len(map_elites) / 16.0,
    }


def run_vanilla_nsga2_no_sharing(
    env: ObservationTreeEnv,
    train_samples: list[ActiveVisionSample],
    query_budget: int,
    pop_size: int = 24,
    generations: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Vanilla NSGA-II baseline paying full per-policy queries (no shared tree reuse)."""
    rng = np.random.default_rng(seed)
    env.strict_cache.reset_accounting()
    wm = CounterfactualWorldModelEnsemble(
        n_members=5,
        n_classes=_n_classes_for(train_samples),
        n_actions=env.n_actions,
        seed=seed,
    )
    # Count simulated per-policy calls honestly (no cross-policy sharing discount).
    total_unshared_queries = 0
    pop = [random_program(rng, max_depth=5, n_actions=env.n_actions, allow_wm=False) for _ in range(pop_size)]
    evaluated_archive: list[tuple[GPProgram, PolicyEval]] = []

    for gen in range(generations):
        if total_unshared_queries >= query_budget:
            break
        evals: list[PolicyEval] = []
        for prog in pop:
            if total_unshared_queries >= query_budget:
                break
            # Each policy independently consumes ~1 root + mean_depth queries per question.
            ev, _ = _simulate_policy_on_env(
                prog,
                train_samples,
                env,
                wm,
                use_wm=False,
                use_2step=False,
                reveal_on_demand=True,
                budget_limit=None,
            )
            policy_cost = int(round(len(train_samples) * (1.0 + ev.mean_depth)))
            if total_unshared_queries + policy_cost > query_budget and evaluated_archive:
                break
            total_unshared_queries += policy_cost
            ev.verified = True
            ev.verified_frac = 1.0
            evals.append(ev)
            evaluated_archive.append((prog, ev))
        if not evals:
            break
        # Update pop from best evaluated so far.
        keep = _nsga2_select([e for _, e in evaluated_archive], min(pop_size, len(evaluated_archive)))
        parents = [evaluated_archive[i][0] for i in keep]
        pop = [
            mutate_program(
                subtree_crossover(
                    parents[int(rng.integers(0, len(parents)))],
                    parents[int(rng.integers(0, len(parents)))],
                    rng,
                ),
                rng,
                allow_wm=False,
            )
            for _ in range(pop_size)
        ]

    all_progs = [p for p, _ in evaluated_archive]
    all_evals = [e for _, e in evaluated_archive]
    if not all_progs:
        return {"pareto_programs": [], "pareto_train_evals": [], "world_model": wm, "queries_used": 0}
    pf_progs, pf_evals = _extract_pareto_front(all_progs, all_evals)
    return {
        "pareto_programs": pf_progs,
        "pareto_train_evals": pf_evals,
        "world_model": wm,
        "queries_used": total_unshared_queries,
    }


def run_weighted_sum_ga(
    env: ObservationTreeEnv,
    train_samples: list[ActiveVisionSample],
    query_budget: int,
    pop_size: int = 12,
    generations: int = 4,
    lambdas: tuple[float, ...] = (0.0, 0.2, 0.5, 1.0),
    seed: int = 0,
) -> dict[str, Any]:
    """Scalarized Weighted-Sum GA over linear policies (unshared per-policy budget)."""
    rng = np.random.default_rng(seed)
    env.strict_cache.reset_accounting()
    wm = CounterfactualWorldModelEnsemble(
        n_members=3,
        n_classes=_n_classes_for(train_samples),
        n_actions=env.n_actions,
        seed=seed,
    )
    total_unshared = 0
    per_lam_budget = max(len(train_samples), query_budget // max(1, len(lambdas)))
    archive_progs: list[ThresholdLinearPolicy] = []
    archive_evals: list[PolicyEval] = []

    for lam in lambdas:
        lam_used = 0
        pop = [rng.normal(0.0, 1.0, size=8) for _ in range(pop_size)]
        best_w = None
        best_score = float("inf")
        for _ in range(generations):
            if total_unshared >= query_budget or lam_used >= per_lam_budget:
                break
            scores = []
            for w in pop:
                if total_unshared >= query_budget or lam_used >= per_lam_budget:
                    break
                pol = ThresholdLinearPolicy(w)
                ev, _ = _simulate_policy_on_env(
                    pol, train_samples, env, wm, use_wm=False, use_2step=False,
                    reveal_on_demand=True, budget_limit=None,
                )
                cost = int(round(len(train_samples) * (1.0 + ev.mean_depth)))
                if total_unshared + cost > query_budget and archive_progs:
                    break
                total_unshared += cost
                lam_used += cost
                ev.verified = True
                ev.verified_frac = 1.0
                scalar = (1.0 - ev.acc) + lam * (ev.mean_tokens / 1200.0)
                scores.append((scalar, w))
                archive_progs.append(pol)
                archive_evals.append(ev)
                if scalar < best_score:
                    best_score = scalar
                    best_w = w.copy()
            if not scores:
                break
            scores.sort(key=lambda x: x[0])
            elites = [w for _, w in scores[: max(2, len(scores) // 2)]]
            pop = [best_w.copy() if best_w is not None else elites[0].copy()]
            while len(pop) < pop_size:
                p1 = elites[int(rng.integers(0, len(elites)))]
                p2 = elites[int(rng.integers(0, len(elites)))]
                child = 0.5 * (p1 + p2) + rng.normal(0.0, 0.35, size=8)
                pop.append(child)

    pf_progs, pf_evals = _extract_pareto_front(archive_progs, archive_evals)
    return {
        "pareto_programs": pf_progs,
        "pareto_train_evals": pf_evals,
        "world_model": wm,
        "queries_used": total_unshared,
    }


def run_es_linear_policy(
    env: ObservationTreeEnv,
    train_samples: list[ActiveVisionSample],
    query_budget: int,
    mu: int = 4,
    lam: int = 8,
    generations: int = 4,
    batch_reveal: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """(mu, lambda) Evolution Strategy over ThresholdLinearPolicy with WM on shared tree."""
    rng = np.random.default_rng(seed)
    env.strict_cache.reset_accounting()
    env.reveal_roots(train_samples)

    verify_reserve = max(12, int(0.20 * query_budget))
    search_budget = max(len(train_samples), query_budget - verify_reserve)
    wm = CounterfactualWorldModelEnsemble(
        n_members=5,
        n_classes=_n_classes_for(train_samples),
        n_actions=env.n_actions,
        seed=seed,
    )
    boot_n = min(len(train_samples), max(6, batch_reveal // 2))
    for s in train_samples[:boot_n]:
        if env.strict_cache.total_queries >= search_budget:
            break
        env.reveal(s.sample_id, (int(rng.integers(0, env.n_actions)),))
    wm.fit(env.collect_revealed_transitions(train_samples))

    mean_w = np.zeros(8, dtype=np.float64)
    sigma = 0.8
    pop_w = [rng.normal(mean_w, sigma, size=8) for _ in range(lam)]
    all_progs: list[ThresholdLinearPolicy] = []

    for gen in range(generations):
        progs = [ThresholdLinearPolicy(w) for w in pop_w]
        evals: list[PolicyEval] = []
        branch_deps: dict[tuple[str, tuple[int, ...]], int] = {}
        for p in progs:
            ev, fr = _simulate_policy_on_env(p, train_samples, env, wm, use_wm=True, use_2step=True)
            evals.append(ev)
            for node in fr:
                branch_deps[node] = branch_deps.get(node, 0) + 1
        if branch_deps and env.strict_cache.total_queries < search_budget:
            ordered = sorted(branch_deps.items(), key=lambda x: x[1], reverse=True)
            k_rev = min(batch_reveal, max(0, search_budget - env.strict_cache.total_queries))
            for (sid, path), _ in ordered[:k_rev]:
                env.reveal(sid, path)
            wm.fit(env.collect_revealed_transitions(train_samples))
            evals = [
                _simulate_policy_on_env(p, train_samples, env, wm, use_wm=True, use_2step=True)[0]
                for p in progs
            ]
        all_progs.extend(progs)
        keep = _nsga2_select(evals, min(mu, len(evals)))
        mean_w = np.mean([pop_w[i] for i in keep], axis=0)
        sigma = max(0.15, sigma * 0.85)
        if gen < generations - 1:
            pop_w = [mean_w + rng.normal(0.0, sigma, size=8) for _ in range(lam)]

    final_evals = [
        _simulate_policy_on_env(p, train_samples, env, wm, use_wm=True, use_2step=True)[0]
        for p in all_progs
    ]
    pre_pf, _ = _extract_pareto_front(all_progs, final_evals, min_verified_frac=0.0)
    for p in pre_pf:
        if env.strict_cache.total_queries >= query_budget:
            break
        _simulate_policy_on_env(
            p, train_samples, env, wm, use_wm=True, use_2step=True,
            reveal_on_demand=True, budget_limit=query_budget,
        )
    wm.fit(env.collect_revealed_transitions(train_samples))
    final_evals = [
        _simulate_policy_on_env(p, train_samples, env, wm, use_wm=True, use_2step=True)[0]
        for p in all_progs
    ]
    pf_progs, pf_evals = _extract_pareto_front(all_progs, final_evals, min_verified_frac=0.75)
    return {
        "pareto_programs": pf_progs,
        "pareto_train_evals": pf_evals,
        "world_model": wm,
        "queries_used": env.strict_cache.total_queries,
    }


def run_mo_racing_baseline(
    env: ObservationTreeEnv,
    train_samples: list[ActiveVisionSample],
    query_budget: int,
    pop_size: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Multi-Objective Racing over STGP policies without WM counterfactual allocation."""
    rng = np.random.default_rng(seed)
    env.strict_cache.reset_accounting()
    env.reveal_roots(train_samples)
    wm = CounterfactualWorldModelEnsemble(
        n_members=3,
        n_classes=_n_classes_for(train_samples),
        n_actions=env.n_actions,
        seed=seed,
    )
    survivors = [random_program(rng, max_depth=5, n_actions=env.n_actions, allow_wm=False) for _ in range(pop_size)]
    perm = rng.permutation(len(train_samples))
    ordered_samples = [train_samples[int(i)] for i in perm]
    n_stages = 4
    stage_ends = sorted({max(1, int(round(len(ordered_samples) * (k + 1) / n_stages))) for k in range(n_stages)})

    last_evals: list[PolicyEval] = []
    for end in stage_ends:
        sub = ordered_samples[:end]
        evals = []
        for p in survivors:
            ev, _ = _simulate_policy_on_env(
                p, sub, env, wm, use_wm=False, use_2step=False,
                reveal_on_demand=True, budget_limit=query_budget,
            )
            evals.append(ev)
        nd = nondominated_indices(np.vstack([e.obj_min() for e in evals]))
        survivors = [survivors[int(i)] for i in nd]
        last_evals = [evals[int(i)] for i in nd]
        if len(survivors) <= 2 or env.strict_cache.total_queries >= query_budget:
            break

    pf_progs, pf_evals = _extract_pareto_front(survivors, last_evals, min_verified_frac=0.0)
    return {
        "pareto_programs": pf_progs,
        "pareto_train_evals": pf_evals,
        "world_model": wm,
        "queries_used": env.strict_cache.total_queries,
    }


def evaluate_policies_on_split(
    programs: list[Any],
    samples: list[ActiveVisionSample],
    backing_cache: dict[str, Any] | Any,
    wm: CounterfactualWorldModelEnsemble,
    n_actions: int = 4,
    max_depth: int = 2,
    use_wm: bool = True,
    use_2step: bool = True,
) -> dict[str, Any]:
    """Evaluate finalized Pareto policies cleanly on held-out split (full oracle reveal)."""
    sc = StrictRevealCache(backing_cache)
    eval_env = ObservationTreeEnv(samples, sc, n_actions=n_actions, max_depth=max_depth)
    evals = [
        _simulate_policy_on_env(p, samples, eval_env, wm, use_wm=use_wm, use_2step=use_2step, reveal_on_demand=True)[0]
        for p in programs
    ]
    return {
        "hv": _hv_of_evals(evals),
        "best_acc": max((e.acc for e in evals), default=0.0),
        "evals": evals,
    }


def evaluate_static_and_oracle_baselines(
    samples: list[ActiveVisionSample],
    backing_cache: dict[str, Any] | Any,
    n_actions: int = 4,
    max_depth: int = 2,
) -> dict[str, Any]:
    """Compute Thumbnail, Full-Scan, best Static-depth-1/2, and Oracle 2-step headroom."""
    sc = StrictRevealCache(backing_cache)
    env = ObservationTreeEnv(samples, sc, n_actions=n_actions, max_depth=max_depth)
    wm_dummy = CounterfactualWorldModelEnsemble(n_members=3, n_classes=4, n_actions=n_actions)

    thumb_ev, _ = _simulate_policy_on_env(StaticPolicy(()), samples, env, wm_dummy, False, False, reveal_on_demand=True)
    # Static depth-1 baselines: always take fixed action a.
    d1_evs = [
        _simulate_policy_on_env(StaticPolicy((a,)), samples, env, wm_dummy, False, False, reveal_on_demand=True)[0]
        for a in range(n_actions)
    ]
    best_d1 = max(d1_evs, key=lambda e: e.acc)
    # Static depth-2 baselines (fixed pairs).
    d2_evs = [
        _simulate_policy_on_env(StaticPolicy((a1, a2)), samples, env, wm_dummy, False, False, reveal_on_demand=True)[0]
        for a1 in range(n_actions)
        for a2 in range(n_actions)
    ]
    best_d2 = max(d2_evs, key=lambda e: e.acc)
    # Oracle 2-step upper bound per question.
    oracle_correct = 0
    for s in samples:
        ok = False
        r = env.reveal(s.sample_id, ())
        if int(r["pred_idx"]) == s.answer_idx:
            ok = True
        else:
            for a1 in range(n_actions):
                n1 = env.reveal(s.sample_id, (a1,))
                if int(n1["pred_idx"]) == s.answer_idx:
                    ok = True
                    break
                if max_depth >= 2:
                    for a2 in range(n_actions):
                        n2 = env.reveal(s.sample_id, (a1, a2))
                        if int(n2["pred_idx"]) == s.answer_idx:
                            ok = True
                            break
                if ok:
                    break
        oracle_correct += int(ok)
    oracle_acc = oracle_correct / max(1, len(samples))

    greedy_ev, _ = _simulate_policy_on_env(GreedyInfoGainPolicy(0.45), samples, env, wm_dummy, False, False, reveal_on_demand=True)
    return {
        "thumbnail_acc": thumb_ev.acc,
        "thumbnail_tokens": thumb_ev.mean_tokens,
        "best_static_d1_acc": best_d1.acc,
        "best_static_d1_tokens": best_d1.mean_tokens,
        "best_static_d2_acc": best_d2.acc,
        "best_static_d2_tokens": best_d2.mean_tokens,
        "greedy_entropy_acc": greedy_ev.acc,
        "oracle_2step_acc": oracle_acc,
        "oracle_headroom_pp": (oracle_acc - thumb_ev.acc) * 100.0,
    }
