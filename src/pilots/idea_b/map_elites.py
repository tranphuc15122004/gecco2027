"""MAP-Elites algorithms for Idea B: Exhaustive, Scalar Racing, CertReject-ME, Batched."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from .bounds import (
    check_joint_rejection,
    check_scalar_rejection,
    exact_cell_and_fitness,
    make_initial_state,
)
from .minigrid_domain import (
    bounded_mutate,
    genome_to_vector,
    random_genome,
    uniform_crossover,
    vns_local_neighbor,
)


def _propose_sequence(n_candidates: int, seed: int, init_frac: float = 0.15) -> list[tuple[int, ...]]:
    """Pre-generate deterministic candidate RNG helper (independent proposal hook)."""
    rng = np.random.default_rng(seed)
    n_init = max(4, int(n_candidates * init_frac))
    return [random_genome(rng) for _ in range(n_init)]


def _next_candidate(
    idx: int,
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]],
    init_pool: list[tuple[int, ...]],
    rng: np.random.Generator,
) -> tuple[int, ...]:
    if idx < len(init_pool) or not archive_genomes:
        return init_pool[idx] if idx < len(init_pool) else random_genome(rng)
    keys = list(archive_genomes.keys())
    g1 = archive_genomes[keys[int(rng.integers(0, len(keys)))]]
    r = rng.random()
    if r < 0.40 and len(keys) >= 2:
        g2 = archive_genomes[keys[int(rng.integers(0, len(keys)))]]
        return bounded_mutate(uniform_crossover(g1, g2, rng), rng, p_mut=0.2)
    if r < 0.75:
        return bounded_mutate(g1, rng, p_mut=0.28)
    return vns_local_neighbor(g1, k_step=2, rng=rng)


def _archive_equal(a: dict[tuple[int, ...], float], b: dict[tuple[int, ...], float]) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    return all(math.isclose(a[k], b[k], rel_tol=0.0, abs_tol=1e-12) for k in a)


def run_exhaustive_me(
    group_labels: Sequence[Sequence[int]],
    eval_item_fn: Callable[[tuple[int, ...], int, int], int],
    n_bins: int = 4,
    n_candidates: int = 256,
    seed: int = 0,
    eval_batch_fn: Callable[[list[tuple[tuple[int, ...], int, int]]], list[int]] | None = None,
) -> dict[str, Any]:
    """Exact Exhaustive MAP-Elites reference (optionally batched per candidate)."""
    rng = np.random.default_rng(seed)
    init_pool = _propose_sequence(n_candidates, seed)
    archive: dict[tuple[int, ...], float] = {}
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]] = {}
    history: list[dict[tuple[int, ...], float]] = []
    total_evals = 0

    for idx in range(n_candidates):
        genome = _next_candidate(idx, archive_genomes, init_pool, rng)
        gv: list[list[int]] = []
        if eval_batch_fn is not None:
            reqs = [
                (genome, g_idx, l_idx)
                for g_idx, gl in enumerate(group_labels)
                for l_idx in range(len(gl))
            ]
            flat_v = [int(v) for v in eval_batch_fn(reqs)]
            total_evals += len(flat_v)
            off = 0
            for gl in group_labels:
                m = len(gl)
                gv.append(flat_v[off : off + m])
                off += m
        else:
            for g_idx, gl in enumerate(group_labels):
                row = [int(eval_item_fn(genome, g_idx, l_idx)) for l_idx in range(len(gl))]
                total_evals += len(row)
                gv.append(row)
        cell, fit = exact_cell_and_fitness(group_labels, gv, n_bins)
        if fit > archive.get(cell, -math.inf):
            archive[cell] = fit
            archive_genomes[cell] = genome
        history.append(dict(archive))

    return {
        "archive": archive,
        "archive_genomes": archive_genomes,
        "history": history,
        "total_evals": total_evals,
        "qd_score": float(sum(archive.values())),
        "coverage": len(archive) / float(n_bins ** len(group_labels)),
    }


def _run_certified_me(
    group_labels: Sequence[Sequence[int]],
    eval_item_fn: Callable[[tuple[int, ...], int, int], int],
    n_bins: int,
    n_candidates: int,
    seed: int,
    mode: str,  # "joint" or "scalar"
    orderer: Any = None,
    reference_history: list[dict[tuple[int, ...], float]] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    init_pool = _propose_sequence(n_candidates, seed)
    archive: dict[tuple[int, ...], float] = {}
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]] = {}
    total_evals = 0
    exact_matches = 0
    early_rejected = 0

    flat_items: list[tuple[int, int, int, int]] = []  # (global_idx, g_idx, l_idx, label)
    gid = 0
    for g_idx, gl in enumerate(group_labels):
        for l_idx, lbl in enumerate(gl):
            flat_items.append((gid, g_idx, l_idx, int(lbl)))
            gid += 1

    for idx in range(n_candidates):
        genome = _next_candidate(idx, archive_genomes, init_pool, rng)
        gvec = genome_to_vector(genome)
        state = make_initial_state(group_labels, n_bins)
        remaining = list(flat_items)
        rejected = False

        while remaining:
            if mode == "joint":
                should_rej, _ = check_joint_rejection(state, archive)
            else:
                should_rej = check_scalar_rejection(state, archive)
            if should_rej:
                rejected = True
                early_rejected += 1
                break

            if orderer is None:
                pick_pos = 0
            else:
                rem_light = [(x[0], x[1], x[3]) for x in remaining]
                pick_pos = orderer.choose_next(gvec, rem_light, state, archive)
            item_gid, g_idx, l_idx, lbl = remaining.pop(pick_pos)
            verdict = int(eval_item_fn(genome, g_idx, l_idx))
            total_evals += 1
            state.update(g_idx, lbl, verdict)
            if orderer is not None:
                orderer.observe(gvec, item_gid, lbl, verdict)

        if not rejected:
            cell = tuple(
                min(n_bins - 1, (state.group_p_obs[g] * n_bins) // state.group_k[g])
                for g in range(len(group_labels))
            )
            fit = state.e_obs / state.total_k
            if fit > archive.get(cell, -math.inf):
                archive[cell] = fit
                archive_genomes[cell] = genome

        if reference_history is not None:
            if _archive_equal(archive, reference_history[idx]):
                exact_matches += 1

    return {
        "archive": archive,
        "archive_genomes": archive_genomes,
        "total_evals": total_evals,
        "early_rejected": early_rejected,
        "qd_score": float(sum(archive.values())),
        "coverage": len(archive) / float(n_bins ** len(group_labels)),
        "exact_match_rate": (
            exact_matches / float(n_candidates) if reference_history is not None else None
        ),
    }


def run_cert_reject_me(
    group_labels: Sequence[Sequence[int]],
    eval_item_fn: Callable[[tuple[int, ...], int, int], int],
    n_bins: int = 4,
    n_candidates: int = 256,
    seed: int = 0,
    orderer: Any = None,
    reference_history: list[dict[tuple[int, ...], float]] | None = None,
) -> dict[str, Any]:
    return _run_certified_me(
        group_labels, eval_item_fn, n_bins, n_candidates, seed, "joint", orderer, reference_history
    )


def run_scalar_racing_me(
    group_labels: Sequence[Sequence[int]],
    eval_item_fn: Callable[[tuple[int, ...], int, int], int],
    n_bins: int = 4,
    n_candidates: int = 256,
    seed: int = 0,
    orderer: Any = None,
    reference_history: list[dict[tuple[int, ...], float]] | None = None,
) -> dict[str, Any]:
    return _run_certified_me(
        group_labels, eval_item_fn, n_bins, n_candidates, seed, "scalar", orderer, reference_history
    )


def run_fixed_budget_partial_me(
    group_labels: Sequence[Sequence[int]],
    eval_item_fn: Callable[[tuple[int, ...], int, int], int],
    n_bins: int = 4,
    n_candidates: int = 256,
    keep_frac: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Naive multi-fidelity baseline: evaluate only `keep_frac` of items per candidate."""
    rng = np.random.default_rng(seed)
    init_pool = _propose_sequence(n_candidates, seed)
    archive: dict[tuple[int, ...], float] = {}
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]] = {}
    total_evals = 0
    for idx in range(n_candidates):
        genome = _next_candidate(idx, archive_genomes, init_pool, rng)
        gv_part = []
        gl_part = []
        for g_idx, gl in enumerate(group_labels):
            m = max(1, int(round(len(gl) * keep_frac)))
            gv_part.append([int(eval_item_fn(genome, g_idx, l_idx)) for l_idx in range(m)])
            gl_part.append(list(gl[:m]))
            total_evals += m
        cell, fit = exact_cell_and_fitness(gl_part, gv_part, n_bins)
        if fit > archive.get(cell, -math.inf):
            archive[cell] = fit
            archive_genomes[cell] = genome
    return {
        "archive": archive,
        "archive_genomes": archive_genomes,
        "total_evals": total_evals,
        "qd_score": float(sum(archive.values())),
        "coverage": len(archive) / float(n_bins ** len(group_labels)),
    }


def run_batched_cert_reject_me(
    group_labels: Sequence[Sequence[int]],
    eval_batch_fn: Callable[[list[tuple[tuple[int, ...], int, int]]], list[int]],
    n_bins: int = 4,
    n_candidates: int = 256,
    batch_size: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Dynamic candidate batching for GPU throughput while preserving archive semantics.

    Each active slot evaluates 1 remaining item per GPU batch step and immediately drops
    certified-rejected candidates so GPU slots stay full.
    """
    rng = np.random.default_rng(seed)
    init_pool = _propose_sequence(n_candidates, seed)
    archive: dict[tuple[int, ...], float] = {}
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]] = {}
    flat_items = [
        (g_idx, l_idx, int(lbl))
        for g_idx, gl in enumerate(group_labels)
        for l_idx, lbl in enumerate(gl)
    ]

    next_idx = 0
    active: list[dict[str, Any]] = []
    total_evals = 0

    def _refill() -> None:
        nonlocal next_idx
        while len(active) < batch_size and next_idx < n_candidates:
            genome = _next_candidate(next_idx, archive_genomes, init_pool, rng)
            active.append({
                "genome": genome,
                "state": make_initial_state(group_labels, n_bins),
                "remaining": list(flat_items),
            })
            next_idx += 1

    _refill()
    while active:
        # Filter certified rejections before launching the GPU batch.
        survivors = []
        for slot in active:
            rej, _ = check_joint_rejection(slot["state"], archive)
            if rej:
                continue
            if not slot["remaining"]:
                st = slot["state"]
                cell = tuple(
                    min(n_bins - 1, (st.group_p_obs[g] * n_bins) // st.group_k[g])
                    for g in range(len(group_labels))
                )
                fit = st.e_obs / st.total_k
                if fit > archive.get(cell, -math.inf):
                    archive[cell] = fit
                    archive_genomes[cell] = slot["genome"]
                continue
            survivors.append(slot)
        active = survivors
        _refill()
        if not active:
            break

        batch_req = []
        popped = []
        for slot in active:
            g_idx, l_idx, lbl = slot["remaining"].pop(0)
            batch_req.append((slot["genome"], g_idx, l_idx))
            popped.append((g_idx, lbl))
        verdicts = eval_batch_fn(batch_req)
        total_evals += len(verdicts)
        for slot, (g_idx, lbl), v in zip(active, popped, verdicts):
            slot["state"].update(g_idx, lbl, int(v))

    return {
        "archive": archive,
        "archive_genomes": archive_genomes,
        "total_evals": total_evals,
        "qd_score": float(sum(archive.values())),
        "coverage": len(archive) / float(n_bins ** len(group_labels)),
    }


def run_batched_exhaustive_me(
    group_labels: Sequence[Sequence[int]],
    eval_batch_fn: Callable[[list[tuple[tuple[int, ...], int, int]]], list[int]],
    n_bins: int = 4,
    n_candidates: int = 256,
    batch_size: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Matched batched Exhaustive MAP-Elites (same active-slot loop without rejection)."""
    rng = np.random.default_rng(seed)
    init_pool = _propose_sequence(n_candidates, seed)
    archive: dict[tuple[int, ...], float] = {}
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]] = {}
    flat_items = [
        (g_idx, l_idx, int(lbl))
        for g_idx, gl in enumerate(group_labels)
        for l_idx, lbl in enumerate(gl)
    ]

    next_idx = 0
    active: list[dict[str, Any]] = []
    total_evals = 0

    def _refill() -> None:
        nonlocal next_idx
        while len(active) < batch_size and next_idx < n_candidates:
            genome = _next_candidate(next_idx, archive_genomes, init_pool, rng)
            active.append({
                "genome": genome,
                "state": make_initial_state(group_labels, n_bins),
                "remaining": list(flat_items),
            })
            next_idx += 1

    _refill()
    while active:
        survivors = []
        for slot in active:
            if not slot["remaining"]:
                st = slot["state"]
                cell = tuple(
                    min(n_bins - 1, (st.group_p_obs[g] * n_bins) // st.group_k[g])
                    for g in range(len(group_labels))
                )
                fit = st.e_obs / st.total_k
                if fit > archive.get(cell, -math.inf):
                    archive[cell] = fit
                    archive_genomes[cell] = slot["genome"]
                continue
            survivors.append(slot)
        active = survivors
        _refill()
        if not active:
            break

        batch_req = []
        popped = []
        for slot in active:
            g_idx, l_idx, lbl = slot["remaining"].pop(0)
            batch_req.append((slot["genome"], g_idx, l_idx))
            popped.append((g_idx, lbl))
        verdicts = eval_batch_fn(batch_req)
        total_evals += len(verdicts)
        for slot, (g_idx, lbl), v in zip(active, popped, verdicts):
            slot["state"].update(g_idx, lbl, int(v))

    return {
        "archive": archive,
        "archive_genomes": archive_genomes,
        "total_evals": total_evals,
        "qd_score": float(sum(archive.values())),
        "coverage": len(archive) / float(n_bins ** len(group_labels)),
    }


def run_dsage_surrogate_me(
    group_labels: Sequence[Sequence[int]],
    eval_item_fn: Callable[[tuple[int, ...], int, int], int],
    n_bins: int = 4,
    n_candidates: int = 256,
    eval_budget: int | None = None,
    seed: int = 0,
    reference_archive: dict[tuple[int, ...], float] | None = None,
) -> dict[str, Any]:
    """DSAGE-style surrogate MAP-Elites baseline (no exact certification).

    Warm-starts an online Ridge surrogate predicting (fitness, per-group positive rates),
    audits only surrogate-promising candidates within `eval_budget`, then evaluates the
    final archive genomes on ground truth strictly for reporting corruption/QD-score.
    """
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(seed)
    init_pool = _propose_sequence(n_candidates, seed)
    total_k = sum(len(gl) for gl in group_labels)
    budget = int(eval_budget) if eval_budget is not None else max(total_k, (n_candidates * total_k) // 2)
    n_groups = len(group_labels)
    n_warmup = max(6, min(n_candidates, int(n_candidates * 0.10)))

    archive: dict[tuple[int, ...], float] = {}
    archive_genomes: dict[tuple[int, ...], tuple[int, ...]] = {}
    X_fit: list[list[float]] = []
    y_fit: list[float] = []
    y_pg: list[list[float]] = [[] for _ in range(n_groups)]
    total_evals = 0

    fit_model: Ridge | None = None
    pg_models: list[Ridge] = []

    def _refit() -> None:
        nonlocal fit_model, pg_models
        if len(X_fit) < 6:
            return
        X_arr = np.asarray(X_fit, dtype=np.float64)
        fm = Ridge(alpha=1.0)
        fm.fit(X_arr, np.asarray(y_fit, dtype=np.float64))
        fit_model = fm
        pg_models = []
        for g in range(n_groups):
            pm = Ridge(alpha=1.0)
            pm.fit(X_arr, np.asarray(y_pg[g], dtype=np.float64))
            pg_models.append(pm)

    def _eval_full(genome: tuple[int, ...]) -> tuple[tuple[int, ...], float, list[float]]:
        nonlocal total_evals
        gv = []
        for g_idx, gl in enumerate(group_labels):
            row = [int(eval_item_fn(genome, g_idx, l_idx)) for l_idx in range(len(gl))]
            total_evals += len(row)
            gv.append(row)
        cell, fit = exact_cell_and_fitness(group_labels, gv, n_bins)
        pgs = [sum(row) / max(1, len(row)) for row in gv]
        return cell, fit, pgs

    for idx in range(n_candidates):
        genome = _next_candidate(idx, archive_genomes, init_pool, rng)
        gvec = genome_to_vector(genome)

        must_eval = idx < n_warmup or fit_model is None
        if not must_eval:
            gv_np = np.asarray(gvec, dtype=np.float64).reshape(1, -1)
            pred_fit = float(np.clip(fit_model.predict(gv_np)[0], 0.0, 1.0))
            pred_cell = tuple(
                min(n_bins - 1, max(0, int(float(np.clip(pm.predict(gv_np)[0], 0.0, 0.9999)) * n_bins)))
                for pm in pg_models
            )
            inc = archive.get(pred_cell, -math.inf)
            if pred_cell not in archive or pred_fit >= inc - 0.03:
                must_eval = True

        if must_eval and total_evals + total_k <= budget:
            cell, fit, pgs = _eval_full(genome)
            X_fit.append(gvec)
            y_fit.append(fit)
            for g in range(n_groups):
                y_pg[g].append(pgs[g])
            if fit > archive.get(cell, -math.inf):
                archive[cell] = fit
                archive_genomes[cell] = genome
            if len(X_fit) >= 6 and (len(X_fit) % 4 == 0):
                _refit()

    exact_match = None
    corruption_rate = None
    if reference_archive is not None:
        all_cells = set(reference_archive.keys()) | set(archive.keys())
        mismatches = sum(
            1 for c in all_cells
            if (c not in archive) or (c not in reference_archive) or (abs(archive[c] - reference_archive[c]) > 1e-12)
        )
        exact_match = 1.0 if mismatches == 0 else 0.0
        corruption_rate = mismatches / max(1, len(reference_archive))

    return {
        "archive": archive,
        "archive_genomes": archive_genomes,
        "total_evals": total_evals,
        "qd_score": float(sum(archive.values())),
        "coverage": len(archive) / float(n_bins ** n_groups),
        "exact_match_rate": exact_match,
        "archive_corruption_rate": corruption_rate,
    }
