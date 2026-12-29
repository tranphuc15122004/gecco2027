"""Exact tight cell-conditioned upper bounds for partially observed MAP-Elites."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Mapping, Sequence


def bin_index_exact(pos_count: int, group_size: int, n_bins: int) -> int:
    """Exact integer binning of pos_count / group_size into [0, n_bins - 1]."""
    if group_size <= 0 or n_bins <= 0:
        raise ValueError("group_size and n_bins must be positive")
    pos_clamped = max(0, min(group_size, int(pos_count)))
    return min(n_bins - 1, (pos_clamped * n_bins) // group_size)


def cell_feasible_interval(
    p_obs: int,
    r_g: int,
    group_size: int,
    bin_idx: int,
    n_bins: int,
) -> tuple[int, int] | None:
    """Return exact [k_min, k_max] in [0, r_g] putting group pos_count into `bin_idx`."""
    if bin_idx < 0 or bin_idx >= n_bins:
        return None
    # bin_idx * K <= pos * n_bins < (bin_idx + 1) * K (inclusive upper bound for last bin)
    pos_lo = (bin_idx * group_size + n_bins - 1) // n_bins  # ceil(bin_idx * K / n_bins)
    if bin_idx == n_bins - 1:
        pos_hi = group_size
    else:
        num = (bin_idx + 1) * group_size
        pos_hi = (num - 1) // n_bins  # largest int with pos * n_bins < (bin_idx + 1) * K
    k_lo = max(0, pos_lo - p_obs)
    k_hi = min(r_g, pos_hi - p_obs)
    if k_lo > k_hi:
        return None
    return (k_lo, k_hi)


def interval_distance(target: int, interval: tuple[int, int]) -> int:
    """Minimum |k - target| for integer k in [interval[0], interval[1]]."""
    lo, hi = interval
    if target < lo:
        return lo - target
    if target > hi:
        return target - hi
    return 0


@dataclass
class PartialEvalState:
    """Exact sufficient statistics of a partially evaluated candidate."""

    e_obs: int
    group_p_obs: list[int]
    group_r: list[int]
    group_n_neg: list[int]
    group_k: list[int]
    n_bins: int

    @property
    def total_k(self) -> int:
        return sum(self.group_k)

    @property
    def remaining(self) -> int:
        return sum(self.group_r)

    def copy(self) -> PartialEvalState:
        return PartialEvalState(
            e_obs=self.e_obs,
            group_p_obs=list(self.group_p_obs),
            group_r=list(self.group_r),
            group_n_neg=list(self.group_n_neg),
            group_k=list(self.group_k),
            n_bins=self.n_bins,
        )

    def update(self, group_idx: int, label: int, verdict: int) -> None:
        self.group_r[group_idx] -= 1
        if label == 0:
            self.group_n_neg[group_idx] -= 1
        if verdict == 1:
            self.group_p_obs[group_idx] += 1
        if verdict != label:
            self.e_obs += 1


def reachable_cells_and_bounds(
    state: PartialEvalState,
) -> list[tuple[tuple[int, ...], float]]:
    """Compute every reachable cell c and its tight attainable upper bound U_c(x)."""
    n_groups = len(state.group_k)
    total_k = state.total_k
    per_group_opts: list[list[tuple[int, int]]] = []
    for g in range(n_groups):
        opts_g: list[tuple[int, int]] = []
        p_obs = state.group_p_obs[g]
        r_g = state.group_r[g]
        n_neg = state.group_n_neg[g]
        k_g = state.group_k[g]
        for b in range(state.n_bins):
            iv = cell_feasible_interval(p_obs, r_g, k_g, b, state.n_bins)
            if iv is not None:
                max_err_g = r_g - interval_distance(n_neg, iv)
                opts_g.append((b, max_err_g))
        per_group_opts.append(opts_g)

    out: list[tuple[tuple[int, ...], float]] = []
    for combo in itertools.product(*per_group_opts):
        cell = tuple(x[0] for x in combo)
        err_rem = sum(x[1] for x in combo)
        out.append((cell, (state.e_obs + err_rem) / total_k))
    return out


def check_joint_rejection(
    state: PartialEvalState,
    archive: Mapping[tuple[int, ...], float],
) -> tuple[bool, int]:
    """Return (should_reject, n_competitive_cells).

    Rejects strictly if EVERY reachable cell c has U_c(x) <= archive[c] (empty=-inf).
    Ties preserve the incumbent, matching strict replacement (f_new > f_old).
    """
    n_comp = 0
    for cell, u_c in reachable_cells_and_bounds(state):
        inc = archive.get(cell, -math.inf)
        if u_c > inc:
            n_comp += 1
    return (n_comp == 0, n_comp)


def check_scalar_rejection(
    state: PartialEvalState,
    archive: Mapping[tuple[int, ...], float],
) -> bool:
    """Strong scalar racing competitor over reachable cells (ignores cell-error coupling)."""
    u_global = (state.e_obs + state.remaining) / state.total_k
    for cell, _ in reachable_cells_and_bounds(state):
        inc = archive.get(cell, -math.inf)
        if u_global > inc:
            return False
    return True


def make_initial_state(
    group_labels: Sequence[Sequence[int]],
    n_bins: int,
) -> PartialEvalState:
    """Build initial partial state before any judge query has been executed."""
    group_k = [len(gl) for gl in group_labels]
    group_n_neg = [sum(1 for y in gl if int(y) == 0) for gl in group_labels]
    return PartialEvalState(
        e_obs=0,
        group_p_obs=[0] * len(group_labels),
        group_r=list(group_k),
        group_n_neg=group_n_neg,
        group_k=group_k,
        n_bins=int(n_bins),
    )


def exact_cell_and_fitness(
    group_labels: Sequence[Sequence[int]],
    group_verdicts: Sequence[Sequence[int]],
    n_bins: int,
) -> tuple[tuple[int, ...], float]:
    """Ground-truth final cell and fitness for a fully evaluated candidate."""
    cells = []
    errors = 0
    total = 0
    for gl, gv in zip(group_labels, group_verdicts):
        pos = sum(int(v) for v in gv)
        cells.append(bin_index_exact(pos, len(gl), n_bins))
        errors += sum(1 for y, v in zip(gl, gv) if int(y) != int(v))
        total += len(gl)
    return tuple(cells), errors / max(1, total)
