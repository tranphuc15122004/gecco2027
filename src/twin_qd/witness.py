"""Witness definitions, provisional pool, confirmed archive, diagnostics, and minimax regret."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class WitnessCandidate:
    """Single evaluated tuple (h1, h2, u, v, g) in canonical orientation (m1 >= m2)."""

    env_name: str
    method: str
    anchor_seed: int
    h1_state: np.ndarray
    h2_state: np.ndarray
    goal_state: np.ndarray
    u_actions: np.ndarray  # [B, d_a]
    v_actions: np.ndarray  # [B, d_a]
    d0: float
    j1_u: float
    j1_v: float
    j2_u: float
    j2_v: float
    jhat1_u: float
    jhat1_v: float
    jhat2_u: float
    jhat2_v: float
    m1: float
    m2: float
    mhat1: float
    mhat2: float
    score: float
    t_div_frac: float
    category: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def min_m(self) -> float:
        return min(self.m1, self.m2)

    @property
    def min_mhat(self) -> float:
        return min(self.mhat1, self.mhat2)

    def blindness_type(self, eps_pred: float) -> str:
        if self.min_mhat > eps_pred:
            return "not_blind"
        if max(self.mhat1, self.mhat2) < -eps_pred:
            return "confident_inversion"
        if abs(self.mhat1) <= eps_pred and abs(self.mhat2) <= eps_pred:
            return "ambiguity"
        return "one_sided_failure"

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "env_name": self.env_name,
            "method": self.method,
            "anchor_seed": int(self.anchor_seed),
            "d0": float(self.d0),
            "j1_u": float(self.j1_u),
            "j1_v": float(self.j1_v),
            "j2_u": float(self.j2_u),
            "j2_v": float(self.j2_v),
            "m1": float(self.m1),
            "m2": float(self.m2),
            "mhat1": float(self.mhat1),
            "mhat2": float(self.mhat2),
            "score": float(self.score),
            "t_div_frac": float(self.t_div_frac),
            "category": self.category,
            "h1_state": [float(x) for x in np.asarray(self.h1_state).tolist()],
            "h2_state": [float(x) for x in np.asarray(self.h2_state).tolist()],
            "goal_state": [float(x) for x in np.asarray(self.goal_state).tolist()],
            "u_actions": np.asarray(self.u_actions).tolist(),
            "v_actions": np.asarray(self.v_actions).tolist(),
        }


@dataclass
class DiagnosticFunnel:
    """All 15 mandatory Astra diagnostic counters per method/environment."""

    constructed_pairs: int = 0
    invalid_physics: int = 0
    prescreen_rejected: int = 0
    atomic_interactions: int = 0
    latent_ok: int = 0
    physical_ok: int = 0
    blindness_ok: int = 0
    latent_and_physical_ok: int = 0
    all_three_predicates_ok: int = 0
    provisional_unique_cells: int = 0
    primary_replay_pass: int = 0
    fresh_replay_pass: int = 0
    shared_regret_pass: int = 0
    first_block_regret_pass: int = 0
    confirmed_unique_witnesses: int = 0
    # Useful joint quantiles recorded at end of search.
    d0_samples: list[float] = field(default_factory=list, repr=False)
    min_m_samples: list[float] = field(default_factory=list, repr=False)
    min_mhat_samples: list[float] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k not in ("d0_samples", "min_m_samples", "min_mhat_samples")}
        if self.d0_samples:
            d["d0_quantiles"] = [round(float(np.quantile(self.d0_samples, q)), 5) for q in (0.05, 0.25, 0.50, 0.95)]
        if self.min_m_samples:
            d["min_m_quantiles"] = [round(float(np.quantile(self.min_m_samples, q)), 5) for q in (0.05, 0.50, 0.95, 1.0)]
        if self.min_mhat_samples:
            d["min_mhat_quantiles"] = [round(float(np.quantile(self.min_mhat_samples, q)), 5) for q in (0.05, 0.50, 0.95)]
        return d


def canonicalize_orientation(
    j1_u: float,
    j1_v: float,
    j2_u: float,
    j2_v: float,
    jhat1_u: float,
    jhat1_v: float,
    jhat2_u: float,
    jhat2_v: float,
) -> tuple[bool, float, float, float, float]:
    """Choose orientation in {(u,v), (v,u)} maximizing min(m1, m2) and compute signed (mhat1, mhat2) in THAT orientation."""
    m1_a = float(j1_u - j1_v)
    m2_a = float(j2_v - j2_u)
    m1_b = float(j1_v - j1_u)
    m2_b = float(j2_u - j2_v)
    if min(m1_a, m2_a) >= min(m1_b, m2_b):
        return False, m1_a, m2_a, float(jhat1_u - jhat1_v), float(jhat2_v - jhat2_u)
    return True, m1_b, m2_b, float(jhat1_v - jhat1_u), float(jhat2_u - jhat2_v)


def compute_search_score(
    m1: float,
    m2: float,
    mhat1: float,
    mhat2: float,
    d0: float,
    tau0: float,
    eps_pred: float,
    lam_pred: float = 2.0,
    lam_lat: float = 2.0,
) -> float:
    """Continuous coevolutionary search fitness (strictly distinct from hard confirmation!)."""
    return float(
        min(m1, m2)
        - lam_pred * max(0.0, min(mhat1, mhat2) - eps_pred)
        - lam_lat * max(0.0, d0 - tau0)
    )


def check_hard_predicates(
    d0: float,
    m1: float,
    m2: float,
    mhat1: float,
    mhat2: float,
    tau0: float,
    eps_pred: float,
    gamma: float = 0.10,
) -> dict[str, bool]:
    """Hard Definition-1 Boolean predicates (before perturbation replay & regret checks)."""
    lat_ok = bool(np.isfinite(d0) and float(d0) <= float(tau0))
    pred_ok = bool(np.isfinite(mhat1) and np.isfinite(mhat2) and min(float(mhat1), float(mhat2)) <= float(eps_pred))
    phys_ok = bool(np.isfinite(m1) and np.isfinite(m2) and min(float(m1), float(m2)) >= float(gamma))
    return {
        "latent_proximity": lat_ok,
        "predicted_blindness": pred_ok,
        "physical_reversal": phys_ok,
        "all_pass": lat_ok and pred_ok and phys_ok,
    }


def compute_minimax_regret_from_matrix(
    v1: float,
    v2: float,
    j1_candidates: np.ndarray,
    j2_candidates: np.ndarray,
) -> tuple[float, int]:
    """Exact minimax regret min_w max(V1 - J1(w), V2 - J2(w))."""
    j1 = np.asarray(j1_candidates, dtype=np.float64)
    j2 = np.asarray(j2_candidates, dtype=np.float64)
    if j1.shape != j2.shape or j1.size == 0:
        raise ValueError("Candidate return arrays must be non-empty and identically shaped")
    regrets = np.maximum(float(v1) - j1, float(v2) - j2)
    best_idx = int(np.argmin(regrets))
    return float(regrets[best_idx]), best_idx


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = float(successes) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


class WitnessArchive:
    """Separate 10 x 5 x C Witness Archive A_wit (supports top-K provisional pool to prevent fragile displacement)."""

    def __init__(self, n_d0_bins: int = 10, n_tdiv_bins: int = 5, per_cell_cap: int = 1) -> None:
        self.n_d0_bins = int(n_d0_bins)
        self.n_tdiv_bins = int(n_tdiv_bins)
        self.per_cell_cap = max(1, int(per_cell_cap))
        self.cell_lists: dict[tuple[int, int, str], list[WitnessCandidate]] = {}

    def _key(self, cand: WitnessCandidate, tau0: float) -> tuple[int, int, str]:
        d_ratio = np.clip(cand.d0 / max(tau0, 1e-8), 0.0, 0.999999)
        t_ratio = np.clip(cand.t_div_frac, 0.0, 0.999999)
        b_d = int(d_ratio * self.n_d0_bins)
        b_t = int(t_ratio * self.n_tdiv_bins)
        return (b_d, b_t, str(cand.category))

    def try_insert(self, cand: WitnessCandidate, tau0: float) -> bool:
        key = self._key(cand, tau0)
        bucket = self.cell_lists.setdefault(key, [])
        bucket.append(cand)
        bucket.sort(key=lambda c: (-c.min_m, c.d0))
        if len(bucket) > self.per_cell_cap:
            dropped = bucket.pop()
            return dropped is not cand
        return True

    def num_unique_cells(self) -> int:
        return sum(1 for v in self.cell_lists.values() if v)

    def all_witnesses(self) -> list[WitnessCandidate]:
        out: list[WitnessCandidate] = []
        for bucket in self.cell_lists.values():
            out.extend(bucket)
        return out

    def __len__(self) -> int:
        return self.num_unique_cells()


class HallOfFame:
    """Non-circular FIFO Hall-of-Fame buffer seeded at gen 0 with random valid individuals."""

    def __init__(self, cap: int = 64) -> None:
        self.cap = int(cap)
        self.items: list[np.ndarray] = []

    def add(self, vec: np.ndarray) -> None:
        arr = np.asarray(vec, dtype=np.float64).copy()
        self.items.append(arr)
        if len(self.items) > self.cap:
            self.items.pop(0)

    def sample(self, k: int, rng: np.random.Generator) -> list[np.ndarray]:
        if not self.items or k <= 0:
            return []
        if len(self.items) >= k:
            idxs = rng.choice(len(self.items), size=k, replace=False)
        else:
            idxs = rng.integers(0, len(self.items), size=k)
        return [self.items[int(i)].copy() for i in idxs]

    def __len__(self) -> int:
        return len(self.items)
