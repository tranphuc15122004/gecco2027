"""Synthetic controlled-bias QD landscape & Proposition 1 verification."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def compute_morans_i(coords: np.ndarray, values: np.ndarray, bandwidth: float = 0.25) -> float:
    """Global Moran's I spatial autocorrelation diagnostic for judge bias residuals."""
    c = np.asarray(coords, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if n < 4 or np.std(v) < 1e-12:
        return 0.0
    d2 = cdist(c, c, metric="sqeuclidean")
    W = np.exp(-d2 / max(1e-8, 2.0 * bandwidth * bandwidth))
    np.fill_diagonal(W, 0.0)
    w_sum = float(W.sum())
    if w_sum <= 1e-12:
        return 0.0
    z = v - v.mean()
    num = float(z @ (W @ z))
    den = float(np.sum(z * z))
    return float((n / w_sum) * (num / den))


class SyntheticBiasedLandscape:
    """Continuous 4D [0,1]^4 landscape x=(d1, d2, z1, z2) with within-cell judge bias.

    - d=(d1, d2) is the 2D behavioral descriptor binning cells.
    - z=(z1, z2) are judge-observable auxiliary features varying within each cell.
    - True fitness is multi-modal over d and prefers moderate z=(0.25, 0.25).
    - Smooth bias b(d, z) inflates high z values smoothly across d, inducing genuine
      within-cell Winner's Curse illusions that resampling alone cannot eliminate.
    """

    def __init__(
        self,
        n_bins: int = 8,
        sigma_b: float = 0.30,
        lengthscale: float = 0.45,
        sigma_eps: float = 0.06,
        non_smooth: bool = False,
        seed: int = 0,
    ) -> None:
        self.n_bins = int(n_bins)
        self.sigma_b = float(sigma_b)
        self.lengthscale = float(lengthscale)
        self.sigma_eps = float(sigma_eps)
        self.non_smooth = bool(non_smooth)
        self.rng = np.random.default_rng(seed)

        # Build a deterministic smooth RBF bias field over 4D anchor centers.
        n_anchors = 32
        self._anchors = self.rng.uniform(0.0, 1.0, size=(n_anchors, 4))
        K_aa = np.exp(-cdist(self._anchors, self._anchors, "sqeuclidean") / max(1e-6, 2.0 * lengthscale**2))
        K_aa += np.eye(n_anchors) * 1e-4
        raw = self.rng.multivariate_normal(np.zeros(n_anchors), K_aa)
        raw = raw / max(1e-8, float(np.std(raw)))
        self._alpha = np.linalg.solve(K_aa, raw)

        # Multi-modal rugged true fitness landscape over d (intentionally LESS smooth than bias b).
        self._peaks = self.rng.uniform(0.05, 0.95, size=(12, 2))
        self._peak_w = self.rng.uniform(0.45, 0.95, size=12)

    @staticmethod
    def _pad4(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.size >= 4:
            return np.clip(arr[:4], 0.0, 1.0)
        out = np.full(4, 0.5, dtype=np.float64)
        out[: min(arr.size, 4)] = np.clip(arr[:4], 0.0, 1.0)
        return out

    def _hash_seed(self, x: np.ndarray) -> int:
        q = np.rint(self._pad4(x) * 1e6).astype(np.int64)
        return int(abs(hash(q.tobytes())) % (2**31 - 1))

    def descriptor(self, x: np.ndarray) -> np.ndarray:
        return self._pad4(x)[:2]

    def cell(self, x: np.ndarray) -> tuple[int, int]:
        d = self.descriptor(x)
        return (
            min(self.n_bins - 1, int(d[0] * self.n_bins)),
            min(self.n_bins - 1, int(d[1] * self.n_bins)),
        )

    def judge_features(self, x: np.ndarray) -> np.ndarray:
        """Strictly oracle-free observable features [d1, d2, z1, z2]."""
        return self._pad4(x).copy()

    def true_fitness(self, x: np.ndarray) -> float:
        x4 = self._pad4(x)
        d = x4[:2].reshape(1, 2)
        z1, z2 = float(x4[2]), float(x4[3])
        d2 = cdist(d, self._peaks, "sqeuclidean")[0]
        base = float(np.max(self._peak_w * np.exp(-d2 / 0.032)))
        ripple = 0.14 * float(np.sin(16.0 * d[0, 0]) * np.cos(16.0 * d[0, 1]))
        # True quality prefers moderate auxiliary attributes z ~ (0.25, 0.25).
        z_pen = 0.30 * ((z1 - 0.25) ** 2 + (z2 - 0.25) ** 2)
        return float(np.clip(base + ripple - z_pen, 0.0, 1.0))

    def bias(self, x: np.ndarray) -> float:
        if self.sigma_b <= 0.0:
            return 0.0
        x4 = self._pad4(x)
        if self.non_smooth:
            # Deterministic per-candidate white-noise bias (unpredictable from (d, z)!).
            lrng = np.random.default_rng(self._hash_seed(x4))
            return float(lrng.normal(0.0, self.sigma_b))
        d1, z1, z2 = float(x4[0]), float(x4[2]), float(x4[3])
        k = np.exp(-cdist(x4.reshape(1, 4), self._anchors, "sqeuclidean")[0] / max(1e-6, 2.0 * self.lengthscale**2))
        rbf_term = float(0.45 * self.sigma_b * (k @ self._alpha))
        # Systematic within-cell bias favoring high z1, z2, modulated smoothly by d1.
        sys_term = 0.55 * (0.65 * z1 + 0.35 * z2) * (0.65 + 0.70 * d1) - 0.18
        return float(sys_term + rbf_term)

    def draft_eval(self, x: np.ndarray, rng: np.random.Generator) -> float:
        noise = float(rng.normal(0.0, self.sigma_eps)) if self.sigma_eps > 0 else 0.0
        return float(self.true_fitness(x) + self.bias(x) + noise)


def verify_proposition_1(
    sigma_b: float = 0.25,
    sigma_eps: float = 0.10,
    k_list: tuple[int, ...] = (1, 4, 16, 64, 256),
    n_resamples: int = 12,
    n_trials: int = 200,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Verify Per-Cell Winner's Curse: resampling removes eps, leaving Omega(sigma_b*sqrt(2 ln K))."""
    rng = np.random.default_rng(seed)
    mean_bias_single = []
    mean_bias_resampled = []
    for k in k_list:
        bs_1 = []
        bs_r = []
        for _ in range(n_trials):
            f_true = rng.normal(0.5, 0.05, size=k)
            b_det = rng.normal(0.0, sigma_b, size=k)
            eps1 = rng.normal(0.0, sigma_eps, size=k)
            epsr = rng.normal(0.0, sigma_eps / np.sqrt(n_resamples), size=k)
            idx1 = int(np.argmax(f_true + b_det + eps1))
            idxr = int(np.argmax(f_true + b_det + epsr))
            bs_1.append(float(b_det[idx1]))
            bs_r.append(float(b_det[idxr]))
        mean_bias_single.append(round(float(np.mean(bs_1)), 4))
        mean_bias_resampled.append(round(float(np.mean(bs_r)), 4))
    return {
        "K": list(k_list),
        "elite_bias_single": mean_bias_single,
        "elite_bias_resampled": mean_bias_resampled,
    }
