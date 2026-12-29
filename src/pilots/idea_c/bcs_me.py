"""BCS-ME algorithm and Multi-Fidelity GP / Extract-QD-style baselines for Idea C."""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def _fit_gp(X: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=0.35, length_scale_bounds=(0.02, 10.0), nu=1.5)
        + WhiteKernel(noise_level=0.02, noise_level_bounds=(1e-5, 1.0))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        gp.fit(X, y)
    return gp


class ResidualBiasGP:
    """Models systematic bias residual b(d, z) = f_tilde - f_star from oracle-verified points only."""

    def __init__(self, prior_sigma: float = 0.25) -> None:
        self.prior_sigma = float(prior_sigma)
        self._X: list[np.ndarray] = []
        self._r: list[float] = []
        self._gp: GaussianProcessRegressor | None = None

    def add(self, feat: np.ndarray, f_tilde: float, f_star: float) -> None:
        self._X.append(np.asarray(feat, dtype=np.float64))
        self._r.append(float(f_tilde - f_star))

    def fit(self) -> None:
        if len(self._X) >= 5:
            self._gp = _fit_gp(np.vstack(self._X), np.asarray(self._r, dtype=np.float64))

    def predict(self, feat: np.ndarray) -> tuple[float, float]:
        if self._gp is None:
            mean_r = float(np.mean(self._r)) if self._r else 0.0
            return mean_r, self.prior_sigma
        mu, sd = self._gp.predict(np.asarray(feat, dtype=np.float64).reshape(1, -1), return_std=True)
        return float(mu[0]), float(max(sd[0], 1e-4))


class MultiFidelityFitnessGP:
    """Strong competitor baseline: Co-Kriging / MF-GP directly modeling true fitness f_star."""

    def __init__(self, prior_sigma: float = 0.25) -> None:
        self.prior_sigma = float(prior_sigma)
        self._X: list[np.ndarray] = []
        self._f_tilde: list[float] = []
        self._f_star: list[float] = []
        self._rho: float = 1.0
        self._gp: GaussianProcessRegressor | None = None

    def add(self, feat: np.ndarray, f_tilde: float, f_star: float) -> None:
        self._X.append(np.asarray(feat, dtype=np.float64))
        self._f_tilde.append(float(f_tilde))
        self._f_star.append(float(f_star))

    def fit(self) -> None:
        if len(self._X) >= 5:
            ft = np.asarray(self._f_tilde, dtype=np.float64)
            fs = np.asarray(self._f_star, dtype=np.float64)
            denom = float(np.dot(ft, ft))
            self._rho = float(np.clip(np.dot(ft, fs) / denom, 0.0, 2.0)) if denom > 1e-6 else 1.0
            delta = fs - self._rho * ft
            self._gp = _fit_gp(np.vstack(self._X), delta)

    def predict_true(self, feat: np.ndarray, f_tilde: float) -> tuple[float, float]:
        if self._gp is None:
            return float(f_tilde), self.prior_sigma
        mu_d, sd = self._gp.predict(np.asarray(feat, dtype=np.float64).reshape(1, -1), return_std=True)
        return float(self._rho * f_tilde + mu_d[0]), float(max(sd[0], 1e-4))


def evaluate_archive_metrics(
    archive: dict[tuple[int, ...], dict[str, Any]],
    n_cells_total: int,
    tau: float = 0.15,
) -> dict[str, float]:
    """Compute true Verified QD-Score, Illusory Elite Rate (IER), and Verified Coverage."""
    if not archive:
        return {"verified_qd_score": 0.0, "ier": 0.0, "verified_coverage": 0.0, "n_elites": 0}
    qd_true = sum(float(e["f_star"]) for e in archive.values())
    illusory = sum(1 for e in archive.values() if (float(e["f_tilde"]) - float(e["f_star"])) >= tau)
    return {
        "verified_qd_score": float(qd_true),
        "ier": float(illusory / len(archive)),
        "verified_coverage": float(len(archive) / max(1, n_cells_total)),
        "n_elites": len(archive),
    }


def _run_qd_loop(
    candidates: list[tuple[Any, tuple[int, ...], float, float, np.ndarray]],
    n_cells_total: int,
    oracle_budget: int,
    method: str,
    tau: float = 0.15,
    beta: float = 1.25,
    seed: int = 0,
    n_resamples_draft: int = 8,
    draft_resample_fn: Callable[[Any, np.random.Generator], float] | None = None,
) -> dict[str, Any]:
    """Unified simulator comparing all Idea C methods on identical candidate streams.

    Each tuple in `candidates`: (x, cell, f_tilde, f_star, feat_d_z).
    Strictly hides `f_star` unless the algorithm pays 1 oracle call to verify it!
    """
    rng = np.random.default_rng(seed)
    archive: dict[tuple[int, ...], dict[str, Any]] = {}
    oracle_used = 0

    bias_gp = ResidualBiasGP()
    mf_gp = MultiFidelityFitnessGP()
    cell_pool: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    pending_verify: list[dict[str, Any]] = []
    # For interleaved grounding: trigger verification periodically.
    chunk = max(4, len(candidates) // max(1, oracle_budget // 2)) if oracle_budget > 0 else len(candidates) + 1

    def _add_to_pool(entry: dict[str, Any]) -> None:
        pool = cell_pool.setdefault(entry["cell"], [])
        pool.append(entry)
        verified = [e for e in pool if e["verified"]]
        unver = sorted((e for e in pool if not e["verified"]), key=lambda e: e["f_tilde"], reverse=True)[:16]
        cell_pool[entry["cell"]] = verified + unver

    def _calibrated_est(entry: dict[str, Any]) -> float:
        if entry["verified"]:
            return float(entry["f_star"])
        if method == "bcs_me":
            bh, _ = bias_gp.predict(entry["feat"])
            return float(entry["f_tilde"] - bh)
        if method == "mf_fitness_gp":
            mu_f, _ = mf_gp.predict_true(entry["feat"], entry["f_tilde"])
            return float(mu_f)
        return float(entry["f_tilde"])

    def _rerank_cell(cell: tuple[int, ...]) -> None:
        pool = cell_pool.get(cell)
        if not pool:
            return
        verified = [e for e in pool if e["verified"]]
        unver = [e for e in pool if not e["verified"]]
        best_ver = max(verified, key=lambda e: e["f_star"]) if verified else None
        if method in ("bcs_me", "mf_fitness_gp"):
            best_unver = max(unver, key=_calibrated_est) if unver else None
            if best_ver is None:
                if best_unver is not None:
                    archive[cell] = best_unver
            elif best_unver is not None and _calibrated_est(best_unver) > best_ver["f_star"] + 0.02:
                archive[cell] = best_unver
            else:
                archive[cell] = best_ver
        elif best_ver is not None:
            archive[cell] = best_ver
        elif unver:
            archive[cell] = max(unver, key=lambda e: e["f_tilde"])

    def _rerank_all_cells() -> None:
        for cell in cell_pool:
            _rerank_cell(cell)

    def _verify_entry(entry: dict[str, Any]) -> None:
        nonlocal oracle_used
        if entry["verified"] or oracle_used >= oracle_budget:
            return
        entry["verified"] = True
        oracle_used += 1
        # Update verified models strictly from paid oracle observations.
        bias_gp.add(entry["feat"], entry["f_tilde"], entry["f_star"])
        mf_gp.add(entry["feat"], entry["f_tilde"], entry["f_star"])
        _rerank_cell(entry["cell"])

    for idx, (x, cell, f_tilde_raw, f_star, feat) in enumerate(candidates):
        if method == "oracle_only":
            if oracle_used >= oracle_budget:
                break
            oracle_used += 1
            cur = archive.get(cell)
            if cur is None or f_star > cur["f_star"]:
                archive[cell] = {"x": x, "cell": cell, "f_tilde": f_star, "f_star": f_star, "feat": feat, "verified": True}
            continue

        f_tilde = f_tilde_raw
        if method == "resampling_extract_qd" and draft_resample_fn is not None:
            f_tilde = float(np.mean([draft_resample_fn(x, rng) for _ in range(n_resamples_draft)]))

        entry = {"x": x, "cell": cell, "f_tilde": f_tilde, "f_star": f_star, "feat": feat, "verified": False}
        _add_to_pool(entry)
        cur = archive.get(cell)

        if method in ("judge_only", "resampling_extract_qd", "clustered_end"):
            if cur is None or f_tilde > cur["f_tilde"]:
                archive[cell] = entry
        elif method == "random_interleaved":
            if cur is None or f_tilde > cur["f_tilde"]:
                archive[cell] = entry
            pending_verify.append(entry)
            if (idx + 1) % chunk == 0 and oracle_used < oracle_budget and pending_verify:
                pick = int(rng.integers(0, len(pending_verify)))
                _verify_entry(pending_verify.pop(pick))
        elif method == "bcs_me":
            _rerank_cell(cell)
            if (idx + 1) % chunk == 0 and oracle_used < oracle_budget:
                # Prioritize verifying unverified archive leaders with highest illusion probability P(b > tau).
                cand_leaders = [e for e in archive.values() if not e["verified"]]
                if not cand_leaders:
                    cand_leaders = [e for p in cell_pool.values() for e in p if not e["verified"]]
                if cand_leaders:
                    def _illusion_score(e: dict[str, Any]) -> float:
                        bh, sb = bias_gp.predict(e["feat"])
                        inc_pool = [v["f_star"] for v in cell_pool.get(e["cell"], []) if v["verified"]]
                        if inc_pool:
                            ref = max(inc_pool)
                            return float(norm.cdf((e["f_tilde"] - ref - tau) / max(sb, 1e-3)))
                        return float(norm.cdf((bh - tau) / max(sb, 1e-3))) + 0.25 * float(sb)

                    cand_leaders.sort(key=_illusion_score, reverse=True)
                    _verify_entry(cand_leaders[0])
                    bias_gp.fit()
                    _rerank_all_cells()
        elif method == "mf_fitness_gp":
            _rerank_cell(cell)
            if (idx + 1) % chunk == 0 and oracle_used < oracle_budget:
                cand_leaders = [e for e in archive.values() if not e["verified"]]
                if not cand_leaders:
                    cand_leaders = [e for p in cell_pool.values() for e in p if not e["verified"]]
                if cand_leaders:
                    cand_leaders.sort(key=lambda e: mf_gp.predict_true(e["feat"], e["f_tilde"])[1], reverse=True)
                    _verify_entry(cand_leaders[0])
                    mf_gp.fit()
                    _rerank_all_cells()
        else:
            raise ValueError(f"Unknown method: {method!r}")

    # Spend any remaining oracle budget for clustered/interleaved baselines (equal budget!).
    if method == "clustered_end":
        elites = sorted(archive.values(), key=lambda e: e["f_tilde"], reverse=True)
        for e in elites:
            if oracle_used >= oracle_budget:
                break
            _verify_entry(e)
    elif method in ("bcs_me", "mf_fitness_gp"):
        steps_since_fit = 0
        while oracle_used < oracle_budget:
            unver_arch = [e for e in archive.values() if not e["verified"]]
            if unver_arch:
                unver_arch.sort(key=_calibrated_est, reverse=True)
                target = unver_arch[0]
            else:
                unver_rest = [e for p in cell_pool.values() for e in p if not e["verified"]]
                if not unver_rest:
                    break
                unver_rest.sort(key=_calibrated_est, reverse=True)
                target = unver_rest[0]
            _verify_entry(target)
            steps_since_fit += 1
            if steps_since_fit >= 4:
                steps_since_fit = 0
                if method == "bcs_me":
                    bias_gp.fit()
                else:
                    mf_gp.fit()
                _rerank_all_cells()
        if method == "bcs_me":
            bias_gp.fit()
        else:
            mf_gp.fit()
        _rerank_all_cells()
    elif method == "random_interleaved":
        unver = [e for e in list(archive.values()) + pending_verify if not e["verified"]]
        seen_ids: set[int] = set()
        dedup = []
        for e in unver:
            if id(e) not in seen_ids:
                seen_ids.add(id(e))
                dedup.append(e)
        rng.shuffle(dedup)
        for e in dedup:
            if oracle_used >= oracle_budget:
                break
            _verify_entry(e)

    metrics = evaluate_archive_metrics(archive, n_cells_total, tau=tau)
    metrics["oracle_used"] = oracle_used
    return metrics


def compare_idea_c_methods(
    candidates: list[tuple[Any, tuple[int, ...], float, float, np.ndarray]],
    n_cells_total: int,
    oracle_budget: int,
    tau: float = 0.15,
    seed: int = 0,
    draft_resample_fn: Callable[[Any, np.random.Generator], float] | None = None,
) -> dict[str, dict[str, float]]:
    methods = (
        "judge_only",
        "oracle_only",
        "resampling_extract_qd",
        "clustered_end",
        "random_interleaved",
        "mf_fitness_gp",
        "bcs_me",
    )
    return {
        m: _run_qd_loop(
            candidates,
            n_cells_total=n_cells_total,
            oracle_budget=oracle_budget,
            method=m,
            tau=tau,
            seed=seed,
            draft_resample_fn=draft_resample_fn,
        )
        for m in methods
    }
