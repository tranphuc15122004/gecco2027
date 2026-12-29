"""Evaluation-ordering surrogates for CertReject-ME (Theorem 3: bias immunity)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from .bounds import PartialEvalState, check_joint_rejection


class RandomOrderer:
    """Uniform random evaluation ordering."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def choose_next(
        self,
        genome_vec: Sequence[float],
        remaining_items: Sequence[tuple[int, int, int]],  # (global_idx, group_idx, label)
        state: PartialEvalState,
        archive: Mapping[tuple[int, ...], float],
    ) -> int:
        pos = int(self.rng.integers(0, len(remaining_items)))
        return pos

    def observe(self, genome_vec: Sequence[float], item_idx: int, label: int, verdict: int) -> None:
        return None


class LearnedSurrogateOrderer:
    """Lightweight online logistic surrogate prioritizing competitive-cell collapse.

    Strictly observes ONLY revealed (genome, item_idx, verdict) tuples.
    """

    def __init__(self, n_items: int, seed: int = 0, retrain_every: int = 40) -> None:
        self.n_items = int(n_items)
        self.rng = np.random.default_rng(seed)
        self.retrain_every = int(retrain_every)
        self._X: list[np.ndarray] = []
        self._y: list[int] = []  # predicts P(correct: verdict == label)
        self._model: LogisticRegression | None = None
        self._obs_since_fit = 0

    def _feat(self, genome_vec: Sequence[float], item_idx: int, label: int) -> np.ndarray:
        gv = np.asarray(genome_vec, dtype=np.float64)
        # Compact item identity bucket (avoids blow-up while learning per-item difficulty).
        item_phase = np.array([
            np.sin(2.0 * np.pi * item_idx / max(1, self.n_items)),
            np.cos(2.0 * np.pi * item_idx / max(1, self.n_items)),
            float(label),
        ])
        return np.concatenate([gv, item_phase])

    def observe(self, genome_vec: Sequence[float], item_idx: int, label: int, verdict: int) -> None:
        self._X.append(self._feat(genome_vec, item_idx, label))
        self._y.append(int(verdict == label))
        self._obs_since_fit += 1
        if len(self._X) >= 32 and self._obs_since_fit >= self.retrain_every and len(set(self._y)) >= 2:
            self._obs_since_fit = 0
            clf = LogisticRegression(max_iter=200, C=1.0)
            clf.fit(np.vstack(self._X), np.asarray(self._y, dtype=np.int32))
            self._model = clf

    def choose_next(
        self,
        genome_vec: Sequence[float],
        remaining_items: Sequence[tuple[int, int, int]],
        state: PartialEvalState,
        archive: Mapping[tuple[int, ...], float],
    ) -> int:
        if self._model is None or len(remaining_items) == 1:
            # Default: prefer groups that currently have tighter incumbents / fewer remaining.
            return 0
        feats = np.vstack([self._feat(genome_vec, idx, lbl) for idx, _, lbl in remaining_items])
        p_corr = self._model.predict_proba(feats)[:, 1]
        best_pos = 0
        best_score = -1.0
        for pos, (item_idx, g_idx, lbl) in enumerate(remaining_items):
            pc = float(p_corr[pos])
            # Correct verdict keeps error unchanged; incorrect increments error by 1.
            s_ok = state.copy()
            s_ok.update(g_idx, lbl, lbl)
            rej_ok, comp_ok = check_joint_rejection(s_ok, archive)
            s_err = state.copy()
            s_err.update(g_idx, lbl, 1 - lbl)
            rej_err, comp_err = check_joint_rejection(s_err, archive)
            exp_rej = pc * float(rej_ok) + (1.0 - pc) * float(rej_err)
            exp_elim = pc * (1.0 / (1.0 + comp_ok)) + (1.0 - pc) * (1.0 / (1.0 + comp_err))
            score = 2.0 * exp_rej + exp_elim + 0.1 * pc
            if score > best_score:
                best_score = score
                best_pos = pos
        return best_pos


class AdversarialBiasedOrderer:
    """Deliberately inverted/hostile orderer used to test Theorem 3 (Bias Immunity)."""

    def __init__(self, inner: LearnedSurrogateOrderer | None = None) -> None:
        self.inner = inner

    def observe(self, genome_vec: Sequence[float], item_idx: int, label: int, verdict: int) -> None:
        if self.inner is not None:
            # Feed inverted label deliberately!
            self.inner.observe(genome_vec, item_idx, label, 1 - verdict)

    def choose_next(
        self,
        genome_vec: Sequence[float],
        remaining_items: Sequence[tuple[int, int, int]],
        state: PartialEvalState,
        archive: Mapping[tuple[int, ...], float],
    ) -> int:
        # Always pick the worst possible item that delays narrowing cell intervals (alternating tail).
        return len(remaining_items) - 1
