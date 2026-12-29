"""Pure-CPU benchmark domains for Idea B: Synthetic Correlated Judge & Controller Panel."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from .minigrid_domain import GENOME_CARDINALITY


class SyntheticCorrelatedJudgePanel:
    """Controlled judge panel with correlated errors & descriptor spread across genomes."""

    def __init__(
        self,
        K: int = 32,
        n_groups: int = 2,
        n_bins: int = 4,
        seed: int = 0,
    ) -> None:
        assert K % n_groups == 0
        self.K = int(K)
        self.n_groups = int(n_groups)
        self.k_per_group = K // n_groups
        self.n_bins = int(n_bins)
        rng = np.random.default_rng(seed)

        self.group_labels: list[list[int]] = []
        for _ in range(n_groups):
            half = self.k_per_group // 2
            lbls = [1] * half + [0] * (self.k_per_group - half)
            rng.shuffle(lbls)
            self.group_labels.append(lbls)

        # Latent item sensitivities so some items flip much more easily than others.
        self._w_err = rng.normal(0.0, 0.85, size=(n_groups, len(GENOME_CARDINALITY)))
        self._w_bias = rng.normal(0.0, 1.15, size=(n_groups, len(GENOME_CARDINALITY)))
        self._item_diff = rng.normal(0.0, 1.1, size=(n_groups, self.k_per_group))
        self._item_bias = rng.normal(0.0, 0.65, size=(n_groups, self.k_per_group))

    def eval_item(self, genome: Sequence[int], group_idx: int, local_idx: int) -> int:
        gv = np.array([(int(v) / max(1.0, c - 1.0)) - 0.5 for v, c in zip(genome, GENOME_CARDINALITY)])
        y = self.group_labels[group_idx][local_idx]
        # Deterministic score controlling false positives & false negatives smoothly across genomes.
        group_shift = float(gv @ self._w_bias[group_idx]) + self._item_bias[group_idx, local_idx]
        err_prop = float(gv @ self._w_err[group_idx]) + self._item_diff[group_idx, local_idx]
        if y == 1:
            return 1 if (0.55 - err_prop + group_shift) > 0.0 else 0
        return 1 if (err_prop + group_shift - 0.55) > 0.0 else 0


class CPUControllerPanelDomain:
    """Independent pure-CPU domain stress-testing frozen sklearn binary classifiers.

    Pre-empts Reviewer Objection #2 ('behavioral descriptors are engineered for MiniGrid').
    Two distinct feature-noise/class regimes represent the two task groups; candidate
    genomes apply structured input-formatting/quantization/scaling perturbations.
    """

    def __init__(self, K: int = 32, n_bins: int = 4, seed: int = 0) -> None:
        self.K = int(K)
        self.n_groups = 2
        self.k_per_group = K // 2
        self.n_bins = int(n_bins)

        self._models: list[LogisticRegression] = []
        self._X_panel: list[np.ndarray] = []
        self.group_labels: list[list[int]] = []

        for g in range(2):
            X, y = make_classification(
                n_samples=320,
                n_features=10,
                n_informative=6,
                n_redundant=2,
                class_sep=1.2 if g == 0 else 0.9,
                flip_y=0.04,
                random_state=seed * 17 + g * 31,
            )
            clf = LogisticRegression(max_iter=300, random_state=seed + g)
            clf.fit(X[:240], y[:240])
            self._models.append(clf)
            X_te, y_te = X[240:], y[240:]
            pos_idx = np.flatnonzero(y_te == 1)[: self.k_per_group // 2]
            neg_idx = np.flatnonzero(y_te == 0)[: self.k_per_group - len(pos_idx)]
            chosen = np.concatenate([pos_idx, neg_idx])
            self._X_panel.append(X_te[chosen])
            self.group_labels.append([int(v) for v in y_te[chosen]])

    def eval_item(self, genome: Sequence[int], group_idx: int, local_idx: int) -> int:
        x = self._X_panel[group_idx][local_idx].copy()
        # Map genome entries to deterministic feature-pipeline perturbations.
        scale = 0.6 + 0.35 * (genome[0] % 3)
        shift = -0.8 + 0.55 * (genome[1] % 4)
        clip_q = (1.2, 2.0, 3.0, 6.0)[genome[2] % 4]
        quant = (0.0, 0.25, 0.5, 1.0)[genome[3] % 4]
        drop_idx = (genome[4] + genome[5]) % x.size
        sign_flip = -1.0 if (genome[6] % 3 == 2) else 1.0
        bias_feat = -0.5 + 0.5 * (genome[7] % 3)

        x = x * scale + shift
        x = np.clip(x, -clip_q, clip_q)
        if quant > 0.0:
            x = np.rint(x / quant) * quant
        if genome[8] % 3 == 1:
            x[drop_idx] = bias_feat
        if genome[9] % 2 == 1:
            x[(drop_idx + 1) % x.size] *= sign_flip
        pred = int(self._models[group_idx].predict(x.reshape(1, -1))[0])
        return pred
