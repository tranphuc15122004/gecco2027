"""Counterfactual Belief-Transition World Model Ensemble for Idea A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class BeliefTransition:
    """Single observed state-action-next_state belief transition."""

    embedding: np.ndarray
    probs_t: np.ndarray
    entropy_t: float
    step_t: int
    action: int
    probs_next: np.ndarray
    entropy_next: float
    answer_flipped: int


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.clip(ez.sum(axis=1, keepdims=True), 1e-12, None)


def _entropy(p: np.ndarray) -> float:
    pc = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(pc * np.log(pc)))


def _jsd_ensemble(probs_members: np.ndarray) -> float:
    """Jensen-Shannon divergence across ensemble members (shape: E x C)."""
    mean_p = probs_members.mean(axis=0)
    mean_h = np.mean([-np.sum(np.clip(m, 1e-12, 1.0) * np.log(np.clip(m, 1e-12, 1.0))) for m in probs_members])
    return float(max(0.0, _entropy(mean_p) - mean_h))


class _RidgeSoftmaxMember:
    """Fast regularized softmax-delta linear model predicting next belief distribution."""

    def __init__(self, l2: float = 1.0, n_classes: int = 6) -> None:
        self.l2 = l2
        self.n_classes = int(n_classes)
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y_probs: np.ndarray) -> None:
        # Predict log-probability residual relative to uniform / current belief via ridge regression.
        n, d = X.shape
        c = Y_probs.shape[1]
        log_y = np.log(np.clip(Y_probs, 1e-3, 1.0))
        log_y = log_y - log_y.mean(axis=1, keepdims=True)
        Xc = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
        reg = np.eye(d + 1, dtype=np.float64) * self.l2
        reg[-1, -1] = 0.0
        coef = np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ log_y)
        self.W = coef[:-1]
        self.b = coef[-1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.W is None or self.b is None:
            return np.full((X.shape[0], self.n_classes), 1.0 / max(1, self.n_classes), dtype=np.float64)
        logits = X @ self.W + self.b
        return _softmax_rows(logits)


class CounterfactualWorldModelEnsemble:
    """Lightweight E-member belief-transition ensemble supporting 2-step imagination."""

    def __init__(
        self,
        n_members: int = 5,
        n_classes: int = 6,
        n_actions: int = 4,
        seed: int = 0,
    ) -> None:
        self.n_members = int(n_members)
        self.n_classes = int(n_classes)
        self.n_actions = int(n_actions)
        self.seed = int(seed)
        self._members: list[_RidgeSoftmaxMember] = []
        self._flip_members: list[np.ndarray] = []
        self._ig_members: list[np.ndarray] = []
        self._embed_dim: int | None = None
        self.is_fitted: bool = False
        self._pred_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._feat_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}

    def _encode(self, emb: np.ndarray, probs_t: np.ndarray, entropy_t: float, step_t: int, action: int) -> np.ndarray:
        p = np.zeros(self.n_classes, dtype=np.float64)
        pv = np.asarray(probs_t, dtype=np.float64).ravel()
        p[: min(pv.size, self.n_classes)] = pv[: self.n_classes]
        a_oh = np.zeros(self.n_actions, dtype=np.float64)
        a_oh[action % self.n_actions] = 1.0
        e = np.asarray(emb, dtype=np.float64).ravel()
        if self._embed_dim is None:
            self._embed_dim = e.size
        elif e.size != self._embed_dim:
            buf = np.zeros(self._embed_dim, dtype=np.float64)
            buf[: min(e.size, self._embed_dim)] = e[: self._embed_dim]
            e = buf
        # Include simple interaction between embedding and action ID so action-specific
        # cues in step-0 embeddings are linearly separable without a heavy MLP.
        inter = np.zeros(self.n_actions * min(e.size, 8), dtype=np.float64)
        k = min(e.size, 8)
        off = (action % self.n_actions) * k
        inter[off : off + k] = e[:k]
        return np.concatenate([p, [entropy_t, float(step_t) / 2.0], a_oh, e, inter])

    def fit(self, transitions: list[BeliefTransition]) -> None:
        self._pred_cache.clear()
        self._feat_cache.clear()
        if len(transitions) < 6:
            self.is_fitted = False
            return
        self._embed_dim = len(transitions[0].embedding)
        X = np.vstack([
            self._encode(tr.embedding, tr.probs_t, tr.entropy_t, tr.step_t, tr.action)
            for tr in transitions
        ])
        Y = np.vstack([
            np.pad(np.asarray(tr.probs_next, dtype=np.float64), (0, max(0, self.n_classes - len(tr.probs_next))))[: self.n_classes]
            for tr in transitions
        ])
        Y = Y / np.clip(Y.sum(axis=1, keepdims=True), 1e-12, None)
        flips = np.array([float(tr.answer_flipped) for tr in transitions], dtype=np.float64)
        igs = np.array([float(tr.entropy_t - tr.entropy_next) for tr in transitions], dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        self._members = []
        self._flip_members = []
        self._ig_members = []
        n = X.shape[0]
        for _ in range(self.n_members):
            idx = rng.integers(0, n, size=n)
            m = _RidgeSoftmaxMember(l2=2.0, n_classes=self.n_classes)
            m.fit(X[idx], Y[idx])
            self._members.append(m)
            # Separate lightweight ridge flip and direct entropy-reduction heads.
            Xc = np.concatenate([X[idx], np.ones((n, 1))], axis=1)
            reg = np.eye(Xc.shape[1]) * 4.0
            reg[-1, -1] = 0.0
            A = Xc.T @ Xc + reg
            self._flip_members.append(np.linalg.solve(A, Xc.T @ flips[idx]))
            self._ig_members.append(np.linalg.solve(A, Xc.T @ igs[idx]))
        self.is_fitted = True
        self._pred_cache.clear()
        self._feat_cache.clear()

    def predict_next_distribution(
        self,
        emb: np.ndarray,
        probs_t: np.ndarray,
        entropy_t: float,
        step_t: int,
        action: int,
    ) -> dict[str, Any]:
        p_now = np.asarray(probs_t, dtype=np.float64)
        if not self.is_fitted:
            return {
                "mean_probs": p_now.copy(),
                "member_probs": np.repeat(p_now[None, :], self.n_members, axis=0),
                "flip_prob": 0.25,
                "info_gain": 0.05,
                "epistemic": 0.15,
            }
        cache_key = (
            np.asarray(emb, dtype=np.float32).tobytes(),
            np.asarray(p_now, dtype=np.float32).tobytes(),
            round(float(entropy_t), 6),
            int(step_t),
            int(action),
        )
        hit = self._pred_cache.get(cache_key)
        if hit is not None:
            return hit
        x = self._encode(emb, probs_t, entropy_t, step_t, action).reshape(1, -1)
        mem = np.vstack([m.predict_proba(x)[0] for m in self._members])
        mean_p = mem.mean(axis=0)
        cur_arg = int(np.argmax(p_now))
        # Blend argmax-change fraction across members with direct flip head.
        xc = np.concatenate([x[0], [1.0]])
        flip_head = float(np.clip(np.mean([float(xc @ wf) for wf in self._flip_members]), 0.0, 1.0))
        arg_flip = float(np.mean([1.0 if int(np.argmax(m)) != cur_arg else 0.0 for m in mem]))
        flip_prob = 0.65 * flip_head + 0.35 * arg_flip
        mean_next_h = float(np.mean([_entropy(m) for m in mem]))
        ig_head = float(np.mean([float(xc @ wi) for wi in self._ig_members])) if self._ig_members else 0.0
        info_gain = 0.75 * ig_head + 0.25 * float(entropy_t - mean_next_h)
        res = {
            "mean_probs": mean_p,
            "member_probs": mem,
            "flip_prob": float(np.clip(flip_prob, 0.0, 1.0)),
            "info_gain": float(info_gain),
            "epistemic": _jsd_ensemble(mem),
        }
        self._pred_cache[cache_key] = res
        return res

    def predict_action_features(
        self,
        emb: np.ndarray,
        probs_t: np.ndarray,
        entropy_t: float,
        step_t: int,
        visited_mask: np.ndarray,
        use_2step: bool = True,
    ) -> dict[str, np.ndarray]:
        """Compute counterfactual features for all actions (with optional 2-step lookahead)."""
        vis_bytes = np.asarray(visited_mask, dtype=bool).tobytes()
        f_key = (
            np.asarray(emb, dtype=np.float32).tobytes(),
            np.asarray(probs_t, dtype=np.float32).tobytes(),
            round(float(entropy_t), 6),
            int(step_t),
            vis_bytes,
            bool(use_2step),
        )
        hit = self._feat_cache.get(f_key)
        if hit is not None:
            return hit
        flip = np.zeros(self.n_actions, dtype=np.float64)
        ig = np.zeros(self.n_actions, dtype=np.float64)
        epi = np.zeros(self.n_actions, dtype=np.float64)
        for a in range(self.n_actions):
            if visited_mask[a]:
                flip[a] = -1.0
                ig[a] = -1.0
                epi[a] = 0.0
                continue
            pred1 = self.predict_next_distribution(emb, probs_t, entropy_t, step_t, a)
            f1 = pred1["flip_prob"]
            ig1 = pred1["info_gain"]
            ep1 = pred1["epistemic"]
            if use_2step and step_t == 0:
                h1 = _entropy(pred1["mean_probs"])
                best_ig2 = 0.0
                for a2 in range(self.n_actions):
                    pred2 = self.predict_next_distribution(emb, pred1["mean_probs"], h1, 1, a2)
                    best_ig2 = max(best_ig2, pred2["info_gain"])
                ig1 = ig1 + 0.5 * max(0.0, best_ig2)
            flip[a] = f1
            ig[a] = ig1
            epi[a] = ep1
        out = {"wm_flip_prob": flip, "wm_info_gain": ig, "wm_epistemic": epi}
        self._feat_cache[f_key] = out
        return out

    def calibration_metrics(self, transitions: list[BeliefTransition]) -> dict[str, float]:
        if not self.is_fitted or not transitions:
            return {"flip_auroc": 0.5, "brier_score": 1.0, "entropy_mae": 1.0}
        y_flip = []
        p_flip = []
        briers = []
        h_errs = []
        for tr in transitions:
            pred = self.predict_next_distribution(tr.embedding, tr.probs_t, tr.entropy_t, tr.step_t, tr.action)
            y_flip.append(int(tr.answer_flipped))
            p_flip.append(float(pred["flip_prob"]))
            y_vec = np.pad(np.asarray(tr.probs_next, dtype=np.float64), (0, max(0, self.n_classes - len(tr.probs_next))))[: self.n_classes]
            briers.append(float(np.mean((pred["mean_probs"] - y_vec) ** 2)))
            h_errs.append(abs(_entropy(pred["mean_probs"]) - tr.entropy_next))
        if len(set(y_flip)) >= 2:
            auroc = float(roc_auc_score(y_flip, p_flip))
        else:
            auroc = 0.5
        return {
            "flip_auroc": auroc,
            "brier_score": float(np.mean(briers)),
            "entropy_mae": float(np.mean(h_errs)),
        }
