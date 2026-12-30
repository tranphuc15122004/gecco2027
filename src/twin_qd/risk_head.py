"""Stage-2 action-specific grounded risk head R_twin(z_t, b_t, z_g) ensemble (real k-frame history & exact V-Q labels)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from twin_qd.accounting import ComputeLedger
from twin_qd.env_adapter import DinoWMAdapter
from twin_qd.witness import WitnessCandidate


class _RiskMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TwinRiskEnsemble:
    """3-seed MLP ensemble predicting conditional expected continuation regret r_i(b_t) in [0, 1]."""

    def __init__(self, n_models: int = 3, hidden: int = 128, device: str = "cuda:0") -> None:
        self.n_models = int(n_models)
        self.hidden = int(hidden)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.models: list[_RiskMLP] = []
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_independent_witnesses: int,
        min_witnesses: int = 3,
        epochs: int = 60,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> dict[str, Any]:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.clip(np.asarray(y, dtype=np.float32), 0.0, 1.0)
        if n_independent_witnesses < min_witnesses or X_arr.shape[0] < 4:
            self.models = []
            return {
                "trained": False,
                "n_independent_witnesses": int(n_independent_witnesses),
                "n_samples": int(X_arr.shape[0]),
                "train_mse": None,
                "reason": f"insufficient_witnesses (<{min_witnesses})",
            }
        self.x_mean = X_arr.mean(axis=0, keepdims=True)
        self.x_std = np.maximum(X_arr.std(axis=0, keepdims=True), 1e-5)
        Xn = torch.from_numpy((X_arr - self.x_mean) / self.x_std).to(self.device)
        yn = torch.from_numpy(y_arr).to(self.device)

        self.models = []
        losses = []
        for m in range(self.n_models):
            torch.manual_seed(int(seed) + m * 101)
            net = _RiskMLP(X_arr.shape[1], hidden=self.hidden).to(self.device)
            opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
            net.train()
            last_loss = 0.0
            for _ in range(int(epochs)):
                opt.zero_grad()
                pred = net(Xn)
                loss = ((pred - yn) ** 2).mean()
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
            net.eval()
            self.models.append(net)
            losses.append(last_loss)
        return {
            "trained": True,
            "n_independent_witnesses": int(n_independent_witnesses),
            "n_samples": int(X_arr.shape[0]),
            "train_mse": round(float(np.mean(losses)), 6),
            "target_std": round(float(np.std(y_arr)), 6),
        }

    def predict_horizon_risk_sum(
        self,
        z_obses: dict[str, torch.Tensor],
        z_goal: dict[str, torch.Tensor],
        block_actions: np.ndarray,
    ) -> np.ndarray:
        """Sum R_twin(z_hat_t, b_t, z_g) across ALL horizon transitions t=0..H_b-1 (P0.10)."""
        bsz, h_b, _ = block_actions.shape
        if not self.models or self.x_mean is None or self.x_std is None:
            return np.zeros(bsz, dtype=np.float64)
        zg_v = z_goal["visual"][:, -1].mean(dim=1)  # [1 or B, D]
        zg_p = z_goal["proprio"][:, -1]  # [1 or B, Dp]
        zg = torch.cat([zg_v, zg_p], dim=-1).detach().cpu().numpy().astype(np.float32)
        if zg.shape[0] == 1 and bsz > 1:
            zg = np.repeat(zg, bsz, axis=0)

        total_t = int(z_obses["visual"].shape[1])
        start_idx = max(0, total_t - h_b - 1)
        risk_sum = np.zeros(bsz, dtype=np.float64)
        for t in range(h_b):
            step_i = min(start_idx + t, total_t - 1)
            zv = z_obses["visual"][:, step_i].mean(dim=1)
            zp = z_obses["proprio"][:, step_i]
            zt = torch.cat([zv, zp], dim=-1).detach().cpu().numpy().astype(np.float32)
            bt = np.asarray(block_actions[:, t, :], dtype=np.float32)
            X = np.concatenate([zt, bt, zg], axis=-1).astype(np.float32)
            Xn = torch.from_numpy((X - self.x_mean) / self.x_std).to(self.device)
            with torch.inference_mode():
                preds = [m(Xn).cpu().numpy() for m in self.models]
            risk_sum += np.mean(preds, axis=0).astype(np.float64)
        return risk_sum


def build_risk_dataset_from_confirmed(
    ad: DinoWMAdapter,
    confirmed_items: Sequence[tuple[WitnessCandidate, dict[str, Any]]],
    ledger: ComputeLedger | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use REAL saved k-frame history + EXACT saved horizon-matched labels clip(V_i - Q_i(b), 0, 1) (P0.9 & M37)."""
    X_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    for w, conf in confirmed_items:
        gk = w.meta["goal_key"]
        h1_hist = w.meta["h1_hist"]
        h2_hist = w.meta["h2_hist"]
        g_obs = ad.render_goal_obs(w.goal_state, w.meta["anchor_snap"], ledger=ledger)
        zh = ad.encode_obs_batch([h1_hist, h2_hist], ledger=ledger, goal_keys=[gk, gk])
        zg = ad.encode_obs_batch([[g_obs]], ledger=ledger, goal_keys=[gk])
        fz = ad.summarize_flat_latent(zh)  # [2, Dz] pooled across real k-frame history!
        fg = ad.summarize_flat_latent(zg)[0]  # [Dz]

        v1 = float(conf["V1"])
        v2 = float(conf["V2"])
        b_u = w.u_actions[0].astype(np.float32)
        b_v = w.v_actions[0].astype(np.float32)
        # Exact horizon-matched continuation regret labels from confirmation challengers.
        X_rows.append(np.concatenate([fz[0], b_u, fg]))
        y_rows.append(float(np.clip(v1 - float(conf["Q1_u"]), 0.0, 1.0)))
        X_rows.append(np.concatenate([fz[0], b_v, fg]))
        y_rows.append(float(np.clip(v1 - float(conf["Q1_v"]), 0.0, 1.0)))
        X_rows.append(np.concatenate([fz[1], b_v, fg]))
        y_rows.append(float(np.clip(v2 - float(conf["Q2_v"]), 0.0, 1.0)))
        X_rows.append(np.concatenate([fz[1], b_u, fg]))
        y_rows.append(float(np.clip(v2 - float(conf["Q2_u"]), 0.0, 1.0)))

    if not X_rows:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.stack(X_rows, axis=0).astype(np.float32), np.asarray(y_rows, dtype=np.float32)
