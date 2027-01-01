"""Unified world-model and physical planners for LNDI Prob-phase diagnostics.

All WM planners hold action bounds, historical inputs, objective, and horizon strictly identical:
- RateMatchedCEMPlanner (1x: 32x3, 4x: 64x6, horizon sensitivity H=5)
- CMAESWMPlanner
- DifferentiableBlockTiedAdamPlanner (multi-start batched Adam through out-of-place rollout, P1.4)
- propose_physical_cmaes_plans (pure fast physics-only proposals independent of WM)
"""

from __future__ import annotations

from typing import Any

import cma
import numpy as np
import torch

from lndi_diag.accounting import LndiComputeLedger
from lndi_diag.env_adapter import LndiDinoWMAdapter


class RateMatchedCEMPlanner:
    """Rate-matched CEM planner (1 decision per frameskip F=5 block)."""

    def __init__(
        self,
        adapter: LndiDinoWMAdapter,
        horizon_blocks: int = 3,
        num_samples: int = 32,
        opt_steps: int = 3,
        topk: int = 8,
    ) -> None:
        self.adapter = adapter
        self.horizon_blocks = int(horizon_blocks)
        self.num_samples = int(num_samples)
        self.opt_steps = int(opt_steps)
        self.topk = max(1, min(int(topk), self.num_samples))

    def plan(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        z_goal: dict[str, torch.Tensor],
        seed: int = 0,
        ledger: LndiComputeLedger | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(seed))
        dim = self.horizon_blocks * self.adapter.action_dim
        lo = np.tile(self.adapter.action_low, self.horizon_blocks)
        hi = np.tile(self.adapter.action_high, self.horizon_blocks)
        mu = 0.5 * (lo + hi)
        sigma = 0.5 * (hi - lo)

        best_act = mu.copy()
        best_val = -1e30
        all_cands: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        for _ in range(self.opt_steps):
            cands = np.clip(
                mu[None, :] + sigma[None, :] * rng.normal(size=(self.num_samples, dim)),
                lo,
                hi,
            ).astype(np.float32)
            cands_b = cands.reshape(self.num_samples, self.horizon_blocks, self.adapter.action_dim)
            scores, _ = self.adapter.predict_final_return_batch(
                z_hist, z_goal, cands_b, hist_actions=hist_actions, ledger=ledger
            )
            all_cands.append(cands_b)
            all_scores.append(scores)
            elite_idx = np.argsort(scores)[-self.topk :]
            elites = cands[elite_idx]
            mu = elites.mean(axis=0)
            sigma = np.maximum(elites.std(axis=0), 0.05 * (hi - lo))
            top_i = int(elite_idx[-1])
            if float(scores[top_i]) > best_val:
                best_val = float(scores[top_i])
                best_act = cands[top_i].copy()

        return (
            best_act.reshape(self.horizon_blocks, self.adapter.action_dim).astype(np.float32),
            float(best_val),
            np.concatenate(all_cands, axis=0),
            np.concatenate(all_scores, axis=0),
        )


class CMAESWMPlanner:
    """CMA-ES optimizer directly over the frozen WM objective with matched bounds/inputs/horizon."""

    def __init__(
        self,
        adapter: LndiDinoWMAdapter,
        horizon_blocks: int = 3,
        popsize: int = 16,
        maxiter: int = 12,
    ) -> None:
        self.adapter = adapter
        self.horizon_blocks = int(horizon_blocks)
        self.popsize = max(4, int(popsize))
        self.maxiter = max(1, int(maxiter))

    def plan(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        z_goal: dict[str, torch.Tensor],
        seed: int = 0,
        ledger: LndiComputeLedger | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        dim = self.horizon_blocks * self.adapter.action_dim
        lo = np.tile(self.adapter.action_low, self.horizon_blocks).astype(np.float64)
        hi = np.tile(self.adapter.action_high, self.horizon_blocks).astype(np.float64)
        x0 = 0.5 * (lo + hi)
        sigma0 = float(0.30 * np.mean(hi - lo))
        es = cma.CMAEvolutionStrategy(
            x0.tolist(),
            sigma0,
            {
                "bounds": [lo.tolist(), hi.tolist()],
                "popsize": self.popsize,
                "maxiter": self.maxiter,
                "seed": int(seed) % 2_000_000_000,
                "verbose": -9,
                "AdaptSigma": True,
            },
        )
        best_act = x0.astype(np.float32)
        best_val = -1e30
        all_cands: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for _ in range(self.maxiter):
            xs = es.ask()
            cands = np.clip(np.asarray(xs, dtype=np.float32), lo.astype(np.float32), hi.astype(np.float32))
            cands_b = cands.reshape(len(xs), self.horizon_blocks, self.adapter.action_dim)
            scores, _ = self.adapter.predict_final_return_batch(
                z_hist, z_goal, cands_b, hist_actions=hist_actions, ledger=ledger
            )
            all_cands.append(cands_b)
            all_scores.append(scores)
            es.tell(xs, (-scores).tolist())
            top_i = int(np.argmax(scores))
            if float(scores[top_i]) > best_val:
                best_val = float(scores[top_i])
                best_act = cands[top_i].copy()
        return (
            best_act.reshape(self.horizon_blocks, self.adapter.action_dim).astype(np.float32),
            float(best_val),
            np.concatenate(all_cands, axis=0),
            np.concatenate(all_scores, axis=0),
        )


class DifferentiableBlockTiedAdamPlanner:
    """Validated differentiable, block-tied Adam planner over frozen WM rollout (P1.4)."""

    def __init__(
        self,
        adapter: LndiDinoWMAdapter,
        horizon_blocks: int = 3,
        n_restarts: int = 8,
        opt_steps: int = 30,
        lr: float = 0.15,
    ) -> None:
        self.adapter = adapter
        self.horizon_blocks = int(horizon_blocks)
        self.n_restarts = max(1, int(n_restarts))
        self.opt_steps = max(1, int(opt_steps))
        self.lr = float(lr)

    def plan(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        z_goal: dict[str, torch.Tensor],
        seed: int = 0,
        ledger: LndiComputeLedger | None = None,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        lo = torch.from_numpy(self.adapter.action_low).to(self.adapter.device)
        hi = torch.from_numpy(self.adapter.action_high).to(self.adapter.device)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)

        init_raw = rng.normal(0.0, 0.8, size=(self.n_restarts, self.horizon_blocks, self.adapter.action_dim)).astype(
            np.float32
        )
        u_raw = torch.tensor(init_raw, device=self.adapter.device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([u_raw], lr=self.lr)

        init_best_act_np: np.ndarray | None = None
        grad_norm_first = 0.0
        n_finite_grads = 0
        best_score = -1e30
        best_act_np = np.zeros((self.horizon_blocks, self.adapter.action_dim), dtype=np.float32)

        for step_i in range(self.opt_steps):
            opt.zero_grad(set_to_none=True)
            acts = mid + half * torch.tanh(u_raw)
            with torch.enable_grad():
                scores = self.adapter.predict_final_return_differentiable(
                    z_hist, z_goal, acts, hist_actions=hist_actions, ledger=ledger
                )
                loss = -scores.sum()
                loss.backward()
            if ledger is not None:
                ledger.add(predictor_backward_passes=self.n_restarts)
            cur_top_i = int(torch.argmax(scores).item())
            cur_top_s = float(scores[cur_top_i].item())
            if step_i == 0:
                init_best_act_np = acts[cur_top_i].detach().cpu().numpy().astype(np.float32)
            if u_raw.grad is not None and torch.isfinite(u_raw.grad).all():
                n_finite_grads += 1
                gn = float(u_raw.grad.norm().item())
                if step_i == 0:
                    grad_norm_first = gn
            else:
                break
            if cur_top_s > best_score:
                best_score = cur_top_s
                best_act_np = acts[cur_top_i].detach().cpu().numpy().astype(np.float32)
            opt.step()

        completed_all = bool(n_finite_grads == self.opt_steps)
        if init_best_act_np is None:
            init_best_act_np = best_act_np.copy()
        # Re-evaluate init & winning plans via the SAME inference path for exact monotonic parity.
        init_eval, _ = self.adapter.predict_final_return_batch(
            z_hist, z_goal, init_best_act_np[None, ...], hist_actions=hist_actions, ledger=ledger
        )
        init_score_inf = float(init_eval[0])
        if np.array_equal(best_act_np, init_best_act_np):
            final_score_inf = init_score_inf
        else:
            final_eval, _ = self.adapter.predict_final_return_batch(
                z_hist, z_goal, best_act_np[None, ...], hist_actions=hist_actions, ledger=ledger
            )
            final_score_inf = float(final_eval[0])
            if final_score_inf < init_score_inf:
                best_act_np = init_best_act_np
                final_score_inf = init_score_inf
        return (
            best_act_np,
            final_score_inf,
            {
                "init_best_score": init_score_inf,
                "final_best_score": final_score_inf,
                "grad_norm_first": float(grad_norm_first),
                "n_finite_grad_steps": int(n_finite_grads),
                "opt_steps": int(self.opt_steps),
                "completed_all_steps": completed_all,
            },
        )


def build_standard_planners(
    adapter: LndiDinoWMAdapter,
    horizon_blocks: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Centralized planner factory guaranteeing identical bounds/objective/elite policy across Step 2B & 2C (P1-08)."""
    hb = int(adapter.block_horizon if horizon_blocks is None else horizon_blocks)
    if smoke:
        return {
            "cem_1x": RateMatchedCEMPlanner(adapter, horizon_blocks=hb, num_samples=16, opt_steps=2, topk=4),
            "cem_4x": RateMatchedCEMPlanner(adapter, horizon_blocks=hb, num_samples=32, opt_steps=4, topk=8),
            "cmaes_wm": CMAESWMPlanner(adapter, horizon_blocks=hb, popsize=8, maxiter=4),
            "diff_adam": DifferentiableBlockTiedAdamPlanner(adapter, horizon_blocks=hb, n_restarts=4, opt_steps=8, lr=0.15),
        }
    return {
        "cem_1x": RateMatchedCEMPlanner(adapter, horizon_blocks=hb, num_samples=32, opt_steps=3, topk=8),
        "cem_4x": RateMatchedCEMPlanner(adapter, horizon_blocks=hb, num_samples=64, opt_steps=6, topk=16),
        "cmaes_wm": CMAESWMPlanner(adapter, horizon_blocks=hb, popsize=16, maxiter=12),
        "diff_adam": DifferentiableBlockTiedAdamPlanner(adapter, horizon_blocks=hb, n_restarts=8, opt_steps=25, lr=0.15),
    }


def propose_physical_cmaes_plans(
    adapter: LndiDinoWMAdapter,
    init_snap: dict[str, Any],
    prefix_actions: np.ndarray,
    state_snap: dict[str, Any],
    goal_state: np.ndarray,
    horizon_blocks: int = 3,
    n_starts: int = 2,
    popsize: int = 8,
    maxiter: int = 4,
    seed: int = 0,
    use_prefix_replay: bool = False,
    ledger: LndiComputeLedger | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate physical candidate plans via CMA-ES strictly INDEPENDENT of WM predictions."""
    dim = int(horizon_blocks) * adapter.action_dim
    lo = np.tile(adapter.action_low, int(horizon_blocks)).astype(np.float64)
    hi = np.tile(adapter.action_high, int(horizon_blocks)).astype(np.float64)
    rng = np.random.default_rng(int(seed))
    plans_out: list[np.ndarray] = []
    utils_out: list[float] = []

    for st_i in range(int(n_starts)):
        x0 = rng.uniform(lo, hi).tolist()
        sigma0 = float(0.32 * np.mean(hi - lo))
        es = cma.CMAEvolutionStrategy(
            x0,
            sigma0,
            {
                "bounds": [lo.tolist(), hi.tolist()],
                "popsize": int(popsize),
                "maxiter": int(maxiter),
                "seed": int(seed + st_i * 1009) % 2_000_000_000,
                "verbose": -9,
            },
        )
        for _ in range(int(maxiter)):
            xs = es.ask()
            fit_vals: list[float] = []
            for x in xs:
                seq = np.clip(np.asarray(x, dtype=np.float32), lo.astype(np.float32), hi.astype(np.float32)).reshape(
                    int(horizon_blocks), adapter.action_dim
                )
                res = adapter.rollout_blocks_fast(
                    init_snap=init_snap,
                    block_actions=seq,
                    prefix_actions=prefix_actions,
                    use_prefix_replay=use_prefix_replay,
                    state_snap=state_snap,
                    render_mode="none",
                    ledger=ledger,
                )
                u_val = adapter.compute_primary_utility(res["final_state"], goal_state)
                plans_out.append(seq)
                utils_out.append(u_val)
                fit_vals.append(-u_val)
            es.tell(xs, fit_vals)

    return np.stack(plans_out, axis=0).astype(np.float32), np.asarray(utils_out, dtype=np.float64)
