"""Deterministic independent-pair calibration for Twin-QD (tau_0 and eps_pred)."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from twin_qd.accounting import ComputeLedger
from twin_qd.env_adapter import DinoWMAdapter
from twin_qd.splits import sample_split_seeds


def calibrate_env_thresholds(
    adapter: DinoWMAdapter,
    n_pairs: int = 500,
    split_name: str = "B",
    rng_seed: int = 0,
    out_path: Path | None = None,
    batch_size: int = 32,
    sfx_blocks: int = 2,
) -> dict[str, Any]:
    """Calibrate tau_0 & eps_pred from INDEPENDENT interaction-zone twin pairs (M21-M25)."""
    env_tag = zlib.crc32(adapter.env_name.encode("utf-8")) & 0xFFFF
    rng = np.random.default_rng(int(rng_seed) + env_tag)
    adapter.clear_cache()
    ledger = ComputeLedger()
    ledger.start_timer()

    n_p = max(32, int(n_pairs))
    seeds = sample_split_seeds(split_name, n_p, rng_seed=rng_seed + env_tag)

    d_vals: list[float] = []
    pos_margins: list[float] = []
    for s0 in range(0, n_p, batch_size):
        s1 = min(n_p, s0 + batch_size)
        h1_seqs, h2_seqs, g_seqs = [], [], []
        h1_acts, h2_acts = [], []
        g_keys: list[str] = []
        for sd in seeds[s0:s1]:
            anchor_snap, goal_s = adapter.sample_interaction_anchor(split_name=split_name, seed=sd, ledger=ledger)
            gk = adapter._current_goal_key
            sfx1 = rng.uniform(adapter.action_low, adapter.action_high, size=(sfx_blocks, adapter.action_dim)).astype(np.float32)
            sfx2 = rng.uniform(adapter.action_low, adapter.action_high, size=(sfx_blocks, adapter.action_dim)).astype(np.float32)
            h1, ha1, _ = adapter.build_history_obs(anchor_snap, sfx1, ledger=ledger)
            h2, ha2, _ = adapter.build_history_obs(anchor_snap, sfx2, ledger=ledger)
            g_obs = adapter.render_goal_obs(goal_s, anchor_snap, ledger=ledger)
            h1_seqs.append(h1)
            h2_seqs.append(h2)
            h1_acts.append(ha1)
            h2_acts.append(ha2)
            g_seqs.append([g_obs])
            g_keys.append(gk)

        z1 = adapter.encode_obs_batch(h1_seqs, ledger=ledger, use_cache=False, goal_keys=g_keys)
        z2 = adapter.encode_obs_batch(h2_seqs, ledger=ledger, use_cache=False, goal_keys=g_keys)
        zg = adapter.encode_obs_batch(g_seqs, ledger=ledger, use_cache=False, goal_keys=g_keys)
        d_batch = adapter.latent_distance(z1, z2)
        d_vals.extend(d_batch.tolist())

        # Positive signed predicted margin scale under random block action pairs on REAL hist_actions.
        m_b = s1 - s0
        u_acts = rng.uniform(adapter.action_low, adapter.action_high, size=(m_b, adapter.block_horizon, adapter.action_dim)).astype(np.float32)
        v_acts = rng.uniform(adapter.action_low, adapter.action_high, size=(m_b, adapter.block_horizon, adapter.action_dim)).astype(np.float32)
        ha1_arr = np.stack(h1_acts, axis=0) if adapter.num_hist > 1 else None
        ju, _ = adapter.predict_final_return_batch(z1, zg, u_acts, hist_actions=ha1_arr, ledger=ledger)
        jv, _ = adapter.predict_final_return_batch(z1, zg, v_acts, hist_actions=ha1_arr, ledger=ledger)
        diff = np.abs(ju - jv)
        pos_margins.extend(diff[diff > 0].tolist())

    d_arr = np.asarray(d_vals, dtype=np.float64)
    p_arr = np.asarray(pos_margins, dtype=np.float64) if pos_margins else np.array([1e-5], dtype=np.float64)
    tau0 = float(max(np.quantile(d_arr, 0.05), 1e-6))
    eps_pred = float(max(np.quantile(p_arr, 0.10), 1e-6))
    ledger.stop_timer()

    calib = {
        "env_name": adapter.env_name,
        "split": split_name,
        "n_independent_pairs": int(d_arr.size),
        "tau0": tau0,
        "d0_min": float(np.min(d_arr)),
        "d0_p05": float(np.quantile(d_arr, 0.05)),
        "d0_p10": float(np.quantile(d_arr, 0.10)),
        "d0_median": float(np.median(d_arr)),
        "eps_pred": eps_pred,
        "pred_margin_median": float(np.median(p_arr)),
        "pred_margin_p90": float(np.quantile(p_arr, 0.90)),
        "alpha_proprio": float(adapter.alpha_proprio),
        "gamma_phys": 0.10,
        "wall_dist_scale": float(adapter.wall_dist_scale),
        "ledger": ledger.to_dict(),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return calib
