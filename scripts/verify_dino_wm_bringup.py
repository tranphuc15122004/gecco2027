"""Bring-Up Gate & T4 Throughput Benchmark for Paper 2 (Twin-QD / DINO-WM)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from twin_qd.accounting import ComputeLedger
from twin_qd.env_adapter import DinoWMAdapter


def benchmark_env(env_name: str, n_evals: int = 5) -> dict:
    print(f"\n[BRINGUP] Loading DINO-WM ({env_name}) on T4...")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ad = DinoWMAdapter(env_name=env_name, device="cuda:0")
    load_s = time.perf_counter() - t0
    vram_gib = float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    print(f"  Loaded in {load_s:.2f}s | peak_vram={vram_gib:.2f} GiB | k={ad.num_hist}, F={ad.frameskip}, action_dim={ad.action_dim}")

    # 1. Deterministic reset & snapshot/restore check.
    obs0, goal_s = ad.reset_random(20001)
    snap0 = ad.save_state()
    a_test = np.zeros((2, ad.action_dim), dtype=np.float32)
    a_test[:, 0] = 0.25
    h1, _ = ad.rollout_blocks(snap0, a_test)
    h2, _ = ad.rollout_blocks(snap0, a_test)
    max_diff = float(np.max(np.abs(np.asarray(h1[-1]["state"]) - np.asarray(h2[-1]["state"]))))
    assert max_diff < 1e-5, f"{env_name} restore nondeterministic: max_diff={max_diff}"
    print(f"  Deterministic restore PASS (max state diff={max_diff:.2e})")

    # 2. Rate-matched CEM check (5 episodes).
    rng = np.random.default_rng(0)
    ledger = ComputeLedger()
    ledger.start_timer()
    j_before_list, j_after_list = [], []
    for ep in range(n_evals):
        _, g_s = ad.reset_random(20100 + ep)
        s0 = ad.save_state()
        sfx = np.zeros((max(1, ad.num_hist - 1), ad.action_dim), dtype=np.float32)
        hist, end_s = ad.build_history_obs(s0, sfx, ledger=ledger)
        j0 = ad.compute_return(hist[-1]["state"], g_s)
        g_obs = ad.render_goal_obs(g_s, seed=20100 + ep)
        zh = ad.encode_obs_batch([hist], ledger=ledger)
        zg = ad.encode_obs_batch([[g_obs]], ledger=ledger)
        plan, _ = ad.rate_matched_cem_plan(
            zh, zg, horizon_blocks=ad.block_horizon, num_samples=64, topk=12, opt_steps=6, seed=ep, ledger=ledger
        )
        out_hist, _ = ad.rollout_blocks(end_s, plan, ledger=ledger)
        j1 = ad.compute_return(out_hist[-1]["state"], g_s)
        j_before_list.append(j0)
        j_after_list.append(j1)
    ledger.stop_timer()
    print(f"  Rate-matched CEM ({n_evals} eps): J_init={np.mean(j_before_list):.3f} -> J_after={np.mean(j_after_list):.3f}")

    # 3. Sustained throughput benchmark: batched atomic 4-continuation interactions.
    t_b0 = time.perf_counter()
    n_atom = 12
    for i in range(n_atom):
        u = rng.uniform(ad.action_low, ad.action_high, size=(ad.block_horizon, ad.action_dim)).astype(np.float32)
        v = rng.uniform(ad.action_low, ad.action_high, size=(ad.block_horizon, ad.action_dim)).astype(np.float32)
        ad.rollout_blocks(snap0, u)
        ad.rollout_blocks(snap0, v)
        ad.rollout_blocks(snap0, u)
        ad.rollout_blocks(snap0, v)
    dt_atom = time.perf_counter() - t_b0
    atom_per_s = float(n_atom) / max(dt_atom, 1e-6)

    # Batched ViT encode benchmark (bs=32 histories).
    t_v0 = time.perf_counter()
    _ = ad.encode_obs_batch([hist] * 32, use_cache=False)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    dt_vit = time.perf_counter() - t_v0
    vit_frames_per_s = (32 * ad.num_hist) / max(dt_vit, 1e-6)

    return {
        "env_name": env_name,
        "load_s": round(load_s, 2),
        "peak_vram_gib": round(vram_gib, 3),
        "num_hist": ad.num_hist,
        "frameskip": ad.frameskip,
        "block_horizon": ad.block_horizon,
        "action_dim": ad.action_dim,
        "restore_max_diff": max_diff,
        "cem_j_init_mean": round(float(np.mean(j_before_list)), 4),
        "cem_j_after_mean": round(float(np.mean(j_after_list)), 4),
        "atomic_4cont_per_sec_no_vit": round(atom_per_s, 3),
        "vit_frames_per_sec_bs32": round(vit_frames_per_s, 2),
        "est_hours_10k_atomic_no_cache": round((10000.0 / max(atom_per_s, 1e-6)) / 3600.0, 2),
        "cem_ledger": ledger.to_dict(),
    }


def main() -> None:
    out_path = REPO_ROOT / "output" / "twin_qd" / "bringup_t4_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "envs": {},
    }
    for env_name in ("wall", "pusht"):
        report["envs"][env_name] = benchmark_env(env_name, n_evals=5)
    total_h = sum(v["est_hours_10k_atomic_no_cache"] for v in report["envs"].values())
    report["est_total_hours_20k_atomic_pilot"] = round(total_h, 2)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== BRINGUP SUMMARY ===")
    print(json.dumps(report, indent=2))
    print(f"[BRINGUP PASS] Saved to {out_path}")


if __name__ == "__main__":
    main()
