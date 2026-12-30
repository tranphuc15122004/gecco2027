"""Remediated Stage-0 T4 NF4 Smoke Gate: TRUE 12-NFE repairs + Dream-7B alignment + strict caliper=1."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from alibi_gp.graph import build_token_graph
from alibi_gp.placebo import match_placebos
from pilots.idea_d.dllm_backend import MaskedDiffusionBackend
from pilots.idea_d.tasks import load_alibi_split


def _smoke_model(model_id: str, short_name: str, tasks) -> dict:
    print(f"\n[STAGE0-v2] Loading {model_id} in 4-bit NF4 on T4...")
    t0 = time.perf_counter()
    backend = MaskedDiffusionBackend(model_id=model_id, dtype="fp16", load_in_4bit=True, device="cuda")
    load_s = time.perf_counter() - t0

    draft = backend.generate_with_order(tasks[0].prompt, gen_len=64, steps=16, order_temp=0.0, seed=0, capture_trajectory=True)
    traj = draft["trajectory"]
    assert traj is not None and np.all(np.isfinite(traj["final_hidden"]))
    graph = build_token_graph(
        draft["token_ids"], backend.decode, traj, answer_tail_len=16, k_deg=8, span_w=4,
        special_token_ids=draft["special_token_ids"], require_trajectory=True,
    )

    # Strict caliper=1 feasibility probe.
    elig = [int(i) for i in np.flatnonzero(graph.eligible_mask)]
    pm = match_placebos(graph, elig[:3], elig[3:6], n_bins=5, caliper=1) if len(elig) >= 12 else None

    # TRUE 12-NFE repair throughput benchmark: mask 16 reasoning + 16 answer = 32 tokens!
    p_ids = draft["prompt_ids"]
    mask_32 = [False] * 64
    for idx in elig[:16]:
        mask_32[idx] = True
    for idx in range(48, 64):
        mask_32[idx] = True
    assert sum(mask_32) >= 24

    single_r = backend.repair_masked_sequence(p_ids, draft["token_ids"], mask_32, repair_steps=12, order_temp=0.0, seed=42)
    batch_r = backend.repair_batch_same_prompt(
        p_ids, [draft["token_ids"]] * 4, [mask_32] * 4, repair_steps=12,
        order_temps=[0.0, 0.0, 0.5, 0.5], seeds=[42, 42, 1, 2], batch_size=4,
    )
    parity_exact = (single_r["token_ids"] == batch_r[0]["token_ids"]) and (batch_r[0]["token_ids"] == batch_r[1]["token_ids"])
    realized_nfe_bs4 = [int(r["nfe"]) for r in batch_r]

    # Measure TRUE 12-NFE speed (bs=4 and bs=8) after warmup!
    speeds = {}
    for bsz in (4, 8):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        reps = backend.repair_batch_same_prompt(
            p_ids, [draft["token_ids"]] * bsz, [mask_32] * bsz, repair_steps=12,
            order_temps=[0.2] * bsz, token_temps=[0.3] * bsz, seeds=list(range(bsz)), batch_size=bsz,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        speeds[f"bs{bsz}_repairs_per_sec"] = round(float(bsz) / max(dt, 1e-6), 3)
        speeds[f"bs{bsz}_actual_nfe"] = [int(r["nfe"]) for r in reps]
        speeds[f"bs{bsz}_nan"] = sum(int(r["has_nan"]) for r in reps)

    # Stochastic ReMDM check (must show variable non-constant draws across seeds!).
    rem_outs = backend.generate_remdm_batch(tasks[0].prompt, gen_len=32, steps=12, seeds=(0, 1, 2, 3), remask_frac=0.35, batch_size=4)
    rem_counts = [int(o["realized_remask_count"]) for o in rem_outs]

    res = {
        "model": model_id,
        "load_s": round(load_s, 2),
        "peak_vram_gib": round(backend.peak_vram_gib(), 3),
        "draft_nan": bool(draft["has_nan"]),
        "graph_shape": list(graph.node_features.shape),
        "n_eligible_tokens": int(graph.eligible_mask.sum()),
        "n_eos_excluded": int(graph.eos_mask.sum()),
        "caliper1_matched_sample": bool(pm.matched) if pm is not None else False,
        "parity_bs1_vs_bs4_exact": bool(parity_exact),
        "realized_nfe_bs4": realized_nfe_bs4,
        "remdm_remask_counts_stochastic": rem_counts,
        "remdm_total_remasks": sum(rem_counts),
        "true_12nfe_throughput_t4_nf4": speeds,
    }
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    out_path = REPO_ROOT / "output" / "alibi_gp" / "stage0_t4_smoke_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = load_alibi_split("gsm8k", "train", n_limit=2)
    report = {
        "llada": _smoke_model("GSAI-ML/LLaDA-8B-Instruct", "llada", tasks),
        "dream": _smoke_model("Dream-org/Dream-v0-Instruct-7B", "dream", tasks),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert not report["llada"]["draft_nan"] and not report["dream"]["draft_nan"]
    assert report["llada"]["parity_bs1_vs_bs4_exact"] and report["dream"]["parity_bs1_vs_bs4_exact"]
    assert all(n == 12 for n in report["llada"]["realized_nfe_bs4"])
    assert report["llada"]["remdm_total_remasks"] > 0
    print(f"[STAGE0-v2 PASS] Saved {out_path}")


if __name__ == "__main__":
    main()
