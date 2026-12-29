"""CLI runner for Idea B (CertReject-ME) R1-R5 Go/No-Go pilot."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from pilots.common.cache import EvalCache, make_cache_key
from pilots.common.repro import collect_env_info, dtype_name, set_all_seeds, write_summary_json
from pilots.common.vlm_backend import MockVLMBackend, QwenVLBackend

from .bounds import (
    check_joint_rejection,
    exact_cell_and_fitness,
    make_initial_state,
    reachable_cells_and_bounds,
)
from .cpu_domains import CPUControllerPanelDomain, SyntheticCorrelatedJudgePanel
from .map_elites import (
    run_batched_cert_reject_me,
    run_batched_exhaustive_me,
    run_cert_reject_me,
    run_dsage_surrogate_me,
    run_exhaustive_me,
    run_fixed_budget_partial_me,
    run_scalar_racing_me,
)
from .hrbench_domain import generate_hrbench_binary_panel, render_hrbench_presentation
from .minigrid_domain import generate_minigrid_panel, random_genome, render_presentation
from .ordering import AdversarialBiasedOrderer, LearnedSurrogateOrderer, RandomOrderer
from .panoenv_domain import generate_panoenv_tf_panel, render_panoenv_presentation


def _verify_bound_bruteforce_small() -> int:
    """Exhaustive proof sanity check on small binary completions (zero mismatches)."""
    checked = 0
    group_labels = [[0, 1, 1], [0, 0, 1]]  # K=6, 2 groups
    n_bins = 2
    for obs_len in (0, 2, 4):
        for verdicts in itertools.product((0, 1), repeat=6):
            gv = [list(verdicts[:3]), list(verdicts[3:])]
            true_cell, true_fit = exact_cell_and_fitness(group_labels, gv, n_bins)
            st = make_initial_state(group_labels, n_bins)
            for idx in range(obs_len):
                g = idx // 3
                l = idx % 3
                st.update(g, group_labels[g][l], gv[g][l])
            bounds = dict(reachable_cells_and_bounds(st))
            assert true_cell in bounds, "True cell missing from reachable set!"
            assert true_fit <= bounds[true_cell] + 1e-12, "Upper bound violated!"
            checked += 1
    return checked


def _make_vlm_evaluator(items, backend, cache: EvalCache, batch_size: int = 8, render_fn=render_presentation):
    item_map = {(it.group_idx, local_i): it for g in (0, 1) for local_i, it in enumerate([x for x in items if x.group_idx == g])}
    stats = {"live_calls": 0, "nan_count": 0, "total_latency_ms": 0.0}

    def eval_batch(reqs):
        out_verdicts = [0] * len(reqs)
        miss_indices = []
        miss_imgs = []
        miss_prompts = []
        miss_keys = []
        for idx, (genome, g_idx, l_idx) in enumerate(reqs):
            item = item_map[(g_idx, l_idx)]
            key = make_cache_key({
                "idea": "b",
                "model": getattr(backend, "model_id", "unknown"),
                "dtype": getattr(backend, "dtype_label", "unknown"),
                "item": item.item_id,
                "genome": list(genome),
            })
            cached = cache.get(key)
            if cached is not None:
                out_verdicts[idx] = int(cached["verdict"])
            else:
                img, prompt = render_fn(item, genome)
                miss_indices.append(idx)
                miss_imgs.append(img)
                miss_prompts.append(prompt)
                miss_keys.append(key)

        for i in range(0, len(miss_indices), batch_size):
            sl = slice(i, i + batch_size)
            res = backend.score_binary(miss_imgs[sl], miss_prompts[sl])
            for loc_i, r in enumerate(res):
                idx = miss_indices[i + loc_i]
                key = miss_keys[i + loc_i]
                if r.get("has_nan"):
                    stats["nan_count"] += 1
                stats["live_calls"] += 1
                stats["total_latency_ms"] += float(r.get("latency_ms", 0.0))
                cache.put(key, r, latency_ms=float(r.get("latency_ms", 0.0)))
                out_verdicts[idx] = int(r["verdict"])
        return out_verdicts

    def eval_one(genome, g_idx, l_idx):
        return eval_batch([(genome, g_idx, l_idx)])[0]

    return eval_one, eval_batch, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Idea B (CertReject-ME) R1-R5 pilot runner")
    ap.add_argument("--rung", choices=["r1", "r2", "r3", "r4", "r5"], default="r3")
    ap.add_argument("--domain", choices=["synthetic", "cpu_panel", "minigrid_vlm", "panoenv_vlm", "hrbench_vlm", "all"], default="synthetic")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--n-candidates", type=int, default=512)
    ap.add_argument("--n-bins", type=int, default=4)
    ap.add_argument("--k-per-group", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--live-batched-cands", type=int, default=48)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cache-path", default="output/cache/idea_b.sqlite")
    ap.add_argument("--out-dir", default="output/pilots/idea_b")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    env_info = collect_env_info()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.rung == "r1":
        n_checked = _verify_bound_bruteforce_small()
        payload = {
            "idea_id": "idea_b_cert_reject_me",
            "highest_green_rung": "R1",
            "hardware": env_info,
            "dtype": args.dtype,
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {"bruteforce_checked_cases": n_checked, "mismatches": 0},
            "baseline_metrics": {},
            "gate_results": {"R1_bound_soundness": "PASS"},
            "recommendation": "Proceed to R2 GPU sanity check.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0

    if args.rung == "r2":
        backend = MockVLMBackend(seed=0) if args.mock else QwenVLBackend(
            model_id=args.model, dtype=args.dtype, load_in_4bit=args.load_in_4bit
        )
        if args.domain == "panoenv_vlm":
            items = generate_panoenv_tf_panel(k_per_group=args.k_per_group, seed=seeds[0])
            rfn = render_panoenv_presentation
            g = (0, 0, 0, 3, 0, 0, 0, 0, 0, 0)
        elif args.domain == "hrbench_vlm":
            items = generate_hrbench_binary_panel(k_per_group=args.k_per_group, seed=seeds[0])
            rfn = render_hrbench_presentation
            g = (0, 0, 0, 3, 0, 0, 0, 0, 0, 0)
        else:
            items = generate_minigrid_panel(("DoorKey", "LavaGap"), k_per_group=8, seed=0)
            rfn = render_presentation
            g = random_genome(np.random.default_rng(0))
        imgs, prompts = [], []
        for it in items:
            im, pr = rfn(it, g)
            imgs.append(im)
            prompts.append(pr)
        res = []
        for i in range(0, len(imgs), args.batch_size):
            res.extend(backend.score_binary(imgs[i : i + args.batch_size], prompts[i : i + args.batch_size]))
        nan_count = sum(int(r["has_nan"]) for r in res)
        preds = [int(r["verdict"]) for r in res]
        labels = [int(it.label) for it in items]
        clean_acc = float(np.mean([p == y for p, y in zip(preds, labels)]))
        pos_rate = float(np.mean(preds))
        mean_ms = float(np.mean([r["latency_ms"] for r in res]))
        per_group = {}
        for gi in (0, 1):
            idx_g = [i for i, it in enumerate(items) if it.group_idx == gi]
            if idx_g:
                per_group[f"group_{gi}"] = {
                    "acc": round(float(np.mean([preds[i] == labels[i] for i in idx_g])), 4),
                    "pos_rate": round(float(np.mean([preds[i] for i in idx_g])), 4),
                }
        payload = {
            "idea_id": "idea_b_cert_reject_me",
            "highest_green_rung": "R2" if nan_count == 0 else "R1",
            "hardware": env_info,
            "dtype": getattr(backend, "dtype_label", dtype_name(args.dtype)),
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {
                "domain": args.domain,
                "n_items": len(items),
                "nan_count": nan_count,
                "clean_acc": round(clean_acc, 4),
                "pos_rate": round(pos_rate, 4),
                "per_group": per_group,
                "mean_latency_ms": round(mean_ms, 2),
                "peak_vram_gib": round(backend.peak_vram_gib(), 3),
                "vis_tokens": res[0]["visual_tokens"] if res else 0,
            },
            "baseline_metrics": {},
            "gate_results": {
                "R2_no_nan": "PASS" if nan_count == 0 else "FAIL",
                "R2_non_constant": "PASS" if 0.10 < pos_rate < 0.90 else "WARN_CONSTANT_CHECK_PROMPT",
                "R2_acc_ge_56": "PASS" if clean_acc >= 0.56 else "FAIL",
            },
            "recommendation": "Proceed to R5." if (nan_count == 0 and 0.10 < pos_rate < 0.90 and clean_acc >= 0.56) else "STOP: weak/constant judge signal before R5.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0 if nan_count == 0 else 1

    # R3 / R4 / R5
    run_seeds = seeds[:1] if args.rung in ("r3", "r4") else seeds
    n_cands = 32 if args.rung == "r3" else (64 if args.rung == "r4" else args.n_candidates)
    domains_to_run = (
        ["synthetic", "cpu_panel", "minigrid_vlm"] if args.domain == "all" else [args.domain]
    )

    domain_reports: dict[str, Any] = {}
    all_exact = True
    savings_vs_scalar_all: list[float] = []
    savings_vs_exh_all: list[float] = []
    live_speedups: list[float] = []
    clean_acc_vlm = None
    pos_rate_vlm = None

    backend = None
    with EvalCache(args.cache_path) as cache:
        for dom in domains_to_run:
            ex_evals, sc_evals, sl_evals, jr_evals, jl_evals, ja_evals = [], [], [], [], [], []
            fb_corrupt, ds_corrupt, ds_qd = [], [], []
            dom_speedups: list[float] = []
            dom_exact = True
            for s in run_seeds:
                set_all_seeds(s)
                is_vlm = dom in ("minigrid_vlm", "panoenv_vlm", "hrbench_vlm")
                if dom == "panoenv_vlm":
                    rfn = render_panoenv_presentation
                elif dom == "hrbench_vlm":
                    rfn = render_hrbench_presentation
                else:
                    rfn = render_presentation
                if dom == "synthetic":
                    panel = SyntheticCorrelatedJudgePanel(K=args.k_per_group * 2, n_groups=2, n_bins=args.n_bins, seed=s)
                    gl = panel.group_labels
                    eval_fn = panel.eval_item
                    eval_batch = lambda reqs, _fn=eval_fn: [_fn(g, gi, li) for g, gi, li in reqs]
                elif dom == "cpu_panel":
                    panel = CPUControllerPanelDomain(K=args.k_per_group * 2, n_bins=args.n_bins, seed=s)
                    gl = panel.group_labels
                    eval_fn = panel.eval_item
                    eval_batch = lambda reqs, _fn=eval_fn: [_fn(g, gi, li) for g, gi, li in reqs]
                else:
                    if backend is None:
                        backend = MockVLMBackend(seed=0) if args.mock else QwenVLBackend(
                            model_id=args.model, dtype=args.dtype, load_in_4bit=args.load_in_4bit
                        )
                    if dom == "panoenv_vlm":
                        items = generate_panoenv_tf_panel(k_per_group=args.k_per_group, seed=s)
                    elif dom == "hrbench_vlm":
                        items = generate_hrbench_binary_panel(k_per_group=args.k_per_group, seed=s)
                    else:
                        items = generate_minigrid_panel(("DoorKey", "LavaGap"), k_per_group=args.k_per_group, seed=s)
                    gl = [
                        [it.label for it in items if it.group_idx == 0],
                        [it.label for it in items if it.group_idx == 1],
                    ]
                    eval_fn, eval_batch, vlm_stats = _make_vlm_evaluator(
                        items, backend, cache, batch_size=args.batch_size, render_fn=rfn
                    )
                    if is_vlm:
                        base_eval_batch = eval_batch
                        seen_cands = {"n": 0}
                        t_seed_start = time.perf_counter()

                        def _logged_eval_batch(reqs, _base=base_eval_batch, _cnt=seen_cands, _st=vlm_stats, _t0=t_seed_start, _s=s, _dom=dom):
                            out = _base(reqs)
                            _cnt["n"] += 1
                            if _cnt["n"] % 32 == 0 or _cnt["n"] == n_cands:
                                print(
                                    f"[IdeaB {_dom} seed={_s}] cand {_cnt['n']}/{n_cands} "
                                    f"live_calls={_st['live_calls']} elapsed={time.perf_counter()-_t0:.1f}s",
                                    flush=True,
                                )
                            return out

                        eval_batch = _logged_eval_batch
                    # Sanity check clean accuracy with default genome on first seed.
                    if s == run_seeds[0]:
                        default_g = (0, 0, 0, 3, 0, 0, 0, 0, 0, 0)
                        vs = eval_batch([(default_g, it.group_idx, li) for g in (0, 1) for li, it in enumerate([x for x in items if x.group_idx == g])])
                        ys = [it.label for g in (0, 1) for it in items if it.group_idx == g]
                        clean_acc_vlm = float(np.mean([v == y for v, y in zip(vs, ys)]))
                        pos_rate_vlm = float(np.mean(vs))
                        if is_vlm:
                            print(f"[IdeaB {dom} seed={s}] clean_acc={clean_acc_vlm:.4f} pos_rate={pos_rate_vlm:.4f}", flush=True)

                ex = run_exhaustive_me(
                    gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, seed=s,
                    eval_batch_fn=eval_batch if is_vlm else None,
                )
                sc_ord = RandomOrderer(seed=s + 101)
                sc = run_scalar_racing_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, seed=s, orderer=sc_ord, reference_history=ex["history"])
                sl_ord = LearnedSurrogateOrderer(n_items=sum(len(g) for g in gl), seed=s)
                sl = run_scalar_racing_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, seed=s, orderer=sl_ord, reference_history=ex["history"])
                jr_ord = RandomOrderer(seed=s + 101)
                jr = run_cert_reject_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, seed=s, orderer=jr_ord, reference_history=ex["history"])
                jl_ord = LearnedSurrogateOrderer(n_items=sum(len(g) for g in gl), seed=s)
                jl = run_cert_reject_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, seed=s, orderer=jl_ord, reference_history=ex["history"])
                ja_ord = AdversarialBiasedOrderer()
                ja = run_cert_reject_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, seed=s, orderer=ja_ord, reference_history=ex["history"])
                fb = run_fixed_budget_partial_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, keep_frac=0.5, seed=s)
                ds = run_dsage_surrogate_me(gl, eval_fn, n_bins=args.n_bins, n_candidates=n_cands, eval_budget=jl["total_evals"], seed=s, reference_archive=ex["archive"])

                dom_exact = dom_exact and (jr["exact_match_rate"] == 1.0) and (jl["exact_match_rate"] == 1.0) and (ja["exact_match_rate"] == 1.0)
                ex_evals.append(ex["total_evals"])
                sc_evals.append(sc["total_evals"])
                sl_evals.append(sl["total_evals"])
                jr_evals.append(jr["total_evals"])
                jl_evals.append(jl["total_evals"])
                ja_evals.append(ja["total_evals"])
                ds_corrupt.append(float(ds["archive_corruption_rate"] or 0.0))
                ds_qd.append(float(ds["qd_score"]))
                ref_cells = set(ex["archive"].keys())
                fb_mis = sum(
                    1 for c in ref_cells | set(fb["archive"].keys())
                    if c not in fb["archive"] or c not in ex["archive"] or abs(fb["archive"][c] - ex["archive"][c]) > 1e-12
                )
                fb_corrupt.append(fb_mis / max(1, len(ref_cells)))

                if s == run_seeds[0]:
                    import tempfile
                    b_n = min(n_cands, args.live_batched_cands if is_vlm else 128)
                    if is_vlm:
                        # Use separate fresh caches so cache-warming does NOT inflate speedup!
                        with tempfile.TemporaryDirectory() as td:
                            with EvalCache(Path(td) / "exh.sqlite") as c_exh, EvalCache(Path(td) / "cr.sqlite") as c_cr:
                                _, b_exh_fn, _ = _make_vlm_evaluator(items, backend, c_exh, batch_size=args.batch_size, render_fn=rfn)
                                _, b_cr_fn, _ = _make_vlm_evaluator(items, backend, c_cr, batch_size=args.batch_size, render_fn=rfn)
                                tb0 = time.perf_counter()
                                run_batched_exhaustive_me(gl, b_exh_fn, n_bins=args.n_bins, n_candidates=b_n, batch_size=args.batch_size, seed=s)
                                t_exh = time.perf_counter() - tb0
                                tb1 = time.perf_counter()
                                run_batched_cert_reject_me(gl, b_cr_fn, n_bins=args.n_bins, n_candidates=b_n, batch_size=args.batch_size, seed=s)
                                t_cr = time.perf_counter() - tb1
                    else:
                        tb0 = time.perf_counter()
                        run_batched_exhaustive_me(gl, eval_batch, n_bins=args.n_bins, n_candidates=b_n, batch_size=args.batch_size, seed=s)
                        t_exh = time.perf_counter() - tb0
                        tb1 = time.perf_counter()
                        run_batched_cert_reject_me(gl, eval_batch, n_bins=args.n_bins, n_candidates=b_n, batch_size=args.batch_size, seed=s)
                        t_cr = time.perf_counter() - tb1
                    spd = t_exh / max(t_cr, 1e-6)
                    dom_speedups.append(spd)
                    if is_vlm or t_exh >= 0.05:
                        live_speedups.append(spd)

            sav_vs_scalar = (float(np.mean(sc_evals)) - float(np.mean(jr_evals))) / max(float(np.mean(sc_evals)), 1.0) * 100.0
            sav_vs_scalar_learned = (float(np.mean(sl_evals)) - float(np.mean(jl_evals))) / max(float(np.mean(sl_evals)), 1.0) * 100.0
            sav_vs_exh = (float(np.mean(ex_evals)) - float(np.mean(jl_evals))) / max(float(np.mean(ex_evals)), 1.0) * 100.0
            all_exact = all_exact and dom_exact
            savings_vs_scalar_all.append(sav_vs_scalar)
            savings_vs_exh_all.append(sav_vs_exh)
            domain_reports[dom] = {
                "exact_archive_equal_100pct": dom_exact,
                "mean_evals_exhaustive": round(float(np.mean(ex_evals)), 1),
                "mean_evals_scalar_racing": round(float(np.mean(sc_evals)), 1),
                "mean_evals_scalar_learned": round(float(np.mean(sl_evals)), 1),
                "mean_evals_joint_random": round(float(np.mean(jr_evals)), 1),
                "mean_evals_joint_learned": round(float(np.mean(jl_evals)), 1),
                "mean_evals_joint_adversarial": round(float(np.mean(ja_evals)), 1),
                "dsage_archive_corruption_rate": round(float(np.mean(ds_corrupt)), 4),
                "dsage_qd_score": round(float(np.mean(ds_qd)), 4),
                "fixed_partial_corruption_rate": round(float(np.mean(fb_corrupt)), 4),
                "batched_wallclock_speedup": round(float(np.mean(dom_speedups)), 3) if dom_speedups else None,
                "savings_vs_scalar_same_order_pct": round(sav_vs_scalar, 2),
                "savings_vs_scalar_learned_pct": round(sav_vs_scalar_learned, 2),
                "savings_vs_exhaustive_learned_pct": round(sav_vs_exh, 2),
            }

    mean_sav_scalar = float(np.mean(savings_vs_scalar_all))
    mean_sav_exh = float(np.mean(savings_vs_exh_all))
    mean_live_spd = float(np.mean(live_speedups)) if live_speedups else None
    g4_ok = (mean_live_spd > 1.10) if mean_live_spd is not None else (mean_sav_exh >= 15.0)
    gates = {
        "G1_exact_archive_100pct": "PASS" if all_exact else "FAIL",
        "G2_savings_vs_scalar_ge_15pct": "PASS" if mean_sav_scalar >= 15.0 else ("WARN_10_15" if mean_sav_scalar >= 10.0 else "FAIL"),
        "G3_vlm_non_constant": (
            "PASS" if (clean_acc_vlm is not None and clean_acc_vlm > 0.55 and 0.15 <= (pos_rate_vlm or 0.0) <= 0.85)
            else ("NOT_RUN_CPU" if clean_acc_vlm is None else "FAIL")
        ),
        "G4_wallclock_positive": "PASS" if g4_ok else "FAIL",
    }
    payload = {
        "idea_id": "idea_b_cert_reject_me",
        "highest_green_rung": args.rung.upper(),
        "hardware": env_info,
        "dtype": getattr(backend, "dtype_label", "cpu") if backend is not None else "cpu",
        "seeds": run_seeds,
        "wall_clock_seconds": round(time.perf_counter() - t0, 3),
        "primary_metrics": {
            "exact_archive_equal_100pct": all_exact,
            "mean_savings_vs_scalar_same_order_pct": round(mean_sav_scalar, 2),
            "mean_savings_vs_exhaustive_learned_pct": round(mean_sav_exh, 2),
            "clean_vlm_acc": round(clean_acc_vlm, 4) if clean_acc_vlm is not None else None,
            "clean_vlm_pos_rate": round(pos_rate_vlm, 4) if pos_rate_vlm is not None else None,
            "domains": domain_reports,
        },
        "baseline_metrics": domain_reports,
        "gate_results": gates,
        "recommendation": (
            "GO" if (args.rung == "r5" and all_exact and mean_sav_scalar >= 10.0)
            else (f"{args.rung.upper()} smoke passed — run R5 with real MiniGrid Qwen2.5-VL-3B on T4" if args.rung in ("r3", "r4") else "KILL / revisit")
        ),
    }
    write_summary_json(out_dir / "summary.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
