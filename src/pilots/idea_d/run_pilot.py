"""CLI runner for Idea D (dLLM-Evo: Branch D1 MaskCross & Branch D2 EvoTeam)."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from pilots.common.cache import EvalCache, make_cache_key
from pilots.common.repro import collect_env_info, dtype_name, set_all_seeds, write_summary_json

from .dllm_backend import MaskedDiffusionBackend, MockDiffusionBackend
from .evo_team import (
    antithetic_order_team,
    best_k_indiv_team,
    build_order_policy_bank,
    evaluate_team_on_test,
    greedy_diversity_team,
    random_k_team,
    run_evoteam_subset_ea,
)
from .mask_cross import align_and_crossover, run_two_parent_rescue_pilot
from .tasks import (
    generate_countdown,
    generate_countdown_3,
    generate_sudoku_4x4,
    load_gsm8k_subset,
    verify_task_output,
)


def _load_tasks(task_names: list[str], n_each: int, seed: int):
    tasks = []
    for name in task_names:
        name = name.strip().lower()
        if name == "sudoku":
            tasks.extend(generate_sudoku_4x4(n=n_each, seed=seed))
        elif name == "sudoku_hard":
            tasks.extend(generate_sudoku_4x4(n=n_each, n_blanks=9, seed=seed, task_type="sudoku_hard"))
        elif name == "countdown":
            tasks.extend(generate_countdown(n=n_each, seed=seed))
        elif name == "countdown3":
            tasks.extend(generate_countdown_3(n=n_each, seed=seed))
        elif name == "gsm8k":
            tasks.extend(load_gsm8k_subset(n=min(n_each, 50), seed=seed))
        else:
            raise ValueError(f"Unknown task: {name!r}")
    return tasks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Idea D (dLLM-Evo) R1-R5 pilot runner")
    ap.add_argument("--rung", choices=["r1", "r2", "r3", "r4", "r5"], default="r3")
    ap.add_argument("--branch", choices=["d1", "d2", "both"], default="both")
    ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--tasks", default="sudoku,countdown")
    ap.add_argument("--n-per-task", type=int, default=30)
    ap.add_argument("--n-orders", type=int, default=16)
    ap.add_argument("--gen-len", type=int, default=48)
    ap.add_argument("--gen-steps", type=int, default=24)
    ap.add_argument("--repair-steps", type=int, default=12)
    ap.add_argument("--d1-order-temp", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--d2-splits", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cache-path", default="output/cache/idea_d.sqlite")
    ap.add_argument("--out-dir", default="output/pilots/idea_d")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    env_info = collect_env_info()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]

    if args.rung == "r1":
        set_all_seeds(seeds[0])
        s_tasks = generate_sudoku_4x4(n=4, seed=seeds[0])
        c_tasks = generate_countdown(n=4, seed=seeds[0])
        assert all(verify_task_output(t, t.answer_meta["example_solution"]) for t in c_tasks)
        payload = {
            "idea_id": "idea_d_dllm_evo",
            "highest_green_rung": "R1",
            "hardware": env_info,
            "dtype": args.dtype,
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {"sudoku_count": len(s_tasks), "countdown_count": len(c_tasks)},
            "baseline_metrics": {},
            "gate_results": {"R1_verifiers": "PASS"},
            "recommendation": "Proceed to R2 GPU sanity check.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0

    backend = MockDiffusionBackend(seed=0) if args.mock else MaskedDiffusionBackend(
        model_id=args.model, dtype=args.dtype, load_in_4bit=args.load_in_4bit
    )

    if args.rung == "r2":
        task = generate_sudoku_4x4(n=1, seed=0)[0]
        g_a = backend.generate_with_order(task.prompt, gen_len=24, steps=6, order_temp=0.2, seed=0)
        g_b = backend.generate_with_order(task.prompt, gen_len=24, steps=6, order_temp=0.2, seed=1)
        canvas, m_bool, smap = align_and_crossover(
            g_a["token_ids"], g_b["token_ids"], g_a["per_token_conf"], g_b["per_token_conf"],
            backend.mask_token_id, mode="positional", strategy="confidence_hybrid",
        )
        rep = backend.repair_masked_sequence(g_a["prompt_ids"], canvas, m_bool, repair_steps=4, seed=2)

        # Batched parity check: bs=1 vs bs=4 on identical prompt and seeds.
        p_seeds = [10, 11, 12, 13]
        p_steps = max(1, min(6, args.gen_steps))
        single_outs = [
            backend.generate_with_order(task.prompt, gen_len=24, steps=p_steps, order_temp=args.d1_order_temp, seed=sd)
            for sd in p_seeds
        ]
        batch_outs = backend.generate_batch_same_prompt(
            task.prompt, gen_len=24, steps=p_steps,
            order_temps=[args.d1_order_temp] * len(p_seeds),
            seeds=p_seeds, batch_size=4,
        )
        exact_matches = sum(int(s["token_ids"] == b["token_ids"]) for s, b in zip(single_outs, batch_outs))
        max_conf_diff = max(
            float(np.max(np.abs(np.asarray(s["per_token_conf"]) - np.asarray(b["per_token_conf"]))))
            for s, b in zip(single_outs, batch_outs)
        )
        parity_nan = any(r["has_nan"] for r in single_outs + batch_outs)

        # 4-task calibration probe matching --tasks (2 per task type) at target gen_len/gen_steps.
        cal_tasks = _load_tasks(task_names, n_each=2, seed=0)
        cal_nan = False
        per_type_accs: dict[str, list[int]] = {}
        sud_accs: list[int] = []
        cd_accs: list[int] = []
        sud_digit_counts: list[int] = []
        disagree_list: list[float] = []
        previews: list[dict[str, Any]] = []
        for idx, ct in enumerate(cal_tasks):
            pair = backend.generate_batch_same_prompt(
                ct.prompt, gen_len=args.gen_len, steps=args.gen_steps,
                order_temps=[args.d1_order_temp, args.d1_order_temp],
                seeds=[100 + idx * 2, 100 + idx * 2 + 1],
                batch_size=min(2, max(1, args.batch_size)),
            )
            cal_nan = cal_nan or any(p["has_nan"] for p in pair)
            ok0 = verify_task_output(ct, pair[0]["text"])
            ok1 = verify_task_output(ct, pair[1]["text"])
            diff = sum(int(a != b) for a, b in zip(pair[0]["token_ids"], pair[1]["token_ids"])) / max(1, args.gen_len)
            disagree_list.append(float(diff))
            per_type_accs.setdefault(ct.task_type, []).extend([int(ok0), int(ok1)])
            if "sudoku" in ct.task_type:
                sud_accs.extend([int(ok0), int(ok1)])
                sud_digit_counts.extend([len(re.findall(r"[1-4]", p["text"])) for p in pair])
            else:
                cd_accs.extend([int(ok0), int(ok1)])
            previews.append({
                "task_id": ct.task_id,
                "task_type": ct.task_type,
                "ok": [bool(ok0), bool(ok1)],
                "disagree_frac": round(float(diff), 4),
                "p0_prefix": pair[0]["text"][:120],
                "p1_prefix": pair[1]["text"][:120],
            })
        calibration = {
            "gen_len": args.gen_len,
            "gen_steps": args.gen_steps,
            "d1_order_temp": args.d1_order_temp,
            "sudoku_parent_acc": round(float(np.mean(sud_accs)) if sud_accs else 0.0, 4),
            "countdown_parent_acc": round(float(np.mean(cd_accs)) if cd_accs else 0.0, 4),
            "per_type_parent_acc": {tt: round(float(np.mean(vals)), 4) for tt, vals in sorted(per_type_accs.items())},
            "sudoku_digit_counts": sud_digit_counts,
            "mean_disagree_frac": round(float(np.mean(disagree_list)) if disagree_list else 0.0, 4),
            "sample_previews": previews,
        }

        nan_found = bool(g_a["has_nan"] or g_b["has_nan"] or rep["has_nan"] or parity_nan or cal_nan)
        payload = {
            "idea_id": "idea_d_dllm_evo",
            "highest_green_rung": "R2" if not nan_found else "R1",
            "hardware": env_info,
            "dtype": getattr(backend, "dtype_label", dtype_name(args.dtype)),
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {
                "mask_token_id": backend.mask_token_id,
                "nan_found": nan_found,
                "gen_nfe": g_a["nfe"],
                "gen_latency_ms": round(g_a["latency_ms"], 2),
                "repair_masked_tokens": int(sum(m_bool)),
                "repair_nfe": rep["nfe"],
                "repair_latency_ms": round(rep["latency_ms"], 2),
                "peak_vram_gib": round(backend.peak_vram_gib(), 3),
                "sample_output_prefix": rep["text"][:80],
                "batch_parity_exact_token_match_frac": round(exact_matches / max(1, len(p_seeds)), 4),
                "batch_parity_max_conf_diff": round(max_conf_diff, 6),
                "calibration": calibration,
            },
            "baseline_metrics": {},
            "gate_results": {"R2_no_nan": "PASS" if not nan_found else "FAIL"},
            "recommendation": "Proceed to R3/R4." if not nan_found else "STOP: investigate NaNs.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0 if not nan_found else 1

    # R3 / R4 / R5
    run_seeds = seeds[:1] if args.rung in ("r3", "r4") else seeds
    n_each = 4 if args.rung == "r3" else (8 if args.rung == "r4" else args.n_per_task)
    n_orders = 8 if args.rung in ("r3", "r4") else args.n_orders
    gen_len = 16 if args.rung == "r3" else args.gen_len
    gen_steps = 4 if args.rung == "r3" else args.gen_steps
    rep_steps = 2 if args.rung == "r3" else args.repair_steps

    tasks = _load_tasks(task_names, n_each=n_each, seed=run_seeds[0])
    d1_res: dict[str, Any] = {}
    d2_res: dict[str, Any] = {}

    with EvalCache(args.cache_path) as cache:
        if args.branch in ("d1", "both"):
            runs = [
                run_two_parent_rescue_pilot(
                    backend, tasks, gen_len=gen_len, gen_steps=gen_steps,
                    repair_steps=rep_steps, seed=s, cache=cache,
                    order_temp=args.d1_order_temp, batch_size=args.batch_size,
                )
                for s in run_seeds
            ]
            # Aggregate per-task-type diagnostics across seeds.
            agg_types: dict[str, dict[str, Any]] = {}
            all_types = sorted({tt for r in runs for tt in r.get("per_task_type", {})})
            for tt in all_types:
                t_runs = [r["per_task_type"][tt] for r in runs if tt in r.get("per_task_type", {})]
                agg_types[tt] = {
                    "total_tasks": int(sum(tr["total_tasks"] for tr in t_runs)),
                    "either_parent_acc": round(float(np.mean([tr["either_parent_acc"] for tr in t_runs])), 4),
                    "wrong_parent_pairs": int(sum(tr["wrong_parent_pairs"] for tr in t_runs)),
                    "identical_wrong_pairs": int(sum(tr["identical_wrong_pairs"] for tr in t_runs)),
                    "maskcross_rescue_rate": round(float(np.mean([tr["maskcross_rescue_rate"] for tr in t_runs])), 4),
                    "random_span_rescue_rate": round(float(np.mean([tr["random_span_rescue_rate"] for tr in t_runs])), 4),
                    "mutation_rescue_rate": round(float(np.mean([tr["mutation_rescue_rate"] for tr in t_runs])), 4),
                    "ose_matched_nfe_rescue_rate": round(float(np.mean([tr["ose_matched_nfe_rescue_rate"] for tr in t_runs])), 4),
                    "mean_dual_inheritance_on_rescue": round(float(np.mean([tr["mean_dual_inheritance_on_rescue"] for tr in t_runs])), 4),
                }
            d1_res = {
                "total_tasks": int(sum(r["total_tasks"] for r in runs)),
                "parent_a_acc": round(float(np.mean([r["parent_a_acc"] for r in runs])), 4),
                "parent_b_acc": round(float(np.mean([r["parent_b_acc"] for r in runs])), 4),
                "either_parent_acc": round(float(np.mean([r["either_parent_acc"] for r in runs])), 4),
                "wrong_parent_pairs_total": int(sum(r["wrong_parent_pairs"] for r in runs)),
                "identical_wrong_pairs": int(sum(r["identical_wrong_pairs"] for r in runs)),
                "mean_disagree_frac": round(float(np.mean([r["mean_disagree_frac"] for r in runs])), 4),
                "mean_masked_frac": round(float(np.mean([r["mean_masked_frac"] for r in runs])), 4),
                "maskcross_rescue_rate": round(float(np.mean([r["maskcross_rescue_rate"] for r in runs])), 4),
                "random_span_rescue_rate": round(float(np.mean([r["random_span_rescue_rate"] for r in runs])), 4),
                "mutation_rescue_rate": round(float(np.mean([r["mutation_rescue_rate"] for r in runs])), 4),
                "ose_matched_nfe_rescue_rate": round(float(np.mean([r["ose_matched_nfe_rescue_rate"] for r in runs])), 4),
                "mean_dual_inheritance_on_rescue": round(float(np.mean([r["mean_dual_inheritance_on_rescue"] for r in runs])), 4),
                "mean_dual_inheritance_all_pairs": round(float(np.mean([r.get("mean_dual_inheritance_all_pairs", 0.0) for r in runs])), 4),
                "per_task_type": agg_types,
            }

        if args.branch in ("d2", "both"):
            # Build structured reusable order policy bank (M policies x N tasks) with batched cache fills.
            rng = np.random.default_rng(run_seeds[0])
            policies = build_order_policy_bank(n_orders=n_orders, gen_len=gen_len)
            order_sigs = np.array([p["sig"] for p in policies], dtype=np.float64)
            corr_mat = np.zeros((len(tasks), n_orders), dtype=np.int32)
            has_gen_batch = hasattr(backend, "generate_batch_same_prompt")

            for i, task in enumerate(tasks):
                keys = [
                    make_cache_key({
                        "idea": "d",
                        "op": "bank_gen",
                        "model": getattr(backend, "model_id", "unknown"),
                        "dtype": getattr(backend, "dtype_label", "unknown"),
                        "task_id": task.task_id,
                        "gen_len": int(gen_len),
                        "steps": int(gen_steps),
                        "policy_name": p["policy_name"],
                        "score_mode": p["score_mode"],
                        "order_temp": round(float(p["order_temp"]), 6),
                        "policy_seed": int(p["policy_seed"]),
                    })
                    for p in policies
                ]
                hits: list[dict[str, Any] | None] = [cache.get(k) for k in keys]
                miss_idx = [j for j, val in enumerate(hits) if val is None]
                if miss_idx:
                    if has_gen_batch:
                        outs = backend.generate_batch_same_prompt(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            order_temps=[policies[j]["order_temp"] for j in miss_idx],
                            seeds=[policies[j]["policy_seed"] for j in miss_idx],
                            order_biases=[policies[j]["order_bias"] for j in miss_idx],
                            score_modes=[policies[j]["score_mode"] for j in miss_idx],
                            batch_size=args.batch_size,
                        )
                    else:
                        outs = [
                            backend.generate_with_order(
                                task.prompt, gen_len=gen_len, steps=gen_steps,
                                order_temp=policies[j]["order_temp"],
                                seed=policies[j]["policy_seed"],
                                order_bias=policies[j]["order_bias"],
                                score_mode=policies[j]["score_mode"],
                            )
                            for j in miss_idx
                        ]
                    for j, g in zip(miss_idx, outs):
                        hits[j] = g
                        cache.put(keys[j], g, latency_ms=float(g.get("latency_ms", 0.0)))
                for j, g in enumerate(hits):
                    assert g is not None
                    corr_mat[i, j] = int(verify_task_output(task, g["text"]))
                if len(tasks) >= 10 and ((i + 1) % 5 == 0 or (i + 1) == len(tasks)):
                    print(
                        f"[D2] task {i + 1}/{len(tasks)} "
                        f"row_hits={int(corr_mat[i].sum())}/{n_orders} "
                        f"mean_acc={float(corr_mat[:i+1].mean()):.4f}",
                        flush=True,
                    )

            # Save bank correctness matrix for zero-shot cross-model transfer analysis.
            bank_meta = {
                "model": getattr(backend, "model_id", args.model),
                "dtype": getattr(backend, "dtype_label", dtype_name(args.dtype)),
                "task_ids": [t.task_id for t in tasks],
                "task_types": [t.task_type for t in tasks],
                "policy_names": [p["policy_name"] for p in policies],
                "order_sigs": [round(float(x), 6) for x in order_sigs.tolist()],
                "corr_mat": corr_mat.tolist(),
            }
            (out_dir / "d2_bank_matrix.json").write_text(
                json.dumps(bank_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # Evaluate across multiple independent stratified 50/50 train/test splits (0 extra GPU calls).
            by_type_idx: dict[str, list[int]] = {}
            for i, task in enumerate(tasks):
                by_type_idx.setdefault(task.task_type, []).append(i)
            n_splits = 1 if args.rung in ("r3", "r4") else max(1, int(args.d2_splits))

            evo_p4, evo_m4, ose4_p4, ose4_m4, ose8_p4 = [], [], [], [], []
            anti_p4, anti_m4, gdiv_p4, gdiv_m4, topk_p4, topk_m4 = [], [], [], [], [], []
            for sp in range(n_splits):
                sp_rng = np.random.default_rng(sp)
                tr_idx: list[int] = []
                te_idx: list[int] = []
                for tt in sorted(by_type_idx):
                    idxs = sp_rng.permutation(by_type_idx[tt]).tolist()
                    if len(idxs) == 1:
                        tr_idx.extend(idxs)
                    else:
                        h = len(idxs) // 2
                        tr_idx.extend(idxs[:h])
                        te_idx.extend(idxs[h:])
                if not tr_idx:
                    tr_idx = list(range(len(tasks)))
                if not te_idx:
                    te_idx = list(tr_idx)
                tr_mat = corr_mat[tr_idx]
                te_mat = corr_mat[te_idx]

                for s in run_seeds:
                    evo = run_evoteam_subset_ea(tr_mat, order_sigs, k=4, pop_size=24, generations=30, seed=s + sp * 100)
                    ev_evo = evaluate_team_on_test(tuple(evo["best_team"]), te_mat)
                    ev_r4 = evaluate_team_on_test(random_k_team(n_orders, 4, seed=s + sp * 100), te_mat)
                    ev_r8 = evaluate_team_on_test(random_k_team(n_orders, min(8, n_orders), seed=s + sp * 100), te_mat)
                    ev_anti = evaluate_team_on_test(antithetic_order_team(order_sigs, 4), te_mat)
                    ev_gdiv = evaluate_team_on_test(greedy_diversity_team(tr_mat, 4), te_mat)
                    ev_topk = evaluate_team_on_test(best_k_indiv_team(tr_mat, 4), te_mat)
                    evo_p4.append(ev_evo["pass_at_k"])
                    evo_m4.append(ev_evo["majority_acc"])
                    ose4_p4.append(ev_r4["pass_at_k"])
                    ose4_m4.append(ev_r4["majority_acc"])
                    ose8_p4.append(ev_r8["pass_at_k"])
                    anti_p4.append(ev_anti["pass_at_k"])
                    anti_m4.append(ev_anti["majority_acc"])
                    gdiv_p4.append(ev_gdiv["pass_at_k"])
                    gdiv_m4.append(ev_gdiv["majority_acc"])
                    topk_p4.append(ev_topk["pass_at_k"])
                    topk_m4.append(ev_topk["majority_acc"])

            per_order_acc = corr_mat.mean(axis=0)
            row_sums = corr_mat.sum(axis=1)
            per_type_single = {
                tt: round(float(corr_mat[idxs].mean()), 4)
                for tt, idxs in sorted(by_type_idx.items())
            }
            per_type_oracle = {
                tt: round(float(np.mean(np.any(corr_mat[idxs] > 0, axis=1))), 4)
                for tt, idxs in sorted(by_type_idx.items())
            }
            d2_res = {
                "n_splits": n_splits,
                "mean_single_order_acc": round(float(corr_mat.mean()), 4),
                "best_single_order_acc": round(float(per_order_acc.max()), 4),
                "oracle_bank_pass_at_M": round(float(np.mean(row_sums > 0)), 4),
                "n_nontrivial_tasks": int(np.sum((row_sums > 0) & (row_sums < n_orders))),
                "evoteam_k4_test_pass": round(float(np.mean(evo_p4)), 4),
                "evoteam_k4_test_pass_std": round(float(np.std(evo_p4)), 4),
                "evoteam_k4_test_maj": round(float(np.mean(evo_m4)), 4),
                "topk_indiv_k4_test_pass": round(float(np.mean(topk_p4)), 4),
                "topk_indiv_k4_test_pass_std": round(float(np.std(topk_p4)), 4),
                "topk_indiv_k4_test_maj": round(float(np.mean(topk_m4)), 4),
                "ose_k4_test_pass": round(float(np.mean(ose4_p4)), 4),
                "ose_k4_test_pass_std": round(float(np.std(ose4_p4)), 4),
                "ose_k4_test_maj": round(float(np.mean(ose4_m4)), 4),
                "ose_k8_test_pass": round(float(np.mean(ose8_p4)), 4),
                "ose_k8_test_pass_std": round(float(np.std(ose8_p4)), 4),
                "antithetic_k4_test_pass": round(float(np.mean(anti_p4)), 4),
                "antithetic_k4_test_pass_std": round(float(np.std(anti_p4)), 4),
                "antithetic_k4_test_maj": round(float(np.mean(anti_m4)), 4),
                "greedy_div_k4_test_pass": round(float(np.mean(gdiv_p4)), 4),
                "greedy_div_k4_test_pass_std": round(float(np.std(gdiv_p4)), 4),
                "greedy_div_k4_test_maj": round(float(np.mean(gdiv_m4)), 4),
                "evoteam_minus_ose4_pp": round((float(np.mean(evo_p4)) - float(np.mean(ose4_p4))) * 100.0, 2),
                "evoteam_minus_topk_pp": round((float(np.mean(evo_p4)) - float(np.mean(topk_p4))) * 100.0, 2),
                "antithetic_minus_ose4_pp": round((float(np.mean(anti_p4)) - float(np.mean(ose4_p4))) * 100.0, 2),
                "per_task_type_single_acc": per_type_single,
                "per_task_type_oracle_pass": per_type_oracle,
            }

    d1_pass = bool(
        d1_res
        and (d1_res["maskcross_rescue_rate"] - d1_res["mutation_rescue_rate"]) >= 0.05
        and (d1_res["maskcross_rescue_rate"] - d1_res["ose_matched_nfe_rescue_rate"]) >= 0.05
        and d1_res["mean_dual_inheritance_on_rescue"] > 0.30
    )
    d2_pass = bool(
        d2_res
        and d2_res["evoteam_k4_test_pass"] > 0.0
        and (
            (d2_res["evoteam_k4_test_pass"] >= d2_res["ose_k8_test_pass"] and d2_res["evoteam_minus_ose4_pp"] > 0.0)
            or d2_res["evoteam_minus_ose4_pp"] >= 5.0
        )
    )
    gates = {
        "D1_maskcross_rescue_and_inheritance": "PASS" if d1_pass else ("NOT_RUN" if not d1_res else "FAIL"),
        "D2_evoteam_k4_vs_ose": "PASS" if d2_pass else ("NOT_RUN" if not d2_res else "FAIL"),
    }
    payload = {
        "idea_id": "idea_d_dllm_evo",
        "highest_green_rung": args.rung.upper(),
        "hardware": env_info,
        "dtype": getattr(backend, "dtype_label", dtype_name(args.dtype)),
        "seeds": run_seeds,
        "wall_clock_seconds": round(time.perf_counter() - t0, 3),
        "primary_metrics": {"d1_maskcross": d1_res, "d2_evoteam": d2_res},
        "baseline_metrics": {"d1_maskcross": d1_res, "d2_evoteam": d2_res},
        "gate_results": gates,
        "recommendation": (
            "GO_D1" if (args.rung == "r5" and d1_pass)
            else ("GO_D2" if (args.rung == "r5" and d2_pass)
                  else (f"{args.rung.upper()} smoke passed — run R5 BF16 on RTX 3090" if args.rung in ("r3", "r4") else "KILL / revisit"))
        ),
    }
    write_summary_json(out_dir / "summary.json", payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
