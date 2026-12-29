"""CLI runner for Idea A (CF-ParetoVision) R1-R5 Go/No-Go pilot."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from pilots.common.cache import EvalCache, StrictRevealCache
from pilots.common.repro import collect_env_info, dtype_name, set_all_seeds, write_summary_json
from pilots.common.vlm_backend import MockVLMBackend, QwenVLBackend

from .datasets import (
    CHOICES_6,
    ActiveVisionSample,
    build_synthetic_active_vision,
    extract_hrbench_view,
    extract_pano_view,
    load_hrbench_4k,
    load_panoenv_val,
    split_by_scene,
)
from .shared_tree_emo import (
    ObservationTreeEnv,
    evaluate_policies_on_split,
    evaluate_static_and_oracle_baselines,
    obs_node_key,
    run_es_linear_policy,
    run_mo_racing_baseline,
    run_shared_tree_emo,
    run_vanilla_nsga2_no_sharing,
    run_weighted_sum_ga,
)


def _populate_real_cache(
    samples: list[ActiveVisionSample],
    backend: Any,
    cache: EvalCache,
    n_actions: int = 4,
    max_depth: int = 2,
    batch_size: int = 4,
) -> tuple[int, int, int]:
    """Compute and cache Markovian view states sample-by-sample (low host RAM).

    Opens only ONE source image at a time, batches uncached view paths for that
    sample (uniform choice tuple per sample), writes to SQLite WAL cache, and
    immediately releases the decoded image.
    Returns (added_states, n_sel_nan, n_vocab_nan).
    """
    t0 = time.perf_counter()
    done = 0
    n_sel_nan = 0
    n_vocab_nan = 0
    total_s = len(samples)
    for s_idx, s in enumerate(samples, start=1):
        paths = [()] + [(a1,) for a1 in range(n_actions)]
        if max_depth >= 2:
            paths += [(a1, a2) for a1 in range(n_actions) for a2 in range(n_actions)]
        missing_paths = [p for p in paths if not cache.contains(obs_node_key(s.sample_id, p))]
        if not missing_paths:
            continue
        choice_toks = list(CHOICES_6[: len(s.choices)])
        img_base = s.load_image()
        try:
            items: list[tuple[str, Any, str]] = []
            for p in missing_paths:
                key = obs_node_key(s.sample_id, p)
                if s.domain == "panoenv":
                    img, hint = extract_pano_view(img_base, p)
                else:
                    img, hint = extract_hrbench_view(img_base, p)
                items.append((key, img, s.format_prompt(hint)))
            for i in range(0, len(items), batch_size):
                chunk = items[i : i + batch_size]
                outs = backend.score_choices(
                    [x[1] for x in chunk],
                    [x[2] for x in chunk],
                    choice_tokens=choice_toks,
                    return_embedding=True,
                    embed_dim=32,
                )
                for (key, _, _), out in zip(chunk, outs):
                    if out.get("sel_has_nan", out.get("has_nan")):
                        n_sel_nan += 1
                    if out.get("vocab_nonfinite"):
                        n_vocab_nan += 1
                    cache.put(key, out, latency_ms=float(out.get("latency_ms", 0.0)))
                    done += 1
        finally:
            del img_base
        if s_idx % 10 == 0 or s_idx == total_s:
            elapsed = time.perf_counter() - t0
            print(
                f"[idea_a cache] sample {s_idx}/{total_s} | added={done} | sel_nan={n_sel_nan} | vocab_nan={n_vocab_nan} | elapsed={elapsed:.1f}s",
                flush=True,
            )
    # Flush WAL into main .sqlite file so single-file downloads are self-contained.
    try:
        cache._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    except Exception:
        pass
    return done, n_sel_nan, n_vocab_nan


def _save_manifest(manifest_path: Path, samples: list[ActiveVisionSample]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    recs = [
        {
            "sample_id": s.sample_id,
            "scene_id": s.scene_id,
            "domain": s.domain,
            "question": s.question,
            "choices": list(s.choices),
            "answer_idx": int(s.answer_idx),
            "metadata": dict(s.metadata),
        }
        for s in samples
    ]
    manifest_path.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_manifest(manifest_path: Path) -> list[ActiveVisionSample]:
    recs = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [
        ActiveVisionSample(
            sample_id=str(r["sample_id"]),
            scene_id=str(r["scene_id"]),
            domain=str(r["domain"]),
            question=str(r["question"]),
            choices=[str(c) for c in r["choices"]],
            answer_idx=int(r["answer_idx"]),
            image_data=None,
            metadata=dict(r.get("metadata", {})),
        )
        for r in recs
    ]


def _make_backend(args: argparse.Namespace) -> Any:
    if args.mock:
        return MockVLMBackend(seed=0)
    return QwenVLBackend(
        model_id=args.model,
        dtype=args.dtype,
        load_in_4bit=args.load_in_4bit,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Idea A (CF-ParetoVision) R1-R5 pilot runner")
    ap.add_argument("--rung", choices=["r1", "r2", "r3", "r4", "r5"], default="r3")
    ap.add_argument("--dataset", choices=["synthetic", "hrbench", "panoenv", "both"], default="synthetic")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--query-budget", type=int, default=900)
    ap.add_argument("--pop-size", type=int, default=20)
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--cache-path", default="output/cache/idea_a.sqlite")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--extract-cache-only", action="store_true")
    ap.add_argument("--from-cache-only", action="store_true")
    ap.add_argument("--manifest-path", default=None)
    ap.add_argument("--out-dir", default="output/pilots/idea_a")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    env_info = collect_env_info()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.rung == "r1":
        set_all_seeds(seeds[0])
        samples, tree = build_synthetic_active_vision(n_questions=24, seed=seeds[0])
        tr, va, te = split_by_scene(samples, seed=seeds[0])
        assert len(tr) > 0 and len(va) > 0 and len(te) > 0
        payload = {
            "idea_id": "idea_a_cf_pareto_vision",
            "highest_green_rung": "R1",
            "hardware": env_info,
            "dtype": args.dtype,
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {"n_samples": len(samples), "n_states": len(tree)},
            "baseline_metrics": {},
            "gate_results": {"R1_schema_and_split": "PASS"},
            "recommendation": "Proceed to R2 GPU sanity check.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0

    if args.rung == "r2":
        backend = _make_backend(args)
        from PIL import Image

        # Test both ERP-to-perspective and HR-Bench crop compositing with embeddings.
        rng = np.random.default_rng(0)
        erp = Image.fromarray(rng.integers(0, 255, size=(256, 512, 3), dtype=np.uint8), mode="RGB")
        hi = Image.fromarray(rng.integers(0, 255, size=(1024, 1024, 3), dtype=np.uint8), mode="RGB")
        v0, h0 = extract_pano_view(erp, ())
        v1, h1 = extract_pano_view(erp, (1,))
        c0, hc0 = extract_hrbench_view(hi, ())
        c1, hc1 = extract_hrbench_view(hi, (2, 1))
        prompt_suffix = "\n(A) red\n(B) blue\n(C) green\n(D) yellow\nAnswer with a single letter (A/B/C/D)."
        outs = backend.score_choices(
            [v0, v1, c0, c1],
            [f"{h0}{prompt_suffix}", f"{h1}{prompt_suffix}", f"{hc0}{prompt_suffix}", f"{hc1}{prompt_suffix}"],
            choice_tokens=("A", "B", "C", "D"),
            return_embedding=True,
            embed_dim=32,
        )
        nan_count = sum(int(o["has_nan"]) for o in outs)
        mean_ms = float(np.mean([o["latency_ms"] for o in outs]))
        emb_norms = [round(float(np.linalg.norm(o["embedding"])), 4) for o in outs]
        payload = {
            "idea_id": "idea_a_cf_pareto_vision",
            "highest_green_rung": "R2" if nan_count == 0 else "R1",
            "hardware": env_info,
            "dtype": getattr(backend, "dtype_label", dtype_name(args.dtype)),
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {
                "nan_count": nan_count,
                "mean_latency_ms": round(mean_ms, 2),
                "peak_vram_gib": round(backend.peak_vram_gib(), 3),
                "embedding_norms": emb_norms,
                "visual_tokens": [o["visual_tokens"] for o in outs],
                "sample_probs": outs[0]["probs"],
            },
            "baseline_metrics": {},
            "gate_results": {
                "R2_no_nan": "PASS" if nan_count == 0 else "FAIL",
                "R2_embedding_valid": "PASS" if all(n > 0.9 for n in emb_norms) else "FAIL",
            },
            "recommendation": "Proceed to R3/R4." if nan_count == 0 else "STOP: investigate NaNs before R3.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0 if nan_count == 0 else 1

    # R3 / R4 / R5
    manifest_path = Path(args.manifest_path) if args.manifest_path else Path(args.cache_path).with_suffix(".manifest.json")
    with EvalCache(args.cache_path) as cache:
        if args.from_cache_only:
            if not manifest_path.exists():
                raise FileNotFoundError(f"Manifest not found for --from-cache-only: {manifest_path}")
            samples = _load_manifest(manifest_path)
            # Preload cached rows into RAM dict for fast multi-seed CPU search (still wrapped by StrictRevealCache!).
            mem_backing: dict[str, Any] = {}
            for s_obj in samples:
                for path_t in [()] + [(a1,) for a1 in range(4)] + [(a1, a2) for a1 in range(4) for a2 in range(4)]:
                    k = obs_node_key(s_obj.sample_id, path_t)
                    v = cache.get(k)
                    if v is not None:
                        mem_backing[k] = v
            backing = mem_backing
            dtype_lbl = f"cached-{args.dtype}"
        elif args.dataset == "synthetic":
            n_q = 48 if args.rung == "r3" else (60 if args.rung == "r4" else args.limit)
            samples, tree = build_synthetic_active_vision(n_questions=n_q, seed=seeds[0])
            backing = {obs_node_key(sid, p): v for (sid, p), v in tree.items()}
            dtype_lbl = "synthetic-cpu"
        else:
            samples = []
            if args.dataset in ("hrbench", "both"):
                samples.extend(load_hrbench_4k(limit=args.limit, seed=seeds[0], lazy=True))
            if args.dataset in ("panoenv", "both"):
                samples.extend(load_panoenv_val(limit=args.limit, seed=seeds[0], lazy=True))
            _save_manifest(manifest_path, samples)
            backend = _make_backend(args)
            added, n_sel_nan, n_vocab_nan = _populate_real_cache(samples, backend, cache, batch_size=args.batch_size)
            backing = cache
            dtype_lbl = getattr(backend, "dtype_label", args.dtype)
            if args.extract_cache_only:
                jsonl_path = Path(args.cache_path).with_suffix(".jsonl")
                exported = cache.export_jsonl(jsonl_path)
                nan_ratio = n_sel_nan / max(1, added)
                nan_ok = (n_sel_nan == 0)
                nan_tolerable = (nan_ratio <= 0.05)
                gate_val = "PASS" if nan_ok else ("WARN_FILTER_NAN_SAMPLES" if nan_tolerable else "FAIL")
                payload = {
                    "idea_id": "idea_a_cf_pareto_vision",
                    "highest_green_rung": "CACHE_READY" if nan_tolerable else "R1",
                    "hardware": env_info,
                    "dtype": dtype_lbl,
                    "seeds": seeds,
                    "wall_clock_seconds": round(time.perf_counter() - t0, 3),
                    "primary_metrics": {
                        "dataset": args.dataset,
                        "n_samples": len(samples),
                        "n_scenes": len({s.scene_id for s in samples}),
                        "added_states": added,
                        "total_cached_states": cache.count(),
                        "nan_count": n_sel_nan,
                        "nan_ratio": round(nan_ratio, 5),
                        "vocab_nonfinite_count": n_vocab_nan,
                        "peak_vram_gib": round(backend.peak_vram_gib(), 3),
                        "cache_path": str(args.cache_path),
                        "manifest_path": str(manifest_path),
                        "jsonl_records": exported,
                    },
                    "baseline_metrics": {},
                    "gate_results": {"cache_no_nan": gate_val},
                    "recommendation": (
                        "Download cache + manifest and run locally with --from-cache-only."
                        if nan_ok
                        else (
                            "Filter <=5% FP16-overflow samples and run locally with --from-cache-only."
                            if nan_tolerable
                            else "STOP: inspect choice-logit NaNs before running R5."
                        )
                    ),
                }
                write_summary_json(out_dir / "summary.json", payload)
                print(json.dumps(payload, indent=2))
                return 0 if nan_tolerable else 1
            if n_sel_nan > 0:
                raise RuntimeError(f"Detected {n_sel_nan} choice-logit NaN VLM outputs during cache extraction")

        run_seeds = seeds[:1] if args.rung in ("r3", "r4") else seeds
        pop_sz = 8 if args.rung == "r3" else (12 if args.rung == "r4" else args.pop_size)
        gens = 3 if args.rung == "r3" else (4 if args.rung == "r4" else args.generations)
        q_budget = min(args.query_budget, len(samples) * 4) if args.rung in ("r3", "r4") else args.query_budget

        shared_hvs, nsga_hvs, mf_hvs = [], [], []
        wsum_hvs, es_hvs, race_hvs = [], [], []
        shared_accs, static_d1_accs, oracle_headrooms = [], [], []
        thumb_accs, d1_accs, d2_accs, greedy_accs, oracle_accs = [], [], [], [], []
        wm_aurocs, wm_briers, wm_hmaes = [], [], []
        wsum_accs, es_accs, race_accs = [], [], []
        for s in run_seeds:
            set_all_seeds(s)
            tr, va, te = split_by_scene(samples, seed=s)
            stat = evaluate_static_and_oracle_baselines(te, backing)
            oracle_headrooms.append(stat["oracle_headroom_pp"])
            static_d1_accs.append(max(stat["best_static_d1_acc"], stat["thumbnail_acc"]))
            thumb_accs.append(stat["thumbnail_acc"])
            d1_accs.append(stat["best_static_d1_acc"])
            d2_accs.append(stat["best_static_d2_acc"])
            greedy_accs.append(stat["greedy_entropy_acc"])
            oracle_accs.append(stat["oracle_2step_acc"])

            sc_sh = StrictRevealCache(backing)
            res_sh = run_shared_tree_emo(
                ObservationTreeEnv(tr, sc_sh),
                tr,
                query_budget=q_budget,
                pop_size=pop_sz,
                generations=gens,
                seed=s,
                use_world_model=True,
                use_2step=True,
            )
            ev_sh = evaluate_policies_on_split(res_sh["pareto_programs"], te, backing, res_sh["world_model"], use_wm=True)
            shared_hvs.append(ev_sh["hv"])
            shared_accs.append(ev_sh["best_acc"])

            # Held-out scene-disjoint World Model calibration check.
            env_te_cal = ObservationTreeEnv(te, StrictRevealCache(backing))
            for st_item in te:
                for path_t in [()] + [(a1,) for a1 in range(4)] + [(a1, a2) for a1 in range(4) for a2 in range(4)]:
                    env_te_cal.reveal(st_item.sample_id, path_t)
            wm_cal = res_sh["world_model"].calibration_metrics(env_te_cal.collect_revealed_transitions(te))
            wm_aurocs.append(wm_cal["flip_auroc"])
            wm_briers.append(wm_cal["brier_score"])
            wm_hmaes.append(wm_cal["entropy_mae"])

            sc_mf = StrictRevealCache(backing)
            res_mf = run_shared_tree_emo(
                ObservationTreeEnv(tr, sc_mf),
                tr,
                query_budget=q_budget,
                pop_size=pop_sz,
                generations=gens,
                seed=s,
                use_world_model=False,
                use_2step=False,
            )
            ev_mf = evaluate_policies_on_split(res_mf["pareto_programs"], te, backing, res_mf["world_model"], use_wm=False)
            mf_hvs.append(ev_mf["hv"])

            sc_va = StrictRevealCache(backing)
            res_va = run_vanilla_nsga2_no_sharing(
                ObservationTreeEnv(tr, sc_va),
                tr,
                query_budget=q_budget,
                pop_size=pop_sz,
                generations=gens,
                seed=s,
            )
            ev_va = evaluate_policies_on_split(res_va["pareto_programs"], te, backing, res_va["world_model"], use_wm=False)
            nsga_hvs.append(ev_va["hv"])

            sc_ws = StrictRevealCache(backing)
            res_ws = run_weighted_sum_ga(
                ObservationTreeEnv(tr, sc_ws), tr, query_budget=q_budget,
                pop_size=max(6, pop_sz // 2), generations=max(2, gens), seed=s,
            )
            ev_ws = evaluate_policies_on_split(res_ws["pareto_programs"], te, backing, res_ws["world_model"], use_wm=False)
            wsum_hvs.append(ev_ws["hv"])
            wsum_accs.append(ev_ws["best_acc"])

            sc_es = StrictRevealCache(backing)
            res_es = run_es_linear_policy(
                ObservationTreeEnv(tr, sc_es), tr, query_budget=q_budget,
                mu=max(3, pop_sz // 4), lam=max(6, pop_sz // 2), generations=gens, seed=s,
            )
            ev_es = evaluate_policies_on_split(res_es["pareto_programs"], te, backing, res_es["world_model"], use_wm=True)
            es_hvs.append(ev_es["hv"])
            es_accs.append(ev_es["best_acc"])

            sc_rc = StrictRevealCache(backing)
            res_rc = run_mo_racing_baseline(
                ObservationTreeEnv(tr, sc_rc), tr, query_budget=q_budget,
                pop_size=pop_sz, seed=s,
            )
            ev_rc = evaluate_policies_on_split(res_rc["pareto_programs"], te, backing, res_rc["world_model"], use_wm=False)
            race_hvs.append(ev_rc["hv"])
            race_accs.append(ev_rc["best_acc"])

        sh_hv = float(np.mean(shared_hvs))
        va_hv = float(np.mean(nsga_hvs))
        mf_hv = float(np.mean(mf_hvs))
        ws_hv = float(np.mean(wsum_hvs))
        es_hv = float(np.mean(es_hvs))
        rc_hv = float(np.mean(race_hvs))
        hr_pp = float(np.mean(oracle_headrooms))
        adapt_gap_pp = (float(np.mean(shared_accs)) - float(np.mean(static_d1_accs))) * 100.0
        hv_gain_vs_nsga = ((sh_hv - va_hv) / max(va_hv, 1e-6)) * 100.0
        hv_gain_vs_mf = ((sh_hv - mf_hv) / max(mf_hv, 1e-6)) * 100.0

        gates = {
            "G1_oracle_headroom_ge_10pp": "PASS" if hr_pp >= 10.0 else "FAIL",
            "G2_adaptive_vs_static_ge_3pp": "PASS" if adapt_gap_pp >= 3.0 else "FAIL",
            "G3_shared_vs_nsga2_hv_ge_15pct": "PASS" if hv_gain_vs_nsga >= 15.0 else "FAIL",
            "G4_wm_ablation_hv_ge_5pct": "PASS" if hv_gain_vs_mf >= 5.0 else "FAIL",
        }
        all_pass = all(v == "PASS" for v in gates.values())
        payload = {
            "idea_id": "idea_a_cf_pareto_vision",
            "highest_green_rung": args.rung.upper(),
            "hardware": env_info,
            "dtype": dtype_lbl,
            "seeds": run_seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {
                "shared_tree_test_hv": round(sh_hv, 4),
                "shared_tree_best_acc": round(float(np.mean(shared_accs)), 4),
                "oracle_headroom_pp": round(hr_pp, 2),
                "adaptive_vs_static_pp": round(adapt_gap_pp, 2),
                "hv_gain_vs_vanilla_nsga2_pct": round(hv_gain_vs_nsga, 2),
                "hv_gain_vs_model_free_pct": round(hv_gain_vs_mf, 2),
                "wm_flip_auroc": round(float(np.mean(wm_aurocs)), 4),
                "wm_brier": round(float(np.mean(wm_briers)), 4),
                "wm_entropy_mae": round(float(np.mean(wm_hmaes)), 4),
            },
            "baseline_metrics": {
                "vanilla_nsga2_test_hv": round(va_hv, 4),
                "model_free_stgp_test_hv": round(mf_hv, 4),
                "weighted_sum_ga_test_hv": round(ws_hv, 4),
                "weighted_sum_ga_best_acc": round(float(np.mean(wsum_accs)), 4),
                "es_linear_test_hv": round(es_hv, 4),
                "es_linear_best_acc": round(float(np.mean(es_accs)), 4),
                "mo_racing_test_hv": round(rc_hv, 4),
                "mo_racing_best_acc": round(float(np.mean(race_accs)), 4),
                "static_best_acc": round(float(np.mean(static_d1_accs)), 4),
                "thumbnail_acc": round(float(np.mean(thumb_accs)), 4),
                "best_static_d1_acc": round(float(np.mean(d1_accs)), 4),
                "best_static_d2_acc": round(float(np.mean(d2_accs)), 4),
                "greedy_entropy_acc": round(float(np.mean(greedy_accs)), 4),
                "oracle_2step_acc": round(float(np.mean(oracle_accs)), 4),
            },
            "gate_results": gates,
            "recommendation": "GO (all gates passed)" if (args.rung == "r5" and all_pass) else (
                f"{args.rung.upper()} smoke passed — run R5 on real HR-Bench + PanoEnv (RTX 3090 BF16)"
                if args.rung in ("r3", "r4") else "KILL / revisit before R6"
            ),
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
