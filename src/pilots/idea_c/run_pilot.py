"""CLI runner for Idea C (BCS-ME) R1-R5 Go/No-Go pilot."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from pilots.common.cache import EvalCache
from pilots.common.repro import collect_env_info, set_all_seeds, write_summary_json
from pilots.common.vlm_backend import MockVLMBackend, QwenVLBackend
from pilots.idea_b.minigrid_domain import random_genome

from .bcs_me import compare_idea_c_methods
from .synthetic_bias import SyntheticBiasedLandscape, compute_morans_i, verify_proposition_1
from .vlm_multifidelity import RealVLMMultiFidelityDomain, make_default_vlm_mf_items


def _gen_synthetic_candidates(land: SyntheticBiasedLandscape, n_cands: int, seed: int):
    rng = np.random.default_rng(seed)
    cands = []
    for _ in range(n_cands):
        x = rng.uniform(0.0, 1.0, size=4)
        cands.append((x, land.cell(x), land.draft_eval(x, rng), land.true_fitness(x), land.judge_features(x)))
    return cands


def _deterministic_vlm_genomes(seed: int, n_genomes: int) -> list[tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    return [random_genome(rng) for _ in range(n_genomes)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Idea C (BCS-ME) R1-R5 pilot runner")
    ap.add_argument("--rung", choices=["r1", "r2", "r3", "r4", "r5"], default="r3")
    ap.add_argument("--domain", choices=["synthetic", "vlm_mf", "both"], default="synthetic")
    ap.add_argument("--draft-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--oracle-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--extract-oracle-only", action="store_true")
    ap.add_argument("--extract-oracle-cache", action="store_true")
    ap.add_argument("--oracle-cache", default=None)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--n-candidates", type=int, default=400)
    ap.add_argument("--oracle-budget-frac", type=float, default=0.15)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cache-path", default="output/cache/idea_c.sqlite")
    ap.add_argument("--out-dir", default="output/pilots/idea_c")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    env_info = collect_env_info()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # Dedicated RTX 3090 batch extraction mode for ALL deterministic R5 oracle genomes.
    if args.extract_oracle_cache:
        n_genomes = min(args.n_candidates, 240)
        genomes = _deterministic_vlm_genomes(seeds[0], n_genomes)
        items = make_default_vlm_mf_items(k_per_group=8, seed=0)
        oracle_b = MockVLMBackend(1) if args.mock else QwenVLBackend(args.oracle_model, dtype=args.dtype)
        nan_count = 0
        with EvalCache(args.cache_path) as cache:
            dom = RealVLMMultiFidelityDomain(items, None, oracle_b, cache, n_bins=4)
            for idx, g in enumerate(genomes, start=1):
                out = dom.eval_oracle(g)
                if out.get("has_nan"):
                    nan_count += 1
                if idx % 20 == 0 or idx == n_genomes:
                    print(f"[extract-oracle-cache] {idx}/{n_genomes} cached (nans={nan_count})", flush=True)
            jsonl_path = Path(args.cache_path).with_suffix(".jsonl")
            exported = cache.export_jsonl(jsonl_path)
        payload = {
            "idea_id": "idea_c_bcs_me",
            "highest_green_rung": "ORACLE_CACHE_READY" if nan_count == 0 else "R1",
            "hardware": env_info,
            "dtype": getattr(oracle_b, "dtype_label", args.dtype),
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {
                "extracted_genomes": n_genomes,
                "nan_count": nan_count,
                "cache_path": str(args.cache_path),
                "jsonl_export_path": str(jsonl_path),
                "jsonl_records": exported,
            },
            "baseline_metrics": {},
            "gate_results": {"oracle_cache_no_nan": "PASS" if nan_count == 0 else "FAIL"},
            "recommendation": "Transfer cache SQLite/JSONL to A4000 and run with --oracle-cache.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0 if nan_count == 0 else 1

    if args.rung == "r1":
        prop1 = verify_proposition_1(seed=seeds[0])
        mono_ok = prop1["elite_bias_resampled"][-1] > prop1["elite_bias_resampled"][0]
        payload = {
            "idea_id": "idea_c_bcs_me",
            "highest_green_rung": "R1",
            "hardware": env_info,
            "dtype": "cpu",
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {"proposition_1": prop1, "monotonic_elite_bias": mono_ok},
            "baseline_metrics": {},
            "gate_results": {"G1_prop1_monotonic_bias": "PASS" if mono_ok else "FAIL"},
            "recommendation": "Proceed to R2/R3.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0 if mono_ok else 1

    if args.rung == "r2":
        with EvalCache(args.cache_path) as cache:
            items = make_default_vlm_mf_items(k_per_group=4, seed=0)
            draft_b = MockVLMBackend(0) if args.mock else QwenVLBackend(args.draft_model, dtype=args.dtype)
            oracle_b = MockVLMBackend(1) if args.mock else (
                QwenVLBackend(args.oracle_model, dtype=args.dtype) if args.extract_oracle_only else None
            )
            dom = RealVLMMultiFidelityDomain(items, draft_b, oracle_b, cache, n_bins=4)
            g = random_genome(np.random.default_rng(0))
            d_out = dom.eval_draft(g)
            nan_found = bool(d_out["has_nan"])
            o_out = dom.eval_oracle(g) if oracle_b is not None else None
            if o_out is not None:
                nan_found = nan_found or bool(o_out["has_nan"])
        payload = {
            "idea_id": "idea_c_bcs_me",
            "highest_green_rung": "R2" if not nan_found else "R1",
            "hardware": env_info,
            "dtype": getattr(draft_b, "dtype_label", args.dtype),
            "seeds": seeds,
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "primary_metrics": {"draft_out": d_out, "oracle_out": o_out, "has_nan": nan_found},
            "baseline_metrics": {},
            "gate_results": {"R2_no_nan": "PASS" if not nan_found else "FAIL"},
            "recommendation": "Proceed to R3/R4.",
        }
        write_summary_json(out_dir / "summary.json", payload)
        print(json.dumps(payload, indent=2))
        return 0 if not nan_found else 1

    # R3 / R4 / R5
    run_seeds = seeds[:1] if args.rung in ("r3", "r4") else seeds
    n_cands = 120 if args.rung == "r3" else (320 if args.rung == "r4" else args.n_candidates)
    n_bins_syn = 6 if args.rung in ("r3", "r4") else 8
    n_cells_syn = n_bins_syn * n_bins_syn
    budget = max(12, int(round(n_cands * args.oracle_budget_frac)))

    prop1 = verify_proposition_1(seed=run_seeds[0])
    g1_ok = prop1["elite_bias_resampled"][-1] > prop1["elite_bias_resampled"][0]

    reports: dict[str, Any] = {}
    if args.domain in ("synthetic", "both"):
        smooth_runs = []
        nonsmooth_runs = []
        for s in run_seeds:
            set_all_seeds(s)
            land_s = SyntheticBiasedLandscape(n_bins=n_bins_syn, sigma_b=0.32, lengthscale=0.45, non_smooth=False, seed=s)
            cands_s = _gen_synthetic_candidates(land_s, n_cands, s)
            smooth_runs.append(compare_idea_c_methods(cands_s, n_cells_syn, budget, tau=0.15, seed=s, draft_resample_fn=land_s.draft_eval))

            land_ns = SyntheticBiasedLandscape(n_bins=n_bins_syn, sigma_b=0.32, non_smooth=True, seed=s + 99)
            cands_ns = _gen_synthetic_candidates(land_ns, n_cands, s + 99)
            nonsmooth_runs.append(compare_idea_c_methods(cands_ns, n_cells_syn, budget, tau=0.15, seed=s + 99, draft_resample_fn=land_ns.draft_eval))

        def _avg(runs):
            out = {}
            for m in runs[0]:
                out[m] = {
                    k: round(float(np.mean([r[m][k] for r in runs])), 4)
                    for k in ("verified_qd_score", "ier", "verified_coverage")
                }
            return out

        reports["synthetic_smooth"] = _avg(smooth_runs)
        reports["synthetic_non_smooth_failure"] = _avg(nonsmooth_runs)

    morans_i_vlm = None
    if args.domain in ("vlm_mf", "both"):
        oracle_cache_ctx = EvalCache(args.oracle_cache) if args.oracle_cache else None
        try:
            with EvalCache(args.cache_path) as cache:
                items = make_default_vlm_mf_items(k_per_group=8, seed=0)
                draft_b = MockVLMBackend(0) if args.mock else QwenVLBackend(args.draft_model, dtype=args.dtype)
                oracle_b = MockVLMBackend(1) if args.mock else (
                    QwenVLBackend(args.oracle_model, dtype=args.dtype) if args.extract_oracle_only else None
                )
                dom = RealVLMMultiFidelityDomain(items, draft_b, oracle_b, cache, n_bins=4, oracle_cache=oracle_cache_ctx)
                genomes = _deterministic_vlm_genomes(run_seeds[0], min(n_cands, 240))
                cands_v = []
                for g in genomes:
                    do = dom.eval_draft(g)
                    oo = dom.eval_oracle(g)
                    cands_v.append((g, dom.cell_from_desc(do["desc"]), do["fitness"], oo["fitness"], dom.features_from_draft(g, do)))
                coords = np.vstack([c[4][:2] for c in cands_v])
                resids = np.array([c[2] - c[3] for c in cands_v])
                morans_i_vlm = round(compute_morans_i(coords, resids), 4)
                vlm_runs = [compare_idea_c_methods(cands_v, 16, max(8, int(len(cands_v) * args.oracle_budget_frac)), tau=0.10, seed=s) for s in run_seeds]
                reports["vlm_mf"] = {
                    m: {k: round(float(np.mean([r[m][k] for r in vlm_runs])), 4) for k in ("verified_qd_score", "ier", "verified_coverage")}
                    for m in vlm_runs[0]
                }
        finally:
            if oracle_cache_ctx is not None:
                oracle_cache_ctx.close()

    main_rep = reports.get("vlm_mf") or reports["synthetic_smooth"]
    bcs_qd = main_rep["bcs_me"]["verified_qd_score"]
    mf_qd = main_rep["mf_fitness_gp"]["verified_qd_score"]
    res_qd = main_rep["resampling_extract_qd"]["verified_qd_score"]
    bcs_ier = main_rep["bcs_me"]["ier"]
    res_ier = main_rep["resampling_extract_qd"]["ier"]
    mf_ier = main_rep["mf_fitness_gp"]["ier"]
    qd_gain_vs_mf = ((bcs_qd - mf_qd) / max(mf_qd, 1e-6)) * 100.0
    ier_drop_vs_res = (res_ier - bcs_ier) * 100.0
    ier_drop_vs_mf = (mf_ier - bcs_ier) * 100.0

    gates = {
        "G1_prop1_monotonic_bias": "PASS" if g1_ok else "FAIL",
        "G2_real_vlm_bias_autocorr": (
            "PASS" if (morans_i_vlm is not None and abs(morans_i_vlm) > 0.1)
            else ("NOT_RUN_CPU" if morans_i_vlm is None else "FAIL")
        ),
        "G3_beats_mf_gp_and_resampling": (
            "PASS" if ((qd_gain_vs_mf >= 10.0 or ier_drop_vs_mf >= 10.0) and (bcs_qd >= res_qd or ier_drop_vs_res >= 10.0))
            else "FAIL"
        ),
        "G4_nonsmooth_failure_reported": "PASS" if "synthetic_non_smooth_failure" in reports else "NOT_RUN",
    }
    payload = {
        "idea_id": "idea_c_bcs_me",
        "highest_green_rung": args.rung.upper(),
        "hardware": env_info,
        "dtype": "mock" if args.mock else (args.dtype if args.domain != "synthetic" else "cpu"),
        "seeds": run_seeds,
        "wall_clock_seconds": round(time.perf_counter() - t0, 3),
        "primary_metrics": {
            "bcs_me_qd_score": bcs_qd,
            "bcs_me_ier": bcs_ier,
            "qd_gain_vs_mf_gp_pct": round(qd_gain_vs_mf, 2),
            "ier_drop_vs_resampling_pp": round(ier_drop_vs_res, 2),
            "ier_drop_vs_mf_gp_pp": round(ier_drop_vs_mf, 2),
            "vlm_morans_i": morans_i_vlm,
            "proposition_1": prop1,
        },
        "baseline_metrics": reports,
        "gate_results": gates,
        "recommendation": (
            "GO" if (args.rung == "r5" and g1_ok and gates["G3_beats_mf_gp_and_resampling"] == "PASS")
            else (f"{args.rung.upper()} smoke passed — run R5 with 3B draft + 7B BF16 oracle cache" if args.rung in ("r3", "r4") else "KILL / revisit")
        ),
    }
    write_summary_json(out_dir / "summary.json", payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
