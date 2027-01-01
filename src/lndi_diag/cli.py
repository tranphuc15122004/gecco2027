"""Unified CLI entry point for LNDI Prob-phase diagnostics (remediated post-Codex audit)."""

from __future__ import annotations

import argparse
from pathlib import Path

from lndi_diag.manifest import strict_json_dumps, validate_env_list
from lndi_diag.step0_parity import run_step0
from lndi_diag.step1_prevalence import (
    run_step1_aggregate,
    run_step1_calib,
    run_step1_collect,
    run_step1_label,
    run_step1_sample_pairs,
)
from lndi_diag.step2_impact import (
    run_step2_aggregate,
    run_step2a_regret,
    run_step2b_fork,
    run_step2c_planners,
)
from lndi_diag.step3_mechanism import (
    generate_master_report,
    run_step3_aggregate,
    run_step3a_enrich,
    run_step3b_probes,
)


def main() -> None:
    p = argparse.ArgumentParser(description="LNDI Prob-Phase Diagnostic CLI (Plan v2, remediated)")
    p.add_argument(
        "--stage",
        required=True,
        choices=[
            "step0",
            "step1_calib",
            "step1_collect",
            "step1_sample",
            "step1_label",
            "step1_aggregate",
            "step2a_regret",
            "step2b_fork",
            "step2c_planners",
            "step2_aggregate",
            "step3a_enrich",
            "step3b_probes",
            "step3_aggregate",
            "master_report",
        ],
    )
    p.add_argument("--envs", default="pusht,wall", help="Comma-separated envs for multi-env stages.")
    p.add_argument("--env", default="pusht", help="Single env for per-env stages.")
    p.add_argument("--out-dir", default="output/lndi_diag")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--require-cuda", action="store_true", help="Fail hard instead of silently falling back to CPU.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--vit-batch-size", type=int, default=128)
    p.add_argument("--pred-batch-size", type=int, default=256)
    p.add_argument("--use-sdpa", dest="use_sdpa", action="store_true", default=True)
    p.add_argument("--no-sdpa", dest="use_sdpa", action="store_false")
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--include-ood-wall", action="store_true")
    p.add_argument("--run-horizon-sensitivity", action="store_true")
    p.add_argument("--prev-goal-offset", type=int, default=0, help="Disjoint B_prev slice offset (use 800 for frozen v2.1 replication).")
    p.add_argument("--allow-proximity-qualified", action="store_true", help="Allow Step 2/3 per-env strictly on proximity-qualified (INSUFFICIENT_OVERLAP) envs with valid integrity.")
    p.add_argument("--smoke", action="store_true", help="Run tiny fast non-scientific smoke budgets.")
    p.add_argument("--allow-ungated", action="store_true", help="Bypass Gate 1/2 stops (ONLY allowed with --smoke!).")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-goals-int", type=int, default=200, help="Step 2B screened goal groups (targets >=235 eligible eps).")
    p.add_argument("--target-rev", type=int, default=200)
    p.add_argument("--target-ctrl", type=int, default=200)
    p.add_argument("--n-goals-enrich", type=int, default=120)
    p.add_argument("--rgb-size", type=int, default=64)
    args = p.parse_args()

    if args.allow_ungated and not args.smoke:
        raise RuntimeError("--allow-ungated is strictly restricted to --smoke mode (P0-24).")

    envs = validate_env_list(args.envs.split(","))
    env = validate_env_list([args.env])[0]
    out_dir = Path(args.out_dir)
    sm = bool(args.smoke)
    n_boot = 200 if sm else int(args.n_boot)

    if args.stage == "step0":
        res = run_step0(
            out_dir=out_dir, device=args.device, use_sdpa=args.use_sdpa,
            n_trajectories=16 if sm else 100,
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
            smoke=sm, require_cuda=args.require_cuda,
        )
    elif args.stage == "step1_calib":
        res = run_step1_calib(
            env_name=env, out_dir=out_dir, device=args.device, use_sdpa=args.use_sdpa,
            n_goals=3 if sm else 20, n_eps=3 if sm else 8,
            n_blocks=8 if sm else 10, diag_blocks=(4, 5) if sm else (4, 5, 6, 7),
            cem_samples=16 if sm else 32, cem_iters=2 if sm else 3, cem_topk=4 if sm else 8,
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
            smoke=sm, require_cuda=args.require_cuda,
        )
    elif args.stage == "step1_collect":
        res = run_step1_collect(
            env_name=env, out_dir=out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
            device=args.device, use_sdpa=args.use_sdpa,
            n_goals=4 if sm else 60, n_eps=3 if sm else 8,
            n_blocks=8 if sm else 10, diag_blocks=(4, 5) if sm else (4, 5, 6, 7),
            cem_samples=16 if sm else 32, cem_iters=2 if sm else 3, cem_topk=4 if sm else 8,
            n_same_start_goals=1 if sm else 12,
            include_ood_wall=args.include_ood_wall, n_ood_wall_goals=1 if sm else 15,
            run_horizon_sensitivity=args.run_horizon_sensitivity,
            prev_goal_offset=int(args.prev_goal_offset),
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
            smoke=sm, require_cuda=args.require_cuda,
        )
    elif args.stage == "step1_sample":
        res = run_step1_sample_pairs(env_name=env, out_dir=out_dir, controls_per_decile=2 if sm else 60, smoke=sm)
    elif args.stage == "step1_label":
        res = run_step1_label(
            env_name=env, out_dir=out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
            device=args.device, use_sdpa=args.use_sdpa, limit_pairs=args.limit_pairs,
            cma_starts=1 if sm else 2, cma_pop=4 if sm else 8, cma_gens=2 if sm else 4,
            reps_per_batch=4 if sm else 20, min_pass_per_batch=3 if sm else 16,
            confirm_controls_cap=2 if sm else 24,
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
            smoke=sm, require_cuda=args.require_cuda,
        )
    elif args.stage == "step1_aggregate":
        res = run_step1_aggregate(envs=envs, out_dir=out_dir, n_boot=n_boot, smoke=sm)
    elif args.stage == "step2a_regret":
        res = run_step2a_regret(
            env_name=env, out_dir=out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
            device="cpu", use_sdpa=args.use_sdpa,
            n_first=6 if sm else 32, n_cont=6 if sm else 32,
            allow_ungated=args.allow_ungated,
            allow_proximity_qualified=args.allow_proximity_qualified, smoke=sm,
        )
    elif args.stage == "step2b_fork":
        res = run_step2b_fork(
            env_name=env, out_dir=out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
            device=args.device, use_sdpa=args.use_sdpa,
            n_goals_int=2 if sm else int(args.n_goals_int),
            n_eps=3 if sm else 8,
            n_blocks=8 if sm else 10, diag_blocks=(4, 5) if sm else (4, 5, 6, 7),
            override_candidates=6 if sm else 32,
            allow_ungated=args.allow_ungated,
            allow_proximity_qualified=args.allow_proximity_qualified, smoke=sm, require_cuda=args.require_cuda,
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
        )
    elif args.stage == "step2c_planners":
        res = run_step2c_planners(
            env_name=env, out_dir=out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
            device=args.device, use_sdpa=args.use_sdpa,
            n_seeds=2 if sm else 5, max_pairs=2 if sm else 40, n_cont_eval=4 if sm else 16,
            allow_ungated=args.allow_ungated,
            allow_proximity_qualified=args.allow_proximity_qualified, smoke=sm, require_cuda=args.require_cuda,
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
        )
    elif args.stage == "step2_aggregate":
        res = run_step2_aggregate(envs=envs, out_dir=out_dir, n_boot=n_boot, smoke=sm)
    elif args.stage == "step3a_enrich":
        res = run_step3a_enrich(
            env_name=env, out_dir=out_dir, shard_id=args.shard_id, num_shards=args.num_shards,
            device=args.device, use_sdpa=args.use_sdpa,
            target_rev=4 if sm else int(args.target_rev),
            target_ctrl=4 if sm else int(args.target_ctrl),
            n_goals_max=4 if sm else int(args.n_goals_enrich),
            n_eps=3 if sm else 8,
            n_blocks=8 if sm else 10, diag_blocks=(4, 5) if sm else (4, 5, 6, 7),
            rgb_size=32 if sm else int(args.rgb_size),
            allow_ungated=args.allow_ungated,
            allow_proximity_qualified=args.allow_proximity_qualified, smoke=sm, require_cuda=args.require_cuda,
            vit_batch_size=args.vit_batch_size, pred_batch_size=args.pred_batch_size,
        )
    elif args.stage == "step3b_probes":
        res = run_step3b_probes(
            env_name=env, out_dir=out_dir, device=args.device,
            n_folds=2 if sm else 5, epochs_vec=6 if sm else 30, epochs_spatial=4 if sm else 25,
            allow_ungated=args.allow_ungated,
            allow_proximity_qualified=args.allow_proximity_qualified, smoke=sm,
        )
    elif args.stage == "step3_aggregate":
        res = run_step3_aggregate(envs=envs, out_dir=out_dir)
    else:
        res = generate_master_report(out_dir=out_dir, envs=envs)

    print(strict_json_dumps(res, indent=2))


if __name__ == "__main__":
    main()
