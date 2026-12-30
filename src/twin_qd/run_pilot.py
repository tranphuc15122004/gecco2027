"""Remediated Twin-QD Pilot Runner (Set B comparison gates, Set A risk training, Set C LOCKED)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from twin_qd.accounting import ComputeLedger
from twin_qd.calibration import calibrate_env_thresholds
from twin_qd.env_adapter import DinoWMAdapter
from twin_qd.risk_head import TwinRiskEnsemble, build_risk_dataset_from_confirmed
from twin_qd.search_algorithms import (
    build_shared_anchor_pool,
    confirm_witness_robustness_and_regret,
    run_alt_br_cmaes,
    run_joint_cem,
    run_natural_nn_opt,
    run_twin_qd_coev,
)
from twin_qd.splits import guard_set_c, sample_split_seeds
from twin_qd.witness import WitnessArchive


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _paired_bootstrap_ci(diffs: list[float], n_boot: int = 5000, seed: int = 0) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    means = np.mean(arr[idx], axis=1)
    return [round(float(np.quantile(means, 0.025)), 5), round(float(np.quantile(means, 0.975)), 5)]


def _collect_random_mined_exact(
    ad: DinoWMAdapter,
    n_rows_target: int,
    rng_seed: int,
    ledger: ComputeLedger,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Matched-label-budget Set A random mining using exact V_max - Q(b) targets (M41)."""
    if n_rows_target <= 0:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0
    rng = np.random.default_rng(int(rng_seed) + 555)
    n_tuples = max(1, (n_rows_target + 1) // 2)
    seeds = sample_split_seeds("A", n_tuples, rng_seed=rng_seed + 333)
    X_rows, y_rows = [], []
    for sd in seeds:
        anc_snap, g_s = ad.sample_interaction_anchor("A", seed=sd, ledger=ledger)
        gk = ad._current_goal_key
        sfx = rng.uniform(ad.action_low, ad.action_high, size=(2, ad.action_dim)).astype(np.float32)
        h, _, end_s = ad.build_history_obs(anc_snap, sfx, ledger=ledger)
        g_obs = ad.render_goal_obs(g_s, anc_snap, ledger=ledger)
        zh = ad.encode_obs_batch([h], ledger=ledger, goal_keys=[gk])
        zg = ad.encode_obs_batch([[g_obs]], ledger=ledger, goal_keys=[gk])
        fz = ad.summarize_flat_latent(zh)[0]
        fg = ad.summarize_flat_latent(zg)[0]
        # Estimate V and Q(b_u), Q(b_v) across nested continuations.
        b_u = rng.uniform(ad.action_low, ad.action_high, size=ad.action_dim).astype(np.float32)
        b_v = rng.uniform(ad.action_low, ad.action_high, size=ad.action_dim).astype(np.float32)
        conts = [rng.uniform(ad.action_low, ad.action_high, size=(max(1, ad.block_horizon - 1), ad.action_dim)).astype(np.float32) for _ in range(3)]
        qu = max(ad.compute_return(ad.rollout_blocks(end_s, np.vstack([b_u[None, :], c]), ledger=ledger)[0][-1]["state"], g_s) for c in conts)
        qv = max(ad.compute_return(ad.rollout_blocks(end_s, np.vstack([b_v[None, :], c]), ledger=ledger)[0][-1]["state"], g_s) for c in conts)
        vmax = max(qu, qv)
        X_rows.append(np.concatenate([fz, b_u, fg]))
        y_rows.append(float(np.clip(vmax - qu, 0.0, 1.0)))
        if len(X_rows) < n_rows_target:
            X_rows.append(np.concatenate([fz, b_v, fg]))
            y_rows.append(float(np.clip(vmax - qv, 0.0, 1.0)))
    return np.stack(X_rows, axis=0).astype(np.float32), np.asarray(y_rows, dtype=np.float32), n_tuples


def _run_closed_loop_episode(
    ad: DinoWMAdapter,
    anchor_snap: dict[str, Any],
    goal_state: np.ndarray,
    goal_key: str,
    z_goal: dict[str, Any],
    ep_seed: int,
    ledger: ComputeLedger,
    risk_head: TwinRiskEnsemble | None = None,
    beta_risk: float = 0.0,
    n_exec_blocks: int = 3,
) -> float:
    """Closed-loop receding-horizon MPC using waypoint-diverse planner (P0.10)."""
    # Initialize valid history from anchor with zero suffix if k>1.
    hist = [ad.load_state(anchor_snap, ledger=ledger)] * ad.num_hist
    hist_acts = np.zeros((max(0, ad.num_hist - 1), ad.action_dim), dtype=np.float32) if ad.num_hist > 1 else None
    cur_snap = anchor_snap
    zg = {"visual": z_goal["visual"].to(ad.device), "proprio": z_goal["proprio"].to(ad.device)}

    for step_b in range(int(n_exec_blocks)):
        zh = ad.encode_obs_batch([hist], ledger=ledger, goal_keys=[goal_key])
        plan, _ = ad.cma_mae_plan_step(
            zh, hist_acts, zg,
            horizon_blocks=ad.block_horizon,
            num_samples=32,
            topk=8,
            opt_steps=3,
            seed=ep_seed * 100 + step_b,
            ledger=ledger,
            risk_head=risk_head,
            beta_risk=beta_risk,
        )
        b0 = plan[0:1]
        o_seq, ex_a, cur_snap = ad.rollout_blocks(cur_snap, b0, ledger=ledger)
        hist = (hist + o_seq[1:])[-ad.num_hist :]
        if ad.num_hist > 1 and hist_acts is not None:
            hist_acts = np.concatenate([hist_acts, ex_a], axis=0)[-(ad.num_hist - 1) :]
    return ad.compute_return(hist[-1]["state"], goal_state)


def _confirm_pool(
    ad: DinoWMAdapter,
    prov_pool: WitnessArchive,
    tau0: float,
    eps_pred: float,
    m_rep: int,
    seed: int,
    funnel,
) -> tuple[list[tuple[Any, dict[str, Any]]], ComputeLedger]:
    """Confirm ALL provisional candidates (no silent truncation at 30!) and build confirmed archive."""
    confirm_ledger = ComputeLedger()
    confirm_ledger.start_timer()
    conf_archive = WitnessArchive(per_cell_cap=1)
    confirmed_items: list[tuple[Any, dict[str, Any]]] = []
    all_prov = prov_pool.all_witnesses()
    all_prov.sort(key=lambda c: (-c.min_m, c.d0))
    for w in all_prov:
        rep = confirm_witness_robustness_and_regret(
            ad, w, tau0=tau0, eps_pred=eps_pred, m_rep=m_rep,
            n_regret_pop=6 if m_rep >= 10 else 4,
            n_regret_gens=3 if m_rep >= 10 else 2,
            rng_seed=seed, ledger=confirm_ledger,
        )
        if rep["primary_replay_pass"]:
            funnel.primary_replay_pass += 1
        if rep["fresh_replay_pass"]:
            funnel.fresh_replay_pass += 1
        if rep["shared_regret_pass"]:
            funnel.shared_regret_pass += 1
        if rep["first_block_regret_pass"]:
            funnel.first_block_regret_pass += 1
        if rep["confirmed"]:
            if conf_archive.try_insert(w, tau0=tau0):
                confirmed_items.append((w, rep))
    funnel.confirmed_unique_witnesses = conf_archive.num_unique_cells()
    confirm_ledger.stop_timer()
    return confirmed_items, confirm_ledger


def _load_or_run_calib(
    ad: DinoWMAdapter,
    env_name: str,
    calib_pairs: int,
    seed: int,
    out_dir: Path,
    report_prefix: str,
    force_calib: bool = False,
) -> dict[str, Any]:
    calib_path = out_dir / f"{report_prefix}_calibration_{env_name}.json"
    if calib_path.exists() and not force_calib:
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        print(f"[CALIB REUSE {env_name} / Set B] {calib_path} | tau0={float(calib['tau0']):.5f} | eps_pred={float(calib['eps_pred']):.5f}")
        return calib
    calib = calibrate_env_thresholds(
        ad,
        n_pairs=calib_pairs,
        split_name="B",
        rng_seed=seed,
        out_path=calib_path,
    )
    print(f"[CALIB {env_name} / Set B] tau0={float(calib['tau0']):.5f} | eps_pred={float(calib['eps_pred']):.5f} | d0_min={calib['d0_min']:.5f} | d0_med={calib['d0_median']:.5f}")
    return calib


def _get_method_runners():
    return [
        ("twin_qd_coev", run_twin_qd_coev),
        ("joint_cem", run_joint_cem),
        ("alt_br_cmaes", run_alt_br_cmaes),
        ("natural_nn_opt", run_natural_nn_opt),
    ]


def _run_single_method_stage(
    ad: DinoWMAdapter,
    env_name: str,
    m_name: str,
    anchors_b: list[dict[str, Any]],
    tau0: float,
    eps_pred: float,
    interactions_per_method: int,
    m_rep: int,
    n_p: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runner_map = dict(_get_method_runners())
    if m_name not in runner_map:
        raise ValueError(f"Unknown method_name: {m_name!r}")
    fn = runner_map[m_name]
    print(f"[SEARCH {env_name}/{m_name} / Set B] budget={interactions_per_method} atomic interactions across {len(anchors_b)} shared anchors...")
    t0 = time.perf_counter()
    if m_name == "twin_qd_coev":
        res = fn(ad, anchors=anchors_b, tau0=tau0, eps_pred=eps_pred, budget_interactions=interactions_per_method, rng_seed=seed, n_p=n_p)
    else:
        res = fn(ad, anchors=anchors_b, tau0=tau0, eps_pred=eps_pred, budget_interactions=interactions_per_method, rng_seed=seed)
    confirmed_items, confirm_ledger = _confirm_pool(ad, res["prov_pool"], tau0, eps_pred, m_rep, seed, res["funnel"])
    dt = time.perf_counter() - t0

    f_dict = res["funnel"].to_dict()
    m_rep_dict = {
        "split": "B",
        "wall_s": round(dt, 2),
        "funnel": f_dict,
        "search_ledger": res["ledger"].to_dict(),
        "confirm_ledger": confirm_ledger.to_dict(),
        "opt_archive_a_cells": res.get("opt_archive_a_cells"),
        "opt_archive_b_cells": res.get("opt_archive_b_cells"),
        "vit_milestones": res.get("vit_milestones", {}),
    }
    traces = [{**w.to_trace_dict(), "confirm": rep} for w, rep in confirmed_items]
    print(
        f"  -> inv={f_dict['invalid_physics']}/{f_dict['constructed_pairs']} "
        f"lat_ok={f_dict['latent_ok']} phys_ok={f_dict['physical_ok']} blind_ok={f_dict['blindness_ok']} "
        f"all3={f_dict['all_three_predicates_ok']} prov_cells={f_dict['provisional_unique_cells']} "
        f"r1={f_dict['primary_replay_pass']} r2={f_dict['fresh_replay_pass']} rf={f_dict['first_block_regret_pass']} "
        f"confirmed={f_dict['confirmed_unique_witnesses']} | vit={res['ledger'].cache_adjusted_vit_encodes} | wall={dt:.1f}s"
    )
    return m_rep_dict, traces


def _run_stage2_set_a(
    ad: DinoWMAdapter,
    env_name: str,
    tau0: float,
    eps_pred: float,
    setb_eps: int,
    m_rep: int,
    n_anchors: int,
    set_a_budget: int,
    n_p: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    print(f"[STAGE-2 TRAIN {env_name} / Set A] mining witnesses strictly on Set A (budget={set_a_budget}) for R_twin...")
    risk_ledger = ComputeLedger()
    risk_ledger.start_timer()
    anchors_a = build_shared_anchor_pool(ad, split_name="A", n_anchors=max(4, n_anchors), rng_seed=seed + 91, ledger=risk_ledger)
    res_a = run_twin_qd_coev(ad, anchors=anchors_a, tau0=tau0, eps_pred=eps_pred, budget_interactions=set_a_budget, rng_seed=seed + 91, n_p=n_p)
    confirmed_a, conf_a_led = _confirm_pool(ad, res_a["prov_pool"], tau0, eps_pred, m_rep, seed + 91, res_a["funnel"])
    risk_ledger.merge(res_a["ledger"])
    risk_ledger.merge(conf_a_led)

    X_r, y_r = build_risk_dataset_from_confirmed(ad, confirmed_a, ledger=risk_ledger)
    risk_model = TwinRiskEnsemble(n_models=3, hidden=64, device=device)
    fit_stats = risk_model.fit(X_r, y_r, n_independent_witnesses=len(confirmed_a), min_witnesses=3, epochs=40, seed=seed)

    X_rand, y_rand, n_rand_tuples = _collect_random_mined_exact(ad, n_rows_target=int(X_r.shape[0]), rng_seed=seed, ledger=risk_ledger)
    rand_model = TwinRiskEnsemble(n_models=3, hidden=64, device=device)
    rand_fit_stats = rand_model.fit(X_rand, y_rand, n_independent_witnesses=n_rand_tuples, min_witnesses=3, epochs=40, seed=seed + 11)
    risk_ledger.stop_timer()

    eval_ledger = ComputeLedger()
    eval_ledger.start_timer()
    eval_seeds = sample_split_seeds("B", setb_eps, rng_seed=seed + 777)
    j_nom, j_risk, j_rand = [], [], []
    for sd in eval_seeds:
        anc_snap, g_s = ad.sample_interaction_anchor("B", seed=sd, ledger=eval_ledger)
        gk = ad._current_goal_key
        g_obs = ad.render_goal_obs(g_s, anc_snap, ledger=eval_ledger)
        zg = ad.encode_obs_batch([[g_obs]], ledger=eval_ledger, goal_keys=[gk])
        ad.clear_cache()
        jn = _run_closed_loop_episode(ad, anc_snap, g_s, gk, zg, sd, eval_ledger, risk_head=None, beta_risk=0.0)
        ad.clear_cache()
        jr = _run_closed_loop_episode(ad, anc_snap, g_s, gk, zg, sd, eval_ledger, risk_head=risk_model, beta_risk=0.10)
        ad.clear_cache()
        jrm = _run_closed_loop_episode(ad, anc_snap, g_s, gk, zg, sd, eval_ledger, risk_head=rand_model, beta_risk=0.10)
        j_nom.append(float(jn))
        j_risk.append(float(jr))
        j_rand.append(float(jrm))
    eval_ledger.stop_timer()

    d_r_nom = [a - b for a, b in zip(j_risk, j_nom)]
    d_r_rand = [a - b for a, b in zip(j_risk, j_rand)]
    return {
        "n_episodes": int(setb_eps),
        "r_twin_fit": fit_stats,
        "random_mined_fit": rand_fit_stats,
        "nominal_j_mean": round(float(np.mean(j_nom)), 5),
        "r_twin_j_mean": round(float(np.mean(j_risk)), 5),
        "random_mined_j_mean": round(float(np.mean(j_rand)), 5),
        "delta_r_twin_vs_nom": round(float(np.mean(d_r_nom)), 5),
        "delta_r_twin_vs_nom_ci95": _paired_bootstrap_ci(d_r_nom),
        "delta_r_twin_vs_rand": round(float(np.mean(d_r_rand)), 5),
        "delta_r_twin_vs_rand_ci95": _paired_bootstrap_ci(d_r_rand),
        "risk_build_ledger": risk_ledger.to_dict(),
        "eval_ledger": eval_ledger.to_dict(),
        "per_episode": {"nominal": j_nom, "r_twin": j_risk, "random_mined": j_rand},
    }


def _write_final_report(
    envs: list[str],
    env_results: dict[str, Any],
    out_dir: Path,
    report_prefix: str,
    interactions_per_method: int,
    n_anchors: int,
    n_p: int,
    set_a_budget: int,
    wall_clock_total_s: float,
) -> None:
    tot_coev = sum(env_results[e]["methods"]["twin_qd_coev"]["funnel"]["confirmed_unique_witnesses"] for e in envs)
    tot_alt = sum(env_results[e]["methods"]["alt_br_cmaes"]["funnel"]["confirmed_unique_witnesses"] for e in envs)
    tot_nn = sum(env_results[e]["methods"]["natural_nn_opt"]["funnel"]["confirmed_unique_witnesses"] for e in envs)
    best_non = max(tot_alt, tot_nn)
    ratio = (float(tot_coev) / float(best_non)) if best_non > 0 else (float("inf") if tot_coev > 0 else 0.0)

    report = {
        "version": "v3_feasible_cma_mae",
        "split_policy": "Discovery gates on Set B (shared anchors); R_twin mined on Set A; Set C strictly LOCKED",
        "wall_clock_total_s": round(float(wall_clock_total_s), 2),
        "interactions_per_method_per_env": int(interactions_per_method),
        "n_p": int(n_p),
        "set_a_budget": int(set_a_budget),
        "envs": env_results,
        "kill_thresholds": {
            "gate1_witness_existence_pass": bool(tot_coev >= 20),
            "gate1_total_confirmed_coev": int(tot_coev),
            "gate2_coev_2x_pass": bool(tot_coev > 0 and tot_coev >= 2 * best_non),
            "gate2_ratio_vs_best_non_coev": None if not np.isfinite(ratio) else round(ratio, 3),
            "gate2_ratio_infinite": bool(not np.isfinite(ratio)),
        },
    }
    json_path = out_dir / f"{report_prefix}_report.json"
    _save_json(json_path, report)

    ratio_str = "inf" if not np.isfinite(ratio) else f"{ratio:.2f}x"
    md_lines = [
        f"# Twin-QD v3 Pilot Report (`{report_prefix}`)",
        "",
        f"- **Split Policy:** {report['split_policy']}",
        f"- **Total Wall-Clock:** `{report['wall_clock_total_s']}s`",
        f"- **Budget / Method / Env:** `{interactions_per_method}` atomic across `{n_anchors}` shared anchors (`n_p={n_p}`, `set_a_budget={set_a_budget}`)",
        "",
        "## Kill Threshold Summary",
        f"- **Gate 1 (Existence >= 20):** `{tot_coev}` confirmed -> `{'PASS' if report['kill_thresholds']['gate1_witness_existence_pass'] else 'FAIL'}`",
        f"- **Gate 2 (Coev >= 2.0x Alt-BR / Nat-NN):** `{ratio_str}` (`alt_br={tot_alt}`, `nat_nn={tot_nn}`) -> `{'PASS' if report['kill_thresholds']['gate2_coev_2x_pass'] else 'FAIL'}`",
        "",
        "## Diagnostic Funnel & Matched Compute",
        "| Env | Method | inv/pairs | lat_ok | phys_ok | blind_ok | all3 | prov_cells | r1 | r2 | R_first | confirmed | ViT | Prim | Wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in envs:
        for m, md in env_results[e]["methods"].items():
            f = md["funnel"]
            l = md["search_ledger"]
            md_lines.append(
                f"| `{e}` | `{m}` | {f['invalid_physics']}/{f['constructed_pairs']} | {f['latent_ok']} | {f['physical_ok']} | {f['blindness_ok']} | {f['all_three_predicates_ok']} | "
                f"{f['provisional_unique_cells']} | {f['primary_replay_pass']} | {f['fresh_replay_pass']} | {f['first_block_regret_pass']} | {f['confirmed_unique_witnesses']} | {l['cache_adjusted_vit_encodes']} | {l['primitive_transitions']} | {md['wall_s']} |"
            )
    md_lines += ["", "## Closed-Loop Stage-2 Set B Evaluation", "| Env | Trained? | Nominal J | R_twin J | Rand-Mined J | Δ(R_twin - Nom) [CI95] |", "|---|---|---:|---:|---:|---|"]
    for e in envs:
        s2 = env_results[e]["stage2_closed_loop_setb"]
        md_lines.append(
            f"| `{e}` | `{s2['r_twin_fit']['trained']}` | {s2['nominal_j_mean']:.4f} | {s2['r_twin_j_mean']:.4f} | "
            f"{s2['random_mined_j_mean']:.4f} | {s2['delta_r_twin_vs_nom']:+.4f} {s2['delta_r_twin_vs_nom_ci95']} |"
        )
    md_path = out_dir / f"{report_prefix}_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[PILOT DONE] Saved {json_path} and {md_path}")
    print("\n".join(md_lines))


def _run_env_pilot(
    env_name: str,
    interactions_per_method: int,
    calib_pairs: int,
    setb_eps: int,
    m_rep: int,
    n_anchors: int,
    set_a_budget: int,
    n_p: int,
    seed: int,
    out_dir: Path,
    report_prefix: str,
    device: str = "cuda:0",
    force_calib: bool = False,
) -> dict[str, Any]:
    # Hard split guards: Set C strictly LOCKED!
    guard_set_c("A", allow_set_c=False)
    guard_set_c("B", allow_set_c=False)
    ckpt_path = out_dir / f"{report_prefix}_checkpoint_{env_name}.json"
    print(f"\n========== TWIN-QD PILOT v3: {env_name.upper()} (budget={interactions_per_method}/method, anchors={n_anchors}, n_p={n_p}, set_a_budget={set_a_budget}, C LOCKED) ==========")
    ad = DinoWMAdapter(env_name=env_name, device=device)
    calib = _load_or_run_calib(ad, env_name, calib_pairs, seed, out_dir, report_prefix, force_calib=force_calib)
    tau0 = float(calib["tau0"])
    eps_pred = float(calib["eps_pred"])

    anchor_ledger_b = ComputeLedger()
    anchor_ledger_b.start_timer()
    anchors_b = build_shared_anchor_pool(ad, split_name="B", n_anchors=n_anchors, rng_seed=seed + 17, ledger=anchor_ledger_b)
    anchor_ledger_b.stop_timer()

    method_reports: dict[str, Any] = {}
    saved_traces: dict[str, list[dict[str, Any]]] = {}
    for m_name, _ in _get_method_runners():
        m_rep_dict, traces = _run_single_method_stage(
            ad, env_name, m_name, anchors_b, tau0, eps_pred, interactions_per_method, m_rep, n_p, seed
        )
        method_reports[m_name] = m_rep_dict
        saved_traces[m_name] = traces
        _save_json(ckpt_path, {"env_name": env_name, "calibration": calib, "methods": method_reports})

    stage2_rep = _run_stage2_set_a(
        ad, env_name, tau0, eps_pred, setb_eps, m_rep, n_anchors, set_a_budget, n_p, seed, device
    )
    _save_json(out_dir / f"{report_prefix}_witness_traces_{env_name}.json", saved_traces)
    env_rep = {
        "env_name": env_name,
        "calibration": calib,
        "anchor_pool_b_ledger": anchor_ledger_b.to_dict(),
        "methods": method_reports,
        "stage2_closed_loop_setb": stage2_rep,
    }
    _save_json(ckpt_path, env_rep)
    return env_rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=["wall", "pusht"])
    ap.add_argument("--stage", choices=["all", "calib", "method", "set_a", "finalize"], default="all")
    ap.add_argument("--method-name", choices=["twin_qd_coev", "joint_cem", "alt_br_cmaes", "natural_nn_opt"], default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--force-calib", action="store_true")
    ap.add_argument("--interactions-per-method", type=int, default=2500)
    ap.add_argument("--calib-pairs", type=int, default=1000)
    ap.add_argument("--setb-eps", type=int, default=50)
    ap.add_argument("--m-rep", type=int, default=20)
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--set-a-budget", type=int, default=2000)
    ap.add_argument("--n-p", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output" / "twin_qd")
    ap.add_argument("--report-prefix", type=str, default="pilot_v3")
    args = ap.parse_args()

    guard_set_c("A", allow_set_c=False)
    guard_set_c("B", allow_set_c=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    if args.stage == "calib":
        for env_name in args.envs:
            ad = DinoWMAdapter(env_name=env_name, device=args.device)
            _load_or_run_calib(ad, env_name, args.calib_pairs, args.seed, args.out_dir, args.report_prefix, force_calib=args.force_calib)
        return

    if args.stage == "method":
        if not args.method_name:
            raise ValueError("--method-name is required when --stage=method")
        for env_name in args.envs:
            ad = DinoWMAdapter(env_name=env_name, device=args.device)
            calib_path = args.out_dir / f"{args.report_prefix}_calibration_{env_name}.json"
            if not calib_path.exists():
                raise FileNotFoundError(f"Missing calibration file {calib_path}. Run --stage calib first.")
            calib = json.loads(calib_path.read_text(encoding="utf-8"))
            anchor_ledger_b = ComputeLedger()
            anchor_ledger_b.start_timer()
            anchors_b = build_shared_anchor_pool(ad, split_name="B", n_anchors=args.n_anchors, rng_seed=args.seed + 17, ledger=anchor_ledger_b)
            anchor_ledger_b.stop_timer()
            m_rep_dict, traces = _run_single_method_stage(
                ad, env_name, args.method_name, anchors_b, float(calib["tau0"]), float(calib["eps_pred"]),
                args.interactions_per_method, args.m_rep, args.n_p, args.seed,
            )
            out_m = args.out_dir / f"{args.report_prefix}_method_{env_name}_{args.method_name}.json"
            _save_json(out_m, {
                "env_name": env_name,
                "method_name": args.method_name,
                "method_report": m_rep_dict,
                "traces": traces,
                "anchor_pool_b_ledger": anchor_ledger_b.to_dict(),
            })
            print(f"[STAGE method DONE] Saved {out_m}")
        return

    if args.stage == "set_a":
        for env_name in args.envs:
            ad = DinoWMAdapter(env_name=env_name, device=args.device)
            calib_path = args.out_dir / f"{args.report_prefix}_calibration_{env_name}.json"
            if not calib_path.exists():
                raise FileNotFoundError(f"Missing calibration file {calib_path}. Run --stage calib first.")
            calib = json.loads(calib_path.read_text(encoding="utf-8"))
            stage2_rep = _run_stage2_set_a(
                ad, env_name, float(calib["tau0"]), float(calib["eps_pred"]),
                args.setb_eps, args.m_rep, args.n_anchors, args.set_a_budget, args.n_p, args.seed, args.device,
            )
            out_s2 = args.out_dir / f"{args.report_prefix}_stage2_{env_name}.json"
            _save_json(out_s2, {"env_name": env_name, "stage2_closed_loop_setb": stage2_rep})
            print(f"[STAGE set_a DONE] Saved {out_s2}")
        return

    if args.stage == "finalize":
        env_results = {}
        wall_sum = 0.0
        for env_name in args.envs:
            calib = json.loads((args.out_dir / f"{args.report_prefix}_calibration_{env_name}.json").read_text(encoding="utf-8"))
            method_reports: dict[str, Any] = {}
            saved_traces: dict[str, list[dict[str, Any]]] = {}
            anchor_ledger_b = None
            for m_name, _ in _get_method_runners():
                mp = args.out_dir / f"{args.report_prefix}_method_{env_name}_{m_name}.json"
                if not mp.exists():
                    raise FileNotFoundError(f"Missing method output {mp}")
                md = json.loads(mp.read_text(encoding="utf-8"))
                method_reports[m_name] = md["method_report"]
                saved_traces[m_name] = md["traces"]
                wall_sum += float(md["method_report"].get("wall_s", 0.0))
                if anchor_ledger_b is None:
                    anchor_ledger_b = md["anchor_pool_b_ledger"]
            s2_data = json.loads((args.out_dir / f"{args.report_prefix}_stage2_{env_name}.json").read_text(encoding="utf-8"))
            s2_rep = s2_data["stage2_closed_loop_setb"]
            wall_sum = max(
                wall_sum,
                float(s2_rep["risk_build_ledger"].get("wall_clock_sec", 0.0))
                + float(s2_rep["eval_ledger"].get("wall_clock_sec", 0.0)),
            )
            _save_json(args.out_dir / f"{args.report_prefix}_witness_traces_{env_name}.json", saved_traces)
            env_results[env_name] = {
                "env_name": env_name,
                "calibration": calib,
                "anchor_pool_b_ledger": anchor_ledger_b,
                "methods": method_reports,
                "stage2_closed_loop_setb": s2_rep,
            }
            _save_json(args.out_dir / f"{args.report_prefix}_checkpoint_{env_name}.json", env_results[env_name])
        _write_final_report(
            envs=args.envs,
            env_results=env_results,
            out_dir=args.out_dir,
            report_prefix=args.report_prefix,
            interactions_per_method=args.interactions_per_method,
            n_anchors=args.n_anchors,
            n_p=args.n_p,
            set_a_budget=args.set_a_budget,
            wall_clock_total_s=wall_sum,
        )
        return

    env_results = {}
    for env_name in args.envs:
        env_results[env_name] = _run_env_pilot(
            env_name=env_name,
            interactions_per_method=args.interactions_per_method,
            calib_pairs=args.calib_pairs,
            setb_eps=args.setb_eps,
            m_rep=args.m_rep,
            n_anchors=args.n_anchors,
            set_a_budget=args.set_a_budget,
            n_p=args.n_p,
            seed=args.seed,
            out_dir=args.out_dir,
            report_prefix=args.report_prefix,
            device=args.device,
            force_calib=args.force_calib,
        )
    _write_final_report(
        envs=args.envs,
        env_results=env_results,
        out_dir=args.out_dir,
        report_prefix=args.report_prefix,
        interactions_per_method=args.interactions_per_method,
        n_anchors=args.n_anchors,
        n_p=args.n_p,
        set_a_budget=args.set_a_budget,
        wall_clock_total_s=time.perf_counter() - t_all,
    )


if __name__ == "__main__":
    main()
