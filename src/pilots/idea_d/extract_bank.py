"""Stage-1 GPU bank extractor for MO-EvoTeam (M=24/48 + OSE-Tuned + ReMDM + EB-Sampler + Confirmatory/INT8)."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from pilots.common.cache import EvalCache, make_cache_key
from pilots.common.repro import collect_env_info, dtype_name, set_all_seeds

from .dllm_backend import MaskedDiffusionBackend, MockDiffusionBackend
from .evo_team import build_extended_policy_bank, build_factorial_policy_bank
from .tasks import (
    extract_canonical_answer,
    load_domain_tasks,
    verify_task_output,
)


def _model_tag(model_id: str) -> str:
    low = model_id.lower()
    if "llada" in low:
        return "llada"
    if "dream" in low:
        return "dream"
    return re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "model"


def _default_len_steps(domain: str) -> tuple[int, int]:
    if domain == "gsm8k":
        return 128, 32
    return 64, 20


def _policy_cache_key(
    backend: Any,
    domain: str,
    task_id: str,
    gen_len: int,
    gen_steps: int,
    policy_name: str,
    score_mode: str,
    order_temp: float,
    policy_seed: int,
) -> str:
    return make_cache_key({
        "idea": "d2_paper",
        "op": "bank_gen",
        "model": getattr(backend, "model_id", "unknown"),
        "dtype": getattr(backend, "dtype_label", "unknown"),
        "domain": domain,
        "task_id": task_id,
        "gen_len": int(gen_len),
        "gen_steps": int(gen_steps),
        "policy_name": policy_name,
        "score_mode": score_mode,
        "order_temp": round(float(order_temp), 6),
        "policy_seed": int(policy_seed),
    })


def _extra_cache_key(
    backend: Any,
    domain: str,
    task_id: str,
    gen_len: int,
    gen_steps: int,
    method: str,
    param_tag: str,
    seed: int,
) -> str:
    return make_cache_key({
        "idea": "d2_paper_v3",
        "op": f"extra_{method}",
        "model": getattr(backend, "model_id", "unknown"),
        "dtype": getattr(backend, "dtype_label", "unknown"),
        "domain": domain,
        "task_id": task_id,
        "gen_len": int(gen_len),
        "gen_steps": int(gen_steps),
        "param_tag": param_tag,
        "seed": int(seed),
    })


def _mean_conf(rec: dict[str, Any]) -> float:
    confs = rec.get("per_token_conf") or []
    return float(np.mean(confs)) if confs else 0.0


def _build_extra_specs(n_extra_draws: int = 4) -> dict[str, list[dict[str, Any]]]:
    """Matched-budget dLLM test-time baselines: OSE temperature sweep + ReMDM + EB-Sampler."""
    specs: dict[str, list[dict[str, Any]]] = {}
    for temp, tag in ((0.10, "ose_t10"), (0.20, "ose_t20"), (0.50, "ose_t50")):
        specs[tag] = [
            {
                "kind": "ose",
                "param_tag": f"t{int(round(temp * 100)):02d}",
                "order_temp": temp,
                "seed": 9100 + int(round(temp * 100)) * 10 + d,
            }
            for d in range(n_extra_draws)
        ]
    specs["remdm_k4"] = [
        {
            "kind": "remdm",
            "param_tag": "rm15_t10",
            "remask_frac": 0.15,
            "order_temp": 0.10,
            "seed": 9500 + d,
        }
        for d in range(n_extra_draws)
    ]
    specs["eb_sampler_k4"] = [
        {
            "kind": "eb_sampler",
            "param_tag": "g15_t10",
            "gamma": 1.5,
            "order_temp": 0.10,
            "seed": 9600 + d,
        }
        for d in range(n_extra_draws)
    ]
    return specs


def _bank_output_name(m_tag: str, domain: str, bank_mode: str, split_tag: str, load_in_8bit: bool) -> str:
    if load_in_8bit:
        return f"bank_{m_tag}_{domain}_int8.json"
    if split_tag == "confirmatory":
        return f"bank_{m_tag}_{domain}_conf.json"
    if bank_mode == "extended48":
        return f"bank_{m_tag}_{domain}_m48.json"
    return f"bank_{m_tag}_{domain}.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract M=24/48 factorial policy bank + OSE/ReMDM/EB baselines")
    ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--domain", choices=["sudoku_hard", "countdown3", "gsm8k"], required=True)
    ap.add_argument("--n-tasks", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-tag", choices=["dev", "confirmatory"], default="dev")
    ap.add_argument("--bank-mode", choices=["factorial24", "extended48"], default="factorial24")
    ap.add_argument("--policy-subset", default="", help="Optional comma-separated policy indices to extract")
    ap.add_argument("--extra-baselines", action="store_true", help="Also extract ose_t10/t20/t50, remdm_k4, eb_sampler_k4")
    ap.add_argument("--extra-draws", type=int, default=4)
    ap.add_argument("--gen-len", type=int, default=0)
    ap.add_argument("--gen-steps", type=int, default=0)
    ap.add_argument("--ose-draws", type=int, default=12)
    ap.add_argument("--ose-temp", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--r2-cal-only", action="store_true")
    ap.add_argument("--cache-path", default="")
    ap.add_argument("--out-dir", default="output/paper_d2/banks")
    args = ap.parse_args(argv)

    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Cannot pass both --load-in-4bit and --load-in-8bit")

    t0 = time.perf_counter()
    set_all_seeds(args.seed)
    def_len, def_steps = _default_len_steps(args.domain)
    gen_len = args.gen_len if args.gen_len > 0 else def_len
    gen_steps = args.gen_steps if args.gen_steps > 0 else def_steps
    m_tag = "mock" if args.mock else _model_tag(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_cache = str(out_dir.parent / f"cache_paper_d2_{m_tag}_{args.domain}.sqlite")
    if args.load_in_8bit:
        default_cache = str(out_dir.parent / f"cache_paper_d2_{m_tag}_{args.domain}_int8.sqlite")
    elif args.split_tag == "confirmatory":
        default_cache = str(out_dir.parent / f"cache_paper_d2_{m_tag}_{args.domain}_conf.sqlite")
    cache_path = args.cache_path or default_cache

    backend: Any = MockDiffusionBackend(seed=args.seed) if args.mock else MaskedDiffusionBackend(
        model_id=args.model, dtype=args.dtype, load_in_4bit=args.load_in_4bit, load_in_8bit=args.load_in_8bit,
    )
    dtype_label = getattr(backend, "dtype_label", dtype_name(args.dtype))

    if args.r2_cal_only:
        tasks = load_domain_tasks(args.domain, n_tasks=4, split_tag=args.split_tag, seed=args.seed)
        nan_count = 0
        def_ok = 0
        def_ext = 0
        pert_ok = 0
        pert_ext = 0
        previews: list[dict[str, Any]] = []
        latencies: list[float] = []
        for idx, task in enumerate(tasks):
            pair = backend.generate_batch_same_prompt(
                task.prompt, gen_len=gen_len, steps=gen_steps,
                order_temps=[0.0, float(args.ose_temp)],
                seeds=[2000, 9000 + idx],
                order_biases=[None, None],
                score_modes=["confidence", "confidence"],
                batch_size=min(2, max(1, args.batch_size)),
            )
            for r in pair:
                nan_count += int(bool(r.get("has_nan")))
                latencies.append(float(r.get("latency_ms", 0.0)))
            a0 = extract_canonical_answer(task, pair[0]["text"])
            a1 = extract_canonical_answer(task, pair[1]["text"])
            ok0 = bool(verify_task_output(task, pair[0]["text"]))
            ok1 = bool(verify_task_output(task, pair[1]["text"]))
            def_ok += int(ok0)
            def_ext += int(a0 != "__INVALID__")
            pert_ok += int(ok1)
            pert_ext += int(a1 != "__INVALID__")
            previews.append({
                "task_id": task.task_id,
                "gold": task.answer_meta.get("gold") or task.answer_meta.get("target"),
                "default_ok": ok0,
                "default_ans": a0,
                "default_tail": pair[0]["text"][-160:],
                "pert_ok": ok1,
                "pert_ans": a1,
                "pert_tail": pair[1]["text"][-160:],
            })
        payload = {
            "model": getattr(backend, "model_id", args.model),
            "model_tag": m_tag,
            "dtype": dtype_label,
            "domain": args.domain,
            "split_tag": args.split_tag,
            "gen_len": gen_len,
            "gen_steps": gen_steps,
            "ose_temp": args.ose_temp,
            "n_tasks": len(tasks),
            "nan_count": nan_count,
            "default_acc": round(def_ok / max(1, len(tasks)), 4),
            "default_extract_rate": round(def_ext / max(1, len(tasks)), 4),
            "pert_acc": round(pert_ok / max(1, len(tasks)), 4),
            "pert_extract_rate": round(pert_ext / max(1, len(tasks)), 4),
            "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
            "peak_vram_gib": round(backend.peak_vram_gib(), 3),
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
            "hardware": collect_env_info(),
            "previews": previews,
        }
        out_path = out_dir / f"r2_cal_{args.domain}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
        return 0 if nan_count == 0 else 1

    tasks = load_domain_tasks(args.domain, n_tasks=args.n_tasks, split_tag=args.split_tag, seed=args.seed)
    all_policies = build_extended_policy_bank(gen_len=gen_len) if args.bank_mode == "extended48" else build_factorial_policy_bank(gen_len=gen_len)
    if args.policy_subset.strip():
        keep = [int(x.strip()) for x in args.policy_subset.split(",") if x.strip()]
        policies = [all_policies[j] for j in keep]
    else:
        policies = all_policies

    n_pol = len(policies)
    n_ose = int(args.ose_draws)
    ose_specs = [
        {
            "policy_name": f"ose_iid_{d:02d}",
            "score_mode": "confidence",
            "order_temp": float(args.ose_temp),
            "order_bias": None,
            "policy_seed": int(9000 + d),
        }
        for d in range(n_ose)
    ]
    all_specs = policies + ose_specs
    n_total_cols = len(all_specs)

    corr_mat = np.zeros((len(tasks), n_pol), dtype=np.int32)
    ans_mat: list[list[str]] = []
    conf_mat = np.zeros((len(tasks), n_pol), dtype=np.float32)

    ose_corr_mat = np.zeros((len(tasks), n_ose), dtype=np.int32)
    ose_ans_mat: list[list[str]] = []
    ose_conf_mat = np.zeros((len(tasks), n_ose), dtype=np.float32)

    extra_specs = _build_extra_specs(n_extra_draws=int(args.extra_draws)) if args.extra_baselines else {}
    extra_store: dict[str, dict[str, Any]] = {
        ename: {
            "corr_mat": np.zeros((len(tasks), len(especs)), dtype=np.int32),
            "ans_mat": [],
            "conf_mat": np.zeros((len(tasks), len(especs)), dtype=np.float32),
            "nfe_list": [],
        }
        for ename, especs in extra_specs.items()
    }

    nan_count = 0
    cache_hits_total = 0
    live_calls_total = 0

    with EvalCache(cache_path) as cache:
        for i, task in enumerate(tasks):
            keys = [
                _policy_cache_key(
                    backend, args.domain, task.task_id, gen_len, gen_steps,
                    sp["policy_name"], sp["score_mode"], sp["order_temp"], sp["policy_seed"],
                )
                for sp in all_specs
            ]
            recs: list[dict[str, Any] | None] = [cache.get(k) for k in keys]
            miss_idx = [j for j, val in enumerate(recs) if val is None]
            cache_hits_total += (n_total_cols - len(miss_idx))

            if miss_idx:
                outs = backend.generate_batch_same_prompt(
                    task.prompt,
                    gen_len=gen_len,
                    steps=gen_steps,
                    order_temps=[all_specs[j]["order_temp"] for j in miss_idx],
                    seeds=[all_specs[j]["policy_seed"] for j in miss_idx],
                    order_biases=[all_specs[j]["order_bias"] for j in miss_idx],
                    score_modes=[all_specs[j]["score_mode"] for j in miss_idx],
                    batch_size=args.batch_size,
                )
                for j, rec in zip(miss_idx, outs):
                    recs[j] = rec
                    cache.put(keys[j], rec, latency_ms=float(rec.get("latency_ms", 0.0)))
                live_calls_total += len(miss_idx)

            row_ans: list[str] = []
            for j in range(n_pol):
                r = recs[j]
                assert r is not None
                nan_count += int(bool(r.get("has_nan")))
                corr_mat[i, j] = int(verify_task_output(task, r["text"]))
                row_ans.append(extract_canonical_answer(task, r["text"]))
                conf_mat[i, j] = _mean_conf(r)
            ans_mat.append(row_ans)

            row_ose_ans: list[str] = []
            for d in range(n_ose):
                r = recs[n_pol + d]
                assert r is not None
                nan_count += int(bool(r.get("has_nan")))
                ose_corr_mat[i, d] = int(verify_task_output(task, r["text"]))
                row_ose_ans.append(extract_canonical_answer(task, r["text"]))
                ose_conf_mat[i, d] = _mean_conf(r)
            ose_ans_mat.append(row_ose_ans)

            # Extract/resume extra matched-NFE dLLM baselines (OSE temp sweep, ReMDM, EB-Sampler).
            for ename, especs in extra_specs.items():
                ekeys = [
                    _extra_cache_key(
                        backend, args.domain, task.task_id, gen_len, gen_steps,
                        esp["kind"], esp["param_tag"], esp["seed"],
                    )
                    for esp in especs
                ]
                erecs: list[dict[str, Any] | None] = [cache.get(k) for k in ekeys]
                emiss = [j for j, val in enumerate(erecs) if val is None]
                cache_hits_total += (len(especs) - len(emiss))
                if emiss:
                    kind = especs[0]["kind"]
                    if kind == "ose":
                        eouts = backend.generate_batch_same_prompt(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            order_temps=[especs[j]["order_temp"] for j in emiss],
                            seeds=[especs[j]["seed"] for j in emiss],
                            order_biases=[None] * len(emiss),
                            score_modes=["confidence"] * len(emiss),
                            batch_size=args.batch_size,
                        )
                    elif kind == "remdm":
                        eouts = backend.generate_remdm_batch(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            seeds=[especs[j]["seed"] for j in emiss],
                            remask_frac=float(especs[0]["remask_frac"]),
                            order_temp=float(especs[0]["order_temp"]),
                            batch_size=args.batch_size,
                        )
                    elif kind == "eb_sampler":
                        eouts = backend.generate_eb_sampler_batch(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            seeds=[especs[j]["seed"] for j in emiss],
                            gamma=float(especs[0]["gamma"]),
                            order_temp=float(especs[0]["order_temp"]),
                            batch_size=args.batch_size,
                        )
                    else:
                        raise ValueError(f"Unknown extra kind: {kind!r}")
                    for j, rec in zip(emiss, eouts):
                        erecs[j] = rec
                        cache.put(ekeys[j], rec, latency_ms=float(rec.get("latency_ms", 0.0)))
                    live_calls_total += len(emiss)

                erow_ans: list[str] = []
                est = extra_store[ename]
                for j, r in enumerate(erecs):
                    assert r is not None
                    nan_count += int(bool(r.get("has_nan")))
                    est["corr_mat"][i, j] = int(verify_task_output(task, r["text"]))
                    erow_ans.append(extract_canonical_answer(task, r["text"]))
                    est["conf_mat"][i, j] = _mean_conf(r)
                    est["nfe_list"].append(int(r.get("nfe", gen_steps)))
                est["ans_mat"].append(erow_ans)

            if (i + 1) % 5 == 0:
                try:
                    cache._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except Exception:
                    pass

            if (i + 1) % 5 == 0 or (i + 1) == len(tasks):
                elapsed = time.perf_counter() - t0
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(tasks) - (i + 1)) / max(rate, 1e-6)
                print(
                    f"[EXTRACT {m_tag}/{args.domain}/{args.split_tag}/{args.bank_mode}/{dtype_label}] {i + 1}/{len(tasks)} "
                    f"pol_mean={float(corr_mat[:i+1].mean()):.3f} "
                    f"ose_mean={float(ose_corr_mat[:i+1].mean()):.3f} "
                    f"oracle={float(np.mean(np.any(corr_mat[:i+1]>0, axis=1))):.3f} "
                    f"nan={nan_count} hits={cache_hits_total} live={live_calls_total} "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                    flush=True,
                )

    pol_meta = [{k: v for k, v in p.items() if k != "order_bias"} for p in policies]
    extra_payload = {
        ename: {
            "corr_mat": est["corr_mat"].tolist(),
            "ans_mat": est["ans_mat"],
            "conf_mat": np.round(est["conf_mat"], 6).tolist(),
            "mean_nfe": round(float(np.mean(est["nfe_list"])) if est["nfe_list"] else float(gen_steps), 3),
            "max_nfe": int(max(est["nfe_list"])) if est["nfe_list"] else int(gen_steps),
        }
        for ename, est in extra_store.items()
    }
    bank_payload = {
        "model": getattr(backend, "model_id", args.model),
        "model_tag": m_tag,
        "dtype": dtype_label,
        "domain": args.domain,
        "split_tag": args.split_tag,
        "bank_mode": args.bank_mode,
        "gen_len": gen_len,
        "gen_steps": gen_steps,
        "ose_draws": n_ose,
        "ose_temp": float(args.ose_temp),
        "n_tasks": len(tasks),
        "task_ids": [t.task_id for t in tasks],
        "policies": pol_meta,
        "corr_mat": corr_mat.tolist(),
        "ans_mat": ans_mat,
        "conf_mat": np.round(conf_mat, 6).tolist(),
        "ose_corr_mat": ose_corr_mat.tolist(),
        "ose_ans_mat": ose_ans_mat,
        "ose_conf_mat": np.round(ose_conf_mat, 6).tolist(),
        "extra_baselines": extra_payload,
        "nan_count": nan_count,
        "cache_hits": cache_hits_total,
        "live_calls": live_calls_total,
        "peak_vram_gib": round(backend.peak_vram_gib(), 3),
        "wall_clock_seconds": round(time.perf_counter() - t0, 3),
        "hardware": collect_env_info(),
    }
    bank_name = _bank_output_name(m_tag, args.domain, args.bank_mode, args.split_tag, args.load_in_8bit)
    bank_path = out_dir / bank_name
    bank_path.write_text(json.dumps(bank_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"WROTE {bank_path} | pol_mean={float(corr_mat.mean()):.4f} "
        f"ose_mean={float(ose_corr_mat.mean()):.4f} "
        f"oracle={float(np.mean(np.any(corr_mat>0, axis=1))):.4f} "
        f"nan={nan_count} hits={cache_hits_total} live={live_calls_total} "
        f"wall_s={bank_payload['wall_clock_seconds']:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
