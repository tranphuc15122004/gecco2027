"""Branch D1: MaskCross-dLLM (Native Partial-Remasking Crossover & Dual-Parent Inheritance)."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Sequence

import numpy as np

from pilots.common.cache import EvalCache, make_cache_key

from .tasks import TaskInstance, verify_task_output


# Source map codes: 0 = consensus (both parents), 1 = parent A unique, 2 = parent B unique, 3 = masked (repair)
SRC_CONSENSUS = 0
SRC_PARENT_A = 1
SRC_PARENT_B = 2
SRC_MASKED = 3


def align_and_crossover(
    pa_ids: Sequence[int],
    pb_ids: Sequence[int],
    conf_a: Sequence[float],
    conf_b: Sequence[float],
    mask_token_id: int,
    mode: str = "positional",
    strategy: str = "confidence_hybrid",
    keep_nonconsensus_frac: float = 0.35,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[bool], list[int]]:
    """Build masked child canvas from two parents preserving building blocks."""
    L = len(pa_ids)
    canvas = [int(mask_token_id)] * L
    mask_bool = [True] * L
    source_map = [SRC_MASKED] * L

    if mode == "lcs":
        sm = SequenceMatcher(None, list(pa_ids), list(pb_ids), autojunk=False)
        consensus_idx = set()
        for block in sm.get_matching_blocks():
            for off in range(block.size):
                ia = block.a + off
                if 0 <= ia < L:
                    consensus_idx.add(ia)
    else:
        consensus_idx = {i for i in range(min(L, len(pb_ids))) if int(pa_ids[i]) == int(pb_ids[i])}

    disagree = [i for i in range(L) if i not in consensus_idx]
    for i in consensus_idx:
        canvas[i] = int(pa_ids[i])
        mask_bool[i] = False
        source_map[i] = SRC_CONSENSUS

    if strategy == "confidence_hybrid" and disagree and keep_nonconsensus_frac > 0.0:
        n_keep = int(round(len(disagree) * keep_nonconsensus_frac))
        if n_keep > 0:
            # Balanced dual-parent inheritance: reserve ~half from A and ~half from B
            # (preferring each parent's higher-confidence wins, backfilling shortfalls).
            pref_a = sorted(
                ((float(conf_a[i]) if i < len(conf_a) else 0.0, i) for i in disagree
                 if (float(conf_a[i]) if i < len(conf_a) else 0.0) >= (float(conf_b[i]) if i < len(conf_b) else 0.0)),
                key=lambda x: x[0], reverse=True,
            )
            pref_b = sorted(
                ((float(conf_b[i]) if i < len(conf_b) else 0.0, i) for i in disagree
                 if i < len(pb_ids) and (float(conf_b[i]) if i < len(conf_b) else 0.0) > (float(conf_a[i]) if i < len(conf_a) else 0.0)),
                key=lambda x: x[0], reverse=True,
            )
            target_a = n_keep // 2
            target_b = n_keep - target_a
            if len(pref_a) > len(pref_b) and target_b > target_a:
                target_a, target_b = target_b, target_a

            used: set[int] = set()
            picked_a: list[int] = []
            picked_b: list[int] = []
            for _, i in pref_a:
                if len(picked_a) >= target_a:
                    break
                picked_a.append(i)
                used.add(i)
            for _, i in pref_b:
                if len(picked_b) >= target_b:
                    break
                picked_b.append(i)
                used.add(i)

            # Backfill shortfalls from remaining disagreeing positions by that parent's confidence.
            if len(picked_b) < target_b:
                rem_b = sorted(
                    ((float(conf_b[i]) if i < len(conf_b) else 0.0, i) for i in disagree if i not in used and i < len(pb_ids)),
                    key=lambda x: x[0], reverse=True,
                )
                for _, i in rem_b:
                    if len(picked_b) >= target_b:
                        break
                    picked_b.append(i)
                    used.add(i)
            if len(picked_a) < target_a:
                rem_a = sorted(
                    ((float(conf_a[i]) if i < len(conf_a) else 0.0, i) for i in disagree if i not in used),
                    key=lambda x: x[0], reverse=True,
                )
                for _, i in rem_a:
                    if len(picked_a) >= target_a:
                        break
                    picked_a.append(i)
                    used.add(i)

            for i in picked_a:
                canvas[i] = int(pa_ids[i])
                source_map[i] = SRC_PARENT_A
                mask_bool[i] = False
            for i in picked_b:
                canvas[i] = int(pb_ids[i])
                source_map[i] = SRC_PARENT_B
                mask_bool[i] = False
    elif strategy == "random_span" and disagree:
        local_rng = rng if rng is not None else np.random.default_rng(0)
        n_keep = int(round(len(disagree) * keep_nonconsensus_frac))
        if n_keep > 0:
            chosen = local_rng.choice(disagree, size=min(n_keep, len(disagree)), replace=False)
            for i_raw in chosen:
                i = int(i_raw)
                if local_rng.random() < 0.5 or i >= len(pb_ids):
                    canvas[i] = int(pa_ids[i])
                    source_map[i] = SRC_PARENT_A
                else:
                    canvas[i] = int(pb_ids[i])
                    source_map[i] = SRC_PARENT_B
                mask_bool[i] = False

    return canvas, mask_bool, source_map


def single_parent_remask_mutation(
    parent_ids: Sequence[int],
    conf: Sequence[float],
    mask_token_id: int,
    target_mask_count: int,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], list[bool]]:
    """Matched-mask-ratio single-parent remasking mutation baseline."""
    L = len(parent_ids)
    canvas = [int(t) for t in parent_ids]
    mask_bool = [False] * L
    m = max(0, min(L, int(target_mask_count)))
    if m == 0:
        return canvas, mask_bool
    # Mask lowest-confidence tokens (with tiny tie-break jitter).
    local_rng = rng if rng is not None else np.random.default_rng(0)
    scores = np.array([float(conf[i]) if i < len(conf) else 0.0 for i in range(L)], dtype=np.float64)
    scores += local_rng.uniform(0.0, 1e-4, size=L)
    idx = np.argsort(scores)[:m]
    for i in idx:
        canvas[int(i)] = int(mask_token_id)
        mask_bool[int(i)] = True
    return canvas, mask_bool


def compute_dual_parent_inheritance(
    child_ids: Sequence[int],
    pa_ids: Sequence[int],
    pb_ids: Sequence[int],
    source_map: Sequence[int],
) -> dict[str, float]:
    """Quantify building-block inheritance from both parents vs consensus vs repair."""
    L = max(1, len(child_ids))
    n_cons = sum(1 for i, s in enumerate(source_map) if s == SRC_CONSENSUS and int(child_ids[i]) == int(pa_ids[i]))
    n_a = sum(1 for i, s in enumerate(source_map) if s == SRC_PARENT_A and int(child_ids[i]) == int(pa_ids[i]))
    n_b = sum(1 for i, s in enumerate(source_map) if s == SRC_PARENT_B and i < len(pb_ids) and int(child_ids[i]) == int(pb_ids[i]))
    n_rep = max(0, L - (n_cons + n_a + n_b))
    total_uniq = n_a + n_b
    balance = (2.0 * min(n_a, n_b) / total_uniq) if total_uniq > 0 else 0.0
    weaker_share = (min(n_a, n_b) / total_uniq) if total_uniq > 0 else 0.0
    return {
        "frac_consensus": n_cons / L,
        "frac_a_unique": n_a / L,
        "frac_b_unique": n_b / L,
        "frac_repaired": n_rep / L,
        "dual_inheritance_score": balance,
        "weaker_parent_share": weaker_share,
    }


def _gen_key(
    backend: Any,
    task: TaskInstance,
    gen_len: int,
    steps: int,
    order_temp: float,
    seed: int,
    order_bias: Sequence[float] | None = None,
    score_mode: str = "confidence",
) -> str:
    payload: dict[str, Any] = {
        "idea": "d",
        "op": "gen",
        "model": getattr(backend, "model_id", "unknown"),
        "dtype": getattr(backend, "dtype_label", "unknown"),
        "task_id": task.task_id,
        "gen_len": int(gen_len),
        "steps": int(steps),
        "order_temp": round(float(order_temp), 6),
        "seed": int(seed),
    }
    if score_mode != "confidence":
        payload["score_mode"] = str(score_mode)
    if order_bias is not None:
        payload["order_bias"] = [round(float(x), 6) for x in order_bias]
    return make_cache_key(payload)


def _repair_key(
    backend: Any,
    task: TaskInstance,
    tag: str,
    canvas_ids: list[int],
    mask_bool: Sequence[bool],
    repair_steps: int,
    seed: int,
) -> str:
    return make_cache_key({
        "idea": "d",
        "op": "repair",
        "tag": tag,
        "model": getattr(backend, "model_id", "unknown"),
        "dtype": getattr(backend, "dtype_label", "unknown"),
        "task_id": task.task_id,
        "canvas": [int(t) for t in canvas_ids],
        "mask": [bool(m) for m in mask_bool],
        "repair_steps": int(repair_steps),
        "seed": int(seed),
    })


def _cached_generate(
    backend: Any,
    cache: EvalCache | None,
    task: TaskInstance,
    gen_len: int,
    steps: int,
    order_temp: float,
    seed: int,
    order_bias: Sequence[float] | None = None,
    score_mode: str = "confidence",
) -> dict[str, Any]:
    if cache is None:
        return backend.generate_with_order(
            task.prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=seed,
            order_bias=order_bias, score_mode=score_mode,
        )
    key = _gen_key(backend, task, gen_len, steps, order_temp, seed, order_bias=order_bias, score_mode=score_mode)
    hit = cache.get(key)
    if hit is not None:
        return hit
    out = backend.generate_with_order(
        task.prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=seed,
        order_bias=order_bias, score_mode=score_mode,
    )
    cache.put(key, out, latency_ms=float(out.get("latency_ms", 0.0)))
    return out


def _cached_repair(
    backend: Any,
    cache: EvalCache | None,
    task: TaskInstance,
    tag: str,
    prompt_ids: list[int],
    canvas_ids: list[int],
    mask_bool: Sequence[bool],
    repair_steps: int,
    seed: int,
) -> dict[str, Any]:
    if cache is None:
        return backend.repair_masked_sequence(prompt_ids, canvas_ids, mask_bool, repair_steps=repair_steps, seed=seed)
    key = _repair_key(backend, task, tag, canvas_ids, mask_bool, repair_steps, seed)
    hit = cache.get(key)
    if hit is not None:
        return hit
    out = backend.repair_masked_sequence(prompt_ids, canvas_ids, mask_bool, repair_steps=repair_steps, seed=seed)
    cache.put(key, out, latency_ms=float(out.get("latency_ms", 0.0)))
    return out


def _disagree_fraction(pa_ids: Sequence[int], pb_ids: Sequence[int], mode: str) -> float:
    length = max(1, len(pa_ids))
    if mode == "lcs":
        sm = SequenceMatcher(None, list(pa_ids), list(pb_ids), autojunk=False)
        matched = sum(block.size for block in sm.get_matching_blocks())
        return float(max(0, length - matched)) / length
    n_diff = sum(1 for i in range(length) if i >= len(pb_ids) or int(pa_ids[i]) != int(pb_ids[i]))
    return float(n_diff) / length


def _new_type_bucket() -> dict[str, Any]:
    return {
        "total_tasks": 0,
        "either_correct": 0,
        "wrong_parent_pairs": 0,
        "identical_wrong_pairs": 0,
        "mc_rescue": 0,
        "rs_rescue": 0,
        "mut_rescue": 0,
        "ose_rescue": 0,
        "mc_dual_scores": [],
    }


def run_two_parent_rescue_pilot(
    backend: Any,
    tasks: Sequence[TaskInstance],
    gen_len: int = 32,
    gen_steps: int = 16,
    repair_steps: int = 8,
    seed: int = 0,
    cache: EvalCache | None = None,
    order_temp: float = 0.35,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Compare MaskCross-dLLM vs matched-NFE RandomSpan, Mutation & OSE on wrong-parent pairs."""
    rng = np.random.default_rng(seed)
    has_gen_batch = hasattr(backend, "generate_batch_same_prompt")
    has_rep_batch = hasattr(backend, "repair_batch_same_prompt")
    total_tasks = len(tasks)
    pa_correct = 0
    pb_correct = 0
    either_correct = 0
    n_pairs = 0
    identical_wrong_pairs = 0
    mc_rescue = 0
    rs_rescue = 0
    mut_rescue = 0
    ose_rescue = 0
    mc_dual_scores: list[float] = []
    mc_dual_all_scores: list[float] = []
    disagree_fracs: list[float] = []
    masked_fracs: list[float] = []
    by_type: dict[str, dict[str, Any]] = {}
    ose_temp = 0.45 if order_temp <= 0.45 else float(order_temp)

    for t_idx, task in enumerate(tasks):
        bucket = by_type.setdefault(task.task_type, _new_type_bucket())
        bucket["total_tasks"] += 1

        seed_a = seed * 1000 + t_idx * 2
        seed_b = seed * 1000 + t_idx * 2 + 1
        p_keys = [
            _gen_key(backend, task, gen_len, gen_steps, order_temp, seed_a),
            _gen_key(backend, task, gen_len, gen_steps, order_temp, seed_b),
        ]
        p_outs: list[dict[str, Any] | None] = [cache.get(k) if cache is not None else None for k in p_keys]
        miss_pos = [idx for idx, val in enumerate(p_outs) if val is None]
        if miss_pos:
            miss_seeds = [[seed_a, seed_b][idx] for idx in miss_pos]
            if has_gen_batch:
                gen_list = backend.generate_batch_same_prompt(
                    task.prompt, gen_len=gen_len, steps=gen_steps,
                    order_temps=[order_temp] * len(miss_pos),
                    seeds=miss_seeds,
                    batch_size=batch_size,
                )
            else:
                gen_list = [
                    backend.generate_with_order(task.prompt, gen_len=gen_len, steps=gen_steps, order_temp=order_temp, seed=ms)
                    for ms in miss_seeds
                ]
            for idx, out in zip(miss_pos, gen_list):
                p_outs[idx] = out
                if cache is not None:
                    cache.put(p_keys[idx], out, latency_ms=float(out.get("latency_ms", 0.0)))

        p_a, p_b = p_outs[0], p_outs[1]
        assert p_a is not None and p_b is not None
        ok_a = verify_task_output(task, p_a["text"])
        ok_b = verify_task_output(task, p_b["text"])
        pa_correct += int(ok_a)
        pb_correct += int(ok_b)
        if ok_a or ok_b:
            either_correct += 1
            bucket["either_correct"] += 1
        else:
            n_pairs += 1
            bucket["wrong_parent_pairs"] += 1
            is_ident = list(p_a["token_ids"]) == list(p_b["token_ids"])
            if is_ident:
                identical_wrong_pairs += 1
                bucket["identical_wrong_pairs"] += 1
            mode = "lcs" if task.task_type == "gsm8k" else "positional"
            disagree_fracs.append(_disagree_fraction(p_a["token_ids"], p_b["token_ids"], mode=mode))

            canvas, m_bool, smap = align_and_crossover(
                p_a["token_ids"], p_b["token_ids"],
                p_a["per_token_conf"], p_b["per_token_conf"],
                backend.mask_token_id, mode=mode, strategy="confidence_hybrid", rng=rng,
            )
            n_mask = sum(m_bool)
            masked_fracs.append(float(n_mask) / max(1, len(canvas)))

            # Random-span crossover baseline (matched repair_steps).
            rs_c, rs_m, _ = align_and_crossover(
                p_a["token_ids"], p_b["token_ids"],
                p_a["per_token_conf"], p_b["per_token_conf"],
                backend.mask_token_id, mode=mode, strategy="random_span", rng=rng,
            )

            # Matched mask count & matched repair_steps single-parent mutation baseline.
            mut_c, mut_m = single_parent_remask_mutation(
                p_a["token_ids"], p_a["per_token_conf"], backend.mask_token_id, n_mask, rng=rng
            )

            rep_specs = [
                ("maskcross", canvas, m_bool, seed * 2000 + t_idx),
                ("random_span", rs_c, rs_m, seed * 2500 + t_idx),
                ("mutation", mut_c, mut_m, seed * 3000 + t_idx),
            ]
            rep_keys = [
                _repair_key(backend, task, tag, c_ids, m_b, repair_steps, r_seed)
                for tag, c_ids, m_b, r_seed in rep_specs
            ]
            rep_outs: list[dict[str, Any] | None] = [cache.get(k) if cache is not None else None for k in rep_keys]
            rep_miss = [idx for idx, val in enumerate(rep_outs) if val is None]
            if rep_miss:
                if has_rep_batch:
                    rep_list = backend.repair_batch_same_prompt(
                        p_a["prompt_ids"],
                        [rep_specs[idx][1] for idx in rep_miss],
                        [rep_specs[idx][2] for idx in rep_miss],
                        repair_steps=repair_steps,
                        order_temps=[0.0] * len(rep_miss),
                        seeds=[rep_specs[idx][3] for idx in rep_miss],
                        batch_size=batch_size,
                    )
                else:
                    rep_list = [
                        backend.repair_masked_sequence(
                            p_a["prompt_ids"], rep_specs[idx][1], rep_specs[idx][2],
                            repair_steps=repair_steps, seed=rep_specs[idx][3],
                        )
                        for idx in rep_miss
                    ]
                for idx, out in zip(rep_miss, rep_list):
                    rep_outs[idx] = out
                    if cache is not None:
                        cache.put(rep_keys[idx], out, latency_ms=float(out.get("latency_ms", 0.0)))

            ch_mc, ch_rs, ch_mut = rep_outs[0], rep_outs[1], rep_outs[2]
            assert ch_mc is not None and ch_rs is not None and ch_mut is not None
            ok_mc = verify_task_output(task, ch_mc["text"])
            ok_rs = verify_task_output(task, ch_rs["text"])
            ok_mut = verify_task_output(task, ch_mut["text"])
            mc_rescue += int(ok_mc)
            rs_rescue += int(ok_rs)
            mut_rescue += int(ok_mut)
            bucket["mc_rescue"] += int(ok_mc)
            bucket["rs_rescue"] += int(ok_rs)
            bucket["mut_rescue"] += int(ok_mut)
            inh = compute_dual_parent_inheritance(ch_mc["token_ids"], p_a["token_ids"], p_b["token_ids"], smap)
            mc_dual_all_scores.append(inh["dual_inheritance_score"])
            if ok_mc:
                mc_dual_scores.append(inh["dual_inheritance_score"])
                bucket["mc_dual_scores"].append(inh["dual_inheritance_score"])

            # Matched-NFE independent OSE sample.
            ch_ose = _cached_generate(backend, cache, task, gen_len, repair_steps, ose_temp, seed * 4000 + t_idx)
            ok_ose = verify_task_output(task, ch_ose["text"])
            ose_rescue += int(ok_ose)
            bucket["ose_rescue"] += int(ok_ose)

        if total_tasks >= 10 and ((t_idx + 1) % 5 == 0 or (t_idx + 1) == total_tasks):
            print(
                f"[D1 seed={seed}] task {t_idx + 1}/{total_tasks} "
                f"wrong_pairs={n_pairs} ident={identical_wrong_pairs} "
                f"mc={mc_rescue} rs={rs_rescue} mut={mut_rescue} ose={ose_rescue}",
                flush=True,
            )

    denom = max(1, n_pairs)
    t_denom = max(1, total_tasks)
    per_task_type: dict[str, dict[str, Any]] = {}
    for tt, b in sorted(by_type.items()):
        bt = max(1, b["total_tasks"])
        bw = max(1, b["wrong_parent_pairs"])
        per_task_type[tt] = {
            "total_tasks": b["total_tasks"],
            "either_parent_acc": round(b["either_correct"] / bt, 4),
            "wrong_parent_pairs": b["wrong_parent_pairs"],
            "identical_wrong_pairs": b["identical_wrong_pairs"],
            "maskcross_rescue_rate": round(b["mc_rescue"] / bw, 4),
            "random_span_rescue_rate": round(b["rs_rescue"] / bw, 4),
            "mutation_rescue_rate": round(b["mut_rescue"] / bw, 4),
            "ose_matched_nfe_rescue_rate": round(b["ose_rescue"] / bw, 4),
            "mean_dual_inheritance_on_rescue": round(
                float(np.mean(b["mc_dual_scores"])) if b["mc_dual_scores"] else 0.0, 4
            ),
        }

    return {
        "total_tasks": total_tasks,
        "parent_a_acc": pa_correct / t_denom,
        "parent_b_acc": pb_correct / t_denom,
        "either_parent_acc": either_correct / t_denom,
        "wrong_parent_pairs": n_pairs,
        "identical_wrong_pairs": identical_wrong_pairs,
        "mean_disagree_frac": float(np.mean(disagree_fracs)) if disagree_fracs else 0.0,
        "mean_masked_frac": float(np.mean(masked_fracs)) if masked_fracs else 0.0,
        "maskcross_rescue_rate": mc_rescue / denom,
        "random_span_rescue_rate": rs_rescue / denom,
        "mutation_rescue_rate": mut_rescue / denom,
        "ose_matched_nfe_rescue_rate": ose_rescue / denom,
        "mean_dual_inheritance_on_rescue": float(np.mean(mc_dual_scores)) if mc_dual_scores else 0.0,
        "mean_dual_inheritance_all_pairs": float(np.mean(mc_dual_all_scores)) if mc_dual_all_scores else 0.0,
        "per_task_type": per_task_type,
    }
