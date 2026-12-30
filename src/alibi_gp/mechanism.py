"""Paper 1 (Alibi-GP) Gate 1 Mechanism Screen: 4-arm placebo-matched causal diagnostics."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from alibi_gp.graph import TokenGraph, build_token_graph
from alibi_gp.placebo import PlaceboMatch, compute_mechanism_stats, match_placebos
from pilots.idea_d.tasks import TaskInstance, load_alibi_split, verify_task_output


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _node_instability(graph: TokenGraph) -> np.ndarray:
    """Domain-general instability score used by the preregistered deterministic seed rule."""
    fm = graph.feature_map
    return (
        np.asarray(fm["flip_cnt"], dtype=np.float64)
        + 0.5 * np.asarray(fm["entropy"], dtype=np.float64)
        + 0.5 * np.asarray(fm["hid_drift"], dtype=np.float64)
    )


def select_preregistered_seed_pair(
    graph: TokenGraph,
    k_a: int = 3,
    k_b: int = 3,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Deterministically select disjoint (A, B) via instability + E_hid/E_lex incidence.

    Zero search / zero verifier peeking:
      1. Top k_a eligible tokens by flip_cnt + 0.5*entropy + 0.5*hid_drift (tie: ascending index).
      2. Top k_b remaining eligible tokens by direct E_hid + E_lex edge count to A,
         then instability, then ascending index.
    """
    elig = [int(i) for i in np.flatnonzero(graph.eligible_mask)]
    if k_a <= 0 or k_b <= 0:
        return [], [], {"reason": "non_positive_k"}
    if len(elig) < k_a + k_b:
        return [], [], {"reason": "insufficient_eligible", "n_eligible": len(elig), "needed": k_a + k_b}

    instab = _node_instability(graph)
    ranked_a = sorted(elig, key=lambda i: (-float(instab[i]), i))
    set_a = sorted(ranked_a[:k_a])
    a_set = set(set_a)

    # Count undirected direct E_hid / E_lex incidence from each candidate node to A.
    direct_counts: dict[int, int] = {}
    for rel in ("E_hid", "E_lex"):
        both = graph.adj.get(rel, {}).get("both", [])
        for a in set_a:
            if a < len(both):
                for j in both[a]:
                    if j not in a_set and graph.eligible_mask[j]:
                        direct_counts[int(j)] = direct_counts.get(int(j), 0) + 1
        # Also include reverse adjacency if a test graph supplied asymmetric lists.
        for j in elig:
            if j in a_set or j >= len(both):
                continue
            for nb in both[j]:
                if nb in a_set:
                    # Only add if not already counted via both[a].
                    if a_list := (both[nb] if nb < len(both) else []):
                        if j not in a_list:
                            direct_counts[int(j)] = direct_counts.get(int(j), 0) + 1

    rem = [i for i in elig if i not in a_set]
    ranked_b = sorted(rem, key=lambda i: (-direct_counts.get(i, 0), -float(instab[i]), i))
    set_b = sorted(ranked_b[:k_b])

    direct_ab = sum(direct_counts.get(j, 0) for j in set_b)
    return set_a, set_b, {
        "reason": "ok",
        "direct_edges_ab": int(direct_ab),
        "instab_a_mean": float(np.mean(instab[set_a])),
        "instab_b_mean": float(np.mean(instab[set_b])),
    }


def _edges_to_adj(n: int, edges: set[tuple[int, int]]) -> dict[str, list[list[int]]]:
    both: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        both[u].append(v)
        both[v].append(u)
    both = [sorted(nbrs) for nbrs in both]
    up = [[j for j in nbrs if j < i] for i, nbrs in enumerate(both)]
    down = [[j for j in nbrs if j > i] for i, nbrs in enumerate(both)]
    return {"both": both, "upstream": up, "downstream": down}


def rewire_graph_degree_preserving(
    graph: TokenGraph,
    seed: int = 0,
    swaps_per_edge: int = 10,
) -> TokenGraph:
    """Maslov-Sneppen degree-preserving double-edge swaps on E_hid and E_lex over eligible nodes."""
    rng = np.random.default_rng(int(seed))
    new_adj: dict[str, dict[str, list[list[int]]]] = {
        "E_span": copy.deepcopy(graph.adj["E_span"]),
    }

    for rel in ("E_hid", "E_lex"):
        both = graph.adj.get(rel, {}).get("both", [[] for _ in range(graph.length)])
        edge_set: set[tuple[int, int]] = set()
        for i, nbrs in enumerate(both):
            if not graph.eligible_mask[i]:
                continue
            for j in nbrs:
                if i != j and graph.eligible_mask[j]:
                    edge_set.add((min(i, j), max(i, j)))

        edges = sorted(edge_set)
        m = len(edges)
        if m >= 2:
            n_trials = max(1, int(swaps_per_edge) * m)
            for _ in range(n_trials):
                i1 = int(rng.integers(0, m))
                i2 = int(rng.integers(0, m - 1))
                if i2 >= i1:
                    i2 += 1
                u, v = edges[i1]
                x, y = edges[i2]
                if len({u, v, x, y}) < 4:
                    continue
                if rng.random() < 0.5:
                    e1 = (min(u, x), max(u, x))
                    e2 = (min(v, y), max(v, y))
                else:
                    e1 = (min(u, y), max(u, y))
                    e2 = (min(v, x), max(v, x))
                if e1 == e2 or e1 in edge_set or e2 in edge_set:
                    continue
                edge_set.remove((u, v))
                edge_set.remove((x, y))
                edge_set.add(e1)
                edge_set.add(e2)
                edges[i1] = e1
                edges[i2] = e2

        new_adj[rel] = _edges_to_adj(graph.length, edge_set)

    return TokenGraph(
        token_ids=list(graph.token_ids),
        token_texts=list(graph.token_texts),
        node_features=graph.node_features.copy(),
        feature_map={k: v.copy() for k, v in graph.feature_map.items()},
        eligible_mask=graph.eligible_mask.copy(),
        answer_mask=graph.answer_mask.copy(),
        eos_mask=graph.eos_mask.copy(),
        adj=new_adj,
        token_categories=list(graph.token_categories),
        length=graph.length,
    )


def compute_single_pass_nll_shift(
    backend: Any,
    prompt_ids: Sequence[int],
    orig_token_ids: Sequence[int],
    set_a: Sequence[int],
    set_b: Sequence[int],
    set_a0: Sequence[int],
    set_b0: Sequence[int],
    answer_mask: np.ndarray,
) -> tuple[float, float, bool]:
    """Single-pass continuous original-token NLL shift (Doc 02 Section 2.3).

    Returns (D_nll_ab, D_nll_ba, has_nan).
    Positive D_nll_ab means masking B increases NLL of reconstructing original tokens in A
    compared to masking the cardinality-matched placebo B0.
    """
    torch = backend._torch
    p_len = len(prompt_ids)
    gen_len = len(orig_token_ids)
    ans_idx = [int(i) for i in np.flatnonzero(answer_mask)]
    mask_id = int(backend.mask_token_id)

    def _masked_row(masked_set: set[int]) -> list[int]:
        row = list(prompt_ids) + [int(t) for t in orig_token_ids]
        for idx in masked_set:
            row[p_len + idx] = mask_id
        return row

    s_ab = set(set_a) | set(set_b) | set(ans_idx)
    s_ab0 = set(set_a) | set(set_b0) | set(ans_idx)
    s_a0b = set(set_a0) | set(set_b) | set(ans_idx)

    seq = torch.tensor(
        [_masked_row(s_ab), _masked_row(s_ab0), _masked_row(s_a0b)],
        dtype=torch.long,
        device=backend.device,
    )
    with torch.inference_mode():
        logits = backend._forward_logits(seq)[:, p_len : p_len + gen_len, :]
    has_nan = not bool(torch.isfinite(logits).all().item())
    if has_nan:
        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
    logits = logits.float().clone()
    if 0 <= mask_id < logits.shape[-1]:
        logits[:, :, mask_id] = -float("inf")
    log_probs = torch.log_softmax(logits, dim=-1)

    orig_t = torch.tensor([int(t) for t in orig_token_ids], dtype=torch.long, device=backend.device)
    a_idx = torch.tensor(list(set_a), dtype=torch.long, device=backend.device)
    b_idx = torch.tensor(list(set_b), dtype=torch.long, device=backend.device)

    lp_ab_a = log_probs[0, a_idx, orig_t[a_idx]]
    lp_ab0_a = log_probs[1, a_idx, orig_t[a_idx]]
    d_nll_ab = float((-lp_ab_a + lp_ab0_a).mean().item())

    lp_ab_b = log_probs[0, b_idx, orig_t[b_idx]]
    lp_a0b_b = log_probs[2, b_idx, orig_t[b_idx]]
    d_nll_ba = float((-lp_ab_b + lp_a0b_b).mean().item())
    return d_nll_ab, d_nll_ba, has_nan


def _make_mask(gen_len: int, active_indices: Sequence[int], answer_mask: np.ndarray) -> list[bool]:
    m = [bool(v) for v in answer_mask]
    for i in active_indices:
        m[int(i)] = True
    return m


def evaluate_four_arms_on_draft(
    backend: Any,
    task: TaskInstance,
    draft: dict[str, Any],
    graph: TokenGraph,
    set_a: Sequence[int],
    set_b: Sequence[int],
    pm: PlaceboMatch,
    s_rep: int = 16,
    repair_steps: int = 12,
    order_temp: float = 0.2,
    token_temp: float = 0.3,
    batch_size: int = 8,
    base_seed: int = 0,
) -> dict[str, Any]:
    """Run all 4 strictly cardinality-matched factorial arms with common random seeds."""
    if not pm.matched:
        raise ValueError(f"Cannot evaluate unmatched placebo: {pm.reason}")
    a = [int(i) for i in set_a]
    b = [int(i) for i in set_b]
    a0 = [int(i) for i in pm.a0]
    b0 = [int(i) for i in pm.b0]
    assert len(a) == len(a0) and len(b) == len(b0)
    assert len(set(a) & set(b)) == 0 and len(set(a0) & set(b0)) == 0
    assert len((set(a) | set(b)) & (set(a0) | set(b0))) == 0
    f_set = set(int(i) for i in np.flatnonzero(graph.answer_mask))
    assert len((set(a) | set(b) | set(a0) | set(b0)) & f_set) == 0

    orig_ids = [int(t) for t in draft["token_ids"]]
    p_ids = [int(t) for t in draft["prompt_ids"]]
    gen_len = len(orig_ids)
    seeds = [int(base_seed) + r for r in range(int(s_rep))]

    arms: dict[str, list[int]] = {
        "AB": a + b,
        "AB0": a + b0,
        "A0B": a0 + b,
        "A0B0": a0 + b0,
    }
    mask_card = {k: len(v) + len(f_set) for k, v in arms.items()}
    assert len(set(mask_card.values())) == 1, f"Arm cardinality mismatch: {mask_card}"

    t0 = time.perf_counter()
    arm_acc: dict[str, float] = {}
    arm_exact_a: dict[str, float] = {}
    arm_exact_b: dict[str, float] = {}
    arm_tok_a: dict[str, float] = {}
    arm_tok_b: dict[str, float] = {}
    n_nan = 0
    realized_nfes: list[int] = []

    for arm_name, reasoning_idx in arms.items():
        mask = _make_mask(gen_len, reasoning_idx, graph.answer_mask)
        reps = backend.repair_batch_same_prompt(
            p_ids,
            [orig_ids] * s_rep,
            [mask] * s_rep,
            repair_steps=repair_steps,
            order_temps=[order_temp] * s_rep,
            token_temps=[token_temp] * s_rep,
            seeds=seeds,
            batch_size=batch_size,
        )
        ok_cnt = 0
        ea_cnt = 0
        eb_cnt = 0
        ta_sum = 0.0
        tb_sum = 0.0
        for r in reps:
            out_ids = r["token_ids"]
            n_nan += int(bool(r.get("has_nan", False)))
            realized_nfes.append(int(r.get("nfe", 0)))
            if verify_task_output(task, r["text"]):
                ok_cnt += 1
            ma = [out_ids[i] == orig_ids[i] for i in a]
            mb = [out_ids[i] == orig_ids[i] for i in b]
            if all(ma):
                ea_cnt += 1
            if all(mb):
                eb_cnt += 1
            ta_sum += float(np.mean(ma))
            tb_sum += float(np.mean(mb))
        denom = float(max(1, s_rep))
        arm_acc[arm_name] = ok_cnt / denom
        arm_exact_a[arm_name] = ea_cnt / denom
        arm_exact_b[arm_name] = eb_cnt / denom
        arm_tok_a[arm_name] = ta_sum / denom
        arm_tok_b[arm_name] = tb_sum / denom

    d_nll_ab, d_nll_ba, nll_nan = compute_single_pass_nll_shift(
        backend, p_ids, orig_ids, a, b, a0, b0, graph.answer_mask
    )
    n_nan += int(nll_nan)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    i_val = arm_acc["AB"] - arm_acc["AB0"] - arm_acc["A0B"] + arm_acc["A0B0"]
    d_ab_exact = arm_exact_a["AB0"] - arm_exact_a["AB"]
    d_ba_exact = arm_exact_b["A0B"] - arm_exact_b["AB"]
    d_ab_tok = arm_tok_a["AB0"] - arm_tok_a["AB"]
    d_ba_tok = arm_tok_b["A0B"] - arm_tok_b["AB"]

    return {
        "task_id": task.task_id,
        "set_a": a,
        "set_b": b,
        "set_a0": a0,
        "set_b0": b0,
        "smd_pos": float(pm.smd_pos),
        "smd_conf": float(pm.smd_conf),
        "smd_rev": float(pm.smd_rev),
        "mask_cardinality_with_F": int(mask_card["AB"]),
        "R_ab": float(arm_acc["AB"]),
        "R_ab0": float(arm_acc["AB0"]),
        "R_a0b": float(arm_acc["A0B"]),
        "R_a0b0": float(arm_acc["A0B0"]),
        "I": float(i_val),
        "D_ab_exact": float(d_ab_exact),
        "D_ba_exact": float(d_ba_exact),
        "D_min_exact": float(min(d_ab_exact, d_ba_exact)),
        "D_ab_tok": float(d_ab_tok),
        "D_ba_tok": float(d_ba_tok),
        "D_min_tok": float(min(d_ab_tok, d_ba_tok)),
        "D_ab_nll": float(d_nll_ab),
        "D_ba_nll": float(d_nll_ba),
        "D_min_nll": float(min(d_nll_ab, d_nll_ba)),
        "nfe_mean": float(np.mean(realized_nfes)) if realized_nfes else 0.0,
        "nfe_max": int(max(realized_nfes)) if realized_nfes else 0,
        "n_nan": int(n_nan),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _summarize_group(rows: list[dict[str, Any]], metric_kind: str, n_boot: int, seed: int) -> dict[str, Any]:
    if not rows:
        return {"n_rows": 0, "n_clusters": 0}
    suf = {"exact": "_exact", "tok": "_tok", "nll": "_nll"}[metric_kind]
    return compute_mechanism_stats(
        i_vals=[r["I"] for r in rows],
        d_ab_vals=[r[f"D_ab{suf}"] for r in rows],
        d_ba_vals=[r[f"D_ba{suf}"] for r in rows],
        question_ids=[r["task_id"] for r in rows],
        strata=[r["domain"] for r in rows],
        n_boot=n_boot,
        seed=seed,
    )


def _summarize_paired_diff(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric_kind: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    map_b = {(r["domain"], r["task_id"]): r for r in rows_b}
    pairs = [(ra, map_b[(ra["domain"], ra["task_id"])]) for ra in rows_a if (ra["domain"], ra["task_id"]) in map_b]
    if not pairs:
        return {"n_rows": 0, "n_clusters": 0}
    suf = {"exact": "_exact", "tok": "_tok", "nll": "_nll"}[metric_kind]
    return compute_mechanism_stats(
        i_vals=[ra["I"] - rb["I"] for ra, rb in pairs],
        d_ab_vals=[ra[f"D_ab{suf}"] - rb[f"D_ab{suf}"] for ra, rb in pairs],
        d_ba_vals=[ra[f"D_ba{suf}"] - rb[f"D_ba{suf}"] for ra, rb in pairs],
        question_ids=[ra["task_id"] for ra, _ in pairs],
        strata=[ra["domain"] for ra, _ in pairs],
        n_boot=n_boot,
        seed=seed,
    )


def _resolve_answer_tail_len(domain: str, answer_tail_len: int) -> int:
    """Resolve auto answer_tail_len (-1): 0 for short Countdown expressions, 16 for CoT math."""
    if int(answer_tail_len) >= 0:
        return int(answer_tail_len)
    return 0 if domain.strip().lower().startswith("countdown") else 16


def _build_pooled_report(
    model_id: str,
    precision_label: str,
    domains: Sequence[str],
    domain_summaries: dict[str, Any],
    all_wrong: list[dict[str, Any]],
    all_correct: list[dict[str, Any]],
    all_rewired: list[dict[str, Any]],
    config: dict[str, Any],
    wall_clock_s: float,
    out_root: Path,
    out_prefix: str,
) -> dict[str, Any]:
    n_boot = int(config.get("n_boot", 10000))
    seed = int(config.get("seed", 2027))
    pooled = {}
    for kind in ("exact", "tok", "nll"):
        pooled[kind] = {
            "wrong": _summarize_group(all_wrong, kind, n_boot, seed + 101),
            "correct": _summarize_group(all_correct, kind, n_boot, seed + 102),
            "rewired_wrong": _summarize_group(all_rewired, kind, n_boot, seed + 103),
            "wrong_minus_rewired": _summarize_paired_diff(all_wrong, all_rewired, kind, n_boot, seed + 104),
        }

    we = pooled["exact"]["wrong"]
    ce = pooled["exact"]["correct"]
    re_ = pooled["exact"]["rewired_wrong"]
    gate1_i_pos = bool(we.get("n_clusters", 0) > 0 and we["I_ci95"][0] > 0.0)
    gate1_dmin_pos = bool(we.get("n_clusters", 0) > 0 and we["D_min_ci95"][0] > 0.0)
    ctrl_max = max(
        float(ce.get("D_min_mean", 0.0)) if ce.get("n_clusters", 0) > 0 else 0.0,
        float(re_.get("D_min_mean", 0.0)) if re_.get("n_clusters", 0) > 0 else 0.0,
    )
    gate1_beats_ctrls = bool(we.get("n_clusters", 0) > 0 and we["D_min_mean"] > ctrl_max)
    gate1_pass = bool(gate1_i_pos and gate1_dmin_pos and gate1_beats_ctrls)

    def _mean_smd(rows: list[dict[str, Any]], key: str) -> float | None:
        return round(float(np.mean([r[key] for r in rows])), 4) if rows else None

    report = {
        "model_id": model_id,
        "precision": precision_label,
        "split_policy": "TRAIN split only (dev, mechanism, confirmation untouched)",
        "wall_clock_s": round(float(wall_clock_s), 2),
        "config": config,
        "balance_smd_wrong": {
            "smd_pos": _mean_smd(all_wrong, "smd_pos"),
            "smd_conf": _mean_smd(all_wrong, "smd_conf"),
            "smd_rev": _mean_smd(all_wrong, "smd_rev"),
        },
        "domains": domain_summaries,
        "pooled": pooled,
        "gate1_verdict": {
            "pass": gate1_pass,
            "I_ci95_gt_0": gate1_i_pos,
            "D_min_exact_ci95_gt_0": gate1_dmin_pos,
            "D_min_exact_beats_controls": gate1_beats_ctrls,
            "total_nan": int(sum(d["n_nan_total"] for d in domain_summaries.values())),
        },
    }

    json_path = out_root / f"{out_prefix}.json"
    _save_json(json_path, report)

    def _fmt_stat(st: dict[str, Any], k: str) -> str:
        if not st or st.get("n_clusters", 0) == 0:
            return "n/a"
        lo, hi = st[f"{k}_ci95"]
        return f"{st[f'{k}_mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

    md_lines = [
        f"# Alibi-GP Gate 1 Mechanism Screen (`{out_prefix}`)",
        "",
        f"- **Model:** `{model_id}` (`{precision_label}`) · **Wall-Clock:** `{report['wall_clock_s']}s`",
        f"- **Split Policy:** {report['split_policy']}",
        f"- **Config:** `k=({config.get('k_a')},{config.get('k_b')})`, `s_rep={config.get('s_rep')}`, `gen_len={config.get('gen_len')}`, `draft_steps={config.get('draft_steps')}`, `repair_steps={config.get('repair_steps')}`, `caliper={config.get('caliper')}`, `answer_tail_len={config.get('answer_tail_len')}`",
        f"- **Gate 1 Verdict (Doc 04 Kill Threshold 1):** `{'PASS' if gate1_pass else 'FAIL'}` "
        f"(`I>0`: `{gate1_i_pos}`, `D_min>0`: `{gate1_dmin_pos}`, `beats_ctrls`: `{gate1_beats_ctrls}`, `nan`: `{report['gate1_verdict']['total_nan']}`)",
        "",
        "## Per-Domain Caliper=1 Match Coverage",
        "| Domain | Scanned | Base Acc | Caliper Cov | Excl Acc | Wrong Eval | Correct Eval | Rewired Eval | NaN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in domains:
        ds = domain_summaries[dom]
        ex_a = "n/a" if ds["excluded_acc"] is None else f"{ds['excluded_acc']:.3f}"
        md_lines.append(
            f"| `{dom}` | {ds['n_scanned']} | {ds['base_draft_acc']:.3f} | {ds['caliper_coverage']:.3f} | "
            f"{ex_a} | {ds['n_wrong_eval']} | {ds['n_correct_eval']} | {ds['n_rewired_matched']} | {ds['n_nan_total']} |"
        )

    for kind, label in (("exact", "Exact-Set (Primary)"), ("tok", "Token-Wise"), ("nll", "Single-Pass NLL Shift")):
        md_lines += [
            "",
            f"## Pooled Mechanism Stats — {label}",
            "| Group | Clusters | I [sim 95% CI] | D_ab [sim 95% CI] | D_ba [sim 95% CI] | D_min [sim 95% CI] |",
            "|---|---:|---|---|---|---|",
        ]
        for grp in ("wrong", "correct", "rewired_wrong", "wrong_minus_rewired"):
            st = pooled[kind][grp]
            md_lines.append(
                f"| `{grp}` | {st.get('n_clusters', 0)} | {_fmt_stat(st, 'I')} | {_fmt_stat(st, 'D_ab')} | "
                f"{_fmt_stat(st, 'D_ba')} | {_fmt_stat(st, 'D_min')} |"
            )

    md_path = out_root / f"{out_prefix}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[ALIBI-MECH DONE] Saved {json_path} and {md_path}")
    print("\n".join(md_lines))
    return report


def merge_mechanism_caches(
    cache_paths: Sequence[str | Path],
    out_dir: str | Path | None = None,
    out_prefix: str = "gate1_mech_merged",
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Merge per-domain cache JSONs from parallel workers into one pooled stratified report."""
    out_root = Path(out_dir) if out_dir is not None else (REPO_ROOT / "output" / "alibi_gp")
    out_root.mkdir(parents=True, exist_ok=True)
    all_wrong: list[dict[str, Any]] = []
    all_correct: list[dict[str, Any]] = []
    all_rewired: list[dict[str, Any]] = []
    domain_summaries: dict[str, Any] = {}
    domains: list[str] = []
    model_id = "unknown"
    precision_label = "unknown"
    cfg: dict[str, Any] = {"n_boot": int(n_boot), "seed": int(seed)}
    wall_max = 0.0

    for cp in cache_paths:
        data = json.loads(Path(cp).read_text(encoding="utf-8"))
        d_sum = data["summary"]
        dom = str(d_sum["domain"])
        if dom not in domain_summaries:
            domains.append(dom)
        domain_summaries[dom] = d_sum
        all_wrong.extend(data.get("wrong", []))
        all_correct.extend(data.get("correct", []))
        all_rewired.extend(data.get("rewired_wrong", []))
        if "model_id" in data:
            model_id = str(data["model_id"])
        if "precision" in data:
            precision_label = str(data["precision"])
        if "config" in data and isinstance(data["config"], dict):
            cfg = {**data["config"], "n_boot": int(n_boot), "seed": int(seed)}
        wall_max = max(wall_max, float(data.get("wall_clock_s", 0.0)))

    cfg["domains"] = domains
    return _build_pooled_report(
        model_id=model_id,
        precision_label=precision_label,
        domains=domains,
        domain_summaries=domain_summaries,
        all_wrong=all_wrong,
        all_correct=all_correct,
        all_rewired=all_rewired,
        config=cfg,
        wall_clock_s=wall_max,
        out_root=out_root,
        out_prefix=out_prefix,
    )


def run_mechanism_screen(
    model_id: str = "GSAI-ML/LLaDA-8B-Instruct",
    domains: Sequence[str] = ("gsm8k", "countdown4", "math"),
    n_per_domain: int = 15,
    max_scan: int = 120,
    s_rep: int = 16,
    gen_len: int = 128,
    draft_steps: int = 32,
    repair_steps: int = 12,
    order_temp: float = 0.2,
    token_temp: float = 0.3,
    batch_size: int = 8,
    k_a: int = 3,
    k_b: int = 3,
    caliper: int = 1,
    answer_tail_len: int = -1,
    dtype: str = "fp16",
    load_in_4bit: bool = True,
    n_boot: int = 10000,
    seed: int = 2027,
    out_dir: Path | None = None,
    out_prefix: str = "gate1_mech_llada_t4",
) -> dict[str, Any]:
    """Execute Train-only Gate 1 mechanism screen across wrong, correct, and rewired controls."""
    from pilots.idea_d.dllm_backend import MaskedDiffusionBackend

    out_root = Path(out_dir) if out_dir is not None else (REPO_ROOT / "output" / "alibi_gp")
    cache_dir = out_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    precision_label = "nf4" if load_in_4bit else dtype

    print(f"[ALIBI-MECH] Loading {model_id} (dtype={dtype}, load_in_4bit={load_in_4bit}, label={precision_label}) for Gate 1 screen...")
    backend = MaskedDiffusionBackend(model_id=model_id, dtype=dtype, load_in_4bit=load_in_4bit, device="cuda")

    all_wrong: list[dict[str, Any]] = []
    all_correct: list[dict[str, Any]] = []
    all_rewired: list[dict[str, Any]] = []
    domain_summaries: dict[str, Any] = {}
    config_dict = {
        "domains": list(domains),
        "n_per_domain": int(n_per_domain),
        "max_scan": int(max_scan),
        "s_rep": int(s_rep),
        "gen_len": int(gen_len),
        "draft_steps": int(draft_steps),
        "repair_steps": int(repair_steps),
        "order_temp": float(order_temp),
        "token_temp": float(token_temp),
        "batch_size": int(batch_size),
        "k_a": int(k_a),
        "k_b": int(k_b),
        "caliper": int(caliper),
        "answer_tail_len": int(answer_tail_len),
        "dtype": str(dtype),
        "load_in_4bit": bool(load_in_4bit),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }

    for d_idx, domain in enumerate(domains):
        d_tail = _resolve_answer_tail_len(domain, answer_tail_len)
        d_t0 = time.perf_counter()
        print(f"\n[ALIBI-MECH] Domain={domain} (TRAIN only, k=({k_a},{k_b}), answer_tail_len={d_tail}, target={n_per_domain}w+{n_per_domain}c, max_scan={max_scan})")
        tasks = load_alibi_split(domain, "train", n_limit=max_scan)
        d_wrong: list[dict[str, Any]] = []
        d_correct: list[dict[str, Any]] = []
        d_rewired: list[dict[str, Any]] = []
        draft_log: list[dict[str, Any]] = []

        n_scanned = 0
        n_base_correct = 0
        n_seed_ok = 0
        n_caliper_matched = 0
        n_excl_len_sum = 0
        n_excl_correct = 0
        n_excl_total = 0
        n_rew_matched = 0
        n_rew_attempted = 0
        d_nan_total = 0

        for t_idx, task in enumerate(tasks):
            if len(d_wrong) >= n_per_domain and len(d_correct) >= n_per_domain:
                break
            n_scanned += 1
            draft = backend.generate_with_order(
                task.prompt, gen_len=gen_len, steps=draft_steps, order_temp=0.0,
                seed=seed + d_idx * 1000 + t_idx, capture_trajectory=True,
            )
            is_ok = bool(verify_task_output(task, draft["text"]))
            n_base_correct += int(is_ok)
            d_nan_total += int(bool(draft["has_nan"]))

            graph = build_token_graph(
                draft["token_ids"], backend.decode, draft["trajectory"],
                answer_tail_len=d_tail, k_deg=8, span_w=4,
                special_token_ids=draft["special_token_ids"], require_trajectory=True,
            )
            set_a, set_b, seed_meta = select_preregistered_seed_pair(graph, k_a=k_a, k_b=k_b)
            seed_ok = bool(set_a and set_b)
            if seed_ok:
                n_seed_ok += 1
            pm = match_placebos(graph, set_a, set_b, n_bins=5, caliper=caliper) if seed_ok else PlaceboMatch(False, [], [], reason=seed_meta.get("reason", "no_seed"))
            if pm.matched:
                n_caliper_matched += 1
            else:
                n_excl_total += 1
                n_excl_correct += int(is_ok)
                n_excl_len_sum += int(graph.eligible_mask.sum())

            draft_log.append({
                "task_id": task.task_id,
                "correct": is_ok,
                "n_eligible": int(graph.eligible_mask.sum()),
                "n_eos": int(graph.eos_mask.sum()),
                "seed_ok": seed_ok,
                "direct_edges_ab": int(seed_meta.get("direct_edges_ab", 0)),
                "caliper_matched": bool(pm.matched),
                "match_reason": pm.reason,
                "prompt_ids": draft["prompt_ids"],
                "token_ids": draft["token_ids"],
                "text": draft["text"],
                "has_nan": bool(draft["has_nan"]),
            })

            if not pm.matched:
                continue

            if not is_ok and len(d_wrong) < n_per_domain:
                row_w = evaluate_four_arms_on_draft(
                    backend, task, draft, graph, set_a, set_b, pm,
                    s_rep=s_rep, repair_steps=repair_steps, order_temp=order_temp,
                    token_temp=token_temp, batch_size=batch_size,
                    base_seed=seed + 10000 + d_idx * 1000 + t_idx * 31,
                )
                row_w["domain"] = domain
                row_w["direct_edges_ab"] = int(seed_meta.get("direct_edges_ab", 0))
                d_wrong.append(row_w)
                d_nan_total += int(row_w["n_nan"])

                # Degree-preserving rewired-graph control on the SAME wrong draft.
                n_rew_attempted += 1
                g_rew = rewire_graph_degree_preserving(graph, seed=seed + 50000 + d_idx * 1000 + t_idx, swaps_per_edge=10)
                ra, rb, r_meta = select_preregistered_seed_pair(g_rew, k_a=k_a, k_b=k_b)
                if ra and rb:
                    pm_r = match_placebos(g_rew, ra, rb, n_bins=5, caliper=caliper)
                    if pm_r.matched:
                        n_rew_matched += 1
                        row_r = evaluate_four_arms_on_draft(
                            backend, task, draft, g_rew, ra, rb, pm_r,
                            s_rep=s_rep, repair_steps=repair_steps, order_temp=order_temp,
                            token_temp=token_temp, batch_size=batch_size,
                            base_seed=seed + 10000 + d_idx * 1000 + t_idx * 31,
                        )
                        row_r["domain"] = domain
                        row_r["direct_edges_ab"] = int(r_meta.get("direct_edges_ab", 0))
                        d_rewired.append(row_r)
                        d_nan_total += int(row_r["n_nan"])

            elif is_ok and len(d_correct) < n_per_domain:
                row_c = evaluate_four_arms_on_draft(
                    backend, task, draft, graph, set_a, set_b, pm,
                    s_rep=s_rep, repair_steps=repair_steps, order_temp=order_temp,
                    token_temp=token_temp, batch_size=batch_size,
                    base_seed=seed + 20000 + d_idx * 1000 + t_idx * 31,
                )
                row_c["domain"] = domain
                row_c["direct_edges_ab"] = int(seed_meta.get("direct_edges_ab", 0))
                d_correct.append(row_c)
                d_nan_total += int(row_c["n_nan"])

        _save_json(cache_dir / f"{out_prefix}_{domain}_drafts.json", {
            "domain": domain, "model_id": model_id, "drafts": draft_log,
        })
        all_wrong.extend(d_wrong)
        all_correct.extend(d_correct)
        all_rewired.extend(d_rewired)

        cov = float(n_caliper_matched) / float(max(1, n_scanned))
        d_sum = {
            "domain": domain,
            "n_scanned": n_scanned,
            "base_draft_acc": round(float(n_base_correct) / float(max(1, n_scanned)), 4),
            "n_seed_ok": n_seed_ok,
            "n_caliper_matched": n_caliper_matched,
            "caliper_coverage": round(cov, 4),
            "excluded_count": n_excl_total,
            "excluded_acc": round(float(n_excl_correct) / float(max(1, n_excl_total)), 4) if n_excl_total else None,
            "excluded_mean_elig_len": round(float(n_excl_len_sum) / float(max(1, n_excl_total)), 2) if n_excl_total else None,
            "n_wrong_eval": len(d_wrong),
            "n_correct_eval": len(d_correct),
            "n_rewired_attempted": n_rew_attempted,
            "n_rewired_matched": n_rew_matched,
            "n_nan_total": d_nan_total,
            "stats_wrong_exact": _summarize_group(d_wrong, "exact", min(n_boot, 2000), seed + 1),
            "stats_wrong_tok": _summarize_group(d_wrong, "tok", min(n_boot, 2000), seed + 2),
            "stats_wrong_nll": _summarize_group(d_wrong, "nll", min(n_boot, 2000), seed + 3),
            "stats_correct_exact": _summarize_group(d_correct, "exact", min(n_boot, 2000), seed + 4),
            "stats_rewired_exact": _summarize_group(d_rewired, "exact", min(n_boot, 2000), seed + 5),
        }
        domain_summaries[domain] = d_sum
        _save_json(cache_dir / f"{out_prefix}_{domain}_mech.json", {
            "model_id": model_id,
            "precision": precision_label,
            "config": config_dict,
            "wall_clock_s": round(time.perf_counter() - d_t0, 2),
            "summary": d_sum,
            "wrong": d_wrong,
            "correct": d_correct,
            "rewired_wrong": d_rewired,
        })
        print(
            f"  [{domain}] scanned={n_scanned} base_acc={d_sum['base_draft_acc']:.3f} "
            f"caliper_cov={cov:.3f} wrong={len(d_wrong)} correct={len(d_correct)} "
            f"rew={len(d_rewired)} nan={d_nan_total}"
        )

    return _build_pooled_report(
        model_id=model_id,
        precision_label=precision_label,
        domains=domains,
        domain_summaries=domain_summaries,
        all_wrong=all_wrong,
        all_correct=all_correct,
        all_rewired=all_rewired,
        config=config_dict,
        wall_clock_s=time.perf_counter() - t_start,
        out_root=out_root,
        out_prefix=out_prefix,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--domains", nargs="+", default=["gsm8k", "countdown4", "math"])
    ap.add_argument("--n-per-domain", type=int, default=15)
    ap.add_argument("--max-scan", type=int, default=120)
    ap.add_argument("--s-rep", type=int, default=16)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--draft-steps", type=int, default=32)
    ap.add_argument("--repair-steps", type=int, default=12)
    ap.add_argument("--order-temp", type=float, default=0.2)
    ap.add_argument("--token-temp", type=float, default=0.3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--k-a", type=int, default=3)
    ap.add_argument("--k-b", type=int, default=3)
    ap.add_argument("--caliper", type=int, default=1)
    ap.add_argument("--answer-tail-len", type=int, default=-1, help="-1=auto (0 for countdown, 16 otherwise)")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization (for B200 FP16/BF16)")
    ap.add_argument("--merge-from", nargs="+", default=None, help="Merge per-domain cache JSONs without touching GPU")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output" / "alibi_gp")
    ap.add_argument("--out-prefix", type=str, default="gate1_mech_llada_t4")
    args = ap.parse_args()

    if args.merge_from:
        merge_mechanism_caches(
            cache_paths=args.merge_from,
            out_dir=args.out_dir,
            out_prefix=args.out_prefix,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        return

    run_mechanism_screen(
        model_id=args.model_id,
        domains=args.domains,
        n_per_domain=args.n_per_domain,
        max_scan=args.max_scan,
        s_rep=args.s_rep,
        gen_len=args.gen_len,
        draft_steps=args.draft_steps,
        repair_steps=args.repair_steps,
        order_temp=args.order_temp,
        token_temp=args.token_temp,
        batch_size=args.batch_size,
        k_a=args.k_a,
        k_b=args.k_b,
        caliper=args.caliper,
        answer_tail_len=args.answer_tail_len,
        dtype=args.dtype,
        load_in_4bit=(not args.no_4bit),
        n_boot=args.n_boot,
        seed=args.seed,
        out_dir=args.out_dir,
        out_prefix=args.out_prefix,
    )


if __name__ == "__main__":
    main()
