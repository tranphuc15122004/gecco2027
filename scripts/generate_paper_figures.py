# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "pymupdf>=1.24",
# ]
# ///
"""Generate 4 publication-grade ACM vector PDF figures for GECCO 2027 (MO-EvoTeam)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Publication-grade ACM sigconf styling (colorblind-safe Okabe-Ito palette).
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

COLORS = {
    "mo": "#0072B2",       # blue
    "mo_u": "#56B4E9",     # sky blue
    "dpp": "#D55E00",      # vermilion
    "gdiv": "#009E73",     # bluish green
    "rp": "#CC79A7",       # reddish purple
    "sw": "#E69F00",       # orange
    "ose": "#7F7F7F",      # gray
    "ose_t": "#444444",    # dark gray
    "topk": "#8C564B",     # brown
    "remdm": "#9467BD",    # purple
    "eb": "#17BECF",       # cyan
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _short_policy_label(name: str) -> str:
    parts = name.split("__")
    if len(parts) != 3:
        return name
    p_map = {"uniform": "Unif", "ltr": "LTR", "center_out": "Ctr", "second_half": "2ndH", "rtl": "RTL", "edges_in": "Edg"}
    m_map = {"confidence": "Conf", "margin": "Marg", "neg_entropy": "NegE"}
    t_map = {"t00": "t0", "t25": "t.25", "t40": "t.40"}
    return f"{p_map.get(parts[0], parts[0])}·{m_map.get(parts[1], parts[1])}·{t_map.get(parts[2], parts[2])}"


def _load_bank_prefer_m24(banks_dir: Path, mt: str, dom: str) -> dict[str, Any] | None:
    """Load plain M=24 bank, or slice first 24 policies from _m48 bank (for B200 FP16/BF16 layout)."""
    b = _load_json(banks_dir / f"bank_{mt}_{dom}.json")
    if b is not None:
        return b
    b48 = _load_json(banks_dir / f"bank_{mt}_{dom}_m48.json")
    if b48 is None:
        return None
    out = dict(b48)
    out["policies"] = list(b48["policies"][:24])
    out["corr_mat"] = [row[:24] for row in b48["corr_mat"]]
    out["ans_mat"] = [row[:24] for row in b48["ans_mat"]]
    return out


def _wilson_ci(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    k = round(p * n)
    ph = k / float(n)
    denom = 1.0 + z * z / n
    center = (ph + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((ph * (1.0 - ph) / n) + (z * z / (4.0 * n * n)))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def fig1_order_landscape(banks_dir: Path, out_dir: Path) -> Path:
    """Fig 1: (a) M=24 policy accuracy heatmap (2 models x 3 domains); (b) wrong-answer collision matrix."""
    domains = ["sudoku_hard", "countdown3", "gsm8k"]
    d_labels = ["4×4 Sud.", "CD-3", "GSM8K"]
    cols = []
    col_labels = []
    policies = None
    dtype_lbl = ""

    for mt, m_lbl in (("llada", "LLaDA"), ("dream", "Dream")):
        for dom, dl in zip(domains, d_labels):
            b = _load_bank_prefer_m24(banks_dir, mt, dom)
            if b is None:
                continue
            policies = b["policies"]
            dtype_lbl = str(b.get("dtype", "")).upper()
            c = np.asarray(b["corr_mat"], dtype=np.float64)
            cols.append(c.mean(axis=0))
            col_labels.append(f"{m_lbl}\n{dl}")

    if not cols or policies is None:
        raise FileNotFoundError(f"No bank_*.json or bank_*_m48.json found in {banks_dir}")

    mat = np.stack(cols, axis=1)  # (24, 6)
    # Sort rows by mean accuracy across all 6 columns for clean visual structure.
    order = np.argsort(-mat.mean(axis=1))
    mat_s = mat[order]
    y_lbls = [_short_policy_label(policies[i]["policy_name"]) for i in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.65), gridspec_kw={"width_ratios": [1.18, 1.0]})

    im1 = ax1.imshow(mat_s, aspect="auto", cmap="viridis", vmin=0.0, vmax=0.80)
    ax1.set_xticks(range(len(col_labels)))
    ax1.set_xticklabels(col_labels, fontsize=5.9)
    ax1.set_yticks(range(len(y_lbls)))
    ax1.set_yticklabels(y_lbls, fontsize=5.6)
    ax1.set_title(f"(a) Policy Accuracy ({dtype_lbl}, M=24)" if dtype_lbl else "(a) Policy Accuracy Across Models & Domains")
    for r in range(mat_s.shape[0]):
        for c_i in range(mat_s.shape[1]):
            val = mat_s[r, c_i]
            tc = "black" if val > 0.48 else "white"
            ax1.text(c_i, r, f"{val:.2f}", ha="center", va="center", fontsize=4.7, color=tc)
    # Highlight the 0.78 -> 0.00 inversion row (center_out__margin__t00)
    inv_idx = next((idx for idx, oi in enumerate(order) if policies[oi]["policy_name"] == "center_out__margin__t00"), None)
    if inv_idx is not None:
        rect = mpl.patches.Rectangle((-0.49, inv_idx - 0.49), len(col_labels) - 0.02, 0.98,
                                     linewidth=1.2, edgecolor="#FF3B30", facecolor="none")
        ax1.add_patch(rect)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.042, pad=0.02)
    cb1.set_label("Accuracy", fontsize=7.0)
    cb1.ax.tick_params(labelsize=6.5)

    # Panel (b): Unconditional wrong-answer collision Gram W (including __INVALID__) on LLaDA 4x4 Sudoku
    b_ll = [_load_bank_prefer_m24(banks_dir, "llada", d) for d in domains]
    corr_all = np.vstack([np.asarray(b["corr_mat"], dtype=np.int32) for b in b_ll if b])
    ans_all = []
    for b in b_ll:
        if b:
            ans_all.extend(b["ans_mat"])
    n_t, m_p = corr_all.shape
    w_mat = np.zeros((m_p, m_p), dtype=np.float64)
    for a in range(m_p):
        for b_i in range(a, m_p):
            cnt = 0
            denom = 0
            for i in range(n_t):
                if corr_all[i, a] == 0 and corr_all[i, b_i] == 0 and ans_all[i][a] != "__INVALID__" and ans_all[i][b_i] != "__INVALID__":
                    denom += 1
                    if ans_all[i][a] == ans_all[i][b_i]:
                        cnt += 1
            val = cnt / float(denom) if denom > 0 else 0.0
            w_mat[a, b_i] = val
            w_mat[b_i, a] = val
    w_s = w_mat[np.ix_(order, order)]
    im2 = ax2.imshow(w_s, aspect="auto", cmap="magma", vmin=0.0, vmax=0.85)
    ax2.set_title("(b) Wrong-Answer Collision Rate (LLaDA)")
    ticks = list(range(0, m_p, 4))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([y_lbls[t] for t in ticks], rotation=45, ha="right", fontsize=5.8)
    ax2.set_yticks(ticks)
    ax2.set_yticklabels([y_lbls[t] for t in ticks], fontsize=5.8)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.042, pad=0.02)
    cb2.set_label(r"$P(\hat{y}_a=\hat{y}_b \mid \mathrm{both\ wrong})$", fontsize=6.8)
    cb2.ax.tick_params(labelsize=6.5)

    plt.tight_layout(w_pad=1.6)
    out = out_dir / "fig1_order_landscape.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_pareto_and_ecm(v3_dir: Path, out_dir: Path) -> Path:
    """Fig 2: Fair 5-fold OOF (Pass@4, Vote@4) trade-off & OSE scaling curve for LLaDA & Dream."""
    d48 = _load_json(v3_dir / "full_results_m48.json")
    d24 = _load_json(v3_dir / "full_results_m24.json")
    src = d48 if d48 else d24
    tag = "M=48" if d48 else "M=24"
    if src is None:
        raise FileNotFoundError("Missing full_results_m24.json / full_results_m48.json")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=False)
    for ax, mt, title in zip(axes, ("llada", "dream"), (f"(a) LLaDA-8B ({tag}, 5-Fold CV)", f"(b) Dream-7B ({tag}, 5-Fold CV)")):
        c4 = src[mt]["cv5_k4"]
        ms = c4["methods"]
        # OSE scaling curve
        ose_c = c4["ose_scaling_curve"]
        ks = sorted(int(k) for k in ose_c)
        ox = [ose_c[str(k)]["pass_at_k"] for k in ks]
        oy = [ose_c[str(k)]["vote_at_k"] for k in ks]
        ax.plot(ox, oy, "-o", color=COLORS["ose"], lw=1.3, ms=4.5, label="OSE scaling (K=2..12)", zorder=2)
        for k_v, x, y in zip(ks, ox, oy):
            ax.annotate(f"K={k_v}", (x, y), xytext=(3, -7 if k_v == 4 else 3), textcoords="offset points", fontsize=5.8, color="#555555")

        # Key K=4 methods
        pts = [
            ("mo_evoteam_k4_knee", "MO-EvoTeam (Knee)", COLORS["mo"], "D", 55),
            ("mo_evoteam_k4_vote", "MO-EvoTeam (Vote)", COLORS["mo_u"], "^", 48),
            ("exact_pf_k4_knee", "Exact-PF (Knee)", "#003F6B", "*", 65),
            ("dpp_k4", "k-DPP", COLORS["dpp"], "s", 40),
            ("greedy_submod_k4", "Greedy-Submod", COLORS["gdiv"], "v", 40),
            ("random_pareto_k4_knee", "Random-Pareto", COLORS["rp"], "P", 42),
            ("scalarized_sweep_k4_knee", "Scalarized-Sweep", COLORS["sw"], "X", 40),
            ("ose_tuned_k4", "OSE-Tuned (K=4)", COLORS["ose_t"], "o", 40),
            ("remdm_k4", "ReMDM (K=4)", COLORS["remdm"], "h", 40),
            ("eb_sampler_k4", "EB-Sampler (K=4)", COLORS["eb"], "p", 40),
            ("topk_indiv_k4", "Top-K", COLORS["topk"], "<", 36),
        ]
        # Connect MO Cov-Knee-Vote if present
        m_tri = [ms[k] for k in ("mo_evoteam_k4_cov", "mo_evoteam_k4_knee", "mo_evoteam_k4_vote") if k in ms]
        if len(m_tri) >= 2:
            m_tri_s = sorted(m_tri, key=lambda r: r["pass_mean"])
            ax.plot([r["pass_mean"] for r in m_tri_s], [r["vote_mean"] for r in m_tri_s], "--", color=COLORS["mo"], lw=1.0, alpha=0.8, zorder=3)

        for key, lbl, col, mk, sz in pts:
            if key not in ms:
                continue
            r = ms[key]
            ax.scatter([r["pass_mean"]], [r["vote_mean"]], s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.4, label=lbl, zorder=4)

        ax.set_xlabel(r"Out-of-Fold $\mathrm{Pass}@4$ (verifier-assisted)")
        ax.set_ylabel(r"Out-of-Fold $\mathrm{Vote}@4$ (verifier-free)")
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.14), columnspacing=1.0, handletextpad=0.35)
    plt.tight_layout(w_pad=1.5)
    out = out_dir / "fig2_pareto_geometry.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_convergence_and_scaling(v3_dir: Path, out_dir: Path) -> Path:
    """Fig 3: (a) Anytime train HV convergence vs evals (NSGA-II vs Random-Pareto); (b) Fair HV3 comparison."""
    d24 = _load_json(v3_dir / "full_results_m24.json")
    d48 = _load_json(v3_dir / "full_results_m48.json")
    src = d48 if d48 else d24
    if src is None:
        raise FileNotFoundError("Missing v3 results")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    # Panel (a): Convergence trace
    for mt, ls, col_mo, col_rp in (("llada", "-", COLORS["mo"], COLORS["rp"]), ("dream", "--", COLORS["dpp"], COLORS["sw"])):
        c4 = src[mt]["cv5_k4"]
        tr_mo = c4.get("sample_trace_mo") or []
        tr_rp = c4.get("sample_trace_rp") or []
        if tr_mo:
            ax1.plot([p[0] for p in tr_mo], [p[1] for p in tr_mo], ls=ls, color=col_mo, lw=1.5, marker="o", ms=2.5, label=f"MO-NSGA2 ({mt.upper()})")
        if tr_rp:
            ax1.plot([p[0] for p in tr_rp], [p[1] for p in tr_rp], ls=ls, color=col_rp, lw=1.1, marker="s", ms=2.2, alpha=0.85, label=f"Random-Pareto ({mt.upper()})")
    ax1.set_xlabel("Unique Candidate Evaluations (Train)")
    ax1.set_ylabel("Train 2D Hypervolume")
    ax1.set_title("(a) Anytime Convergence vs. Eval Budget" + (" (M=48)" if d48 else " (M=24)"))
    ax1.grid(alpha=0.25, linestyle="--", linewidth=0.5)
    ax1.legend(frameon=False, fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.56))

    # Panel (b): Fair 3-Point Test HV3 bar chart across key methods
    order_keys = [
        ("mo_evoteam_k4_knee", "MO-v3"),
        ("random_pareto_k4_knee", "Rand-PF"),
        ("scalarized_sweep_k4_knee", "Scal-Swp"),
        ("dpp_k4", "k-DPP"),
        ("greedy_submod_k4", "GDiv"),
        ("mo_v1_legacy_k4_knee", "MO-v1"),
        ("ose_tuned_k4", "OSE-Tun"),
        ("remdm_k4", "ReMDM"),
        ("eb_sampler_k4", "EB-Samp"),
        ("ose_k4", "OSE-K4"),
    ]
    present = [(k, lbl) for k, lbl in order_keys if k in src["llada"]["cv5_k4"]["methods"]]
    x = np.arange(len(present))
    w = 0.36
    ll_vals = [src["llada"]["cv5_k4"]["methods"][k]["hv3"] for k, _ in present]
    dr_vals = [src["dream"]["cv5_k4"]["methods"][k]["hv3"] for k, _ in present]
    b1 = ax2.bar(x - w / 2, ll_vals, w, color=COLORS["mo"], label="LLaDA-8B")
    b2 = ax2.bar(x + w / 2, dr_vals, w, color=COLORS["dpp"], label="Dream-7B")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in present], rotation=20, ha="right", fontsize=6.8)
    ax2.set_ylabel(r"Fair 3-Point Test $\mathrm{HV}_3$")
    ax2.set_title(r"(b) Cardinality-Matched Test $\mathrm{HV}_3$ (5-Fold CV)")
    ax2.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax2.legend(frameon=False, fontsize=6.5, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=4.8, rotation=90)
    ax2.set_ylim(0, max(max(ll_vals), max(dr_vals)) + 0.14)
    ax2.legend(frameon=False, fontsize=6.4, loc="upper right", ncol=2)

    plt.tight_layout(w_pad=1.6)
    out = out_dir / "fig3_convergence_scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_transfer_and_confirmatory(v3_dir: Path, out_dir: Path) -> Path:
    """Fig 4: (a) Cross-model zero-shot Vote@4 w/ 95% Wilson CIs; (b) Confirmatory held-out or LODO Vote@4."""
    d48 = _load_json(v3_dir / "full_results_m48.json")
    d24 = _load_json(v3_dir / "full_results_m24.json")
    conf = _load_json(v3_dir / "confirmatory_results.json")
    src = d48 if d48 else d24
    if src is None:
        raise FileNotFoundError("Missing v3 results")

    xm = src.get("cross_model", {})
    methods = [
        ("mo_evoteam_knee", "MO-v3", COLORS["mo"]),
        ("dpp", "k-DPP", COLORS["dpp"]),
        ("greedy_submod", "GDiv", COLORS["gdiv"]),
        ("topk_indiv", "Top-K", COLORS["topk"]),
        ("antithetic", "Anti.", COLORS["sw"]),
        ("ose_k4", "OSE-K4", COLORS["ose"]),
    ]
    conf_methods = methods + [
        ("ose_tuned_k4", "OSE-Tuned", COLORS["ose_t"]),
        ("remdm_k4", "ReMDM", COLORS["remdm"]),
        ("eb_sampler_k4", "EB-Samp.", COLORS["eb"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    dirs = [k for k in ("llada_to_dream", "dream_to_llada") if k in xm]
    x = np.arange(len(dirs))
    mw = 0.80 / len(methods)
    for mi, (mk, ml, col) in enumerate(methods):
        vals, lo_e, hi_e = [], [], []
        for dk in dirs:
            r = xm[dk]["methods"][mk]
            v = r["vote"]
            ci = r.get("wilson_vote_95") or _wilson_ci(v, int(xm[dk].get("n_target_tasks", 150)))
            vals.append(v); lo_e.append(max(0.0, v - ci[0])); hi_e.append(max(0.0, ci[1] - v))
        ax1.bar(x + (mi - (len(methods) - 1) / 2) * mw, vals, mw * 0.92, yerr=[lo_e, hi_e],
                capsize=1.8, error_kw={"lw": 0.6}, color=col, label=ml)
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.replace("_to_", " → ").upper() for d in dirs], fontsize=7.2)
    ax1.set_ylabel(r"Zero-Shot $\mathrm{Vote}@4$ (95% Wilson CI)")
    ax1.set_title("(a) Zero-Shot Cross-Model Transfer")
    ax1.set_ylim(0.0, 0.80)
    ax1.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)

    # Panel (b): Confirmatory disjoint held-out set if available
    legend_handles, legend_labels = ax1.get_legend_handles_labels()
    if conf:
        c_keys = [m for m in ("llada", "dream") if m in conf]
        active_cm = [(mk, ml, col) for mk, ml, col in conf_methods if all(mk in conf[m]["methods"] for m in c_keys)]
        xc = np.arange(len(c_keys))
        mcw = 0.84 / max(1, len(active_cm))
        known_labels = set(legend_labels)
        for mi, (mk, ml, col) in enumerate(active_cm):
            vals, lo_e, hi_e = [], [], []
            for m_k in c_keys:
                r = conf[m_k]["methods"][mk]
                v = r["vote"]
                ci = r.get("wilson_vote_95") or _wilson_ci(v, int(conf[m_k].get("n_target_tasks", 150)))
                vals.append(v); lo_e.append(max(0.0, v - ci[0])); hi_e.append(max(0.0, ci[1] - v))
            bars = ax2.bar(xc + (mi - (len(active_cm) - 1) / 2) * mcw, vals, mcw * 0.92, yerr=[lo_e, hi_e],
                           capsize=1.5, error_kw={"lw": 0.55}, color=col, label=(ml if ml not in known_labels else None))
            if ml not in known_labels:
                legend_handles.append(bars[0])
                legend_labels.append(ml)
                known_labels.add(ml)
        ax2.set_xticks(xc)
        ax2.set_xticklabels([f"{m.upper()}\n(Unseen N={conf[m]['n_target_tasks']})" for m in c_keys], fontsize=7.2)
        ax2.set_ylabel(r"Confirmatory $\mathrm{Vote}@4$ (95% Wilson CI)")
        ax2.set_title("(b) Untouched Confirmatory Test Set")
    else:
        ax2.text(0.5, 0.5, "Pending confirmatory\n(run with --run-confirmatory)", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("(b) Untouched Confirmatory Test Set")
    ax2.set_ylim(0.0, 0.82)
    ax2.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)

    fig.legend(legend_handles, legend_labels, loc="lower center", ncol=min(len(legend_labels), 9), frameon=False, bbox_to_anchor=(0.5, -0.09), fontsize=6.2, columnspacing=0.9, handletextpad=0.35)
    plt.tight_layout(w_pad=1.6)
    out = out_dir / "fig4_transfer_confirmatory.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def render_previews(pdf_paths: list[Path], preview_dir: Path) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    for p in pdf_paths:
        doc = fitz.open(p)
        pix = doc[0].get_pixmap(dpi=180)
        pix.save(str(preview_dir / f"{p.stem}.png"))
        doc.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks-dir", default="output/paper_d2/banks")
    ap.add_argument("--v3-dir", default="output/paper_d2/v3_final")
    ap.add_argument("--out-dir", default="paper/figures")
    ap.add_argument("--preview-dir", default="output/paper_d2/fig_previews")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdfs = [
        fig1_order_landscape(Path(args.banks_dir), out_dir),
        fig2_pareto_and_ecm(Path(args.v3_dir), out_dir),
        fig3_convergence_and_scaling(Path(args.v3_dir), out_dir),
        fig4_transfer_and_confirmatory(Path(args.v3_dir), out_dir),
    ]
    render_previews(pdfs, Path(args.preview_dir))
    for p in pdfs:
        print("WROTE", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
