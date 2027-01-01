# Research Suite — Master Index (`Alibi-GP`, `Twin-QD` [Archived] & `LNDI` Diagnostic [Active])

> **Updated:** `2027-01-01`
> **Current Status Summary:** After B200 Go/No-Go runs on `2026-12-31` and a follow-up **Codex Astra 6.3 (`gpt-6.3-astra`) Problem-First Audit** on `2027-01-01`, the repo has **pivoted away from method-first `Twin-QD` and stopped `Alibi-GP`**. The sole active track is the **method-agnostic `LNDI` Problem-First Diagnostic (`Plan v2`)**.

| Track | Target Venue | Status (`2027-01-01`) | Key Evidence | Next Authorized Step |
|---|---|---|---|---|
| **Paper 1: `Alibi-GP`** | GECCO 2027 (`Jan 18 / 25`) | **`HARD NO-GO` (STOPPED)** | `0/4` B200 FP16 configs passed Gate 1 (`I ≈ 0` or negative, `D_min` crosses `0`, zero transfer to `Dream-7B`) — `output/b200_alibi_mech_results.tar.gz` | None (archived) |
| **Paper 2 (Method): `Twin-QD`** | NeurIPS / ICLR / ICML | **`PAUSED` (ARCHIVED)** | B200 `pilot_v3` failed Gate 1 (`3 < 20`), Gate 2 (`0.75× < 2.0×`), and Stage 2 (`Δ = -0.0085 [-0.02897, +0.01021]`) — `output/b200_twin_qd_results.tar.gz` | Keep paused until LNDI problem passes Steps 1–3 |
| **Active: `LNDI` Problem-First Diagnostic (`Plan v2`)** | **ICML / NeurIPS / ICLR** *(weak pure-diagnostic fit for GECCO)* | **`PLAN REVISED` (Astra 6.3 Audit Addressed)** | Problem spec + literature review (`36` verified BibTeX entries) + Plan v2 closing all `P0.1–P0.7` & `P1.1–P1.6` | **Step 0** (`Wall` fix, `Push-T` parity, `PointMaze` gate) → **Step 1 (`50`-pair benchmark first)** |

### Active `LNDI` Problem-First Documentation Pack (`docs/papers/paper2_lndi_diagnostic/`)
| Document | Contents |
|---|---|
| [01_PROBLEM_SPEC_AND_LITERATURE_POSITIONING.md](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/01_PROBLEM_SPEC_AND_LITERATURE_POSITIONING.md) | Method-agnostic LNDI spec (*Preserved vs. Missing Information*), checkpoint weight findings (`Wall` full-rank `10×2`), 4-branch survey incl. `DBC`/`JEPA-Bisim`/`CureWM`/`Q-DIG`/`Q-DEG`/`GAME`/`SCALE`/`2609.05461`/`2609.39235`, formal definitions |
| [02_DIAGNOSTIC_PLAN_V2.md](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/02_DIAGNOSTIC_PLAN_V2.md) | `P0/P1` closure traceability table + gated Steps `0 → 1 → 2 → 3` protocol, exact sample sizes, B200 compute estimates, and strict PASS/PIVOT/STOP rules |
| [03_ASTRA63_AUDIT_20270101.md](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/03_ASTRA63_AUDIT_20270101.md) | Verbatim Codex Astra 6.3 (`gpt-6.3-astra`) read-only audit (`4.5/10` draft → `REVISE, then GO for Step 1 only`) |
| [references_verified.bib](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/references_verified.bib) | `36` verified BibTeX entries (`export.arxiv.org` checked `2026-12-29` and `2027-01-01`; `0` fabricated IDs) |

---

# Historical Record — Dual-Paper Suite (`2026-12-29`, Pre-B200 Runs)

> **Date:** `2026-12-29`
> **Supervised By:** **`Astra 6.3` (`gpt-6.3-astra` via `codex`)** — 2 full independent supervisory rounds (**R1 Full Audit** + **R2 Final Sign-Off Verification**, followed by surgical patch closing all R2 residual items!).
> **Zero Dual-Submission Guarantee:** Paper 1 and Paper 2 share **zero** backbones, **zero** datasets, **zero** algorithms, **zero** figures, and **zero** manuscripts. They run in **separate virtual environments** (`diffu_venv` vs `jepa_venv`) and separate GPU allocations (never touching `textsum`!).

---

## 1. Two Independent Paper Documentation Packs

### 📄 Paper 1 — **`Alibi-GP`** *(Target: `GECCO 2027`, GP / EML Track, `Jan 18` Abstract / `Jan 25` Full Paper)*
*Working Title:* **Breaking Epistatic Alibis: Evolving Gated Bidirectional Graph-Intervention Programs for Diffusion Language Models**

| Document | Contents |
|---|---|
| [01_LITERATURE_REVIEW_AND_POSITIONING.md](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/01_LITERATURE_REVIEW_AND_POSITIONING.md) | 5-theme review (incl. `DiVR 2611.17320`, `CoDR 2610.08833`, `DARD 2608.26574`, `LOCKR 2609.27220`, `HEX 2510.05040`, `Reveal Policies 2612.37904`), 9-col positioning matrix, 6-attack preemption playbook |
| [02_MOTIVATION_THEORY_AND_ANALYSIS.md](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md) | Pairwise-disjoint matched-placebo 2×2 interaction (`linear_sum_assignment`), Prop 1 (threshold confounding, range `[-2,+2]`), directional $D_{A\leftarrow B}$ & anti-Simpson's-paradox $\bar{D}_{\min}$, Regression-Tax Inequality |
| [03_PROPOSED_METHOD_AND_SCOPE.md](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md) | Locked 8-page ACM `sigconf` scope, Stage 0 (`5` backend/hook fixes), bidirectional sparse graph $\mathcal{G}(x)$, **closed total safe BNF grammar**, `Alibi-GP` Alg 1 (`NSGA-II` + Down-Sampled $\varepsilon$-Lexicase + parent re-eval accounting) |
| [04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md) | Disjoint splits (`N=2,200` confirmation, **`86.3%` power @ Holm `α=0.01`**), Fake-EA & Dec-2026 baseline matrix, dependency-ordered Stage 0 → 48h pilot (`~61.6k` repairs) → 27-day GECCO schedule + compliance checklist |
| [references_verified.bib](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/references_verified.bib) | Verified arXiv/proceedings BibTeX (33 entries; 0 placeholders, 0 fabricated IDs; 11 `and others` marked for camera-ready expansion) |
| [05_ASTRA63_AUDIT_R1.md](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/05_ASTRA63_AUDIT_R1.md) | `Astra 6.3` R1 Audit (`4.5/10` — caught `DiVR`/`CoDR`/`DARD`, 9 P0s, 8 P1s — all addressed!) |
| [06_ASTRA63_FINAL_SIGNOFF.md](file:///home/tuantb/gecco2027/docs/papers/paper1_alibi_gp/06_ASTRA63_FINAL_SIGNOFF.md) | `Astra 6.3` R2 Sign-Off (`7.5/10` — `0` OPEN; residual `R2.1–R2.5` & grammar/caliper items subsequently patched!) |

### 📄 Paper 2 — **`Twin-QD`** *(Target: `NeurIPS / ICLR / ICML 2028`, 8-page portable core)*
*Working Title:* **Exposing and Navigating Latent Blind Spots: Coevolutionary Decision-Incompatibility Illumination and Bifurcation-Aware Planning for JEPA World Models**

| Document | Contents |
|---|---|
| [01_LITERATURE_REVIEW_AND_POSITIONING.md](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/01_LITERATURE_REVIEW_AND_POSITIONING.md) | 5-theme review (incl. `DINO-WM 2411.04983`, `V-JEPA 2 2506.09985`, `LeWM 2603.19312`, `Round-Trip 2611.27124`, `Stall 2612.37206`, `EKR 2611.22470`, `Measuring Planner 2611.41001`, `Abel et al. 1701.04113`, `Fontaine & Nikolaidis 2012.04283`), 9-col matrix, 6-attack playbook |
| [02_MOTIVATION_THEORY_AND_ANALYSIS.md](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md) | Post-hoc Mechanisms A/B/C, signed Definition 1 Witness (calibrated $\tau_0, \epsilon_{\text{pred}}$), Open-Loop $\mathcal{R}_{\text{shared}}$ & Closed-Loop $\mathcal{R}_{\text{first}}$, Prop 1 Impossibility (disjoint optima $A_1^*\cap A_2^*=\varnothing$) |
| [03_PROPOSED_METHOD_AND_SCOPE.md](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md) | Locked 8-page portable scope, Stage 1 (`CMA-MAE` 2-pop coevolution, non-circular HoF, orientation canonicalization, hard confirmation predicates) + Stage 2 (horizon-matched $r_i(b_t)=\operatorname{clip}(V_i-Q_i(b_t),0,1)$ risk head + safe waypoint switching + 4-condition history controls) |
| [04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md) | Verified `DINO-WM` Table 11 interfaces (`Push-T/PointMaze`: `k=3, F=5`; `Wall`: `k=1, F=5`; `Rope`: separate `k=1, F=1` gate), strict `Set A/B/C` isolation, 2-pop atomic budget (`312 A + 313 B`), separate 5-column compute accounting, parallel schedule |
| [references_verified.bib](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/references_verified.bib) | Verified arXiv/proceedings BibTeX (25 entries; upgraded `DINO-WM` ICML'25, `CMA-ME` GECCO'20, `CMA-MAE` GECCO'23; added `LeWM`, `Abel 2017`, `Fontaine 2020`) |
| [05_ASTRA63_AUDIT_R1.md](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/05_ASTRA63_AUDIT_R1.md) | `Astra 6.3` R1 Audit (`4.0/10` — caught 9 P0s, 9 P1s incl. `Rope` frameskip `1`, `min(J_1,J_2)` regret mismatch, `Set C` leakage — all addressed!) |
| [06_ASTRA63_FINAL_SIGNOFF.md](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/06_ASTRA63_FINAL_SIGNOFF.md) | `Astra 6.3` R2 Sign-Off (`7.0/10` — `0` OPEN; residual `N1–N4` & `r_i(b_t)` horizon mismatch subsequently patched!) |

---

## 2. Astra 6.3 Supervision Progression

| Paper | Target | R1 Audit Score | R2 Sign-Off Score | Open Blockers | Immediate Authorized Next Step |
|---|---|---:|---:|---:|---|
| **Paper 1: `Alibi-GP`** | **GECCO 2027** (`Jan 18 / 25`) | `4.5 / 10` | **`7.5 / 10`** *(+ post-R2 patches applied!)* | `0 OPEN` | **Stage 0** (`dllm_backend.py` 5 repairs + measured repairs/s) → **48h Go/No-Go Pilot** (`diffu_venv`) |
| **Paper 2: `Twin-QD`** | **NeurIPS / ICLR / ICML 2028** *(8p portable)* | `4.0 / 10` | **`7.0 / 10`** *(+ post-R2 patches applied!)* | `0 OPEN` | **16h Bring-Up** (`jepa_venv`, official `DINO-WM` `Push-T`/`Wall`/`PointMaze`) → **48h `Set B` Pilot** |

---

## 3. Parallel Compute Isolation Rules
- **Track 1 (`Alibi-GP`):** Uses existing `diffu_venv` + local `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B` caches on GPU pool A.
- **Track 2 (`Twin-QD`):** Uses **new isolated `jepa_venv`** + official `DINO-WM` downloads on GPU pool B.
- **Hard Guardrail:** **NEVER** modify `diffu_venv` from Track 2, **NEVER** touch the `textsum` tmux session, and **NEVER** run pilot decisions on locked test splits (`GSM8K-test` confirmation / `Set C`).
