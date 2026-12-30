# Frontier EA × Modern AI Research Proposals (`GECCO 2027` & `ICML / NeurIPS / ICLR`)

> **2-Round Multi-Agent Ideation & Adversarial Cross-Examination Provenance (`2026-12-29`):**
> - **Brief (37 verified live `export.arxiv.org` papers across `dLLM`, `JEPA`, `Flow Matching`, `Looped LLMs`, `InferOpt`):** [frontier_ea_ideation_brief.md](file:///home/tuantb/gecco2027/docs/debates/frontier_ea_ideation_brief.md)
> - **Round 1 (Independent Divergent Ideation):** [frontier_r1_neon.md](file:///home/tuantb/gecco2027/docs/debates/frontier_r1_neon.md) (`Gemini Neon High`) · [frontier_r1_astra63.md](file:///home/tuantb/gecco2027/docs/debates/frontier_r1_astra63.md) (`Astra 6.3`)
> - **Round 2 (Ruthless Adversarial Cross-Examination):** [frontier_r2_neon.md](file:///home/tuantb/gecco2027/docs/debates/frontier_r2_neon.md) (`Gemini Neon High`) · [frontier_r2_astra63.md](file:///home/tuantb/gecco2027/docs/debates/frontier_r2_astra63.md) (`Astra 6.3`)
> - *Disclaimer:* All scores, compute estimates, and Go/No-Go thresholds below are prospective judgments grounded strictly in verified arXiv abstracts and measured repo throughput (`45,600` historical FP16 dLLM rollouts / `68 min` on `1× B200` via `6× MPS`). No GPU experiments were run during ideation. *No dual submission:* Winner #1 targets **GECCO 2027**; Winner #2 is a **separate post-GECCO ICML/NeurIPS/ICLR manuscript**.

---

## 1. Full Unified Scorecard (Round-2 Post-Autopsy — `Astra 6.3` / `Gemini Neon High`)

*(Scale `1–10`; for **Collision Risk**, lower = better. Format: `Astra / Neon`.)*

| Proposal / Fused Hybrid | Frontier | Novelty | Wow Factor | EA Indisp. | 27d GECCO Feas. | ML Cross-Appeal | Collision Risk ↓ | **Overall GECCO** | **Overall ML** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Astra #1: *The Alibi Effect* | dLLM × STGP | 8.5 / 8.5 | 8.9 / 8.5 | 7.4 / 7.5 | 8.1 / 7.4 | 8.1 / 7.5 | 6.5 / 5.5 | 7.7 / 7.7 | 7.8 / 7.4 |
| Neon #1: *CaRe-GP* | dLLM × STGP | 7.6 / 7.5 | 7.8 / 7.4 | 8.6 / 8.0 | 7.0 / 7.8 | 7.6 / 6.9 | 7.5 / 6.5 | 7.4 / 7.5 | 7.2 / 6.9 |
| **🏆 Winner #1: `Alibi-GP` (Fusion A)** | **dLLM × STGP** | **9.0 / 8.8** | **9.2 / 9.0** | **9.1 / 8.9** | **8.5 / 9.2** | **8.7 / 8.4** | **4.9 / 3.0** | **8.7 / 9.0** | **8.4 / 8.4** |
| Astra #2: *False Twins* | JEPA × Coev | 9.0 / 9.2 | 9.4 / 9.2 | 8.2 / 8.0 | 5.1 / 4.5 | 9.5 / 8.3 | 4.8 / 3.5 | 6.7 / 5.7 | 8.5 / 8.2 |
| Neon #2: *Co-CMA-MAE* | JEPA × QD | 7.8 / 8.1 | 8.6 / 7.8 | 8.3 / 8.6 | 4.9 / 5.8 | 8.8 / 7.4 | 7.2 / 5.0 | 6.4 / 6.7 | 7.7 / 7.4 |
| **🏆 Winner #2: `Twin-QD` (Fusion B)** | **JEPA × Coev-QD** | **9.5 / 9.4** | **9.7 / 9.5** | **9.2 / 9.3** | **5.8 / 5.5** | **9.7 / 9.3** | **3.9 / 2.5** | **7.2 / 7.2** | **9.2 / 9.3** |
| Astra #3: *Evolution Without Bias* | Flow × GP | 8.3 / 7.8 | 8.5 / 6.8 | 6.7 / 5.2 | 5.6 / 5.0 | 8.4 / 6.5 | 6.1 / 6.8 | 6.5 / 5.4 | 7.6 / 6.3 |
| Neon #3: *Shell-Evo* | Flow × GA | 8.4 / 8.0 | 9.0 / 7.8 | 8.8 / 7.5 | 4.3 / 6.0 | 8.5 / 7.4 | 5.9 / 6.0 | 5.8 / 6.6 | 6.7 / 7.3 |
| Hybrid C: *Spatial Gaussian Coupling GP* | Flow × GP | 8.8 / 8.4 | 8.7 / 8.1 | 7.8 / 8.2 | 5.4 / 5.8 | 8.8 / 8.1 | 5.1 / 5.2 | 7.0 / 6.8 | 8.1 / 7.9 |

**Remarkable Independent Convergence:** Both models independently picked the **exact same 3 frontiers** (and independently skipped **Looped LLMs** due to zero cached checkpoints + the exploding Dec-2026 wave `2612.44397`, `2612.33405`, `2612.43564`, `2612.35043`, `2612.44395`), converged on the **exact same #1 GECCO winner (`Alibi-GP`: `8.7–9.0 / 10`)**, and converged on the **exact same #1 ML flagship (`Twin-QD`: `9.2–9.3 / 10`)**.

---

## 2. Round-2 Autopsy: Critical Flaws Caught Before Wasting GPU Hours

| Solo Proposal | Fatal Flaw Caught in Cross-Examination | How It Was Killed / Fixed |
|---|---|---|
| **Neon #1: `CaRe-GP`** | (1) Bogus *"FlashAttention-compatible"* claim (`head_dim` caps at 256, not 4096); (2) wrong indexing/masking in `softmax(HH^T/τ)⊙1_{j<i}`; (3) **AR causal bias** on bidirectional dLLMs; (4) unstable 3-tree recurrent `M_t` + 50% hidden probe cost. | Replaced with **single-shot cached bidirectional sparse graph** at checkpoint $t_{\text{chk}}$; zero FlashAttention claim; zero unstable recurrent `M_t`. |
| **Astra #1: *The Alibi Effect*** | (1) Partition-identifiability gap (deployment used `A∪B`, giving zero selection pressure for coalition structure); (2) **`0.5^4 = 6.25%` stochastic null** near 10% threshold & additive-threshold confounding; (3) **missing abstention gate** causes lethal correct-to-wrong regression tax; (4) rigid `6+6` math-only primitives (`SameNumber`). | Added **evolved Abstention Gate $\mathcal{T}_{\text{gate}}$**, **directional cross-reconstruction test $\Delta_{\text{alibi}}$**, **4-arm matched-placebo interaction $I$**, variable-size domain-general graph primitives. |
| **Neon #2: `Co-CMA-MAE`** | (1) **Smooth-mirage blindness**: state-independent $\Sigma_{\text{err}}$ latent parasites cannot detect flat, confidently wrong predictor errors; (2) detour ratio is NOT a homotopy invariant; (3) multiplicative host×parasite cost (`~1.64M` predictor transitions/call). | Replaced latent parasites with **real-physics grounded `Twin-QD` witnesses distilled into $R_{\text{twin}}(z_t, a_t)$** + state-conditioned feasibility check. |
| **Astra #2: *False Twins*** | (1) **Quasistatic Markov vacuity** on `Push-T` (with full $k$-frame context, hidden momentum doesn't exist!); (2) physical divergence $\not\Rightarrow$ **decision reversal**; (3) `~45M` ViT frame encodings (`100–220h`!). | Split **Regime A (Spatial/Contact Aliasing)** vs **Regime B (Temporal/Hysteresis)**; required **strict decision-reversal preference witness** $J_1(u)-J_1(v)\ge\gamma, J_2(v)-J_2(u)\ge\gamma$; anchor-prefix latent pre-filtering cuts ViT encodings $>10\times$. |
| **Neon #3: `Shell-Evo`** | **Mathematically FALSE `Mask-SLERP` invariant** (both Astra & Neon proved counterexample: with $A=(U,V), B=(U,-V), M=(1/2,0)$, variance jumps $+33\%$ / collapses $-33\%$ and $\|C\|^2=3\ne 2$!); plus NFE accounting bug (`64` images at 4-step = `256` NFEs, not `64`). | **Deferred** (global DiT attention bleed + detector Goodharting + uncached downloads). |
| **Astra #3: *Evolution Without Bias*** | Hard mathematical ceiling $\Delta_{\max}=\min(p^2, (1-p)^2)$ (only `1.0 pp` at $p=0.10$ or $0.90$!); isotropic high-D Gaussian curse means `-Z` + radial reversal captures ~90% on unseen classes. | **Deferred** (low ROI vs `Alibi-GP` and `Twin-QD`; collides conceptually with `DAST 2609.33038` & `QuasiMoTTo 2607.01179`). |

---

## 3. 🏆 Winner #1 for `GECCO 2027` (27-Day Sprint): **`Alibi-GP`**

**Working Title:** *Breaking Epistatic Alibis: Evolving Gated Bidirectional Graph-Intervention Programs for Diffusion Language Models*
**Predicted Scores:** **`GECCO 2027`: `8.7–9.0 / 10`** (GP / EML Track — Clear Accept / Best-Paper Contender) · **`ICML/NeurIPS/ICLR` Appeal: `8.4 / 10`**
**Asset Readiness:** **100% LOCALLY CACHED** on B200 (`LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32` — **ZERO download risk!**).

### 3.1 Core Scientific Phenomenon & Hypothesis
Pointwise remaskers (`ReMDM` `2503.00307`, `R²D` `2610.30744`, `Frequency-Aware Remasking` `2611.10486`) and local drift triggers (`LOCKR` `2609.27220`) fail on a distinct failure mode: **Bidirectional Epistatic Alibis** — incorrect reasoning survives single-token/local remasking because multiple tokens distributed across the bidirectional token graph **mutually reconstruct** one another whenever any single member is removed. **Evolutionary program synthesis (STGP)** discovers compact, interpretable, transferable *graph-intervention algorithms* that detect when to intervene and jointly dissolve interacting error coalitions — **completely offline** (one program executed once at deployment, **zero per-prompt evolution at test time**).

### 3.2 Exact Fused Architecture (Clean, Stable, Fast)
1. **Stage A — Frozen Draft Cache + Domain-General Bidirectional Token Graph $\mathcal{G}(x)$:**
   - First fix the 4 verified bugs in `src/pilots/idea_d/dllm_backend.py` (`OSE` rank-noise `2612.30508`, `ReMDM` realized remasks `>0`, `EB-Sampler` Eq. 2 `2505.24857`, and **true stochastic token-temperature sampling** replacing argmax).
   - Explicitly separate **Discovery Train (`GSM8K-train`, `MATH-train`, `Countdown/Sudoku`)**, **Dev**, and **Untouched Confirmation (`GSM8K-test`, `MATH-500`, `Countdown`, plus `HumanEval/MBPP` code transfer)**.
   - Cache draft trajectory node features once: confidence $p_i$, margin $m_i$, reveal time $t_{\text{rev}}(i)$, flip count $f_i$, compressed hidden-state drift & curvature (`LOCKR` `2609.27220`).
   - Sparse bidirectional edges (degree-capped, computed once per draft — **zero repeated dense $L\times L$ matmul inside GP**):
     - $E_{\text{hid}}$: top-$k$ bidirectional hidden-state cosine neighbors from explicit $\hat{H}\hat{H}^\top$,
     - $E_{\text{lex}}$: exact/stem literal & lexical repetition (unifies repeated numbers in math, variable names in code, and digits in Sudoku!),
     - $E_{\text{span}}$: bidirectional local window ($\pm w$) with selectable directional masks (`upstream` $j<i$, `downstream` $j>i$, `both` — GP *discovers* directionality rather than assuming AR causality!).
2. **Stage B — 2-Head Strongly-Typed Relational GP (`max 36 nodes`, no recurrent $M_t$):**
   - **Head 1 — Abstention / Trigger Gate $\mathcal{T}_{\text{gate}}(x) \to \mathbb{R}$:** If $\mathcal{T}_{\text{gate}}(x) \le 0$, **abstain completely** (zero repair, zero regression, zero extra compute!).
   - **Head 2 — Non-Local Coalition Selector $\mathcal{T}_{\text{coal}}(x) \to (A, B)$:** Typed graph-vector DAG (`TopK`, `GraphProp(E_hid/E_lex/E_span, dir)`, `Union`, `Intersect`, `Diff`, `Rank`, `Filter`, `Threshold`) outputting **disjoint variable-cardinality sets** ($|A \cup B| \in [4, k_{\max}]$) plus regenerated tail/answer region $F$.
   - **Evolutionary Engine:** `NSGA-II` + **Down-Sampled Epsilon-Lexicase Selection** (`pop=48–64`, `gen=40`, `5` seeds) over **(1) Net Task Accuracy, (2) Excess Interaction over Matched Placebo (periodic factorial check on elites), (3) `-Correct-to-Wrong Rate`, (4) `-AST Size`**. Type-preserving subtree crossover + relation rewiring + constant mutation + semantic duplicate removal via cached graph evaluations (zero wasted GPU rollouts!).

### 3.3 Decisive Causal Controls (Kills Every Reviewer Objection!)
1. **Placebo-Matched 2×2 Factorial Interaction:** Match placebos $A_0, B_0$ on **cardinality, token type, position, confidence, and reveal time** so all 4 arms remove identical token counts:
   $$I = R(A,B) - R(A,B_0) - R(A_0,B) + R(A_0,B_0).$$
2. **Directional Bidirectional Cross-Reconstruction Test (Kills Additive-Threshold Confounding!):**
   $$\Delta_{\text{alibi}}(A \leftarrow B) = P(\text{remasked } A \text{ reconstructs wrong } a_{\text{orig}} \mid B \text{ kept}) - P(\text{remasked } A \text{ reconstructs } a_{\text{orig}} \mid B \text{ masked})$$
   compared directly against masking matched placebo $B_0$ (and symmetrically $B \leftarrow A$).
3. **Mandatory Non-EA & Dec-2026 Baselines (Strictly Matched Total NFE):**
   - **Fake-EA killers:** Mutation-only GP (tests crossover!), **Pointwise-Only GP** (zero graph edges — tests non-locality!), **Simple Lexical-Repetition Heuristic** (remask repeated numbers/identifiers!), Random Grammar Sampling, Local AST Search, Grammar-CEM, TPE, Learned Masking Policy.
   - **dLLM SOTA killers:** `LOCKR`-style hidden-drift remasking (`2609.27220`), `Frequency-Aware Remasking` (`2611.10486`), repaired `ReMDM` (`2503.00307`), repaired `EB-Sampler` (`2505.24857`), `R²D` (`2610.30744`), repaired `OSE` (`2612.30508`), `HEX` (`2510.05040`), and **Hetero-Temp SC** (`2612.37904`) at matched total NFE.

### 3.4 Exact Differentiation vs. Verified Radar
- **vs. `InferOpt` (`2610.04473`):** Evolves executable **non-local graph-intervention programs** over variable-size token graphs, NOT static serving knob tuning.
- **vs. `Evolutionary Decoding` (`2608.00605`):** Evolves a **transferable program offline** (1× surgical intervention at test time + zero-shot cross-architecture transfer), NOT online per-prompt token mutation.
- **vs. `LOCKR` (`2609.27220`) & `Frequency-Aware` (`2611.10486`):** Tests and exploits **higher-order reciprocal reconstruction** across a bidirectional graph rather than single-locus drift/flip triggers.

### 3.5 `1× B200` 48-Hour Go/No-Go Pilot & 27-Day Execution Schedule
- **Hours 0–12 (`Dec 29–30`):** Fix 4 `dllm_backend.py` bugs + parity checks; split `GSM8K-train` / `MATH-train` / `Countdown` cleanly; generate `1,200` cached drafts (`LLaDA-8B-Instruct`); **measure true instrumented short-repair throughput** (need `≥ 1.8 repairs/s` for smooth 48h pilot!).
- **Hours 12–24 (`Dec 30`):** Run **Placebo-Matched 2×2 Factorial** + **Cross-Reconstruction Test ($\Delta_{\text{alibi}}$)** on `300` incorrect drafts.
- **Hours 24–40 (`Dec 31`):** Mini-evolution (2–3 seeds): `Alibi-GP` vs `Pointwise-GP`, `Lexical-Repetition`, `Random Program`, `Grammar-CEM`, `LOCKR`-style, `Frequency-Aware`.
- **Hours 40–48 (`Dec 31`):** Freeze best program; evaluate on `400` unseen dev problems + preliminary zero-shot transfer on `Dream-v0-Instruct-7B` (+ `150` `HumanEval`/`MBPP` if ready).
- **Hard Kill Thresholds (Abort / Pivot Immediately if ANY Fails):**
  1. Excess cross-reconstruction $\Delta_{\text{alibi}}(A \leftarrow B) - \Delta_{\text{alibi}}(A \leftarrow B_0) < +10\text{ pp}$ OR placebo-matched excess interaction $I < +5\text{ pp}$ on $\ge 10\%$ of wrong drafts.
  2. `Alibi-GP` fails to beat all fixed/pointwise/non-EA controls by **$\ge +2.5\text{–}3.0\text{ pp}$ net accuracy** (`≥ +2.0 pp` over strongest matched non-EA search across 3 seeds).
  3. Correct-to-wrong regressions exceed **`2.0–4.0%`** of initially correct drafts.
  4. Zero-shot transfer to `Dream-v0-Instruct-7B` degrades below pointwise remasking, OR simple repeated-number deletion captures all gain.
- **Remaining 27-Day Timeline (Conditional on Pilot PASS):**
  - **Jan 1–7:** Full 5-seed `Alibi-GP` vs non-EA tournament + ablations (`~30–60 B200-hours`, adjusted from measured pilot throughput).
  - **Jan 8–13:** Powered untouched confirmation (`GSM8K-test`, `MATH-500`, `Countdown`, `HumanEval/MBPP`) + cross-architecture transfer (`Dream-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) + visual anatomy of discovered alibi coalitions.
  - **Jan 14–17:** Draft, proofs, figures, blind review. **`Jan 18`: Abstract.** **`Jan 25`: Full Paper.**

---

## 4. 🏆 Winner #2 (#1 Overall Flagship for `ICML / NeurIPS / ICLR`, 2–3 Months): **`Twin-QD`**

**Working Title:** *Exposing and Navigating Latent Blind Spots: Coevolutionary Decision-Incompatibility Illumination and Bifurcation-Aware Planning for JEPA World Models*
**Predicted Scores:** **`ICML / NeurIPS / ICLR`: `9.2–9.3 / 10`** (Spotlight/Oral Contender) · **`GECCO 2027 (27d)`: `7.2 / 10`** *(NOT rushed into 27 days due to uncached `DINO-WM`/`V-JEPA 2-AC` downloads & Blackwell simulator setup!)*

### 4.1 Core Breakthrough (Fusing Astra #2 + Neon #2)
- **Stage 1 — Grounded Coevolutionary Decision-Incompatibility Illumination:**
  Explicitly separate **Regime A — Spatial/Contact Aliasing Twins** (full $k$-frame Markov observability: `Push-T`, `Wall`) from **Regime B — Temporal/Hysteresis Twins** (deformable/occluded: `Rope`, `V-JEPA 2-AC`). Coevolve **Population A (anchor-prefix physical twin constructors)** + **Population B (paired future action discriminators $u, v$)** inside a `CMA-MAE` archive seeking **strict simulator decision reversals** ($J_1(u)-J_1(v)\ge\gamma$ and $J_2(v)-J_2(u)\ge\gamma$ under real physics, with small initial latent distance $d_0 < 5\text{th pct}$ and low predicted preference gap). Latent pre-filtering cuts ViT encodings $>10\times$.
- **Stage 2 — Constructive Bifurcation-Aware `CMA-MAE` Planning:**
  Train a lightweight **Grounded Bifurcation Risk Predictor $R_{\text{twin}}(z_t, a_t)$** *strictly on Train-Layout witnesses* (zero leakage!) and integrate into a multi-corridor `CMA-MAE` planner — directly catching **flat, confidently wrong smooth mirages** that ungrounded $\Sigma_{\text{err}}$ perturbations miss!
- **Decisive Causal Controls:** (1) Grounded $R_{\text{twin}}$ vs ungrounded residual latent noise; (2) Train-Layout → unseen Test-Layout transfer vs **`CEM + Round-Trip Check (2611.27124) + Episodic Kernel Repulsion (2611.22470)`**, `Alternating Best-Response CMA-ES`, and `DSSF` (`2612.42044`); (3) **Shuffled-history control** isolating genuine historical signal from model capacity; (4) Cross-planner replay (`2611.41001`).

---

## 5. Immediate Strategic Decision Matrix

| Path | What You Start Today (`Dec 29`) | Risk Profile | Target Venue | Expected Ceiling |
|---|---|---|---|---|
| **Path 1 (Strongly Recommended)** | **`Alibi-GP` 48h Go/No-Go Pilot** (fix `dllm_backend.py` first, zero downloads, 4 cached dLLMs) → followed by **`Twin-QD`** as a *separate* paper after Jan 25 | **Low infra risk, high scientific discipline** | **GECCO 2027** (`Jan 18/25`) → then **ICML/NeurIPS/ICLR** (`Twin-QD`) | **`8.7–9.0 / 10` GECCO** + **`9.2–9.3 / 10` ML** |
| **Path 2 (Skip GECCO Sprint)** | Start **`Twin-QD`** immediately on `DINO-WM` / `V-JEPA 2-AC` (2–3 month clean track) | Medium download/env risk | **ICML / NeurIPS / ICLR** | **`9.2–9.3 / 10` ML** |
| **Path 3 (Wildcard — Deferred)** | Flow Matching exact-block Spatial Gaussian Coupling GP | High math/headroom risk | ICML / NeurIPS / GECCO | `6.8–8.1 / 10` |
