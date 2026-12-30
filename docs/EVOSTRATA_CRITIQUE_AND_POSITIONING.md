# `EvoStrata` Triple-Model Critique, Live 2025–2026 Literature Audit & Final Refined Proposal

> **Provenance & Model Disclosure (`2026-12-29`):**
> - **Reviewer 1 — `Gemini Neon High` (`gemini-4-neon-high` via `agy`):** [critique_evostrata_neon.md](file:///home/tuantb/gecco2027/docs/debates/critique_evostrata_neon.md) (`28 KB`, complete).
> - **Reviewer 2 — `Astra 6.3` (`gpt-6.3-astra` via `codex` read-only):** [critique_evostrata_astra63.md](file:///home/tuantb/gecco2027/docs/debates/critique_evostrata_astra63.md) (`32 KB`, complete; independently verified `dllm_backend.py` and finite combinatorial bounds).
> - **Reviewer 3 — `Gemini Hydrogen High` (`gemini-4-hydrogen-high` via `agy`, explicitly disclosed non-Opus fallback):** [critique_evostrata_r3_hydrogen.md](file:///home/tuantb/gecco2027/docs/debates/critique_evostrata_r3_hydrogen.md) (`22 KB`, complete).
> - **Claude Opus Availability Disclosure:** Verified live before launching: `agy --model claude-opus-5-5-low` timed out returning `0` tokens (`RC=3`, third-party quota block) and standalone `claude` CLI (`2.1.220`) returned `Failed to authenticate: OAuth session expired and could not be refreshed` (`CLAUDE_RC=1`). *To run a 4th independent pass with Claude Opus later, execute `claude login` locally and re-run against [evostrata_critique_brief.md](file:///home/tuantb/gecco2027/docs/debates/evostrata_critique_brief.md).*
> - **Shared Grounding Brief (20 arXiv papers verified live via `export.arxiv.org` on `2026-12-29`):** [evostrata_critique_brief.md](file:///home/tuantb/gecco2027/docs/debates/evostrata_critique_brief.md).
> - **Deterministic Math Verification:** Every combinatorial count, voting counterexample, inclusion-moment match, and `1/96` fourth-order bound below was independently verified in Python (`float64`, residual `≤ 2.78e-16`).

---

## 1. Executive Verdict: Unanimous **`REJECT`** on `EvoStrata v1`

All three independent reviewers reached the **exact same brutal conclusion**: **`EvoStrata v1` does NOT achieve Clear Accept (`8+/10`) at any venue** — it loses **~80–85%** of its claimed conceptual novelty to late-2025 / late-2026 arXiv papers and suffers internal mathematical and baseline flaws.

| Metric / Venue | **R1: Gemini Neon High** | **R2: Astra 6.3** | **R3: Gemini Hydrogen High** *(fallback)* | **Consensus** |
|---|---:|---:|---:|---|
| **GECCO 2027 Overall** (`EML / EMO`) | `4.0 / 10` (Reject) | `4.0 / 10` EML · `3.0 / 10` EMO (Reject) | `4.5 / 10` (Reject / Weak Reject) | **`3.0–4.5 / 10` — REJECT** |
| **ICML / NeurIPS / ICLR Overall** | `3.0 / 10` (Strong Reject) | `3.0 / 10` · `4.0` COLM (Reject) | `3.5 / 10` (Clear Reject) | **`3.0–3.5 / 10` — REJECT** |
| **Novelty (GECCO / ML)** | `4.0` / `3.0` | `4.0` (EML) / `3.0` | `4.5` / `3.5` | **~15–20% surviving** |
| **Excitement / Impact (GECCO / ML)** | `4.0` / `3.0` | `5.0` (EML) / `4.0` | `5.0` / `4.5` | Low–Moderate (incremental) |
| **Soundness (GECCO / ML)** | `5.5` / `4.5` | `4.0` / `4.0` | `6.0` / `5.5` | Weakened by marginal trap + bugs |
| **Venue Fit (GECCO / ML)** | `4.5` / `3.5` | `6.0` (EML) · `4.0` (EMO) / `4.0` | `4.0` / `5.0` | Forced EA wrapper |
| **GECCO 27-Day Recommendation** | **HARD NO-GO** → Pivot ML venue | **NO-GO** → Pivot ML venue | **NO-GO for v1** *(Cond. GO only for `Mosaic-QD`, else pivot)* | **Retire `EvoStrata v1`; pivot venue** |

---

## 2. Verified 20-Paper 2025–2026 Related-Work Positioning Matrix

*(All arXiv IDs, titles, and dates verified verbatim via `export.arxiv.org` on `2026-12-29`; zero unverified IDs.)*

| # | Paper / Method (`arXiv ID`, Date) | Family | Core Contribution | Collision Severity w/ `EvoStrata v1` | Gap Left Open |
|---:|---|---|---|---|---|
| 1 | **`HEX`** (`arXiv:2510.05040`, 2025-10-06, ICLR 2026) | Schedule Ensembling | Training-free majority vote over heterogeneous block-size schedules (`GSM8K` `24.72% → 88.10%`, `MATH` `16.40% → 40.00%`) | **CRITICAL — Scooped** | Independent paths; no exact-marginal negative coupling or mid-trajectory consensus repair |
| 2 | **`Reveal Policies in DLMs`** (`arXiv:2612.37904`, 2026-12-22) | Schedule Ensembling / Theory | Polytope of reachable answer laws + exact finite-ensemble vote formula (`r=0.94–0.96`); **hetero-temp SC ties 4-path reveal mixing on `LLaDA-1.5` & `Dream-7B` `GSM8K`!** | **CRITICAL — Scooped + Null-Hyp Bomb** | Studies independent policy mixes, not *jointly dependent* trajectories under one fixed strong law |
| 3 | **`From Coupling to Adaptation`** (`arXiv:2612.14222`, 2026-12-09) | Contextual Routing | Cross-model scheduler instability (`6×3×4×3`); prediction vs selection error proxies for per-input early routing (`69–85%` oracle gain, `58–64%` compute saved) | **CRITICAL — Scooped** | Routes a single independent trajectory; no parallel-batch negative coupling |
| 4 | **`Learning Stratified Policies`** (`arXiv:2611.23154`, 2026-11-17) | Budget Allocation | Coins **"stratified policies"**: $k$ learned LoRA adapters contributing 1 draw each for `pass@k` | **CRITICAL — Name & Framing** | Requires LoRA training per task/backbone; cannot run training-free |
| 5 | **`LOCKR`** (`arXiv:2609.27220`, 2026-09-23) | Lock-In Repair | Shows **surface signals (`confidence`, `entropy`, `margin`, stability) fail** to diagnose wrong lock-in; hidden-state trajectories gain `+2.21–5.37 pp` | **HIGH — Feature Threat** | Requires trained white-box hidden-state planner on a single path |
| 6 | **`OSE`** (`arXiv:2612.30508`, 2026-12-18) | Order Exploration | One-param Plackett–Luce rank noise (`-rank_i + λ G_i`) + vote; `2–5×` diversity, up to `+45.5` pts on Dream | **HIGH — Borrowed Primitive** | Strictly i.i.d. Gumbel draws across parallel trajectories |
| 7 | **`Frequency-Aware Remasking`** (`arXiv:2611.10486`, 2026-11-07) | Adaptive Remasking | Two-stage allocation + prediction flip-frequency remasking (`MATH-500` `+3.73/+7.33 pp`; `HumanEval` `+11.39/+10.98 pp`) | **MEDIUM — Adjacent** | Single-trajectory flip rate; ignores cross-trajectory disagreement |
| 8 | **`Evolutionary Decoding`** (`arXiv:2608.00605`, 2026-08-01) | State-Level EA | Training-free step-wise selection + block-wise mutation on LLaDA 2.0 | **MEDIUM — Branding Collision** | Heuristic state-space EA; no exact marginal coupling theory |
| 9 | **`TPP / EGI`** (`arXiv:2609.34509`, 2026-09-28) | Diversity Restoration | Fixes LCR diversity suppression via Top-Probability Position Selection + Entropy-Guided Initialization | **MEDIUM — Strong Baseline** | Independent single-path initialization; no cross-path correlation |
| 10 | **`R^2D`** (`arXiv:2610.30744`, 2026-10-22) | Markov Remasking | Training-free, reward-free Random Remask-Denoise Markov chain (`>97%` hard Sudoku, `>99%` 3-SAT) | **MEDIUM — Strong Baseline** | Independent Markov chains; no cross-path coupling |
| 11 | **`S^3`** (`arXiv:2604.06260`, 2026-04-07) | Verifier Search | Stratified Scaling Search; **admits it does not beat Best-of-K at matched compute** | **LOW — Name Crowding** | Verifier-dependent branching; weak matched-compute scaling |
| 12 | **`UnMaskFork`** (`arXiv:2602.04344`, 2026-02-04) | Branching Search | Deterministic action branching for MDLMs | Low | Branching overhead; not exact-marginal parallel coupling |
| 13 | **`ReMDM`** (`arXiv:2503.00307`, 2025-03-01) | Remasking | Inference-time backward remasking for discrete diffusion | Baseline (broken in repo!) | Single-trajectory transition rule |
| 14 | **`EB-Sampler`** (`arXiv:2505.24857`, 2025-05-30) | Parallel Decoding | Entropy-bounded unmasking (`sum(H) - max(H) <= γ`) | Baseline (broken in repo!) | Speed/parallelism focus, single trajectory |
| 15 | **`DAST`** (`arXiv:2609.33038`, 2026-09-27) | AR Marginal Diversity | TokenTour + arithmetic sampling for **exact marginal-preserving diversity** | Conceptual Predecessor | **AR token space only** — not dLLM reveal-order space |
| 16 | **`QuasiMoTTo`** (`arXiv:2607.01179`, 2026-07-01) | AR QMC Coupling | Quasi-Monte Carlo correlated parallel sampling | Conceptual Predecessor | **AR token space only** — not dLLM reveal-order space |
| 17 | **`PG-DLM`** (`arXiv:2507.08390`, 2025-07-11, ICLR/COLM) | MCMC Refinement | Particle Gibbs conditional SMC trajectory refinement | Low | Requires reward model + sequential MCMC sweeps |
| 18 | **`RFG`** (`arXiv:2509.25604`, 2025-09-29) | Paired Guidance | Reward-free guidance via post-trained vs reference LLR | Low | Requires paired checkpoints |
| 19 | **`SAS`** (`arXiv:2606.23567`, 2026-06-22) | RL Order Policy | GRPO-trained lightweight order policy (Sudoku `82.0 → 91.8%`, GSM8K `64 → 76%`) | Low | Requires RL training |
| 20 | **`ReMaRL` / `FEROM`** (`arXiv:2611.22576` / `2611.10369`, Nov 2026) | RL Order/Remask | GRPO-trained unmask/remask policy & Rao-Blackwellized reveal-order policy gradient | Low | Requires RL training |

*(Adjacent paper also retrieved: `DCGC` `arXiv:2608.25428`, SFT + Dynamic Dual-CFG global correction.)*

---

## 3. Five Fatal Blind Spots That Would Have Killed `EvoStrata v1`

1. **The Uniform Marginal-Preservation Trap (Python-verified counterexample by Astra 6.3):**  
   Preserving an *arbitrary* uniform average $P_{\mathrm{mix}} = \frac{1}{16}\sum_{m=1}^{16} P_m$ forces a `25%` probability floor onto weak/noisy schedules. Worse, with $(q_1,q_2,q_3,q_4)=(1,0,0,0)$ and unanimous wrong answers under uniform tie-breaking:
   - $\mathrm{Pass}_{\mathrm{strat}}@4 = \mathbf{1.000}$ vs. $\mathrm{Pass}_{\mathrm{iid}}@4 = 175/256 \approx \mathbf{0.684}$ *(looks like a massive win!)*,
   - **Yet $\mathrm{Vote}_{\mathrm{strat}}@4 = \mathbf{0.000}$ vs. $\mathrm{Vote}_{\mathrm{iid}}@4 = 5/32 = \mathbf{0.156}$**, while a concentrated mixture over the 4 good schedules achieves **`1.000` on BOTH!**
2. **The `arXiv:2612.37904` Null-Hypothesis Bomb (+ Hidden `order_temp` Bug!):**  
   On held-out `GSM8K`, **per-path heterogeneous-temperature SC ties 4-path reveal-policy mixing on both `LLaDA-1.5` and `Dream-7B`**. *AND* Astra 6.3 verified directly in `src/pilots/idea_d/dllm_backend.py` (`L145–161`, `L326–344`) that the repo commits **argmax token IDs** — changing `order_temp` does **NOT** even implement stochastic token-temperature sampling!
3. **Step-0 Surface Features vs. `LOCKR` (`arXiv:2609.27220`):**  
   `LOCKR` showed multi-step surface stats (`confidence`, `entropy`, `margin`, stability) fail to separate correct vs wrong lock-in. Step-0-only surface stats on `N=240` dev items risk overfitting to domain IDs (echoing the prior `+11.4 pp` dev gain → `-4.0 pp` holdout drop on Dream).
4. **Evolutionary Irreplaceability Fails Again (Python-verified):**  
   Unlabeled balanced `4×4` partitions of 16 schedules = **`2,627,625`**, with only **`C(16,4) = 1,820`** distinct 4-schedule subsets (`4^4 = 256` tuples/partition) whose empirical utilities can be cached and reused. Once `≤ 3` split thresholds are chosen, the `≤ 4` leaves decouple additively — CART + cached local pair-swap search obliterates the "NSGA-II is indispensable" claim.
5. **Admission-Blocking Backend Defects (Confirmed in `dllm_backend.py`):**  
   `OSE` uses score-noise (`p_i + τ G_i`) instead of rank-noise (`-rank_i + λ G_i`), `ReMDM` enforces `r_max = 0` (always `0` remasks), and `EB-Sampler` uses cumulative entropy instead of `sum(H) - max(H) <= γ`.

---

## 4. Finalized Scoop-Proof Proposal: **`RevealCopula`** *(Unified with `CoReveal-Sync`)*

### Strategic Venue Decision
- **Withdraw from the 27-day `GECCO 2027` sprint (`Jan 18` Abstract / `Jan 25` Paper) as primary target.** All 3 reviewers agree forcing an EA onto this problem weakens the paper and risks a predictable `3.0–4.5` reject.
- **Target `ICML / NeurIPS / ICLR / COLM`** with a crisp, unforgettable, zero-EA-baggage paper studying **exact dependent sampling in diffusion unmasking-order space**.
  *(Optional contingency if user strictly insists on attempting GECCO 2027: Reviewer 3's **`Mosaic-QD`** — NSGA-II + MAP-Elites over continuous `40D` joint `(order(t), λ(t), r(t), τ(t))` decoding programs — **HARD-GATED on Jan 4** beating hetero-temp SC & `HEX` by `≥ +2.5 pp` and Sobol+`k-DPP` by `≥ +1.5 pp`. High execution risk!)*

### Core Scientific Question (Unoccupied Across All 20 Papers)
> **Can we strictly improve the collective utility (`Pass@K`, `Vote@K`) of $K$ parallel dLLM trajectories by optimizing their *joint dependence structure* in reveal-order space — while preserving the *exact* single-trajectory distribution of a *strong* frozen decoder (`OSE` / `TPP-EGI`), zero training, zero verifier, and zero extra NFE?**

This **directly lifts `DAST` (`2609.33038`) & `QuasiMoTTo` (`2607.01179`) from AR token space to dLLM reveal-order space**, **solves the `2612.37904` independent-mixing ceiling**, and **bypasses `LOCKR`'s white-box hidden-state requirement**!

### Three Tightly Ablated Pillars (Clean Story for `8+/10` Clear Accept)

1. **Pillar 1 — Exact-Marginal Reveal-Order Coupling (`RevealCopula-Order`, zero extra NFE):**
   - Start from **ONE strong tuned stochastic decoder** (repaired rank-based `OSE` `arXiv:2612.30508`, optionally with `EGI` `arXiv:2609.34509` — *NO* uniform-16 weak-schedule dilution!).
   - **Two complementary, mathematically exact constructions (head-to-head!):**
     - **A. Finite Projection-DPP Copula (Astra 6.3):** Pick `3` preregistered early reveal decisions; deterministically split conditional action mass into two equal halves → `3` conditionally fair binary variables $B=(B_1,B_2,B_3) \in \{-1,+1\}^3$ (`8` equiprobable codes). Sample `4` codes from the rank-4 projection DPP $K = \frac{1}{8}ZZ^\top$ (`z_b=(1,b_1,b_2,b_3)^\top`), permute randomly across trajectories, and continue conditionally. **Exact Theorem:** Every trajectory preserves $P_{\mathrm{OSE}}(Y|x)$ identically, and $\Pr(\text{all 4 fail}) = \det(I-A_x) = \prod_{i=1}^4(1-\lambda_i) \le (1-\bar p)^4$ for *every* prompt and correctness event!
     - **B. Randomized-QMC / LHS Gumbel Order Coupling (Neon):** Across early anchor steps $t \le t_{\text{couple}}$, replace i.i.d. Gumbel draws with Latin-Hypercube stratified uniforms $U_i^{(k)}(t) = (\pi_{i,t}(k)-1+\xi_{i,t,k})/K$, $G_i^{(k)}(t) = -\log(-\log U_i^{(k)}(t))$. Again **exact single-path Gumbel marginal** with negative association across paths at $O(K)$ overhead for any $K \in \{4, 8, 16\}$!
2. **Pillar 2 — Exact Mechanism Limitation: The `1/96` Fourth-Order Bound (Verified in Python!):**
   - Construct the **parity-matched adversarial control** (group 8 codes by $b_1b_2b_3$, uniformly match opposite parities, pick 1 endpoint per pair independently).
   - **Verified exact result:** Matches all 1st-, 2nd-, and 3rd-order inclusion probabilities to machine precision (`≤ 2.78e-16`), gives **identical** expected binary voting accuracy ($v(N)=\frac{1}{2}\binom{N}{2}-\frac{1}{2}\binom{N}{3}$), and bounds the **maximum possible `|Pass_DPP - Pass_adv|` to EXACTLY `1/96 ≈ 1.042 pp`**!
   - *Why reviewers love this:* Proves honestly whether sophisticated higher-order repulsion matters beyond simple balanced/antithetic coupling — **zero hand-waving, pure scientific insight!**
3. **Pillar 3 — Verifier-Free Consensus-Disagreement Remasking (`CoReveal-Sync` ablation, matched NFE):**
   - At `1–2` mid-denoising checkpoints, measure **cross-trajectory token disagreement entropy** $D_i(t) = H(\hat{p}_i^{\text{batch}}(t))$ across the $K$ coupled partial states (*zero* extra model calls, *zero* hidden-state probes, *zero* external verifier) and apply targeted `ReMDM`-style selective remasking only on diverging/high-flip outlier positions (`arXiv:2611.10486`).
   - Cleanly separates **exact marginal-preserving gain (`RevealCopula-Order`)** from **coupled non-marginal repair gain (`+ CoReveal-Sync`)**!

### Mandatory Killer Baseline Tournament (Matched NFE & Matched Wall-Clock!)
1. **Identical marginal control:** Independent repaired `OSE-Tuned` (`arXiv:2612.30508` Eq. 1)
2. **Heterogeneous-temperature SC** (`arXiv:2612.37904` — *MUST fix argmax bug in `dllm_backend.py` first to implement true stochastic token sampling!*)
3. **`HEX`** (`arXiv:2510.05040`, ICLR 2026)
4. **Simple dependence controls:** Uniform w/o replacement, balanced 4-cell, antithetic, parity-matched 1st–3rd-order control, **Token-only QMC ablation** (proving *order-space* coupling beats AR-style token-space coupling from `QuasiMoTTo` `2607.01179`!)
5. **Repaired `ReMDM`** (`2503.00307`), **Repaired `EB-Sampler`** (`2505.24857`), **`TPP/EGI`** (`2609.34509`), **`R^2D`** (`2610.30744`), **`Frequency-Aware Remasking`** (`2611.10486`), **`From Coupling to Adaptation` early-step proxy** (`2612.14222`).

### Compute & Go/No-Go Roadmap (`1× B200`, all 4 local checkpoints!)
- **Checkpoints (already on server!):** `LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`.
- **Benchmarks (order-critical + standard):** `MATH-500`, `Countdown-4`, `GSM8K`, plus `Hard Sudoku` / `HumanEval+` (where unmasking order beats left-to-right token sampling).
- **Budget:** `~20–37 B200-hours` (~2–3 GPU days for `~503k` rollouts including pilot, baseline tuning, `K∈{4,8,16}` scaling, and locked confirmation).
- **Hard Pilot Gates (before launching full matrix):**
  1. **Gate 1 (Fidelity):** Fix `OSE`, `ReMDM`, `EB-Sampler`, and add **true stochastic token-temperature sampling** (stop committing argmax!); verify conditional code balance & zero NaNs.
  2. **Gate 2 (Signal):** Conditional success varies reproducibly across the 3 early reveal decisions (if not, move decision coordinates).
  3. **Gate 3 (Dependence Win):** `RevealCopula-Order` achieves **`≥ +2.0 pp` nested OOF `Pass@4/8`** over identical i.i.d. `OSE` and Token-only QMC across both primary models at zero extra NFE.
  4. **Gate 4 (Null-Hyp Wall):** Beats/matches **hetero-temp SC (`2612.37904`)** and **`HEX` (`2510.05040`)** on `Vote` & `Pass` (or `+ CoReveal-Sync` decisively clears both at matched NFE!).
  5. **Gate 5 (Higher-Order Honesty):** Either show higher-order coupling beats parity-matched simple coupling, **or publish the exact `1/96` limitation empirically** as a central insight.

---

## 5. Trajectory Progression Toward `8+/10` Clear Accept

| Version | Core Idea | Surviving Novelty | Target Venue | Predicted Score | Status |
|---|---|---|---|---:|---|
| **Current `paper/main.pdf`** | Static `M=48` `MO-EvoTeam` (with 3 broken baselines, 75% `k-DPP` overlap) | Low | GECCO 2027 | `4.0–5.0 / 10` *(R2)* | **Do NOT submit** |
| **`EvoStrata v1`** | Depth-2 step-0 tree over uniform-16 balanced partitions (`NSGA-II`) | ~15–20% *(scooped by HEX/2612.37904/2612.14222/2611.23154)* | GECCO 2027 | `3.0–4.5 / 10` *(R3 consensus)* | **KILLED** |
| **`Mosaic-QD`** *(contingency)* | Continuous `40D` `(order(t), λ(t), r(t), τ(t))` portfolio via `NSGA-II` + `MAP-Elites` | Medium–High *(EC-native)* | GECCO 2027 *(high risk!)* | `5.5–7.5 / 10` *(if Jan 4 gate passes)* | Optional fallback |
| **`RevealCopula` (+ `CoReveal-Sync`)** | Exact-marginal DPP/LHS order-space coupling + `1/96` 4th-order bound + verifier-free disagreement remasking | **Very High *(unoccupied niche)*** | **ICML / NeurIPS / ICLR / COLM** | **Clear-Accept candidate (`7.5–8.5 / 10`)** *(pending pilot gates)* | **RECOMMENDED WINNER** |
