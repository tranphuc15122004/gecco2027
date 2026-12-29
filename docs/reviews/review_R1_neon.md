warning: --mode plan has no effect while slash command expansion is disabled.
# Working Peer-Review Draft (Double-Blind — GECCO 2027 EMO / EML)

**Manuscript:** *MO-EvoTeam: Fault-Tolerant Multi-Objective Evolution of Transferable Unmasking Order Teams for Masked Diffusion Language Models*  
**Review Role:** Senior PC Member / Area Chair (Primary Track: EMO; Secondary Track: EML)

---

## 1. Review Verdict & Scores

| Criterion | Score / Assessment |
|---|---|
| **Overall Score (1–10)** | **4 / 10** |
| **Recommendation** | **Weak Reject** *(clear reject in EMO as written; salvageable for EML/EMO after major revision)* |
| **Reviewer Confidence (1–5)** | **5 / 5** |
| **Novelty (1–10)** | **6 / 10** |
| **Technical Soundness (1–10)** | **4 / 10** |
| **EMO / GECCO Fit (1–10)** | **4 / 10** |
| **Experiments & Baselines (1–10)** | **4 / 10** |
| **Statistical Rigor & Claim–Evidence Alignment (1–10)** | **3 / 10** |
| **Clarity & Story (1–10)** | **6 / 10** |

---

## 2. Paper Summary & Key Strengths

The manuscript studies inference-time scaling for frozen masked diffusion language models (`LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`) by selecting fixed-cardinality teams ($K=4$) from an $M=24$ full-factorial bank of unmasking order policies (`3 score_mode × 4 positional_prior × 2 order_temp`). After characterizing order sensitivity, wrong-answer voting collisions, and a negative result for token-level crossover (`MaskCross`), the authors propose **MO-EvoTeam v2**, which decouples GPU bank extraction from CPU-side Memetic NSGA-II optimizing `SoftPass@K`, `SmoothVote@K`, and Spectral Quality–Diversity (`SQD` / `A-SQD`) to jointly trade off `Pass@K` and verifier-free `Vote@K` in-model and under zero-shot transfer.

- **Compelling, timely problem domain:** Exploiting dLLMs' arbitrary parallel unmasking order to construct complementary trajectory teams (rather than tuning one policy or drawing i.i.d. perturbations like `OSE`) is an original and practically relevant framing.
- **Informative empirical diagnostics (Sections 3.1–3.4):** Documenting the `3.6x–3.9x` policy spread, cross-architecture collapse (`center_out__margin__t00`: `78.0%` on LLaDA Sudoku vs. `0.0%` on Dream Sudoku), wrong-answer collision rates (up to `83.3%`), and the controlled `MaskCross` negative result (`115` wrong-parent pairs, `0.0352`/`0.0161` rescue vs. `0.1259`/`0.0854` for matched-NFE `OSE`) motivates policy-level team selection well (subject to BF16 confirmation).
- **Principled `v1 → v2` overfitting diagnosis (Section 3.4):** Identifying that pairwise disagreement `pdiv` correlates strongly with the train–test Pass gap (`r = +0.356 / +0.483`) while `logdet_dpp` correlates negatively (`r = -0.042 / -0.013`) is clean scientific debugging.
- **Strong engineering hygiene & self-audit candor:** Zero `NaN`s across `10,800` rollouts, verified `bs=4` vs. `bs=1` exact token parity, strict train/test separation (aside from transductive `Z-Vote@4` on transfer), and an unusually transparent Section 6 self-audit that accurately flags several real weaknesses—though listing fatal flaws in Section 6 does not resolve them for an A* acceptance decision.

---

## 3. Fatal Flaws / Rejection Triggers (PC-Meeting Blockers)

1. **Unjustified Evolutionary Search on a Trivially Enumerable Space & Defeat by `Random-Pareto` / `Scalarized-Sweep` on Fair `HV3` (EMO Deal-Breaker):**
   - At the paper's primary setting ($M=24, K=4$), $\binom{24}{4} = 10,626$ is trivially enumerable on CPU in fractions of a second (and for $K=2$, $\binom{24}{2} = 276$, smaller than NSGA-II's `~1,155` evaluation budget; on Dream's winning `prior_only_conf` sub-bank $M=8, K=4$, there are only $\binom{8}{4} = 70$ teams!). Yet **Exact Pareto Front Enumeration (`Exact-PF`) is completely missing**—so we cannot tell whether NSGA-II even converges to the true training front or whether imperfect search accidentally regularizes it.
   - Worse, on the fair cardinality-matched `HV3` metric, **`mo_evoteam_k4_knee` (`0.4593`) loses to BOTH matched-budget `random_pareto` (`0.4705`, `-1.12pp`) and `scalarized_sweep` (`0.4686`, `-0.93pp`) on LLaDA** (Table A), and is virtually tied with `random_pareto` on Dream (`0.3634` vs. `0.3625`, `+0.09pp`, Table B). Meanwhile, the "Memetic 1-Swap" component produces literally **zero improvement** (`0.3496` vs. `0.3496` on every metric on Dream; `0.4543` vs. `0.4544` `SHV` on LLaDA). An EMO track paper cannot clear PC review when standard NSGA-II + redundant memetic local search loses to random search on a `10,626`-item search space.

2. **No Statistically Valid Separation Over `k-DPP`, Masked by Bank Effects & Unfair `HV Full` Cardinality Inflation:**
   - Decomposing the headline gain over `ose_k4` (Tables A & B) shows that **~40–50% comes solely from the `M=24` policy bank (`random_bank_k4`)**, and **nearly all of the rest comes from off-the-shelf `dpp_k4`**:
     - *LLaDA `Pass@4` / `Vote@4`:* `ose_k4` (`0.6239 / 0.5115`) $\xrightarrow{\text{random bank}}$ `+5.24pp / +5.33pp` (`0.6763 / 0.5648`) $\xrightarrow{\text{k-DPP}}$ `+5.97pp / +3.92pp` (`0.7360 / 0.6040`) $\xrightarrow{\text{MO-Knee}}$ **`-0.53pp / +1.61pp`** (`0.7307 / 0.6201`).
     - *Dream `Pass@4` / `Vote@4`:* `ose_k4` (`0.5365 / 0.3597`) $\xrightarrow{\text{random bank}}$ `+4.02pp / +8.40pp` (`0.5767 / 0.4437`) $\xrightarrow{\text{k-DPP}}$ `+6.86pp / +9.50pp` (`0.6453 / 0.5387`) $\xrightarrow{\text{MO-Knee}}$ **`+0.70pp / -0.38pp`** (`0.6523 / 0.5349`).
   - Against `dpp_k4`, `MO-Knee` is **statistically indistinguishable** on `SingleHV` (`p_holm = 1.0000` on both models) and `Vote@4` (`p_holm = 0.1523` LLaDA, `0.9688` Dream; `MO-Knee` *loses* to `dpp_k4` on LLaDA `Pass@4` and Dream `Vote@4`). On Per-Domain `K=4` (Section 5.3), **`MO-Knee` is strictly dominated by `dpp_k4` on 3 of 6 model-domain settings** (LLaDA `countdown3`, LLaDA `gsm8k`, Dream `sudoku_hard`). On Cross-Model Transfer (Table 5.4), `MO-v2 SQD` produces **bit-identical results to `dpp_k4`** on `LLaDA→Dream` combined (`0.607/0.533`), `Dream→LLaDA` combined (`0.733/0.593`), `Dream→LLaDA sudoku_hard` (`0.880/0.800`), and `Dream→LLaDA gsm8k` (`0.760/0.620`)—hardly surprising since `f_3` (`SQD`) *is* a `k-DPP` objective!
   - The manuscript leans heavily on `HV Full` (`p_holm = 0.0293`) to claim superiority, but `HV Full` is **mechanically inflated by front cardinality** against single-point baselines (`DPP`, `GDiv`, `TopK`, `OSE`, `SO-EvoTeam`). Proof from the authors' own tables:
     - `mo_v1_legacy` performs poorly on `SingleHV` (`0.4241` LLaDA, `0.3260` Dream—far below `DPP`'s `0.4456 / 0.3484`), yet achieves `HV Full = 0.4770 / 0.3709` solely because its inflated Rank-0 front (`11.0 / 17.1` points) takes a larger union of test rectangles.
     - In Per-Domain `K=4`, `MO-Knee` loses to `DPP` on *both* `Pass` and `Vote` on LLaDA `countdown3` (`0.560/0.424` vs. `0.588/0.428`) and `gsm8k` (`0.700/0.600` vs. `0.720/0.608`), yet `HV Full` reports `MO` winning (`0.309 vs. 0.259`; `0.503 vs. 0.440`).
     - **Critical anomaly in Tables A & B:** Both `random_pareto` (`0.4705 / 0.4705` LLaDA; `0.3625 / 0.3625` Dream) and `scalarized_sweep` (`0.4686 / 0.4686` LLaDA; `0.3548 / 0.3548` Dream) have **`HV Full == HV3` to 4 decimal places on both models**, whereas `mo_evoteam` gains `+0.0254` (LLaDA) and `+0.0288` (Dream) from `HV3 → HV Full`. If `random_pareto`'s full Rank-0 front was truncated to 3 points while `mo_evoteam`'s was not, the Dream `HV Full` significance (`0.3922 vs. 0.3625, p_holm=0.0293`) is an evaluation bug, not an algorithmic win.

3. **Invalid Statistical Inference (5× Pseudo-Replication & Anticonservative Overlapping-Split Testing):**
   - Computing **Wilson 95% CIs and McNemar exact tests on `pooled seed=0` (`N = 750`)** across 10 overlapping 50/50 splits of only `N = 150` unique tasks counts every task ~5 times as if independent. This shrinks CI widths by ~$\sqrt{5} \approx 2.24\times$ and artificially drives McNemar p-values down (`p = 0.00061`, `0.00791`), compounded by choosing a single seed (`seed=0`, where Dream `MO-Knee` `Vote` is `0.5413` vs. `0.5349` 10-seed mean).
   - Running standard **Wilcoxon signed-rank tests across 10 overlapping 50/50 resamples** violates sample independence and is anticonservative (as Section 6 Limitation #7 acknowledges, a Nadeau–Bengio corrected resampled test or non-overlapping $k$-fold CV is required). Meanwhile, Table 5.4 (Cross-Model & LODO transfer) reports **zero** confidence intervals, standard deviations, or hypothesis tests even though headline wins are 2–5 tasks (`+0.7pp` to `+2.0pp`).

4. **Factually Inaccurate Headline Claims & Post-Hoc Variant Switching in Abstract / Intro:**
   - **False `HV Full` claim:** The Abstract claims `MO-EvoTeam v2` *"achieves the highest Full-Front 2D Hypervolume on both models (`0.4847` LLaDA, `0.3922` Dream)"*. In fact, its own ablation **`mo_wo_softpass_k4_knee` beats `MO-EvoTeam v2` on `HV Full` on BOTH models** (`0.4861` LLaDA, Table A; `0.3956` Dream, Table B).
   - **Arithmetic error in `ECM Pass = 2.0x`:** On Dream, `MO-Knee` achieves `Pass@4 = 0.6523` (even `MO-Vote` is `0.6560`), which is **5.8pp BELOW `OSE-K8` (`0.7101`)**! Linearly interpolating the OSE scaling curve (`K=4: 0.5365`, `K=8: 0.7101`) yields $K_{\text{eq}} \approx 6.67$, i.e., **`ECM Pass ≈ 1.67×`**, NOT `2.0×`. Even on LLaDA, `MO-Knee` (`0.7307`) falls short of `OSE-K8` (`0.7427`), giving `ECM Pass ≈ 1.90×`, not `2.0×`. Rounding up to a grid point the method failed to reach overstates compute savings.
   - **Post-hoc `SQD` vs. `A-SQD` switching:** The Abstract touts `MO-EvoTeam v2` (`SQD`) In-Model, then switches to `A-SQD` (with untuned magic weight `alpha_w = 0.35`) to claim leadership on zero-shot transfer (`LLaDA→Dream: 0.627/0.553`) and LODO (`0.660/0.560`)—omitting that (a) `A-SQD` **degrades every single In-Model metric on both models** (`SHV -0.76pp` LLaDA, `-1.10pp` Dream), (b) `A-SQD` trails `DPP` on LODO `Pass@4` (`0.660` vs. `0.663`), and (c) `Dream→LLaDA` sees `Top-K` beat `A-SQD` on `Vote@4` (`0.607` vs. `0.593`) and `MO-v1` beat it on `Pass@4` (`0.753` vs. `0.733`).
   - **Undisclosed `Countdown-3` failures & 4-bit NF4:** The Abstract omits that all results are **4-bit NF4 quantized** and that `MO-Knee` **loses to `OSE-K4` on `Countdown-3` `Vote@4` on both models** (`0.424 vs. 0.476` LLaDA; `0.244 vs. 0.256` Dream) and gets beat by `-10.8pp Pass / -17.2pp Vote` in `Dream→LLaDA countdown3` transfer.

5. **Severe External-Validity Gaps (4-bit NF4 Confounder, Tiny `N=50`/Domain Toy Tasks, Missing dLLM Baselines):**
   - Running exclusively in **4-bit NF4** is not a minor hardware footnote here: dLLM unmasking rules (`confidence`, `margin`, `neg_entropy`) directly depend on fine-grained logit margins and entropy calibration, which 4-bit quantization systematically distorts. Without BF16 verification, it is unestablished whether C1's `0%` collapses, `+0.042` mode miscalibration, and team rankings hold for actual full-precision `LLaDA-8B` / `Dream-7B`.
   - `N=50` tasks per domain (`25` test tasks/domain per split, where 1 task = `4.0pp`) on short-horizon tasks (`4×4` Sudoku `L=64`, 3-number Countdown `L=64`, 50 GSM8K items `L=128`) is far underpowered for separating competitive subset-selection methods.
   - Zero empirical comparison against any modern dLLM decoder/search method listed in Table 2 (`ReMDM`, `EB-Sampler`/`Fast-dLLM++`, `UnMaskFork`, `Evolutionary Decoding`)—only `OSE` at a single untuned `temp=0.35`, which visibly cripples LLaDA Sudoku (`Table 3.1` already shows `temp=0.25` loses `-25.5pp` vs. `temp=0.0`!).

---

## 4. Major Comments (Actionable)

### Major Comment 1 — Scaling Beyond Enumeration & Exact Pareto Front Benchmarking
- **Location:** Sections 1.3 (C2), 4.1–4.2, 5.2, 6 (Limitation #2).
- **Observation:** At $M=24, K=4$ ($\binom{24}{4}=10,626$), exact enumeration of the full `(f1, f2, f3)` training Pareto front is trivial on CPU, yet omitted. Worse, NSGA-II runs ~1,155 evals even at $K=2$ ($\binom{24}{2}=276$), and loses on LLaDA `HV3` to `Random-Pareto` (`0.4705 vs. 0.4593`) and `Scalarized-Sweep` (`0.4686 vs. 0.4593`).
- **Why It Matters:** For GECCO (especially EMO), an evolutionary algorithm must be demonstrably *necessary* and *superior* to exact search, random search, and scalarization. Right now, EA adds complexity without solving a genuinely hard combinatorial optimization problem.
- **Concrete Requested Action:** (a) Add `Exact-PF` enumeration at $M=24, K\in\{2,4\}$ to quantify NSGA-II's optimization gap (IGD+/HV on train) vs. generalization gap on test. (b) Expand the search space to a genuinely non-enumerable regime where EA is essential—either a larger policy bank ($M \ge 96$–$200$ across schedules/temperatures/remasking rules, where $\binom{100}{4} \approx 3.9\times 10^6$ and $\binom{100}{8} \approx 1.9\times 10^{11}$) or a **continuous/mixed-integer genotype** evolving per-policy `(prior_weights, score_weights, temp_schedule)` directly—and plot HV convergence curves vs. evaluation budget.

### Major Comment 2 — Repair `HV Full` Evaluation Bug & Train-to-Test Pareto Front Inversion
- **Location:** Sections 4.2, 5.1, 5.2 (Tables A & B), 5.3 (Per-Domain).
- **Observation:** (i) `HV Full` compares `MO-EvoTeam`'s entire front against single-point methods (`DPP`, `GDiv`, `TopK`, `SO`) and strangely yields `HV Full == HV3` to 4 decimals for `random_pareto` and `scalarized_sweep` on both models. (ii) On Dream (Table B), `MO-Vote` (`0.6560 / 0.5480`) strictly dominates *both* `MO-Knee` (`0.6523 / 0.5349`) and `MO-Cov` (`0.6464 / 0.5216`) on *both* `Pass@4` and `Vote@4`, while on LLaDA (Table A) `MO-Knee` (`0.7307 / 0.6201`) strictly dominates `MO-Vote` (`0.7293 / 0.6185`).
- **Why It Matters:** Comparing unequal-cardinality fronts on test is mathematically biased toward noisy/bloated fronts (proven by `mo_v1` and `mo_wo_softpass` winning `HV Full`). Meanwhile, preference-weight inversions (`Cov` getting lower test `Pass@4` than `Vote` on Dream!) undermine the entire EMO claim that the train Pareto front provides a usable `Pass`-vs-`Vote` tradeoff at deployment.
- **Concrete Requested Action:** (a) Audit and fix `HV Full` for `random_pareto` and `scalarized_sweep` so all multi-point methods evaluate their true full Rank-0 front, and report **front cardinality `|PF|`** alongside `HV Full`. (b) Demote `HV Full` vs. single-point baselines out of the headline claims; make **cardinality-matched `HV_m`** (comparing multi-point methods at identical $m \in \{3, 5\}$) and **deployed single-point metrics (`SingleHV`, `Pass@K`, `Vote@K`)** primary. (c) Investigate why `MO-Cov` overfits on Dream (likely `f_1` weight `2.0` still overfits finite train sets) and test whether nested CV or shrinkage stabilizes preference-point ordering.

### Major Comment 3 — Fix Statistical Protocol (Eliminate Pseudo-Replication & Add Transfer Tests)
- **Location:** Sections 5.1, 5.4, 5.5, 6 (Limitation #7).
- **Observation:** `10` overlapping 50/50 splits are tested with standard Wilcoxon signed-rank; `pooled seed=0` (`N=750`) inflates Wilson CIs and McNemar tests 5× via task repetition; Table 5.4 (transfer & LODO) has zero statistical tests or CIs; Holm families are not corrected across metrics/deployment points.
- **Why It Matters:** Statistical significance claims on pseudo-replicated samples are formally invalid and will trigger immediate rejection by statistically rigorous reviewers.
- **Concrete Requested Action:** Replace overlapping 50/50 splits with **non-overlapping stratified 5-fold (or 10-fold) CV** so every unique task is evaluated in the test set *exactly once* per CV repeat (`N_unique = 150`, or preferably `N_unique >= 450` after dataset expansion). Compute exact paired McNemar / permutation tests and Wilson CIs strictly on **unique tasks** (averaged/aggregated properly across EA seeds, never cherry-picking `seed=0`). If keeping repeated subsampling, apply the **Nadeau–Bengio corrected resampled t-test**. Add paired permutation/McNemar tests and CIs to every transfer and LODO row in Table 5.4.

### Major Comment 4 — Component Hygiene, Hyperparameter Discipline & Contradictory Ablations
- **Location:** Sections 4.2–4.3, 5.2 (Tables A & B), 5.3 (Sub-Bank), 5.4.
- **Observation:** Five internal inconsistencies remain unresolved:
  1. `Memetic 1-Swap` changes zero metrics on Dream (`0.3496` vs. `0.3496`) and `-0.0001 SHV` on LLaDA.
  2. `SoftPass@K` hurts `HV Full` on both models (`0.4847 vs. 0.4861` LLaDA; `0.3922 vs. 0.3956` Dream) and barely moves LLaDA `SHV` (`+0.02pp`).
  3. `SmoothVote@K` helps LLaDA strongly (`+3.66pp SHV`) but *hurts* Dream on `Vote@4` (`0.5349 vs. 0.5368`) and `HV3` (`0.3634 vs. 0.3662`).
  4. `A-SQD` (`alpha_w = 0.35`, untuned) hurts In-Model on both models yet is swapped in as the Transfer headline.
  5. On Dream, `prior_only_conf` (`M=8`) decisively beats `full_24` (`M=24`) (`SHV 0.3680 vs. 0.3496`, `+1.84pp`), and `Z-Vote@4` degrades Dream across every `MO` variant and degrades 4/6 cross-model transfer rows (while secretly using transductive target-batch statistics).
- **Why It Matters:** Keeping dead components ("Memetic"), unvalidated magic weights (`alpha_w=0.35`), unexplained cross-model reversals (`SmoothVote`, `Z-Vote`, `prior_only_conf`), and separate In-Model vs. Transfer winners erodes confidence that the method is principled rather than over-engineered to one split.
- **Concrete Requested Action:** (a) Either drop `Memetic 1-Swap` (renaming cleanly to NSGA-II) or prove its necessity on a scaled-up $M \ge 100$ bank with runtime/convergence ablations. (b) Commit to **one unified algorithm** (either `SQD` everywhere, or tune `alpha_w` strictly via inner-loop train CV—never post-hoc—and report sensitivity across $\alpha_w \in \{0, 0.1, 0.25, 0.35, 0.5, 0.75\}$). (c) Diagnose and explain the Dream `SmoothVote` / `prior_only_conf` / `Z-Vote` reversals (e.g., Dream's `16%` invalid rate + smaller `0.019` cross-mode confidence offset vs. LLaDA's `5%` invalid rate + `0.042` offset; and examine whether `neg_entropy` should be pruned automatically by a train-only quality filter!). (d) Remove transductive target-batch normalization from zero-shot `Z-Vote@4` (use source-train stats or online running stats only).

### Major Comment 5 — Baseline Completeness, Fair `OSE` Tuning & Calibration-Cost Accounting
- **Location:** Sections 1.2, 2, 5.1–5.3.
- **Observation:** (i) None of `ReMDM`, `EB-Sampler`/`Fast-dLLM++`, `UnMaskFork`, or `Evolutionary Decoding` are benchmarked. (ii) `OSE` is run only at a single fixed `temp=0.35` with `confidence`, which severely underperforms on LLaDA Sudoku (even `greedy_default_k1` at `0.5200` beats `ose_k4` `Vote@4 = 0.5115`!). (iii) On `Countdown-3`, `Oracle(OSE12) = 0.700 > Oracle(24) = 0.640` on LLaDA and `MO-Knee` loses to `OSE-K4` on `Vote@4` on both models, showing the `M=24` bank lacks higher-temperature exploration (`temp >= 0.35`). (iv) `SO-EvoTeam` and `Scalarized-SO-Sweep` objective definitions are omitted from Section 4/5. (v) Claims of "identical `K × T` NFE to `OSE-K`" omit the offline Stage-1 GPU extraction (`~3.7–4.3` GPU-hours per model on `N_tr=75`) and ground-truth verifier supervision required on `train`.
- **Why It Matters:** Without a tuned `OSE` baseline, a modern non-OSE dLLM baseline, explicit definitions of `SO-EvoTeam`/`Scalarized-Sweep`, and transparent accounting of offline calibration cost, the practical advantage over zero-shot test-time scaling is overstated.
- **Concrete Requested Action:** (a) Tune `OSE` temperature (`temp in {0.1, 0.2, 0.35, 0.5}`) and base rule (`confidence` vs. `margin`) on `train` (giving `OSE-Tuned-K4`), and include at least one higher-temp stratum (`t=0.35` or `0.5`) in the policy bank to fix `Countdown-3`. (b) Add at least 1–2 training-free dLLM baselines from Table 2 (e.g., `ReMDM` or `Fast-dLLM`/`EB-Sampler` with multi-seed sampling, or `UnMaskFork` at matched NFE). (c) Explicitly write out the exact fitness functions of `so_evoteam_k4`, `scalarized_sweep_k4`, and `dpp_k4` (including whether `dpp_k4` uses exact or greedy MAP inference and the exact same $L$ matrix as `SQD`). (d) Report both **amortized NFE** (showing the break-even number of test queries $N_{\text{test}}^*$ at which Stage-1 extraction cost is amortized) and **zero-shot transfer NFE** (where offline extraction on target is genuinely zero).

### Major Comment 6 — Native BF16 Validation & Expanded Benchmark Scale
- **Location:** Sections 1, 3, 5.1, 6 (Limitations #1 & #8).
- **Observation:** All `10,800` rollouts use 4-bit NF4 quantization on `N=50` short-horizon tasks per domain (`4×4` Sudoku, 3-number Countdown, 50 GSM8K).
- **Why It Matters:** Quantization-induced logit distortion directly threatens the paper's core empirical discoveries (C1) and policy rankings; `N=50`/domain leaves ~`25` test items per domain per split, causing wide uncertainty and inability to resolve `1–3pp` differences vs. `DPP`.
- **Concrete Requested Action:** Re-run extraction in **native BF16** (at minimum full BF16 verification across both models, ideally adding a third checkpoint such as `LLaDA-1.5` or `LLaDA2.0` as noted in Section 6) and scale benchmark size to at least **`N = 150–200` tasks/domain** (`450–600`/model), ideally including a non-toy domain (e.g., full `GSM8K` slice + `MATH` or code generation, or larger `6×6` Sudoku / `Countdown-4`).

### Major Comment 7 — Track Positioning (EMO vs. EML) & Theoretical Depth
- **Location:** Title, Abstract, Sections 1.3, 4.2.
- **Observation:** Submitted primarily to **EMO** with thin theoretical analysis (only noting concavity of `1 - delta^m` and Schur-product PSD of `L`) and off-the-shelf NSGA-II.
- **Why It Matters:** In EMO, reviewers expect either (1) genuine multiobjective algorithmic/theoretical contributions (operators, front geometry/non-convexity proofs, large-scale scalability, convergence diagnostics) or (2) a hard, indisputably multi-objective real-world problem where EMO decisively beats scalarization and random search. Currently neither holds.
- **Concrete Requested Action:** (a) Either strengthen the EMO core (non-enumerable search space, empirical verification of Pareto front non-convexity justifying Pareto dominance over scalarization, theoretical generalization/consensus error bound linking `SoftPass` + `SmoothVote` + `W_{ab}` wrong-answer collisions to test `Vote@K` error, and standard EMO convergence/IGD metrics), **OR** flip the primary track to **EML** (*Evolutionary Machine Learning*) while still scaling the policy search space so evolutionary search beats exact/greedy/DPP baselines.

---

## 5. Minor Comments, Theory/Presentation & Figure Critique

- **Missing baseline & metric definitions:**
  - `so_evoteam_k4`, `scalarized_sweep_k4` (5 weights $w \in \{0, 0.25, 0.5, 0.75, 1.0\}$ over *which two* of the three objectives? What happens to `f_3`?), `antithetic_k4`, `dpp_k4`, and `greedy_submod_k4` are never formally defined in Section 4/5.
  - How is `ECM` formally defined? Given the Dream `ECM Pass = 2.0×` discrepancy (`0.6523` vs. `OSE-K8` `0.7101`), provide the exact piecewise-linear interpolation formula and stop rounding up to unattained grid points.
  - In `SmoothVote@K` (Section 4.2), define behavior when *all* $K$ policies emit `__INVALID__` ($T_i(S) = \emptyset$; presumably contribution `0`, state explicitly).
- **Mathematical nuance in `A-SQD`:** In $W_{\text{psd}} = W + \text{diag}(\max(0, 1 - \text{diag}(W)))$, a policy with a high `__INVALID__` rate has near-zero off-diagonals $W_{ab} \approx 0$ and unit diagonal $1$, making it look maximally *orthogonal* in $W_{\text{psd}}$! Prove or test whether `__INVALID__` masking biases `A-SQD` (especially on Dream where invalid rate reaches `36%`), and consider treating `__INVALID__` explicitly as a shared failure mode or documenting the exact interaction with $q_j$. Also note mathematically that while $\log\det(L_{S,S})$ is submodular for PSD $L$, it is **not guaranteed monotone** when $q_j \le 1.05$ gives eigenvalues $< 1$—clarify this rather than leaving readers to assume monotonicity.
- **Theoretical opportunity:** A concise theorem bounding plurality-vote failure probability in terms of pairwise wrong-answer collision probability $W_{ab}$ and individual error rates (extending Condorcet / correlated-voter bounds to multi-class outputs with invalid abstentions) would immediately elevate the theoretical depth of `A-SQD` beyond a heuristic matrix blend.
- **Presentation & consistency checks:**
  - Table A/B bolding is inconsistent: e.g., in Table A, `mo_wo_memetic` has `Vote@4 = 0.6203` and `SHV = 0.4544`, *and* `mo_evoteam_k4_knee` is also bolded at `0.6201` and `0.4543` (`mo_wo_softpass` `HV Full = 0.4861` and `mo_evoteam` `0.4847` are both bolded!). Only bold the true best (and statistically tied entries, if explicitly defined as such).
  - Section 3.3 `MaskCross` tests only 2 of the 3 domains (`48 sudoku_hard + 48 countdown3`, omitting `GSM8K`) and one crossover operator (remasking disagreeing tokens); soften C4's claim from "why token-level crossover fails" to "why disagreement-remasking token crossover fails on structured reasoning constraints."
  - In Section 5.5, `Pass@4` `p_holm` values are omitted completely even though the Abstract cites `p_holm <= 0.0293` right next to `+10.7–11.6pp Pass@4`. Report the full $p_{\text{raw}}$ / $p_{\text{holm}}$ matrix for `Pass@4`, `Vote@4`, `SingleHV`, and `HV3` in a clean table or appendix.
  - Check `best_single_oracle_k1` (`0.5880` LLaDA, `0.4213` Dream) vs. Section 1.1 overall bank max (`0.580` LLaDA, `0.413` Dream): briefly explain that `0.5880 / 0.4213` is the mean over 10 test splits of the per-split test oracle (which slightly exceeds the full-150 single-policy max due to split-level max selection).
- **Figure Critique (Critical for an 8-page GECCO submission):** The dossier currently contains only text and tables. For a GECCO 2027 EMO/EML camera-ready manuscript, the following figures are essential (and avoid crowded decorative plots):
  1. **Fig. 1 (Empirical Phenomenon — 2-panel):** (a) $24$-policy rank/accuracy heatmap across `2 models × 3 domains` vividly exposing the `center_out__margin__t00` `78% → 0%` inversion; (b) pairwise wrong-answer collision matrix $W$ vs. `OSE` error correlation.
  2. **Fig. 2 (EMO Pareto Front & Generalization Geometry — 2-panel):** Train vs. Test 2D `(Pass@4, Vote@4)` Pareto fronts for `Exact-PF`, `MO-v2`, `MO-v1`, `Random-Pareto`, `Scalarized-Sweep`, `DPP`, `Greedy-Submod`, and `OSE` scaling curve (`K=2,4,8,12`), with arrows linking each train-selected `{Cov, Knee, Vote}` point to its test realization (honestly showing generalization shift and non-convexity).
  3. **Fig. 3 (EMO Convergence & Scalability):** Anytime `HV` (and `IGD+` to `Exact-PF`) vs. function evaluations for `NSGA-II` vs. `Random-Pareto` vs. `Scalarized-Sweep` across both $M=24$ and the expanded non-enumerable bank ($M \ge 100$ or continuous policy space), plus `K in {2, 4, 8}` scaling curves with error bars.
  4. **Fig. 4 (Transfer & Break-Even NFE):** Zero-shot cross-model / LODO grouped bars with 95% CIs + amortized NFE break-even plot vs. `OSE-Tuned`.

---

## 6. Prioritized "Path to Clear Accept (>= 8/10)" Action Checklist

Below are the **top 5 highest-ROI actions** required to move this paper from **4/10 (Weak Reject)** to **8+/10 (Clear Accept)** at GECCO 2027:

1. **[GPU-Required] Validate in Native BF16, Scale Dataset (`N >= 150`/[agy] print timeout after 6m0s with turn in progress; returning partial output
error: print timeout after 6m0s with the turn still in progress; the response is partial
AGY_ERROR: {"short_error":"print timeout after 6m0s with the turn still in progress; the response is partial","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}
