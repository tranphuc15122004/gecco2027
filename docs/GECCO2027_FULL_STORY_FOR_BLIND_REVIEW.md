# MO-EvoTeam: Fault-Tolerant Multi-Objective Evolution of Transferable Unmasking Order Teams for Masked Diffusion Language Models

**Authors:** Anonymous Authors (Double-Blind Submission)  
**Target Venue:** GECCO 2027 (ACM `sigconf`, 8 pages + references)  
**Primary Track:** EMO (*Evolutionary Multiobjective Optimization*) · **Secondary Track:** EML (*Evolutionary Machine Learning*)  
**Artifact Status:** Working full-story manuscript dossier compiled strictly from completed empirical outputs for independent double-blind peer review.

---

## Abstract

Masked diffusion language models (dLLMs) generate tokens iteratively in arbitrary parallel orders, creating a combinatorial inference-time control space absent from causal autoregressive (AR) models. Yet existing decoding methods optimize a *single* trajectory policy per checkpoint, while order-space test-time scaling (`OSE`, ICLR 2027) draws i.i.d. perturbations around a single default heuristic. Across 300 reasoning tasks spanning `Sudoku-Hard`, `Countdown-3`, and `GSM8K` on two architecturally distinct frozen dLLMs (`LLaDA-8B-Instruct` and `Dream-v0-Instruct-7B`, 10,800 rollouts, `NaN=0`), we uncover three phenomena: (i) unmasking policy accuracy varies by `3.6x–3.9x` overall and `0%–78%` on `Sudoku-Hard`, (ii) policy rankings shift sharply across domains and flip across architectures (e.g., `center_out__margin__t00`: `78%` on LLaDA Sudoku vs `0%` on Dream Sudoku), and (iii) co-failing policies emit identical wrong answers up to `83.3%` of the time. We also provide a controlled negative result on 115 wrong-parent pairs showing that token-level two-parent crossover (`MaskCross`) fails to beat matched-NFE mutation or `OSE`. We propose **MO-EvoTeam v2**, which decouples GPU-once extraction of an `M=24` full-factorial policy bank (`4 priors x 3 score rules x 2 noise levels`) from CPU-side multi-objective subset evolution (`NSGA-II`) optimizing fault-tolerant submodular `SoftPass@K`, tie-unbiased `SmoothVote@K`, and positive-semidefinite Spectral Quality–Diversity (`SQD`) with an Answer-Aware wrong-answer collision extension (`A-SQD`). At `K=4` (`10` stratified splits `x 10` seeds), **MO-EvoTeam v2** significantly outperforms `OSE-K4` (`+10.7–11.6pp Pass@4`, `+10.9–17.5pp Vote@4`, `p_holm <= 0.0293`, `ECM Pass = 2.0x`, `ECM Vote > 3.0x`), outperforms `v1` (`+1.5–1.6pp Pass`, `+2.7–2.9pp Vote`, `p_holm = 0.0234–0.0312` on LLaDA), achieves the highest Full-Front 2D Hypervolume on both models (`0.4847` LLaDA, `0.3922` Dream), and leads zero-shot cross-model (`LLaDA->Dream`: `0.627/0.553`) and 6-fold leave-one-domain-out transfer (`0.660/0.560`) with `A-SQD`. *(198 words)*

---

## 1. Introduction

Masked diffusion language models (dLLMs) such as LLaDA-8B (trained from scratch without causal masking) and Dream-7B (initialized from AR Qwen2) generate text by iteratively unmasking a sequence initialized with `[MASK]` tokens over `T` denoising steps. Unlike autoregressive (AR) LLMs constrained to left-to-right decoding, dLLMs offer an explicit **order-of-generation** degree of freedom at every step.

### 1.1 The Paradox of Unmasking Order
Prior training-free decoders (`Fast-dLLM`, `EB-Sampler`, `Fast-dLLM++`, `P2`, `LogicDiff`, `ReMDM`, `Frequency-Aware Remasking`) and RL controllers (`Learning Unmasking Policies`, `ReMaRL`) all search for a **single** optimal decoding rule tuned to one checkpoint. However, in frozen dLLMs, individual unmasking heuristics behave erratically:
- On our `M=24` full-factorial bank (`4 positional priors x 3 scoring rules x 2 order-noise temperatures`), overall accuracy spans **`0.160 -> 0.580` on LLaDA-8B (`3.6x`)** and **`0.107 -> 0.413` on Dream-7B (`3.9x`)**, with `Sudoku-Hard` spanning **`0.0% -> 78.0%`** (LLaDA) and **`0.0% -> 62.0%`** (Dream).
- Within the same model, pairwise cross-domain Spearman rank correlations are weak or near zero (`LLaDA`: `0.157–0.292`, all `p > 0.16`; `Dream`: `countdown3 vs gsm8k = -0.021, p = 0.922`). Across architectures, identical policies can completely invert (`center_out__margin__t00`: `78.0%` on LLaDA Sudoku vs `0.0%` on Dream Sudoku).
- When scaling test-time compute, i.i.d. sampling around a single heuristic (`OSE`, ICLR 2027) wastes rollouts on correlated errors and yields poor majority-vote accuracy (`Vote@4 = 0.5115` LLaDA, `0.3597` Dream), while co-failing policies collide on the *exact same wrong answer* (`P(y_a = y_b | both wrong & valid)` ranges from `0.0%` to `83.3%`).

### 1.2 Problem Formulation & Gap
Given a frozen dLLM (no fine-tuning, no RL, no external PRM/LLM-judge), a reusable bank of `M` factorized unmasking policies `Pi = {pi_1, ..., pi_M}`, and a fixed parallel test-time budget of `K` trajectories (identical `K x T` NFE to `OSE-K`), we seek a set of fixed-cardinality teams `S subseteq {1, ..., M}`, `|S| = K`, that Pareto-optimize:
1. **`Pass@K`** (verifier-assisted coverage: at least 1 of `K` trajectories solves the task),
2. **`Vote@K`** (strictly verifier-free consensus: normalized plurality-vote answer is correct), and
3. **Out-of-sample / OOD generalization** across held-out tasks (*In-Model*), held-out domains (*Leave-One-Domain-Out*), and heterogeneous backbones (*Zero-Shot Cross-Model Transfer `LLaDA <-> Dream`*).

Existing methods leave this niche unoccupied: `OSE` draws i.i.d. samples; `UnMaskFork` (ICML 2026) and `Reward-Guided Stitching` (NeurIPS 2026) require dynamic MCTS trees or external PRMs; `Evolutionary Decoding` (2026) mutates logits within a single chain; `Top-K` collapses under distribution shift; `Greedy-Submodular` optimizes only monotone coverage (`Pass@K`) and hurts `Vote@K`; and `k-DPP` operates purely on binary correctness matrices without optimizing non-submodular, non-monotone `Vote@K` or modeling wrong-answer collisions.

### 1.3 Contributions
- **C1 (Empirical Discovery):** Quantitative characterization on `300` tasks (`10,800` GPU rollouts) of `3.6x–3.9x` policy spread, near-orthogonal cross-domain rankings, cross-architecture inversions, wrong-answer voting collisions (`0%–83.3%`), and cross-policy confidence miscalibration (`+0.042` mean shift vs `+0.025` correctness signal).
- **C2 (Algorithm — `MO-EvoTeam v2`):** A two-stage *GPU-Once, CPU-Evolution* framework coupling an `M=24` full-factorial policy bank with fixed-cardinality **Memetic NSGA-II** optimizing three generalization-aware objectives: fault-tolerant submodular `SoftPass@K`, tie-unbiased `SmoothVote@K`, and PSD Spectral Quality–Diversity (`SQD`) plus an Answer-Aware dual-Gram extension (`A-SQD`).
- **C3 (Comprehensive Benchmarks & Transfer):** Evaluation across `2` dLLM families (`LLaDA-8B`, `Dream-7B`) x `3` reasoning domains (`Sudoku-Hard`, `Countdown-3`, `GSM8K`) against `13+` baselines including `OSE`, `Top-K`, `Greedy-Submodular`, `k-DPP`, `Antithetic`, `SO-EvoTeam`, `Scalarized-SO-Sweep`, and matched-budget `Random-Pareto`, using `10` stratified splits `x 10` seeds, `SingleHV`, fair `3-Point HV`, `Full-Front 2D HV`, `ECM`, `Z-Vote@4`, Wilcoxon + Holm–Bonferroni, Wilson 95% CIs, and McNemar exact tests.
- **C4 (Mechanistic Negative Result):** Controlled ablation on `115` wrong-parent pairs (`57` LLaDA + `58` Dream) demonstrating why token-level two-parent crossover (`MaskCross`) fails against matched-NFE single-parent mutation and `OSE`, justifying shifting the evolutionary genotype to factorized order-policy teams.

---

## 2. Related Work (Summary of 36 Verified References)

Our positioning spans three threads:
1. **dLLM Foundations & Unmasking Control:** Discrete diffusion foundations (`D3PM`, `SEDD`, `MDLM`, `MD4`) enabled open-weight dLLMs (`LLaDA`, `LLaDA 1.5`, `LLaDA2.0`, `Dream-7B`). Training-free single-trajectory decoders (`Fast-dLLM`, `EB-Sampler`, `Fast-dLLM++`, `P2`, `LogicDiff`, `ReMDM`, `Frequency-Aware Remasking`) and RL controllers (`Jazbec et al.`, `ReMaRL`) all optimize a *single* trajectory policy for one checkpoint.
2. **Test-Time Scaling & Correlated Sampling:** AR scaling relies on self-consistency, repeated sampling (`pass@k`), and compute-optimal allocation; `QuasiMoTTo` couples AR rollouts via QMC sequences preserving marginals. For dLLMs, `OSE` (ICLR 2027) perturbs position rankings i.i.d. via Plackett–Luce noise; `UnMaskFork` uses MCTS branching; `Reward-Guided Stitching` requires an external PRM; `Evolutionary Decoding` mutates block logits inside a single chain.
3. **EMO Ensemble Selection & LLM Evolution:** Classic EMO/ensemble work (`NSGA-II`, `MAP-Elites`, `NCL`, `DIVACE`, `Pareto Ensemble Pruning`) plus subset baselines (`Greedy-Submodular`, `k-DPP`) motivate multi-objective team selection. LLM-evolution frameworks (`ELM`, `EvoPrompt`, `Promptbreeder`, `FunSearch`) evolve *text artifacts*; we show token-level recombination fails for frozen dLLMs and instead evolve transferable order-policy teams.

| Method | Model | Search / Control Space | Correlated Team (`K`) | No Ext. PRM/RL | Joint `Pass@K` & `Maj@K` | Cross-Arch. Transfer |
|---|---|---| :---: | :---: | :---: | :---: |
| ReMDM / Freq.-Aware Remask | dLLM | Remasking schedule (single traj.) | No | Yes | No | No |
| EB-Sampler / Fast-dLLM / ++ | dLLM | Parallel commit rule (single traj.) | No | Yes | No | No |
| Learning Unmask. Pol. / ReMaRL | dLLM | RL single-trajectory policy | No | No (RL) | No | No |
| QuasiMoTTo | AR LLM | QMC token-CDF coupling | Yes | Yes | Partial (`Pass@K`) | No |
| UnMaskFork | dLLM | MCTS deterministic branching | Partial (tree) | Yes | No | Partial (multi-model) |
| Reward-Guided Stitching | dLLM | Step-level PRM stitching | Partial (pool) | No (PRM) | No | No |
| Evolutionary Decoding | dLLM | Block-wise logit mutation | No | Yes | No | No |
| OSE (ICLR 2027) | dLLM | i.i.d. Plackett–Luce order | No (i.i.d.) | Yes | Partial (vote) | No |
| **MO-EvoTeam (Ours)** | **dLLM** | **Factorized order-policy teams** | **Yes** | **Yes** | **Yes** | **Yes** |

---

## 3. Empirical & Mechanistic Analysis

All measurements below are extracted directly from the `6` cached banks (`150` tasks/model = `50` `Sudoku-Hard` + `50` `Countdown-3` + `50` `GSM8K`, `M=24` policies + `12` dedicated i.i.d. `OSE` draws at `temp=0.35`, `10,800` rollouts total, `NaN=0`) and the controlled `D1` pilot (`115` wrong-parent pairs).

### 3.1 Policy Sensitivity & Factorial Main Effects
| Model / Domain | `min -> max` (mean) | `Oracle(24)` / `Oracle(OSE12)` | `score_mode` (`conf` / `margin` / `neg_ent`) | `prior` (`unif` / `ltr` / `center` / `2nd`) | `temp` (`0.0` / `0.25`) |
|---|---:|---:|---:|---:|---:|
| `LLaDA / sudoku_hard` | `0.000 -> 0.780` (`0.499`) | `0.940 / 0.880` | `0.623 / 0.608 / 0.268` | `0.553 / 0.360 / 0.480 / 0.603` | `0.627 / 0.372` |
| `LLaDA / countdown3` | `0.100 -> 0.480` (`0.305`) | `0.640 / 0.700` | `0.325 / 0.330 / 0.260` | `0.317 / 0.333 / 0.293 / 0.277` | `0.307 / 0.303` |
| `LLaDA / gsm8k` | `0.240 -> 0.620` (`0.413`) | `0.900 / 0.840` | `0.450 / 0.438 / 0.353` | `0.420 / 0.530 / 0.380 / 0.323` | `0.415 / 0.412` |
| `Dream / sudoku_hard` | `0.000 -> 0.620` (`0.332`) | `1.000 / 0.920` | `0.420 / 0.375 / 0.203` | `0.477 / 0.330 / 0.107 / 0.417` | `0.362 / 0.303` |
| `Dream / countdown3` | `0.140 -> 0.340` (`0.207`) | `0.780 / 0.740` | `0.230 / 0.188 / 0.203` | `0.197 / 0.213 / 0.200 / 0.217` | `0.193 / 0.220` |
| `Dream / gsm8k` | `0.140 -> 0.460` (`0.276`) | `0.840 / 0.720` | `0.323 / 0.318 / 0.188` | `0.310 / 0.310 / 0.233 / 0.250` | `0.297 / 0.255` |

- **No single factor dominates universally:** `ltr` leads LLaDA GSM8K (`0.530`) but collapses on LLaDA Sudoku (`0.360`); `second_half` leads LLaDA Sudoku (`0.603`) but lags on GSM8K (`0.323`); `center_out` crashes on Dream Sudoku (`0.107`, with `center_out__margin__t00 = 0.000` vs **`0.780` on LLaDA Sudoku**).
- **Rank-shift correlations:** Within LLaDA, pairwise cross-domain Spearman `rho` is `0.192` (`sudoku vs countdown`, `p=0.369`), `0.157` (`sudoku vs gsm8k`, `p=0.463`), `0.292` (`countdown vs gsm8k`, `p=0.166`). Within Dream, `countdown vs gsm8k` is **`-0.021` (`p=0.922`)**, `sudoku vs countdown` is `0.206` (`p=0.335`), and `sudoku vs gsm8k` is `0.500` (`p=0.013`). Between LLaDA and Dream on the full `M=24` bank, per-domain Spearman `rho` is `0.451–0.483` (`p=0.017–0.027`), and combined `rho = 0.614` (`p=0.001`).

### 3.2 Wrong-Answer Collisions, Confidence Miscalibration & Invalid-Answer Traps
- **Wrong-answer collision rate** `P(y_a = y_b | both wrong & valid)`: LLaDA mean `0.220 ± 0.166` (range `0.018–0.833`); Dream mean `0.193 ± 0.138` (range `0.000–0.803`).
- **Confidence miscalibration across `score_mode`:** On LLaDA, `margin` mean confidence is `0.9182` vs `neg_entropy` `0.8765` (a **`+0.0417` mode offset**, larger than the `+0.0251` correct-vs-wrong confidence gap!). On Dream, `margin` is `0.8957` vs `neg_entropy` `0.8767` (correct-vs-wrong gap `0.0306–0.0404`).
- **Solvable tie loss (`K=4` Split 0 Test, `N=75`, `DPP` team):** Ties occur in `29.3%` (`22/75`, LLaDA) and `44.0%` (`33/75`, Dream) of tasks. On non-tied tasks accuracy is `77.4%` (`41/53`) and `61.9%` (`26/42`). On tied tasks, the correct answer is *present among the tied candidates* in `63.6%` (`14/22`, LLaDA) and `48.5%` (`16/33`, Dream) of cases, yet raw `sum(conf)` tie-breaking recovers only `31.8%` (`7/22`) and `27.3%` (`9/33`).
- **Invalid extraction rate (`__INVALID__`):** Ranges `0.000–0.347` (mean `0.050`) on LLaDA and `0.013–0.360` (mean `0.160`) on Dream across the `24` policies.

### 3.3 Controlled Negative Result: Why Token-Level Crossover (`MaskCross`) Fails
Across `96` tasks/model (`48 sudoku_hard + 48 countdown3`) in the earlier sweet-spot pilot, we evaluated two-parent token-level crossover (`MaskCross`, remasking disagreeing tokens) strictly on pairs where **both parents are wrong**, balancing dual-parent token inheritance (`0.6827` LLaDA, `0.5744` Dream):

| Model | Wrong-Parent Pairs | `MaskCross` Rescue | `Random-Span` Rescue | `Mutation` Rescue | `OSE` (matched NFE) Rescue | Dual Inheritance (All Pairs) |
|---|---:|---:|---:|---:|---:|---:|
| `LLaDA-8B` | `57` (`31 cd + 26 sud`) | **`0.0352`** | `0.0352` | **`0.1241`** | **`0.1259`** | `0.6827` |
| `Dream-7B` | `58` (`34 cd + 24 sud`) | **`0.0161`** | `0.0185` | **`0.0323`** | **`0.0854`** | `0.5744` |

`MaskCross` never beats `Random-Span`, and trails matched-NFE `Mutation` (`3.5x` lower on LLaDA, `2.0x` lower on Dream) and `OSE` (`3.6x`–`5.3x` lower). Recombining conflicting partial token chains breaks global constraint consistency (e.g., Sudoku uniqueness, arithmetic balance). This directly motivates evolving **teams of unmasking order policies** rather than token strings.

### 3.4 Diagnosing Finite-Sample Overfitting in `MO-EvoTeam v1`
An initial `v1` formulation optimized `(Pass@K, Vote@K_hard, pdiv + uniform_stratum_balance)`. Diagnostic analysis across `10` splits (`N_train = 75`, `C(24,4) = 10,626` teams) revealed severe Winner's Curse overfitting:
- **`Train–Test Gap`:** `v1` `MO-Knee` / `MO-Cov` suffered **`+7.1 to +10.9pp` Pass gap** and **`+6.4 to +8.9pp` Vote gap** (vs only **`+3.7pp` Pass / `+3.1–4.7pp` Vote** for `DPP`).
- **Inverted `f3` signal (Pearson correlation across `1,000` random `K=4` teams, Split 0):**
  - `tr_pass`: `r(TePass)=+0.507 / +0.466`, but **`r(GapP)=+0.446 / +0.463`** (strong overfitting).
  - `pdiv` (`v1 f3` pairwise disagreement `mean(c_a != c_b)`): weak `r(TePass)=+0.109 / +0.282`, yet **`r(GapP)=+0.356 / +0.483`** — rewarding pairing `0%` weak policies with strong ones!
  - `logdet_dpp` (Spectral QD): strong `r(TePass)=+0.374 / +0.544`, `r(TeVote)=+0.220 / +0.500`, and **`r(GapP)=-0.042 / -0.013`** (anti-overfitting!).
  - Furthermore, uniform stratum balance forced teams to carry collapsed strata (`neg_entropy`: `0.198` avg on Dream; `center_out`: `0.180`).
  - Rank-0 Pareto front inflated to `11.0` (LLaDA) / `17.1` (Dream) points, polluting min-max normalization during `Knee` selection.

---

## 4. Method: `MO-EvoTeam v2`

`MO-EvoTeam v2` (*Fault-Tolerant & Answer-Aware Multi-Objective Evolutionary Team Selection*) operates in three decoupled stages with **zero test leakage**:

### 4.1 Stage 1: GPU-Once Factorial Policy Bank (`M = 24`)
At denoising step `t`, for every masked position `i in M_t` (`[MASK]` logits suppressed to `-inf` prior to softmax), policy `pi_j` scores positions via:
$$s_j^{(t)}(i) = \phi_{\text{mode}_j}(p_i^{(t)}) + b_{\text{prior}_j}(i) + \tau_j g_i^{(t)}, \qquad g_i^{(t)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0, 1)$$
The full-factorial design spans:
- **3 `score_mode` rules:** `confidence` (`max p`), `margin` (`p_(1) - p_(2)`), `neg_entropy`.
- **4 `positional_prior` biases:** `uniform` (`0`), `ltr` (`+0.18 -> -0.18`), `center_out`, `second_half`.
- **2 `order_temp` noise levels:** `0.0` (deterministic), `0.25` (fixed policy seed `2000+j`).

All policies share identical `(prompt_len + gen_len)` shapes and are decoded with zero-padding batches (`bs=4`, verified `1.0` exact token parity against `bs=1` on both models). Outputs are stored in SQLite WAL caches to produce `(C, Y, P)`: binary correctness `C in {0,1}^{N x M}`, strictly verifier-free canonical extracted answers `Y` (`-1` for `__INVALID__`), and mean token confidence `P`.

### 4.2 Stage 2: CPU Memetic NSGA-II (Train Split Only)
Genotype is a fixed-cardinality subset `S subseteq {1,...,M}`, `|S|=K`. Three objectives are maximized on `train`:
1. **Fault-Tolerant Submodular Coverage (`SoftPass@K`):**
   $$f_1(S) = \frac{1}{|I_{\text{tr}}|} \sum_{i \in I_{\text{tr}}} \big(1 - \delta^{m_i(S)}\big), \quad m_i(S) = \sum_{j \in S} C_{i,j}, \quad \delta = \frac{1}{K}$$
   Because `1 - delta^m` is strictly increasing and concave, `f_1` remains **monotone and submodular**, smoothly interpolating between `Pass@K` (`delta -> 0+`) and mean individual accuracy (`delta -> 1-`), penalizing fragile "1-hit" teams without tunable hyperparameters.
2. **De-Biased Expected Consensus (`SmoothVote@K`):**
   Let `T_i(S)` be the set of distinct valid canonical answers tied for maximum plurality count on task `i` (ignoring `__INVALID__`). Instead of memorizing noisy `sum(conf)` tie-breaks during search:
   $$f_2(S) = \frac{1}{|I_{\text{tr}}|} \sum_{i \in I_{\text{tr}}} \frac{\mathbb{I}[y_i^* \in T_i(S)]}{|T_i(S)|}$$
   (exact expectation under uniform random tie-breaking).
3. **Spectral Quality–Diversity (`SQD`) & Answer-Aware Extension (`A-SQD`):**
   Using train-only individual quality `q_j = 0.05 + mean(C_:,j)` and correctness cosine Gram `S^corr_{ab} = cos(C_:,a, C_:,b)` (PSD, unit diagonal), define `L = (q q^T) o S + eps I` (`eps = 1e-4`), and maximize:
   $$f_3(S) = \frac{1}{K} \log\det(L_{S,S})$$
   In the **`A-SQD`** variant (`alpha_w = 0.35`), we blend in an unconditional wrong-answer collision Gram matrix `W_{ab} = mean(1[C_{ia}=0 & C_{ib}=0 & y_{ia}=y_{ib} != INVALID])`, setting `W_psd = W + diag(max(0, 1 - diag(W)))` and `S = (1 - alpha_w) S^corr + alpha_w W_psd` (guaranteed PSD by Schur product theorem).

**Operators & Selection:** Intersection-preserving crossover (`p_c=0.7`), fixed-cardinality 1-swap mutation (`p_m=0.8`), NSGA-II non-dominated sorting + crowding distance (`pop_size=48`, `generations=60`, deduplicated memoized vectorized evaluation, `~1,155–1,164` unique evals/run), plus a lightweight **Memetic 1-Swap** pass around up to `6` Rank-0 front members. From the normalized 3D Rank-0 train Pareto front `[0,1]^3`, deployment teams are selected strictly on `train`:
- **`MO-EvoTeam-Knee`:** minimum Euclidean distance to `(1, 1, 1)`.
- **`MO-EvoTeam-Cov`:** weighted distance `(2.0, 0.5, 1.0)` favoring `f_1` anchored by `f_3`.
- **`MO-EvoTeam-Vote`:** weighted distance `(0.5, 2.0, 1.0)` favoring `f_2` anchored by `f_3`.

### 4.3 Stage 3: Matched-NFE Parallel Inference & `Z-Vote@K`
At test time, the `K` evolved policies run in parallel (`bs=K`, zero padding, exact same NFE as `OSE-K`). Default evaluation reports **raw `sum(conf)` tie-breaking `Vote@K`**. As a separate zero-label ablation applied identically to *every* method, **`Z-Vote@K`** standardizes each policy's confidence via z-score (`ref_conf = train` for In-Model; unlabeled target confidences for zero-shot transfer).

---

## 5. Experimental Setup, Results & Statistical Audit

### 5.1 Setup & Extraction Provenance
- **Models (frozen 4-bit NF4 Phase A; native BF16 Phase B planned):** `GSAI-ML/LLaDA-8B-Instruct` (Local Tesla T4, `6.61 GiB` peak VRAM) and `Dream-org/Dream-v0-Instruct-7B` (Colab T4, `6.59 GiB` peak VRAM).
- **Tasks (`N=50`/domain, `150`/model, `300` total):** `Sudoku-Hard` (`4x4, 9 blanks`, `L=64, T=20`), `Countdown-3` (safe-AST verifier, `L=64, T=20`), `GSM8K` (`#### <num>`, `L=128, T=32`). Extraction wall times: LLaDA `7724 / 6506 / 16329s`, Dream `7544 / 6023 / 13126s` (`NaN = 0` across all `6` banks).
- **Dedicated `OSE` baseline pool:** `12` separate i.i.d. draws (`uniform + confidence + temp=0.35`, seeds `9000..9011`) per task.
- **Evaluation Protocol:** `10` stratified 50/50 train/test splits `x 10` EA seeds (`pop=48, gen=60`), vectorized bit-exact evaluator (`workers=10`, `526.9s` wall time). `38/38 pytest` passed.
- **Metrics:** `Pass@K`, `Vote@K`, `Z-Vote@K`, `SingleHV` (`Pass x Vote` per split), **`3-Point Test HV`** (fair low-cardinality `{Knee, Cov, Vote}` front), **`Full-Front 2D Test HV`** (reference `(0,0)`), `ECM` vs `OSE` curve (`K_ose in {2,4,8,12}`), `Med[IQR]`, Wilson 95% CI (pooled `seed=0`, `N=750`), Wilcoxon signed-rank (split-level, two-sided) + Holm–Bonferroni, and McNemar exact paired tests.
- **Fair Multi-Point EMO Baselines:** `Scalarized-SO-Sweep` (5 convex weights `w in {0, 0.25, 0.5, 0.75, 1.0}`, mean `1,664–1,733` evals) and matched-budget `Random-Pareto` (mean `1,154.6–1,163.8` evals = exact match to `MO-EvoTeam`).

### 5.2 Main In-Model Results (`K = 4`, `10 splits x 10 seeds`)

**Table A — `LLaDA-8B-Instruct` (`N=150`, `Oracle(24)=0.8267`, `Oracle(OSE)=0.8067`, `ECM Pass=2.0x`, `ECM Vote>3.0x`)**

| Method | `Pass@4` (±std) | `Vote@4` (±std) | `Z-Vote@4` | `SingleHV` | `HV3` | `HV Full` | Tie |
|---|---:|---:|---:|---:|---:|---:|---:|
| `greedy_default_k1` | 0.5200 ± 0.0337 | 0.5200 ± 0.0337 | 0.5200 | 0.2715 | — | — | 0.000 |
| `mean_single_k1` | 0.4038 ± 0.0223 | 0.4038 ± 0.0223 | 0.4038 | 0.1636 | — | — | 0.000 |
| `best_single_oracle_k1` | 0.5880 ± 0.0479 | 0.5880 ± 0.0479 | 0.5880 | 0.3480 | — | — | 0.000 |
| `ose_k4` (ICLR'27) | 0.6239 ± 0.0415 | 0.5115 ± 0.0408 | 0.5081 | 0.3218 | 0.3218 | 0.3218 | 0.446 |
| `random_bank_k4` | 0.6763 ± 0.0374 | 0.5648 ± 0.0361 | 0.5504 | 0.3844 | 0.3844 | 0.3844 | 0.305 |
| `topk_indiv_k4` | 0.6533 ± 0.0462 | 0.5827 ± 0.0499 | 0.5733 | 0.3827 | 0.3827 | 0.3827 | 0.128 |
| `greedy_submod_k4` | **0.7400** ± 0.0268 | 0.5987 ± 0.0307 | 0.6040 | 0.4436 | 0.4436 | 0.4436 | 0.371 |
| `dpp_k4` | 0.7360 ± 0.0395 | 0.6040 ± 0.0382 | 0.6227 | 0.4456 | 0.4456 | 0.4456 | 0.276 |
| `antithetic_k4` | 0.6813 ± 0.0389 | 0.5893 ± 0.0278 | 0.5960 | 0.4024 | 0.4024 | 0.4024 | 0.361 |
| `so_evoteam_k4` | 0.7347 ± 0.0482 | 0.6120 ± 0.0312 | 0.6280 | 0.4509 | 0.4509 | 0.4509 | 0.267 |
| `scalarized_sweep_k4_knee` | 0.7212 ± 0.0379 | 0.6048 ± 0.0381 | 0.6125 | 0.4374 | 0.4686 | 0.4686 | 0.221 |
| `random_pareto_k4_knee` | 0.7275 ± 0.0391 | 0.6087 ± 0.0418 | 0.6155 | 0.4445 | **0.4705** | 0.4705 | 0.246 |
| `mo_v1_legacy_k4_knee` | 0.7151 ± 0.0500 | 0.5909 ± 0.0384 | 0.5944 | 0.4241 | 0.4477 | 0.4770 | 0.373 |
| `mo_wo_f3_k4_knee` | 0.7189 ± 0.0369 | 0.6040 ± 0.0387 | 0.6115 | 0.4354 | 0.4642 | 0.4716 | 0.221 |
| `mo_wo_softpass_k4_knee` | 0.7320 ± 0.0428 | 0.6187 ± 0.0378 | 0.6320 | 0.4541 | 0.4541 | **0.4861** | 0.293 |
| `mo_wo_smoothvote_k4_knee` | 0.7093 ± 0.0347 | 0.5872 ± 0.0440 | 0.5936 | 0.4177 | 0.4438 | 0.4815 | 0.343 |
| `mo_wo_memetic_k4_knee` | 0.7307 ± 0.0421 | **0.6203** ± 0.0335 | 0.6328 | **0.4544** | 0.4593 | 0.4847 | 0.269 |
| `mo_asqd_k4_knee` | 0.7213 ± 0.0375 | 0.6173 ± 0.0413 | 0.6120 | 0.4467 | 0.4575 | 0.4789 | 0.245 |
| **`mo_evoteam_k4_knee`** | 0.7307 ± 0.0421 | **0.6201** ± 0.0334 | **0.6331** | **0.4543** | 0.4593 | **0.4847** | 0.267 |
| **`mo_evoteam_k4_cov`** | 0.7347 ± 0.0428 | 0.6133 ± 0.0286 | 0.6293 | 0.4516 | — | — | 0.296 |
| **`mo_evoteam_k4_vote`** | 0.7293 ± 0.0454 | 0.6185 ± 0.0362 | 0.6280 | 0.4526 | — | — | 0.266 |

**OSE Scaling Curve (LLaDA):** `K=2: 0.4971/0.4331`, `K=4: 0.6239/0.5115`, `K=8: 0.7427/0.5713`, `K=12: 0.7907/0.5947`.

**Table B — `Dream-v0-Instruct-7B` (`N=150`, `Oracle(24)=0.8733`, `Oracle(OSE)=0.7933`, `ECM Pass=2.0x`, `ECM Vote>3.0x`)**

| Method | `Pass@4` (±std) | `Vote@4` (±std) | `Z-Vote@4` | `SingleHV` | `HV3` | `HV Full` | Tie |
|---|---:|---:|---:|---:|---:|---:|---:|
| `greedy_default_k1` | 0.3453 ± 0.0270 | 0.3453 ± 0.0270 | 0.3453 | 0.1200 | — | — | 0.000 |
| `mean_single_k1` | 0.2725 ± 0.0146 | 0.2725 ± 0.0146 | 0.2725 | 0.0745 | — | — | 0.000 |
| `best_single_oracle_k1` | 0.4213 ± 0.0344 | 0.4213 ± 0.0344 | 0.4213 | 0.1787 | — | — | 0.000 |
| `ose_k4` (ICLR'27) | 0.5365 ± 0.0355 | 0.3597 ± 0.0277 | 0.3552 | 0.1979 | 0.1979 | 0.1979 | 0.498 |
| `random_bank_k4` | 0.5767 ± 0.0281 | 0.4437 ± 0.0210 | 0.4396 | 0.2584 | 0.2584 | 0.2584 | 0.396 |
| `topk_indiv_k4` | 0.6053 ± 0.0427 | 0.5107 ± 0.0224 | 0.5147 | 0.3097 | 0.3097 | 0.3097 | 0.281 |
| `greedy_submod_k4` | 0.6480 ± 0.0401 | 0.4973 ± 0.0434 | 0.4933 | 0.3232 | 0.3232 | 0.3232 | 0.455 |
| `dpp_k4` | 0.6453 ± 0.0275 | 0.5387 ± 0.0378 | 0.5347 | 0.3484 | 0.3484 | 0.3484 | 0.372 |
| `antithetic_k4` | 0.5533 ± 0.0322 | 0.4253 ± 0.0234 | 0.4347 | 0.2360 | 0.2360 | 0.2360 | 0.429 |
| `so_evoteam_k4` | 0.6120 ± 0.0365 | 0.4840 ± 0.0485 | 0.4720 | 0.2973 | 0.2973 | 0.2973 | 0.432 |
| `scalarized_sweep_k4_knee` | 0.6409 ± 0.0312 | 0.5155 ± 0.0462 | 0.5164 | 0.3314 | 0.3548 | 0.3548 | 0.364 |
| `random_pareto_k4_knee` | 0.6351 ± 0.0344 | 0.5071 ± 0.0327 | 0.5072 | 0.3233 | 0.3625 | 0.3625 | 0.355 |
| `mo_v1_legacy_k4_knee` | 0.6373 ± 0.0442 | 0.5080 ± 0.0478 | 0.5060 | 0.3260 | 0.3582 | 0.3709 | 0.452 |
| `mo_wo_f3_k4_knee` | 0.6419 ± 0.0317 | 0.5143 ± 0.0461 | 0.5156 | 0.3311 | 0.3529 | 0.3568 | 0.371 |
| `mo_wo_softpass_k4_knee` | 0.6467 ± 0.0281 | 0.5204 ± 0.0314 | 0.5177 | 0.3370 | 0.3580 | **0.3956** | 0.357 |
| `mo_wo_smoothvote_k4_knee` | 0.6472 ± 0.0377 | 0.5368 ± 0.0486 | 0.5328 | 0.3490 | **0.3662** | 0.3918 | 0.372 |
| `mo_wo_memetic_k4_knee` | 0.6523 ± 0.0267 | 0.5349 ± 0.0383 | 0.5317 | 0.3496 | 0.3634 | 0.3922 | 0.362 |
| `mo_asqd_k4_knee` | 0.6387 ± 0.0312 | 0.5293 ± 0.0413 | 0.5240 | 0.3386 | 0.3535 | 0.3855 | 0.327 |
| **`mo_evoteam_k4_knee`** | 0.6523 ± 0.0267 | 0.5349 ± 0.0383 | 0.5317 | 0.3496 | 0.3634 | **0.3922** | 0.362 |
| **`mo_evoteam_k4_cov`** | 0.6464 ± 0.0277 | 0.5216 ± 0.0312 | 0.5181 | 0.3377 | — | — | 0.362 |
| **`mo_evoteam_k4_vote`** | **0.6560** ± 0.0259 | **0.5480** ± 0.0389 | **0.5427** | **0.3599** | — | — | 0.347 |

**OSE Scaling Curve (Dream):** `K=2: 0.3512/0.2749`, `K=4: 0.5365/0.3597`, `K=8: 0.7101/0.4332`, `K=12: 0.7893/0.4667`.

### 5.3 Budget Scaling (`K in {2, 4, 8}`), Per-Domain (`K=4`), and Sub-Bank Ablation
- **Budget Scaling `HV3` (`MO / DPP / GDiv / OSE`):**
  - LLaDA: `K=2: 0.387/0.385/0.390/0.220`; `K=4: 0.459/0.446/0.444/0.322`; `K=8: 0.512/0.497/0.473/0.426`.
  - Dream: `K=2: 0.247/0.238/0.224/0.105`; `K=4: 0.363/0.348/0.323/0.198`; `K=8: 0.426/0.401/0.400/0.308`.
- **Per-Domain `K=4` (`MO-Knee P/V` vs `DPP P/V` vs `OSE-K4 P/V`, `HV Full`):**
  - LLaDA `sudoku_hard`: `0.908/0.812` vs `0.900/0.800` vs `0.648/0.528` (`HV: 0.779/0.722/0.350`).
  - LLaDA `countdown3`: `0.560/0.424` vs `0.588/0.428` vs `0.579/0.476` (`HV: 0.309/0.259/0.285`).
  - LLaDA `gsm8k`: `0.700/0.600` vs `0.720/0.608` vs `0.660/0.505` (`HV: 0.503/0.440/0.338`).
  - Dream `sudoku_hard`: `0.872/0.820` vs `0.892/0.836` vs `0.560/0.508` (`HV: 0.807/0.748/0.329`).
  - Dream `countdown3`: `0.612/0.244` vs `0.592/0.232` vs `0.520/0.256` (`HV: 0.212/0.142/0.137`).
  - Dream `gsm8k`: `0.668/0.524` vs `0.668/0.488` vs `0.519/0.321` (`HV: 0.418/0.330/0.171`).
- **Sub-Bank Search-Space Ablation (`K=4`, `MO-Knee P/V`, `SHV`):**
  - LLaDA: `full_24 (M=24, Oracle 0.827): 0.731/0.620 (0.4544)` vs `prior_only_conf (M=8): 0.719/0.571 (0.4106)`, `temp0_only (M=12): 0.680/0.577 (0.3948)`, `mode_only_uniform (M=6): 0.649/0.517 (0.3370)`.
  - Dream: `full_24 (M=24, Oracle 0.873): 0.652/0.535 (0.3496)` vs **`prior_only_conf (M=8, Oracle 0.753): 0.665/0.552 (0.3680)`**, `mode_only_uniform (M=6): 0.591/0.469 (0.2782)`, `temp0_only (M=12): 0.561/0.464 (0.2631)`.

### 5.4 Zero-Shot Cross-Model Transfer & Leave-One-Domain-Out (`K = 4`)

| Transfer Axis | `rho (p)` | `MO-v2 SQD` (P/V/ZV) | `A-SQD` (P/V/ZV) | `MO-v1` (P/V) | `DPP` (P/V) | `GDiv` (P/V) | `Top-K` (P/V) | `OSE-K4` / `OSE-K8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LLaDA -> Dream` (combined) | `0.614 (.001)` | `0.607/0.533/0.513` | **`0.627/0.553/0.533`** | `0.587/0.513` | `0.607/0.533` | `0.620/0.507` | `0.533/0.467` | `0.549/0.376` · `0.700/0.421` |
| `Dream -> LLaDA` (combined) | `0.614 (.001)` | `0.733/0.593/0.593` | `0.733/0.593/0.593` | `0.753/0.567` | `0.733/0.593` | `0.693/0.587` | `0.673/0.607` | `0.647/0.511` · `0.751/0.553` |
| `LLaDA -> Dream` `sudoku_hard` | `0.483 (.017)` | `0.840/0.820/0.800` | `0.840/0.820/0.800` | `0.764/0.748` | `0.860/0.820` | `0.840/0.800` | `0.580/0.540` | `0.588/0.532` · `0.816/0.684` |
| `Dream -> LLaDA` `sudoku_hard` | `0.483 (.017)` | `0.880/0.800/0.760` | `0.880/0.800/0.760` | `0.860/0.820` | `0.880/0.800` | `0.880/0.820` | `0.880/0.800` | `0.684/0.536` · `0.832/0.672` |
| `LLaDA -> Dream` `countdown3` | `0.451 (.027)` | `0.600/0.260/0.280` | `0.600/0.260/0.280` | `0.600/0.200` | `0.520/0.220` | `0.500/0.200` | `0.540/0.240` | `0.524/0.272` · `0.644/0.232` |
| `Dream -> LLaDA` `countdown3` | `0.451 (.027)` | `0.480/0.320/0.340` | `0.480/0.340/0.360` | `0.440/0.380` | `0.480/0.400` | `0.480/0.400` | `0.520/0.340` | `0.588/0.492` · `0.652/0.452` |
| `LLaDA -> Dream` `gsm8k` | `0.454 (.026)` | `0.600/0.560/0.540` | `0.600/0.560/0.540` | `0.640/0.492` | `0.520/0.500` | `0.580/0.460` | `0.600/0.560` | `0.536/0.324` · `0.640/0.348` |
| `Dream -> LLaDA` `gsm8k` | `0.454 (.026)` | `0.760/0.620/0.620` | `0.760/0.620/0.620` | `0.760/0.620` | `0.760/0.620` | `0.760/0.620` | `0.700/0.620` | `0.668/0.504` · `0.768/0.536` |
| **LODO Average (6 folds)** | `0.148–0.492` | `0.660/0.553` | **`0.660/0.560`** | `0.625/0.524` | `0.663/0.543` | `0.633/0.533` | `0.623/0.537` | `0.598/0.443` |

### 5.5 Statistical Significance Summary (`Wilcoxon p_holm` & `McNemar exact`, `N_pooled = 750`)
- **LLaDA `HV Full` (`MO-EvoTeam v2` vs):** `ose=0.0293`, `random_bank=0.0293`, `topk_indiv=0.0293`, `greedy_submod=0.0293`, `dpp=0.0293`, `antithetic=0.0293`, `so_evoteam=0.0293`, `scalarized_sweep=0.1250` (`p_raw=0.0156`), `random_pareto=0.2227` (`p_raw=0.0371`), `mo_wo_f3=0.2188` (`p_raw=0.0313`), `mo_v1_legacy=1.0000`.
- **LLaDA `SingleHV` (`MO-Knee` vs):** `ose=0.0156`, `random_bank=0.0156`, `topk=0.0156`, `antithetic=0.0156`, **`mo_v1_legacy=0.0312`**, `dpp=1.0000`, `greedy_submod=1.0000`, `so_evoteam=1.0000`.
- **LLaDA `Vote@4` (`MO-Knee` vs):** `ose=0.0156`, `random_bank=0.0156`, `antithetic=0.0391`, **`mo_v1_legacy=0.0234`**, `topk=0.0938`, `dpp/gdiv/so=0.1523` (`p_raw=0.0820 / 0.0508 / 0.0625`).
- **Dream `HV Full` (`MO-EvoTeam v2` vs):** `ose=0.0293`, `random_bank=0.0293`, `topk=0.0352`, `greedy_submod=0.0293`, `antithetic=0.0293`, `so_evoteam=0.0293`, `random_pareto=0.0293`, `scalarized_sweep=0.0625` (`p_raw=0.0078`), `dpp=0.1094` (`p_raw=0.0156`), `mo_wo_f3=0.1875` (`p_raw=0.0313`), `mo_v1_legacy=0.5273`.
- **Dream `Vote@4` / `SingleHV` (`MO-Knee` vs):** `Vote` vs `ose/random_bank/antithetic=0.0156`, **`greedy_submod=0.0391`** (McNemar `p=0.00061`), `so_evoteam=0.0781`, `mo_v1=0.1523` (McNemar `p=0.00791`), `dpp=0.9688`; `SingleHV` vs `ose/random_bank/antithetic=0.0156`, `so_evoteam=0.0488`, `dpp=1.0000`.
- **Wilson 95% CIs (`N=750`, pooled `seed=0`):**
  - LLaDA `MO-Knee`: `Pass 0.7307 [0.6978, 0.7612]`, `Vote 0.6200 [0.5847, 0.6540]` vs `OSE-K4`: `Pass 0.6160 [0.5807, 0.6501]`, `Vote 0.5027 [0.4670, 0.5383]`.
  - Dream `MO-Knee`: `Pass 0.6533 [0.6186, 0.6865]`, `Vote 0.5413 [0.5056, 0.5767]` vs `OSE-K4`: `Pass 0.5427 [0.5069, 0.5780]`, `Vote 0.3813 [0.3473, 0.4166]`.

---

## 6. Explicit Limitations & Threats to Validity (Self-Audit)

1. **Quantization (4-bit NF4 vs BF16):** All reported paper-scale banks were extracted in 4-bit NF4 on Tesla T4 GPUs due to hardware access. Native BF16 confirmation on RTX 3090 / B200 is pending and must be completed before camera-ready claims about full-precision dLLMs.
2. **Combinatorial Search Space Size (`M = 24`):** For `K=4`, `C(24, 4) = 10,626` is directly enumerable on CPU in seconds! Why use `NSGA-II` instead of exact enumeration (or `Random-Pareto`, which matched `MO-v2`'s `~1,155` evals and tied/edged `HV3` on LLaDA `0.4705 vs 0.4593`)? Scaling to larger banks (`M=48–100`) or continuous priors would make enumeration intractable, and `MO-v2` clearly beat `Random-Pareto` on Dream `HV Full` (`0.3922 vs 0.3625, p_holm=0.0293`), yet reviewers may challenge the necessity of EA at `M=24, K=4`.
3. **Single-Point Statistical Separation vs `DPP-K4`:** On In-Model single deployment points (`Pass@4`, `Vote@4`, `SingleHV`), `MO-EvoTeam v2` beats `DPP-K4` on point estimates (`LLaDA SHV 0.4543 vs 0.4456`, `Dream Vote-point 0.656/0.548 vs 0.645/0.539`), but `MO-Knee` vs `DPP-K4` is **not** statistically significant after Holm–Bonferroni (`p_holm = 0.9688–1.0000`) at `N=150`.
4. **Fairness of `Full-Front HV`:** `Full-Front HV` aggregates `MO-EvoTeam`'s entire Pareto front against single-point baselines (`DPP`, `GDiv`, `TopK`) and 5-weight `Scalarized-Sweep`. Even on fair `HV3`, `Scalarized-Sweep` (`0.4686`) and `Random-Pareto` (`0.4705`) slightly exceed `MO-EvoTeam` (`0.4593`) on LLaDA.
5. **Ablation Redundancies & Split Between `SQD` and `A-SQD`:**
   - `Memetic 1-Swap` made zero difference (`0.4544 vs 0.4543` LLaDA, identical `0.3496` Dream) at `pop=48, gen=60` on `M=24`.
   - `w/o SoftPass` matched or slightly exceeded `MO-v2` on `HV Full` (`0.4861` vs `0.4847` LLaDA, `0.3956` vs `0.3922` Dream), though `SoftPass` improved `HV3` slightly on both (`+0.52–0.54pp`).
   - `SQD` leads In-Model while `A-SQD` (`alpha_w=0.35`, not cross-validated!) leads OOD transfer — risking appearance of post-hoc variant selection.
6. **Sub-Bank Finding on Dream & `Countdown-3` Weakness:** On Dream, `prior_only_conf` (`M=8`) beats `full_24` (`0.665/0.552`, `SHV 0.3680` vs `0.652/0.535`, `SHV 0.3496`). On `Countdown-3`, `Vote@4` trails `OSE-K4` on LLaDA (`0.424` vs `0.476`) and Dream (`0.244` vs `0.256`), and `Dream -> LLaDA countdown3` transfer trails `OSE-K4` (`0.480/0.320` vs `0.588/0.492`).
7. **Statistical Unit / Pseudo-Replication:** The `10` splits are overlapping 50/50 resamples of `N=150` tasks (and `pooled seed=0` `N=750` repeats tasks across splits, inflating McNemar sample size!), so `Wilcoxon` across splits is anticonservative without a corrected resampled t-test (Nadeau–Bengio) or non-overlapping `k`-fold CV.
8. **Missing Baselines & Larger Benchmarks:** No comparison yet against `UnMaskFork`, `Evolutionary Decoding`, or `ReMDM`; `N=50`/domain is modest (`150`/model); no `BF16` or third dLLM family (`LLaDA2.0` / `LLaDA-1.5`) yet.
