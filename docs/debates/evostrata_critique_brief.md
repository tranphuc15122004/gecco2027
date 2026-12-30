# `EvoStrata` Critique & Live 2025–2026 Literature Audit Brief

> **Purpose:** Independent, ruthless A*-conference peer critique of the proposed **`EvoStrata`** architecture (see [A_STAR_CLEAR_ACCEPT_ROADMAP.md](file:///home/tuantb/gecco2027/docs/A_STAR_CLEAR_ACCEPT_ROADMAP.md)) against **20 verified 2025–2026 arXiv papers** retrieved live from `export.arxiv.org` on `2026-12-29`.
>
> **Strict Grounding Rule:** Cite **ONLY** the verified arXiv IDs, dates, authors, and factual details below (or facts directly observed in this repo). Do **NOT** invent arXiv IDs, benchmark numbers, or unverified claims.

---

## 1. Current `EvoStrata` Proposal Summary (from `docs/A_STAR_CLEAR_ACCEPT_ROADMAP.md`)

1. **Preregistered `4 × 4` Time-Varying Schedule Bank (16 discrete schedules, no adaptive GPU leakage):**
   - **4 Position-Ranking Rules:** (1) `confidence`, (2) `top-2 margin`, (3) `neg_entropy`, (4) **temporal `neg_entropy → margin` transition** (normalized across denoising step `t`).
   - **4 Rank-Based Noise Schedules** (published rank-based Plackett–Luce `s_i(t) = -rank_t(i) + λ(t) G_i`): (1) constant `λ = 0.5`, (2) constant `λ = 4.0`, (3) linear cooling `4.0 → 0.5`, (4) linear heating `0.5 → 4.0`.
2. **Uncertainty-Only Depth-`≤ 2` Contextual Balanced Partition Tree (`L ≤ 4`, `n_min ≥ 48`):**
   - Uses strictly **4 step-0 model-internal surface features** (audited against `Domain-ID-Only` & `Permuted-Features`):
     `mean_entropy`, `entropy_std`, `mean_margin`, `left_right_entropy_imbalance`.
   - Each leaf outputs a **balanced `4 × 4` partition** of the 16 schedules (`4` strata of `4` schedules). At inference time, sample `1` schedule uniformly per stratum (randomly permuted across the 4 trajectories) → **exact conditional marginal preservation** w.r.t. the uniform mixture `P_mix(Y|x) = (1/16) Σ_m P_m(Y|x)`, preserving weak `Pass@4` dominance over i.i.d. draws from `P_mix`.
3. **Direct Deployment Objectives + Honest Optimizer Tournament:**
   - Balanced-swap **NSGA-II** (`pop=64, gen=64, 10 seeds`) optimizing `(Pass@4, Vote@4, -#splits)`; select highest inner-val `Pass@4` within `1 pp` of best inner-val `Vote@4` (tie-break: simplicity).
   - Matched-budget (`256 / 1,024 / 4,096` objective evals) comparators: Random balanced partitions, Row/Col stratification, Exhaustive static balanced partition, Greedy CART + exact leaf opt, Multi-start pair-swap local search, Matched-budget `Random-Pareto`, Logistic contextual router, `k-DPP`, `GDiv`, Exhaustive unrestricted 4-schedule team, Repaired `OSE-Tuned`, Repaired `ReMDM`, Repaired `EB-Sampler`.
4. **Benchmarks, Models, Compute & Timeline:**
   - **Primary checkpoints (2):** `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B` *(server also has local `LLaDA-8B-Base`, `Dream-v0-Base-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`)*.
   - **Benchmarks:** Dev (`240/model`: `80 GSM8K + 80 Countdown-4 + 80 MATH`); Locked Fresh Online Confirmatory (`1,600` unique prompts: `600 GSM8K + 500 Countdown-4 + 500 MATH-500`, `3` replicates each = `~192k` rollouts; `~246k` total trajectories).
   - **Hardware:** `1× NVIDIA B200` (`178.35 GiB`, `cc=10.0`, `~68 min` per `45,600` FP16 rollouts via 6× MPS → `~10–18h` total for `EvoStrata`).
   - **Deadline:** **27 days to GECCO 2027** (`Jan 18` Abstract / `Jan 25` Full Paper), OR option to target `ICML / NeurIPS / ICLR / COLM`.
5. **Known Repo Defects (MUST Fix Before Any New Runs):**
   - `src/pilots/idea_d/dllm_backend.py`: (a) **`OSE`** adds Gumbel noise to *confidence scores* (`p_i + τ·G_i`) instead of *negative ordinal ranks* (`-rank_i + λ·G_i`, `arXiv:2612.30508` Eq. 1); (b) **`ReMDM`** has `r_max = max(0, T_rem - M_masked) = 0` at `64/20` and `128/32` (`0` tokens ever remasked!); (c) **`EB-Sampler`** checks cumulative entropy sum with forced min-commit instead of `sum(H) - max(H) <= γ` (`arXiv:2505.24857` Eq. 2).
   - Static `M=48` (`C(48,4)=194,580`) enumerates exhaustively in **`5.6 CPU seconds`**; exact Vote-first (`68.0/56.7`) beats `MO-Knee` (`66.0/54.7`); `MO-EvoTeam` and `k-DPP` pick **3/4 (75%) identical policies** on both backbones.

---

## 2. Verified 2025–2026 arXiv Competitive Audit (20 Papers, Verified Live `2026-12-29`)

### Tier A — DIRECT COLLISIONS & CRITICAL THREATS to `EvoStrata`
1. **`HEX` — *Test-Time Scaling in Diffusion LLMs via Hidden Semi-Autoregressive Experts*** (`arXiv:2510.05040`, 2025-10-06, **ICLR 2026**; Jihoon Lee, Hoyeon Moon, Kevin Zhai, et al.):
   - Shows dLLMs implicitly learn a mixture of semi-autoregressive experts activated by generation/masking order; single fixed schedules collapse performance.
   - Training-free inference method **ensembles heterogeneous block-size schedules via majority voting** (`GSM8K` `24.72% → 88.10%`, `MATH` `16.40% → 40.00%`, `ARC-C` `54.18% → 87.80%`, `TruthfulQA` `28.36% → 57.46%`).
   - **[DIRECT COLLISION: training-free heterogeneous schedule ensembling + majority vote on dLLMs.]**
2. **`Reveal Policies in Diffusion Language Models`** (`arXiv:2612.37904`, **2026-12-22** — *1 week ago!*; Xingzi Xu, Karim Bouyarmane):
   - Characterizes the polytope of reachable final-answer laws under causal reveal policies; proves completed outputs depend on reveal policy iff conditionals are incompatible; derives **exact Bellman/occupancy programs** and an **exact finite-ensemble voting formula** predicting all 70 four-path compositions (`r = 0.94–0.96` on SVAMP & LLaDA GSM8K).
   - **CRUCIAL EMPIRICAL RESULT:** On held-out `GSM8K` with 4 full-length paths (tuned on train), **mixing reveal policies beats SC by `+2.0 pp` on `LLaDA-1.5` and TIES SC on `Dream-7B` — AND self-consistency that gives each path its own tuned temperature TIES the mix on BOTH models!**
   - **[DIRECT COLLISION: 4-path reveal-policy mixing & exact vote formula on LLaDA/Dream GSM8K + major empirical warning that hetero-temp SC ties it!]**
3. **`From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models`** (`arXiv:2612.14222`, **2026-12-09**; Devichand Budagam, Chaitanya Manem, Pratik Prabhanjan Brahma, Emad Barsoum, et al.):
   - Across `6 schedulers × 3 MDLMs × 4 tasks × 3 budgets`, shows scheduler rankings are **unstable** across configs.
   - Decomposes generation error into **prediction error** vs **selection error** with **early-step observable proxies**.
   - **Per-input contextual routing:** choosing a scheduler per input after a few denoising steps recovers `69–85%` of best-scheduler gain over random while saving `58–64%` compute.
   - **[DIRECT COLLISION: cross-model scheduler instability + early-step observable proxy contextual routing!]**
4. **`Learning Stratified Policies for Inference-Time Objectives`** (`arXiv:2611.23154`, **2026-11-17**; Mridul Mahajan, Xuezhou Zhang, Aldo Pacchiano):
   - Explicitly coins **"stratified policies"** — allocating a `k`-sample inference budget across a population of `k` complementary policies (1 draw each) instead of i.i.d. draws from a single policy.
   - Realized via separate **LoRA adapters** trained on a shared backbone for `pass@k` (requires training per task/backbone, unlike training-free order scheduling).
   - **[DIRECT COLLISION: exact "stratified policies" terminology & `k`-policy budget allocation framing!]**
5. **`LOCKR: A Hidden-State Trajectory-Guided Planner for Detecting and Repairing Stable-but-Wrong Lock-In in Diffusion Language Models`** (`arXiv:2609.27220`, **2026-09-23**; Guoshenghui Zhao, Tan Yu, Weijie Zhao):
   - Identifies **"stable-but-wrong lock-in"** (answer stabilizes early around an incorrect value).
   - **CRITICAL RESULT:** Shows **surface-level decoding signals (`confidence`, `entropy`, `margin`, `answer stability`) are INSUFFICIENT** to distinguish correct vs wrong lock-in — **hidden-state trajectories** outperform both surface signals and single hidden snapshots (`+2.21` to `+5.37 pp` across 2 dLLMs × 3 math benchmarks, `22–41%` repair rate).
   - **[DIRECT THREAT: directly undermines `EvoStrata`'s reliance on 4 step-0 surface entropy/margin features!]**

### Tier B — Close Test-Time Scaling, Remasking, & Evolutionary dLLM Competitors
6. **`OSE` — *Sample the Order, Not the Token*** (`arXiv:2612.30508`, **2026-12-18**; Maryam Hashemzadeh, Jerry Huang, Sarath Chandar, et al.): One-parameter Plackett–Luce rank perturbation of position ranking + majority vote; raises diversity `2–5×` with unchanged single-draw accuracy; beats standard SC on Dream by up to `+45.5` pts.
7. **`Frequency-Aware Remasking`** (`arXiv:2611.10486`, **2026-11-07**; Bowen Zuo, Yue Yu, Dongruo Zhou, Yinglun Zhu): Two-stage adaptive compute & decoding allocation (fast base sampler for easy items → frequency-aware remasking tracking prediction flip frequency across denoising steps for hard items). `MATH-500` `+3.73 pp` (LLaDA) / `+7.33 pp` (Dream); `HumanEval` coverage `+11.39` / `+10.98 pp`.
8. **`Evolutionary Decoding` — *Escaping Confidence Trap*** (`arXiv:2608.00605`, **2026-08-01**; Zhenhong Sun, Hanqing Zhao, Yatao Bian, ..., Dacheng Tao): Training-free test-time scaling on LLaDA 2.0 using **step-wise selection + block-wise mutation** over candidate reasoning states to escape the diffusion confidence trap.
9. **`TPP / EGI` — *Low-Confidence Remasking Traps Flexibility*** (`arXiv:2609.34509`, **2026-09-28**): Shows Low-Confidence Remasking (LCR) exponentially suppresses diversity by filtering sampled tokens across positions; Top-Probability Position Selection (TPP) + Entropy-Guided Initialization (EGI: sample first token at highest-entropy position, then TPP) restores diversity & improves `Pass@k`.
10. **`R^2D` — *Random Remasking Scales Masked Diffusion Inference*** (`arXiv:2610.30744`, **2026-10-22**; Zhaoyi Zhou, Frank Wu, Andrea Zanette): Purely test-time, training-free, reward-free Random Remask-Denoise Markov chain scaling (`>97%` hard Sudoku, `>99%` 3-SAT, beats LLaDA2.1-mini official Q-mode on HumanEval+).
11. **`S^3` — *Stratified Scaling Search for Test-Time in Diffusion Language Models*** (`arXiv:2604.06260`, **2026-04-07**; Ahsan Bilal et al.): Step-level trajectory expansion, verifier scoring, and diversity-preserving resampling. **Crucial honesty:** admits that at matched compute, `S^3` does **NOT** outperform Best-of-K (no significant difference under verifier arg-max; majority vote mixed).
12. **`UnMaskFork`** (`arXiv:2602.04344`, 2026-02-04; Kou Misaki, Takuya Akiba): Deterministic action branching test-time search for MDLMs.
13. **`ReMDM`** (`arXiv:2503.00307`, 2025-03-01; Guanghan Wang et al.): Inference-time remasking for discrete diffusion models.
14. **`EB-Sampler`** (`arXiv:2505.24857`, 2025-05-30; Heli Ben-Hamu et al.): Entropy-bounded parallel unmasking (`sum(H) - max(H) <= γ`).

### Tier C — Marginal-Preserving Diversity (AR), Guidance, & RL-Learned Order Policies
15. **`DAST`** (`arXiv:2609.33038`, 2026-09-27; Ryoma Sato): TokenTour vocabulary reordering + arithmetic sampling for **exact marginal-preserving diversity** in AR token space (microsecond overhead).
16. **`QuasiMoTTo`** (`arXiv:2607.01179`, 2026-07-01; Michael Y. Li et al.): Quasi-Monte Carlo correlated parallel sampling in AR token space.
17. **`PG-DLM`** (`arXiv:2507.08390`, 2025-07-11, ICLR/COLM; Meihua Dang et al.): Particle Gibbs MCMC trajectory-level refinement for reward-guided dLLMs.
18. **`RFG`** (`arXiv:2509.25604`, 2025-09-29; Tianlang Chen et al.): Reward-free guidance via log-likelihood ratio of post-trained vs reference dLLM.
19. **`SAS` — *Scheduling Thoughts*** (`arXiv:2606.23567`, 2026-06-22): GRPO-trained lightweight order policy with frozen denoiser (Sudoku `82.0% → 91.8%`, LLaDA-8B GSM8K `pass@1` `64% → 76%`).
20. **`ReMaRL`** (`arXiv:2611.22576`, 2026-11-17) & **`FEROM`** (`arXiv:2611.10369`, 2026-11-07): RL-trained lightweight unmask/remask policies (GRPO on frozen dLLM) and Rao-Blackwellized marginal policy gradients over latent reveal orders. *(Note: both require RL training, whereas training-free inference methods do not.)*

*(Also noteworthy adjacent paper retrieved on 2026-12-29: `DCGC` `arXiv:2608.25428`, draft-conditioned global correction with SFT + Dynamic Dual-CFG.)*

---

## 3. Six Mandatory Audit Questions (Answer ALL Six Ruthlessly!)

Be brutally honest — act as a skeptical **A* Area Chair** (GECCO EML/EMO AND ICML/NeurIPS/ICLR) trying to reject this paper unless it is genuinely unforgettable, novel, and watertight:

- **Q1. Collision & Novelty Triage:** Given the 5 Tier-A direct collisions (`HEX`, `Reveal Policies 2612.37904`, `From Coupling to Adaptation 2612.14222`, `Learning Stratified Policies 2611.23154`, `LOCKR 2609.27220`) plus `Evolutionary Decoding (2608.00605)`, which exact components of `EvoStrata` are already **scooped, terminally crowded, or fatally named**? What percentage of `EvoStrata`'s claimed novelty survives?
- **Q2. Internal Scientific & Algorithmic Flaws:** Audit at least four specific weaknesses:
  1. **The uniform marginal-preservation trap:** Forcing 1 draw from each of 4 balanced strata of the 16 schedules preserves the uniform mixture `P_mix = (1/16) Σ P_m`, which *forces* sampling weak schedules in the bank and can **degrade `Vote@4`** relative to concentrated or weighted mixtures of top schedules!
  2. **Step-0 surface features vs `LOCKR` (`2609.27220`):** Are 4 surface step-0 entropy/margin statistics defensible after `LOCKR` showed surface stats fail to diagnose lock-in?
  3. **The `2612.37904` bombshell:** On `GSM8K`, **per-path heterogeneous-temperature SC ties 4-path reveal-policy mixing** on both `LLaDA-1.5` and `Dream-7B`! How does that affect our entire hypothesis and experimental design?
  4. **Evolutionary irreplaceability:** Is balanced-swap NSGA-II over a `4×4` partition tree (`L ≤ 4`) genuinely compelling EC/EA science for **GECCO 2027**, or still an "EA wrapper over a tiny space that exact/local search solves"?
- **Q3. Honest Clear-Accept Scores (`1–10`) for `EvoStrata v1` as Currently Designed:** Give explicit scores (Overall, Novelty, Excitement/Impact, Soundness, Venue Fit) separately for:
  - **GECCO 2027 (EML/EMO, deadline Jan 18/25 — 27 days away)**
  - **ICML / NeurIPS / ICLR / COLM**
  Include explicit accept/reject verdict and the top 3 kill-shots an AC would write.
- **Q4. True Scoop-Proof Unoccupied Niche:** Looking across ALL 20 verified papers above, what **unoccupied, genuinely exciting, high-novelty scientific niche** STILL remains wide open? Think deeply — don't give timid incremental tweaks!
- **Q5. Concrete Refined Final Proposal (`EvoStrata v2` OR Bold Pivot):** Propose ONE concrete, decisive, scoop-proof research design with:
  - Collision-free name (do NOT collide with `"Stratified Policies"` or `"HEX"` or `"Evolutionary Decoding"`!)
  - Exact core scientific thesis & falsifiable mechanism
  - Exact reason **evolution / multi-objective / quality-diversity** (if targeting GECCO 2027) is genuinely **indispensable** — OR explicitly recommend **pivoting venue** to ICML/NeurIPS/ICLR if a stronger non-EA method is better
  - Exact killer baselines to beat (must include `HEX`, `2612.37904` hetero-temp SC, repaired `OSE`/`ReMDM`/`EB`, `TPP/EGI`, `R^2D`, `From Coupling to Adaptation` early-step proxy!)
  - Realistic `1× B200` compute budget and **Go/No-Go feasibility check** for the **27-day GECCO 2027** window vs **ICML/NeurIPS/ICLR** track.
- **Q6. Compact Positioning Matrix:** Markdown table contrasting the **Refined Final Proposal** against the **8 closest competitors** on orthogonal axes (Training-Free?, Decision Space, Adaptation Signal, Coupling/Correlation, Multi-Objective/EA Role, Exact Marginal Guarantee?, Target Metric, Compute Overhead).
