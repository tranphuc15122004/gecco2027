**Reviewer 3 — Meta-Review & A* Area Chair Audit**  
*Model Disclosure: Gemini Hydrogen High (explicitly disclosed fallback for Claude Opus, which is currently unavailable due to agy quota timeout and expired Claude CLI OAuth).*

---

## Q1. Collision & Novelty Triage

Under a strict 2025–2026 literature audit, **`EvoStrata v1` suffers fatal naming collisions, three Tier-A mechanism collisions, and severe novelty erosion.**

### 1. Fatally Named / Terminally Crowded Elements
* **Name & Framing Collision (`"Stratified Policies"`):** `arXiv:2611.23154` (*Learning Stratified Policies for Inference-Time Objectives*, 2026-11-17) explicitly coins **"stratified policies"** for allocating a $k$-sample inference budget across $k$ complementary policies ($1$ draw each) rather than i.i.d. sampling. Combined with `S^3` (`arXiv:2604.06260`, *Stratified Scaling Search*), **"EvoStrata"** reads as a derivative remix of `2611.23154` and `Evolutionary Decoding` (`arXiv:2608.00605`).
* **Training-Free Heterogeneous Schedule Ensembling + Majority Vote:** Directly scooped by **`HEX`** (`arXiv:2510.05040`, ICLR 2026), which already ensembles heterogeneous unmasking/block-size schedules via majority vote on dLLMs (`GSM8K` `24.72% → 88.10%`, `MATH` `16.40% → 40.00%`), and **`arXiv:2612.37904`** (*Reveal Policies in Diffusion Language Models*, 2026-12-22), which already solves 4-path reveal-policy ensembling on `LLaDA` and `Dream` `GSM8K` with an exact voting formula ($r = 0.94\text{--}0.96$ across all 70 four-path compositions).
* **Per-Input Contextual Scheduler Routing:** Directly scooped by **`From Coupling to Adaptation`** (`arXiv:2612.14222`, 2026-12-09), which documented cross-model/task scheduler ranking instability across $6$ schedulers $\times 3$ MDLMs $\times 4$ tasks and already routes per input via early-step observable proxies (recovering $69\text{--}85\%$ of oracle-scheduler gain while saving $58\text{--}64\%$ compute).
* **Rank-Based Plackett–Luce Order Perturbation:** Adopted verbatim from **`OSE`** (`arXiv:2612.30508`, Eq. 1).

### 2. Surviving Novelty Estimate
**Only ~15–20% of `EvoStrata v1`'s claimed novelty survives:**
1. *Time-varying* within-trajectory order transitions (`neg_entropy → margin`) paired with *time-varying* rank noise ($\lambda(t)$ cooling/heating) — an unexplored corner relative to static rules in `2612.37904` and constant $\lambda$ in `OSE`.
2. Training-free balanced partitioning over a *discrete* schedule bank that preserves a uniform mixture's marginal while jointly optimizing `(Pass@4, Vote@4, -#splits)` without LoRA retraining (`2611.23154`).

Even this ~15–20% is fragile: `2612.37904` shows per-path heterogeneous-temperature SC ties 4-path reveal mixing on `GSM8K`, and `LOCKR` (`arXiv:2609.27220`) undermines step-0 surface routing.

---

## Q2. Internal Scientific & Algorithmic Flaws

### 1. The Uniform Marginal-Preservation Trap
Sampling 1 schedule uniformly from each of 4 balanced strata of the 16-schedule bank preserves the uniform mixture $P_{\mathrm{mix}}(Y|x) = \frac{1}{16}\sum_{m=1}^{16} P_m(Y|x)$ and guarantees weak `Pass@4` dominance over *i.i.d. draws from $P_{\mathrm{mix}}$*. **Mathematically, this benchmark is a strawman:**
* Marginal preservation is valuable in AR token space (`DAST` `arXiv:2609.33038`, `QuasiMoTTo` `arXiv:2607.01179`) because the target $P_{\mathrm{base}}$ is a single high-quality pretrained distribution. Here, $P_{\mathrm{mix}}$ is an arbitrary equal-weight average over a human-chosen $4\times 4$ grid!
* If 4 schedules in the bank underperform on a task (e.g., $\lambda=4.0$ over-corrupts late arithmetic), balanced stratification **forces a 25% probability mass floor onto weak schedules**.
* **Vote@4 Vulnerability:** Unlike `Pass@4` (max over 4 draws), `Vote@4` is degraded by noisy or systematically biased weak strata that fracture consensus or reinforce common error modes. An **unconstrained weighted/concentrated mixture** (or `HEX`/`2612.37904` optimal multiset with replacement) can zero out weak schedules and strictly dominate $P_{\mathrm{mix}}$ on *both* `Pass@4` and `Vote@4`.

### 2. Step-0 Surface Features vs. `LOCKR` (`arXiv:2609.27220`)
`EvoStrata` restricts its tree to 4 step-0 surface statistics (`mean_entropy`, `entropy_std`, `mean_margin`, `left_right_entropy_imbalance`) computed *before a single token is unmasked*.
* `LOCKR` (`arXiv:2609.27220`) proved that **even mid-denoising surface signals (`confidence`, `entropy`, `margin`, `answer stability`) fail** to separate correct trajectories from "stable-but-wrong lock-in," whereas hidden-state trajectories yield `+2.21` to `+5.37 pp` improvements (`22–41%` repair rate).
* Similarly, `Frequency-Aware Remasking` (`arXiv:2611.10486`) relies on *cross-step prediction flip frequency*, and `From Coupling to Adaptation` (`arXiv:2612.14222`) waits a *few denoising steps* to observe trajectory proxies.
* Step-0 surface features capture only prompt-conditioned first-step prior dispersion — explaining why your prior domain router jumped `+11.4 pp` on `Dream` dev yet **dropped `-4.0 pp` (`56.7% → 52.7%`) on holdout**. Expect the depth-$\le 2$ step-0 tree to fail Gate Jan 2 (`≥ +2.0 pp` within-domain over the best fixed partition) or survive solely as noise-fitting.

### 3. The `arXiv:2612.37904` Bombshell (Hetero-Temp SC Ties Reveal Mixing)
`arXiv:2612.37904` demonstrates on held-out `GSM8K` (4 full-length paths) that reveal-policy mixing beats fixed-temp SC by `+2.0 pp` on `LLaDA-1.5` and **ties SC on `Dream-7B`** — and **per-path heterogeneous-temperature SC (giving each of the 4 paths its own tuned temperature under standard unmasking) TIES the reveal-policy mix on BOTH models**.
* **Implication for Hypothesis:** Reveal-order heterogeneity is only non-redundant with token-temperature diversity when conditional incompatibilities create *orthogonal reasoning modes* that temperature scaling cannot span (e.g., structural/backtracking problems like `Countdown-4` or hard `MATH-500`, or high-diversity `Pass@K` rather than `Vote@4` consensus).
* **Implication for Experimental Design:** Any evaluation that omits **tuned 4-path heterogeneous-temperature SC** from its primary Holm-corrected family is dead on arrival.

### 4. Evolutionary Irreplaceability (`GECCO 2027` Fatal Vulnerability)
In [A_STAR_CLEAR_ACCEPT_ROADMAP.md](file:///home/tuantb/gecco2027/docs/A_STAR_CLEAR_ACCEPT_ROADMAP.md), static $M=48$ collapsed because $\binom{48}{4}=194{,}580$ enumerates in `5.6` CPU seconds and `MO-EvoTeam` overlapped $75\%$ with `k-DPP`. Moving to a depth-$\le 2$ tree ($L \le 4$ leaves) over a $4\times 4$ partition of $16$ schedules **repeats the exact same error in a slightly larger box**:
* Once the $\le 3$ axis-aligned split thresholds are chosen, **leaf objectives decompose additively over disjoint subsets of prompts**.
* Each leaf's unordered balanced $4\times 4$ partition has $\frac{16!}{(4!)^5} = 2{,}627{,}625$ states, and greedy CART splits paired with multi-start pair-swap local search per leaf will find near-identical Pareto fronts within `256–4,096` evaluations.
* Worse, why use an EA to search over a rigid 16-item grid *offline* when `2612.37904` computes exact 4-path voting composition analytically in closed form? To an EMO/EML Area Chair, NSGA-II here looks like an **EA wrapper over a small tabular tree**.

---

## Q3. Honest Clear-Accept Scores (`1–10`) for `EvoStrata v1`

| Criterion | **GECCO 2027 (EML/EMO)** | **ICML / NeurIPS / ICLR / COLM** |
|---|---:|---:|
| **Overall Score** | **4.5 / 10** | **3.5 / 10** |
| **Novelty** | 4.5 / 10 | 3.5 / 10 |
| **Excitement / Impact** | 5.0 / 10 | 4.5 / 10 |
| **Soundness** | 6.0 / 10 | 5.5 / 10 |
| **Venue Fit** | 4.0 / 10 | 5.0 / 10 |
| **AC Verdict** | **Reject / Weak Reject** | **Clear Reject** |

### Top 3 AC Kill-Shots
1. **Triple Collision & Unbeaten Simple Baseline:** *"The paper repackages `HEX` (`2510.05040`) and `Learning Stratified Policies` (`2611.23154`) with early contextual routing (`2612.14222`), while failing to test against `2612.37904`'s devastating finding that per-path heterogeneous-temperature SC matches 4-path reveal-policy mixing."*
2. **Marginal-Preservation Self-Sabotage:** *"Preserving the uniform mixture over 16 arbitrary schedules protects a weak theoretical claim (dominating i.i.d. uniform draws) at the cost of forcing probability mass onto inferior schedules, actively undermining `Vote@4` relative to weighted/concentrated ensembles."*
3. **Weak EC Justification & Fragile Features:** *"Replacing static team selection ($M=48$) with a depth-2 tree over $4\times 4$ partitions remains easily approachable by greedy CART + local pair-swap search, while step-0 surface entropy/margin features are already known from `LOCKR` (`2609.27220`) to miss trajectory lock-in dynamics."*

---

## Q4. True Scoop-Proof Unoccupied Niche

Across all 20 verified papers, the dLLM test-time literature cleanly splits into two incomplete camps:
1. **Independent Multi-Path Order Mixers (`HEX`, `OSE`, `2612.37904`):** Run $K$ *uncoupled* trajectories whose policies are fixed before step $0$, missing cross-trajectory coordination and dynamic error correction.
2. **Single-Path / Branched Remaskers (`ReMDM`, `EB-Sampler`, `TPP/EGI`, `R^2D`, `Frequency-Aware Remasking`, `LOCKR`, `S^3`, `Evolutionary Decoding`):** Either require verifier/reward scoring (`S^3` admits it fails to beat Best-of-K at matched compute; `Evolutionary Decoding` mutates reasoning states with reward selection) or remain blind to complementary cross-trajectory coverage.

**Two genuinely unoccupied, high-impact niches remain wide open:**

1. **Niche A (EC/MO-Native, Continuous-Program Portfolio Evolution):** **Multi-Objective Quality-Diversity (`QD`) / Pareto Evolution of *Continuous Time-Varying Joint Decoding Programs* (Unmasking Criterion $\times$ Rank Noise $\times$ Backward Remasking $\times$ Temperature).**  
   No paper optimizes *continuous functional schedules* $\theta(t) = (\alpha(t), \lambda(t), r(t), \tau(t))$ jointly across order-blending, Plackett–Luce rank noise, remasking rate, and token temperature as a **$K$-member complementary portfolio**! Unlike a $4\times 4$ discrete grid (`2.6M` leaf states), a continuous 4-trajectory portfolio of parameterized curves ($\sim 4 \times 10 = 40$ coupled continuous parameters with non-separable inter-trajectory complementarity and non-differentiable `Pass@K`/`Vote@K`/NFE objectives) is **genuinely non-enumerable, non-gradient-friendly, and natively evolutionary**.
2. **Niche B (ML-Venue Native, Coupled Verifier-Free Inference):** **Verifier-Free *Repulsive* Cross-Trajectory Coupling + Flip-Rate Remasking.**  
   Just as `DAST` (`2609.33038`) and `QuasiMoTTo` (`2607.01179`) introduced correlated parallel diversity for AR tokens, nobody has designed **real-time repulsive coupling across $K$ parallel dLLM trajectories** (e.g., cross-path Jensen–Shannon / answer-prefix repulsion at an early checkpoint $t_c \approx 0.25T$ triggering targeted `Frequency-Aware` / `R^2D` remasking on colliding trajectories without an external verifier).

---

## Q5. Concrete Refined Final Proposal & Feasibility Verdict

### Proposal Name: **`Mosaic-QD`**  
*(Multi-Objective Quality-Diversity Portfolio Evolution of Continuous Time-Varying Diffusion Decoding Programs — zero collision with `"Stratified Policies"`, `"HEX"`, `"Evolutionary Decoding"`, or `"Reveal Policies"`.)*

### 1. Core Scientific Thesis & Falsifiable Mechanism
* **Thesis:** Discrete fixed-rule ensembles (`HEX`, `2612.37904`) and scalar temperature diversity (`hetero-temp SC`) leave substantial reasoning capacity untapped because optimal dLLM decoding requires **time-varying coordination across four coupled mechanisms** — *criterion blending* (entropy exploration early $\to$ margin/confidence exploitation late), *Plackett–Luce rank noise* $\lambda(t)$, *remasking schedule* $r(t)$ (inspired by `ReMDM`/`R^2D` to escape early lock-in), and *token temperature* $\tau(t)$ — and because optimal $K$-path portfolios depend on **inter-trajectory complementarity** rather than uniform marginal preservation.
* **Mechanism (Drop the Step-0 Tree & Drop Uniform-16 Preservation!):**
  1. **Continuous Parametric Decoding Program ($10\text{D}$ per path $\Rightarrow 40\text{D}$ for $K=4$):** Each trajectory $k \in \{1,\dots,4\}$ executes a smooth piecewise-linear / 2-knot schedule over normalized denoising time $u = t/T \in [0,1]$:
     * Criterion blend weights $w_{\text{ent}}(u), w_{\text{margin}}(u), w_{\text{conf}}(u)$ (simplex-normalized via 2-knot endpoints $\Rightarrow 4$ params),
     * Plackett–Luce rank-noise scale $\lambda(u)$ (`start`, `end`, `2` params) via `OSE` Eq. 1 ($s_i = -\text{rank}_i + \lambda(u) G_i$),
     * Remasking intensity $r(u)$ (`start`, `peak_u`, `2` params) executing real backward remasking (`ReMDM`/`R^2D` style),
     * Token sampling temperature $\tau(u)$ (`start`, `end`, `2` params).
  2. **Why `MO-QD` / `NSGA-II` + `MAP-Elites` is Indispensable (and Non-Trivial):**
     * **Search space:** Continuous $[0,1]^{40}$ with permutation symmetry and strong *cross-path epistasis* (`Pass@4` and `Vote@4` depend on the *joint* set $\{\theta_1, \theta_2, \theta_3, \theta_4\}$, never additive per path!). Exact enumeration is impossible, finite differences fail on discrete `Pass@4`/`Vote@4` outcomes, and `k-DPP` cannot optimize non-submodular joint voting/pass Pareto frontiers over un-enumerated continuous curves.
     * **Behavioral Descriptor Archive (`QD`):** Instead of a brittle step-0 decision tree, `MAP-Elites` + `NSGA-II` maintains a **2D Quality-Diversity archive** indexed by *(mean pairwise trajectory Jaccard-unmasking divergence, realized remask budget)*, directly testing whether **controlled order+remask diversity** beats purely temperature-driven diversity (`2612.37904`) on the `(Pass@4, Vote@4)` Pareto front!
  3. **Optional Cheap Trajectory-Proxy Mode (only if Gate 2 passes):** Keep **one** static evolved $K=4$ portfolio per model as the ultra-clean zero-overfit primary method, and test an *early-step* ($u=0.15$) trajectory-dispersion switch between a *Consensus-First* evolved portfolio and a *Diversity-First* evolved portfolio (explicitly benchmarked against `From Coupling to Adaptation` `2612.14222` and `LOCKR`-style surface warnings).

### 2. Mandatory Killer Baselines (All Must Be Run After Code Repairs)
1. **Per-Path Heterogeneous-Temperature SC** (`arXiv:2612.37904` — tuned $(\tau_1,\tau_2,\tau_3,\tau_4)$ on standard confidence decoding; **mandatory Holm primary comparator**).
2. **`HEX`** (`arXiv:2510.05040` — heterogeneous block-size schedule ensemble + majority vote).
3. **Repaired `OSE-Tuned`** (`arXiv:2612.30508` Eq. 1 rank-based Plackett–Luce, tuned $\lambda$ + `Vote@4`/`Pass@4`).
4. **Repaired `ReMDM`** (`arXiv:2503.00307` with verified `realized_remask_count > 0`) & **`R^2D`** (`arXiv:2610.30744` random remask-denoise scaling at matched NFE).
5. **Repaired `EB-Sampler`** (`arXiv:2505.24857` Eq. 2 `sum(H) - max(H) <= γ` with matched NFE/latency audit).
6. **`TPP / EGI`** (`arXiv:2609.34509` — Entropy-Guided Initialization + Top-Probability Position Selection).
7. **`From Coupling to Adaptation` Proxy Router** (`arXiv:2612.14222` — early-step observable proxy routing over the discrete baseline pool).
8. **Non-EA Continuous Optimizers at Matched Evals:** Random-Search Pareto, `k-DPP` over a $256$-point Sobol sample of the $10\text{D}$ program space, and multi-start Nelder–Mead / Coordinate-Descent portfolio tuning.

### 3. `1× B200` Compute Budget & Brutally Honest 27-Day Go/No-Go Check

* **Critical Architectural Advantage for Compute:** In `EvoStrata v1`, extracting a $16$-schedule matrix took `30,720` rollouts before searching. In **`Mosaic-QD`**, a continuous $40\text{D}$ portfolio cannot be pre-tabulated — **each fitness evaluation runs live mini-batch rollouts or uses a fast two-stage fidelity ladder**:
  * *Stage 1 (Proxy Surrogate / Small Dev, 64 prompts/model $\times$ 4 paths = 256 rollouts/eval):* Wait — at `~68 min` per `45,600` rollouts (`~11.2` rollouts/sec on 1× B200), **`1,000` live portfolio evaluations $\times 256$ rollouts = `256,000` rollouts $\approx 6.3$ hours/model**! That is tight for 2 models (`~12.6h`) *plus* baseline implementation & tuning (`~4h`) *plus* `1,600`-prompt locked confirmation (`~6–8h`) = **`~23–25 hours` total GPU time**.
* **Brutal Go/No-Go Verdict on the 27-Day GECCO 2027 Window vs. ICML/NeurIPS/ICLR:**
  * **For `EvoStrata v1` as written:** **NO-GO.** Submitting `v1` to GECCO 2027 invites an avoidable rejection from the `2612.37904` hetero-temp SC tie, the `2611.23154` naming/concept collision, `LOCKR` (`2609.27220`) critique, and weak EC irreplaceability.
  * **For `Mosaic-QD` targeting GECCO 2027 (27 days left):** **CONDITIONAL GO — HIGH EXECUTION RISK.** You must clear **3 hard gates by Jan 4 (Day 6)**:
    1. All 3 repo bugs (`OSE`, `ReMDM`, `EB`) + `HEX` + `2612.37904` hetero-temp SC + `TPP/EGI` + `R^2D` faithfully implemented and throughput-verified by **Dec 31**;
    2. Continuous `Mosaic-QD` dev evolution (`12h` GPU) beats **both** `2612.37904` hetero-temp SC and `HEX` by **`≥ +2.5 pp` `Pass@4` without losing `> 1.0 pp` `Vote@4`** (or beats `Vote@4` by `≥ +2.0 pp`), *and* outperforms matched-eval Sobol+`k-DPP` and multi-start local search by **`≥ +1.5 pp`** by **Jan 4**;
    3. Zero contextual-tree complexity (static evolved portfolio per model only) so writing & clean-room verification fit comfortably into **Jan 13–25**.
  * **Recommended Strategic Pivot if Jan 4 Gate Misses (or if you want an A* Oral Paper):** **PIVOT to ICML / NeurIPS / ICLR / COLM** using **Niche B (Verifier-Free Repulsive Cross-Trajectory Coupling + Flip-Aware Remasking)** evaluated across all **4 local checkpoints** (`LLaDA-8B`, `Dream-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) and coding (`MBPP`/`HumanEval`) + math (`GSM8K`, `MATH-500`, `Countdown-4`). Without the artificial constraint of forcing an evolutionary algorithm onto a problem where coupled inference is cleaner, Niche B has **far higher A* upside**.

---

## Q6. Compact Positioning Matrix (`Mosaic-QD` vs. 8 Closest Competitors)

| Method (`arXiv ID`) | Training-Free? | Decision Space | Adaptation Signal | Cross-Path Coupling | MO / EA Role | Exact Marginal Guarantee? | Target Metric | Compute Overhead |
|---|---|---|---|---|---|---|---|---|
| **`Mosaic-QD` (Proposed)** | **Yes** (offline dev search; zero model tuning) | **Continuous 40D joint portfolio** $(\text{order}(t), \lambda(t), r(t), \tau(t))$ | Static evolved portfolio *(opt. early-step $u=0.15$ switch)* | Portfolio complementarity + QD behavioral archive | **Indispensable:** NSGA-II + MAP-Elites over non-separable 40D programs | **No** *(intentionally dropped to avoid weak-stratum trap)* | **`Pass@4` & `Vote@4` Pareto front** | `1×` inference (`4` paths, matched NFE/remask budget) |
| **`HEX`** (`2510.05040`) | Yes | Discrete heterogeneous block-size schedules | None (static mixture) | None (independent paths) | None | No | Majority Vote (`Pass@1`) | `1×` (`K` paths) |
| **`Reveal Policies`** (`2612.37904`) | Yes | Discrete causal reveal policies / hetero-temp SC | Train-tuned static mixture | None (independent paths; analytical voting) | None | No (characterizes reachable polytope) | 4-path `Vote` accuracy | `1×` (`4` paths) |
| **`From Coupling to Adaptation`** (`2612.14222`) | Yes (lightweight router) | Discrete pool of `6` fixed schedulers | Early-step observable proxies (per input) | None (selects single best scheduler) | None | No | Accuracy / Compute (`58–64%` saved) | Low (`1` routed path after probe) |
| **`Learning Stratified Policies`** (`2611.23154`) | **No** (trains $k$ LoRA adapters) | $k$ LoRA parameterizations | Prompt-conditioned LoRA policies | $1$ draw per LoRA policy | None | No | `Pass@k` | High (LoRA training per task/model) |
| **`OSE`** (`2612.30508`) | Yes | 1D rank-based Plackett–Luce $\lambda$ | None (i.i.d. Gumbel rank noise) | None (i.i.d. across draws) | None | Preserves base order distribution in expectation at $\lambda{\to}0$ | Diversity ($2\text{--}5\times$) & SC `Vote` | `1×` ($O(N\log N)$ Gumbel sort/step) |
| **`LOCKR`** (`2609.27220`) | **No** (trained trajectory planner) | Remask / repair interventions | **Hidden-state trajectories** | Single-trajectory monitoring | None | No | Lock-in repair (`+2.21–5.37 pp`) | Medium (trajectory probing + repair) |
| **`Evolutionary Decoding`** (`2608.00605`) | Yes | Token/reasoning state trajectories | Step-wise verifier/confidence fitness | Population selection + block mutation | Step-wise state EA | No | Reasoning accuracy (`LLaDA 2.0`) | High (multi-candidate step selection) |
| **`S^3` / `R^2D`** (`2604.06260` / `2610.30744`) | Yes | Step branching (`S^3`) / Random remask Markov (`R^2D`) | Verifier score (`S^3`) / None (`R^2D`) | Diversity resampling (`S^3`) / None (`R^2D`) | None | Markov stationary (`R^2D`) | `Pass@k` / Best-of-K / Majority Vote | High (`S^3` struggles vs BoK at matched compute) |

**Bottom Line:** Kill `EvoStrata v1` immediately—its step-0 tree, uniform-16 marginal-preservation constraint, and `Stratified` branding cannot survive `2611.23154`, `2612.14222`, `2609.27220`, and `2612.37904`. Either execute **`Mosaic-QD`** against **hetero-temp SC + `HEX` + repaired `OSE/ReMDM/EB` + `TPP/EGI` + `R^2D`** subject to a strict **Jan 4 Go/No-Go gate**, or pivot cleanly to **ICML/NeurIPS/ICLR** with coupled verifier-free inference.
