Based on [context_brief.md](file:///home/tuantb/gecco2027/docs/debates/context_brief.md), [ROUND2_META_REVIEW.md](file:///home/tuantb/gecco2027/docs/reviews/ROUND2_META_REVIEW.md), [main.tex](file:///home/tuantb/gecco2027/paper/main.tex), and [run_b200_gecco_mps.sh](file:///home/tuantb/gecco2027/scripts/run_b200_gecco_mps.sh), here is my Round-1 strategic assessment.

---

### 1. Brutal Root-Cause Diagnosis

**The Single Most Lethal Structural Flaw:**
**`MO-EvoTeam` solves a small, static, prompt-agnostic combinatorial lookup problem ($\binom{24}{4}=10{,}626$ or $\binom{48}{4}=194{,}580$ over a fixed discrete preset bank) where evolutionary optimization is empirically redundant.**

Everything else holding the manuscript at `~6–7/10` flows directly from this architectural bottleneck:
1. **No evolutionary irreplaceability:** On the untouched confirmatory set ($N{=}150$/model, $M{=}48$ FP16), `MO-EvoTeam` statistically ties single-point non-EA selectors `dpp` (`k-DPP`) and `greedy_submod` (`GDiv`) (`0.773/0.660` vs. `0.773/0.680` on LLaDA; `0.720/0.547` vs. `0.713/0.540` on Dream), and fails to separate from `ReMDM-K4` or `EB-Sampler-K4`. Worse, under 5-fold CV, matched-budget `random_pareto` and 2-objective `mo_wo_f3` beat `MO-Knee` on fair `HV3` in **3/4 CV settings** (`Dream M=24`, `LLaDA M=48`, `Dream M=48`). An evolutionary algorithm that ties a 4-step greedy heuristic and loses to random Pareto sampling on test hypervolume cannot score `8.5+/10`.
2. **The method contradicts the paper's own mechanistic discovery:** Section 2 proves that policy optimality is domain-orthogonal (LLaDA cross-domain $\rho \in [0.029, 0.256]$; Dream CD-3 $\rho \in [-0.184, -0.003]$) and temperature-inverted (`OSE` Sudoku $\tau{=}0.10 > 0.50$ vs. CD-3 $\tau{=}0.50 > 0.10$). Yet `MO-EvoTeam` outputs **one static $K$-team for every prompt**, forcing an awkward compromise across incompatible regimes.
3. **Compounding statistical/validity drag:** At $N{=}150$ confirmatory ($N_{\mathrm{tr}}{=}120$ CV), McNemar power is too low for `+8–11 pp` gains to survive $m{=}8$ Holm correction vs. `OSE-K4` (`p_holm = 0.072–0.246`) and all 20 Nadeau–Bengio $t$-tests are non-significant (`p ∈ [0.097, 0.993]`). Cached single-seed evaluation, `4×4 Sudoku` / `Countdown-3` toy perception, and 2 backbones seal the `6–7/10` ceiling.

---

### 2. Critique of D1, D2, D3, D4

| Direction | Core Pros | Fatal Risks & Overfitting Danger | Can `k-DPP`/`GDiv`/`Rand-PF` Match It? | Est. B200 Cost & 27-Day Feasibility |
|---|---|---|---|---|
| **D1: Continuous / Symbolic $K$-Schedules** | Infinitely expressive space where `k-DPP` and `GDiv` **cannot be defined**; captures annealing/phase shifts (`neg_entropy` early $\to$ `margin` late). | **GPU-loop trap:** Live GPU evaluation of every candidate team $S$ requires ~150k–250k rollouts/model if run online with `G=30, N_pop=32, N_tr=50`. Cutting `N_tr` to 20 causes catastrophic schedule overfitting. **Still prompt-agnostic** (fails cross-domain inversion). | `k-DPP`/`GDiv` cannot run; **however**, **MO-CMA-ES / qNEHVI BO** on fixed-dim $\mathbb{R}^{dK}$ vectors is a lethal non-EA comparator that often beats vanilla NSGA-II on smooth vectors. | **15–25+ hrs** (4 models). **Low–Medium feasibility** in 27 days if purely online. |
| **D2: Step-0 Prompt-Adaptive Router (`0` extra NFE)** | Directly exploits domain/temp inversion (`0` extra NFE using step-0 logits); runs on CPU over cached GPU banks; fast iteration. | **Disguised-domain-classifier overfitting:** Symbolic trees on small $N$ (`120–150`) with 10 features memorize surface prompt length (`L=64` $\to$ Sudoku). Requires strict **within-domain** + **OOD** validation. | **YES, dangerously high risk** on static $M{=}48$: a simple `Cluster + k-DPP` or regularized `Logistic/Ridge` router over policies can match a discrete-bank router unless team complementarity is explicitly coupled. | **3–5 hrs** (GPU bank + features; CPU search free). **Very high feasibility**, *if* paired with non-reducible team selection. |
| **D3: Mid-Denoising Coupled Multi-Stream Swarm** | True interacting inference-time swarm (`ReMDM`/`EB-Sampler`/beam/SMC cannot replicate cross-stream mid-step coordination at fixed NFE); top A* ML novelty. | **Breaks trajectory caching completely.** High engineering risk across 4 architectures—especially block-diffusion KV-caches in `SDAR-8B-b32` and `LLaDA2.0-mini`—where cross-stream remasking/forking requires custom batched inference kernels. | Neither `k-DPP`/`GDiv` nor `Rand-PF` can run; however, simple hand-crafted **beam/SMC prefix-forking** heuristics are strong non-EA baselines. | **15–30+ hrs** (4 models, no trajectory reuse). **Low feasibility** in 27 days without high crash risk. |
| **D4: Scale & Rigor Only (Same Paradigm)** | Zero algorithmic risk; directly fixes statistical power (`p_holm`), fresh multi-seed evaluation, task difficulty, and 4-backbone breadth. | **DEALBREAKER:** Fails to fix Blocker #1. Scaling to `N=600+` and 4 models on the same static discrete bank risks proving *more conclusively* that `k-DPP`/`GDiv` matches NSGA-II. | **Yes.** `k-DPP` and `GDiv` remain statistically tied or competitive. | **6–9 hrs** (4 models). **High feasibility**, but ceiling remains `~7.0/10` (Weak Accept). |

---

### 3. #1 Recommended A* Architecture: **D5 — `EvoSched-Router` (2-Phase Continuous-Schedule Discovery + Regularized Step-0 Contextual Pareto Portfolio)**

D5 fuses **compact D1 + regularized D2 + D4 rigor** while avoiding D1/D3's 20-hour GPU-loop trap.

#### A. Exact Genotype & Representation
1. **Continuous Time-Varying Unmasking Schedule $\theta \in \Theta \subset \mathbb{R}^{9}$** (replacing the hardcoded discrete $M{=}24/48$ grid; exact $K \times T$ NFE parity across all 4 backbones):
   At denoising step $t \in \{0,\dots,T-1\}$ ($\tilde{t} = t/\max(1,T{-}1) \in [0,1]$) and normalized position $u_i \in [0,1]$ (**sequence-normalized** for full-attention `LLaDA`/`Dream`; **active-block-normalized** $u_i = (i \bmod b)/\max(1, b{-}1)$ for block-diffusion `LLaDA2.0-mini`/`SDAR-8B-b32`):
   $$s_\theta^{(t)}(i) = \sum_{c \in \{\text{conf, margin, neg\_ent}\}} w_c(\tilde{t})\,\phi_c(p_i^{(t)}) + b_\theta(u_i, \tilde{t}) + \tau_\theta(\tilde{t})\,g_i^{(t)}$$
   - **Time-varying score mix (4 params: $w_0^{\mathrm{m}}, w_1^{\mathrm{m}}, w_0^{\mathrm{e}}, w_1^{\mathrm{e}}$):** $\mathbf{w}(\tilde{t}) = \mathrm{softmax}(0,\, w_0^{\mathrm{m}} + w_1^{\mathrm{m}}\tilde{t},\, w_0^{\mathrm{e}} + w_1^{\mathrm{e}}\tilde{t})$.
   - **Time-varying positional bias (3 params: $\alpha_0, \alpha_1, \beta_0$):** $b_\theta(u_i, \tilde{t}) = (\alpha_0 + \alpha_1 \tilde{t})(1 - 2u_i) + \beta_0(1 - 4|u_i - 0.5|)$.
   - **Linear/polynomial Gumbel annealing (2 params: $\tau_{\text{start}}, \tau_{\text{end}} \in [0, 0.7]$):** $\tau_\theta(\tilde{t}) = \tau_{\text{start}} + (\tau_{\text{end}} - \tau_{\text{start}})\tilde{t}$.
   *(9 continuous parameters total—compact enough to generalize, rich enough to capture `neg_entropy`$\to$`margin` phase transitions and `center_out`$\to$`ltr` cooling schedules absent from any static preset bank.)*

2. **Contextual Portfolio Genotype $\mathcal{R}$ (CPU-Evolved Depth-$\le 2$ Decision-Tree Router):**
   - **Context Vector $\mathbf{z}(x) \in \mathbb{R}^8$ (0 extra NFE):** Extracted from the $t{=}0$ forward pass already required by generation: `(mean_entropy, q90_entropy, mean_margin, q10_margin, left_right_entropy_skew, prompt_len_log, digit_token_frac, code_punct_frac)`.
   - **Tree Structure:** Axis-aligned binary decision tree of **depth $\le 2$ ($L \le 4$ leaves)** with minimum leaf support **$n_{\min} \ge 30$** training tasks/leaf (prevents small-sample memorization).
   - **Leaf Payloads:** Each leaf $\ell \in \{1,\dots,L\}$ stores a **set $S_\ell \subset \{1,\dots,M\}$, $|S_\ell|=K$** of continuous schedules from the discovered archive.

#### B. Objectives & Anti-Overfit Training (`EvoSched-Router`)
- **Objectives on $I_{\mathrm{tr}}$:** Evaluate $\mathbf{f}(\mathcal{R}) = \big(f_1(\mathcal{R}), f_2(\mathcal{R}), f_3(\mathcal{R})\big)$ using exact contextual equivalents of $\widetilde{\mathrm{SoftPass}}@K$, $\mathrm{SmoothVote}@K$, and leaf-weighted $\frac{1}{K}\log\det L_{S_\ell,S_\ell}$ (where $L^{(\ell)}$ is computed strictly on the task subset routed to leaf $\ell$!).
- **Fixing the `HV3` CV Overfitting Bug:**
  1. **Bootstrap/CV-Penalized Selection:** During CPU NSGA-II, score each candidate $\mathcal{R}$ by $\hat{f}_m(\mathcal{R}) - \lambda\,\hat{\sigma}_{\text{5-fold},m}(\mathcal{R})$ ($\lambda \approx 0.5$) rather than raw in-sample mean.
  2. **Inner-CV Archive Pruning:** Before choosing $\{\text{Knee, Cov, Vote}\}$ on $I_{\mathrm{tr}}$, deduplicate near-identical Rank-0 phenotypes and rank candidates by **inner 3-fold OOF hypervolume**—eliminating the Rank-0 extreme-point selection variance that caused `random_pareto` to beat `MO-Knee` at `|PF| ≈ 19–23`.

#### C. Inference-Time Algorithm
- **Phase 1 (Offline GPU, 2-Gen Evolutionary Schedule Discovery):** Run Gen-0 (48 Sobol + anchor continuous schedules in $\Theta$) on $I_{\mathrm{tr}}$; compute residual failure weights and behavioral descriptors `(mean_entropy_rank, pos_skew, temp_area)` on CPU; breed Gen-1 (24 SBX/Gaussian-mutated schedules targeting uncovered hard tasks + complementary regimes) and evaluate on GPU $\to$ **72 cached continuous schedules** + cached $\mathbf{z}(x)$.
- **Phase 2 (Offline CPU, Mixed Tree-Set NSGA-II):** Co-evolve `(split_feature, split_threshold, leaf_teams S_1..S_L)` with subtree crossover, threshold jitter, and leaf 1-swap mutation.
- **Phase 3 (Online Test, exact $K \times T$ NFE, 0 router NFE overhead):** Run step $t{=}0$ once to obtain $\mathbf{z}(x)$; route $x \to S_{\mathcal{R}(\mathbf{z}(x))}$ in $<0.1\text{ ms}$ on CPU; execute the $K$ continuous schedules in parallel for steps $t{=}0\dots T{-}1$ with fresh online seeds; aggregate via equal-weight plurality vote + `ZV` confidence tie-break.

#### D. Why Evolution Is Mathematically & Empirically Irreplaceable Here
- **vs. `k-DPP` & `GDiv`:** Neither can discover continuous time-varying schedules $\theta \in \Theta$, neither can condition $S(x)$ on step-0 features $\mathbf{z}(x)$, and neither can jointly co-optimize reward-aligned feature partitions + non-submodular `SmoothVote@K`. Even `Cluster + k-DPP` partitions $\mathbf{z}(x)$ *unsupervised* (ignoring correctness/collision structure).
- **vs. Logistic Router / Contextual Bandit (`LinUCB`):** Per-policy contextual bandits estimate marginal $\hat{p}_j(\mathbf{z})$ and select top-$K$, collapsing into **Theorem 1 wrong-answer collisions**; enumerating all $K$-teams directly yields $|\mathcal{A}| = \binom{72}{4} = 1{,}028{,}790$ actions (intractable for linear/tabular bandits).
- **vs. `CMA-ES` / `BO`:** `CMA-ES` excels on fixed-length smooth $\mathbb{R}^d$ vectors, NOT joint optimization of non-differentiable decision-tree splits + discrete $K$-subset combinations across $L$ leaves ($>10^{18}$ mixed states).
- **vs. `OSE-Tuned`, `ReMDM-K4`, `EB-Sampler-K4`:** All three are homogeneous single-rule/single-temperature decoders; none can deploy complementary heterogeneous time-varying schedules conditioned on step-0 uncertainty geometry.

#### E. Crisp Anchoring Theory (Extending Prop. 1 & Thm. 1)
Add **Theorem 2 (Conditional Bayes Gap & Generalization Bound for Contextual Team Portfolios):**
1. **Per-Policy Bandit Suboptimality (Bayes Gap):** Exhibit the exact conditional collision construction where two policies have marginal accuracy $\hat{p}_1(\mathbf{z}) = \hat{p}_2(\mathbf{z}) = p$ with $W_{12}(\mathbf{z}) = 1{-}p$ vs. a third policy $\hat{p}_3(\mathbf{z}) = p{-}\epsilon$ with $W_{13}(\mathbf{z}) = 0$: any top-$K$ marginal bandit/logistic router selects $\{1,2\}$ (`Pass@2 = p`), whereas portfolio evolution selects $\{1,3\}$ (`Pass@2 = 1 - \epsilon(1-p)`), establishing an **$\Omega(p(1{-}p))$ irreducible Bayes gap**.
2. **Depth-$d$ Tree-Portfolio Generalization Bound:** By union bound over at most $L \le 2^d$ leaves, split hypotheses over $d_z$ features, and $\binom{M}{K}$ leaf teams, with probability $\ge 1{-}\delta$, the train–test generalization gap for bounded objectives $f_1, f_2 \in [0,1]$ scales as:
   $$\epsilon_{\mathrm{gen}} \le O\!\left(\sqrt{\frac{L \big(K \log M + \log d_z + \log N_{\mathrm{tr}}\big) + \log(1/\delta)}{N_{\mathrm{tr}}}}\right)$$
   giving an exact quantitative justification for capping $d \le 2$ ($L \le 4$) at $N_{\mathrm{tr}} \ge 240$ (resolving the `M=48, N_tr=120` overfitting seen in [main.tex](file:///home/tuantb/gecco2027/paper/main.tex)).

---

### 4. Concrete Experimental Blueprint on 1× B200 (~8–11 hrs GPU)

#### Exact 4 Local dLLM Models
1. `LLaDA-8B-Instruct` (from-scratch full-attention masked diffusion)
2. `Dream-v0-Instruct-7B` (AR-initialized full-attention masked diffusion)
3. `LLaDA2.0-mini` (block-diffusion MoE)
4. `SDAR-8B-Chat-b32` (semi-autoregressive block diffusion, $b{=}32$; block-normalized $u_i$)

#### Exact Harder Benchmarks & Sample Sizes ($N_{\mathrm{dev}}=240$, $N_{\mathrm{conf}}=600$ per model)
Drop `4×4 Sudoku` and `Countdown-3` from the main headline benchmark (keep only a brief mechanistic bridge if needed):
1. **`Countdown-4`** (4-number target arithmetic, safe-AST verifier, $L{=}64, T{=}24$): `60 dev + 150 conf`
2. **`GSM8K`** (grade-school multi-step math, $L{=}128, T{=}32$): `60 dev + 150 conf`
3. **`MATH-500`** (competition math Levels 1–5, symbolic equivalence verifier, $L{=}256, T{=}32$): `60 dev + 150 conf`
4. **`MBPP` (sanitized/test pool)** (Python code generation, execution unit-test verifier, $L{=}256, T{=}32$): `60 dev + 150 conf`

- **Statistical Power Justification for $p_{\mathrm{Holm}} < 0.01$ ($m{=}8$ family):**
  At $m{=}8$, Holm's strictest first-step threshold is $\alpha' = 0.01/8 = 0.00125$ ($z_{\alpha'/2} = 3.227$). Using the observed discordant rate $p_{\mathrm{disc}} \approx 0.18$ and conservative effect size $\Delta = +7.0\,\mathrm{pp}$ (below the `+8.0` to `+10.7 pp` observed vs. `OSE-K4` in Table 5a of [main.tex](file:///home/tuantb/gecco2027/paper/main.tex)), the paired McNemar sample size for **80%–85% power** is:
  $$N \approx \frac{(3.227\sqrt{0.18} + 0.842\sqrt{0.18 - 0.07^2})^2}{0.07^2} \approx \mathbf{602}$$
  Thus **$N_{\mathrm{conf}} = 600$** (strictly $0\%$ overlap with $N_{\mathrm{dev}}=240$) provides **>80% power at $p_{\mathrm{Holm}} < 0.01$** for $\ge 7\,\mathrm{pp}$ gains and **>90% power at $p_{\mathrm{Holm}} < 0.05$** down to $5.5\,\mathrm{pp}$.

#### Fresh Online Multi-Seed Protocol & Non-Strawman Baselines
- **Zero test-time caching:** All confirmatory metrics are executed via **fresh online rollouts** with distinct Gumbel seeds (`seed_base + s * 10000`, `s ∈ {0,1,2}`), keeping exact $K{=}4$ trajectory parity.
- **Required Non-EA & Ablation Comparators (8-baseline confirmatory family):**
  1. `OSE-K4` ($\tau{=}0.35$) & `OSE-Tuned` (oracle/dev-tuned $\tau \in \{.10,.20,.35,.50\}$)
  2. `ReMDM-K4` & `EB-Sampler-K4` (modern dLLM inference baselines)
  3. `k-DPP` & `GDiv` (run over the discovered 72-schedule archive—strongest static set selectors)
  4. `Cluster-k-DPP` ($k$-means with $k{=}4$ on $\mathbf{z}(x)$ + `k-DPP` per cluster—strongest unsupervised contextual baseline)
  5. `Logistic-Bandit-TopK` (L2-regularized per-policy logistic predictors $\hat{p}_j(\mathbf{z})$ choosing top-$K$)
  6. `CMA-ES-Cont` (CMA-ES directly optimizing a $4{\times}9{=}36$-dim continuous team vector on $0.5 f_1 + 0.5 f_2$, matched dev rollout budget)
  *(Plus ablations on `N_dev`: `Static-EvoSched` [no tree], `MO-wo-f3`, `Random-Pareto`, and `Unregularized-Depth4`.)*

#### B200 Rollout & Time Budget (Grounded in `45,600 rollouts / 68 min` Measured Baseline)
Because `MATH-500` and `MBPP` use $L{=}256, T{=}32$ (~`1.8×–2.0×` longer per rollout on full-attention models, offset slightly by faster `LLaDA2.0-mini` / `SDAR-8B-b32`), conservatively budget **~25,000 rollouts/hr** average across the 4 models:
- **Per Model (~71,040 rollouts):**
  - Phase-1 GPU Discovery (`72` continuous schedules $\times 240$ dev): `17,280`
  - `CMA-ES-Cont` fair dev search (10 gens $\times$ pop 8 $\times$ 4 $\times$ 48 stratified dev tasks): `15,360`
  - Fresh Online Confirmatory (`N_conf = 600`, $K{=}4$):
    - **3 fresh online seeds** for top-4 comparators (`EvoSched-Router`, `Cluster-k-DPP`, `ReMDM-K4`, `OSE-Tuned`): `4 × 3 × 4 × 600 = 28,800`
    - **1 fresh online seed** for remaining 4 comparators (`OSE-K4`, `EB-Sampler-K4`, `Logistic-Bandit-TopK`, `CMA-ES-Cont`, plus `k-DPP` if evaluated separately—note `k-DPP`/`GDiv` can share 1 seed or take `2,400` each): `~9,600–14,400`
- **Grand Total (4 models): `~284,000–303,000` rollouts $\approx$ `10–12 hours` on 1× B200** (or **~7.5–9 hours** if `CMA-ES` uses 12k dev rollouts and 3 seeds cover the top-3 comparators).

#### Strict Go/No-Go Gates (Days 1–5)
- **Day 1 Gate (4-Model Parity & Loader Sanity):** Verify `bs=16/32` vs `bs=1` exact parity (`nan=0`), `SDAR-8B-b32` block-normalized `u_i` & KV-cache correctness, and `>= 12,000 rollouts/hr` on `L=256, T=32` for each of the 4 models. *No-Go:* If any model breaks `bs>1` parity or drops `< 8k/hr`, fix batching or adjust `L_max` immediately before running Phase 1.
- **Day 2 Gate (1-Model Hypothesis Proof on `Dream-7B`, `N_dev=240`):** Run Phase 1 (`72` schedules) + CPU `EvoSched-Router` 5-fold CV.
  - *Go Criteria:* (a) Gen-1 continuous schedules beat best static $M{=}48$ preset by **$\ge +2.5\,\mathrm{pp}$** on dev; (b) `EvoSched-Router` beats `Cluster-k-DPP` and `Logistic-Bandit-TopK` on OOF CV `Vote@4` and `HV3` by **$\ge +2.0\,\mathrm{pp}$**, AND beats `Random-Pareto` on `HV3` in **$\ge 4/5$ folds**.
  - *No-Go / Pivot:* If step-0 features $\mathbf{z}(x)$ fail to beat `Cluster-k-DPP` on Day 2, immediately upgrade $\mathbf{z}(x)$ to **step-2 early-trajectory entropy-trajectory features** (still `$0$ extra NFE`, using steps $t{=}0,1,2$ under a shared prefix policy before branching at $t{=}3$!)—do NOT proceed to full 4-model runs with a weak router.
- **Day 3 Gate (All 4 Models Phase 1 + CPU CV Check):** Finish `72 × 240` on `LLaDA`, `LLaDA2.0-mini`, `SDAR-8B-b32` (~3 hrs GPU); verify `EvoSched-Router` beats `Random-Pareto` on CV `HV3` and `CMA-ES-Cont` in **$\ge 3/4$ models**.
- **Day 4–5 Gate (Fresh Online Confirmatory `N_conf=600` & Holm Gate):** Run online multi-seed confirmatory evaluation (~6–8 hrs GPU).
  - *Go Criteria:* In **$\ge 3/4$ models**, `EvoSched-Router` achieves **$p_{\mathrm{Holm}} < 0.01$** vs. `OSE-K4` and `Logistic-Bandit-TopK`, positive win ($p_{\mathrm{raw}} < 0.05$ or multi-seed `HV3` separation) over `Cluster-k-DPP`, `ReMDM-K4`, `EB-Sampler-K4`, and `CMA-ES-Cont`, with 3-seed std $\le 1.5\,\mathrm{pp}$.

---

### 5. GECCO 2027 (27-Day) vs. ICML / NeurIPS / ICLR Strategy

**Split cleanly into two non-overlapping papers rather than forcing D3 into 27 days:**

1. **Paper 1 — GECCO 2027 (Ship by Jan 25, 2027 — EML Primary Track, target `8.5+/10`):**
   - **Scope:** **`EvoSched-Router` (D5)** — *0-extra-NFE, offline-evolved continuous unmasking-schedule portfolios with step-0 contextual routing* across all 4 dLLM families (`LLaDA-8B`, `Dream-7B`, `LLaDA2.0-mini`, `SDAR-8B-b32`) on `Countdown-4`, `GSM8K`, `MATH-500`, `MBPP` (`N_conf = 600`, fresh 3-seed online rollouts, $p_{\mathrm{Holm}} < 0.01$).
   - **Why it wins GECCO EML:** Preserves your existing **8.5/10 EML Fit**, existing `Prop. 1` + `Thm. 1` + `MaskCross` negative result, and adds the missing **irreplaceability proof** (continuous time-varying schedules + combinatorial tree-set co-evolution + `Thm. 2` Bayes/generalization bounds) cleanly within 27 days.
   - **Schedule (27 days):** Days 1–5 GPU gates + runs; Days 6–12 transfer/ablation/figure scripts; Days 13–18 draft full paper + Jan 18 abstract submission; Days 19–25 internal adversarial Round-3 review + polish for Jan 25 deadline.

2. **Paper 2 — Follow-Up A* ML Venue (NeurIPS / ICLR Cycle):**
   - **Scope:** **Online Coupled Multi-Trajectory Swarm Inference (D3 + Neural Amortized Control)** — cross-stream mid-denoising consensus/disagreement gating, evolutionary particle-Gibbs / selective remasking & prefix-forking across parallel trajectories, evaluated on hard reasoning & coding (`AIME/AMC`, `LiveCodeBench`, `GPQA`) against test-time PRMs, SMC, and best-of-$K$ RL—plus wall-clock throughput/KV-cache Pareto curves.
   - **Zero Overlap:** GECCO solves **decoupled $0$-communication continuous schedule portfolios** (`K × T` independent streams selected at $t{=}0$); the A* ML paper solves **coupled mid-denoising particle interaction & amortized test-time compute allocation**.
