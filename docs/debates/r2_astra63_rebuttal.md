OpenAI Codex v0.180.0
--------
workdir: /home/tuantb/gecco2027
model: gpt-6.3-astra
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: high
reasoning summaries: none
session id: 01a2c37d-a6a6-7791-b158-935f31ec45b2
--------
user
You are Astra 6.3 in Round 2 (Cross-Examination & Convergence) of a brutal A* research strategy debate.
Read docs/debates/r1_hydrogen.md (your opponent's proposal: D5 EvoSched-Router) and re-read your own docs/debates/r1_astra63_clean.md (your proposal: Marginal-Preserving Stratified Order Sampling).

Respond concisely and ruthlessly (target ~1,500–2,000 words, NO code edits, NO long tool dumps):
1. **Direct Attack on Opponent (`EvoSched-Router`):** Expose its 3 weakest assumptions (overfitting risk, B200 runtime realism, baseline fairness / non-EA dominance, theorem soundness, or 27-day feasibility).
2. **Honest Concessions & Self-Audit:** What did Hydrogen get RIGHT that weakens or improves your own `Marginal-Preserving Stratified Order Sampling`? (Be brutally honest about where YOUR proposal could fail!)
3. **Head-to-Head Verdict:** Compare `EvoSched-Router` vs `Marginal-Preserving Stratified Order Sampling` vs a **hybrid** on (a) A* Novelty, (b) Theoretical Rigor, (c) Evolutionary Irreplaceability, (d) Expected Win vs k-DPP/GDiv/OSE-Tuned/ReMDM/EB-Sampler, (e) B200 Runtime Feasibility, and (f) 27-Day GECCO 2027 Risk.
4. **Converged #1 Winning Plan:** Give the exact single unified specification (what stays, what gets cut, exact Week 1–4 schedule to Jan 25, exact Go/No-Go abort thresholds, and what holds for ICML/NeurIPS/ICLR).
codex
I’ll read both proposals, check the claims that could change the verdict, and turn the comparison into one plan with explicit kill criteria. I’ll keep the workspace read-only.
exec
/bin/bash -lc 'wc -lw docs/debates/r1_{hydrogen,astra63_clean}.md; ls docs/debates; ls; cat AGENTS.md 2>/dev/null | head -80' in /home/tuantb/gecco2027
 succeeded in 0ms:
  135  2537 docs/debates/r1_hydrogen.md
  604  4041 docs/debates/r1_astra63_clean.md
  739  6578 total
context_brief.md
r1_astra63.md
r1_astra63_clean.md
r1_hydrogen.md
r2_astra63_rebuttal.md
r2_hydrogen_rebuttal.md
README.md
dist
docs
output
paper
scripts
src
test

exec
/bin/bash -lc 'cat docs/debates/r1_hydrogen.md' in /home/tuantb/gecco2027
 succeeded in 0ms:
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

exec
/bin/bash -lc "sed -n '51,72p' docs/debates/r1_hydrogen.md; sed -n '1,287p' docs/debates/r1_astra63_clean.md" in /home/tuantb/gecco2027
 succeeded in 7ms:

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
## 1. Brutal root-cause diagnosis

### The single most lethal structural flaw

**The paper establishes the value of heterogeneous decoding policies without establishing the incremental value of evolutionary optimization.**

There are three distinct scientific claims.

1. Unmasking order materially affects dLLM reasoning.
2. Complementary decoding policies improve inference-time scaling.
3. Evolution discovers better complementary policies than competing optimization techniques.

The evidence for (1) is strong. The evidence for (2) is promising, subject to the baseline corrections below. The evidence for (3) is presently weak.

GECCO reviewers will interrogate (3). A* ML reviewers will interrogate (2), its generality, and its mechanism.

### New evidence from an exhaustive experiment

The manuscript describes \(M=48\) as non-enumerable. At \(K=4\),

\[
\binom{48}{4}=194,580.
\]

I enumerated **every team on both FP16 development banks**, optimizing actual development Vote@4, breaking ties by Pass@4 and then lexicographic order. I evaluated the selected teams on the existing confirmatory banks.

The exhaustive scan took approximately **5.6 CPU seconds per backbone** using vectorized NumPy.

| Method | LLaDA Pass | LLaDA Vote | Dream Pass | Dream Vote |
|---|---:|---:|---:|---:|
| MO-EvoTeam Knee | 77.3 | 66.0 | 72.0 | 54.7 |
| k-DPP | 77.3 | 68.0 | 71.3 | 54.0 |
| GDiv | 77.3 | 68.0 | 70.7 | 56.0 |
| **Exact Vote-first selection** | **78.0** | **68.0** | 67.3 | **56.7** |
| Exact selection per domain | 76.0 | 66.7 | **74.0** | 52.7 |

All values are percentages. This is an exploratory post-review analysis of an already inspected holdout, not a new confirmatory experiment.

The exact global teams were `[0,11,27,28]` for LLaDA and `[8,10,15,41]` for Dream.

Two conclusions follow.

- Exact deployment-objective optimization already beats the evolutionary knee on Vote for both models.
- Domain-specific optimization substantially improves development Vote but generalizes worse than global selection on both models. D2 has a real overfitting problem before introducing symbolic evolution.

There is an even more damaging detail in the [saved confirmatory results](output/paper_d2/v3_fp16/confirmatory_results.json).

| Backbone | MO team | k-DPP team | MO vs k-DPP Pass wins/losses |
|---|---|---|---:|
| LLaDA | 7, 8, 27, 38 | 7, 8, 27, 39 | 3/3 |
| Dream | 1, 7, 8, 45 | 1, 7, 8, 46 | 2/1 |

**Both optimizers recover 75% identical teams on both backbones.** Increasing \(N\) cannot manufacture a substantive advantage if both methods converge to essentially the same intervention.

### Three baseline defects that must be fixed before submission

These are more urgent than adding another model.

| Baseline | Finding | Required action |
|---|---|---|
| OSE | The implementation adds Gumbel noise directly to confidence scores. Published OSE perturbs negative ordinal ranks. | Implement rank-based OSE and retune its own temperature scale. Rename existing results to score-noise sampling. |
| ReMDM | The remasking allowance is always zero under the reported decoding schedules. | Implement the actual remasking transition and record realized remask counts. |
| EB-Sampler | The implementation uses a cumulative entropy sum with a forced minimum commit count. Published EB subtracts maximum entropy from the sum. | Implement the published criterion and distinguish any fixed-budget modification. |

The [OSE algorithm, Eq. 1](https://arxiv.org/html/2612.30508v1) explicitly uses

\[
s_i=-\operatorname{rank}_i+\lambda G_i.
\]

The [current backend](src/pilots/idea_d/dllm_backend.py#L326-L339) implements \(s_i=p_i+\tau G_i\). These are materially different distributions, particularly when confidence scores saturate.

The [ReMDM loop](src/pilots/idea_d/dllm_backend.py#L515-L522) computes

\[
r_{\max}=\max(0,T_{\rm remaining}-M_{\rm masked}).
\]

Its subsequent commit rule removes \(\lceil M_{\rm masked}/T_{\rm remaining}\rceil\) masks. Starting with \(M_{\rm masked}\ge T_{\rm remaining}\), this preserves that inequality throughout decoding. Consequently, **zero tokens are remasked** at both \(64/20\) and \(128/32\). See the [original ReMDM paper](https://arxiv.org/abs/2503.00307).

The [EB implementation](src/pilots/idea_d/dllm_backend.py#L656-L666) differs from [published Eq. 2](https://arxiv.org/html/2505.24857v1).

Until corrected, withdraw claims of matching these published algorithms. The OSE temperature inversion and compute-multiplier claims also require re-evaluation.

---

## 2. Adversarial critique of D1–D4

GPU estimates below use the observed aggregate throughput of approximately 40,235 original-length trajectories/hour. Longer reasoning generations and block-diffusion backbones require separate calibration.

| Direction | Scientific upside | Fatal risk | Overfitting | Indicative GPU cost | 27-day verdict |
|---|---|---|---|---|---|
| D1 continuous schedules | High | Expensive black-box search with weak optimizer differentiation | Very high | 3–20+ h/model per modest search | Reject as main pivot |
| D2 prompt router | High | Learns dataset identity or length shortcuts | High | 1–3 h extraction, CPU search | Conditional go |
| D3 interacting trajectories | Very high | Interaction destroys cached factorization and can amplify shared errors | Extreme | 10–40+ h/model | A* research |
| D4 scale and rigor | Moderate | Better evidence may establish optimizer equivalence | Low–moderate | 5–12 h with controlled design | Mandatory |
| **D5 stratified sampling** | **Very high** | Conditional strata may carry insufficient success information | Moderate | 0.3–1 h pilot, larger validation needed | **A* priority** |

### D1 — Continuous or symbolic schedules

The premise that k-DPP and GDiv become undefined in continuous spaces is false.

A competitor can sample 128–512 schedules by Sobol sequences, evaluate them on development data, construct behavioral embeddings, and apply k-DPP or greedy selection. Continuous DPP formulations also exist.

CMA-ES, TPE, Bayesian optimization and random search become particularly serious competitors.

For a modest population of 32, 20 generations, 64 prompts and four trajectories,

\[
32\cdot20\cdot64\cdot4=163,840
\]

rollouts are required per optimizer run, approximately 4.1 hours at historical throughput. Five search seeds consume approximately 20 hours before independent testing.

**Verdict:** Continuous dimensionality creates computational difficulty. It does not demonstrate evolutionary necessity.

### D2 — Prompt-adaptive routing

This is the strongest near-term extension because the existing bank supports inexpensive counterfactual CPU evaluation.

Its central unknown is whether initial model features predict **which policies outperform others within the same domain**.

Cross-domain rank inversion alone provides no answer.

Required controls include:

- Domain-ID-only routing.
- Prompt-length-only routing.
- Regularized logistic routing.
- Shallow CART or gradient-boosted routing.
- Contextual k-DPP and conditional greedy selection.
- Within-domain permutation of router features.

My exhaustive per-domain experiment already demonstrates the danger. Dream development Vote increases from \(89/150\) to \(106/150\), while old-holdout Vote decreases from \(85/150\) to \(79/150\).

**Verdict:** Proceed only if conditional policy usefulness survives grouped, nested cross-validation.

### D3 — Coupled multi-trajectory decoding

D3 changes the inference distribution fundamentally. That gives it the greatest scientific potential among D1–D4.

However:

- Early consensus can synchronize incorrect trajectories.
- Enforced disagreement can destroy legitimate high-confidence commitments.
- Token positions across partially generated rationales may have incompatible semantics.
- Existing single-trajectory caches cannot evaluate interactions.
- The MaskCross experiment provides a warning about indiscriminate information exchange.

There is adjacent competition from [S³ trajectory search](https://arxiv.org/abs/2604.06260), [Order-Token Search](https://aclanthology.org/2026.emnlp-main.24/) and [learned scheduling](https://proceedings.mlr.press/v306/xu26ah.html).

Static k-DPP cannot directly reproduce state-dependent interaction. Particle resampling, contextual bandits, hand-designed repulsion and learned controllers can.

**Verdict:** Preserve the interaction idea, impose a mathematically controlled coupling mechanism, and develop it through D5.

### D4 — Scale and rigor

D4 is unavoidable. Correcting the baselines, increasing sample size and testing fresh stochastic realizations will determine whether there is a paper worth scaling.

However, archive pruning, regularization and additional benchmarks cannot establish an evolutionary advantage by themselves.

A plausible outcome is that Random-Pareto remains superior on test hypervolume because its weaker selection pressure reduces finite-sample overfitting. That would itself be an interesting evolutionary computation result.

**Verdict:** Execute immediately. Accept its scientific outcome even if it undermines the current method.

---

## 3. My #1 A* architecture — D5

# Marginal-Preserving Stratified Order Sampling

The central research question should be:

> Can we improve the probability that at least one diffusion trajectory solves a problem while preserving the exact single-trajectory sampling distribution and inference budget?

This gives a cleaner contribution than general-purpose evolutionary schedule optimization.

### 3.1 Representation

Let a frozen rank-based OSE sampler generate

\[
Y=F_\theta(x,U),
\]

where \(U\) contains all random variables used by the sampler.

Represent the first selected position of a Plackett–Luce draw using inverse-CDF sampling. This is distributionally equivalent to selecting the first element through Gumbel ranking.

Use two independent uniforms:

- \(u_1\) for the first position selection at the beginning of decoding.
- \(u_2\) for the first position selection at one-quarter of the decoding horizon.

Partition each uniform into four equal-probability intervals. This creates 16 equiprobable randomization cells.

\[
c=4\lfloor4u_1\rfloor+\lfloor4u_2\rfloor.
\]

For block-diffusion models, define decisions within the currently active block and use normalized progress.

The genotype is a depth-two routing tree:

\[
g=(T,\pi_1,\ldots,\pi_L),\qquad L\le4,
\]

where each leaf stores a permutation \(\pi_\ell\in S_{16}\), decoded into four groups of four cells.

A single leaf has

\[
\frac{16!}{(4!)^4\,4!}=2,627,625
\]

distinct unordered balanced partitions.

Each internal node selects one feature and one threshold from training-set deciles.

**Step-zero features**

1. Mean predictive entropy.
2. Entropy standard deviation.
3. Mean top-two probability margin.
4. Fraction of nearly tied position scores.
5. Fraction of predicted EOS or padding tokens.
6. Entropy difference between early and late positions.
7. Active-block length.
8. Log prompt length.

No labels, verifier outputs or future trajectory information enter the router.

### 3.2 Inference algorithm

For each prompt:

1. Run the ordinary initial model forward pass.
2. Extract the eight features.
3. Traverse the routing tree.
4. Obtain the four balanced cell groups.
5. Independently sample one cell uniformly from each group.
6. Sample the designated uniforms conditionally inside their cells. Draw every remaining random variable independently.
7. Randomly permute the four trajectory assignments.
8. Complete four parallel denoising trajectories.
9. Return ordinary plurality voting or verifier-assisted Pass@4.

The first forward pass can be shared where model semantics permit. The method requires no additional denoising step and no inter-trajectory token exchange.

### 3.3 Theorem — exact marginal preservation and coverage dominance

Fix a prompt \(x\). Partition the sampler's random space into \(K\) equal-probability strata \(A_1,\ldots,A_K\).

Let

\[
p_j=\Pr(Y\text{ correct}\mid U\in A_j,x),
\qquad
\bar p=\frac1K\sum_jp_j.
\]

Independently draw one trajectory within each stratum and randomly permute the outputs.

**Claim 1.** Each individually indexed output has exactly the original sampler's marginal distribution.

**Claim 2.** Stratification weakly dominates i.i.d. sampling on Pass@K.

\[
\begin{aligned}
P_{\rm strat}
&=1-\prod_{j=1}^{K}(1-p_j)\\
&\ge1-(1-\bar p)^K\\
&=P_{\rm iid}.
\end{aligned}
\]

The inequality follows immediately from AM–GM. It is strict when stratum success probabilities differ.

**Claim 3.** Expected pairwise conditional answer collisions decrease.

Let \(q_j(a)\) denote the conditional probability of answer \(a\) in stratum \(j\), and \(\bar q=K^{-1}\sum_jq_j\). For a uniformly chosen pair of distinct trajectories,

\[
C_{\rm iid}-C_{\rm strat}
=
\frac{1}{K(K-1)}
\sum_{j=1}^{K}\|q_j-\bar q\|_2^2

exec
/bin/bash -lc "sed -n '288,"'$p'"' docs/debates/r1_astra63_clean.md; wc -w docs/debates/context_brief.md; sed -n '44,51p' docs/debates/r1_hydrogen.md" in /home/tuantb/gecco2027
 succeeded in 0ms:
\ge0.
\]

The identity also applies when summing over the subset of incorrect answers, measuring unconditional wrong-answer pair collisions.

This gives an exact mechanistic connection between the intervention, coverage and collision reduction.

**There is no universal Vote@K guarantee.** Stratification can reduce repeated correct answers as well. That tension motivates the multi-objective formulation.

The AM–GM argument itself is elementary. The research contribution must come from the diffusion-specific construction, efficient partition learning, theoretical characterization and demonstrated scaling. Related work already includes [Learning Stratified Policies](https://arxiv.org/abs/2611.23154) and [joint initial noise design](https://arxiv.org/abs/2605.11311). A novelty claim must distinguish this proposal from both.

### 3.4 Objectives and evolutionary search

Use actual deployment objectives:

\[
\begin{aligned}
f_1(g)&=\widehat{\operatorname{Pass}}@4,\\
f_2(g)&=\widehat{\operatorname{Vote}}@4,\\
f_3(g)&=-\text{number of active decision nodes}.
\end{aligned}
\]

Use nested validation to select a final operating point. Report wrong-answer collisions as a mechanistic measurement initially.

Drop SQD from the primary optimization. Its empirical incremental value is currently unsupported.

**Evolutionary operators**

- Balanced crossover that preserves four cells per stratum.
- Within-leaf cell swaps.
- Threshold mutation.
- Feature replacement.
- Subtree crossover and pruning.
- Population 64, 80 generations, 10 independent search seeds.

The important computational property is that development trajectories can be generated **once per randomization cell**, then regrouped offline. Independent replicate banks allow estimation of partition generalization without introducing a GPU call per mutation.

### 3.5 Is evolution mathematically irreplaceable?

**No. None of D1–D5 can honestly guarantee that.**

For a finite genotype space, exhaustive optimization can recover the optimum. A sufficiently expressive RL policy can represent the same decisions. Random search has nonzero probability of recovering any feasible genotype.

The defensible distinctions are:

| Competitor | What D5 changes | Can competitor still win? |
|---|---|---|
| Static k-DPP / GDiv | Selects complementary conditional randomization strata while preserving a base marginal | Yes, through constrained or contextual extensions |
| Random-Pareto | Searches structured balanced partitions and routing trees | Yes |
| Logistic router | Supports nonlinear interactions and structured partition outputs | Yes |
| RL / contextual bandit | Uses reusable full-information development outcomes for feasible partitions | Yes |
| OSE-Tuned | Guarantees Pass dominance over the **same** i.i.d. base sampler | Different tuned samplers can win |
| ReMDM / EB-Sampler | Can potentially serve as alternative base samplers if their randomization supports conditioning | Yes |

The theorem establishes why **stratification** matters. The optimizer comparison establishes whether evolution is a useful way to discover good strata.

That separation is essential.

The most dangerous scientific outcome is that the 16 cells have nearly identical conditional accuracy. Under that outcome, the theoretical improvement is negligible. Kill the architecture early if that occurs.

---

## 4. Experimental blueprint — 1× B200

### 4.1 Models and benchmarks

Use exactly these four checkpoints.

| Model | Role |
|---|---|
| `GSAI-ML/LLaDA-8B-Instruct` | Original masked diffusion |
| `Dream-org/Dream-v0-Instruct-7B` | AR-initialized masked diffusion |
| `inclusionAI/LLaDA2.0-mini` | Block-diffusion MoE |
| `JetLM/SDAR-8B-Chat-b32` | Semi-autoregressive block diffusion |

For the latter two, preserve native block attention, active-mask constraints, logit alignment and cache semantics. Validate against their official generation routines. See the [LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini) and [SDAR](https://huggingface.co/JetLM/SDAR-8B-Chat-b32) model cards.

Describe these as four checkpoints spanning multiple decoding architectures. Calling them four independent model families overstates the architectural independence.

### 4.2 Sample allocation

Under the stated GPU budget I would prioritize a powered pooled comparison over four underpowered independent experiments.

| Benchmark | Unique confirmatory prompts | Prompts per model | Initial generation budget |
|---|---:|---:|---|
| GSM8K | 600 | 150 | 128 tokens / 32 steps |
| MATH-500 | 500 | 125 | 256 tokens / 64 steps |
| Countdown-4 | 500 | 125 | 64 tokens / 20 steps |
| **Total** | **1,600** | **400** | |

Randomly assign each prompt to one model, stratifying benchmark difficulty and MATH subject. Evaluate all compared methods on that same prompt-model pairing.

This supports a pooled inference claim over a prespecified model-task mixture. It does **not** support individually powered claims for every model.

Use 192 separate development prompts per model, with 64 from each domain. Draw mathematics development items from the MATH training partition, explicitly deduplicated against MATH-500. Exclude every previously used GSM8K prompt.

Countdown-4 should contain unique number-multiset/target pairs, with difficulty stratification by minimum solution complexity and number of valid expressions. Verify the actual returned expression.

Retain Sudoku as a diagnostic appendix. Reserve HumanEval and MBPP for the larger follow-up, where generation length, execution infrastructure and code-specific aggregation can be handled properly.

### 4.3 Statistical power

For paired binary comparisons, define

\[
q=P(A\ne B),\quad
\delta=P(A=1)-P(B=1).
\]

A conservative planning approximation is

\[
N\approx
\frac{q\left[
z_{1-\alpha/(2m)}+z_{1-\beta}
\right]^2}{\delta^2}.
\]

With four prespecified primary comparisons, familywise \(\alpha=0.01\), 80% power and \(q=0.20\):

| True absolute gain | Required unique prompts |
|---|---:|
| 8 pp | 467 |
| 5 pp | 1,196 |
| 4 pp | 1,868 |
| 3 pp | 3,320 |
| 2 pp | 7,469 |
| 1 pp | 29,876 |

At \(N=1,600\), approximate detectable effects are:

- **4.32 pp** for \(q=.20\).
- **4.83 pp** for \(q=.25\).
- **5.29 pp** for \(q=.30\).

At \(N=400\) per model, the detectable effect is approximately 8.64 pp for \(q=.20\).

With the original eight-comparison Holm family, 1,600 prompts detect roughly 4.55 pp at \(q=.20\).

**The claim that 300–500 prompts will settle a 1–2 pp difference is statistically indefensible.**

These calculations are planning approximations. Freeze the paired discordance estimate from development and validate exact operating characteristics by simulation before confirmation. No design guarantees \(p_{\rm Holm}<.01\).

### 4.4 Baseline competition

For the GECCO paper, train a constrained depth-two D2 controller using the same bank and actual Pass/Vote objectives.

Run the following optimizer tournament entirely on development data.

| Comparator | Configuration |
|---|---|
| Exact enumeration | All 194,580 static \(K=4\) teams |
| k-DPP | Greedy MAP with tuned quality scaling |
| GDiv | Greedy marginal coverage |
| Conditional k-DPP / GDiv | Per-domain or router-leaf estimates |
| Random-Pareto | Identical feasible representation, objective calls and archive capacity |
| Logistic router | L2-regularized per-policy or per-team outcome prediction |
| Contextual bandit | LinUCB and linear Thompson sampling with frozen test policy |
| BO | TPE or random-forest surrogate for mixed discrete variables |
| CMA-ES | Random-key encoding for teams or balanced partitions |
| Simple RL | REINFORCE with a learned baseline and the same feature set |
| CART / boosted trees | Direct prediction of development team utility |
| Domain-only selector | Exact Vote-first team per domain |
| OSE-Tuned | Faithful rank-based sampler, development grid \(\lambda\in\{0.5,1,2,4\}\) |
| ReMDM | Faithful remasking transitions, three development settings |
| EB-Sampler | Published entropy criterion, three development settings |

CMA-ES is itself evolutionary. Include it as an alternative evolutionary family, alongside genuinely non-evolutionary comparators.

Evaluate optimizer performance at 256, 1,024 and 4,096 unique objective evaluations with 10–20 search seeds. Report CPU time, held-out utility, attainment curves and generalization gaps. Give supervised methods access to the same development outcomes.

The four prespecified primary GECCO comparisons should pit the locked evolutionary router against:

1. Strongest development-selected static selector, including exhaustive search.
2. Strongest development-selected non-evolutionary structured optimizer.
3. Logistic router.
4. Faithful OSE-Tuned.

Primary endpoint is verifier-free Vote@4. Pass@4, HV3 and per-model analyses are secondary. Include ReMDM and EB-Sampler in the additional online audit and promote them to full confirmation if resources permit.

For D5, change the primary endpoint to Pass@4 and include its identical i.i.d. base sampler as the mandatory mechanistic control.

### 4.5 Fresh online protocol

The present extraction code reuses fixed policy seeds across prompts. That creates a risk of selecting favorable random-number realizations as part of the policy.

For the new experiment:

- Freeze prompt IDs, checkpoint revisions, feature definitions, aggregation and method configurations before testing.
- Assign random streams by `(split, model, prompt_id, replicate, trajectory, randomness_type)`.
- Use independent development and confirmation seed namespaces.
- Run three fresh online replicates per prompt-method pair.
- Use common random numbers across methods where their sampling semantics permit.
- Never treat three realizations of one prompt as three independent questions.
- Average paired method differences within prompt, then perform stratified prompt-level inference.
- Use a studentized paired test or stratified paired bootstrap with prompt clustering, with single-replicate exact McNemar as sensitivity analysis.
- Report confidence intervals, raw and Holm-adjusted p-values, absolute gains, discordance counts, actual NFE, peak memory and wall-clock latency.

Report the full seed distribution of optimizer performance separately from decoding variance.

### 4.6 GPU ledger

The existing historical rate is approximately 11.18 trajectories/s.

| Component | Trajectories |
|---|---:|
| Development, 4 models × 192 prompts × 48 policies × 2 draws | 73,728 |
| OSE, ReMDM and EB development tuning, ten configurations × four draws | 30,720 |
| Five primary methods × 1,600 prompts × 3 replicates × 4 | 96,000 |
| Ten additional methods × 192 stratified prompts × 3 replicates × 4 | 23,040 |
| Integration and correctness checks | 4,096 |
| **Total** | **227,584** |

At the old measured rate, this requires **5.66 GPU hours**.

At six trajectories/s, it requires **10.54 hours**. At five trajectories/s, it requires **12.64 hours**.

Thus the 12-hour plan requires roughly **5.27 sustained trajectories/s**, before setup overhead.

This is a conditional budget. MATH-500 and the two new backbones have unmeasured throughput. The historical 68-minute run cannot establish their cost.

If throughput is insufficient, prioritize corrected baselines and independent prompt count. Reduce secondary audit size and duplicated deterministic development draws first.

### 4.7 Strict Days 1–5 gates

| Day | Required experiment | Go condition | No-Go consequence |
|---|---|---|---|
| **1 — Dec 30** | Correct OSE, ReMDM, EB and measure all four adapters | Deterministic reference parity, stochastic distribution checks, realized remasking, projected runtime ≤12 h | Suspend published-baseline claims and reduce architecture breadth if necessary |
| **2 — Dec 31** | Fresh pilot, approximately 64 prompts/domain on original models | Useful accuracy range, acceptable truncation, stable extraction, measurable policy differences | Adjust generation length or remove failed benchmark from confirmatory plan |
| **3 — Jan 1** | Nested grouped D2 evaluation | ≥3 pp pooled Vote improvement over strongest static method, positive on both original models, meaningful gain over domain-only routing | Kill D2 headline |
| **4 — Jan 2** | Matched-budget optimizer tournament | EA ≥2 pp ahead of best non-EA router on grouped validation or ≥2× cheaper to reach equal prespecified utility, stable across search seeds | Remove evolutionary superiority claim |
| **5 — Jan 3** | Replication, power simulation and protocol freeze | Predicted detectable effect under measured discordance fits budget, no baseline defects, no material seed instability | Ship a calibrated D4 study or reconsider full-paper submission |

For MATH, investigate truncation explicitly. An apparent accuracy improvement caused by one policy producing shorter answers is a different mechanism from improved reasoning.

The D2 and optimizer thresholds are screening gates. They do not replace independent significance testing.

---

## 5. GECCO versus A* strategy

### GECCO 2027 — January 25

**Ship a rigorous evolutionary machine learning study of policy-team selection and its generalization limits.**

Suggested title:

> **When Does Evolution Improve Diffusion-LM Decoding? Multi-Objective Policy Teams under Finite Evaluation Budgets**

The paper should contain:

1. Verified policy heterogeneity and architectural inversion.
2. Corrected contemporary sampler comparisons.
3. Exact optimization at \(M=24,48,\ K=4\).
4. Genuine large-space optimization at \(K=8\).
5. Matched-budget search and generalization curves.
6. Fresh online multi-seed confirmation.
7. Conditional symbolic routing only if Days 3–4 pass.

The strongest possible GECCO contribution may be identifying a regime transition:

> At small development sizes, stronger optimization increases selection overfitting. At sufficient data or search-space complexity, structured evolutionary search improves held-out portfolio utility.

That hypothesis is falsifiable, directly relevant to evolutionary computation, and explains the current Random-Pareto findings. It needs experimental verification.

### Schedule

| Dates | Deliverable |
|---|---|
| Dec 30–Jan 3 | Baseline repairs, architecture gates, protocol freeze |
| Jan 4–8 | Development extraction and CPU optimizer tournament |
| Jan 9–12 | Locked online confirmation |
| Jan 13–15 | Statistical audit, figures and manuscript restructuring |
| Jan 16–17 | Independent adversarial review |
| **Jan 18** | Submit abstract |
| Jan 19–22 | Reproducibility audit and final revisions |
| Jan 23–24 | Final PDF and submission checks |
| **Jan 25** | Submit full paper |

The [official GECCO dates](https://gecco-2027.sigevo.org/Important-Dates) confirm both deadlines.

### ICML / NeurIPS / ICLR follow-up

Develop D5 independently as a general inference-time sampling contribution.

Suggested title:

> **Stratifying the Order: Marginal-Preserving Test-Time Scaling for Diffusion Language Models**

A credible A* paper would require:

- Exact marginal-preservation and coverage theory.
- Strong comparison against random stratification, antithetic order noise, Latin hypercube sampling and learned stratified policies.
- Demonstrated benefit beyond the identical i.i.d. base sampler.
- Multiple sampler families and architectural regimes.
- \(K\in\{2,4,8,16\}\) scaling.
- Larger mathematical and executable-code evaluations.
- A learned-versus-handcrafted partition comparison.
- Evidence that the gain persists under matched latency and NFE.

If logistic routing or BO discovers equally good partitions, use that result. The A* contribution remains scientifically meaningful because the distributional intervention has independent theoretical value.

## Final decision

| Strategy | My assessment |
|---|---|
| Submit current manuscript unchanged | **Reject recommendation** |
| D1 immediately | Excessive compute and optimization risk |
| D2 alone | Insufficient protection against routing overfit |
| D3 immediately | Excessive implementation risk |
| **D4 + gated D2** | **Best GECCO strategy** |
| **D5 marginal-preserving stratification** | **Best A* research bet** |

The highest-priority discovery from this review is that the strongest published sampler comparisons are currently compromised, and exhaustive four-member selection is inexpensive enough to challenge the central evolutionary argument directly.

**Fix those two problems before spending GPU time enlarging the experiment.** A clear accept requires discovering a reproducible scientific effect that survives strong competing explanations. More rollouts alone will not deliver it.
780 docs/debates/context_brief.md
   - **Leaf Payloads:** Each leaf $\ell \in \{1,\dots,L\}$ stores a **set $S_\ell \subset \{1,\dots,M\}$, $|S_\ell|=K$** of continuous schedules from the discovered archive.

#### B. Objectives & Anti-Overfit Training (`EvoSched-Router`)
- **Objectives on $I_{\mathrm{tr}}$:** Evaluate $\mathbf{f}(\mathcal{R}) = \big(f_1(\mathcal{R}), f_2(\mathcal{R}), f_3(\mathcal{R})\big)$ using exact contextual equivalents of $\widetilde{\mathrm{SoftPass}}@K$, $\mathrm{SmoothVote}@K$, and leaf-weighted $\frac{1}{K}\log\det L_{S_\ell,S_\ell}$ (where $L^{(\ell)}$ is computed strictly on the task subset routed to leaf $\ell$!).
- **Fixing the `HV3` CV Overfitting Bug:**
  1. **Bootstrap/CV-Penalized Selection:** During CPU NSGA-II, score each candidate $\mathcal{R}$ by $\hat{f}_m(\mathcal{R}) - \lambda\,\hat{\sigma}_{\text{5-fold},m}(\mathcal{R})$ ($\lambda \approx 0.5$) rather than raw in-sample mean.
  2. **Inner-CV Archive Pruning:** Before choosing $\{\text{Knee, Cov, Vote}\}$ on $I_{\mathrm{tr}}$, deduplicate near-identical Rank-0 phenotypes and rank candidates by **inner 3-fold OOF hypervolume**—eliminating the Rank-0 extreme-point selection variance that caused `random_pareto` to beat `MO-Knee` at `|PF| ≈ 19–23`.


exec
/bin/bash -lc "cat docs/debates/context_brief.md; sed -n '449,501p' docs/debates/r1_astra63_clean.md; sed -n '76,95p' docs/debates/r1_astra63_clean.md" in /home/tuantb/gecco2027
 succeeded in 0ms:
# Debate Brief: Elevating `MO-EvoTeam` from `~6–7/10` to `8.5+/10` (Clear Accept, GECCO 2027 / A* Venue)

## 1. Current Verified State (`paper/main.pdf`, 8 content pages + refs, Unquantized FP16)
- **Compute & Data Completed:** `45,600` unquantized **FP16** rollouts (`nan=0`, B200, `bs=32`, `4/4` exact parity vs `bs=1`) across `600` model–task evaluations (`150` dev + `150` strictly disjoint confirmatory/model, `0%` overlap) on frozen `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B` across `4×4 Sudoku-Hard`, `Countdown-3`, and `GSM8K`.
- **Verified Empirical Findings (All confirmed in FP16!):**
  - Single-policy accuracy spreads **`3.04×`** (LLaDA) and **`5.85×`** (Dream; Sudoku `0%–88%` / `0%–84%`).
  - Within-backbone cross-domain rank correlations are mostly null/negative (LLaDA: `ρ ∈ [0.029, 0.256]`, all `p>0.22`; Dream CD-3 vs Sud/GSM8K: `ρ = -0.003, -0.184`).
  - Cross-architecture inversion: `center_out·margin·t0` scores **`80%` on LLaDA Sudoku vs `0%` on Dream Sudoku**, identically in FP16 and 4-bit NF4 (**precision audit `N=150`/model: `ρ=0.941`, `p=8.65e-12` LLaDA; `ρ=0.854`, `p=1.10e-7` Dream**).
  - `OSE` temperature inversion across domains: Sudoku `t=0.10 > 0.50` (`0.92 vs 0.62` LLaDA; `0.88 vs 0.52` Dream); Countdown-3 `t=0.50 > 0.10` (`0.56 vs 0.42` LLaDA; `0.38 vs 0.24` Dream).
  - Wrong-answer collisions average `23.2%–24.1%` (max `81.4%`); `OSE-K4` ties on `44.0%` of instances on both models (`MO-EvoTeam`: `25.9%`/`24.7%`).
  - Controlled `MaskCross` negative result (`115` wrong-parent pairs, 4-bit NF4): two-parent token crossover fails to beat matched-NFE mutation (`2.0×–3.5×` worse) or `OSE` (`3.6×–5.3×` worse).
- **Verified `MO-EvoTeam` v3 Results (After fixing ALL 6 Round-2 math/stat bugs):**
  - **EML / GECCO Fit jumped `4.33 → 8.50 / 10`** (Astra 6.3: `9/10`, Hydrogen: `8/10`); Experiments `4.67 → 6.00 / 10`.
  - `M=24` (`C(24,4)=10,626`): matches `Exact-PF` Knee accuracy (`0.720/0.600` LLaDA, `0.653/0.513` Dream) & `HV_full` (`0.4991`, `0.4138`) at `8.2×–8.9×` fewer evals (`1,301 / 1,189`).
  - **Untouched Confirmatory (`N=150`/model, `M=48` FP16):**
    - LLaDA: `MO` `0.773/0.660` vs `OSE-K4` `0.693/0.553` (`p_raw=0.036/0.009`, `p_holm=0.246/0.072`), `topk` `0.687/0.633` (`p_holm=0.002` Pass), `OSE-Tuned` `0.727/0.647`, `ReMDM-K4` `0.753/0.647`, `EB-Sampler-K4` `0.767/0.640`, `k-DPP` `0.773/0.680`.
    - Dream: `MO` **`0.720`/0.547** (#1 Pass@4!) vs `OSE-K4` `0.633/0.460` (`p_raw=0.047/0.019`), `OSE-Tuned` `0.633/0.547` (`p_raw=0.019`), `antithetic` `0.613/0.487` (`p_holm=0.042` Pass), `ReMDM-K4` `0.673/0.547`, `EB-Sampler-K4` `0.667/0.580`, `k-DPP` `0.713/0.540`.
  - **Transfer (`M=48` FP16):** `Dream→LLaDA` `#1 Vote@4 = 0.600` (`k-DPP 0.540`); `LLaDA LODO Sudoku` `0.860/0.800` (`k-DPP 0.620/0.580`, `GDiv 0.320/0.320`).
  - **Exact Theory:** Normalized `SoftPass@K` (Prop. 1) + exact multi-valid `m_i^{max}` plurality collision bound (Thm. 1).

## 2. Exact Blockers Holding Score at `~6–7/10` (Weak Accept / Borderline)
1. **Evolutionary Irreplaceability Gap:** On a static discrete `M=24/48` preset bank, `MO-EvoTeam` statistically ties non-evolutionary `k-DPP` / `GDiv` on single-point in-model metrics AND loses to matched-budget `random_pareto` and 2-objective `mo_wo_f3` on fair `HV3` in **`3/4` CV splits** (`N_tr=120`, finite-sample selection variance on `|PF|≈19–23`).
2. **Statistical Power & Holm Survival:** At `N=150`/model confirmatory, `OSE-K4` gains are nominal (`p_raw=0.009–0.047`) and fail `m=8` Holm (`p_holm=0.072–0.246`); all 20 Nadeau–Bengio 10-split `t`-tests are non-significant (`p ∈ [0.097, 0.993]`). No separation yet vs `ReMDM-K4` / `EB-Sampler-K4`.
3. **Cached Single-Seed Rollouts:** Teams are evaluated on the cached extraction seed rather than fresh online multi-seed rollouts.
4. **Toy-Task Perception:** `4×4 Sudoku` and `Countdown-3` feel small for A* venues (NeurIPS/ICML/ICLR/GECCO Best-Paper level).
5. **Backbone Breadth:** Only 2 dLLM families evaluated so far.

## 3. Available Assets & Hard Deadlines
- **Dedicated Compute:** `1× NVIDIA B200 (178.35 GiB HBM3e, cc=10.0, native BF16/FP16)`. Measured throughput: **`45,600` unquantized FP16 rollouts completed in `68 minutes`** (`6× MPS` workers, `bs=32`, `nan=0`). Running `~200k–400k` rollouts takes only `~5–10 hours`!
- **4 Distinct dLLM Families Already Downloaded Locally on B200:**
  1. `LLaDA-8B-Instruct` (from-scratch masked diffusion)
  2. `Dream-v0-Instruct-7B` (AR-initialized masked diffusion)
  3. `LLaDA2.0-mini` (block-diffusion MoE/mini architecture!)
  4. `SDAR-8B-Chat-b32` (semi-autoregressive block diffusion, `b=32`!)
- **Timeline:** **GECCO 2027** Abstract `2027-01-18` / Full Paper `2027-01-25` (**27 days** remaining!). Also consider whether a follow-up **A* ML venue (ICML / NeurIPS / ICLR)** track changes the optimal roadmap.

## 4. Candidate Next Directions (Critique All 4 + Propose Your Own #5!)
- **D1 — Continuous / Symbolic Time-Varying $K$-Member Unmasking Schedules:** Replace discrete `M=24/48` presets with evolved continuous parameterized schedules `(mode_mix(t), prior_curve(t), temp_curve(t), remask_gate(t))` jointly across $K$ parallel trajectories — a search space where `k-DPP` and `GDiv` **cannot even be defined**.
- **D2 — Step-0 Prompt-Adaptive MAP-Elites / Symbolic Policy Router (`0` extra NFE):** Evolve a lightweight step-0 policy router using cheap model-internal features (initial entropy/margin profile, prompt length, structural tokens) that selects a *prompt-specific* complementary $K$-team — directly exploiting cross-domain rank orthogonality and `OSE` temperature inversion (`Sudoku t=0.10` vs `CD-3 t=0.50`)!
- **D3 — Mid-Denoising Coupled Multi-Trajectory Interaction:** Co-evolve coupled multi-stream denoising rules (e.g., antithetic early unmasking + mid-step disagreement/consensus gating + selective remasking across the $K$ parallel streams) — turning independent parallel runs into a true interacting evolutionary swarm inside inference.
- **D4 — Scale & Rigor Upgrade (Same Paradigm):** Keep discrete policy teams, add regularized CV-penalized EMO + archive pruning, expand to all **4 dLLM families** (`LLaDA`, `Dream`, `LLaDA2.0-mini`, `SDAR-8B-b32`), harder benchmarks (`GSM8K-300+`, `MATH-500`, `HumanEval/MBPP`, `Countdown-4`), and fresh online multi-seed rollouts.
| Simple RL | REINFORCE with a learned baseline and the same feature set |
| CART / boosted trees | Direct prediction of development team utility |
| Domain-only selector | Exact Vote-first team per domain |
| OSE-Tuned | Faithful rank-based sampler, development grid \(\lambda\in\{0.5,1,2,4\}\) |
| ReMDM | Faithful remasking transitions, three development settings |
| EB-Sampler | Published entropy criterion, three development settings |

CMA-ES is itself evolutionary. Include it as an alternative evolutionary family, alongside genuinely non-evolutionary comparators.

Evaluate optimizer performance at 256, 1,024 and 4,096 unique objective evaluations with 10–20 search seeds. Report CPU time, held-out utility, attainment curves and generalization gaps. Give supervised methods access to the same development outcomes.

The four prespecified primary GECCO comparisons should pit the locked evolutionary router against:

1. Strongest development-selected static selector, including exhaustive search.
2. Strongest development-selected non-evolutionary structured optimizer.
3. Logistic router.
4. Faithful OSE-Tuned.

Primary endpoint is verifier-free Vote@4. Pass@4, HV3 and per-model analyses are secondary. Include ReMDM and EB-Sampler in the additional online audit and promote them to full confirmation if resources permit.

For D5, change the primary endpoint to Pass@4 and include its identical i.i.d. base sampler as the mandatory mechanistic control.

### 4.5 Fresh online protocol

The present extraction code reuses fixed policy seeds across prompts. That creates a risk of selecting favorable random-number realizations as part of the policy.

For the new experiment:

- Freeze prompt IDs, checkpoint revisions, feature definitions, aggregation and method configurations before testing.
- Assign random streams by `(split, model, prompt_id, replicate, trajectory, randomness_type)`.
- Use independent development and confirmation seed namespaces.
- Run three fresh online replicates per prompt-method pair.
- Use common random numbers across methods where their sampling semantics permit.
- Never treat three realizations of one prompt as three independent questions.
- Average paired method differences within prompt, then perform stratified prompt-level inference.
- Use a studentized paired test or stratified paired bootstrap with prompt clustering, with single-replicate exact McNemar as sensitivity analysis.
- Report confidence intervals, raw and Holm-adjusted p-values, absolute gains, discordance counts, actual NFE, peak memory and wall-clock latency.

Report the full seed distribution of optimizer performance separately from decoding variance.

### 4.6 GPU ledger

The existing historical rate is approximately 11.18 trajectories/s.

| Component | Trajectories |
|---|---:|
| Development, 4 models × 192 prompts × 48 policies × 2 draws | 73,728 |
| OSE, ReMDM and EB development tuning, ten configurations × four draws | 30,720 |
| Five primary methods × 1,600 prompts × 3 replicates × 4 | 96,000 |
| Ten additional methods × 192 stratified prompts × 3 replicates × 4 | 23,040 |
| Integration and correctness checks | 4,096 |
| **Total** | **227,584** |

r_{\max}=\max(0,T_{\rm remaining}-M_{\rm masked}).
\]

Its subsequent commit rule removes \(\lceil M_{\rm masked}/T_{\rm remaining}\rceil\) masks. Starting with \(M_{\rm masked}\ge T_{\rm remaining}\), this preserves that inequality throughout decoding. Consequently, **zero tokens are remasked** at both \(64/20\) and \(128/32\). See the [original ReMDM paper](https://arxiv.org/abs/2503.00307).

The [EB implementation](src/pilots/idea_d/dllm_backend.py#L656-L666) differs from [published Eq. 2](https://arxiv.org/html/2505.24857v1).

Until corrected, withdraw claims of matching these published algorithms. The OSE temperature inversion and compute-multiplier claims also require re-evaluation.

---

## 2. Adversarial critique of D1–D4

GPU estimates below use the observed aggregate throughput of approximately 40,235 original-length trajectories/hour. Longer reasoning generations and block-diffusion backbones require separate calibration.

| Direction | Scientific upside | Fatal risk | Overfitting | Indicative GPU cost | 27-day verdict |
|---|---|---|---|---|---|
| D1 continuous schedules | High | Expensive black-box search with weak optimizer differentiation | Very high | 3–20+ h/model per modest search | Reject as main pivot |
| D2 prompt router | High | Learns dataset identity or length shortcuts | High | 1–3 h extraction, CPU search | Conditional go |
| D3 interacting trajectories | Very high | Interaction destroys cached factorization and can amplify shared errors | Extreme | 10–40+ h/model | A* research |

exec
/bin/bash -lc "tail -6 docs/debates/context_brief.md; sed -n '323,341p;512,528p;655,669p' src/pilots/idea_d/dllm_backend.py; sed -n '502,509p' docs/debates/r1_astra63_clean.md" in /home/tuantb/gecco2027
 succeeded in 0ms:

## 4. Candidate Next Directions (Critique All 4 + Propose Your Own #5!)
- **D1 — Continuous / Symbolic Time-Varying $K$-Member Unmasking Schedules:** Replace discrete `M=24/48` presets with evolved continuous parameterized schedules `(mode_mix(t), prior_curve(t), temp_curve(t), remask_gate(t))` jointly across $K$ parallel trajectories — a search space where `k-DPP` and `GDiv` **cannot even be defined**.
- **D2 — Step-0 Prompt-Adaptive MAP-Elites / Symbolic Policy Router (`0` extra NFE):** Evolve a lightweight step-0 policy router using cheap model-internal features (initial entropy/margin profile, prompt length, structural tokens) that selects a *prompt-specific* complementary $K$-team — directly exploiting cross-domain rank orthogonality and `OSE` temperature inversion (`Sudoku t=0.10` vs `CD-3 t=0.50`)!
- **D3 — Mid-Denoising Coupled Multi-Trajectory Interaction:** Co-evolve coupled multi-stream denoising rules (e.g., antithetic early unmasking + mid-step disagreement/consensus gating + selective remasking across the $K$ parallel streams) — turning independent parallel runs into a true interacting evolutionary swarm inside inference.
- **D4 — Scale & Rigor Upgrade (Same Paradigm):** Keep discrete policy teams, add regularized CV-penalized EMO + archive pruning, expand to all **4 dLLM families** (`LLaDA`, `Dream`, `LLaDA2.0-mini`, `SDAR-8B-b32`), harder benchmarks (`GSM8K-300+`, `MATH-500`, `HumanEval/MBPP`, `Countdown-4`), and fresh online multi-seed rollouts.
                        if 0 <= self.mask_token_id < logits.shape[-1]:
                            logits[:, self.mask_token_id] = -float("inf")
                        probs = torch.softmax(logits, dim=-1)
                        score, pred_conf, pred_ids = self._compute_token_scores(probs, score_mode=modes[b])
                        score = score.clone()
                        if bias_tensors[b] is not None:
                            score = score + bias_tensors[b]
                        ot = float(order_temps[b])
                        if ot > 0.0:
                            u = np.clip(rngs[b].random(gen_len), 1e-6, 1.0 - 1e-6)
                            gumbel = -np.log(-np.log(u))
                            score = score + torch.tensor(ot * gumbel, dtype=score.dtype, device=self.device)

                        score = score.masked_fill(~mask_bool[b], -1e9)
                        k_take = min(schedules[b][step_idx], int(mask_bool[b].sum().item()))
                        if k_take <= 0:
                            continue
                        sel = torch.topk(score, k=k_take).indices
                        for idx_t in sel:
        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    if 1 <= s <= s_eff - 2 and remask_frac > 0.0:
                        for b in range(bsz):
                            unm_idx = np.flatnonzero(~mask_bool[b].cpu().numpy())
                            if unm_idx.size == 0:
                                continue
                            max_rm = max(0, (s_eff - s) - int(mask_bool[b].sum().item()))
                            n_rm = min(max(1, int(round(remask_frac * unm_idx.size))), max_rm, int(unm_idx.size))
                            if n_rm <= 0:
                                continue
                            order_rm = np.argsort(conf_arr[b, unm_idx])[:n_rm]
                            for idx_rm in unm_idx[order_rm]:
                                seqs[b, p_len + int(idx_rm)] = self.mask_token_id
                                mask_bool[b, int(idx_rm)] = True
                                conf_arr[b, int(idx_rm)] = 0.0
                        per_b_nfe[b] += 1
                        min_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
                        sorted_idx = torch.argsort(scores[b], descending=True)[:rem]
                        ent_vals = ent[b, sorted_idx].cpu().numpy()
                        cum = 0.0
                        k_eb = 0
                        for ev in ent_vals:
                            if k_eb >= min_take and cum + float(ev) > float(gamma):
                                break
                            cum += float(ev)
                            k_eb += 1
                        k_take = min(rem, max(min_take, k_eb))
                        for idx_t in sorted_idx[:k_take]:
                            idx = int(idx_t.item())
                            seqs[b, p_len + idx] = pred_ids[b, idx]
At the old measured rate, this requires **5.66 GPU hours**.

At six trajectories/s, it requires **10.54 hours**. At five trajectories/s, it requires **12.64 hours**.

Thus the 12-hour plan requires roughly **5.27 sustained trajectories/s**, before setup overhead.

This is a conditional budget. MATH-500 and the two new backbones have unmeasured throughput. The historical 68-minute run cannot establish their cost.


web search: 
web search: https://gecco-2027.sigevo.org/Important-Dates
web search: 
web search: https://gecco-2027.sigevo.org/Important-Dates
web search: 
web search: https://gecco-2027.sigevo.org/Important-Dates
web search: 
web search: 'Gumbel'
web search: 
web search: LLM marginal preserving stratified sampling pass@k coupling sampling without replacement language models diversity exact marginals inference time 2026 ...
web search: 
web search: https://arxiv.org/abs/2609.33038
codex
I found a concrete error in Hydrogen’s Bayes-gap example and a weakness in my own design. The first position sampled can change while the set of committed tokens stays identical. I’ll make that a pilot check and separate the evidence for stratification from the evidence for evolution.
web search: 
web search: site:arxiv.org "marginal" "pass@k" antithetic diversity inference sampling LLM coupling stratified noise 2026 Gumbel sampling order
exec
/bin/bash -lc "sed -n '20,24p' docs/debates/context_brief.md; rg -n \"OSE|rank|lambda\" docs/debates/r1_astra63_clean.md | head -6; ls docs/reviews | head" in /home/tuantb/gecco2027
 succeeded in 0ms:

## 2. Exact Blockers Holding Score at `~6–7/10` (Weak Accept / Borderline)
1. **Evolutionary Irreplaceability Gap:** On a static discrete `M=24/48` preset bank, `MO-EvoTeam` statistically ties non-evolutionary `k-DPP` / `GDiv` on single-point in-model metrics AND loses to matched-budget `random_pareto` and 2-objective `mo_wo_f3` on fair `HV3` in **`3/4` CV splits** (`N_tr=120`, finite-sample selection variance on `|PF|≈19–23`).
2. **Statistical Power & Holm Survival:** At `N=150`/model confirmatory, `OSE-K4` gains are nominal (`p_raw=0.009–0.047`) and fail `m=8` Holm (`p_holm=0.072–0.246`); all 20 Nadeau–Bengio 10-split `t`-tests are non-significant (`p ∈ [0.097, 0.993]`). No separation yet vs `ReMDM-K4` / `EB-Sampler-K4`.
3. **Cached Single-Seed Rollouts:** Teams are evaluated on the cached extraction seed rather than fresh online multi-seed rollouts.
61:| OSE | The implementation adds Gumbel noise directly to confidence scores. Published OSE perturbs negative ordinal ranks. | Implement rank-based OSE and retune its own temperature scale. Rename existing results to score-noise sampling. |
65:The [OSE algorithm, Eq. 1](https://arxiv.org/html/2612.30508v1) explicitly uses
68:s_i=-\operatorname{rank}_i+\lambda G_i.
83:Until corrected, withdraw claims of matching these published algorithms. The OSE temperature inversion and compute-multiplier claims also require re-evaluation.
123:Cross-domain rank inversion alone provides no answer.
180:Let a frozen rank-based OSE sampler generate
META_REVIEW_AND_ACTION_PLAN.md
ROUND2_META_REVIEW.md
review_R1_neon.md
review_R2_astra63.md
review_R3_hydrogen_fallback.md
round2_R1_neon.md
round2_R2_astra63.md
round2_R3_hydrogen.md

exec
/bin/bash -lc "sed -n '26,32p' docs/debates/context_brief.md; rg -n 'B200|hours' docs/debates/r1_hydrogen.md | cut -c -150 | tail -5" in /home/tuantb/gecco2027
 succeeded in 0ms:
5. **Backbone Breadth:** Only 2 dLLM families evaluated so far.

## 3. Available Assets & Hard Deadlines
- **Dedicated Compute:** `1× NVIDIA B200 (178.35 GiB HBM3e, cc=10.0, native BF16/FP16)`. Measured throughput: **`45,600` unquantized FP16 rollouts completed in `68 minutes`** (`6× MPS` workers, `bs=32`, `nan=0`). Running `~200k–400k` rollouts takes only `~5–10 hours`!
- **4 Distinct dLLM Families Already Downloaded Locally on B200:**
  1. `LLaDA-8B-Instruct` (from-scratch masked diffusion)
  2. `Dream-v0-Instruct-7B` (AR-initialized masked diffusion)
19:| Direction | Core Pros | Fatal Risks & Overfitting Danger | Can `k-DPP`/`GDiv`/`Rand-PF` Match It? | Est. B200 Cost & 27-Day Feasibility |
72:### 4. Concrete Experimental Blueprint on 1× B200 (~8–11 hrs GPU)
103:#### B200 Rollout & Time Budget (Grounded in `45,600 rollouts / 68 min` Measured Baseline)
111:- **Grand Total (4 models): `~284,000–303,000` rollouts $\approx$ `10–12 hours` on 1× B200** (or **~7.5–9 hours** if `CMA-ES` uses 12k dev 

codex
The lean hybrid has a clear test. Freeze 16 schedules, let the router change only how they’re grouped, and compare it with independent draws from the same mixture. That preserves a precise guarantee and gives k-DPP, GDiv, and exhaustive selection access to the same schedules. I’ll include the cost and the conditions that would kill the paper’s evolutionary claim.
codex
# Round 2 — Astra 6.3: Cross-Examination & Convergence

## Executive verdict

**Hydrogen correctly identifies the architectural bottleneck. Its proposed solution substantially overstates both evolutionary necessity and statistical feasibility. My original proposal has cleaner mathematics but a potentially fatal effect-size problem.**

My revised recommendation is a tightly constrained hybrid:

> **EvoStrata — Contextual Evolution of Marginal-Preserving Diffusion Schedule Portfolios.**

Adopt Hydrogen’s time-varying schedules and contextual routing. Retain my balanced stratification, exact distributional guarantees, and matched-budget optimizer tournament. Eliminate online schedule evolution, unsupported diversity objectives, and premature four-backbone expansion.

Give this architecture **five days to earn the remaining 22**.

---

# 1. Direct attack on Hydrogen’s EvoSched-Router

## Attack 1 — Its supposed evolutionary irreplaceability is an illusion

Hydrogen claims that continuous schedules defeat k-DPP/GDiv and that contextual tree-set optimization makes evolution indispensable.

Its own algorithm contradicts this.

Phase 1 produces 72 cached schedules. Phase 2 selects four-element subsets from precisely that finite archive.

\[
\binom{72}{4}=1,028,790.
\]

My Round-1 exhaustive experiment evaluated all 194,580 four-member teams in approximately 5.6 CPU seconds per backbone. Linear extrapolation suggests roughly 30 seconds for Hydrogen’s archive at the original sample size, before accounting for additional prompts and implementation overhead.

That is an entirely credible exhaustive comparator.

**The deeper problem is that Hydrogen has conflated the size of the joint genotype space with the computational difficulty of optimizing it.**

For a fixed routing tree and additive deployment utility, each leaf can be optimized independently:

\[
\max_{S_1,\ldots,S_L}
\sum_{\ell=1}^{L}U_\ell(S_\ell)
=
\sum_{\ell=1}^{L}\max_{S_\ell}U_\ell(S_\ell).
\]

The advertised \(10^{18}\) combinations therefore provide no compelling complexity argument. Greedy tree construction with exhaustive leaf optimization, alternating optimization, and discrete local search are devastatingly relevant competitors.

Furthermore:

- k-DPP and GDiv can consume the same continuous schedule archive.
- Sobol-72 can challenge whether breeding 24 schedules contributes anything.
- Supervised contextual greedy selection can optimize complementary outcomes directly.
- **CMA-ES is itself an evolutionary algorithm.** Counting it as evidence against non-evolutionary alternatives is a category error.

Hydrogen must establish separate incremental benefits from schedule discovery, contextual routing, and evolutionary optimization. Its proposed experiment entangles all three.

## Attack 2 — The generalization argument and Bayes-gap theorem are unsound

Hydrogen’s proposed Theorem 2 contains a concrete mathematical error.

Knowing that policies 1 and 3 have marginal accuracies \(p\) and \(p-\epsilon\), with zero identical wrong-answer collisions, does not establish

\[
\operatorname{Pass@2}=1-\epsilon(1-p).
\]

Two policies can fail on precisely the same prompts while producing different incorrect answers.

Take \(p=0.5,\epsilon=0.1\). Let policy 3 solve a subset of policy 1’s successful prompts. Whenever both fail, assign distinct wrong answers.

Then \(W_{13}=0\), yet

\[
\operatorname{Pass@2}=0.5,
\]

while Hydrogen predicts \(0.95\).

The construction is repairable by specifying complementary correctness events. Even repaired, it demonstrates marginal-ranking suboptimality. Any competent complementarity-aware optimizer could exploit that gap.

The generalization argument is equally problematic. Even granting a fixed archive and four fixed leaves, the ordinary finite-class Hoeffding bound at \(N=240,\delta=0.05\) gives approximately

\[
\sqrt{\frac{4\log\binom{72}{4}+\log40}{480}}
\approx0.351.
\]

A **35-percentage-point bound** cannot justify confidence in a two-point improvement.

The actual system additionally learns split thresholds and generates schedules adaptively using development outcomes. Treating the resulting archive as fixed invalidates the claimed justification unless discovery is independently separated or included in the complexity analysis.

Worse, my exploratory exhaustive experiment already supplies a warning:

| Dream selection | Development Vote | Previously inspected holdout Vote |
|---|---:|---:|
| Global exact | 59.3% | 56.7% |
| Domain-specific exact | **70.7%** | **52.7%** |

Specialization bought 11.4 points on development and lost four points on the holdout.

Hydrogen proposes substantially more adaptive specialization with approximately 60 examples per domain. A minimum leaf size of 30 provides little protection.

## Attack 3 — Its GPU and statistical budget assumes away the hardest work

The historical B200 throughput of 40,235 trajectories/hour is genuine. It was measured on the existing checkpoints, generation lengths, batching configuration, and inference backend.

Hydrogen extrapolates 25,000/hour across longer mathematics and code generation, two additional architectures, continuous scoring, and corrected contemporary samplers.

That remains unmeasured.

Its own approximately 303,360-rollout upper estimate implies:

| Sustained throughput | GPU time |
|---:|---:|
| 25,000/hour | 12.1 h |
| 12,000/hour | 25.3 h |
| 8,000/hour | 37.9 h |

These estimates exclude important nested discovery reruns, baseline tuning, failures, and integration overhead. Thirty-eight GPU hours are manageable within 27 days. Discovering that the experimental design needs reconstruction after confirmation is considerably worse.

The statistical assumptions are more dangerous.

Hydrogen powers the study around a seven-point advantage over an incorrectly implemented OSE baseline. Our existing separation from k-DPP is approximately zero to one point.

At \(q=0.18\), eight comparisons, familywise \(\alpha=.01\), and 80% power, detecting two points requires approximately **7,450 independent prompts**. Its additional claim of 90% power for 5.5 points at familywise \(\alpha=.05\) requires approximately 960 prompts under the same approximation.

Three seeds do not triple the independent sample size.

**Hydrogen is budgeting to defeat yesterday’s weakest comparator while claiming victory over tomorrow’s strongest.**

---

# 2. Honest concessions and self-audit

## Concession 1 — Hydrogen has a better source of behavioral heterogeneity

My original construction stratifies two random variables governing the first selected positions at two decoding steps.

That might be scientifically elegant and empirically useless.

When multiple positions are committed simultaneously, changing the first sampled position can leave the entire committed set unchanged. At low rank-noise temperatures, several uniform intervals may also map to the same position.

Even when the commit set changes, the final answer may remain identical.

Hydrogen’s schedules intervene throughout decoding. They have a substantially more plausible mechanism for changing reasoning trajectories.

**I concede the representation advantage to Hydrogen.**

## Concession 2 — My theorem could guarantee an improvement too small to measure

Let \(p_j=\bar p+d_j\), with \(\sum_jd_j=0\). For small deviations, the stratification gain is approximately

\[
\Delta_{\text{Pass}}
\approx
\frac12(1-\bar p)^{K-2}\sum_jd_j^2.
\]

For \(K=4,\bar p=.5\), and a stratum accuracy standard deviation of five percentage points, the approximate gain is only **0.125 percentage points**.

That is practically invisible under our budget.

Moreover, marginal preservation prevents improving expected individual accuracy. Hydrogen can deliberately discard weak schedules and improve the marginal sampler itself.

My construction imposes a real opportunity cost.

## Concession 3 — My novelty and evolutionary claims also need discipline

[Learning Stratified Policies](https://arxiv.org/abs/2611.23154) already studies populations optimized for inference-time coverage. [DAST](https://arxiv.org/abs/2609.33038) already demonstrates diversity improvements while preserving output marginals.

AM–GM alone will not carry an A* paper.

My original 16-cell partition space also contains only 2,627,625 balanced partitions. That makes exhaustive and specialized combinatorial optimization credible threats.

Finally, Hydrogen is right that contextual routing deserves an actual experiment. Cross-domain inversion motivates it, although within-domain prediction remains unproven.

**My Round-1 weakness was prioritizing mathematical cleanliness before demonstrating enough conditional heterogeneity to matter.**

---

# 3. Head-to-head verdict

Scores represent prospective scientific potential under successful execution. They are subjective assessments, not predicted reviewer scores.

| Criterion | EvoSched-Router | Original Stratified Sampling | **Lean hybrid** |
|---|---:|---:|---:|
| A* novelty | 7.5 | 8.5 | **9.0** |
| Theoretical rigor | 5.0 | **9.0** | **9.0** |
| Evolutionary irreplaceability | 6.0 | 5.5 | **7.0** |
| Expected sampler competitiveness | **8.0** | 5.5 | 7.5 |
| B200 feasibility | 6.0 | **9.0** | 8.5 |
| 27-day execution safety | 5.0 | 7.5 | **8.0** |

### Expected wins against specific baselines

| Opponent | EvoSched-Router | Original stratification | Hybrid |
|---|---|---|---|
| k-DPP/GDiv | Plausible, routing-dependent | Uncertain | Plausible |
| Faithful OSE-Tuned | Plausible | Guaranteed weak Pass dominance only for identical base | Plausible |
| ReMDM | Unknown | Unknown | Unknown |
| EB-Sampler | Unknown | Unknown | Unknown |
| Random-Pareto | Serious threat | Serious threat | Serious threat |
| Exact/local optimization | Serious threat | Serious threat | Serious threat |

The hybrid wins my recommendation because it supplies experimentally separable scientific claims. It does **not** guarantee the largest raw accuracy improvement.

---

# 4. Converged #1 winning plan — EvoStrata

## 4.1 Exact unified specification

### A. Freeze 16 time-varying schedules

Replace Hydrogen’s adaptive nine-dimensional discovery stage with a preregistered \(4\times4\) schedule bank.

**Four position-ranking rules**

1. Confidence.
2. Top-two margin.
3. Negative entropy.
4. Negative entropy transitioning linearly to margin, using normalized scores.

**Four rank-noise schedules**

1. Constant \(\lambda=.5\).
2. Constant \(\lambda=4\).
3. Linear cooling \(4\rightarrow .5\).
4. Linear heating \(.5\rightarrow4\).

Use the rank-based sampling mechanism

\[
s_i(t)=-\operatorname{rank}_t(i)+\lambda(t)G_i.
\]

Maintain the native commitment budget and identical token-selection semantics across schedules.

This retains Hydrogen’s temporal heterogeneity while eliminating adaptive GPU discovery and its associated leakage.

### B. Evolve balanced contextual partitions

For each prompt, a depth-at-most-two tree selects a partition of the 16 schedules into four groups of four.

Use four step-zero features:

- Mean entropy.
- Entropy standard deviation.
- Mean top-two margin.
- Left–right entropy imbalance.

Use training-fold decile thresholds and minimum leaf support of 48 prompts. Exclude prompt length, digit fractions, and punctuation features from the primary router.

Independently sample one schedule uniformly from each group, execute its trajectory, and randomly permute output assignments.

The reference marginal is explicitly

\[
P_{\mathrm{mix}}(Y\mid x)=
\frac1{16}\sum_{m=1}^{16}P_m(Y\mid x).
\]

Every indexed output preserves this mixture exactly, conditional on the prompt. The original coverage inequality and collision identity survive unchanged.

**Critical limitation:** The guarantee applies against four independent draws from this mixture. It provides no dominance guarantee against individually tuned OSE, k-DPP, GDiv, ReMDM, or EB.

### C. Optimize actual deployment outcomes

Use three objectives:

\[
\max\left(
\widehat{\mathrm{Pass@4}},
\widehat{\mathrm{Vote@4}},
-\#\mathrm{splits}
\right).
\]

Use NSGA-II with population 64, 64 generations, balanced swaps, partition crossover, split mutation, and pruning. Run ten independent optimization seeds.

Select the highest inner-validation Pass solution among candidates within one percentage point of the strongest inner-validation Vote, breaking ties by simplicity.

**Cut** SQD, SoftPass optimization, SmoothVote optimization, adaptive schedule breeding, step-2 prefix branching, MBPP, MaskCross as a headline contribution, and four-model confirmation.

Retain the previous negative results as motivation or appendix evidence.

### D. Make evolutionary value falsifiable

Run identical development banks through:

- Random balanced partitions and simple row/column stratification.
- Exhaustive static balanced partition selection.
- Greedy CART with partition optimization.
- Multi-start pair-swap local search.
- Matched-budget Random-Pareto.
- Logistic contextual selection.
- k-DPP, GDiv, and exhaustive unrestricted four-schedule selection.

Compare at 256, 1,024 and 4,096 objective evaluations, reporting runtime and independent held-out utility. Report exhaustive optimization separately as an unrestricted reference.

If evolution loses, say so.

---

## 4.2 Exact experimental budget

**Primary checkpoints:** LLaDA-8B-Instruct and Dream-v0-Instruct-7B.

Use 240 development prompts per checkpoint, equally divided across GSM8K, Countdown-4, and disjoint MATH training items.

Lock 1,600 independent confirmation prompts comprising 600 GSM8K, 500 Countdown-4, and 500 MATH-500. Assign each prompt to one checkpoint using stratified randomization. Exclude previously inspected items.

| GPU allocation | Trajectories |
|---|---:|
| Development, \(2\times240\times16\times4\) | 30,720 |
| Sampler tuning, \(480\times10\times4\) | 19,200 |
| Confirmation, \(1600\times10\times3\times4\) | 192,000 |
| Integration and correctness checks | 4,096 |
| **Total** | **246,016** |

Projected runtime is 9.84 hours at 25,000/hour or 20.5 hours at 12,000/hour.

The ten confirmation methods are EvoStrata, identical i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, k-DPP, GDiv, exhaustive unrestricted team, OSE-Tuned, ReMDM, and EB-Sampler.

First repair the repository’s [score-noise implementation](src/pilots/idea_d/dllm_backend.py#L326-L339), [inactive remasking](src/pilots/idea_d/dllm_backend.py#L515-L522), and [entropy-budget implementation](src/pilots/idea_d/dllm_backend.py#L656-L666). Follow the published [OSE](https://arxiv.org/html/2612.30508v1), [ReMDM](https://arxiv.org/abs/2503.00307), and [EB-Sampler](https://arxiv.org/html/2505.24857v1) definitions. Label any fixed-budget modifications explicitly.

Primary endpoint is pooled Pass@4. Use four Holm-corrected comparisons against the i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, and OSE-Tuned. Set familywise \(\alpha=.05\). Vote, remaining comparisons, and individual checkpoints are secondary.

Average three fresh decoding replicates within prompt. Use stratified paired prompt-level inference.

---

## 4.3 Exact 27-day schedule and kill criteria

| Period | Deliverables | Hard decision |
|---|---|---|
| **Week 1 — Dec 30–Jan 5** | Baseline repairs, schedule bank, development extraction, nested evaluation, optimizer tournament | Kill unsupported components before confirmation |
| **Week 2 — Jan 6–12** | Freeze configurations, run fresh confirmation, audit latency and stochastic reproducibility | No test-driven redesign |
| **Week 3 — Jan 13–19** | Statistical analysis, theorem proofs, figures, manuscript, adversarial review | Submit abstract **Jan 18** |
| **Week 4 — Jan 20–25** | Reproduction audit, claim calibration, supplementary material, final PDF | Submit full paper **Jan 25** |

These dates follow the [official GECCO 2027 schedule](https://gecco-2027.sigevo.org/Important-Dates).

### First five days — ruthless abort thresholds

| Date | Go criterion | Failure action |
|---|---|---|
| **Dec 30** | Reference parity, zero NaNs, demonstrable remasking, acceptable stochastic checks, projected GPU time ≤24 h | Repair or suspend affected comparisons |
| **Dec 31** | Both models have usable task accuracy, ≤10% truncation, and measurable schedule heterogeneity | Adjust generation budget before freezing |
| **Jan 1** | Nested out-of-fold Pass gain ≥3 pp over i.i.d. mixture, positive on both checkpoints, Vote degradation ≤1 pp | Kill stratification headline |
| **Jan 2** | Contextual partition beats strongest fixed partition by ≥2 pp and retains advantage under within-domain analysis | Remove router if failed |
| **Jan 3** | EA beats strongest matched-budget non-EA optimizer by ≥2 pp or reaches equivalent utility ≥2× faster, reproducible in ≥8/10 optimization seeds; simulated confirmation power ≥80% for intended primary claims | Remove evolutionary superiority claim if failed |

These are screening thresholds, not statistical proof. Power simulation must use measured prompt-level variance after replicate averaging.

**Final publication gate:** Require independently confirmed improvement over the identical mixture and a meaningful optimizer contribution for the full EvoStrata headline. If only the mechanism survives, reposition around sampling. If neither survives, submit the rigorous D4 optimizer-generalization study only if its independent findings warrant a full paper.

No post-confirmation architecture fishing.

---

## 4.4 What stays for ICML / NeurIPS / ICLR

Reserve the broader contribution for a genuinely different research question:

> How far can dependent sampling improve inference-time scaling while preserving a strong pretrained sampler’s marginal distribution?

That follow-up should include continuous noise-space stratification, learned conditional partitions, multiple sampler families, all four checkpoints, \(K\in\{2,4,8,16\}\), executable-code evaluation, and comparisons against antithetic sampling, randomized quasi-Monte Carlo, and learned stratified policies.

Introduce mid-denoising interaction only where its marginal guarantees can be established or its distributional changes explicitly characterized.

---

# Final judgment

**Hydrogen wins on behavioral representation. Astra wins on theoretical control and experimental identifiability. The hybrid is the strongest combined research bet.**

The paper’s decisive question is whether evolution discovers generalizable dependence structures that inexpensive competing optimizers cannot recover at comparable cost.

If the answer is yes, we have a credible GECCO contribution with an A* follow-up.

If the answer is no, another million rollouts and a more elaborate genotype will not rescue the evolutionary claim.
tokens used
39,706
# Round 2 — Astra 6.3: Cross-Examination & Convergence

## Executive verdict

**Hydrogen correctly identifies the architectural bottleneck. Its proposed solution substantially overstates both evolutionary necessity and statistical feasibility. My original proposal has cleaner mathematics but a potentially fatal effect-size problem.**

My revised recommendation is a tightly constrained hybrid:

> **EvoStrata — Contextual Evolution of Marginal-Preserving Diffusion Schedule Portfolios.**

Adopt Hydrogen’s time-varying schedules and contextual routing. Retain my balanced stratification, exact distributional guarantees, and matched-budget optimizer tournament. Eliminate online schedule evolution, unsupported diversity objectives, and premature four-backbone expansion.

Give this architecture **five days to earn the remaining 22**.

---

# 1. Direct attack on Hydrogen’s EvoSched-Router

## Attack 1 — Its supposed evolutionary irreplaceability is an illusion

Hydrogen claims that continuous schedules defeat k-DPP/GDiv and that contextual tree-set optimization makes evolution indispensable.

Its own algorithm contradicts this.

Phase 1 produces 72 cached schedules. Phase 2 selects four-element subsets from precisely that finite archive.

\[
\binom{72}{4}=1,028,790.
\]

My Round-1 exhaustive experiment evaluated all 194,580 four-member teams in approximately 5.6 CPU seconds per backbone. Linear extrapolation suggests roughly 30 seconds for Hydrogen’s archive at the original sample size, before accounting for additional prompts and implementation overhead.

That is an entirely credible exhaustive comparator.

**The deeper problem is that Hydrogen has conflated the size of the joint genotype space with the computational difficulty of optimizing it.**

For a fixed routing tree and additive deployment utility, each leaf can be optimized independently:

\[
\max_{S_1,\ldots,S_L}
\sum_{\ell=1}^{L}U_\ell(S_\ell)
=
\sum_{\ell=1}^{L}\max_{S_\ell}U_\ell(S_\ell).
\]

The advertised \(10^{18}\) combinations therefore provide no compelling complexity argument. Greedy tree construction with exhaustive leaf optimization, alternating optimization, and discrete local search are devastatingly relevant competitors.

Furthermore:

- k-DPP and GDiv can consume the same continuous schedule archive.
- Sobol-72 can challenge whether breeding 24 schedules contributes anything.
- Supervised contextual greedy selection can optimize complementary outcomes directly.
- **CMA-ES is itself an evolutionary algorithm.** Counting it as evidence against non-evolutionary alternatives is a category error.

Hydrogen must establish separate incremental benefits from schedule discovery, contextual routing, and evolutionary optimization. Its proposed experiment entangles all three.

## Attack 2 — The generalization argument and Bayes-gap theorem are unsound

Hydrogen’s proposed Theorem 2 contains a concrete mathematical error.

Knowing that policies 1 and 3 have marginal accuracies \(p\) and \(p-\epsilon\), with zero identical wrong-answer collisions, does not establish

\[
\operatorname{Pass@2}=1-\epsilon(1-p).
\]

Two policies can fail on precisely the same prompts while producing different incorrect answers.

Take \(p=0.5,\epsilon=0.1\). Let policy 3 solve a subset of policy 1’s successful prompts. Whenever both fail, assign distinct wrong answers.

Then \(W_{13}=0\), yet

\[
\operatorname{Pass@2}=0.5,
\]

while Hydrogen predicts \(0.95\).

The construction is repairable by specifying complementary correctness events. Even repaired, it demonstrates marginal-ranking suboptimality. Any competent complementarity-aware optimizer could exploit that gap.

The generalization argument is equally problematic. Even granting a fixed archive and four fixed leaves, the ordinary finite-class Hoeffding bound at \(N=240,\delta=0.05\) gives approximately

\[
\sqrt{\frac{4\log\binom{72}{4}+\log40}{480}}
\approx0.351.
\]

A **35-percentage-point bound** cannot justify confidence in a two-point improvement.

The actual system additionally learns split thresholds and generates schedules adaptively using development outcomes. Treating the resulting archive as fixed invalidates the claimed justification unless discovery is independently separated or included in the complexity analysis.

Worse, my exploratory exhaustive experiment already supplies a warning:

| Dream selection | Development Vote | Previously inspected holdout Vote |
|---|---:|---:|
| Global exact | 59.3% | 56.7% |
| Domain-specific exact | **70.7%** | **52.7%** |

Specialization bought 11.4 points on development and lost four points on the holdout.

Hydrogen proposes substantially more adaptive specialization with approximately 60 examples per domain. A minimum leaf size of 30 provides little protection.

## Attack 3 — Its GPU and statistical budget assumes away the hardest work

The historical B200 throughput of 40,235 trajectories/hour is genuine. It was measured on the existing checkpoints, generation lengths, batching configuration, and inference backend.

Hydrogen extrapolates 25,000/hour across longer mathematics and code generation, two additional architectures, continuous scoring, and corrected contemporary samplers.

That remains unmeasured.

Its own approximately 303,360-rollout upper estimate implies:

| Sustained throughput | GPU time |
|---:|---:|
| 25,000/hour | 12.1 h |
| 12,000/hour | 25.3 h |
| 8,000/hour | 37.9 h |

These estimates exclude important nested discovery reruns, baseline tuning, failures, and integration overhead. Thirty-eight GPU hours are manageable within 27 days. Discovering that the experimental design needs reconstruction after confirmation is considerably worse.

The statistical assumptions are more dangerous.

Hydrogen powers the study around a seven-point advantage over an incorrectly implemented OSE baseline. Our existing separation from k-DPP is approximately zero to one point.

At \(q=0.18\), eight comparisons, familywise \(\alpha=.01\), and 80% power, detecting two points requires approximately **7,450 independent prompts**. Its additional claim of 90% power for 5.5 points at familywise \(\alpha=.05\) requires approximately 960 prompts under the same approximation.

Three seeds do not triple the independent sample size.

**Hydrogen is budgeting to defeat yesterday’s weakest comparator while claiming victory over tomorrow’s strongest.**

---

# 2. Honest concessions and self-audit

## Concession 1 — Hydrogen has a better source of behavioral heterogeneity

My original construction stratifies two random variables governing the first selected positions at two decoding steps.

That might be scientifically elegant and empirically useless.

When multiple positions are committed simultaneously, changing the first sampled position can leave the entire committed set unchanged. At low rank-noise temperatures, several uniform intervals may also map to the same position.

Even when the commit set changes, the final answer may remain identical.

Hydrogen’s schedules intervene throughout decoding. They have a substantially more plausible mechanism for changing reasoning trajectories.

**I concede the representation advantage to Hydrogen.**

## Concession 2 — My theorem could guarantee an improvement too small to measure

Let \(p_j=\bar p+d_j\), with \(\sum_jd_j=0\). For small deviations, the stratification gain is approximately

\[
\Delta_{\text{Pass}}
\approx
\frac12(1-\bar p)^{K-2}\sum_jd_j^2.
\]

For \(K=4,\bar p=.5\), and a stratum accuracy standard deviation of five percentage points, the approximate gain is only **0.125 percentage points**.

That is practically invisible under our budget.

Moreover, marginal preservation prevents improving expected individual accuracy. Hydrogen can deliberately discard weak schedules and improve the marginal sampler itself.

My construction imposes a real opportunity cost.

## Concession 3 — My novelty and evolutionary claims also need discipline

[Learning Stratified Policies](https://arxiv.org/abs/2611.23154) already studies populations optimized for inference-time coverage. [DAST](https://arxiv.org/abs/2609.33038) already demonstrates diversity improvements while preserving output marginals.

AM–GM alone will not carry an A* paper.

My original 16-cell partition space also contains only 2,627,625 balanced partitions. That makes exhaustive and specialized combinatorial optimization credible threats.

Finally, Hydrogen is right that contextual routing deserves an actual experiment. Cross-domain inversion motivates it, although within-domain prediction remains unproven.

**My Round-1 weakness was prioritizing mathematical cleanliness before demonstrating enough conditional heterogeneity to matter.**

---

# 3. Head-to-head verdict

Scores represent prospective scientific potential under successful execution. They are subjective assessments, not predicted reviewer scores.

| Criterion | EvoSched-Router | Original Stratified Sampling | **Lean hybrid** |
|---|---:|---:|---:|
| A* novelty | 7.5 | 8.5 | **9.0** |
| Theoretical rigor | 5.0 | **9.0** | **9.0** |
| Evolutionary irreplaceability | 6.0 | 5.5 | **7.0** |
| Expected sampler competitiveness | **8.0** | 5.5 | 7.5 |
| B200 feasibility | 6.0 | **9.0** | 8.5 |
| 27-day execution safety | 5.0 | 7.5 | **8.0** |

### Expected wins against specific baselines

| Opponent | EvoSched-Router | Original stratification | Hybrid |
|---|---|---|---|
| k-DPP/GDiv | Plausible, routing-dependent | Uncertain | Plausible |
| Faithful OSE-Tuned | Plausible | Guaranteed weak Pass dominance only for identical base | Plausible |
| ReMDM | Unknown | Unknown | Unknown |
| EB-Sampler | Unknown | Unknown | Unknown |
| Random-Pareto | Serious threat | Serious threat | Serious threat |
| Exact/local optimization | Serious threat | Serious threat | Serious threat |

The hybrid wins my recommendation because it supplies experimentally separable scientific claims. It does **not** guarantee the largest raw accuracy improvement.

---

# 4. Converged #1 winning plan — EvoStrata

## 4.1 Exact unified specification

### A. Freeze 16 time-varying schedules

Replace Hydrogen’s adaptive nine-dimensional discovery stage with a preregistered \(4\times4\) schedule bank.

**Four position-ranking rules**

1. Confidence.
2. Top-two margin.
3. Negative entropy.
4. Negative entropy transitioning linearly to margin, using normalized scores.

**Four rank-noise schedules**

1. Constant \(\lambda=.5\).
2. Constant \(\lambda=4\).
3. Linear cooling \(4\rightarrow .5\).
4. Linear heating \(.5\rightarrow4\).

Use the rank-based sampling mechanism

\[
s_i(t)=-\operatorname{rank}_t(i)+\lambda(t)G_i.
\]

Maintain the native commitment budget and identical token-selection semantics across schedules.

This retains Hydrogen’s temporal heterogeneity while eliminating adaptive GPU discovery and its associated leakage.

### B. Evolve balanced contextual partitions

For each prompt, a depth-at-most-two tree selects a partition of the 16 schedules into four groups of four.

Use four step-zero features:

- Mean entropy.
- Entropy standard deviation.
- Mean top-two margin.
- Left–right entropy imbalance.

Use training-fold decile thresholds and minimum leaf support of 48 prompts. Exclude prompt length, digit fractions, and punctuation features from the primary router.

Independently sample one schedule uniformly from each group, execute its trajectory, and randomly permute output assignments.

The reference marginal is explicitly

\[
P_{\mathrm{mix}}(Y\mid x)=
\frac1{16}\sum_{m=1}^{16}P_m(Y\mid x).
\]

Every indexed output preserves this mixture exactly, conditional on the prompt. The original coverage inequality and collision identity survive unchanged.

**Critical limitation:** The guarantee applies against four independent draws from this mixture. It provides no dominance guarantee against individually tuned OSE, k-DPP, GDiv, ReMDM, or EB.

### C. Optimize actual deployment outcomes

Use three objectives:

\[
\max\left(
\widehat{\mathrm{Pass@4}},
\widehat{\mathrm{Vote@4}},
-\#\mathrm{splits}
\right).
\]

Use NSGA-II with population 64, 64 generations, balanced swaps, partition crossover, split mutation, and pruning. Run ten independent optimization seeds.

Select the highest inner-validation Pass solution among candidates within one percentage point of the strongest inner-validation Vote, breaking ties by simplicity.

**Cut** SQD, SoftPass optimization, SmoothVote optimization, adaptive schedule breeding, step-2 prefix branching, MBPP, MaskCross as a headline contribution, and four-model confirmation.

Retain the previous negative results as motivation or appendix evidence.

### D. Make evolutionary value falsifiable

Run identical development banks through:

- Random balanced partitions and simple row/column stratification.
- Exhaustive static balanced partition selection.
- Greedy CART with partition optimization.
- Multi-start pair-swap local search.
- Matched-budget Random-Pareto.
- Logistic contextual selection.
- k-DPP, GDiv, and exhaustive unrestricted four-schedule selection.

Compare at 256, 1,024 and 4,096 objective evaluations, reporting runtime and independent held-out utility. Report exhaustive optimization separately as an unrestricted reference.

If evolution loses, say so.

---

## 4.2 Exact experimental budget

**Primary checkpoints:** LLaDA-8B-Instruct and Dream-v0-Instruct-7B.

Use 240 development prompts per checkpoint, equally divided across GSM8K, Countdown-4, and disjoint MATH training items.

Lock 1,600 independent confirmation prompts comprising 600 GSM8K, 500 Countdown-4, and 500 MATH-500. Assign each prompt to one checkpoint using stratified randomization. Exclude previously inspected items.

| GPU allocation | Trajectories |
|---|---:|
| Development, \(2\times240\times16\times4\) | 30,720 |
| Sampler tuning, \(480\times10\times4\) | 19,200 |
| Confirmation, \(1600\times10\times3\times4\) | 192,000 |
| Integration and correctness checks | 4,096 |
| **Total** | **246,016** |

Projected runtime is 9.84 hours at 25,000/hour or 20.5 hours at 12,000/hour.

The ten confirmation methods are EvoStrata, identical i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, k-DPP, GDiv, exhaustive unrestricted team, OSE-Tuned, ReMDM, and EB-Sampler.

First repair the repository’s [score-noise implementation](src/pilots/idea_d/dllm_backend.py#L326-L339), [inactive remasking](src/pilots/idea_d/dllm_backend.py#L515-L522), and [entropy-budget implementation](src/pilots/idea_d/dllm_backend.py#L656-L666). Follow the published [OSE](https://arxiv.org/html/2612.30508v1), [ReMDM](https://arxiv.org/abs/2503.00307), and [EB-Sampler](https://arxiv.org/html/2505.24857v1) definitions. Label any fixed-budget modifications explicitly.

Primary endpoint is pooled Pass@4. Use four Holm-corrected comparisons against the i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, and OSE-Tuned. Set familywise \(\alpha=.05\). Vote, remaining comparisons, and individual checkpoints are secondary.

Average three fresh decoding replicates within prompt. Use stratified paired prompt-level inference.

---

## 4.3 Exact 27-day schedule and kill criteria

| Period | Deliverables | Hard decision |
|---|---|---|
| **Week 1 — Dec 30–Jan 5** | Baseline repairs, schedule bank, development extraction, nested evaluation, optimizer tournament | Kill unsupported components before confirmation |
| **Week 2 — Jan 6–12** | Freeze configurations, run fresh confirmation, audit latency and stochastic reproducibility | No test-driven redesign |
| **Week 3 — Jan 13–19** | Statistical analysis, theorem proofs, figures, manuscript, adversarial review | Submit abstract **Jan 18** |
| **Week 4 — Jan 20–25** | Reproduction audit, claim calibration, supplementary material, final PDF | Submit full paper **Jan 25** |

These dates follow the [official GECCO 2027 schedule](https://gecco-2027.sigevo.org/Important-Dates).

### First five days — ruthless abort thresholds

| Date | Go criterion | Failure action |
|---|---|---|
| **Dec 30** | Reference parity, zero NaNs, demonstrable remasking, acceptable stochastic checks, projected GPU time ≤24 h | Repair or suspend affected comparisons |
| **Dec 31** | Both models have usable task accuracy, ≤10% truncation, and measurable schedule heterogeneity | Adjust generation budget before freezing |
| **Jan 1** | Nested out-of-fold Pass gain ≥3 pp over i.i.d. mixture, positive on both checkpoints, Vote degradation ≤1 pp | Kill stratification headline |
| **Jan 2** | Contextual partition beats strongest fixed partition by ≥2 pp and retains advantage under within-domain analysis | Remove router if failed |
| **Jan 3** | EA beats strongest matched-budget non-EA optimizer by ≥2 pp or reaches equivalent utility ≥2× faster, reproducible in ≥8/10 optimization seeds; simulated confirmation power ≥80% for intended primary claims | Remove evolutionary superiority claim if failed |

These are screening thresholds, not statistical proof. Power simulation must use measured prompt-level variance after replicate averaging.

**Final publication gate:** Require independently confirmed improvement over the identical mixture and a meaningful optimizer contribution for the full EvoStrata headline. If only the mechanism survives, reposition around sampling. If neither survives, submit the rigorous D4 optimizer-generalization study only if its independent findings warrant a full paper.

No post-confirmation architecture fishing.

---

## 4.4 What stays for ICML / NeurIPS / ICLR

Reserve the broader contribution for a genuinely different research question:

> How far can dependent sampling improve inference-time scaling while preserving a strong pretrained sampler’s marginal distribution?

That follow-up should include continuous noise-space stratification, learned conditional partitions, multiple sampler families, all four checkpoints, \(K\in\{2,4,8,16\}\), executable-code evaluation, and comparisons against antithetic sampling, randomized quasi-Monte Carlo, and learned stratified policies.

Introduce mid-denoising interaction only where its marginal guarantees can be established or its distributional changes explicitly characterized.

---

# Final judgment

**Hydrogen wins on behavioral representation. Astra wins on theoretical control and experimental identifiability. The hybrid is the strongest combined research bet.**

The paper’s decisive question is whether evolution discovers generalizable dependence structures that inexpensive competing optimizers cannot recover at comparable cost.

If the answer is yes, we have a credible GECCO contribution with an A* follow-up.

If the answer is no, another million rollouts and a more elaborate genotype will not rescue the evolutionary claim.
