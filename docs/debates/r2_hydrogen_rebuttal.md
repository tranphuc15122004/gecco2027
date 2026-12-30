## 1. Direct Attack on `Marginal-Preserving Stratified Order Sampling`

Astra 6.3’s empirical audit is lethal, but its proposed D5 architecture—**Marginal-Preserving Stratified Order Sampling** ([r1_astra63_clean.md](file:///home/tuantb/gecco2027/docs/debates/r1_astra63_clean.md))—is built on three fatal structural flaws that make it unsuitable as a standalone primary bet.

### Weakness 1: Perturbing Two Uniforms Has Near-Zero Mechanistic Leverage and Zero Vote@K Guarantee
Astra’s Theorem (§3.3) is mathematically sound—AM–GM proves $1 - \prod_{j=1}^K (1-p_j) \ge 1 - (1-\bar{p})^K$—but its practical effect scales strictly with the **inter-stratum variance $\mathrm{Var}_j(p_j)$**. Look at how the 16 cells are actually constructed (§3.1):
$$c = 4\lfloor 4u_1\rfloor + \lfloor 4u_2\rfloor$$
where $u_1$ perturbs **only the first selected token position at step $t=0$**, and $u_2$ perturbs **only the first selected token position at step $t = T/4$**, while *"every remaining random variable [is drawn] independently."* Across a 64- to 256-token reasoning trace over 20–64 denoising steps, two single-position uniform quartiles inside a frozen rank-based OSE sampler (`s_i = -rank_i + \lambda G_i`) are a microscopic perturbation. Astra itself admits: *"The most dangerous scientific outcome is that the 16 cells have nearly identical conditional accuracy."* That isn’t an edge case—it is the expected outcome.

Worse, Astra explicitly concedes: **"There is no universal Vote@K guarantee. Stratification can reduce repeated correct answers as well."** Yet Astra’s own GECCO blueprint sets **verifier-free Vote@4** as the primary endpoint! Stratifying away from the high-probability mode-concentrated region can easily *degrade* Vote@4 relative to pure i.i.d. OSE while producing Pass@4 gains well below the 4.32 pp minimum detectable effect at $N=1{,}600$.

### Weakness 2: Catastrophic Genotype Overfitting & Combinatorial Bloat on 2-Draw Development Data
Astra’s exhaustive scan exposed finite-sample overfitting at $\binom{48}{4} = 194{,}580$ teams on $N_{\text{dev}}=150$. Yet Astra’s D5 genotype (§3.1, §3.4) explodes the hypothesis space to **$L \le 4$ leaves $\times\ 2{,}627{,}625$ unordered balanced partitions per leaf** ($\approx 4.76 \times 10^{25}$ leaf labelings before tree splits!)—and proposes searching it with **64 pop $\times$ 80 gens on only 192 dev prompts/model with 2 draws per cell**.

With $\sim 48$ prompts per leaf and 2 draws per cell, the empirical cell accuracy $\hat{p}_c$ in a leaf has standard error $\approx 5.1\text{ pp}$ (and pairwise collision rates $\hat{q}_c(a)$ are noisier still). Grouping 16 noisy cells into 4 unordered 4-cell strata per leaf lets NSGA-II hallucinate spurious complementarities out of pure Monte Carlo noise—a far worse overfitting trap than `M=48`. Even if real cell variance exists, a simple **exact greedy/k-DPP matching over the 16 empirical cell vectors** (or continuous Latin Hypercube / antithetic rank noise) can match a 4-leaf tree without 80 generations of evolution. Astra admits in §3.5 that non-EA competitors can still win across all five comparator rows.

### Weakness 3: Split-Brain 27-Day Execution & Wasted B200 Budget on Already-Dead `M=48`
Astra’s §5 splits the strategy incoherently: defer D5 to a future ICML/NeurIPS/ICLR paper, and run **D4 + gated D2 on the old static `M=48` bank** for GECCO (Jan 25). Look at what that costs:
1. **73,728 rollouts (32% of Astra’s GPU budget)** go to re-extracting the *exact same static 48-policy grid* that Astra just proved yields 75% team overlap between `MO-EvoTeam` and `k-DPP` and loses on Vote to 5.6-second CPU enumeration!
2. If Days 3–4 fail their aggressive screening gates (`D2 ≥ +3 pp` over exact static, `EA ≥ +2 pp` over non-EA router)—and Astra’s own Dream domain-routing test *dropped* holdout Vote from `85/150` to `79/150`—Astra’s Jan 25 fallback is a "calibrated D4 study" showing Random-Pareto/exact enumeration ties or beats evolution. That is a solid workshop/negative-result paper, not an 8.5+/10 GECCO main-track winner.
3. Astra’s `N=1,600` pooled design (`400/model`) only detects **8.64 pp** per model, making individual model claims unpowered, while budgeting `MATH-500` at `256 tokens / 64 steps` risks dropping aggregate throughput well below `5.27 traj/s` on 1× B200.

---

## 2. Honest Concessions & Self-Audit of `EvoSched-Router`

Astra 6.3 landed four devastating hits that directly force structural revisions to my `EvoSched-Router` ([r1_hydrogen.md](file:///home/tuantb/gecco2027/docs/debates/r1_hydrogen.md)):

1. **The Three Baseline Bugs Are Real and Invalidate Current Headline Claims:**
   Direct inspection of [dllm_backend.py](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py) confirms every defect Astra found:
   - **OSE ([L331–339](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py#L331-L339)):** Computes `score = score + ot * gumbel` directly on raw confidence/margin/neg-entropy scores rather than negative ordinal ranks (`-rank_i + \lambda G_i`). Our `OSE-K4`, `OSE-Tuned`, and temperature-inversion results do not match published OSE.
   - **ReMDM ([L515–522](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py#L515-L522), [L548–550](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py#L548-L550)):** Enforces `max_rm = max(0, (s_eff - s) - rem)` while committing `ceil(rem / (s_eff - s))` tokens per step. Because `gen_len >= s_eff` initially, `rem >= s_eff - s` holds on every step—**zero tokens were ever remasked**.
   - **EB-Sampler ([L656–666](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py#L656-L666)):** Sums raw entropy with a forced `min_take` floor instead of subtracting maximum entropy as in the published criterion.
   All three must be repaired on Day 1 before running any new experiment.

2. **Exhaustive CPU Search & Static `M=48` Collapse Expose a Gap in `EvoSched-Router` Phase 2:**
   Astra’s 5.6-second exhaustive scan (`194,580` teams) and the reported 75% team overlap (`[7,8,27,38]` vs `[7,8,27,39]` on LLaDA; `[1,7,8,45]` vs `[1,7,8,46]` on Dream in [r1_astra63_clean.md](file:///home/tuantb/gecco2027/docs/debates/r1_astra63_clean.md)) bury discrete `M=48` forever. More importantly, they expose a hole in my own `EvoSched-Router`: if Phase 1 freezes a 72-schedule offline archive and Phase 2 merely evolves a depth-2 tree over `M=72`, **a strong conditional non-EA baseline (e.g., supervised Logistic/GBDT router or contextual `k-DPP` over the same 72-schedule bank)** could match NSGA-II on the leaf assignments unless continuous search + joint partition-portfolio co-evolution genuinely beats matched-information non-EA routers.

3. **My R1 Power Math & B200 Rollout Ledger Were Over-Optimistic:**
   My `N_conf = 600`/model calculation relied on a `+7.0 pp` gain over broken `OSE-K4`. Against *repaired* `OSE-Tuned`, `ReMDM`, and contextual `k-DPP`, realistic gains are **3.5–5.5 pp**, where $N=600$ per model is underpowered under `m=8` Holm. Pooling $N=1{,}600$ prompts across 4 models (`m=4` primary Holm family, MDE $\approx 4.3\text{ pp}$ at $q=0.20$) is statistically cleaner and more honest. Likewise, my `~284k–303k` rollout ledger (including `MBPP` + `MATH-500` at $L=256$) would exceed 12 hours if `L=256` runs at `15k/hr`; cutting `MBPP` for GECCO and capping total rollouts at `~180k` guarantees completion inside 10–12 hours.

4. **Shortcut Features & Block-Diffusion Step-0 Semantics:**
   Astra rightly flagged that `prompt_len_log`, `digit_token_frac`, and `code_punct_frac` in my $\mathbf{z}(x)$ risk building a **disguised domain classifier**. Routing features must be tested against `Domain-ID-Only` and `Within-Domain Feature Permutation` controls. Furthermore, for block-diffusion models (`LLaDA2.0-mini`, `SDAR-8B-b32`), step-0 features only observe the first active block, so contextual routing must be validated separately on block vs. full-attention backbones.

---

## 3. Head-to-Head Verdict

| Criterion | `EvoSched-Router` (Pure R1) | `Marginal-Preserving Strat.` (Pure R1) | **Converged Hybrid (`EvoSched-Strat`)** |
|---|---|---|---|
| **(a) A* Novelty** | High: continuous time-varying unmasking schedules + 0-NFE contextual portfolio co-evolution. | High conceptually, but restricted to 2 single-step uniforms ($u_1,u_2$) over a frozen OSE sampler. | **Highest:** continuous phase-shifting score/position schedules + stratified multi-step Gumbel quantiles + uncertainty-only contextual tree. |
| **(b) Theoretical Rigor** | Strong (Thm. 2 Bayes gap + depth-$d$ gen bound), but relies on empirical heuristic for diversity. | Clean exact marginal preservation & AM–GM Pass@K dominance, but no Vote@K guarantee. | **Best of both:** Thm. 2 Bayes/gen bounds + exact variance-reduction guarantee for stratified order-noise draws (Zero collision on RNG). |
| **(c) Evolutionary Irreplaceability** | Strongest: non-EA `k-DPP`/`GDiv` cannot generate $\theta\in\Theta$ or co-optimize splits + non-submodular Vote; needs strict non-EA router controls. | Weak: 16 cells can be optimized by greedy/matching/bandits; Astra concedes every comparator can win. | **Defensible & testable:** continuous schedule breeding ($\Theta \subset \mathbb{R}^9$) + joint split/set co-evolution pitted against `Exact-Static`, `CMA-ES`, `Logistic`, `Stratified-OSE`. |
| **(d) Expected Win vs Baselines** | High vs `OSE-Tuned`/`ReMDM`/`EB` via `neg_ent`$\to$`margin` + `center`$\to$`ltr` cooling; medium vs `Cluster-k-DPP`. | Low–Medium on Vote@4 (2-step uniform jitter rarely moves Vote); modest Pass@4 lift only if cells diverge. | **Strongest:** captures `3.04×–5.85×` score-rule leverage *and* eliminates intra-team RNG collisions, with repaired baselines. |
| **(e) B200 Runtime Feasibility** | Tight/Risky (`284k–303k` rollouts w/ `MBPP` risks $>12\text{ h}$). | Misallocated (`73k` wasted on dead `M=48`; `MATH 256/64` risks $>12\text{ h}$). | **High (`~175k–185k` rollouts):** drops `MBPP` and static `M=48`; `MATH` at `256/32`; safely fits **9–11 hours** on 1× B200. |
| **(f) 27-Day GECCO Risk** | Medium (needs 4-model parity + Day 2 pilot). | High (split-brain GECCO plan relies on old `M=48` + D2 surviving Day 3–4 gates). | **Lowest:** single unified pipeline, zero wasted re-extraction, strict Day 1–3 abort/fallback gates. |

**Verdict:** Adopt the **Converged Hybrid (`EvoSched-Strat`)** for GECCO 2027, using Astra’s statistical/baseline rigor and `EvoSched-Router`’s continuous contextual architecture—while reserving full-horizon marginal stratification and mid-denoising coupled interaction (D3) for the follow-up ICML/NeurIPS/ICLR paper.

---

## 4. Converged #1 Winning Plan (Single Unified Specification)

### A. What Stays vs. What Gets Cut
- **STAYS:**
  1. **Continuous Schedule Space $\theta \in \Theta \subset \mathbb{R}^9$:** Time-varying score mix (`conf`, `margin`, `neg_ent`), time-varying positional bias (`sequence-norm` on `LLaDA-8B` / `Dream-7B`; `active-block-norm` on `LLaDA2.0-mini` / `SDAR-8B-b32`), and linear Gumbel annealing $\tau_\theta(\tilde{t})$.
  2. **Stratified Order-Noise Layer (`Strat-Gumbel`):** Instead of independent Gumbel draws across the $K=4$ streams, draw trajectory-level Gumbel uniforms using **Latin Hypercube / stratified quartile shifts** across the $K=4$ members (and include pure `Stratified-OSE` as a standalone non-EA baseline to isolate schedule vs. stratification gains).
  3. **Uncertainty-Only Depth-$\le 2$ Tree Router ($L \le 4$, $n_{\min} \ge 30$):** Step-0 features restricted strictly to model uncertainty geometry (`mean_entropy`, `entropy_std`, `mean_margin`, `tied_frac`, `early_late_ent_diff`, `eos_frac`, plus `log_prompt_len` audited against `Domain-ID-Only` and `Permuted-Features` controls). Inner 3-fold OOF CV selection + bootstrap variance penalty ($\hat{f}_m - 0.5\hat{\sigma}_{\text{CV},m}$).
  4. **Repaired & Honest Baselines:** Rank-based `OSE-Tuned`, true-remasking `ReMDM-K4`, published `EB-Sampler-K4`, `Stratified-OSE`, `Exact-Static-Archive` (exhaustive $\binom{48}{4}$ on Phase-1 continuous bank), `Cluster-k-DPP`, `Logistic/GBDT-Router`, `CMA-ES-Cont`, and `Random-Pareto`.
  5. **Pooled Confirmatory Protocol (`N = 1,600` unique prompts, `400/model`):** `GSM8K` (`600`, `128/32`), `MATH-500` (`500`, `256/32`), `Countdown-4` (`500`, `64/20`); `192` disjoint dev prompts/model (`64/domain`); **3 fresh online replicates** per prompt with deterministic `(split, model, prompt_id, replicate, traj)` RNG namespaces; prompt-clustered paired inference with **m=4 primary Holm family** (`Exact-Static`, `Best-Non-EA-Router` [`Cluster-k-DPP`/`Logistic`], `OSE-Tuned`, `ReMDM-K4`) on Vote@4 and Pass@4.
- **CUTS:**
  - **Cut** `4×4 Sudoku` and `Countdown-3` from confirmatory headlines (keep Section 2 diagnostic bridge only).
  - **Cut** `MBPP` / `HumanEval` from GECCO (eliminates execution-sandbox complexity and $L=256$ budget blowup).
  - **Cut** re-running the dead static `M=48` discrete grid on new models.
  - **Cut** `digit_token_frac` / `code_punct_frac` router shortcuts and `SQD` from optimization.
  - **Cut** D3 (mid-denoising cross-stream interaction) from GECCO 2027.

### B. Exact 1× B200 Budget (`~179,000` rollouts $\approx 9\text{–}11\text{ hours}$)
- **Day 1 Sanity & Parity:** `~4,000` rollouts.
- **Phase-1 Continuous Discovery (`4 models × 192 dev × 48 schedules` [32 Sobol + 16 Gen-1 targeted]):** `36,864` rollouts.
- **Repaired Sampler Tuning (`OSE` $\times 4$, `ReMDM` $\times 3$, `EB` $\times 3$, `Stratified-OSE` $\times 2$ on `4 models × 192 dev`):** `9,216` rollouts.
- **Matched-Budget `CMA-ES-Cont` Search (`4 models × 32 evals × 4 × 48 dev`):** `24,576` rollouts.
- **Locked Online Confirmatory (`5` primary systems $\times\ 1,600 \times 3\text{ replicates} \times 4$):** `96,000` rollouts (`EvoSched-Strat`, `Exact-Static-Archive`, `Best-Non-EA-Router`, `OSE-Tuned`, `ReMDM-K4`).
- **Secondary Audit (`192` stratified prompts $\times 3 \times 4 \times 4$ systems: `EB-Sampler-K4`, `Stratified-OSE`, `Domain-Only`, `Permuted-Features`):** `9,216` rollouts.
- **Total:** **`179,872` rollouts** ($\approx 9.5\text{ h}$ at `19k/hr`; $\le 12\text{ h}$ down to `15k/hr`).

### C. Week 1–4 Schedule to Jan 25
- **Week 1 (Dec 30 – Jan 5) — Repair, Gates & Dev Extraction:**
  - *Dec 30 (Day 1):* Fix `OSE` (rank-based), `ReMDM` (real remasking), `EB-Sampler` (published Eq. 2) in [dllm_backend.py](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py); verify `bs=16/32` parity and throughput across all 4 models.
  - *Dec 31 (Day 2):* Run `Dream-7B` `N_dev=192` pilot (Phase-1 continuous schedules + `Stratified-OSE` + CPU CV tournament).
  - *Jan 1–3 (Days 3–5):* Complete remaining 3 models’ Phase-1 extraction, sampler tuning, `CMA-ES-Cont`, CPU router CV + non-EA tournament; freeze confirmatory configs and RNG specs.
- **Week 2 (Jan 6 – Jan 12) — Locked Confirmation & Theory:**
  - *Jan 6–9:* Run `96k` primary + `9.2k` secondary online confirmation on B200.
  - *Jan 10–12:* Run prompt-clustered statistical audit (Holm $m=4$, CIs, discordance, realized remask/NFE/latency) and finalize Theorem 2 + stratified order variance proofs.
- **Week 3 (Jan 13 – Jan 19) — Writing & Abstract:**
  - *Jan 13–17:* Rewrite `paper/main.tex` around continuous schedule discovery + contextual portfolio evolution + corrected baselines; generate all vector figures/tables.
  - *Jan 18:* **Submit GECCO 2027 Abstract.**
  - *Jan 19:* Internal Round-3 adversarial audit.
- **Week 4 (Jan 20 – Jan 25) — Reproducibility & Submission:**
  - *Jan 20–23:* Clean-room artifact verification, zero-overlap/leakage audit, camera-ready layout & page-limit checks.
  - *Jan 24–25:* Final proofread and **Submit GECCO 2027 Full Paper (Jan 25)**.

### D. Strict Go/No-Go Abort Thresholds
1. **Day 1 Gate (Dec 30):** Repaired `OSE`/`ReMDM`/`EB` pass deterministic parity and realized remask $> 0$; all 4 adapters achieve `nan=0` and projected `180k` runtime $\le 12\text{ h}$. *Abort/Pivot:* If `SDAR` or `LLaDA2.0` drops below `10k/hr` or breaks batch parity, reduce `MATH-500` to `T=24` or drop the broken 4th checkpoint cleanly to 3 validated backbones.
2. **Day 2 Gate (Dec 31 — `Dream-7B` Pilot):** (a) Phase-1 continuous schedules beat best `M=48` preset by $\ge +2.0\text{ pp}$ on dev; (b) `EvoSched-Strat` beats `Exact-Static-Archive`, `Domain-Only`, and `Random-Pareto` on 5-fold OOF CV Vote@4/HV3. *Abort/Pivot:* If continuous schedules beat static presets **but** step-0 routing fails to beat `Domain-Only`/`Permuted-Features`, **kill the tree router on Jan 1** and ship **Continuous Multi-Objective Schedule Team Evolution (`EvoSched-Static`, $K=4$ and $K=8$)**—still a continuous space where `k-DPP`/`GDiv` cannot generate candidates, saving 100% of routing complexity!
3. **Day 4 Gate (Jan 2 — Tournament):** Evolved portfolio beats best non-EA comparator (`Exact-Static`, `Logistic`, `Cluster-k-DPP`) by $\ge +1.5\text{ pp}$ OOF CV or achieves equal utility at $\ge 2\times$ fewer evaluations across 10 seeds. *Abort/Pivot:* If `CMA-ES-Cont` or `Exact-Static` ties everywhere, pivot framing explicitly to **generalization-regime characterization** (when continuous/contextual evolution beats vs. matches non-EA selection) before locking confirmatory runs.
4. **Day 9 Gate (Jan 9 — Confirmatory Freeze):** No post-hoc prompt filtering or config changes after confirmation starts.

### E. What Holds Cleanly for ICML / NeurIPS / ICLR
By locking GECCO 2027 to **decoupled $0$-communication continuous schedule portfolios + stratified trajectory noise on 3 math/search tasks**, we preserve **100% clean separation** for an A* ML follow-up paper combining: (1) **Full-Horizon Marginal-Preserving Order Stratification** (stratifying across multi-step Plackett–Luce block trajectories rather than 2 scalar uniforms, with exact variance/collision theory), (2) **D3 Mid-Denoising Coupled Swarm Inference** (inter-trajectory disagreement gating, selective remasking, and particle resampling under matched KV-cache/wall-clock Pareto curves), and (3) **Heavy Reasoning & Executable Code** (`MATH-500`, `AIME/AMC`, `MBPP`, `LiveCodeBench`, scaling $K \in \{2,4,8,16\}$).
