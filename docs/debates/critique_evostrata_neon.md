# Independent A* Area Chair Audit — `EvoStrata` Proposal

*Audit grounded strictly in [evostrata_critique_brief.md](file:///home/tuantb/gecco2027/docs/debates/evostrata_critique_brief.md) and [A_STAR_CLEAR_ACCEPT_ROADMAP.md](file:///home/tuantb/gecco2027/docs/A_STAR_CLEAR_ACCEPT_ROADMAP.md) (20 verified 2025–2026 arXiv preprints retrieved `2026-12-29`).*

---

## Q1. Collision & Novelty Triage

`EvoStrata v1` was designed inside an echo chamber that missed a brutal late-2026 wave of masked diffusion LLM (MDLM/dLLM) inference papers. Component-by-component triage shows that almost every headline claim is already scooped, terminally crowded, or fatally named:

| `EvoStrata v1` Component | Collision Status | Colliding Verified Papers | AC Verdict |
|---|---|---|---|
| **Training-free heterogeneous schedule ensembling + majority vote** | **Directly Scooped** | `HEX` (`arXiv:2510.05040`, ICLR 2026); `Reveal Policies` (`arXiv:2612.37904`, Dec 2026) | `HEX` already established training-free heterogeneous schedule ensembling + voting on dLLMs (`GSM8K` `24.72% → 88.10%`, `MATH` `16.40% → 40.00%`). `arXiv:2612.37904` already formalized 4-path reveal-policy ensembles on LLaDA and Dream with exact voting theory (`r = 0.94–0.96`). |
| **`4 × 4` Plackett–Luce rank-noise schedule bank** | **Incremental / Derivative** | `OSE` (`arXiv:2612.30508`, Dec 2026); `TPP/EGI` (`arXiv:2609.34509`) | The rank-perturbation primitive $s_i(t) = -\operatorname{rank}_t(i) + \lambda(t)G_i$ is lifted directly from `OSE` (`arXiv:2612.30508`, Eq. 1), adding only linear $\lambda(t)$ heating/cooling and a 4-way heuristic score swap. |
| **Contextual routing via early surface uncertainty features** | **Scooped & Undermined** | `From Coupling to Adaptation` (`arXiv:2612.14222`, Dec 2026); `LOCKR` (`arXiv:2609.27220`, Sep 2026) | `arXiv:2612.14222` already documented cross-model/task scheduler instability (`6 schedulers × 3 MDLMs × 4 tasks × 3 budgets`) and per-input early-step proxy routing (`69–85%` oracle recovery, `58–64%` compute savings). `LOCKR` already showed surface signals (`confidence`, `entropy`, `margin`) fail to detect lock-in. |
| **Name (`EvoStrata`) & "Stratified Policies" framing** | **Fatally Collided** | `Learning Stratified Policies` (`arXiv:2611.23154`, Nov 2026); `S^3` (`arXiv:2604.06260`); `Evolutionary Decoding` (`arXiv:2608.00605`) | `arXiv:2611.23154` literally coined **"stratified policies"** for allocating a $k$-sample budget across $k$ complementary policies (1 draw each) for `pass@k`. `S^3` owns "Stratified Scaling Search" in dLLMs; `arXiv:2608.00605` owns "Evolutionary Decoding" in dLLMs. Submitting `EvoStrata` invites immediate desk-level confusion and novelty complaints. |
| **Exact marginal preservation via balanced `4 × 4` schedule strata** | **Conceptually Borrowed & Misapplied** | `DAST` (`arXiv:2609.33038`); `QuasiMoTTo` (`arXiv:2607.01179`) | Exact marginal-preserving dependent sampling is already established in AR token space (`DAST`, `QuasiMoTTo`). Porting it to a uniform 16-schedule discrete table is elementary stratified sampling, and—as shown in Q2—mathematically harmful here. |
| **Balanced-swap NSGA-II over a depth-$\le 2$ partition tree** | **Unoccupied (for a bad reason)** | None directly | Unoccupied only because the search space is small and leaf-decoupled, making NSGA-II an unmotivated wrapper over a tiny combinatorial problem. |

**Surviving Novelty Estimate: ~15–20%.**  
All that remains strictly unscooped is the *narrow intersection* of (a) context-conditioned negative correlation across discrete schedule strata and (b) multi-objective (`Pass@4`, `Vote@4`, `-splits`) tree search. That sliver is nowhere near an A* Clear Accept at either GECCO or ICML/NeurIPS/ICLR.

---

## Q2. Internal Scientific & Algorithmic Flaws

### 1. The Uniform Marginal-Preservation Trap (Self-Sabotaging Math)
Preserving an exact marginal is only scientifically valuable when the target marginal is **high-quality**—as in `DAST` (`arXiv:2609.33038`) and `QuasiMoTTo` (`arXiv:2607.01179`), which preserve the pretrained LLM's own distribution $P_\theta(Y|x)$.

`EvoStrata` instead enforces exact conditional marginal preservation with respect to the **unweighted uniform average** of all 16 hand-crafted schedules:
$$P_{\mathrm{mix}}(Y \mid x) = \frac{1}{16}\sum_{m=1}^{16} P_m(Y \mid x).$$
This is a textbook mathematical trap:
- **Forced allocation to bad schedules:** A balanced `4 × 4` partition guarantees every schedule in the bank—including destructive regimes like constant high noise ($\lambda = 4.0$) or linear heating ($0.5 \to 4.0$) on fragile multi-step arithmetic—receives exact marginal probability $1/16$ per draw ($1/4$ of total rollout budget across the 4 strata).
- **Strawman `Pass@4` dominance:** Weak `Pass@4` dominance holds *only against i.i.d. draws from that same diluted uniform mixture $P_{\mathrm{mix}}$*. It offers **zero** guarantee against a concentrated or optimally weighted 4-schedule mixture (as in `HEX`, `arXiv:2510.05040`, or the Bellman/voting optimum in `arXiv:2612.37904`) that assigns $0$ weight to poor schedules!
- **`Vote@4` degradation:** Majority vote without an oracle verifier requires consensus among high-accuracy trajectories. Forcing weak, noisy schedules into every 4-sample ensemble directly lowers single-draw accuracy $p_m(x)$ and injects correlated or random wrong votes, eroding `Vote@4` precisely where real deployment matters. Treating `Pass@4` vs. i.i.d. $P_{\mathrm{mix}}$ as the primary Holm endpoint while demoting `Vote@4` to secondary looks like moving the goalposts to protect a fragile theorem.

### 2. Step-0 Surface Features Are Defenseless After `LOCKR` (`arXiv:2609.27220`) and `arXiv:2612.14222`
At denoising step `0` in an MDLM, the entire response span is `[MASK]`. The four proposed features (`mean_entropy`, `entropy_std`, `mean_margin`, `left_right_entropy_imbalance`) are static, single-pass, pre-generation surface statistics:
- **Directly contradicted by `LOCKR` (`arXiv:2609.27220`):** `LOCKR` explicitly evaluated surface signals (`confidence`, `entropy`, `margin`, `answer stability`) across denoising steps and proved they are **insufficient** to distinguish correct convergence from *stable-but-wrong lock-in*, whereas hidden-state trajectories yield `+2.21` to `+5.37 pp` (`22–41%` repair rate). If multi-step surface stats fail to diagnose lock-in, step-0-only surface stats are even weaker.
- **Inferior to early-step trajectory proxies (`arXiv:2612.14222` & `arXiv:2611.10486`):** `From Coupling to Adaptation` (`arXiv:2612.14222`) waits for *several denoising steps* to separate prediction error from selection error; `Frequency-Aware Remasking` (`arXiv:2611.10486`) tracks *cross-step token prediction flip frequency*. Both exploit dynamic denoising information that step-0 snapshots throw away.
- **High overfitting risk on `N = 240` dev items:** The roadmap itself reports that domain-specific selection on Dream gained `+11.4 pp` on dev yet **lost `-4.0 pp` on holdout (`56.7% → 52.7%`)**. Splitting `240` dev items (`80` per domain) into `L ≤ 4` leaves (`n_min ≥ 48`) using 4 coarse step-0 statistics is overwhelmingly likely to act as a noisy proxy for domain/length rather than genuine within-domain difficulty.

### 3. The `arXiv:2612.37904` Bombshell (Heterogeneous-Temperature SC Ties Reveal-Policy Mixing)
`Reveal Policies in Diffusion Language Models` (`arXiv:2612.37904`, Dec 22, 2026) dropped a devastating empirical result directly on `EvoStrata`'s primary benchmark and backbones:
- On held-out `GSM8K` with 4 paths, mixing reveal policies beats standard SC by only **`+2.0 pp` on `LLaDA-1.5` and TIES SC on `Dream-7B`**.
- **Worse:** Standard self-consistency that simply gives each of the 4 paths its **own tuned token temperature** **TIES** the 4-path reveal-policy mixture on **BOTH `LLaDA-1.5` and `Dream-7B`**!

This demolishes `EvoStrata v1`'s experimental design in two ways:
1. **Missing lethal baseline:** `EvoStrata`'s comparator list does not even include per-path heterogeneous-temperature SC (nor `HEX` `arXiv:2510.05040`, `TPP/EGI` `arXiv:2609.34509`, or `R^2D` `arXiv:2610.30744`). Any result claiming reveal-order ensembles win on `GSM8K` without beating hetero-temp SC is dead on arrival.
2. **Invalidated hypothesis on independent path mixing:** When paths are decoded *independently*, mixing static/time-varying reveal policies provides barely more diversity than varying token temperature on standard math benchmarks (`GSM8K`). To beat hetero-temp SC decisively, a method must either (a) **couple trajectories mathematically** so they cannot collapse onto identical early lock-in states, or (b) **intervene mid-trajectory** via cross-trajectory disagreement/remasking—and prove it on tasks where unmasking order is structurally decisive (constraint satisfaction, planning, hard math/code), not just `GSM8K`.

### 4. Failure of Evolutionary Irreplaceability (GECCO's Kiss of Death)
In [A_STAR_CLEAR_ACCEPT_ROADMAP.md](file:///home/tuantb/gecco2027/docs/A_STAR_CLEAR_ACCEPT_ROADMAP.md), the audit rightly killed static `M=48` because `C(48,4) = 194,580` scanned in `5.6 CPU seconds` and `MO-EvoTeam` picked `3/4` identical policies to `k-DPP`. Yet **`EvoStrata v1` repeats the exact same structural sin one layer up**:
- **Tiny, decoupled search space:** A depth-$\le 2$ axis-aligned tree over 4 scalar features with $n_{\min} \ge 48$ on `240` dev points has at most **3 split thresholds**. Once those 3 thresholds are chosen, the `≤ 4` leaves **decouple completely**.
- **Trivial leaf optimization:** Each leaf is a balanced `4 × 4` partition of 16 schedules ($\frac{16!}{(4!)^4 \cdot 4!} = 2,627,625$ partitions—explicitly noted as `2.6M` in the roadmap). Exact enumeration or multi-start pair-swap local search solves a single leaf in milliseconds to seconds on CPU.
- **No evolutionary dynamics required:** Crossover between two balanced-partition trees with different split variables/thresholds is destructive, and NSGA-II (`pop=64, gen=64 = 4,096` evals) offers no principled algorithmic advantage over Greedy CART (or exhaustive depth-2 split search) + exact/local-search leaf optimization. Even the roadmap's Jan 3 gate anticipates having to "drop evolutionary-superiority claim honestly"—which strips away the sole reason to publish at **GECCO**.

---

## Q3. Honest Clear-Accept Scores (`1–10`) for `EvoStrata v1`

*(Scale: `1–3` Strong Reject, `4` Reject, `5` Weak Reject, `6` Borderline/Weak Accept, `7` Accept, `8+` Clear Accept/Oral.)*

| Criterion | **GECCO 2027 (EML/EMO)** *(27 days: Jan 18/25)* | **ICML / NeurIPS / ICLR / COLM** |
|---|---:|---:|
| **Novelty** | `4.0 / 10` | `3.0 / 10` |
| **Excitement / Impact** | `4.0 / 10` | `3.0 / 10` |
| **Soundness** | `5.5 / 10` | `4.5 / 10` |
| **Venue Fit** | `4.5 / 10` | `3.5 / 10` |
| **Overall Score** | **`4.0 / 10`** | **`3.0 / 10`** |
| **AC Verdict** | **REJECT** | **STRONG REJECT** |

### Top 3 Kill-Shots an A* Area Chair Would Write
1. **Kill-Shot 1 — Scooped Framing, Invalidated Features, and Missing Late-2026 Baselines:** *"Training-free schedule ensembling (`HEX`, `arXiv:2510.05040`), 4-path reveal-policy mixtures (`arXiv:2612.37904`), early-step proxy scheduler routing (`arXiv:2612.14222`), and 'stratified policies' (`arXiv:2611.23154`) all predate this submission. Worse, the authors rely on step-0 surface entropy/margin features that `LOCKR` (`arXiv:2609.27220`) showed fail to detect lock-in, and omit `HEX` and per-path heterogeneous-temperature SC—the exact baseline `arXiv:2612.37904` showed ties 4-path reveal-policy mixing on LLaDA and Dream."*
2. **Kill-Shot 2 — The Uniform-Mixture Marginal Fallacy:** *"Preserving the exact marginal of an unweighted uniform average over 16 arbitrary schedules forces the sampler to waste rollouts on weak schedules. Demonstrating weak `Pass@4` dominance over i.i.d. draws from that artificially diluted uniform mixture is a strawman that penalizes `Vote@4` relative to concentrated mixtures."*
3. **Kill-Shot 3 — Evolutionary Wrapper Over a Decoupled Toy Space:** *"At GECCO, NSGA-II over a depth-$\le 2$ tree with 4 features and 16 schedules is not compelling EC science—the tree has at most 3 splits and completely decoupled leaves solvable by CART + pair-swap local search. At ICML/NeurIPS/ICLR, using NSGA-II here looks ad-hoc. Combined with the severe execution risk of fixing three broken baselines (`OSE`, `ReMDM`, `EB-Sampler`) and running ~246k rollouts in 20 days to the GECCO abstract deadline, this paper is not ready."*

---

## Q4. True Scoop-Proof Unoccupied Niche

Look across all 20 verified papers in [evostrata_critique_brief.md](file:///home/tuantb/gecco2027/docs/debates/evostrata_critique_brief.md). Every single dLLM test-time method falls into one of three disconnected buckets, leaving **one massive, mathematically clean, dLLM-native blind spot completely unoccupied**:

1. **Independent trajectory scaling & schedule mixing** (`HEX` `arXiv:2510.05040`, `Reveal Policies` `arXiv:2612.37904`, `OSE` `arXiv:2612.30508`, `TPP/EGI` `arXiv:2609.34509`, `R^2D` `arXiv:2610.30744`, `From Coupling to Adaptation` `arXiv:2612.14222`, `Frequency-Aware Remasking` `arXiv:2611.10486`, `Learning Stratified Policies` `arXiv:2611.23154`): Every trajectory samples its reveal order **independently** of the other $K-1$ trajectories in the batch. Consequently, parallel draws suffer early-step order collisions and correlated lock-in—which is *precisely* why independent 4-path reveal mixing ties hetero-temp SC in `arXiv:2612.37904`.
2. **Exact marginal-preserving parallel coupling exists ONLY in AR token space** (`DAST` `arXiv:2609.33038`, `QuasiMoTTo` `arXiv:2607.01179`): Nobody has lifted randomized Quasi-Monte Carlo (QMC) / antithetic negative coupling from AR token sampling to the **discrete unmasking-order & remasking-mask space of dLLMs** while preserving the exact marginal of a **strong** single-trajectory dLLM sampler (zero quality dilution!).
3. **Mid-trajectory multi-path methods require verifiers or lack dLLM-native structural recombination:** `S^3` (`arXiv:2604.06260`) and `PG-DLM` (`arXiv:2507.08390`) rely on external verifiers/rewards (and `S^3` admits failing to beat Best-of-K at matched compute); `LOCKR` (`arXiv:2609.27220`) needs white-box hidden-state probes on a single trajectory; `Evolutionary Decoding` (`arXiv:2608.00605`) does heuristic step-wise selection + block mutation without cross-trajectory coupling theory.

### The Wide-Open Unoccupied Niche
> **Jointly Coupled Parallel Denoising in Discrete Order–Mask Space:**  
> *(A) Exact marginal-preserving negative coupling (randomized-QMC / stratified inverse-CDF Gumbel coupling) directly over the Plackett–Luce unmasking-order variables of a **strong** base dLLM sampler (`OSE` / `EGI`), paired with (B) verifier-free, dLLM-native **cross-trajectory disagreement remasking** that uses the parallel batch's own token-consensus divergence to selectively remask locked-in spans—an operation physically impossible in left-to-right AR models.*

Why is this unforgettable?
- It **solves `arXiv:2612.37904`'s ceiling directly**: independent reveal policies tie hetero-temp SC; *negatively coupled* reveal orders mathematically eliminate duplicate early unmasking skeletons at **zero extra NFE and zero marginal degradation**.
- It **solves `LOCKR`'s (`arXiv:2609.27220`) bottleneck without hidden-state probes or training**: single-trajectory surface entropy cannot see stable-but-wrong lock-in, *but inter-trajectory disagreement across $K$ anti-correlated partial states exposes inconsistent commitments directly in token space*, enabling targeted selective remasking (`ReMDM` / `R^2D`-style) only where trajectories diverge.
- It **generalizes `QuasiMoTTo` (`arXiv:2607.01179`) / `DAST` (`arXiv:2609.33038`) to non-autoregressive diffusion order space**, where coupling operates on **which positions reveal first** rather than only **which token is sampled**.

---

## Q5. Concrete Refined Final Proposal: **`CoReveal`** (*Pivot Venue to ICML / NeurIPS / ICLR / COLM*)

### 1. Venue Decision: **NO-GO for GECCO 2027 (27 Days); PIVOT to ICML / NeurIPS / ICLR / COLM**
Be ruthless about reality:
- **Do NOT force an EA onto this problem.** In 27 days (20 days to abstract), with 3 broken baselines (`OSE`, `ReMDM`, `EB-Sampler`) in [dllm_backend.py](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py) and 5+ late-2026 Tier-A/B competitors unimplemented, attempting to salvage a GECCO 2027 submission yields either a rushed reject or dishonest "EA-washing."
- **When *would* EA/QD be genuinely indispensable for a separate GECCO track?** Only for evolving *closed-loop symbolic/programmatic $K$-trajectory unmask–remask–recombine controllers* via online multi-generation GPU evaluation (e.g., MAP-Elites QD over Compute–`Vote@K`–`Pass@K` fronts)—which requires orders of magnitude more GPU search time than `1× B200` allows in 20 days.
- **Pivoting to ICML / NeurIPS / ICLR / COLM** lets you publish **`CoReveal`** as a clean, theory-backed, training-free, zero-verifier dLLM inference paper across all 4 local dLLM families (`LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) with zero forced evolutionary baggage.

### 2. Collision-Free Name
**`CoReveal`** — *Coupled Reveal-Order Sampling and Consensus-Guided Remasking for Parallel Diffusion LLM Inference*.  
*(Zero lexical collision with `HEX`, `Stratified Policies`, `S^3`, `Evolutionary Decoding`, `OSE`, `LOCKR`, or `QuasiMoTTo`.)*

### 3. Core Scientific Thesis & Falsifiable Mechanism
**Thesis:** Parallel test-time scaling in dLLMs is bottlenecked by *independent early-step reveal collisions* (redundant unmasking orders that trigger correlated lock-in). Negatively coupling the reveal-order noise across $K$ parallel trajectories preserves the **exact marginal of a strong pretrained dLLM sampler** while strictly reducing early-order redundancy—and unlocks a **verifier-free cross-trajectory disagreement signal** for targeted mid-denoising remasking.

**Two Cleanly Ablated, Training-Free Modules (Zero Extra Training, Zero Verifier, Zero Hidden-State Probes):**
1. **`CoReveal-Order` (Pure Exact-Marginal Order Coupling — Zero Extra NFE):**
   - Start from a **strong** single-trajectory stochastic order sampler: rank-based Plackett–Luce `OSE` (`arXiv:2612.30508`, Eq. 1: $s_i^{(k)}(t) = -\operatorname{rank}_t^{(k)}(i) + \lambda(t) G_i^{(k)}(t)$), optionally initialized with `EGI` (`arXiv:2609.34509`).
   - During the critical early skeleton steps $t \in \{0, \dots, t_{\text{couple}}\}$, instead of drawing i.i.d. Gumbel noise $G_i^{(k)}(t)$, sample **Latin-Hypercube / randomized-QMC negatively coupled uniforms** across the $K$ trajectories for every masked position $i$:
     $$U_i^{(k)}(t) = \frac{\pi_{i,t}(k) - 1 + \xi_{i,t,k}}{K}, \qquad \xi_{i,t,k} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(0,1), \qquad G_i^{(k)}(t) = -\log\!\big(-\log(U_i^{(k)}(t))\big),$$
     where $\pi_{i,t}$ is an independent uniform random permutation of $\{1,\dots,K\}$ (with optional low-discrepancy Sobol/antithetic coupling across top-ranked candidate positions so trajectories never select the identical early unmasking set).
   - **Falsifiable Theorem 1 (Strong-Base Exact Marginal Preservation):** Because $\pi_{i,t}$ is uniform over $S_K$, for every trajectory $k \in \{1,\dots,K\}$, the marginal law of $G^{(k)}(0:T)$ is **exact i.i.d. standard Gumbel**, so $Y^{(k)} \stackrel{d}{=} P_{\mathrm{OSE}}(Y \mid x)$ **identically**—with *zero* dilution from weak schedules! Simultaneously, pairwise negative association of $\{G_i^{(k)}(t)\}_{k=1}^K$ guarantees strictly lower collision probability on early anchor positions and provable variance reduction on parallel coverage (`Pass@K`).
   - **Falsifiable Hypothesis 1:** At matched NFE and $K \in \{4, 8, 16\}$, `CoReveal-Order` alone outperforms i.i.d. `OSE` (`arXiv:2612.30508`) and hetero-temp SC (`arXiv:2612.37904`) on `Pass@K` without losing `Vote@K`.
2. **`CoReveal-Sync` (+ Verifier-Free Cross-Trajectory Disagreement Remasking):**
   - At $M \in \{1, 2\}$ mid-denoising checkpoints ($t \in \{0.4T, 0.7T\}$), compute the **position-wise cross-trajectory disagreement entropy** $D_i(t) = H(\hat{p}_i^{\text{batch}}(t))$ across the $K$ partially unmasked trajectories in the batch (zero extra model calls!).
   - Also identify **minority-outlier positions** where trajectory $k$'s committed token disagrees with the batch consensus while having high step-to-step flip rate (connecting `arXiv:2611.10486` with multi-path consensus).
   - Apply **targeted selective remasking** (`ReMDM`-style backward transition, `arXiv:2503.00307`) strictly to top-disagreement/outlier positions—repairing stable-but-wrong lock-in (`LOCKR`, `arXiv:2609.27220`) while keeping unanimous reasoning spans clamped!
   - **Falsifiable Hypothesis 2:** At matched total NFE (explicitly accounting for the remask budget!), `CoReveal-Sync` beats *both* `Vote@K` and `Pass@K` of `HEX` (`arXiv:2510.05040`), hetero-temp SC (`arXiv:2612.37904`), `R^2D` (`arXiv:2610.30744`), `Frequency-Aware Remasking` (`arXiv:2611.10486`), and `From Coupling to Adaptation` (`arXiv:2612.14222`).

### 4. Mandatory Killer Baselines (All Matched-NFE & Matched-$K$)
1. **Standard SC** & **Per-path Heterogeneous-Temperature SC** (`arXiv:2612.37904` — *the lethal baseline*).
2. **`HEX`** (`arXiv:2510.05040` — heterogeneous block-size schedule ensemble + majority vote).
3. **Repaired `OSE-Tuned`** (`arXiv:2612.30508`, true Eq. 1 rank-based Plackett–Luce, i.i.d. draws).
4. **Repaired `ReMDM`** (`arXiv:2503.00307`, verified `realized_remask_count > 0`) & **Repaired `EB-Sampler`** (`arXiv:2505.24857`, true Eq. 2).
5. **`TPP / EGI`** (`arXiv:2609.34509` — entropy-guided initialization + top-probability position selection).
6. **`R^2D`** (`arXiv:2610.30744` — random remask-denoise scaling at matched NFE).
7. **`Frequency-Aware Remasking`** (`arXiv:2611.10486` — single-trajectory flip-frequency remasking).
8. **`From Coupling to Adaptation`** (`arXiv:2612.14222` — early-step proxy contextual scheduler routing).
9. **AR-style Token-Only QMC Coupling** (ablation applying QMC/LHS solely to token sampling logits, inspired by `QuasiMoTTo` `arXiv:2607.01179`, to prove *order-space coupling* specifically drives the dLLM gain!).

### 5. Realistic `1× B200` Compute Budget & Feasibility Audit
Using the verified throughput in [evostrata_critique_brief.md](file:///home/tuantb/gecco2027/docs/debates/evostrata_critique_brief.md) (`1× B200`, `178.35 GiB`, `~68 min` per `45,600` FP16 rollouts via `6× MPS`, i.e., `~40,200` rollouts/hour):

- **Benchmarks (chosen so unmasking order genuinely matters, not just GSM8K):**
  - `MATH-500` (`500`), `Countdown-4` (`500`), `GSM8K` (`600`), plus **hard non-AR constraint/code suites** (`Hard Sudoku` / `HumanEval+` where `R^2D` `arXiv:2610.30744` and `SAS` `arXiv:2606.23567` prove order dominates left-to-right token sampling).
- **Checkpoints (all 4 local server families):** `LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`.
- **Compute Estimate:**
  - *Phase 1 — Baseline Repair & `CoReveal` Prototyping (Dev `240/model`, 2 models, 10 methods, `K=4`):* `~38k` rollouts (`~1–2 GPU hours`).
  - *Phase 2 — Full 4-Model × 4-Benchmark Matrix (`~2,000` prompts/model, 10 methods, `K ∈ {4, 8}`, matched NFE):* `~480k–640k` rollouts (`~14–22 GPU hours`, easily completed over 2–3 days on `1× B200` including longer `MATH`/code generations).
  - *Phase 3 — Scaling Curves (`K=16`), Coupling Ablations (Token-QMC vs Order-QMC vs Order+Sync), & Wall-Clock/NFE Audits:* `~150k` rollouts (`~4–6 GPU hours`).
  - **Total `1× B200` Compute:** `~20–30 GPU hours` (completely comfortable for an ICML/NeurIPS/ICLR/COLM cycle!).

### Go/No-Go Feasibility Check
- **27-Day GECCO 2027 Track (`Jan 18` Abstract / `Jan 25` Paper): HARD NO-GO.** Fixing 3 broken baselines, implementing 6+ new late-2026 baselines, validating a new core method, running confirmatory evaluations, and writing an A* manuscript in 20 days—while fighting a venue-fit mismatch (non-EA method at an EC conference)—is high-probability rejection.
- **ICML / NeurIPS / ICLR / COLM Track: STRONG GO**, gated on two crisp 72-hour kills tests on `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B`:
  1. *Gate 1 (Order-QMC Win):* `CoReveal-Order` must beat i.i.d. `OSE` (`arXiv:2612.30508`) and Token-only QMC on `Pass@4/8` across both models with `≤ 0.5 pp` `Vote` drop and zero extra NFE.
  2. *Gate 2 (Beating the `2612.37904` & `HEX` Wall):* `CoReveal-Sync` must beat both hetero-temp SC (`arXiv:2612.37904`) and `HEX` (`arXiv:2510.05040`) on `Vote@4/8` and `Pass@4/8` at matched NFE on `MATH-500` and `Countdown-4` / constraint tasks.

---

## Q6. Compact Positioning Matrix (`CoReveal` vs. 8 Closest Competitors)

| Method (Verified ID) | Training-Free? | Decision Space | Adaptation Signal | Coupling / Correlation | Multi-Obj / EA Role | Exact Marginal Guarantee? | Primary Target Metric | Extra Compute Overhead (vs. $K$-sample Base) |
|---|---|---|---|---|---|---|---|---|
| **`CoReveal` (Proposed)** | **Yes** | **Joint $K$-path Plackett–Luce order noise + selective partial remasking** | **Verifier-free cross-trajectory token disagreement + flip rate** | **Exact QMC/LHS negative coupling in order space + cross-path sync** | **None (clean inference theory; Pareto NFE–Vote–Pass)** | **Yes (`CoReveal-Order` preserves strong `OSE` marginal); Tradeoff in `-Sync`** | **`Pass@K` & `Vote@K` (matched NFE)** | **Zero NFE (`-Order`); matched-NFE remask budget (`-Sync`)** |
| **`HEX`** (`arXiv:2510.05040`) | Yes | Heterogeneous block-size unmasking schedules | None (static ensemble) | Independent trajectories | None | No | Majority Vote accuracy | Zero per-step; $K$-path ensemble |
| **`Reveal Policies`** (`arXiv:2612.37904`) | Yes (tuned on train) | Mixture over causal reveal policies (or hetero-temp SC) | Static dev-tuned mixture / Bellman occupancy | Independent trajectories | Exact finite-ensemble vote optimization | No (optimized mixture) | `Vote@4` (finite ensemble) | Dev calibration; $K$ independent paths |
| **`From Coupling to Adaptation`** (`arXiv:2612.14222`) | Yes | Per-input choice among fixed MDLM schedulers | Early-step prediction vs. selection error proxies | None (single routed path / independent) | None | No | Accuracy vs. compute savings (`58–64%`) | Early-step probing overhead; saves net NFE |
| **`Learning Stratified Policies`** (`arXiv:2611.23154`) | **No** (LoRA training) | $k$ trained LoRA policy adapters (1 draw each) | Learned via training objective | Stratified allocation across $k$ policies | None | No (divergent LoRA policies) | `Pass@k` | High (per-task/backbone LoRA training) |
| **`LOCKR`** (`arXiv:2609.27220`) | **No** (needs trajectory planner/probe) | Mid-trajectory lock-in detection & repair | **Hidden-state trajectories** (white-box) | Single trajectory | None | No | Single-path accuracy / lock-in repair (`22–41%`) | Hidden-state probing + repair reruns |
| **`OSE`** (`arXiv:2612.30508`) | Yes | Single-param Plackett–Luce rank noise (`-rank_i + λ G_i`) | None | **i.i.d.** across $K$ paths | None | Preserves own single-path OSE law (uncorrelated) | Diversity (`2–5×`) & Majority Vote | Zero extra NFE |
| **`Evolutionary Decoding`** (`arXiv:2608.00605`) | Yes | Step-wise candidate states & block-wise token mutations | Model confidence / heuristic selection | Population selection + mutation (no QMC theory) | **Single-obj EA** (selection + block mutation) | No | Reasoning accuracy (escape confidence trap) | High (multi-generation candidate expansion) |
| **`QuasiMoTTo`** (`arXiv:2607.01179`) | Yes | **AR token-space** sampling noise (not dLLM order) | None | **QMC correlated parallel sampling** (token space) | None | **Yes** (exact AR model marginal) | `Pass@K` & estimation variance | Negligible (QMC sequence overhead) |

---

### Bottom-Line AC Recommendation
**Kill `EvoStrata v1` and withdraw from the 27-day GECCO 2027 sprint.** Fix the three broken baselines in [dllm_backend.py](file:///home/tuantb/gecco2027/src/pilots/idea_d/dllm_backend.py) (`OSE`, `ReMDM`, `EB-Sampler`) immediately, add `HEX` (`arXiv:2510.05040`) and hetero-temp SC (`arXiv:2612.37904`), and run the 72-hour falsification gates for **`CoReveal`** targeting **ICML / NeurIPS / ICLR / COLM**. That is the difference between a predictable `4.0` reject and an unforgettable `8.0+` Clear Accept.
