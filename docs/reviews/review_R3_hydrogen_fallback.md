# Working Peer-Review Draft — GECCO 2027 (EMO / EML)

---

## 1. Review Verdict & Scores

| Criterion | Assessment |
|---|---|
| **Overall Score** | **4 / 10** |
| **Recommendation** | **Weak Reject** |
| **Reviewer Confidence** | **5 / 5** |
| **Novelty** | 5 / 10 |
| **Technical Soundness** | 4 / 10 |
| **EMO / GECCO Fit** | 4 / 10 |
| **Experiments & Baselines** | 4 / 10 |
| **Statistical Rigor & Claim–Evidence Alignment** | 3 / 10 |
| **Clarity & Story** | 6 / 10 |

---

## 2. Paper Summary & Key Strengths

The manuscript proposes **MO-EvoTeam v2**, a two-stage *GPU-once, CPU-evolution* framework for frozen masked diffusion language models (dLLMs). Stage 1 extracts an $M=24$ full-factorial bank of unmasking policies (`4 positional priors x 3 score rules x 2 Gumbel temperatures`) across `LLaDA-8B-Instruct` and `Dream-v0-Instruct-7B` (`300` tasks, `10,800` rollouts). Stage 2 runs fixed-cardinality `NSGA-II` (`K=4`) on CPU to select policy teams optimizing `SoftPass@K`, `SmoothVote@K`, and Spectral Quality–Diversity (`SQD` / answer-aware `A-SQD`).

**Strengths:**
- **Well-motivated problem & empirical discovery (Section 3.1–3.2):** Demonstrating `3.6x–3.9x` policy spread, architecture inversions (`center_out__margin__t00`: `78.0%` on LLaDA Sudoku vs `0.0%` on Dream Sudoku), and wrong-answer voting collisions (`0.0%–83.3%`) cleanly explains why i.i.d. single-heuristic test-time scaling (`OSE`) underperforms on majority voting.
- **Controlled negative result (`MaskCross`, Section 3.3):** The ablation over `115` wrong-parent pairs (`57` LLaDA + `58` Dream) provides convincing evidence that token-level two-parent recombination breaks global constraints (`0.0352` LLaDA / `0.0161` Dream rescue, trailing matched-NFE mutation and `OSE` by `2.0x–5.3x`), justifying a policy-level representation.
- **Diagnosing `v1` Winner's Curse overfitting (Section 3.4):** Identifying why pairwise disagreement `pdiv` correlates with overfitting (`r(GapP) = +0.356 / +0.483`) while `logdet_dpp` exhibits anti-overfitting behavior (`r(GapP) = -0.042 / -0.013`) is a genuinely useful engineering insight.
- **Decoupled reproducibility & transparency (Sections 4.1, 5.1, 6):** Zero-padding batch parity (`bs=4` vs `bs=1` exact token match `1.0`), `NaN=0` across all `6` banks, and candid reporting of negative ablations make the audit straightforward—even though several of those numbers currently block acceptance.

---

## 3. Fatal Flaws / Rejection Triggers (PC-Meeting Blockers)

1. **Unjustified Evolutionary Optimization on a Trivially Enumerable Space (`C(24,4) = 10,626`) Where `NSGA-II` Fails to Beat `Random-Pareto` on LLaDA.**
   At $M=24, K=4$, there are only $\binom{24}{4} = 10,626$ total teams—which is directly enumerable on CPU in seconds. Worse, `MO-EvoTeam v2` (`~1,155–1,164` evals/run) **loses** on fair `HV3` in Table A (`LLaDA`) to matched-budget `random_pareto_k4_knee` (`0.4593` vs **`0.4705`**), `scalarized_sweep_k4_knee` (`0.4686`), and even `mo_wo_f3_k4_knee` (`0.4642`). On LLaDA `HV Full`, `MO-EvoTeam v2` (`0.4847`) is not statistically distinguishable from `random_pareto` (`0.4705`, `p_holm = 0.2227`), `scalarized_sweep` (`0.4686`, `p_holm = 0.1250`), `mo_wo_f3` (`0.4716`, `p_holm = 0.2188`), or `mo_v1_legacy` (`0.4770`, `p_holm = 1.0000`). On Dream `HV3` (Table B), `MO-EvoTeam v2` (`0.3634`) barely exceeds `random_pareto` (`0.3625`, `+0.0009`) and loses to `mo_wo_smoothvote` (`0.3662`). Furthermore, `Memetic 1-Swap` produces zero improvement (`0.4544` vs `0.4543` SHV on LLaDA; identical `0.3496 / 0.3634 / 0.3922` on Dream). For a GECCO **EMO** primary submission, an EA that offers no algorithmic novelty, no memetic benefit, and no reliable advantage over random search or scalarized sweeps on a $10^4$-element discrete set is a clear reject.

2. **No Statistical Separation from Non-EA `k-DPP`, Coupled with Invalid Pseudo-Replicated Hypothesis Testing.**
   - **Null separation vs `k-DPP`:** On single deployment points (Tables A & B), `MO-Knee` does not beat `dpp_k4` reliably: `dpp_k4` has higher `Pass@4` on LLaDA (`0.7360` vs `0.7307`) and higher `Vote@4` on Dream (`0.5387` vs `0.5349`), with `p_holm = 0.9688–1.0000` for `SingleHV` and `Vote@4` on both models. In Section 5.4, `MO-v2 SQD` is **exact-tied** with `DPP` on combined `LLaDA->Dream` (`0.607/0.533`) and `Dream->LLaDA` (`0.733/0.593`), and trails `DPP` on LODO average `Pass@4` (`0.660` vs `0.663`).
   - **Pseudo-replication (`N=750` from `N=150` tasks):** The `10` stratified 50/50 splits overlap substantially (~50% pairwise overlap). Running uncorrected split-level Wilcoxon tests (Section 5.5) violates sample independence. Worse, pooling `seed=0` across all 10 splits (`10 x 75 = 750`) counts each of the `150` underlying tasks ~5 times on average, shrinking Wilson 95% CI widths by $\sim\sqrt{5}\approx 2.24\times$ and inflating McNemar exact tests (`p=0.00061`, `p=0.00791`).

3. **Direct Contradictions Between Abstract/Intro Claims and Empirical Tables (`HV Full`, `ECM Pass`, `Memetic`, `A-SQD`).**
   - **Highest `HV Full` claim is false:** The Abstract claims `MO-EvoTeam v2` "achieves the highest Full-Front 2D Hypervolume on both models (`0.4847` LLaDA, `0.3922` Dream)," yet Tables A and B show `mo_wo_softpass_k4_knee` outperforms it on **both** models (`0.4861` LLaDA, `0.3956` Dream). An ablated variant *removing* `SoftPass@K` holds the top `HV Full`.
   - **`ECM Pass = 2.0x` is contradicted by the printed OSE curve:** In Section 5.2, LLaDA `OSE-K8` `Pass@8` is `0.7427`, which is *higher* than `MO-Knee` (`0.7307`), `MO-Cov` (`0.7347`), and `MO-Vote` (`0.7293`). On Dream, `OSE-K8` `Pass@8` is `0.7101`, far above `MO-Knee` (`0.6523`) and `MO-Vote` (`0.6560`). Neither model reaches `2.0x` (`K=8` equivalence) on `Pass`; Dream is closer to `~1.67x`.
   - **Unfair `HV Full` comparison:** `HV Full` compares the entire Rank-0 front against single-point baselines (`DPP`, `GDiv`, `TopK`, `OSE`, `SO-EvoTeam`, whose `SingleHV = HV3 = HV Full` by construction) and 5-weight `Scalarized-Sweep`.
   - **Post-hoc `SQD` vs `A-SQD` split & `prior_only_conf` inversion:** `A-SQD` (`alpha_w = 0.35`, un-ablated) *hurts* In-Model on both models (`-0.94pp/-0.28pp` LLaDA; `-1.36pp/-0.56pp` Dream) and is invoked only where it helps OOD transfer (`0.627/0.553`, `0.660/0.560`). Meanwhile, on Dream, `prior_only_conf` (`M=8`, `0.665/0.552`, `SHV 0.3680`) beats `full_24` (`0.652/0.535`, `SHV 0.3496`), undermining the necessity of the `M=24` factorial bank.

4. **Severe External-Validity Gaps: 4-Bit NF4 Only, Toy/Small Tasks (`N=50`/domain), and Missing dLLM Baselines.**
   All `10,800` rollouts were run in **4-bit NF4** (Section 5.1, 6.1), which directly perturbs token probabilities (`margin`, `neg_entropy`) and correlates with high invalid rates (up to `36.0%` on Dream) and `0%` `center_out` collapse; native `BF16` verification is still missing. Moreover, `N=50`/domain (`25` test tasks/domain per split) with `4x4` Sudoku (`9` blanks) is too small/toy to generalize, `Countdown-3` `Vote@4` loses to `OSE-K4` on both models (`0.424 vs 0.476` LLaDA; `0.244 vs 0.256` Dream), and competing training-free, PRM-free dLLM baselines highlighted in Section 2 (`ReMDM`, `UnMaskFork`, `Evolutionary Decoding`, `EB-Sampler`) are completely absent from Section 5.

---

## 4. Major Comments (Actionable)

### Comment 1: Exact Enumeration & Non-Trivial Search Scaling
- **Location:** Sections 1.3 (C2), 4.2, 5.2 (Tables A–B), and 6 (Limitation 2).
- **Observation:** At $M=24, K=4$, `C(24,4) = 10,626` is trivially enumerable, yet no `Exact-Pareto` baseline is shown, `MO-EvoTeam v2` loses to `Random-Pareto` on LLaDA `HV3` (`0.4593` vs `0.4705`), and `Memetic 1-Swap` adds `0.0000` SHV on Dream and `-0.0001` SHV on LLaDA.
- **Why It Matters:** Without showing either (a) where `Exact-Pareto` overfits relative to regularized/sampled fronts or (b) a continuous/large-scale policy space ($M \ge 60$ or continuous prior weights $\theta \in \mathbb{R}^d$ where enumeration is impossible and `NSGA-II` beats `Random-Pareto`), EMO reviewers will reject the paper as "using a sledgehammer to crack a walnut—and losing to random search."
- **Concrete Requested Action:** (1) Add `Exact-Pareto(C(24,4))` to Tables A & B (CPU-only) to test search optimality vs train-split overfitting; (2) remove `Memetic 1-Swap` (or explain/fix why it is a no-op under `pop=48, gen=60`); (3) either scale the genotype to continuous policy parameters (e.g., parameterized spatial/score/temperature weights `(w_conf, w_marg, w_ent, w_pos, tau)`) or larger banks ($M \ge 64$, $K \in \{4, 8\}$) where exact enumeration is intractable and `NSGA-II` demonstrably beats `Random-Pareto`.

### Comment 2: Statistical Protocol & Pseudo-Replication Cleanup
- **Location:** Sections 5.1, 5.5, and Abstract.
- **Observation:** `10` overlapping 50/50 splits are treated as independent in Wilcoxon tests, and pooled `seed=0` (`N=750`) repeats `150` unique tasks ~5x in Wilson CIs and McNemar tests. Also, `SO-EvoTeam` is never formally defined in Section 4 or 5 (we do not know which scalar objective it optimizes, nor why its Dream `SHV` drops to `0.2973`).
- **Why It Matters:** Anticonservative p-values and inflated `N=750` CIs invalidate the statistical rigor claims. Undocumented `SO-EvoTeam` prevents fair assessment of multi-objective vs single-objective evolution.
- **Concrete Requested Action:** Replace overlapping-split Wilcoxon/McNemar with (a) non-overlapping 5-fold or 10-fold CV (`N=150` unique out-of-fold test predictions for exact McNemar and Wilson CIs—never `N=750`) and (b) Nadeau–Bengio corrected resampled $t$-tests across the `10` 50/50 splits (averaging EA seeds per split first, or treating `split` as the random unit). Explicitly define `SO-EvoTeam` and `Scalarized-SO-Sweep`'s exact scalarization formula in Section 5.1.

### Comment 3: Unifying `SQD`/`A-SQD`, `SoftPass`, and Deployment-Point Selection
- **Location:** Sections 4.2, 5.2 (Tables A–B), 5.3, and 5.4.
- **Observation:** (i) `MO-Knee` on Dream (`0.6523 / 0.5349`) is strictly dominated on test by `MO-Vote` (`0.6560 / 0.5480`); (ii) `mo_wo_softpass` beats `MO-v2` on `HV Full` on both models (`0.4861`, `0.3956`); (iii) `mo_wo_smoothvote` beats `MO-v2` on Dream `HV3` (`0.3662` vs `0.3634`); (iv) `SQD` wins In-Model while `A-SQD` (`alpha_w = 0.35`) hurts In-Model (`-0.94pp` LLaDA, `-1.36pp` Dream) yet wins Transfer.
- **Why It Matters:** The paper currently reads as if different objectives/selectors/variants are favored in different tables without a principled selection rule, and `SoftPass`'s practical value over plain `Pass` is questionable when `w/o SoftPass` wins `HV Full`.
- **Concrete Requested Action:** Run a cross-validated sensitivity sweep over `alpha_w in {0, 0.1, 0.2, 0.35, 0.5}` and `delta in {0, 1/K, 0.5}` (CPU-only) to commit to **one** unified default formulation across In-Model and Transfer. Report Rank-0 Pareto front cardinality `|F_0|` for `v2` (as done for `v1`), restrict headline comparisons to fair fixed-budget fronts (`SingleHV` and `HV3`, matching `Random-Pareto` and `Scalarized-Sweep` at 3 points), and explain why `MO-Vote` dominates `MO-Knee` on Dream.

### Comment 4: Resolving 4-Bit NF4 Confounding & Dream `prior_only_conf` Mismatch
- **Location:** Sections 3.1–3.2, 5.1, 5.3, and 6 (Limitation 1 & 6).
- **Observation:** All results are 4-bit NF4 on T4s, Dream has `16.0%` mean invalid rate (up to `36.0%`), and removing `margin` + `neg_entropy` + `temp=0.25` (`prior_only_conf`, `M=8`) *improves* Dream `MO-Knee` (`0.665/0.552`, `SHV 0.3680` vs `0.652/0.535`, `SHV 0.3496`).
- **Why It Matters:** If 4-bit NF4 quantization corrupts logit entropy/margin scores and causes `M=24` to overfit compared to a hand-pruned `M=8` bank (`C(8,4)=70`), then both the empirical findings (C1) and the `M=24` search space design are confounded by quantization noise and bad policy strata.
- **Concrete Requested Action:** Extract at least a native **BF16** bank (or at minimum Dream + LLaDA on `Sudoku-Hard` and `Countdown-3` in BF16) to verify that policy sensitivity, `center_out` inversion, and `MO-v2` gains hold without 4-bit quantization. Also investigate whether filtering obviously broken strata on `train` (e.g., high invalid-rate policies) explains why `M=8` beats `M=24` on Dream.

### Comment 5: Missing Training-Free dLLM Baselines & `Countdown-3` Failure Analysis
- **Location:** Sections 1.2, 2 (Table), 5.2, 5.3, and 5.4.
- **Observation:** Section 2 contrasts `MO-EvoTeam` against `ReMDM`, `UnMaskFork`, `Evolutionary Decoding`, and `EB-Sampler`/`Fast-dLLM`, yet **none** of them appear in Section 5 experiments—only `OSE` (plus subset selectors on the authors' own bank). Also, `MO-EvoTeam` loses `Vote@4` to `OSE-K4` on `Countdown-3` across both models (`0.424 vs 0.476` LLaDA; `0.244 vs 0.256` Dream) and cross-model (`0.320 vs 0.492`).
- **Why It Matters:** Without comparing against at least 1–2 published dLLM test-time baselines beyond `OSE` (e.g., `ReMDM` or `UnMaskFork` / `Evolutionary Decoding` at matched NFE), the SOTA positioning in Section 2 is unsubstantiated. And `Countdown-3` suggests that globally optimizing one `K=4` team across heterogeneous domains (`N=25` tasks/domain in `train`) hurts domains where `OSE` noise helps.
- **Concrete Requested Action:** Add at least two non-`OSE` dLLM baselines from Table 2 (e.g., `UnMaskFork` and `ReMDM` or `EB-Sampler` at matched `4 x T` NFE) on the same `300` tasks, and test **domain-stratified** vs **pooled** team evolution (or include `temp=0.35` policies in the bank) to diagnose and resolve the `Countdown-3` deficit.

---

## 5. Minor Comments, Theory/Presentation & Figure Critique

- **Missing Figures:** This dossier contains **no figures** (no Pareto front plots, ECM scaling curves, heatmaps of `S^corr` / `W`, or policy sensitivity matrices). For GECCO EMO, visualizing 2D train vs. test Pareto fronts (illustrating `v1` collapse vs `v2` stability vs `Random-Pareto` and `DPP` singletons) and `ECM` curves is essential.
- **Theoretical Depth (Section 4.2):** Proving `SoftPass@K` is monotone submodular is trivial (concavity of $1 - \delta^m$ over a non-negative modular sum). Meanwhile, the optimization landscape of $f_2$ (`SmoothVote@K`, non-monotone/non-submodular) and $f_3$ (`logdet`, submodular over $L_{S,S}$ up to cardinality/diagonal scaling) is not analyzed theoretically. Clarify how `eps = 1e-4` affects `logdet` scaling and verify whether `MO-v2` shrinks Rank-0 front inflation compared to `v1` (`11.0 / 17.1` points).
- **Reporting Inconsistencies:**
  - Table B vs Section 5.4: `OSE-K4` on Dream is `0.5365 / 0.3597` in Table B (10 splits) vs `0.549 / 0.376` in Section 5.4 (`N=150` full?); similarly LLaDA `OSE-K4` is `0.6239 / 0.5115` in Table A vs `0.647 / 0.511` in Section 5.4. Explicitly state the exact evaluation set (`N=150` full vs `10` splits) for Section 5.4.
  - Section 5.2 prints `Med[IQR]` in the metrics list (Section 5.1), yet Tables A & B only report `mean (±std)`. Either report `Med[IQR]` or remove it from Section 5.1.
  - `Z-Vote@4` hurts Dream across nearly all methods (`MO-Knee 0.5349 -> 0.5317`, `MO-Vote 0.5480 -> 0.5427`) and hurts `LLaDA->Dream` transfer (`0.553 -> 0.533`). Present it strictly as a negative/mixed calibration finding rather than a positive mechanism.
  - `Sudoku-Hard` (`4x4, 9 blanks`) should be labeled `4x4 Sudoku` in the Abstract and Intro to avoid misleading readers into thinking it is standard `9x9` hard Sudoku.
  - Check future-year venue labels (`ICLR 2027` for `OSE`, `NeurIPS 2026` for `Reward-Guided Stitching` vs `2026-12-29` review context) and ensure exact publication/arXiv status is cited accurately for double-blind compliance.

---

## 6. Prioritized "Path to Clear Accept (>= 8/10)" Action Checklist

1. **[CPU-only] Fix Statistical Testing, `Exact-Pareto`, and Unified `SQD`/`A-SQD`/`SoftPass` Ablation:**
   Run non-overlapping 5-fold CV (giving true independent `N=150` out-of-fold McNemar/Wilson tests—eliminating `N=750` pseudo-replication) plus Nadeau–Bengio corrected resampled $t$-tests on the 10 splits; add `Exact-Pareto(C(24,4))` and `SO-EvoTeam`'s exact definition; sweep `alpha_w` and `delta` via nested CV to commit to *one* unified objective without post-hoc In-Model vs Transfer switching; drop `Memetic 1-Swap` if ineffective.
2. **[GPU-required] Validate Native BF16 on Both Models (and Scale Sample Size / Task Difficulty):**
   Re-extract at least `Sudoku-Hard` + `Countdown-3` (ideally all `300` tasks, or expand to `N >= 100`/domain and/or `6x6`/`9x9` Sudoku) in native **BF16** to eliminate the 4-bit NF4 confounder behind `neg_entropy` collapse and `36%` invalid outputs.
3. **[CPU-only + GPU-required] Justify EA Beyond `C(24,4) = 10,626` (or Scale Search Space & Beat `Random-Pareto`):**
   If targeting GECCO **EMO**, expand the search space beyond enumerable discrete combinations (e.g., continuous/larger parameterized policy banks $M \ge 64$ or $K=8$ with continuous prior/temperature/score weights) so `Exact-Pareto` is impossible and `NSGA-II` decisively beats matched-budget `Random-Pareto` and `Scalarized-Sweep` on `HV3` across both models. (Alternatively, pivot primary track to **EML** if keeping $M=24$.)
4. **[GPU-required] Add Missing Training-Free dLLM Baselines (`ReMDM`, `UnMaskFork`, `Evolutionary Decoding`):**
   Evaluate at least two competing PRM-free, RL-free dLLM test-time methods from Table 2 at matched `4 x T` NFE on the same `300` tasks so empirical claims extend beyond `OSE` and in-bank selectors.
5. **[Writing / Claim-Calibration] Align Abstract, Intro, and Track Claims Strictly with Observed Numbers:**
   Fix the false `HV Full` claim (given `mo_wo_softpass` currently wins both tables), correct `ECM Pass = 2.0x` to match actual OSE interpolation (`< 2.0x` on both models), stop claiming `HV Full` superiority over single-point baselines (`DPP`/`GDiv`), label `4x4` Sudoku accurately, add Pareto-front & `ECM` figures, and tone down `Z-Vote@4` and `Memetic` claims to match evidence.
