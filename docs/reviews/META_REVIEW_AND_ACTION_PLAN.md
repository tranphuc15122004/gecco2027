# Meta-Review & Action Plan to Clear Accept — GECCO 2027 (`MO-EvoTeam v2`)

> **STATUS:** Working Meta-Review Draft synthesized from 3 independent double-blind AI PC reviews run in an isolated sandbox (`/tmp/gecco_blind_review_sandbox`, removed after completion). All recommendations require human author verification and judgment before submission.
>
> **Panel Provenance & Disclosure:**
> - **R1 — Gemini Neon (XHigh)** (`agy` CLI): [review_R1_neon.md](file:///home/tuantb/gecco2027/docs/reviews/review_R1_neon.md) (`28 KB`, complete through Section 6 item 1; last ~4 bullets of Section 6 clipped at the 360s print timeout).
> - **R2 — Astra 6.3 (`gpt-6.3-astra`)** (`codex` CLI): [review_R2_astra63.md](file:///home/tuantb/gecco2027/docs/reviews/review_R2_astra63.md) (`35 KB`, 100% complete).
> - **R3 — Gemini Hydrogen (High)** (`agy` CLI fallback): [review_R3_hydrogen_fallback.md](file:///home/tuantb/gecco2027/docs/reviews/review_R3_hydrogen_fallback.md) (`18 KB`, 100% complete). *Substitution note:* Primary R3 target `claude-opus-5-5-high` hit `RESOURCE_EXHAUSTED (429): Third-party quota reached` (resets in ~141h); standalone `claude` CLI (`2.1.220`) had expired OAuth; secondary fallback `gemini-4-carbon-high` timed out at 360s after printing `4/10 Weak Reject`.
> - **Reviewed Manuscript Dossier:** [GECCO2027_FULL_STORY_FOR_BLIND_REVIEW.md](file:///home/tuantb/gecco2027/docs/GECCO2027_FULL_STORY_FOR_BLIND_REVIEW.md)

---

## 1. 3-Reviewer Blind Scoreboard

| Criterion | R1: Gemini Neon (XHigh) | R2: Astra 6.3 (`codex`) | R3: Gemini Hydrogen (High) | Mean |
|---|---:|---:|---:|---:|
| **Overall Score (1–10)** | **4 / 10** | **5 / 10** | **4 / 10** | **4.33 / 10** |
| **Recommendation** | **Weak Reject** | **Weak Reject** | **Weak Reject** | **Weak Reject (3–0)** |
| **Confidence (1–5)** | 5 / 5 | 5 / 5 | 5 / 5 | 5.0 / 5 |
| Novelty (1–10) | 6 | 6 | 5 | 5.67 |
| Technical Soundness (1–10) | 4 | 5 | 4 | 4.33 |
| EMO / GECCO Fit (1–10) | 4 | 5 | 4 | 4.33 |
| Experiments & Baselines (1–10) | 4 | 6 | 4 | 4.67 |
| Statistical Rigor & Claim–Evidence (1–10) | **3** | **3** | **3** | **3.00** |
| Clarity & Story (1–10) | 6 | 6 | 6 | 6.00 |

**Area Chair Synthesis:** All three independent reviewers **converged almost identically** (`4 / 5 / 4`, every single reviewer gave **Statistical Rigor & Claim–Evidence = `3/10`** and **Confidence = `5/5`**). Every reviewer praised the **problem framing**, **empirical discovery** (`3.6x–3.9x` spread, `78% → 0%` inversion, `0%–83.3%` wrong-answer collisions), **controlled `MaskCross` negative result**, **`v1 → v2` overfitting diagnosis**, and **candor**. Yet all three **unanimously voted Weak Reject** for the exact same **7 consensus blockers** — most of which are **completely fixable** before the GECCO 2027 deadline (`2027-01-18` Abstract / `2027-01-25` Full Paper).

---

## 2. Consensus PC-Meeting Blockers (Flagged by 3/3 Reviewers!)

| Rank | Blocker | Consensus | Exact Evidence Cited by Panel |
|---:|---|:---:|---|
| **B1** | **Trivially enumerable search space `C(24,4) = 10,626` + losing to `Random-Pareto` / `Scalarized-Sweep` on fair `HV3`** | **3/3** | No `Exact-PF` enumeration benchmark! `K=2` only has `276` teams yet NSGA-II uses `~1,155` evals. On LLaDA `HV3`, `MO-v2` (`0.4593`) loses to `Random-Pareto` (`0.4705`) & `Scalarized-Sweep` (`0.4686`). `Memetic 1-Swap` is a complete no-op (`0.3496` vs `0.3496` Dream, `0.4543` vs `0.4544` LLaDA). |
| **B2** | **Invalid statistical testing (5× pseudo-replication)** | **3/3** | `10` overlapping 50/50 splits violate Wilcoxon independence; `pooled seed=0 (N=750)` repeats `150` unique tasks ~5×, shrinking Wilson CI widths by `~sqrt(5) = 2.24x` and inflating McNemar `p` (`0.00061`, `0.00791`). Transfer table (`5.4`) has zero CIs or hypothesis tests. |
| **B3** | **No statistically valid separation from `k-DPP`** | **3/3** | ~40–50% of headline gain over `OSE-K4` comes from the `M=24` bank (`random_bank_k4`) and the rest mostly from `dpp_k4`. `MO-Knee` vs `DPP`: `p_holm = 1.0000` (`SingleHV`, both models) and `0.1523 / 0.9688` (`Vote@4`). On Cross-Model combined transfer, `SQD` is **bit-identical** to `DPP`. |
| **B4** | **Unfair `HV Full` cardinality inflation + `HV Full == HV3` bug** | **3/3** | `Full-Front HV` compares MO's multi-point front against single-point baselines (`DPP`, `GDiv`, `TopK`, `OSE`, `SO`), letting bloated `mo_v1` (`11/17` pts) beat `DPP`! Worse: `random_pareto` and `scalarized_sweep` show `HV Full == HV3` identically on both models (missing 3-point extraction in `eval_mo_evoteam.py`), making `Dream HV Full` vs `Random-Pareto` (`0.3922 vs 0.3625`) an unfair comparison. |
| **B5** | **Direct contradictions in Abstract / Intro claims & math** | **3/3** | (a) Abstract claims *"highest Full-Front 2D HV on both models"*, contradicted by `mo_wo_softpass` (`0.4861` LLaDA, `0.3956` Dream). (b) **`ECM Pass = 2.0x` is false:** Dream `MO-Knee = 0.6523` vs `OSE-K8 = 0.7101` (linear interp ≈ **`1.67x`**); LLaDA `0.7307` vs `0.7427` (≈ **`1.90x`**). (c) Post-hoc switching: `SQD` for In-Model vs untuned `A-SQD` (`alpha_w=0.35`) for Transfer. |
| **B6** | **4-bit NF4 confounder + small `N=50`/domain + `Countdown-3` deficit** | **3/3** | All `10,800` rollouts are **4-bit NF4** (distorts logit margins & entropy behind `neg_entropy`/`center_out` collapse and `36%` invalid rate). `N=50`/domain (`25` test/split) is severely underpowered. `MO-Knee` loses `Vote@4` to `OSE-K4` on `Countdown-3` on both models (`0.424 vs 0.476`, `0.244 vs 0.256`) and `Dream→LLaDA` (`0.320 vs 0.492`). |
| **B7** | **Missing tuned `OSE` & competing dLLM baselines + `prior_only_conf` confound** | **3/3** | `OSE` is run only at fixed `temp=0.35` (hurts LLaDA Sudoku!). Zero empirical comparisons vs `ReMDM`, `EB-Sampler`/`Fast-dLLM++`, `UnMaskFork`, or `Evolutionary Decoding`. On Dream, `prior_only_conf` (`M=8`, `0.665/0.552`, `SHV 0.3680`) beats `full_24` (`0.652/0.535`, `SHV 0.3496`). |

---

## 3. Unique High-Value Catches per Reviewer

### Unique Catches from **R1 (Gemini Neon XHigh)**
1. **Fatal mathematical flaw in `A-SQD` `W_psd`:** `W_psd = W + diag(max(0, 1 - diag(W)))` makes a policy with a high `__INVALID__` rate have near-zero off-diagonals and unit diagonal — making **invalid/broken policies look maximally *orthogonal* in `W_psd`!**
2. **Non-monotonicity warning for `logdet(L_{S,S})`:** Submodular for PSD $L$, but *not* guaranteed monotone when $q_j \le 1.05$ yields eigenvalues $< 1$.
3. **Theory opportunity for Clear Accept:** A concise theorem bounding plurality-vote failure probability in terms of pairwise wrong-answer collision probability $W_{ab}$ and individual error rates (extending Condorcet bounds to multi-class outputs with invalid abstentions).
4. **Transductive `Z-Vote@4` leak:** On zero-shot cross-model transfer, computing z-score `(mu, sd)` over the target test batch is transductive; must switch to source-train stats or online calibration if claiming zero target calibration.
5. **Missing `Pass@4` `p_holm` values** in Section 5.5 + `best_single_oracle_k1` (`0.5880` vs bank max `0.580`) explanation + exact `4x4` Sudoku disclosure in Abstract + 4 concrete ACM figure specs.

### Unique Catches from **R2 (Astra 6.3)**
1. **Mathematical bug in `SoftPass@K` limiting claim:** Unnormalized `1 - delta^m` converges to **`0`** as `delta -> 1-`, NOT `m/K`! Must normalize by `1 / (1 - delta^K)` (which preserves rankings for fixed `K, delta` and fixes the limit proof cleanly).
2. **`SingleHV` vs `mean(P)*mean(V)` inequality check:** On Dream `OSE`, `0.1979 > 0.5365*0.3597 + 0.0355*0.0277`, exposing that `SingleHV` was averaged at the `sd` level while `pass_std`/`vote_std` are stds of split-means — must report the exact aggregation hierarchy cleanly.
3. **Per-domain vs combined `Pass@4` arithmetic check:** Dream per-domain mean `(0.872+0.612+0.668)/3 = 0.7173` vs combined `0.6523` — must explicitly clarify that per-domain selects domain-specialized teams (`50` tasks) whereas combined selects a single generalist team (`150` tasks).
4. **SmoothVote multiple-valid-solutions edge case:** For `Countdown-3`, multiple distinct canonical expressions can be mathematically valid; numerator should sum over *all* correct tied canonical answers.
5. **Clear separation of `train` exploratory dev splits vs untouched confirmatory test set** (since Section 3.4 used v1 test splits to diagnose `pdiv` vs `SQD`).
6. **Zero-vector edge case in cosine similarity Gram `S_corr`** (when a policy scores `0%` on a domain) + **exact `MaskCross` denominator audit** + **EML vs EMO track recommendation** (`EML` is currently more defensible unless we scale past enumerable instances!).

### Unique Catches from **R3 (Gemini Hydrogen High)**
1. **Explicitly document `SO-EvoTeam` and `Scalarized-SO-Sweep` fitness equations** in Section 4/5 (missing in dossier).
2. **Reconcile `Table B` vs `Section 5.4` `OSE-K4` numbers:** Dream `0.5365/0.3597` (10 splits) vs `0.549/0.376` (full `N=150`); LLaDA `0.6239/0.5115` vs `0.647/0.511`.
3. **Missing `Med[IQR]` in Tables A & B** (promised in Section 5.1, omitted from displayed tables).
4. **Venue/year check (`ICLR 2027`, `NeurIPS 2026`)** — ensure exact publication/arXiv status labels remain accurate and double-blind compliant.
5. **Domain-stratified vs pooled team selection** as a clean hypothesis to fix `Countdown-3` deficit!

---

## 4. Prioritized Roadmap: `4.3/10 (Weak Reject)` → `8+/10 (Clear Accept)`

### Phase P0 — Immediate CPU-Only Fixes (1–2 days, `0 GPU`, Mandatory Before Writing!)
1. **Fix all mathematical & code-audit bugs:**
   - Normalize `SoftPass@K` by `/(1 - delta^K)` (fixes the $\delta \to 1^-$ proof).
   - Fix `eval_mo_evoteam.py` so `random_pareto` and `scalarized_sweep` compute genuine **3-point `HV3`** (`{knee, cov, vote}` selected on `train`) distinct from `Full-Front HV`, and report `|PF|` for every multi-point method.
   - Fix `ECM` computation to exact piecewise-linear interpolation (or strict `>=` discrete bound with no rounding up: Dream `~1.67×`, LLaDA `~1.90×` for `Pass`; `> 3.0×` for `Vote`).
   - Fix `A-SQD` `W_psd` so `__INVALID__` is explicitly handled as a shared failure (not treated as orthogonal!), and run a **nested-CV sweep** over `alpha_w in {0, 0.1, 0.2, 0.35, 0.5}` & `delta` to lock **one single unified variant** (no post-hoc `SQD` vs `A-SQD` switching!).
   - Fix `SmoothVote` for multi-valid `Countdown-3` solutions + empty `T_i(S)` explicit case.
   - **Drop `Memetic 1-Swap`** unless proven useful on a genuinely non-enumerable bank (rename cleanly to `NSGA-II` at `M=24`).
   - Fix `SingleHV` aggregation hierarchy so table means/stds/products are algebraically transparent.
2. **Replace invalid statistical testing:**
   - Replace `pooled N=750` McNemar/Wilson with **non-overlapping stratified 5-fold CV** (`N=150` unique out-of-fold predictions — zero duplicate tasks!) **+ Nadeau–Bengio corrected resampled $t$-test** on the 10 splits.
   - Add paired permutation/McNemar tests and CIs to **every row** of Cross-Model & LODO Transfer tables.
   - Report the complete `p_raw / p_holm` matrix (including `Pass@4`) and remove transductive target stats from `Z-Vote@4`.
3. **Add `Exact-PF` Enumeration Benchmark & Larger-Space EA Stress Test:**
   - Enumerate all `10,626` teams at `M=24, K=4` (`276` at `K=2`, `70` at `M=8`) to separate **search error** from **objective generalization** (a super interesting finding if approximate search implicitly regularizes!).
   - Add a **non-enumerable search test** (e.g., synthetic/expanded bank `M >= 100` or **continuous policy-weight optimization**) where exact enumeration is impossible and `NSGA-II` demonstrably beats `Random-Pareto` and `Scalarized-Sweep` on convergence speed & `HV`!
4. **Add concise Theory Proposition:**
   - Bound multi-class plurality-vote error probability in terms of individual error rates and pairwise wrong-answer collision probability `W_{ab}` (with invalid abstentions) — turning `A-SQD` from a heuristic into principled theory!

### Phase P1 — High-ROI GPU Runs (`RTX 3090` / `B200` / remaining `7.11 CU` Colab — Required for True Clear Accept!)
1. **Native `BF16` Verification (Highest Priority GPU Run!):**
   - Re-extract `LLaDA-8B` and `Dream-7B` in **`--dtype bf16`** (`~15–25 min/model` on RTX 3090 or `~5–10 min/model` on B200) — completely kills the 4-bit NF4 confounder!
2. **Scale Task Count & Difficulty (`N >= 150`/domain):**
   - Expand `Sudoku-Hard` / `Countdown-3` / `GSM8K` to `N=100–150`/domain (`300–450` tasks/model) and add **untouched confirmatory held-out test tasks** (so `v2` is confirmed strictly out-of-sample, never touching diagnostic dev tasks from `v1`!).
3. **Fair `OSE-Tuned` + Expanded Bank + 1–2 Modern dLLM Baselines:**
   - Add **`temp in {0.1, 0.2, 0.35, 0.5}`** sweep for **`OSE-Tuned-K4`** (fixes unfair fixed `temp=0.35`) and add higher-temp stratum (`0.35` or `0.5`) to the policy bank (directly addresses `Countdown-3` deficit!).
   - Add **1–2 non-`OSE` training-free dLLM baselines** from Table 2 (e.g., `ReMDM` or `EB-Sampler`/`Fast-dLLM++` with matched `4×T` NFE).
   - If compute allows on B200/3090, expand bank to **`M >= 48–64`** (genuinely harder to enumerate: `C(64,4)=635,376`, `C(64,8)=4.4e9`) to prove real EA scalability!

### Phase P2 — Track Strategy, Claim Calibration & Essential ACM Figures
1. **Smart Track Choice:** Evaluate **EML** (*Evolutionary Machine Learning*) as the **primary track** (stronger immediate fit for an LLM-inference discovery + subset-selection paper) unless the `M >= 64` / continuous-genotype benchmark gives a decisive EMO optimizer win over `Random-Pareto` & `Scalarized-Sweep`.
2. **Calibrate Every Headline Claim:**
   - Label `4×4 Sudoku` honestly in Title/Abstract/Intro.
   - Report **amortized NFE break-even** $N_{\text{test}}^*$ (plus zero-shot target NFE).
   - Report `Countdown-3`, `prior_only_conf`, `Z-Vote@4`, and `DPP` parity honestly as scientific findings (not hidden caveats).
   - Soften `C4` (`MaskCross`) to *"disagreement-remasking two-parent token crossover on structured constraint puzzles (Sudoku/Countdown)"*.
   - Clarify `per-domain` vs `combined` evaluation protocols and `Table B` vs `Transfer` `OSE` sets; move engineering logs (`SQLite WAL`, `NaN=0`, `pytest`) to the Artifact/Reproducibility Appendix.
3. **Create 4 Publication-Grade Vector Figures (PDF/SVG, PyMuPDF montage checked):**
   - **Fig. 1:** `24`-policy accuracy/rank heatmap (`2 models × 3 domains`, highlighting `78% → 0%` flip) + wrong-answer collision matrix `W`.
   - **Fig. 2:** Train vs Test 2D `(Pass@4, Vote@4)` Pareto fronts (`Exact-PF`, `MO-v2`, `MO-v1`, `Random-Pareto`, `Scalarized-Sweep`, `DPP`, `GDiv`, `OSE` curve) with train→test shift arrows.
   - **Fig. 3:** Anytime `HV` / `IGD+` convergence vs unique evals (`NSGA-II` vs `Random-Pareto` vs `Scalarized-Sweep`) on both `M=24` and scaled non-enumerable space + `K ∈ {2,4,8}` scaling.
   - **Fig. 4:** Zero-shot Cross-Model & LODO transfer with proper unique-task 95% CIs + amortized NFE break-even curve vs `OSE-Tuned`.
