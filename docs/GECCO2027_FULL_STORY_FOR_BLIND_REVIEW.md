# GECCO 2027 Double-Blind Submission Dossier — `MO-EvoTeam` (v3 Final, Unquantized FP16)

> **Double-Blind Anonymized Manuscript Bundle:**
> - Primary ACM `sigconf` LaTeX: `main.tex` (8 content pages + references)
> - Related Work section: `sections/related_work.tex`
> - Bibliography: `references.bib` (37 references)
> - Exact Verified Experimental Summary: `PAPER_TABLES_V3_SUMMARY.md`
> - Primary Track: **EML** (*Evolutionary Machine Learning*); Secondary Track: **EMO** (*Evolutionary Multi-Objective Optimization*)

## Key Empirical & Methodological Scope
1. **Unquantized FP16 on NVIDIA B200 (`45,600` rollouts, `nan=0`, `bs=32` w/ `4/4` exact parity vs `bs=1`):**
   - 2 distinct frozen dLLMs: `LLaDA-8B-Instruct` (from scratch) and `Dream-v0-Instruct-7B` (AR-initialized).
   - 3 verifiable reasoning domains: `4×4 Sudoku-Hard` (9 blanks, `L=64, T=20`), `Countdown-3` (`L=64, T=20`, safe-AST verifier), `GSM8K` (`L=128, T=32`).
   - `600` model–task evaluations: `150` dev tasks/model (`50`/domain) + `150` strictly disjoint untouched confirmatory tasks/model (`0%` prompt overlap).
2. **Precision-Robustness Audit (`FP16 vs 4-bit NF4`, `N=150` shared tasks/model):**
   - LLaDA: Spearman `rho=0.9405` (`p<1e-10`), exact agreement `85.7%`, mean `0.4175 vs 0.4058`, `center_out·margin·t0` on Sudoku `0.800 vs 0.780`.
   - Dream: Spearman `rho=0.8541` (`p<1e-10`), exact agreement `78.3%`, mean `0.3069 vs 0.2717` (invalid drops `16.0%→14.2%`, Sudoku `45.3%→38.4%`), `center_out·margin·t0` on Sudoku `0.000 vs 0.000`.
3. **Additional Non-Enumerable & Baseline Coverage:**
   - Expanded `M=48` bank (`C(48,4)=194,580`; `C(48,8)≈3.77×10^8` teams at `K=8`).
   - `Exact-PF` exhaustive enumeration (`C(24,4)=10,626` teams) verifying `5/5` fold match at `8.2×–8.9×` speedup.
   - Strong matched-NFE dLLM baselines: `OSE-K4 (τ=0.35)`, `OSE-Tuned (train-selected τ∈{0.10, 0.20, 0.35, 0.50})`, `ReMDM-K4` (exact `4×T` NFE), `EB-Sampler-K4` (`<=4×T` NFE).
   - Non-overlapping stratified 5-fold CV (`N=150` unique/model, zero pseudo-replication), exact Wilson 95% CIs, exact paired McNemar + Holm–Bonferroni, Nadeau–Bengio corrected 10-split `t`-tests, fair cardinality-matched 3-point `HV3` for every multi-point baseline, piecewise-linear `ECM`, non-transductive `Z-Vote@K`, zero-shot cross-model transfer, and leave-one-domain-out transfer.
4. **Theory & Negative Result:**
   - **Proposition 1:** Normalized `SoftPass@K` (`(1-δ^m)/(1-δ^K)`) monotonicity, `[0,1]` bounds, submodularity, exact limits `δ→0+ = Pass@K`, `δ→1- = mean(m/K)`.
   - **Theorem 1:** Wrong-answer collision Markov bound on multi-class plurality failure (`Pr[VoteFail ∧ m_i ≥ 2] ≤ Σ W_{ab}`), treating `__INVALID__` as a shared failure symbol inside PSD `W_psd`.
   - **Algorithm 1:** Decoupled GPU-once, CPU-NSGA-II pipeline.
   - **Controlled Negative Result (`MaskCross`, 4-bit NF4 pilot, `115` wrong-parent pairs):** Disagreement-remasking token crossover fails to beat matched-NFE mutation or `OSE` on `4×4` Sudoku and `Countdown-3`.
