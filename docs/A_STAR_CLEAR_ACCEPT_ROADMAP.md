# A* Clear Accept Research Roadmap — Post-Debate Synthesis (`GECCO 2027` & `ICML/NeurIPS/ICLR`)

> **Multi-Agent Debate Provenance (2026-12-29):**
> - **Round 1 & Round 2 — Astra 6.3 (`gpt-6.3-astra` via `codex`):** [r1_astra63_clean.md](file:///home/tuantb/gecco2027/docs/debates/r1_astra63_clean.md) (`29.7 KB`), [r2_astra63_clean.md](file:///home/tuantb/gecco2027/docs/debates/r2_astra63_clean.md) (`37.8 KB`).
> - **Round 1 & Round 2 — Gemini Hydrogen High (`gemini-4-hydrogen-high` via `agy`, fallback for Claude Opus):** [r1_hydrogen.md](file:///home/tuantb/gecco2027/docs/debates/r1_hydrogen.md) (`20.7 KB`), [r2_hydrogen_rebuttal.md](file:///home/tuantb/gecco2027/docs/debates/r2_hydrogen_rebuttal.md) (`18.3 KB`).
> - **Claude Opus Availability Disclosure:** Live tests confirmed `claude-opus-5-5-{low,high}` via `agy` timed out returning `0` tokens (third-party quota block), and standalone `claude` CLI returned `OAuth session expired`. *To add a live Claude Opus pass later, re-authenticate `claude` CLI (`claude login`) or wait for third-party quota reset.*
> - **Shared Context Brief:** [context_brief.md](file:///home/tuantb/gecco2027/docs/debates/context_brief.md).

---

## 1. Emergency Discovery: 4 Code & Framing Defects Found by Audit

Before running **ANY** new experiment or submitting the current `paper/main.pdf`, Astra 6.3's direct audit of `src/pilots/idea_d/dllm_backend.py` and `output/paper_d2/v3_fp16/confirmatory_results.json` uncovered **four urgent defects**:

| # | Location | Defect Found | Mandatory Fix |
|---:|---|---|---|
| **1** | `dllm_backend.py` (`L326–339`) | **`OSE` mismatch:** code adds Gumbel noise to *confidence scores* (`s_i = p_i + τ·G_i`). Published OSE (`arXiv:2612.30508`, Eq. 1) perturbs *negative ordinal ranks* (`s_i = -rank_i + λ·G_i`). | Implement true rank-based OSE with tuned `λ` scale; rename old runs to *score-noise sampling*. |
| **2** | `dllm_backend.py` (`L515–522`) | **`ReMDM` never remasks:** `r_max = max(0, T_rem - M_masked)` stays **`0`** throughout both `64/20` and `128/32` schedules (`0` tokens ever remasked!). | Implement real backward remasking (`arXiv:2503.00307`) and log `realized_remask_count > 0`. |
| **3** | `dllm_backend.py` (`L656–666`) | **`EB-Sampler` mismatch:** code checks cumulative entropy sum with forced min-commit instead of published `sum(H) - max(H) <= γ` (`arXiv:2505.24857`, Eq. 2). | Implement published Eq. 2 criterion and explicitly label any fixed-NFE cap. |
| **4** | `confirmatory_results.json` | **Static `M=48` is NOT non-enumerable & overlaps 75% with `k-DPP`:** `C(48,4)=194,580` exhaustively scans in **`5.6 CPU seconds`**; exact Vote-first selection (`[0,11,27,28]` LLaDA, `[8,10,15,41]` Dream) beats `MO-Knee` on Vote (`68.0/56.7` vs `66.0/54.7`). Worse, `MO` vs `k-DPP` pick **3/4 identical policies** on both backbones (`[7,8,27,38]` vs `[7,8,27,39]`; `[1,7,8,45]` vs `[1,7,8,46]`). | Drop the "non-enumerable `M=48`" headline and stop treating static discrete team selection as the main evolutionary vehicle. |

---

## 2. Brutal Root-Cause Diagnosis

> **The current paper proves Claims (1) and (2) well, but NOT Claim (3):**
> 1. Unmasking order strongly affects dLLM reasoning *(STRONG)*
> 2. Complementary decoding policies beat single/fixed-temp sampling *(PROMISING — must re-verify after fixing OSE/ReMDM/EB!)*
> 3. **Evolution discovers better complementary teams than non-EA selectors *(WEAK on static `M=24/48`)* **

Increasing `N` alone **cannot** rescue a paper where `MO-EvoTeam` and `k-DPP` pick **75% identical teams**!

---

## 3. Round-2 Head-to-Head Comparison & Converged Winner

Both Astra 6.3 and Gemini Hydrogen independently converged on **a tightly constrained hybrid architecture (`EvoStrata`)** — combining **Hydrogen's time-varying schedule heterogeneity + uncertainty-only step-0 routing** with **Astra's balanced marginal-preserving stratification + rigorous non-EA optimizer tournament**:

| Criterion | Pure `D1` (Continuous Search) | Pure `D2` (Domain Router) | Pure `D3` (Coupled Streams) | Pure `EvoSched-Router` (Hyd R1) | Pure `Stratified Order` (Astra R1) | **Converged Hybrid: `EvoStrata`** |
|---|---|---|---|---|---|---|
| **A* Novelty** | High | Medium | Very High | High (7.5) | High (8.5) | **Highest (9.0)** |
| **Theoretical Rigor** | Low | Low | Hard | Weak (5.0)* | Strong (9.0) | **Strong (9.0)** |
| **EA Irreplaceability** | Medium | Low | High | Overstated (6.0)* | Weak (5.5) | **Testable & Falsifiable (7.0)** |
| **Win vs Baselines** | Risky | Overfits† | High upside | High (8.0) | Low-Med (5.5) | **Strong (7.5)** |
| **B200 Feasibility** | Poor (10–20h+) | Good | Poor (40h+) | Tight (6.0) | Great (9.0) | **Great (8.5, ~10–14h)** |
| **27-Day GECCO Safety** | Low | Medium | Very Low | Medium (5.0) | Good (7.5) | **Best (8.0)** |

*\*Astra R2 caught a concrete counterexample in Hydrogen's draft Theorem 2 (`W_13=0` does NOT imply `Pass@2=1-ε(1-p)` when failures overlap on distinct wrong answers) and noted `C(72,4)=1.03M` is still enumerable (~30s CPU). †Astra R1 verified domain-specific exact selection jumped `+11.4 pp` on Dream dev but **lost `-4.0 pp` on holdout (`56.7% → 52.7%`)**!*

---

## 4. Exact Winning Architecture: **`EvoStrata`**

1. **Preregistered `4 × 4` Time-Varying Schedule Bank (No Adaptive GPU Leakage!):**
   - **4 Position-Ranking Rules:** (1) `confidence`, (2) `top-2 margin`, (3) `neg_entropy`, (4) **temporal `neg_entropy → margin` transition** (normalized scores across denoising step $t$).
   - **4 Rank-Based Noise Schedules** (using published rank-based Plackett–Luce $s_i(t) = -\operatorname{rank}_t(i) + \lambda(t) G_i$): (1) constant $\lambda{=}0.5$, (2) constant $\lambda{=}4.0$, (3) linear cooling $4.0{\to}0.5$, (4) linear heating $0.5{\to}4.0$.
2. **Uncertainty-Only Depth-$\le 2$ Contextual Partition Tree ($L \le 4$, $n_{\min} \ge 48$):**
   - Strictly **4 model-internal step-0 features** (NO prompt length, NO digit/punct shortcuts, audited against `Domain-ID-Only` & `Permuted-Features`):
     `mean_entropy`, `entropy_std`, `mean_margin`, `left_right_entropy_imbalance`.
   - Each leaf outputs a **balanced `4 × 4` partition** of the 16 schedules (`4` strata of `4` schedules). At inference time, sample `1` schedule uniformly per stratum (randomly permuted across trajectories) → **exact conditional marginal preservation** against $P_{\mathrm{mix}}(Y|x) = \frac{1}{16}\sum_{m=1}^{16} P_m(Y|x)$, preserving weak `Pass@4` dominance over i.i.d. draws from $P_{\mathrm{mix}}$!
3. **Direct Deployment Objectives + Honest Optimizer Tournament:**
   - Optimize $(\widehat{\mathrm{Pass}@4},\, \widehat{\mathrm{Vote}@4},\, -\#\mathrm{splits})$ via balanced-swap **NSGA-II** (`pop=64, gen=64, 10 seeds`), picking highest inner-val Pass within `1 pp` of best inner-val Vote (tie-break: simplicity).
   - *Cut:* `SQD`, `SoftPass`, `SmoothVote` proxies, `MBPP`, `MaskCross` headline, adaptive GPU schedule breeding, and premature 4-model confirmation.
   - *Compare head-to-head at matched `256 / 1,024 / 4,096` objective evals against:* Random balanced partitions, Row/Col stratification, **Exhaustive static balanced partition** (`2.6M` or exact leaf), **Greedy CART + exact leaf opt**, **Multi-start pair-swap local search**, **Matched-budget `Random-Pareto`**, **Logistic contextual router**, **`k-DPP`**, **`GDiv`**, **Exhaustive unrestricted 4-schedule team**, **Repaired `OSE-Tuned`**, **Repaired `ReMDM`**, and **Repaired `EB-Sampler`**.
   - *(Note: `CMA-ES` is itself an evolutionary algorithm — never count it as a "non-EA" comparator!)*

---

## 5. Exact `1× B200` Experimental Blueprint & `27-Day` Schedule (`GECCO 2027`)

- **Checkpoints (2 primary for clean power within 27 days):** `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B` *(reserve `LLaDA2.0-mini` & `SDAR-8B-Chat-b32` for the ICML/NeurIPS/ICLR follow-up unless throughput allows!).*
- **Harder Real Benchmarks (drop `4×4 Sudoku` & `Countdown-3` to Section 2 diagnostic):**
  - **Dev (`240/model`):** `80` `GSM8K` + `80` `Countdown-4` + `80` disjoint `MATH` train items.
  - **Locked Fresh Online Confirmatory (`1,600` unique prompts total, stratified 1 model/prompt, `3` fresh decoding replicates each):** `600` `GSM8K`, `500` `Countdown-4`, `500` `MATH-500`.
- **Total GPU Budget (`~246k` trajectories):** **`~10–18 hours` on 1× B200** (depending on `MATH` generation length):
  - Dev extraction (`2×240×16×4`): `30,720`
  - Repaired sampler tuning (`480×10×4`): `19,200`
  - Locked online confirmation (`1,600×10×3×4`): `192,000`
  - Correctness & parity checks: `4,096`
- **Primary Endpoint & Holm Family (`m=4`, `FWER α=0.05`):** Pooled `Pass@4` vs (1) identical i.i.d. mixture, (2) strongest fixed partition, (3) strongest non-EA contextual optimizer, and (4) repaired `OSE-Tuned`. (`Vote@4`, `ReMDM`, `EB-Sampler`, `k-DPP`, `GDiv`, per-model splits = secondary.)

### Strict 5-Day Go/No-Go Gates (Dec 30 – Jan 3)
| Date | Hard Gate | Action If Failed |
|---|---|---|
| **Dec 30 (Day 1)** | Fix `OSE` (rank-based), `ReMDM` (realized remasks `>0`), `EB` (Eq. 2); zero NaNs; projected runtime `≤24h`. | Do not proceed until fixed. |
| **Dec 31 (Day 2)** | Both models show usable accuracy, `≤10%` truncation, real schedule heterogeneity. | Adjust `gen_len`/`steps` before freezing. |
| **Jan 1 (Day 3)** | Nested OOF `Pass@4` gain **`≥ +3.0 pp`** over i.i.d. mixture, positive on both models, `Vote` drop `≤ 1.0 pp`. | Kill stratification headline. |
| **Jan 2 (Day 4)** | Contextual partition beats strongest fixed partition by **`≥ +2.0 pp`** *within-domain* (beats `Domain-ID-Only`). | Drop router; keep static schedule teams. |
| **Jan 3 (Day 5)** | EA beats strongest matched-budget non-EA optimizer by **`≥ +2.0 pp`** OR **`≥ 2×` faster** in `≥ 8/10` seeds; simulated power `≥ 80%`. | Drop evolutionary-superiority claim honestly before confirmation! |

### Remaining Schedule to GECCO 2027
- **Week 1 (Dec 30 – Jan 5):** Baseline fixes, `16`-schedule bank, dev extraction, nested CV & optimizer tournament.
- **Week 2 (Jan 6 – Jan 12):** Lock configs, run `192k` fresh online confirmation, latency/stochasticity audit.
- **Week 3 (Jan 13 – Jan 19):** Stats, proofs, figures, full rewrite, adversarial review, **Abstract submitted Jan 18**.
- **Week 4 (Jan 20 – Jan 25):** Clean-room artifact audit, claim calibration, **Full Paper submitted Jan 25**.

---

## 6. Clean Separation: `ICML / NeurIPS / ICLR` Follow-Up Track

Reserve the larger ML-conference breakthrough for a distinct second paper:
> **"How far can dependent sampling push inference-time scaling while preserving a strong pretrained dLLM's exact marginal distribution?"**
- Full-horizon **continuous multi-step noise-space stratification** & **randomized QMC** vs antithetic sampling.
- **D3 mid-denoising coupled swarm interaction** (disagreement gating + selective remasking + particle resampling under matched wall-clock/KV-cache budgets).
- All **4 local dLLM families** (`LLaDA-8B`, `Dream-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`), `K ∈ {2,4,8,16}`, and **executable code benchmarks** (`MBPP` / `HumanEval` / `LiveCodeBench`).
