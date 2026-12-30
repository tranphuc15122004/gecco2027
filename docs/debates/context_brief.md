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
