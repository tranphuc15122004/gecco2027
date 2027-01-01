# LNDI Prob-Phase Plan v2.1 Remediation (Post-Set B Run & Codex Astra 6.3 Audit)

## 1. Preserved Original Plan v2 Result (4× B200, Set B, `offset=0`)

- **Pipeline status:** Step 0 `PASS` (`8.85s`); Step 1 exited cleanly (`rc=0`, ~23.5 min) with **`GATE 1 = INCONCLUSIVE (0/2 passed)`** (archived as `b200_lndi_step1_INCONCLUSIVE_results.tar.gz`).
- **Exact Set B empirical summary (`60` goals × `8` eps, `bridge_2eta_violations=0` on both envs):**
  - **`Push-T` (`1089` primary pairs, `757` nominal reversals):**
    - `d_in_p5`: `0/264` joint LNDI (`[0.0, 0.053]`), `3/264` confirmed rev; `d_in` matched excess `+0.035 [-0.047, +0.115]`.
    - `d_obs` (`visual + proprio`, excluding `d_act`): `d0 = 0.357` vs `d9 = 0.081` (**4.4×**); tight-matched (`caliper=0.5` on `phys_sep + min_m + progress_mean`) `129/139` matched, **`+0.124 [+0.018, +0.221]`** (residual `smd_post: phys_sep=-0.327, min_m=+0.220, progress=-0.138`); standardized logistic coefs: **`d_pro=-0.486`**, `d_vis=+0.089`, `min_m=-0.412`, `progress=-0.323`, `phys_sep=-0.077`. High-margin (`min_m>=0.20`): `0.357 (n=14)` vs `0.086 (n=187)`.
    - All-prefix `0.08` replay diagnostics (`n=170`): median `phys_ok=0.300`, `near_ok=0.388`, `wm_fail=0.425`, `max joint_ok=0.275`.
  - **`Wall` (`868` primary pairs, `757` nominal reversals):**
    - `d_obs == d_in` (`num_hist=1`): `0/268` joint LNDI (`[0.0, 0.0495]`), `0/268` confirmed rev.
    - `d_obs` decile curve: `d0 = 0.658`, `d1 = 0.379`, ..., `d7–d9 = 0.017–0.033`; strata `p5`: primary `120/164 (0.732)`, `sens_h5 35/43 (0.814)`, `ood_shifted 84/94 (0.894)`, `p1_tail 11/12 (0.917)`.
    - Collinearity: `corr(d_obs, phys_sep) = +0.940`, `corr(d_pro, phys_sep) = +0.997`. Matched excess drops `118–140/164` pairs (`-0.042 [-0.227, +0.133]`). High-margin (`min_m>=0.20`): `0.633 (n=49)` vs `0.154 (n=506)`.
    - All-prefix `0.08` replay diagnostics (`n=164`): median `phys_ok=0.125`, `near_ok=0.075`, `wm_fail=0.775`, `max joint_ok=0.050`.

## 2. Key Issues Identified & Codex (`gpt-6.3-astra`) Review Fixes

1. **All-prefix `0.08` perturbation replaced with shared outcome-blind last-block helper (`src/lndi_diag/perturbation.py`):**
   - `calibrate_local_perturbation_sigma` runs strictly outcome-blind on `B_cal` over `{0.005, 0.010, 0.015, 0.020}` using physical displacement ratio (`<= 0.15`) and clip rate (`<= 0.05`).
   - `confirm_pair_local_perturbations` verifies zero-noise replay parity first, perturbs only `prefix_actions[-1]` independently per side, and logs `confirmed_phys`, `confirmed_near_rev_obs`, `confirmed_joint_obs` (+ `p10` and `d_in` sensitivities) from identical draws. Shared by both Step 1 and Step 3A.
2. **Primary proximity switched from `d_in` to `d_obs` (`d_in` retained as mandatory sensitivity):**
   - Union census (`p5_obs | p5_in`) preserved with `inclusion_prob = 1.0`; remaining controls sampled across `dec_obs`.
   - Strict estimand requires nominal proximity, nominal physical reversal, nominal strict WM failure, AND confirmed joint persistence.
   - Step 2A (`confirmed_near_rev_obs`) and Step 2B (`d_obs_p5` proximity exposure) aligned with Step 1.
3. **Unified Gate 1 with design-weighted overlap weighting (NO env-specific escape clauses):**
   - Primary controlled excess: `overlap_weighted_excess_and_ci` adjusting for `phys_sep`, `min_m`, `progress_mean`, `block_t`, `actual_collision_either`, `clearance_mean`, and `witness_collision_any` (with quadratic terms for `phys_sep`, `min_m`), full-refit goal-clustered bootstrap, overlap retention `>= 0.70`, `min_goals >= 20`, `ESS >= 25`, `max|SMD| <= 0.10`.
   - Explicit verdicts: `PASS`, `INSUFFICIENT_OVERLAP`, `UNDERPOWERED`, `INCONCLUSIVE`, `STOP`.
   - Witness rollout instrumentation (`witness_collision_any`, `witness_collision_diff`, `witness_min_clearance`) and decomposed `physical_state_components` test the Wall collision/doorway geometry hypothesis directly.
   - Optional `--allow-proximity-qualified` flag lets Step 2/3 run on Set B envs labeled `PROXIMITY_RISK_UNIDENTIFIED_EXCESS` (never on `STOP`/`UNDERPOWERED`/`INCONCLUSIVE` or failed integrity) with explicit qualification tags in every report.
4. **Downstream Step 2 & Step 3 hardening:**
   - **Step 2A:** rematches physically confirmed non-near reversals with standardized calipers and reports matched `near_rev - ctrl` regret contrast.
   - **Step 2B:** computes matched specificity contrast `(S3 - S1) - (S4_ovr - S4_base)` alongside Arm 2 stronger-search comparator; aligns episode-weighted bootstrap and sign-flip estimands; logs `goal_seeds_used` for master Set C audit.
   - **Step 2C:** goal-balanced round-robin selection, symmetric common `(first_block x cont_bank)` evaluation on both sides, unbiased ratio-of-aggregates regret reduction CI, and strict `incomplete_adam_runs == 0`.
   - **Step 3A:** 4 explicit goal-balanced cohorts (`near_rev_wm_fail`, `near_rev_wm_ok`, `far_rev_phys`, `non_rev_ctrl`) using shared local perturbation helper.
   - **Step 3B:** nested factorial modality probes (`M0_ha_only`, `M1_z_pro`, `M2_z_vis`, `T1_grid`, `M4_raw_pro`, `M5_raw_vis`, `M6_raw_vp_zha`, `T2_rgb`, `T3_*`, `T4_full_state`), Holm-Bonferroni multiplicity correction, cohort-stratified both-sides-correct reversal pair accuracy, and cautious descriptive attribution labels.

## 3. P-Hacking Prevention & Set C Governance

- Rerunning `PREV_GOAL_OFFSET=0` (`60` goals) is strictly **exploratory development validation**.
- For a **frozen confirmatory replication inside Set B**, run with **`PREV_GOAL_OFFSET=800`** (allocates strictly disjoint `B_prev` slices `[800..1599]`, zero overlap with `[0..799]`).
- **`Set C (30000..39999)` remains STRICTLY LOCKED** and audited from actual manifests across Steps 1, 2B, and 3 in `prob_phase_master_report.json`.
