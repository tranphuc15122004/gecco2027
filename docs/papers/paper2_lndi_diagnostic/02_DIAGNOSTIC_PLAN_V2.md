# LNDI — Upgraded Problem-First Diagnostic Plan v2

> **Date:** `2027-01-01`
> **Authorization State:** **REVISE → GO for Step 0 + Step 1 (50-pair timing benchmark first) ONLY.** Steps 2 and 3 remain strictly gated on preceding PASS criteria. `Twin-QD`, coevolution, and `R_twin` remain **paused**.
> **Supersedes:** Earlier informal 3-step draft reviewed by Codex Astra 6.3 on `2027-01-01` ([03_ASTRA63_AUDIT_20270101.md](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/03_ASTRA63_AUDIT_20270101.md)).
> **Split Guardrail:** All work runs on preallocated disjoint blocks inside **`Set B` (`20000..29999`)**. **`Set C` (`30000..39999`) stays strictly LOCKED.**

---

## 1. Astra 6.3 Audit Closure Traceability (`P0.1–P0.7`, `P1.1–P1.6`, `P2`)

| ID | Issue Identified by Astra 6.3 | Concrete Resolution in Plan v2 |
|---|---|---|
| **P0.1** | Undefined natural-pair population; `Push-T` renders goal overlay into every frame (`pusht_env.py:609–622`), breaking cross-goal k-NN | **Shared goals & layouts assigned prospectively before collection** (Step 1A). Retrospective goal relabeling separated as counterfactual only. |
| **P0.2** | `d_0` omits historical action embeddings actually passed to `predictor` (`env_adapter.py:636–659`) | Report 3 separate metrics: $d_{\text{obs}}$, $d_{\text{in}}$ (incl. historical actions), and functional score distance $\eta$. Retrieval weights frozen separately from planning weights. |
| **P0.3** | Reversal $\neq$ incompatible decisions; weak CMA regret budget (`~9 × 7`) | Pool `128` plans + CEM plans; evaluate `≥ 32 × 32` for Step 2A + `2×` budget convergence check on `25%` subset; report **finite-library / menu-relative** $\mathcal{R}_{\text{shared}}, \mathcal{R}_{\text{first}}$. |
| **P0.4** | `Wall` training data is strictly `(32, 30)` (`wall_single.zip`), while adapter shifted `28..40` AND used `door_space // 2` instead of full `door_space = 4` | Fix doorway validity in Step 0; use **`(32, 30)` as primary** (shifted layouts secondary OOD); stratify `Wall` by collision vs non-collision regime. |
| **P0.5** | `Push-T` has 3 incompatible objectives (`eval_state` vs coverage vs terminal IoU); `load_state()` resets pymunk contact solver | Primary episode outcome = **benchmark success**; dense utility = normalized benchmark error; `IoU` strictly secondary. Verify 100 uninterrupted-vs-restored trajectories; use continuous execution for primary MPC. |
| **P0.6** | Outcome-dependent failure selection; Prop 1 overreach; wrong Step 2C metric | Freeze exposure definition prospectively + 4-way fork intervention (Step 2B). Use finite-library $2\eta$ bridge; compare **realized regret** $V_i - Q_i(b_\pi)$ across planners (Step 2C). |
| **P0.7** | Circular T0 ladder (WM-blind only); non-binary varying `(u,v)` probe; canonical order leakage; misnamed "oracle ceiling" | Include **correctly predicted reversals + controls** in Step 3. Use **antisymmetric preference probe** $\operatorname{sign}[f(x,g,u)-f(x,g,v)]$ with randomized order + `(g,u,v)` leakage control. Rename oracle to $\Delta J_{\text{intervention}}$. |
| **P1.1** | `PointMaze` unsupported (`env_adapter.py:210–211`), missing local normalized dataset, 25 MuJoCo ticks/WM step | Explicit Step-0 compatibility gate (headless RGB, normalization, restore, forward parity). Drop cleanly if any check fails. |
| **P1.2** | Loose blindness accepted `3,172/3,200` evals & `70/72` reversals on B200 | Decompose WM ranking failure into **confident inversion**, **wrong sign**, **ambiguity**, and **correctly discriminated**. |
| **P1.3** | k-NN sampling cannot estimate full decile curve; reused histories break Wilson CI | Evaluate all eligible `p5` pairs **plus `60` random controls per distance decile**; retain inclusion probabilities; **bootstrap whole goal groups**. |
| **P1.4** | Existing adapter blocks gradients (`NumPy`, `inference_mode`, detached outputs) | Build validated differentiable, **block-tied `Adam`** planner before Step 2C; match bounds, inputs, objective, and horizon. |
| **P1.5** | `5% × 300–500` gives only `15–25` positives (underpowered for Step 3) | Separate enriched Step-3 cohort targeting **`≥ 200` confirmed reversals + `≥ 200` matched controls**. |
| **P1.6** | `splits.py` allows cross-call seed overlap | Preallocate strictly disjoint seed sub-ranges inside `Set B` for Calibration / Step 1 / Step 2 / Step 3. |
| **P2** | ViT-S/14 receives `196×196` (`14×14` token grid); rounded-state caching; archive-free reporting | Document `196×196` grid accurately; disable rounded-state latent caching during confirmation; report unique histories/pairs/goals/episodes + harm rates + negative results. |

---

## 2. Step 0 — Prerequisite Validation & Code Parity (`1–3h` B200)

**No prevalence or impact numbers may be collected until Step 0 passes all 5 checks:**

1. **Disjoint `Set B` Seed Partition (Fixing P1.6):**
   - `B_cal`: Calibration (`20` goals) — e.g. `20000..20999`
   - `B_prev`: Step 1 Prevalence (`60` goals) — e.g. `21000..22999`
   - `B_int`: Step 2 Prospective Fork Intervention (`≥ 235` eligible goal/episode slots if powered) — e.g. `23000..25999`
   - `B_enrich`: Step 3 Mechanism Enrichment (`≥ 200` reversals + `≥ 200` controls) — e.g. `26000..29999`
   - `Set C` (`30000..39999`): **Strictly locked.** Disable rounded-state latent caching during confirmation.
2. **`Wall` Geometry & Layout Fix (Fixing P0.4):**
   - Fix `env_adapter.py:290–293` to match `wall.py:246–260` and `utils.py:72–77` (`door_space = 4`, NOT `door_space // 2`).
   - Primary layout = training layout **`(x_wall = 32, y_door = 30)`**. Any shifted doorway (`28..40`) is reported strictly as a separate OOD sensitivity stratum.
   - Tag every state as `collision_regime` vs `free_space_regime` (remembering non-collision `Wall` motion is `1/65`-Lipschitz!).
3. **`Push-T` Objective Alignment (Fixing P0.5):**
   - Primary episode outcome: **benchmark success** (`pusht_wrapper.py:57–71`: pos diff `< 20`, angle diff `< π/9`).
   - Primary dense utility $J \in [0, 1]$: normalized benchmark error combining agent/block position and angular error (matching `eval_state`).
   - Prespecified secondary analysis: terminal block-only `IoU` (reported side-by-side so objective mismatch vs aliasing is immediately visible!).
4. **Snapshot vs. Continuous Execution Fidelity (Fixing P0.5):**
   - Verify **100 uninterrupted vs. restored trajectories per environment**, stratified by contact/collision, including multi-block continuations.
   - Primary MPC episodes use **continuous execution**. Whenever `load_state()` diverges beyond tolerance (especially after contact), use **prefix replay** from the episode reset for branching/confirmation.
5. **`PointMaze` Hard Compatibility Gate (Fixing P1.1):**
   - Test: (a) headless RGB rendering, (b) action normalization & clipping (`5` MuJoCo ticks/env step → `25` ticks per `F=5` WM block), (c) full-state restoration (`[x,y,vx,vy]`), (d) checkpoint forward parity (noting upstream `conf/plan_point_maze.yaml:37–41` sets `α = 0` on terminal proprio cost).
   - **Rule:** If any check fails within the Step-0 budget, **drop `PointMaze` cleanly** and proceed with `Push-T` + `Wall`.

---

## 3. Step 1 — Estimate Natural Decision Incompatibility (`7–14h` B200 for `Push-T + Wall`)

> **Mandatory Sub-Gate:** Benchmark the **first 50 pairs** on B200 to measure true ms/transition and wall-clock rate **before** launching the full Step-1 run.

### 1A. Prospective Shared-Goal Collection (`Set B` only)
Per environment:
- **Calibration (`B_cal`):** `20` goals × `8` episodes = `160` episodes → freeze `d_obs` and `d_in` quantiles (`p1`, `p5`, `p10`), plus predicted margin scale `ε_pred`.
- **Prevalence (`B_prev`):** **`60` goals × `8` episodes** = `480` episodes per environment.
  - Shared goal and layout assigned **before** rollout (fixing P0.1!).
  - Independently generated starts compatible with each assigned goal/layout. For `Push-T`, include a **separate stratum** with identical starts and independent planner seeds (and explicitly record differences from official benchmark occupancy).
  - MPC execution: `10` blocks/episode; diagnostic opportunities at **blocks `4–7`** (4 decision points/ep).
  - Initial planning budget: `Rate-Matched CEM` (`1` decision per `F=5` block), `32` candidates × `3` iterations, horizon `3` blocks. Sensitivity check: horizon `5` and increased CEM budget.
  - Log uninterrupted state, executed actions, complete `k`-frame + extended history context, latent tensors (obs + historical action embeddings), candidate banks, predicted scores, and physical outcomes.

### 1B. Independent Stratified Pair Labeling
- Total same-goal, time-matched pair opportunities per env: up to $60 \times \binom{8}{2} \times 4 = 6,720$.
- **Stratified sample (~936 pairs/env):**
  - Evaluate **all eligible `p5` pairs** (~336 under stable calibration),
  - **Plus `60` randomly sampled control pairs per distance decile** (10 deciles = 600 controls).
  - Retain exact **inclusion probabilities** for unbiased curve & prevalence estimation (fixing P1.3!).
- **Common-pool physical labeling (for each pair):**
  1. Run `2` independent `CMA-ES` starts per state (`pop = 8, gen = 4`) → `64` proposals/state (`128` total).
  2. Pool all `128` proposals **with executed `CEM` plans** into one common feasible library $\mathcal{P}$.
  3. Cross-evaluate $\mathcal{P}$ on **both** simulator states and frozen WM (recording $d_{\text{obs}}$, $d_{\text{in}}$, and functional distance $\eta$).
  4. Select physical winners $(u, v)$ strictly **independent of WM predictions**.
  5. Confirm candidate reversals in **two independent batches of `20` perturbations**, requiring **`≥ 16/20` in EACH batch**. Perturb historical actions through each state's own reachable prefix; keep candidate plans fixed; recompute observations, proximity, margins, and WM predictions.

### 1C. Primary Endpoints & Gate 1
Report separately (with **whole-goal-group bootstrap 95% CIs**, preserving episode/pair clustering!):
- $P(\text{physical reversal} \mid d_0)$ across all 10 deciles (and separately for $d_{\text{obs}}$ vs $d_{\text{in}}$),
- $P(\text{WM ranking error} \mid \text{reversal}, d_0)$ split into **confident inversion / wrong sign / ambiguity / correctly discriminated**,
- Persistent joint LNDI incidence (comparing near pairs vs controls matched on physical separation, progress, contact, horizon, and layout).

| Gate 1 Verdict | Exact Quantitative Criterion |
|---|---|
| **PASS → Unlock Step 2** | Persistent near-pair (`p5`) incidence **`≥ 5%`**, whole-goal-clustered lower 95% CI **`> 2%`**, AND measurable excess WM ranking failure over matched controls on **`≥ 2` environments**. |
| **PIVOT** | Frequent physical reversals with accurate WM discrimination (no blindness!), OR effects confined strictly to shifted OOD layouts. |
| **STOP** | Adequately powered upper 95% CI **`< 2%`** across validated environments. |

---

## 4. Step 2 — Establish Operational Impact (`5–12h` B200; Gated on Gate 1 PASS)

### 2A. Finite-Library Alternative-Action Challenge (`R_shared` & `R_first`)
- On **every confirmed near reversal and matched control**:
  - Evaluate **`≥ 32` common first blocks** × **`≥ 32` history-specific continuation candidates per block**.
  - Always include all originally discovered winners and shared-plan challengers.
  - **Convergence Check:** Double both budgets (`64 × 64`) on a random **`25%` subset**; require median regret shift **`< 0.02`** before interpreting severity.
  - Report finite-library $\mathcal{R}_{\text{shared}}$, $\mathcal{R}_{\text{first}}$, and actual executed MPC continuation regret **separately**.

### 2B. Prospective Failure Attribution (4-Way Fork Intervention)
- Freeze the LNDI **exposure definition** *before* inspecting episode outcomes.
- Screen identical decision opportunities across both successful and failed episodes in `B_int`.
- At the **first eligible exposure**, fork execution from the exact same physical prefix into **4 arms**:
  1. **Unmodified `CEM`** (`1×` baseline),
  2. **Stronger WM optimization** (`4× CEM`),
  3. **Simulator-selected first-block override**, then return to ordinary MPC,
  4. **Matched intervention** at a comparable **non-LNDI** state.
- Compute paired episode outcomes with **goal-clustered 95% CIs**. Report overlapping failure factors instead of forcing mutually exclusive labels.
- **Explicit Statistical Power Warning:** At a `15%` trigger rate, `100` episodes yield only ~15 intervention opportunities. Under `30%` paired discordance, detecting a `10` percentage-point improvement at `~80%` power requires **`~235` independent eligible episodes** (before clustering). **Do not interpret an underpowered null as absence of impact.**

### 2C. Cross-Planner Robustness (Testing the Finite-Library $2\eta$ Bridge)
- Compare `4` planners with **`5` optimizer seeds each**, holding action bounds, historical inputs, objective, and horizon strictly identical:
  1. `Rate-Matched CEM` (`1×`),
  2. `Rate-Matched CEM` (`4×`),
  3. `CMA-ES`,
  4. **Validated differentiable, block-tied `Adam`** (fixing P1.4 — no NumPy / `inference_mode` breaks!).
- Primary metric: **realized regret** $V_i - Q_i(b_\pi)$ (never confusing fixed $\mathcal{R}_{\text{first}}$ with optimizer regret!).

### Gate 2 Decision
- **PASS → Unlock Step 3:** Median menu-relative $\mathcal{R}_{\text{first}} \ge 0.08$, positive intervention effect (Arm 3 − Arm 1) with goal-clustered 95% CI **excluding `0`**, AND upper 95% CI of relative regret reduction from stronger search (`4× CEM` / `CMA-ES` / `Adam`) **`< 20%`** on severe pairs.
- **PIVOT:** If stronger planning reliably resolves the failure, pivot toward optimization/planner diagnostics rather than representation aliasing.

---

## 5. Step 3 — Localize the Mechanism (`10–30+h` B200; Gated on Gate 1 & 2 PASS)

### Cohort (`B_enrich`, Fixing P1.5 & P0.7)
- Separate enriched `Set B` cohort targeting **`≥ 200` confirmed reversals + `≥ 200` matched controls** — **explicitly including correctly predicted reversals** (eliminates T0 circularity!).

### Antisymmetric Preference Probes (5 Tiers, Goal/Episode-Grouped Splits)
- Split train/test by **complete goal/episode groups BEFORE generating pairs**.
- Randomize candidate order `(u, v)` with balanced labels. Every tier receives identical candidate `(u, v)` and goal `g` context via an **antisymmetric architecture**:
  $$\hat{y} = \operatorname{sign}\big[f(x, g, u) - f(x, g, v)\big]$$
- Mandatory leakage/capacity controls: **(a) action+goal-only control** `f(g, u)` (detects prior/shortcut leakage!), **(b) swapped candidates**, **(c) matched-capacity nonlinear probes**.

| Tier | Input Information $x$ | Diagnostic Meaning of Gain |
|---|---|---|
| **T0** | Frozen WM scores $\widehat{J}(h, u; g), \widehat{J}(h, v; g)$ | Frozen world model baseline (now non-circular!) |
| **T1** | Full frozen latent context (visual + proprio + **historical actions**) | `T0 → T1`: info preserved in `z` yet unused by $f_\theta$/cost (**Mechanism C**) |
| **T2** | Raw model-window pixels (`k` frames) + proprio + historical actions | `T1 → T2`: consistent with **encoder information loss (Mechanism A)** |
| **T3** | Extended history (`k + Δk` frames + actions) + **4-condition temporal control** (real extra vs repeated current vs within-episode shuffled vs cross-episode matched) | `T2 → T3` (only if real beats all 3 controls, McNemar paired test): **history insufficiency (Mechanism B)** |
| **T4** | Full simulator state (incl. block linear/angular velocities) | Privileged reference ceiling (residual `T3 → T4`: true partial observability) |

### Mandatory Mechanism-C Sub-Decomposition Bridge
Evaluate on every probe item:
$$\text{Predicted endpoint score } \widehat{J}_{\text{pred}} \;\longrightarrow\; \text{Realized endpoint latent score } \widehat{J}_{\text{real}} \;\longrightarrow\; \text{Physical utility } J$$
- Gap `Pred → Realized latent`: **predictor dynamics error ($f_\theta$)**.
- Gap `Realized latent → Physical`: **latent goal-cost misalignment ($\mathrm{Cost}_{\text{WM}}(z_{\text{real}}, z_g)$)**.

### Reporting Rules
- Permit **mixed** and **unresolved** mechanism assignments.
- Report $\Delta J_{\text{intervention}}$ on fresh `Set B` episodes *(never called "oracle ceiling")*.
- Reserve causal language strictly for controlled interventions.
- Only after Step 3 yields a clear mechanistic finding do we **unlock `Set C`** for the final preregistered study and design a targeted Method aligned with the dominant mechanism (A, B, or C).

---

## 6. B200 Compute Planning & Sequential Stopping Policy

Extrapolated from archived B200 ledgers (`103,680` predictor transitions in `124.94s`; Push-T physical transitions `~2.6–5.4 ms` including overhead). Step 1 requires **`~3.65M` physical transitions/env** (`936` pairs × `130` common plans × `2` states × `15` primitive steps):

| Phase | Estimated B200 Budget | Authorization |
|---|---:|---|
| **Step 0** — Env parity, `Wall` fix, `Push-T` objective, `PointMaze` gate | `1–3 h` | **Authorized next** |
| **Step 1 (benchmark)** — First `50` pairs timing check | `~0.5–1 h` | **Authorized after Step 0** |
| **Step 1 (full)** — `Push-T` + `Wall` (`~936` pairs/env) | `7–14 h` | Pending 50-pair rate check |
| **Step 2** — `~100` pairs/env + 4-way fork + cross-planner | `5–12 h` | Gated on **Gate 1 PASS** |
| **Step 3** — `≥ 200` rev + `≥ 200` ctrl + 5-tier probes | `10–30+ h` | Gated on **Gate 1 & 2 PASS** |

*(Reminder: keep `Set C` strictly locked, `Twin-QD`/`R_twin` paused, `diffu_venv` untouched, and `textsum` tmux session untouched.)*
