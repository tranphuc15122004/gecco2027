# Paper 2 (`Twin-QD`) — Experimental Protocol, Baselines & Parallel Execution Plan

---

## 1. Environments, Checkpoints & Explicit Download/Integration Gate

*Important Transparency Flag:* None of the visual JEPA/world-model checkpoints are currently cached in `/workspace/storage-shared/nlp/users/phuctd8/models/` (which holds dLLMs/LLMs/BGE-M3). Because the user has **ample compute for two parallel tracks**, Paper 2 starts immediately with a **16-hour environment/checkpoint bring-up & compatibility gate** (under `torch 2.15.0+cu132`, Blackwell `cc=10.0`, isolated venv separate from `diffu_venv`!).

| Priority | World Model & Citation | Environments | Actual Official Interface (`2411.04983` Table 11) | Gate Role |
|---|---|---|---|---|
| **Primary (Initial Gate!)** | **`DINO-WM`** (`arXiv:2411.04983`, ICML 2025) | `Push-T`, `PointMaze`, `Wall` | **`Push-T/PointMaze`: `k=3, frameskip=5`; `Wall`: `k=1, frameskip=5`** (official checkpoints!) | Core Stage-1 atlas + Stage-2 planning |
| **Separate Gate** | **`DINO-WM` / `DDP-WM` Rope** | `Rope` (deformable) | **`k=1, frameskip=1`**, PyFleX dep., Chamfer metric, residual sim nondeterminism! | Optional non-rigid extension *(does NOT block Push-T/Wall!)* |
| **Secondary Contract** | **`LeWM` (`2603.19312`) / `Tunnel Room` (`2612.42557`)** | `TwoRoom`, `Cube`, `Tunnel Room` | Own obs/action/norm/inv-dynamics checkpoints — **separate bring-up contract!** | Direct tie-in to Dec-2026 cue/action papers |
| **Stretch Contract** | **`V-JEPA 2-AC`** (`arXiv:2506.09985`) | Tabletop manipulation | 7D end-effector state/action; requires compatible resettable simulator | Defer until independent sim gate passes |

**Strict Three-Way Split + Pretraining Overlap Disclosure (Zero Contamination!):**
- `Set A (Discovery Train)`: Reset seeds / layouts used **strictly** for Stage-1 mining & training $R_{\text{twin}}$.
- `Set B (Validation / Pilot)`: Disjoint seeds/layouts used for **ALL pilot Go/No-Go decisions**, scalar tuning ($\beta, \lambda_{\text{lat}}, \lambda_{\text{pred}}$), and `ε_stall` calibration.
- `Set C (Locked Test — NEVER Touched During Pilot!)`: Single preregistered final evaluation after freezing architecture, thresholds, PCA transform, baselines, budgets & checkpoints! **Distinguish *reset generalization* (e.g., standard `Push-T` has no varying wall layout!) from *layout generalization* (`Wall`/`PointMaze`)** and disclose any overlap with the frozen WM's original pretraining dataset.

---

## 2. Complete Killer Baseline Matrix (Separate Compute Accounting!)

**Mandatory Accounting Columns (NEVER conflate!):**
(1) Primitive simulator transitions, (2) Resets & restores, (3) Actual cache-adjusted ViT frame encodings, (4) Batch-adjusted latent predictor transitions & backward passes, (5) Synchronized wall-clock GPU+CPU seconds *(charging rejected candidates, preprocessing, head training, confirmation & recovery replans!)*.

### Table 1 — Stage-1 Witness Discovery Tournament (Matched Atomic 4-Continuation Interactions & ViT Encodings)
| Baseline | Purpose |
|---|---|
| **Natural Trajectory Pairs (`10k–50k` random rollouts)** | Establishes natural $d_0 / J$ prevalence (separate from evolved rarity!) |
| **`Natural NN Retrieval + Action Opt`** | Kills half of coevolution if real states already supply all twins! |
| **`Random / Sobol` Paired Search** | Zero-guidance lower bound |
| **`Joint CEM` & `Mixture CEM`** | Standard unimodal / multimodal baselines |
| **`Alternating Best-Response CMA-ES`** | **Toughest non-coevolutionary killer!** |
| **`Single-Pop CMA-MAE` & `Mutation-Only Coev` & `History-Free Coev`** | Ablations proving 2-pop coevolution + Hall-of-Fame anti-cycling matter |

### Table 2 — Stage-2 Closed-Loop Planning on Locked `Set C` (Matched Predictor Budget & Wall-Clock)
| Baseline | Purpose |
|---|---|
| **`GD` (Adam through predictor)** | Standard gradient-based latent planner |
| **`CEM` + `Rate-Matched CEM` (`2611.41001`)** | Mandatory search-distribution control (`1` decision per block!) |
| **`Round-Trip Penalty` (`2611.27124`), `EKR` (`2611.22470`), & Tuned Composite** | Strongest Dec-2026 baselines individually *and* combined! |
| **`Nominal CMA-MAE` (clean baseline!)** | Cleanly isolates `R_twin` and switching! |
| **`Nominal CMA-MAE + R_twin`, `Nominal CMA-MAE + Switching`, `CEM + R_twin`** | Full factorial component ablations! |
| **`Nominal CMA-MAE + Ungrounded Residual Noise (Σ_err)`** | Empirical test of Prop 1 (grounded vs. ungrounded!) |
| **`R_twin (Random-Mined Failures)`** | Matched-label-budget control proving *coevolutionary* mining beats random failure mining! |
| **`Equal-Budget Random Restart` & `Warm-Start MPC`** | Tests whether waypoint corridor switching beats simple restarts |
| **`DSSF` (`2612.42044`, if compatible)** | Representation-construction baseline |
| **Cross-Planner Replay (`2611.41001`)** | Tests whether witnesses break `CEM`, `GD`, and `CMA-ES` alike *(optimizer-robust failure, not sole encoder proof!)* |

---

## 3. Concrete 48-Hour Go/No-Go Pilot (Uses `Set B` ONLY — Never Touches `Set C`!)

*(Atomic Unit Definition: `1` interaction = `4` physical continuations `(h1,u), (h1,v), (h2,u), (h2,v)`. Budget = **`5,000` atomic interactions/method = `20,000` continuations/method = `80,000` continuations total**, split `50% Push-T / 50% Wall`. For `Twin-QD` with `n_p = 8` partners, `5,000` interactions divide **explicitly across BOTH populations**: `312` complete A-candidate evals + `313` complete B-candidate evals = `625` total 8-partner evals, assuming zero cache reuse!)*

| Window | Exact Tasks | Hard Check |
|---|---|---|
| **H 0–16** | Create isolated `jepa_venv` (do NOT touch `diffu_venv` or `textsum`!); download official `DINO-WM` **`Push-T`, `PointMaze`, `Wall`** (`Rope` deferred to separate gate!); verify deterministic resets, frameskip `5`, rate-matched CEM reproduction & **measure true atomic interactions/sec**. | Hard stop if `Push-T`/`Wall` fail past Hour 16 |
| **H 16–24** | Collect `10,000` natural trajectory pairs (`k=3/1`) per env; calibrate conditional 5th-pct $d_0$, return min-max `[0,1]`, and predicted margin scale $\epsilon_{\text{pred}}$. | All thresholds locked before search |
| **H 24–40** | **Discovery Pilot (`80,000` continuations = `20,000` atomic interactions total):** `Twin-QD Coev` (`312 A + 313 B` evals), `Joint CEM`, `Alternating Best-Response CMA-ES`, `Natural NN Retrieval` (`5,000` interactions each across `Push-T` & `Wall`). | Distinct robust witness counts at matched cost |
| **H 40–48** | 20-perturbation replay + independent fresh reconfirmation + $\mathcal{R}_{\text{shared}} / \mathcal{R}_{\text{first}}$ regret challengers + fit pilot $R_{\text{twin}}$ (and random-mined control) on `Set A` + exploratory throughput/variance check on **`Set B`** (`50` eps — **ZERO `Set C` access!**). | **GO / NO-GO Report** |

### Hard Numerical Kill Thresholds & Pilot Scope Clarification (Fixed P0.3 & N4!)
*(Honest power note: `Set B` 50-ep check is **exploratory only** for throughput, witness survival, and variance estimation; full confirmatory `Set C` needs `≥ 250–626` independent reset/layout pairs — never treat `100` repeated layouts × `5` seeds as `500` independent layouts! History-control gates run in Stage 2, not claimed in this pilot.)*
1. **Witness Existence Gate:** Fewer than **`20` distinct hard-predicate witnesses** survive **independent fresh perturbation reconfirmation** (both signed margins `γ ≥ 0.10`, $\min \hat{m}_i \le \epsilon_{\text{pred}}$, $d_0 \le \tau_0$, **numerical open-loop $\mathcal{R}_{\text{shared}} \ge 0.08$ AND closed-loop $\mathcal{R}_{\text{first}} \ge 0.05$** after multi-start challenger!).
2. **Coevolution Gate:** `Twin-QD` Coevolution discovers **`< 2.0×`** as many distinct confirmed witnesses as `Alternating Best-Response CMA-ES` / `Natural NN Retrieval` at matched atomic interactions & ViT encodings.
3. **Exploratory `Set B` Sizing Check:** Verify `R_twin` training stability, non-degenerate calibration, and positive directional delta vs. `Nominal CMA-MAE` to size powered `Set C` confirmation.

---

## 4. Realistic Parallel Multi-Week Schedule (Target: `NeurIPS` / `ICLR` / `ICML 2028`!)

*(Explicit schedule note: `ICML 2027` deadline is `Jan 22` — too early for a powered two-stage JEPA atlas + confirmation! Target the next 8-page/9-page ML cycle cleanly with zero rushing.)*

| Phase | Dates | Focus | Compute Isolation |
|---|---|---|---|
| **Bring-Up & Pilot** | `Dec 29 – Jan 2` | `jepa_venv`, official `DINO-WM` (`Push-T`, `PointMaze`, `Wall`), 48h `Set B` pilot | Separate GPU/node from Paper 1 (`Alibi-GP`) — zero `diffu_venv` conflict! |
| **Stage-1 Full Atlas** | `Jan 3 – Jan 22` | Full coevolution vs 6 baselines (`5` seeds), minimal pruning, $\mathcal{R}_{\text{shared}}/\mathcal{R}_{\text{first}}$ challengers, `Rope` separate gate | Budgeted from measured pilot rate |
| **Stage-2 Powered `Set C` + Secondary Models** | `Jan 23 – Feb 20` | Preregistered `Set C` (`≥250` independent pairs/env, layout-clustered CIs) + `LeWM`/`Tunnel Room` + optional `V-JEPA 2-AC` + 4-condition history controls | Separate GPU allocation |
| **Writing & Blind Review** | `Feb 21 – Mar 15` | 8-page portable core + full appendix, visual witness galleries, adversarial review, artifact release | Target `NeurIPS` / `ICLR` / `ICML 2028` |
