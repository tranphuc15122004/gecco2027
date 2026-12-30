# Twin-QD — Final Sign-Off Verification (R2)

**Specification Readiness Score: 7/10** *(R1: 4/10)*  
**FINAL SIGN-OFF VERDICT: REVISE**

I reviewed R1 and reread all five updated files in full. I also cross-checked the bibliography against the corresponding arXiv records and relevant proceedings. No files were modified.

The revision substantially improves mathematical correctness, experimental isolation, and baseline fairness. The remaining blockers concern executable definitions, risk supervision, and pilot decision rules. Several can be resolved with small but consequential specification changes.

**Disposition — 5 CLOSED · 13 PARTIAL · 0 OPEN**

File references below use `01`–`04` for the numbered Markdown files and `Bib` for `references_verified.bib`. Line numbers refer to the updated versions.

---

## P0 — Blocking findings

### P0.1 — Mechanism identification · CLOSED

**Evidence — 02:9–15:** “experimentally post-hoc” and “on identical held-out witnesses”.

The four required probes are present. Mechanisms A, B and C correctly distinguish encoder loss, insufficient history and predictor/cost exploitation. The previous assumption of Markov sufficiency has been removed from the formal framework.

### P0.2 — Signed witness definition · PARTIAL

**Evidence — 02:24–32:** “calibrated independently”, “Signed Predicted Blindness”, and “Strict Real-Physics Preference Reversal”.

Both signed-margin inequalities are correct. The witness name, proximity disclaimer and physical normalization families are appropriate. However, the calibration rule for $\epsilon_{\mathrm{pred}}$, environment-specific normalization endpoints and numerical boundaries separating inversion from ambiguity remain unspecified. Freeze these before discovery.

### P0.3 — Shared-action challenger · PARTIAL

**Evidence — 02:35–38:** “First estimate per-history reference values” and “report residual regret conditional on the searched library & budget”.

The minimax-regret objective, independent references, inclusion of $u,v$ and multi-start challenger are correct. However, 04:67 still requires only “non-trivial” regret. R1 explicitly required a numerical threshold. Specify separate acceptance thresholds and optimization budgets for both regret measures.

### P0.4 — First-block incompatibility · CLOSED

**Evidence — 02:40–41:** “first actually committed action block” and “history-specific continuation”.

The revised $Q_i(b)=\max_c J_i(b\oplus c)$ and $\mathcal R_{\mathrm{first}}$ correctly address the MPC objection. Both challengers appear in Algorithm 1, and high-first-block-regret witnesses receive training priority.

### P0.5 — Impossibility proposition · PARTIAL

**Evidence — 02:47–49:** “exact same action distribution” and “requires **simulator-grounded signals**”.

The shared-input indistinguishability argument is valid. Two qualifications remain necessary.

- Require disjoint optimal-action sets, or unique opposing optima. Merely selecting different optimal actions does not exclude a common optimum.
- The proposition establishes the need for additional distinguishing information. Simulator grounding is one possible source. Its necessity does not follow.

### P0.6 — Search fitness versus confirmation · PARTIAL

**Evidence — 03:44–48:** “ALL hard Boolean predicates of Definition 1 hold simultaneously” and “while preserving all hard predicates”.

The continuous-score separation and non-divergence fallback resolve major R1 objections. However, canonicalizing through $m_1\ge m_2$ is insufficient. For example, $(-0.2,-0.4)$ satisfies that ordering while representing the opposite orientation.

Explicitly orient actions to maximize the minimum signed margin, recompute predicted margins consistently, require all eligibility predicates during perturbation replay, and handle $\tau_0=0$.

### P0.7 — Locked-test contamination · CLOSED

**Evidence — 04:18–19,63:** “ALL pilot Go/No-Go decisions”, “Single preregistered final evaluation”, and “ZERO `Set C` access!”

The revised split correctly separates discovery training, pilot decisions and confirmatory testing. Reset versus layout generalization and pretraining-overlap disclosure are explicitly addressed.

### P0.8 — Rope integration · PARTIAL

**Evidence — 04:11–12,60:** “`k=1, frameskip=1`”, “PyFleX dep., Chamfer metric” and “Rope deferred to separate gate!”

The initial Push-T/Wall integration gate is now correct and consistent with [DINO-WM Table 11](https://arxiv.org/html/2411.04983v2). Rope remains optional. Its independent contract still needs exact checkpoint provenance and numerical nondeterminism tolerances. This residual issue does not block the primary environments.

### P0.9 — Risk-distillation supervision · PARTIAL — CRITICAL

**Evidence — 03:58–60:** “NO realized $z_{t+1}$!”, “the *exact same state & goal*”, and “independent natural and planner-induced `Set B` trajectories”.

Goal conditioning, inference-time availability, hard negatives and calibration are substantially improved.

However, the proposed target $\mathrm{clip}(V_i-J_i(b_t),0,1)$ compares a full-horizon reference against a single committed block. This introduces a horizon mismatch.

Use the already-defined continuation value:

\[
r_i(b_t)=\operatorname{clip}\!\left(V_i-Q_i(b_t),0,1\right).
\]

Choose one primary supervision target before training. The proposed binary alternative incorporates an additional prediction-error condition and therefore estimates a different quantity.

---

## P1 — Important findings

| Item | Status | Verbatim evidence and assessment |
|---|---|---|
| **P1.1 — Rate matching** | **CLOSED** | **01:64, 03:32,64–67:** “held-block CMA-ES”, “matched spline controls”, “64D”. Correct dimension, model-transition summation and floor midpoint. For $B=3$, the midpoint is explicitly recoverable as $\hat z_1$. |
| **P1.2 — Coevolution specification** | **PARTIAL** | **03:36–41:** “alternating updates every `g_alt` generations”, “FIFO cap `64`”. Symmetric credit assignment, fixed-dimensional emitters and tuple archive are present. Initialization, optimizer-archive descriptors, numerical `g_alt`, divergence threshold and empty-Hall-of-Fame behavior remain undefined. |
| **P1.3 — Corridor switching** | **CLOSED** | **03:69–71:** “Max `1` switch per `W` blocks”, “zero privileged collision/simulator calls!”, and “standard warm-start MPC”. Trigger, cooldown, current-state reassessment, fallback and equal-budget controls satisfy R1. |
| **P1.4 — History controls** | **PARTIAL** | **03:74–79:** “identical trainable heads over frozen backbones” and “diagnostic reference”. All four conditions are included. Specify masks, action-history corruption and positional encoding consistently across conditions. |
| **P1.5 — Baseline isolation** | **PARTIAL** | **04:43–50:** “Nominal CMA-MAE”, “Tuned Composite”, “Matched-label-budget control”. The required components are substantially covered. Explicitly include full Twin-QD in Table 2 and fix the round-trip coefficient across factorial comparisons to preserve isolation. |
| **P1.6 — Atomic budget** | **PARTIAL** | **04:26,56:** “5,000 atomic interactions/method” and “625” constructor evaluations. Four-continuation arithmetic is correct. Allocate interactions across environments **and both populations**, then report fixed-time and fixed-budget results separately. |
| **P1.7 — Statistical gates** | **PARTIAL** | **02:32, 04:66–70:** “independently reconfirmed on fresh perturbations”, “~6.6%” and “~15.0%”. Correct persistence and power caveats. The directionality gate remains underpowered. Primary confirmatory effect size, seed aggregation and multiplicity correction remain unspecified. |
| **P1.8 — Secondary contracts** | **PARTIAL** | **04:13–14:** “separate bring-up contract!” and “Defer until independent sim gate passes”. Correct prioritization. Actual per-model schemas, normalization, checkpoint hashes, reset semantics and reproduction criteria remain outstanding. |
| **P1.9 — Bibliography** | **PARTIAL** | **Bib:12–33,43–48,57–62,169–183:** “Wang, Huayu”, “Hoover, Amy K.”. Named authorship corrections, proceedings upgrades and all three missing references are present. **01:25** still asserts witnesses “prove latent decision insufficiency”, contradicting Definition 1's limitation. |

The bibliography now contains **25 entries, including three explicit proceedings citations (12%)**. The corrected [LeFlow](https://arxiv.org/abs/2608.24855), [CMA-ME](https://arxiv.org/abs/1912.02400), [CMA-MAE](https://arxiv.org/abs/2205.10752), [LeWorldModel](https://arxiv.org/abs/2603.19312) and [DINO-WM](https://proceedings.mlr.press/v267/zhou25t.html) records check out.

---

## Newly introduced flaws

### N1 — Hall-of-Fame scheduling dependency · BLOCKING

Algorithm 1 requires “confirmed novel-cell elites” every five generations (03:41). The pilot schedules confirmation during H40–48, after discovery finishes at H40 (04:62–63).

Consequently, the advertised partner-selection mechanism cannot operate as scheduled. Introduce provisional search elites with deterministic initialization, or perform charged online confirmation.

### N2 — Symmetric evaluation invalidates constructor allocation · BLOCKING

Population B now independently evaluates eight partners. Therefore, 5,000 interactions support **625 total eight-partner candidate evaluations across A and B**, assuming no reuse. Allocating 625 to A leaves zero for B.

Freeze a two-population allocation and specify whether previously evaluated interactions can be reused.

### N3 — Conflicting supervision under genuine aliasing · MAJOR

Identical $(z_t,b_t,z_g)$ inputs can receive opposing regret labels across true twins. A deterministic head cannot recover hidden history from identical inputs. Report conditional label conflict, calibration and performance stratified by Mechanisms A/B/C. Explicitly define the head as estimating conditional expected regret where aliasing persists.

### N4 — Pilot gates exceed the scheduled experiment · MAJOR

The directionality gate requires a random-mined risk head and tuned composite planner. Neither corresponding training pipeline is explicitly scheduled. The history gate similarly requires controls currently assigned to the later powered-study phase.

Schedule these computations explicitly or downgrade them to exploratory pilot diagnostics.

---

## Final assessment

| Dimension | R1 | R2 |
|---|---:|---:|
| Research significance and originality | 8 | 9 |
| Mathematical correctness | 3 | 7 |
| Causal identification | 3 | 7 |
| Algorithmic reproducibility | 4 | 6 |
| Baseline fairness | 5 | 8 |
| Engineering feasibility | 4 | 7 |
| Statistical design | 3 | 6 |
| Citation integrity | 7 | 9 |
| **Specification readiness** | **4** | **7** |

## FINAL SIGN-OFF VERDICT — REVISE

**Authorize the isolated 16-hour Push-T/Wall bring-up and throughput measurement. Withhold unconditional authorization for the complete 48-hour Set-B pilot.**

The minimum release conditions are:

1. Correct action orientation, perturbation eligibility and numerical regret thresholds.
2. Replace the horizon-inconsistent risk target with continuation-conditioned regret.
3. Resolve Hall-of-Fame initialization and allocate the interaction budget across both populations.
4. Make pilot decision rules executable and consistent with the scheduled computations.

These are bounded specification repairs. The central research contribution remains compelling, and another conceptual redesign is unnecessary. Set C should remain locked throughout.