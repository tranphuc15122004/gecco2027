# Twin-QD — Technical Supervisor & Area Chair Audit · R1

**Specification Readiness Score: 4/10**  
**Verdict: REVISE — Block full experimental execution.**

I read all five requested files, checked the mathematical claims, independently verified the 22 arXiv records, examined the relevant model implementations, and recalculated the statistical implications of the pilot. No files were modified.

The central research idea is promising. Actively discovering physically reachable histories with conflicting decision preferences is a substantially stronger contribution than simply identifying large world-model prediction errors. The shared-action challenger, separation of discovery from prevalence, and proposed transfer experiment are particularly valuable.

However, the current specification contains **mathematical inconsistencies, a test-set contamination pathway, an incorrectly assumed model interface, and an underpowered experimental gate**. Several claims advertised as established defenses would themselves become reviewer objections.

---

# P0 — Blocking findings

## P0.1 — Regime A/B classification assumes the causal mechanism it must establish

**File:** `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:9–14`

> “Full $k$-frame Markov observability”

> “Non-Markovian or fine-cue bottlenecks”

A model's context length does not establish Markov sufficiency. A simulator can be Markov in its internal physical state while observations remain partially observable. Furthermore, a visible color cue discarded by an encoder is spatial representation loss, even when the environment is completely Markov.

The official [Push-T configuration](https://github.com/gaoyuezhou/dino_wm/blob/main/conf/env/pusht.yaml) enables velocity information. The [simulator implementation](https://github.com/gaoyuezhou/dino_wm/blob/main/env/pusht/pusht_env.py) exposes agent velocity but does not serialize every block-dynamics variable through its standard observation interface.

**Required fix.** Treat regimes as experimentally established mechanisms.

- **A:** Current observation context contains sufficient decision information, but the representation loses it.
- **B:** Additional past observations or actions recover decision information missing from the current context.
- **C:** The representation retains information that the predictor or planning cost fails to exploit.

Compare raw-observation, frozen-latent, extended-history, and privileged-state probes on identical held-out witnesses. Assign mechanisms after these interventions.

## P0.2 — Definition 1 does not establish representation insufficiency

**File:** `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:20–33`

> “Latent Indistinguishability”

> “is small *or* inverted relative to reality”

The fifth percentile of natural latent distances establishes relative proximity. It provides no guarantee that a downstream decision function cannot distinguish those representations.

The predicted-blindness condition is also mathematically incomplete. Its absolute-value expression destroys preference orientation. A perfectly correct confident predictor and a confidently inverted predictor can produce identical absolute margins.

**Required fix.** Define signed margins

\[
m_1=J_1(u)-J_1(v),\qquad m_2=J_2(v)-J_2(u)
\]

and corresponding predicted margins \(\hat m_i\). Require

\[
\min_i m_i\ge\gamma,\qquad
\min_i\hat m_i\le\epsilon_{\rm pred}.
\]

Separately report confident inversion, ambiguity, and one-sided prediction failure. Calibrate predicted-return units independently from physical returns.

Call this a **latent-near preference-reversal witness**. Reserve representation-insufficiency claims for explicit information or decision-function restrictions.

Also define each environment's normalized physical return. Negative terminal error does not automatically belong to \([0,1]\).

## P0.3 — The shared-action challenger optimizes the wrong objective

**Files:**

- `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:35–38`
- `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:48`

> “maximizing $\min(J_1(w), J_2(w))$”

Definition 2 minimizes maximum regret. Algorithm 1 maximizes minimum return. These coincide only under additional assumptions, including equal per-history optimal values.

Consider individual optima \((1.0,0.5)\).

| Common action | Returns | Minimum return | Maximum regret |
|---|---:|---:|---:|
| \(w_A\) | (0.80, 0.40) | 0.40 | **0.20** |
| \(w_B\) | (0.55, 0.50) | **0.50** | 0.45 |

The proposed challenger prefers the substantially worse compromise under Definition 2.

**Required fix.** Independently estimate per-history reference values \(V_i\), freeze them, and optimize

\[
\min_w\max_i[V_i-J_i(w)].
\]

Use multiple independent restarts, include \(u,v\), and specify a numerical regret threshold. Report empirical residual regret conditional on the searched library and budget. Failure to find a compromise cannot certify its nonexistence throughout continuous action space.

## P0.4 — Open-loop incompatibility does not establish closed-loop decision incompatibility

**File:** `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:20,35–38`

> “no single safe compromise exists inside the expanded action space”

The action variables represent complete future sequences. Two histories can require different terminal trajectories while sharing an optimal first action block. An MPC controller could execute that common block, observe the resulting state, and disambiguate successfully.

This directly weakens the connection between Stage 1 and Stage 2.

**Required fix.** Introduce first-block regret,

\[
R_{\rm first}=\min_b\max_i[V_i-Q_i(b)],
\qquad Q_i(b)=\max_c J_i(b\oplus c),
\]

where \(b\) is the actually committed action block and \(c\) is a history-specific continuation.

Report both open-loop and first-block incompatibility. Prioritize first-block witnesses when training the deployed risk head.

## P0.5 — Proposition 1 is false as stated

**File:** `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:44–50`

> “certifying the mirage!”

> “Inflating $\rho \ge \|\mu\|$ globally destroys free-space planning feasibility”

Neither conclusion follows from the assumptions.

1. The perturbation constraint is Mahalanobis, whereas the bias comparison uses an unspecified norm. The quantities are generally incomparable.
2. A small predictor Jacobian does not imply a flat robust task cost. Terminal-cost sensitivity and the complete rollout matter.
3. Larger perturbation sets need not eliminate feasible plans. A sufficiently wide feasible region is an immediate counterexample.
4. Failure of a global perturbation model does not imply necessity of this particular learned risk predictor.

**Required fix.** Replace the universal proposition with an impossibility result. Construct two environments sharing an identical predictor and perturbation set but having opposite true optimal actions. Any planner observing only those shared quantities must produce the same decision distribution in both environments.

That establishes a meaningful limitation of ungrounded robustness. The claimed benefit of simulator-grounded risk prediction should remain an empirical hypothesis.

## P0.6 — `Rev()` does not enforce the advertised witness conditions

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:39–47`

> “only when the world model fails to predict that reversal AND $d_0$ stays below”

The equation imposes soft penalties. With real margins \(0.8\), predicted margins \(0.2\), and \(\lambda_{\rm pred}=1\), a correctly predicted reversal scores \(0.6\), comfortably exceeding \(\gamma=0.1\).

Similarly, sufficiently strong reversals can compensate for excessive latent distance. The advertising claim is mathematically incorrect.

Additional edge cases include reversed action ordering, incompatible return scales, zero-distance percentile thresholds, and missing definitions for non-diverging trajectories.

**Required fix.** Separate continuous search fitness from a Boolean confirmation predicate. Canonicalize action orientation, enforce hard thresholds after discovery and pruning, and repeat every eligibility check following perturbation. Define the behavior of \(t_{\rm div}\) when divergence never occurs.

## P0.7 — The locked test split is explicitly contaminated

**File:** `docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:16–19,59–65`

> “Set C (Locked Test)”

> “run `50` held-out `Set C` episodes”

A test set used to decide whether the method survives development is no longer a locked confirmatory set. Freezing the risk head before evaluation does not eliminate adaptive selection at the research-project level.

**Required fix.** Run every pilot decision on Set B or a separate pilot partition. Reserve Set C for a single preregistered evaluation after freezing the architecture, thresholds, baselines, planner budgets, PCA transform, and checkpoint choices.

Distinguish layout generalization from reset generalization. Standard Push-T has no independently varying maze layout. Also disclose any overlap with the frozen model's original pretraining distribution.

## P0.8 — The required Rope integration contradicts the official DINO-WM interface

**File:** `docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:11–14,56–58`

> “download `DINO-WM` (`Push-T`, `Wall`, `Rope`)”

> “exact 5-step action-block compatibility”

The [DINO-WM paper, Appendix Table 11](https://arxiv.org/html/2411.04983v2) specifies different training interfaces.

| Environment | History length | Frameskip |
|---|---:|---:|
| Push-T | 3 | 5 |
| PointMaze | 3 | 5 |
| Wall | 1 | 5 |
| Rope | 1 | **1** |

The [official repository](https://github.com/gaoyuezhou/dino_wm) lists pretrained checkpoints for Push-T, PointMaze, and Wall. Rope requires PyFleX integration. The [DDP-WM release](https://github.com/HCPLab-SYSU/DDP-WM) provides independently trained DINO-WM Rope weights and explicitly reports residual simulation nondeterminism.

**Required fix.** Make Push-T and Wall the initial integration gate. Establish a separate Rope gate with checkpoint provenance, frameskip one, PyFleX compatibility, reproducibility tolerances, and Chamfer-distance evaluation. Do not make the entire project contingent on Rope succeeding within sixteen hours.

## P0.9 — The risk-distillation target is causally ambiguous and selection-biased

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:54–64`

> “transitions lying inside confirmed high-regret False-Twin neighborhoods”

> “natural trajectory transitions + non-reversing pairs matched on latent distance”

Witness membership is a property of two histories, a shared goal, and competing futures. It does not uniquely label an individual state-action transition as harmful.

Both the correct and incorrect action can occur inside a positive neighborhood. Penalizing both could discourage precisely the contact necessary to complete the task. Moreover, evolved positives versus natural negatives create a readily exploitable sampling-distribution difference.

**Required fix.**

- Define an action-specific target using measured regret or predicted-versus-real ranking error.
- Include goal information and the committed action block.
- Match negatives on contact category, physical proximity, goal distance, action magnitude, horizon, and discovery procedure.
- Include hard negatives mined by the same optimizer.
- Evaluate calibration on independent natural and planner-induced trajectories.
- Prevent realized \(z_{t+1}\) from entering features unavailable at inference.

Until these changes are made, improvement from \(R_{\rm twin}\) cannot reliably establish the value of twin discovery.

---

# P1 — Important findings

## P1.1 — Five-step alignment misses the principal result of the cited paper

**Files:**

- `docs/papers/paper2_twin_qd/01_LITERATURE_REVIEW_AND_POSITIONING.md:62–63`
- `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:28–32,63–65`

> “2–4 continuous knot control points per 5-step block”

[Yin et al., 2611.41001](https://arxiv.org/html/2611.41001v1) establish a search-distribution problem. Their rate-matched CEM searches one decision per block. Packing five independently varying actions into the expected tensor shape does not reproduce that exploration distribution.

Their strongest reported benchmark results also approach saturation, making a universal five-to-eight-point improvement unrealistic.

**Fix.** Require rate-matched CEM, held-block CMA-ES, and matched spline controls. Measure block-mean variance, within-block variation, clipping and training-range violations.

Define primitive horizon \(H\), frameskip \(F\), and model horizon \(B=H/F\). Sum latent risk over model transitions. For \(H=15,F=5\), specify the discrete midpoint explicitly. Recalculate the discriminator dimension, which reaches 64 for two 2-D action sequences with four blocks and four knots per block.

## P1.2 — The coevolution algorithm is underspecified

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:34–44`

> “Fitness (Symmetric Partner-Coupled)”

Only Population A's partner evaluation is described. The absence of Population B credit assignment, partner-score aggregation, archive initialization, replacement rules, and Hall-of-Fame updates prevents replication.

Partner-dependent behavior descriptors also make archive membership ambiguous. Knot insertion changes the dimensionality expected by full-covariance CMA-ES.

**Fix.** Specify complete pseudocode, two population update schedules, partner aggregation, fixed-dimensional emitters per horizon, archive resolution, infeasible-candidate treatment, and deterministic witness deduplication. Archive evaluated tuples separately from population-specific optimization statistics.

## P1.3 — Corridor switching has no operational safety specification

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:65–68`

> “rejecting any candidate failing single-step feasibility / workspace bounds”

Single-step feasibility is undefined. Accessing privileged collision geometry or simulator rollouts at inference could give Twin-QD additional information unavailable to competing planners.

A distinct PCA cell also need not correspond to a physically different route.

**Fix.** Define stall window, threshold, trigger frequency, suffix shifting, candidate rejection, fallback, and maximum added computation. Restrict inference checks to equally available observations and known constraints. Re-evaluate alternative suffixes from the current state before selection.

Compare against an equal-budget random restart and ordinary warm-start MPC. Describe PCA diversity as waypoint diversity unless physical route separation is demonstrated.

## P1.4 — Shuffled history is insufficient as a causal control

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:70–75`

> “randomly permuted extra history frames”

Temporal permutation preserves appearance, object identity, and potentially recoverable motion information. It can also introduce artificial temporal discontinuities. Comparing real and shuffled histories therefore mixes information content with input-distribution corruption.

**Fix.** Use identical trainable heads and frozen backbones across real-history, repeated-current-frame, within-episode permutation, and matched cross-episode history controls. Apply each corruption consistently during training and evaluation. Include action histories, masking, and positional encodings explicitly.

The privileged-state comparator should be called a diagnostic reference unless its optimality is established.

## P1.5 — Baseline matrix does not isolate the claimed contributions

**File:** `docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:28–48`

> “Ablations isolating $R_{\text{twin}}$, switching, and true history signal”

A clean nominal CMA-MAE baseline is missing. The proposed residual-noise comparator simultaneously removes the risk head and introduces another intervention.

The round-trip mechanism is also mischaracterized as a diagnostic filter. [Tian et al.](https://arxiv.org/abs/2611.27124) train a small action-reconstruction network and apply its discrepancy as a planning penalty. [EKR](https://arxiv.org/abs/2611.22470) contributes a separate episodic-memory mechanism.

**Fix.** Require nominal CMA-MAE, nominal plus risk, nominal plus switching, full Twin-QD, CEM plus risk, rate-matched CEM, individual round-trip and EKR variants, and their tuned composite. Include a risk head trained on randomly discovered failures with the same label budget.

Cross-planner failure establishes robustness across tested optimizers. It cannot independently identify representation error.

## P1.6 — The 80,000-continuation budget is ambiguous by a factor of eight

**Files:**

- `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:40`
- `docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:25–28,58–59`

> “`80,000` physical continuations total”

The proposed arithmetic is correct only if one evaluation means one fully specified constructor–discriminator interaction.

If each Twin-QD constructor receives eight partners, 5,000 constructors consume 160,000 continuations for Twin-QD alone. The four-method total becomes 220,000 before replay, pruning, or common-action optimization.

Even the nominal 80,000 continuations require 0.8–1.6 million primitive transitions at horizons 10–20.

**Fix.** Define the atomic unit as a four-continuation interaction. At 5,000 interactions, Twin-QD receives at most 625 complete eight-partner constructor evaluations. Specify allocation across environments.

Maintain separate ledgers for primitive transitions, resets and restores, actual ViT frame encodings, batch-adjusted predictor transitions, backward passes, and synchronized wall-clock time. Charge rejected candidates, preprocessing, confirmation, head training, and recovery replans. Report fixed-budget and fixed-time comparisons separately.

## P1.7 — Wilson arithmetic is correct, but the robustness and transfer gates lack power

**Files:**

- `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:33`
- `docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:59–65`

> “strictly separating real geometric basins from brittle single-float simulator artifacts”

I independently verified the **16/20 Wilson 95% interval of [58.4%, 91.9%]**. It does not demonstrate an underlying persistence probability of at least 80%.

| True persistence | Probability of passing ≥16/20 |
|---:|---:|
| 50% | 0.59% |
| 60% | 5.10% |
| 70% | 23.75% |
| 80% | 62.96% |

Searching thousands of candidates makes independent confirmation and selection-bias control essential.

For transfer, assuming 50 paired episodes and 20% outcome discordance, exact two-sided McNemar power is approximately **6.6% for +5 pp** and **15.0% for +8 pp**. Approximate 80%-power requirements are 626 and 243 independent pairs, respectively, before clustering or multiple comparisons.

**Fix.** Use the pilot for throughput, feasibility, and variance estimation. Independently reconfirm selected witnesses. Preregister one primary transfer threshold, paired evaluation, layout-clustered intervals, seed aggregation, and multiplicity handling. Avoid treating 100 repeated layouts across five seeds as 500 independent layouts.

## P1.8 — Secondary models require separate experimental contracts

**File:** `docs/papers/paper2_twin_qd/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:13–14`

> “`LeWM` / `Tunnel Room`”

> “`V-JEPA 2-AC`”

[LeWorldModel](https://github.com/lucas-maes/le-wm) uses its own evaluation framework and checkpoint conventions. [Tunnel Room](https://arxiv.org/pdf/2612.42557) trains specialized models with an auxiliary inverse-dynamics objective and modified spatial readout.

[V-JEPA 2-AC](https://arxiv.org/html/2506.09985v1) conditions on seven-dimensional end-effector states and actions. Its [checkpoint is publicly listed](https://github.com/facebookresearch/vjepa2), but a compatible resettable simulator remains a separate dependency.

**Fix.** Require per-model observation schemas, action units, normalization, context, goal scoring, reset semantics, checkpoint hashes, and baseline reproduction. Defer V-JEPA 2-AC unless its complete integration independently passes.

## P1.9 — Bibliography verification misses concrete authorship and attribution errors

**Files:**

- `docs/papers/paper2_twin_qd/references_verified.bib:32–37,144–155`
- `docs/papers/paper2_twin_qd/01_LITERATURE_REVIEW_AND_POSITIONING.md:15,25,32,43`

> “Every arXiv ID, author list, date, and abstract fact below is strictly verified”

All 22 identifiers resolved to the corresponding paper titles. The stronger verification claim fails.

| Location | Required correction |
|---|---|
| Bib L34 | [LeFlow](https://arxiv.org/abs/2608.24855) omits Huayu Wang, Yuanjun Chai, and Jenq-Neng Hwang. |
| Bib L146 | [CMA-ME](https://arxiv.org/abs/1912.02400) omits Amy K. Hoover. |
| Bib L11–16 | Upgrade [DINO-WM](https://proceedings.mlr.press/v267/zhou25t.html) to ICML 2025. |
| Bib L144–155 | Cite CMA-ME at GECCO 2020 and [CMA-MAE](https://arxiv.org/abs/2205.10752) at GECCO 2023. |
| Missing | Add original [LeWorldModel, 2603.19312](https://arxiv.org/abs/2603.19312). |
| Review L15 | [IMPULSE](https://arxiv.org/abs/2610.23968) primarily evaluates contact-conditioned feature forecasting. |

All 22 entries currently use preprint formatting. The explicit proceedings citation ratio is consequently **0/22**.

The novelty review also omits directly relevant [approximate state abstraction](https://arxiv.org/abs/1701.04113) and [QD-generated robotic failure scenarios](https://arxiv.org/abs/2012.04283).

**Fix.** Correct metadata and distinguish the contributions of active paired decision-discriminator search, regret challenging, and downstream risk transfer. Remove unsupported universal novelty claims.

---

# P2 — Polish and scope

## P2.1 — The nine-page blueprint is venue-incompatible

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:4,19`

> “9 content pages + unlimited references & appendix”

[ICML 2027 requires eight submission pages](https://icml.cc/Conferences/2027/CallForPapers). [ICLR 2027](https://iclr.cc/Conferences/2027/AuthorGuidelines) and [NeurIPS 2026](https://neurips.cc/Conferences/2026/MainTrackHandbook) allow nine.

The February writing schedule also misses ICML 2027's January 22 full-paper deadline.

**Fix.** Design an eight-page core manuscript. Move the nine-column matrix, secondary models, stress-test details, and extended galleries to the appendix. Select a realistic submission cycle.

## P2.2 — Remove unsupported performance commitments

**File:** `docs/papers/paper2_twin_qd/03_PROPOSED_METHOD_AND_SCOPE.md:25–29,58`

> “>10× ViT Savings!”

> “< 1 ms”

Neither performance claim is supported by a measurement or reproducible cost derivation.

**Fix.** Label both as engineering targets. Measure cache-adjusted encoder calls, batch shapes, median latency, tail latency, and hardware configuration.

## P2.3 — Replace argumentative certainty with falsifiable hypotheses

**File:** `docs/papers/paper2_twin_qd/02_MOTIVATION_THEORY_AND_ANALYSIS.md:3,56–64`

> “share a single root cause”

> “zero preference-reversal fitness under generic random futures”

The cited literature identifies multiple failure mechanisms. Neither statement has been established.

**Fix.** Present decision insufficiency as one candidate mechanism. Measure random-partner success probability, partner interaction effects, and the incremental benefit of cooperative coevolution.

---

# Final Area Chair assessment

| Dimension | Score |
|---|---:|
| Research significance and originality | 8/10 |
| Mathematical correctness | 3/10 |
| Causal identification | 3/10 |
| Algorithmic reproducibility | 4/10 |
| Baseline fairness | 5/10 |
| Engineering feasibility | 4/10 |
| Statistical design | 3/10 |
| Citation integrity | 7/10 |
| **Overall specification readiness** | **4/10** |

**Verdict: REVISE.**

Authorize a limited environment-integration and throughput pilot on Push-T and Wall. Withhold authorization for the full atlas, confirmatory transfer study, and expensive secondary-model experiments until P0 findings are resolved.

The strongest defensible paper would establish one clear result: **whether actively discovered, physically grounded decision-reversal witnesses improve held-out closed-loop planning beyond equally expensive conventional failure mining and strong rate-matched planners.**

That question is significant enough for a major ML venue. The current specification cannot yet answer it convincingly.