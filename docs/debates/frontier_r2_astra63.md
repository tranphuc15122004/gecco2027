# Astra 6.3 — Round 2: Adversarial Cross-Examination

## Executive verdict

**Round 1 was substantially overconfident. Including my own proposals.**

The convergence between Neon and Astra across all three frontiers is intellectually significant. We independently identified essentially the same underlying research opportunities, but approached them from complementary directions.

| Frontier | Astra discovered | Neon discovered | Strongest synthesis |
|---|---|---|---|
| dLLMs | Causal interactions between erroneous tokens | Evolution of nonlocal repair algorithms | Evolve programs that identify and dissolve interacting error coalitions |
| JEPA | Physically realizable counterexamples to latent sufficiency | Covariance-adapting adversarial quality-diversity | Coevolve physical counterexamples and test their consequences for planning |
| Flow matching | Distribution-preserving dependence between samples | Spatial recombination of complementary solutions | Evolve spatially structured Gaussian couplings under genuine distributional constraints |

However, independent convergence also signals that other researchers could arrive at similar ideas. It increases the importance of securing a distinctive scientific contribution.

My conclusions after adversarial examination:

- **GECCO 2027:** Fuse The Alibi Effect with a substantially simplified CaRe-GP.
- **ICML / NeurIPS / ICLR:** Fuse False Twins with the physical, defensible components of Co-CMA-MAE.
- **Flow matching:** Retain as a mathematical wildcard. Neon’s central geometric theorem is false, while my own theorem risks being correct but scientifically inconsequential.

I retract my Round 1 assertion that all three Astra proposals already satisfy EA indispensability. None has established that experimentally.

All literature positioning below is restricted to the supplied verified radar. Arithmetic is recomputed from Round 1 assumptions. Proposed thresholds and scores are prospective judgments, not experimental findings.

---

# 1. Unified scorecard

Scores range from 1–10. **Higher collision risk is worse.** Overall scores incorporate execution risk and the likelihood of surviving serious reviewer objections. They are neither arithmetic averages nor acceptance probabilities.

| Proposal | Novelty | Scientific wow | EA indispensability | 27d feasibility | ML appeal | Collision risk ↓ | Overall GECCO | Overall ML |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Astra — The Alibi Effect | 8.5 | 8.9 | 7.4 | 8.1 | 8.1 | 6.5 | 7.7 | 7.8 |
| Neon — CaRe-GP | 7.6 | 7.8 | 8.6 | 7.0 | 7.6 | 7.5 | 7.4 | 7.2 |
| Astra — False Twins | 9.0 | 9.4 | 8.2 | 5.1 | 9.5 | 4.8 | 6.7 | 8.5 |
| Neon — Co-CMA-MAE | 7.8 | 8.6 | 8.3 | 4.9 | 8.8 | 7.2 | 6.4 | 7.7 |
| Astra — Evolution Without Bias | 8.3 | 8.5 | 6.7 | 5.6 | 8.4 | 6.1 | 6.5 | 7.6 |
| Neon — Shell-Evo | 8.4 | 9.0 | 8.8 | 4.3 | 8.5 | 5.9 | 5.8 | 6.7 |
| **Fusion A — The Alibi Effect × CaRe-GP** | **9.0** | **9.2** | **9.1** | **8.5** | **8.7** | **4.9** | **8.7** | **8.4** |
| **Fusion B — False Twins × Co-CMA-MAE** | **9.5** | **9.7** | **9.2** | 5.8 | **9.7** | **3.9** | 7.2 | **9.2** |
| Fusion C — Spatial Gaussian Coupling GP | 8.8 | 8.7 | 7.8 | 5.4 | 8.8 | 5.1 | 7.0 | 8.1 |

The fused scores assume the revised designs below. Neither winner deserves an actual Clear-Accept recommendation until its causal and evolutionary gates pass.

---

# 2. Compute audit — all six proposals

The sole measured throughput reference supplied by the brief is

\[
r=\frac{45,600}{68\cdot60}=11.1765
\quad\text{historical dLLM rollouts/s}.
\]

This establishes approximately 40,235 historical rollouts/hour under six-way MPS. It establishes no corresponding throughput for instrumented GP decoding, JEPA simulation, or flow generation.

| Proposal | Recomputed raw arithmetic | Adversarial verdict |
|---|---|---|
| **Alibi Effect** | 0.9–1.5M combined evaluations at historical throughput = **22.37–37.28 h** | My 80–160 h reservation is plausible contingency, but lacks measured repair throughput. Draft generation, repair length and instrumentation must be separated. |
| **CaRe-GP** | \(50×48×32=76,800\) rollouts = **1.909 h/run**. Five full GP seeds plus one run each of two controls = **13.36 h**. Five seeds for all three = **28.63 h**. | Neon’s single-run calculation is correct. The full 28–36 h estimate leaves virtually no room for four-model evaluation if all controls receive equal replication. |
| **False Twins** | \(500,000/10/3600=13.89\) h to \(1,500,000/3/3600=138.89\) h | My arithmetic holds conditionally. The assumed 3–10 paired evaluations/s is unsupported. Partner evaluations, robustness replay and simulator costs could dominate. |
| **Co-CMA-MAE** | \(4×100×7×5=14,000\) episodes. At 1.5–4 s/episode = **5.83–15.56 h**. Eight methods including the proposed algorithm = **6.67–17.78 h**. | Neon’s reservation is arithmetically reasonable. The episode-time assumption itself is unsubstantiated. |
| **Evolution Without Bias** | \(600,000/16/3600=10.42\) h to \(1,200,000/4/3600=83.33\) h | My 50–150 h reservation is possible. Counting pairs as images, verifier overhead and generator changes can invalidate it. |
| **Shell-Evo** | \(553×6×64=212,352\) images. At 0.15–0.35 s/image = **8.85–20.65 h**. Seven methods = **10.32–24.09 h**. | The wall-clock estimate is plausible under Neon’s assumed image rate. The NFE accounting is fundamentally wrong. |

### Three hidden budget disasters

**CaRe-GP:** Behavioral duplicate elimination evaluates candidate programs on 16 calibration probes. If those probes require new decoding, they increase a 32-task evaluation budget by 50%. Fifteen replicated runs become **42.95 historical-equivalent hours** before any held-out evaluation.

**Co-CMA-MAE:** Host–parasite evaluation has multiplicative cost. An illustrative generation with 256 hosts, 16 parasites and horizon 20 requires 4,096 trajectory evaluations and 81,920 individual predictor transitions. Twenty generations require 1.64 million transitions per planning call. Closed-loop replanning multiplies that again. Batch throughput is insufficient evidence for complete episode latency.

**Shell-Evo:** Four generations of sixteen candidates produce **64 images**. A four-step sampler consumes 256 sample-level NFEs and an eight-step sampler consumes 512, assuming full trajectories and no additional evaluations. A true 64-NFE budget buys only 16 or 8 complete images respectively. Mid-trajectory reuse must be charged explicitly.

This error directly threatens the fairness of the proposed comparison against SMC.

---

# 3. Autopsy — killing the six original proposals

## 3.1 Astra — The Alibi Effect

**Kill-shot: I confused a factorial interaction in repair probability with evidence of a self-protecting reasoning coalition.**

The proposed statistic

\[
\epsilon=R(A\cup B)-R(A)-R(B)+R(\varnothing)
\]

is meaningful. Its interpretation was too ambitious.

Suppose removing six tokens provides insufficient freedom to escape a deterministic reasoning basin, while removing twelve crosses a threshold. Positive interaction occurs even when the two sets have no semantic relationship.

Alternatively, the model may simply regenerate an entirely different solution following sufficiently extensive corruption.

Neither outcome demonstrates mutual reconstruction.

Worse, stochastic decoding creates apparent joint-only rescues automatically. With four independent Bernoulli outcomes each having success probability 0.5, the probability that only the joint arm succeeds is

\[
0.5^4=6.25\%.
\]

My proposed 10% witness threshold is dangerously close to an elementary stochastic null. Searching many candidate pairs makes this worse.

### The evolutionary flaw

The GP program outputs two sets, but deployment uses only their union. Any partition of the same twelve selected tokens yields identical deployment behavior.

Consequently, the original fitness provides **zero direct selection pressure for discovering meaningful coalition structure**. Evolution could discover an effective twelve-token deletion heuristic while the researcher retrospectively invents a coalition interpretation.

The original graph grammar also permits vast semantic redundancy. Forty-eight GP instructions can collapse to repeated-number deletion plus confidence thresholding.

### Collision exposure

LOCKR (`2609.27220`) already targets stable-but-wrong trajectories. Frequency-Aware Remasking (`2611.10486`) supplies an obvious strong heuristic. Evolutionary Decoding (`2608.00605`) occupies adjacent evolutionary territory.

If the paper reports only improved repair accuracy, its novelty is fragile. If evolved programs simplify to static thresholds, InferOpt (`2610.04473`) becomes an uncomfortable comparison.

**Verdict:** Preserve the factorial discovery question. Reject my original evolutionary objective.

---

## 3.2 Neon — CaRe-GP

**Kill-shot: The central operator has unresolved mathematical semantics, computational cost and causal interpretation.**

The proposed operator is

\[
A=\operatorname{softmax}(HH^\top/\tau)
\odot \mathbf 1_{j<i}.
\]

Three problems immediately arise.

### Direction and normalization

With conventional indexing, \((Av)_i\) aggregates signals from earlier positions \(j<i\) into later positions \(i\). Neon wants the opposite propagation.

The intended operation may require \(A^\top v\), an upper-triangular query mask, or separately normalized reverse attention. These are different operators.

Additionally,

\[
\operatorname{softmax}(S)\odot M
\ne
\operatorname{softmax}(S+\log M).
\]

Masking after normalization retains probability loss to excluded positions. Standard masked attention renormalizes over the permitted positions.

### FlashAttention and latency

Computing dense hidden-state affinity requires \(O(L^2d)\) arithmetic. Streaming attention can avoid explicitly storing \(O(L^2)\) scores while retaining quadratic computation.

For an illustrative \(L=2048,d=4096\), the similarity matrix alone requires approximately 34.4 GFLOPs per sequence and per invocation. A materialized FP16 matrix occupies 8 MiB per sequence.

A suitably formulated reverse-attention operator could use a fused kernel. The exact proposed expression does not automatically inherit that compatibility. Repeated GP calls, scalar value dimensions, hidden-state access and dynamic AST execution complicate batching.

The claimed **<0.2 ms** and **<1% overhead** have no evidentiary basis.

### Scientific overreach

Spatial position does not establish causal precedence in bidirectional denoising. A token earlier in the output may have been revealed later. Downstream instability might reflect uncertainty shared across the entire sequence.

Furthermore, CEM can operate over categorical grammar productions. Policy gradients can optimize discrete rewards. The claimed mathematical impossibility of non-EA competitors is incorrect.

**Verdict:** Excellent program representation. Remove dense online affinity, retain temporal features and sparse relational propagation, and demand intervention-based evidence.

---

## 3.3 Astra — False Twins

**Kill-shot: My strongest scientific claim does not follow from my own witness definition.**

A pair satisfying

\[
d_0\ll1,\qquad \widehat D(u)\ll1,\qquad D_{\mathrm{real}}(u)\gg1
\]

shows a discrepancy between predicted and physical outcomes.

It does **not** establish that different decisions are required.

Two objects could diverge physically under a poor action while sharing the same optimal action. A controller might perform perfectly despite the dramatic witness.

This distinction is fatal to the original flagship claim.

### Additional mathematical failures

- A small Euclidean distance does not imply that a downstream planner cannot distinguish the states. A low-variance coordinate might encode decisive information.
- Independent percentile thresholds ignore conditional dependence. The lower 5th percentile of latent distance can still represent physically dissimilar configurations.
- Large terminal physical divergence may be irrelevant to task reward.
- Optimizing over resets preferentially discovers unusual, low-density conditions. Discovery frequency cannot establish natural prevalence.
- Seven successful robustness replays out of ten yield a **95% Wilson interval of approximately 39.7–89.2%**. My original gate overstated reproducibility.

### EA vulnerability

The original constructor–discriminator architecture may be beaten by nearest-neighbor retrieval followed by conventional action optimization. If natural trajectory pairs already supply useful constructors, half the coevolutionary machinery is unnecessary.

The distinction from adversarial latent planning (`2611.27124`), action misjudgment (`2612.32755`) and representation probing (`2612.42557`) requires a stronger decision-level result.

**Verdict:** Reject divergence-only witnesses. Require experimentally demonstrated incompatible action preferences.

---

## 3.4 Neon — Co-CMA-MAE

**Kill-shot: Bounding latent perturbations by an empirical covariance ellipsoid does not make those perturbations physically realizable.**

The proposed parasite satisfies

\[
\delta_t^\top\Sigma_{\mathrm{err}}^{-1}\delta_t\le\rho^2.
\]

This constrains magnitude and correlation under a chosen metric. It does not enforce dynamics, conservation, contact consistency or reachability.

An adversary can repeatedly inject individually plausible perturbations whose joint trajectory is physically impossible. Robust optimization may therefore select conservative plans that defend against nonexistent failures.

Other serious defects:

1. **Detour ratio is not a homotopy invariant.** Two paths passing opposite sides of an obstacle can have identical length, roughness and endpoint distance.
2. **Archive switching is unsafe as formulated.** Once execution diverges, a plan computed from the original state may no longer be feasible from the current state. Zero-replan switching needs state-conditioned validity checks.
3. **CVaR and minimax are different objectives.** Their equivalence cannot be assumed.
4. **The geometric claims are unsupported.** Nominal minima need not lie on narrow adversarial cliffs. Random perturbations do not universally miss codimension-one boundaries exponentially often.
5. **The empirical covariance calibration is weak.** Fifty trajectories do not automatically justify a reliable, high-dimensional, state-dependent adversarial error model.

The proposed Spearman correlation also cannot establish a robustness–optimality inversion. Difficult states may independently generate both large model errors and high physical failure rates.

Collision risk is substantial against execution-conditioned planning (`2612.37206`), episodic repulsion (`2611.22470`) and adversarial-plan diagnosis (`2611.27124`).

**Verdict:** Preserve covariance adaptation, historical partners and quality-diversity. Replace latent parasites with physically executable experiments.

---

## 3.5 Astra — Evolution Without Bias

**Kill-shot: My mathematics is valid, but it places a severe ceiling on the very improvement I proposed to discover.**

For two marginally identical success indicators with probability \(p\),

\[
\Delta_{\max}
=\min(1,2p)-(2p-p^2)
=
\begin{cases}
p^2,&p\le 1/2,\\
(1-p)^2,&p>1/2.
\end{cases}
\]

| Individual success | Maximum possible improvement over independence |
|---:|---:|
| 5% | 0.25 pp |
| 10% | 1 pp |
| 20% | 4 pp |
| 50% | 25 pp |
| 90% | 1 pp |
| 95% | 0.25 pp |

My proposed 2 pp gate is **mathematically impossible** on sufficiently difficult or sufficiently easy conditions.

For heterogeneous prompts, the relevant ceiling is the average of the conditional ceilings. Plugging aggregate accuracy into the formula can dramatically exaggerate attainable improvement.

### The covariance trap

Pooling across prompts introduces between-prompt difficulty effects:

\[
\operatorname{Cov}(Y,Y')
=
\mathbb E_c[\operatorname{Cov}(Y,Y'\mid c)]
+\operatorname{Var}_c(p_c).
\]

The optimization target must isolate within-condition dependence.

My 4,000-pair evaluation also does not automatically support a 1 pp equivalence margin. At 50% success, a single proportion has an approximate 95% half-width of 1.55 pp. Paired comparisons require an explicit discordance-based power calculation.

### Fake-EA danger

The radial transformation and conditional rotations are legitimate under their stated restrictions. But the geometry may be solved almost entirely by antithetic sampling, a learned orthogonal map or a simple block reflection.

The conceptual collision with DAST (`2609.33038`) and QuasiMoTTo (`2607.01179`) is real. Flow-specific geometry must provide the novelty.

**Verdict:** Mathematically elegant. High probability of producing an insignificant effect or an unnecessary evolutionary optimizer.

---

## 3.6 Neon — Shell-Evo

**Kill-shot: The exact Mask-SLERP invariant is false.**

Consider independent Rademacher variables \(U,V\) and two parents

\[
A=(U,V),\qquad B=(U,-V).
\]

Both parents have radius \(\sqrt2\), unit coordinate variances and global correlation zero. Therefore \(\Omega=\pi/2\).

Choose the spatial mask \(M=(1/2,0)\).

The proposed child becomes

\[
C=(\sqrt2\,U,V).
\]

Consequently,

\[
\mathbb E[C_1^2]=2\ne1,\qquad
\|C\|^2=3\ne2.
\]

**Both claimed invariants fail simultaneously.**

The issue persists with Gaussian parents. Taking independent standard-normal \(U,V\) in the same construction gives individually standard Gaussian parent vectors. Exact global spherical interpolation at the first coordinate produces magnitude \(\sqrt{U^2+V^2}\), while the second coordinate retains \(V\). Expected total squared norm becomes three.

More generally, for fixed local coefficients,

\[
\operatorname{Var}(C_i)
=a_i^2\sigma_{A,i}^2+b_i^2\sigma_{B,i}^2
+2a_ib_i\operatorname{Cov}(A_i,B_i).
\]

A global cosine does not determine local covariance.

Even with independent parents sharing spatial covariance \(\Sigma\), a spatially varying angular blend gives

\[
\operatorname{Cov}(C_i,C_j)
=\Sigma_{ij}\cos(\theta_i-\theta_j).
\]

Local variance can survive while spatial covariance changes.

Additional failures compound the problem:

- Gaussian noise has a random radius. It does not reside exactly on a fixed sphere.
- Intermediate flow states generally do not follow the Gaussian source distribution.
- Tangent mutation preserves radius only when the perpendicular vector is normalized to the required radius.
- Salience masks derived from selected parents create additional selection dependence.
- Lexicase does not guarantee specialist survival.
- Straight transport trajectories do not imply spatially local semantic inheritance.

Finally, a detector, OCR system or VLM can reward exploitable artifacts. GenEval-style automatic verification cannot be assumed free of measurement bias.

**Verdict:** The most damaging mathematical failure in Round 1. Retain the empirical crossover question only after withdrawing the exact-invariance and asymptotic-scaling claims.

---

# 4. The three converged hybrids

## Fusion C — Spatial Gaussian Coupling GP

The defensible flow synthesis combines Astra’s measure-preserving framework with Neon’s spatial hypothesis.

For independent \(Z,W\sim\mathcal N(0,I)\), construct

\[
Z'_i=\cos\theta_i\,Z_i+\sin\theta_i\,W_i,
\]

where the spatial angle field is fixed conditional on the prompt and independent of the sampled noises.

Then \(Z'\sim\mathcal N(0,I)\) exactly. GP can evolve spatial angle fields, block permutations and additional measure-preserving compositions.

However, conditioning the angle field on selected parents’ generated images generally destroys the guarantee. This hybrid therefore studies transferable coupling geometry. It cannot simultaneously promise arbitrary fitness-selected semantic recombination.

**48-hour wildcard gate:** Require an independent verifier, prompt-conditional headroom exceeding 5 pp, at least 2 pp improvement over independent sampling, at least 1 pp over the strongest simple coupling, and superiority over learned continuous spatial rotations.

I would defer it until both primary directions are resolved.

---

# 5. Final winner #1 — GECCO 2027

## **The Alibi Effect: Evolving Relational Repair Programs for Self-Reinforcing Errors in Diffusion Language Models**

**GECCO potential 8.7/10 · ML potential 8.4/10**

### Central scientific hypothesis

Incorrect reasoning trajectories contain distributed evidence that reconstructs erroneous conclusions. Coordinated removal of related evidence can yield superadditive repair gains, and evolutionary program synthesis can discover transferable rules for identifying those interactions.

### Exact fused architecture

**Stage A — Frozen draft generation**

Use cached `LLaDA-8B-Instruct` for discovery and `Dream-v0-Instruct-7B` for transfer.

Fix the four documented backend defects first. Separate training, development and untouched confirmation questions before search.

Generate drafts once and cache:

- Reveal order, confidence, margin and flip history.
- Compressed hidden-state drift and curvature.
- Equation boundaries, numerical repetition and lexical relations.
- Sparse, degree-capped hidden-state neighbor edges.

Avoid repeated dense affinity computation during GP execution.

**Stage B — Strongly typed relational GP**

Each genome contains three interacting programs:

| Component | Function |
|---|---|
| \(T_D\) | Detect downstream conflict from cached temporal features |
| \(T_A\) | Retrieve potentially responsible premise tokens through sparse relations |
| \(T_B\) | Identify disjoint supporting evidence conditioned on \(T_A\) |

Use at most 36 typed instructions, six tokens per set, fixed answer-region regeneration and twelve repair steps.

Population 64 for the full experiment, down-sampled lexicase selection, type-compatible subtree crossover, relational mutation, constant mutation and semantic duplicate removal using cached feature executions.

**Stage C — Explicit interaction-aware selection**

Measure net repair accuracy across initially correct and incorrect drafts. Periodically evaluate promising individuals using factorial interventions on independently sampled discovery cases.

Select for:

1. Net task accuracy.
2. Excess interaction over matched placebo interventions.
3. Program simplicity.

This repairs the fatal partition-identifiability flaw in my original proposal.

### Decisive causal control

Let \(A_0,B_0\) be placebo sets matched for cardinality, token type, position, confidence and reveal time.

Estimate

\[
I=
R(A,B)-R(A,B_0)-R(A_0,B)+R(A_0,B_0).
\]

All four arms remove twelve reasoning tokens and regenerate the same answer region.

Then compare the resulting interaction against degree-preserving graph rewiring, matched random pairing and simple repeated-number deletion.

For stronger evidence of mutual reconstruction, measure whether leaving one member intact increases regeneration of the original erroneous content in its partner.

Freeze the program before confirmation. Use repeated repair seeds and question-clustered uncertainty estimates.

### The experiment that makes EA indispensable

Compare full GP with mutation-only GP, pointwise GP, random grammar sampling, local AST search, grammar-CEM and a learned masking policy.

The signature result is a relationship between independently measured intervention interaction and the advantage of recombining relational programs.

If crossover provides no benefit, withdraw the crossover mechanism claim. If grammar-CEM or local search matches GP, the GECCO centerpiece fails.

Include LOCKR, Frequency-Aware Remasking, R²D (`2610.30744`) and heterogeneous-temperature self-consistency (`2612.37904`) as inference competitors. Distinguish faithful reproductions from approximations.

### 48-hour Go/No-Go gate

| Hours | Required work |
|---|---|
| 0–12 | Backend parity tests, split validation, cached drafts, sparse feature extraction and throughput profiling |
| 12–24 | Factorial screening on 300 incorrect drafts with matched placebos and repeated seeds |
| 24–40 | Six search methods, three seeds, 32 individuals × 12 generations × 16 cases |
| 40–48 | Frozen-program evaluation on 400 untouched development questions and preliminary Dream transfer |

The search alone consumes **110,592 short repairs**, or 1,327,104 repair NFEs. Budget roughly 130,000 repairs including screening and evaluation. Completing that amount in 20 effective GPU hours requires approximately 1.81 repairs/s. Measure this immediately.

**GO only if all primary conditions hold:**

- Mean excess interaction ≥ **5 pp** on independently replayed discovery candidates.
- Reproducible joint-rescue frequency exceeds the matched stochastic placebo by **5 pp**.
- Full GP beats the strongest fixed heuristic by **3 pp net accuracy**.
- Full GP beats the strongest matched non-EA search by **2 pp**, with consistent direction across three seeds.
- Relational GP beats pointwise GP by **2 pp**.
- Correct-to-wrong regressions remain below **4%** of initially correct drafts.

These are screening gates. On 400 questions, a 2 pp improvement could mean 24 wins versus 16 losses, giving an exact two-sided McNemar \(p\approx0.268\). The final paper requires appropriately powered confirmation.

**Immediate kill:** repeated-number deletion explains essentially the entire gain, matched placebos erase the interaction, or deployment loses to compute-matched resampling.

### 27-day execution

- **Dec 29–31:** Falsification.
- **Jan 1–7:** Full search, optimizer comparisons and causal experiments.
- **Jan 8–13:** Independent confirmation, Dream transfer and ablations.
- **Jan 14–17:** Freeze results, draft manuscript and adversarial review.
- **Jan 18:** Abstract deadline.
- **Jan 19–25:** Final analysis, reproducibility and submission.

Cut code-generation benchmarks and additional backbones before compromising the causal controls.

---

# 6. Final winner #2 — Overall ML flagship

## **False Twins: Coevolving Physically Realizable Counterexamples to Decision Sufficiency in Latent World Models**

**ML potential 9.2/10 · GECCO 27-day potential 7.2/10**

This is the highest-ceiling idea across both rounds.

### The decisive improvement

Replace physical divergence with **decision incompatibility**.

Given two reachable histories \(h_1,h_2\), a common goal and two candidate actions or action sequences \(u,v\), require

\[
J_1(u)-J_1(v)\ge\gamma,
\]

\[
J_2(v)-J_2(u)\ge\gamma,
\]

where \(J_i\) is genuine simulator return.

The world model must simultaneously fail to predict the preference reversal despite receiving its complete expected context.

This gives a substantially stronger counterexample than physical divergence alone.

For a common candidate action library \(\mathcal U\), additionally estimate

\[
\mathcal R_{\mathrm{shared}}
=
\min_{u\in\mathcal U}
\max_{i\in\{1,2\}}
\left[\max_{v\in\mathcal U}J_i(v)-J_i(u)\right].
\]

A large shared-action regret establishes incompatibility within the evaluated action library. Expand that library through independent best-response optimization to challenge each witness.

### Exact fused architecture

**Population A — Physical twin constructors.** Evolve paired histories from shared resets using primitive permutations, correlated spline mutations and terminal alignment segments.

**Population B — Decision discriminators.** Evolve pairs of executable future action sequences maximizing physical preference reversal while minimizing the model’s predicted distinction.

**Covariance-adapting QD archive.** Use CMA-MAE emitters over continuous trajectory parameters, with separate archives indexed by simulator-observed interaction type, divergence timing and initial latent proximity.

Maintain historical partners and periodically challenge archived witnesses with newly optimized common actions.

This retains Neon’s covariance learning and archive diversity while eliminating fictitious additive latent adversaries.

### Decisive causal control

For each witness, compare four conditions:

1. Frozen model with its complete normal context.
2. An equal-capacity predictor or planner augmented with additional real execution history.
3. A matched control receiving shuffled history.
4. A privileged physical-state diagnostic.

Require that genuine historical information or physically relevant state information resolves action-ranking failures on unseen resets. The shuffled control tests whether improvement comes merely from additional capacity.

Use natural trajectory retrieval to estimate prevalence separately from evolutionary discovery. Include joint CEM, alternating best response, nearest-neighbor retrieval, single-population CMA-MAE, mutation-only coevolution and history-free coevolution.

This separates the contribution from adversarial-plan detection (`2611.27124`), planning stalls (`2612.37206`), episodic repulsion (`2611.22470`) and planner evaluation (`2611.41001`).

### 48-hour Go/No-Go gate

| Hours | Required work |
|---|---|
| 0–12 | Establish one compatible DINO-WM checkpoint, simulator, deterministic resets and reference planning behavior |
| 12–24 | Collect 10,000 natural pairs and calibrate conditional latent-distance and return distributions |
| 24–40 | Compare coevolution, joint CEM, alternating best response and natural retrieval |
| 40–48 | Replay witnesses, optimize additional common actions and test preliminary historical-information controls |

For four methods receiving 5,000 candidate evaluations each, with two histories and two future actions, the pilot requires **80,000 physical continuations** before robustness replay.

**GO only if:**

- At least **20 distinct decision-reversal witnesses** survive independent replay.
- Both physical preference margins exceed **10% of normalized return range**.
- Initial latent distance lies below the matched natural-pair fifth percentile.
- At least **80% of 20 reset perturbations** preserve the reversal for qualifying witnesses.
- Coevolution discovers at least **2×** as many distinct robust witnesses as the strongest non-EA comparator at matched simulation and model budgets.
- Genuine additional history provides preliminary **5 pp** held-out improvement over shuffled history or produces a substantial independently measured reduction in decision regret.

Kill the representation-insufficiency interpretation if the world model already predicts the reversals correctly, an ordinary planner resolves them, or a common action consistently succeeds.

Checkpoint access, simulator integration, complete-context extraction and the availability of a second compatible environment remain material risks. Allocate the full 2–3 months.

---

# Final strategic decision

| Priority | Research program | Recommendation |
|---|---|---|
| **1 — GECCO 2027** | **The Alibi Effect × CaRe-GP** | Start immediately. Commit only after causal and evolutionary falsification. |
| **2 — Overall ML flagship** | **False Twins × Co-CMA-MAE** | Develop independently over 2–3 months. Highest scientific ceiling. |
| 3 — Mathematical wildcard | Spatial Gaussian Coupling GP | Defer pending measurable attainable headroom. |

The strongest GECCO result would establish that **interacting errors in diffusion reasoning create a measurable advantage for evolutionary discovery of relational repair algorithms.**

The strongest ML result would establish that **physically realizable histories can become nearly indistinguishable to a world model while requiring incompatible decisions, and that coevolution can systematically discover those failures.**

Those are the two claims worth spending the B200 budget defending. Everything else is expendable.

No files were edited. No experiments were executed, and no checkpoint availability or literature beyond the supplied brief was assumed verified.