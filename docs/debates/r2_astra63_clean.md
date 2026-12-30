# Round 2 — Astra 6.3: Cross-Examination & Convergence

## Executive verdict

**Hydrogen correctly identifies the architectural bottleneck. Its proposed solution substantially overstates both evolutionary necessity and statistical feasibility. My original proposal has cleaner mathematics but a potentially fatal effect-size problem.**

My revised recommendation is a tightly constrained hybrid:

> **EvoStrata — Contextual Evolution of Marginal-Preserving Diffusion Schedule Portfolios.**

Adopt Hydrogen’s time-varying schedules and contextual routing. Retain my balanced stratification, exact distributional guarantees, and matched-budget optimizer tournament. Eliminate online schedule evolution, unsupported diversity objectives, and premature four-backbone expansion.

Give this architecture **five days to earn the remaining 22**.

---

# 1. Direct attack on Hydrogen’s EvoSched-Router

## Attack 1 — Its supposed evolutionary irreplaceability is an illusion

Hydrogen claims that continuous schedules defeat k-DPP/GDiv and that contextual tree-set optimization makes evolution indispensable.

Its own algorithm contradicts this.

Phase 1 produces 72 cached schedules. Phase 2 selects four-element subsets from precisely that finite archive.

\[
\binom{72}{4}=1,028,790.
\]

My Round-1 exhaustive experiment evaluated all 194,580 four-member teams in approximately 5.6 CPU seconds per backbone. Linear extrapolation suggests roughly 30 seconds for Hydrogen’s archive at the original sample size, before accounting for additional prompts and implementation overhead.

That is an entirely credible exhaustive comparator.

**The deeper problem is that Hydrogen has conflated the size of the joint genotype space with the computational difficulty of optimizing it.**

For a fixed routing tree and additive deployment utility, each leaf can be optimized independently:

\[
\max_{S_1,\ldots,S_L}
\sum_{\ell=1}^{L}U_\ell(S_\ell)
=
\sum_{\ell=1}^{L}\max_{S_\ell}U_\ell(S_\ell).
\]

The advertised \(10^{18}\) combinations therefore provide no compelling complexity argument. Greedy tree construction with exhaustive leaf optimization, alternating optimization, and discrete local search are devastatingly relevant competitors.

Furthermore:

- k-DPP and GDiv can consume the same continuous schedule archive.
- Sobol-72 can challenge whether breeding 24 schedules contributes anything.
- Supervised contextual greedy selection can optimize complementary outcomes directly.
- **CMA-ES is itself an evolutionary algorithm.** Counting it as evidence against non-evolutionary alternatives is a category error.

Hydrogen must establish separate incremental benefits from schedule discovery, contextual routing, and evolutionary optimization. Its proposed experiment entangles all three.

## Attack 2 — The generalization argument and Bayes-gap theorem are unsound

Hydrogen’s proposed Theorem 2 contains a concrete mathematical error.

Knowing that policies 1 and 3 have marginal accuracies \(p\) and \(p-\epsilon\), with zero identical wrong-answer collisions, does not establish

\[
\operatorname{Pass@2}=1-\epsilon(1-p).
\]

Two policies can fail on precisely the same prompts while producing different incorrect answers.

Take \(p=0.5,\epsilon=0.1\). Let policy 3 solve a subset of policy 1’s successful prompts. Whenever both fail, assign distinct wrong answers.

Then \(W_{13}=0\), yet

\[
\operatorname{Pass@2}=0.5,
\]

while Hydrogen predicts \(0.95\).

The construction is repairable by specifying complementary correctness events. Even repaired, it demonstrates marginal-ranking suboptimality. Any competent complementarity-aware optimizer could exploit that gap.

The generalization argument is equally problematic. Even granting a fixed archive and four fixed leaves, the ordinary finite-class Hoeffding bound at \(N=240,\delta=0.05\) gives approximately

\[
\sqrt{\frac{4\log\binom{72}{4}+\log40}{480}}
\approx0.351.
\]

A **35-percentage-point bound** cannot justify confidence in a two-point improvement.

The actual system additionally learns split thresholds and generates schedules adaptively using development outcomes. Treating the resulting archive as fixed invalidates the claimed justification unless discovery is independently separated or included in the complexity analysis.

Worse, my exploratory exhaustive experiment already supplies a warning:

| Dream selection | Development Vote | Previously inspected holdout Vote |
|---|---:|---:|
| Global exact | 59.3% | 56.7% |
| Domain-specific exact | **70.7%** | **52.7%** |

Specialization bought 11.4 points on development and lost four points on the holdout.

Hydrogen proposes substantially more adaptive specialization with approximately 60 examples per domain. A minimum leaf size of 30 provides little protection.

## Attack 3 — Its GPU and statistical budget assumes away the hardest work

The historical B200 throughput of 40,235 trajectories/hour is genuine. It was measured on the existing checkpoints, generation lengths, batching configuration, and inference backend.

Hydrogen extrapolates 25,000/hour across longer mathematics and code generation, two additional architectures, continuous scoring, and corrected contemporary samplers.

That remains unmeasured.

Its own approximately 303,360-rollout upper estimate implies:

| Sustained throughput | GPU time |
|---:|---:|
| 25,000/hour | 12.1 h |
| 12,000/hour | 25.3 h |
| 8,000/hour | 37.9 h |

These estimates exclude important nested discovery reruns, baseline tuning, failures, and integration overhead. Thirty-eight GPU hours are manageable within 27 days. Discovering that the experimental design needs reconstruction after confirmation is considerably worse.

The statistical assumptions are more dangerous.

Hydrogen powers the study around a seven-point advantage over an incorrectly implemented OSE baseline. Our existing separation from k-DPP is approximately zero to one point.

At \(q=0.18\), eight comparisons, familywise \(\alpha=.01\), and 80% power, detecting two points requires approximately **7,450 independent prompts**. Its additional claim of 90% power for 5.5 points at familywise \(\alpha=.05\) requires approximately 960 prompts under the same approximation.

Three seeds do not triple the independent sample size.

**Hydrogen is budgeting to defeat yesterday’s weakest comparator while claiming victory over tomorrow’s strongest.**

---

# 2. Honest concessions and self-audit

## Concession 1 — Hydrogen has a better source of behavioral heterogeneity

My original construction stratifies two random variables governing the first selected positions at two decoding steps.

That might be scientifically elegant and empirically useless.

When multiple positions are committed simultaneously, changing the first sampled position can leave the entire committed set unchanged. At low rank-noise temperatures, several uniform intervals may also map to the same position.

Even when the commit set changes, the final answer may remain identical.

Hydrogen’s schedules intervene throughout decoding. They have a substantially more plausible mechanism for changing reasoning trajectories.

**I concede the representation advantage to Hydrogen.**

## Concession 2 — My theorem could guarantee an improvement too small to measure

Let \(p_j=\bar p+d_j\), with \(\sum_jd_j=0\). For small deviations, the stratification gain is approximately

\[
\Delta_{\text{Pass}}
\approx
\frac12(1-\bar p)^{K-2}\sum_jd_j^2.
\]

For \(K=4,\bar p=.5\), and a stratum accuracy standard deviation of five percentage points, the approximate gain is only **0.125 percentage points**.

That is practically invisible under our budget.

Moreover, marginal preservation prevents improving expected individual accuracy. Hydrogen can deliberately discard weak schedules and improve the marginal sampler itself.

My construction imposes a real opportunity cost.

## Concession 3 — My novelty and evolutionary claims also need discipline

[Learning Stratified Policies](https://arxiv.org/abs/2611.23154) already studies populations optimized for inference-time coverage. [DAST](https://arxiv.org/abs/2609.33038) already demonstrates diversity improvements while preserving output marginals.

AM–GM alone will not carry an A* paper.

My original 16-cell partition space also contains only 2,627,625 balanced partitions. That makes exhaustive and specialized combinatorial optimization credible threats.

Finally, Hydrogen is right that contextual routing deserves an actual experiment. Cross-domain inversion motivates it, although within-domain prediction remains unproven.

**My Round-1 weakness was prioritizing mathematical cleanliness before demonstrating enough conditional heterogeneity to matter.**

---

# 3. Head-to-head verdict

Scores represent prospective scientific potential under successful execution. They are subjective assessments, not predicted reviewer scores.

| Criterion | EvoSched-Router | Original Stratified Sampling | **Lean hybrid** |
|---|---:|---:|---:|
| A* novelty | 7.5 | 8.5 | **9.0** |
| Theoretical rigor | 5.0 | **9.0** | **9.0** |
| Evolutionary irreplaceability | 6.0 | 5.5 | **7.0** |
| Expected sampler competitiveness | **8.0** | 5.5 | 7.5 |
| B200 feasibility | 6.0 | **9.0** | 8.5 |
| 27-day execution safety | 5.0 | 7.5 | **8.0** |

### Expected wins against specific baselines

| Opponent | EvoSched-Router | Original stratification | Hybrid |
|---|---|---|---|
| k-DPP/GDiv | Plausible, routing-dependent | Uncertain | Plausible |
| Faithful OSE-Tuned | Plausible | Guaranteed weak Pass dominance only for identical base | Plausible |
| ReMDM | Unknown | Unknown | Unknown |
| EB-Sampler | Unknown | Unknown | Unknown |
| Random-Pareto | Serious threat | Serious threat | Serious threat |
| Exact/local optimization | Serious threat | Serious threat | Serious threat |

The hybrid wins my recommendation because it supplies experimentally separable scientific claims. It does **not** guarantee the largest raw accuracy improvement.

---

# 4. Converged #1 winning plan — EvoStrata

## 4.1 Exact unified specification

### A. Freeze 16 time-varying schedules

Replace Hydrogen’s adaptive nine-dimensional discovery stage with a preregistered \(4\times4\) schedule bank.

**Four position-ranking rules**

1. Confidence.
2. Top-two margin.
3. Negative entropy.
4. Negative entropy transitioning linearly to margin, using normalized scores.

**Four rank-noise schedules**

1. Constant \(\lambda=.5\).
2. Constant \(\lambda=4\).
3. Linear cooling \(4\rightarrow .5\).
4. Linear heating \(.5\rightarrow4\).

Use the rank-based sampling mechanism

\[
s_i(t)=-\operatorname{rank}_t(i)+\lambda(t)G_i.
\]

Maintain the native commitment budget and identical token-selection semantics across schedules.

This retains Hydrogen’s temporal heterogeneity while eliminating adaptive GPU discovery and its associated leakage.

### B. Evolve balanced contextual partitions

For each prompt, a depth-at-most-two tree selects a partition of the 16 schedules into four groups of four.

Use four step-zero features:

- Mean entropy.
- Entropy standard deviation.
- Mean top-two margin.
- Left–right entropy imbalance.

Use training-fold decile thresholds and minimum leaf support of 48 prompts. Exclude prompt length, digit fractions, and punctuation features from the primary router.

Independently sample one schedule uniformly from each group, execute its trajectory, and randomly permute output assignments.

The reference marginal is explicitly

\[
P_{\mathrm{mix}}(Y\mid x)=
\frac1{16}\sum_{m=1}^{16}P_m(Y\mid x).
\]

Every indexed output preserves this mixture exactly, conditional on the prompt. The original coverage inequality and collision identity survive unchanged.

**Critical limitation:** The guarantee applies against four independent draws from this mixture. It provides no dominance guarantee against individually tuned OSE, k-DPP, GDiv, ReMDM, or EB.

### C. Optimize actual deployment outcomes

Use three objectives:

\[
\max\left(
\widehat{\mathrm{Pass@4}},
\widehat{\mathrm{Vote@4}},
-\#\mathrm{splits}
\right).
\]

Use NSGA-II with population 64, 64 generations, balanced swaps, partition crossover, split mutation, and pruning. Run ten independent optimization seeds.

Select the highest inner-validation Pass solution among candidates within one percentage point of the strongest inner-validation Vote, breaking ties by simplicity.

**Cut** SQD, SoftPass optimization, SmoothVote optimization, adaptive schedule breeding, step-2 prefix branching, MBPP, MaskCross as a headline contribution, and four-model confirmation.

Retain the previous negative results as motivation or appendix evidence.

### D. Make evolutionary value falsifiable

Run identical development banks through:

- Random balanced partitions and simple row/column stratification.
- Exhaustive static balanced partition selection.
- Greedy CART with partition optimization.
- Multi-start pair-swap local search.
- Matched-budget Random-Pareto.
- Logistic contextual selection.
- k-DPP, GDiv, and exhaustive unrestricted four-schedule selection.

Compare at 256, 1,024 and 4,096 objective evaluations, reporting runtime and independent held-out utility. Report exhaustive optimization separately as an unrestricted reference.

If evolution loses, say so.

---

## 4.2 Exact experimental budget

**Primary checkpoints:** LLaDA-8B-Instruct and Dream-v0-Instruct-7B.

Use 240 development prompts per checkpoint, equally divided across GSM8K, Countdown-4, and disjoint MATH training items.

Lock 1,600 independent confirmation prompts comprising 600 GSM8K, 500 Countdown-4, and 500 MATH-500. Assign each prompt to one checkpoint using stratified randomization. Exclude previously inspected items.

| GPU allocation | Trajectories |
|---|---:|
| Development, \(2\times240\times16\times4\) | 30,720 |
| Sampler tuning, \(480\times10\times4\) | 19,200 |
| Confirmation, \(1600\times10\times3\times4\) | 192,000 |
| Integration and correctness checks | 4,096 |
| **Total** | **246,016** |

Projected runtime is 9.84 hours at 25,000/hour or 20.5 hours at 12,000/hour.

The ten confirmation methods are EvoStrata, identical i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, k-DPP, GDiv, exhaustive unrestricted team, OSE-Tuned, ReMDM, and EB-Sampler.

First repair the repository’s [score-noise implementation](src/pilots/idea_d/dllm_backend.py#L326-L339), [inactive remasking](src/pilots/idea_d/dllm_backend.py#L515-L522), and [entropy-budget implementation](src/pilots/idea_d/dllm_backend.py#L656-L666). Follow the published [OSE](https://arxiv.org/html/2612.30508v1), [ReMDM](https://arxiv.org/abs/2503.00307), and [EB-Sampler](https://arxiv.org/html/2505.24857v1) definitions. Label any fixed-budget modifications explicitly.

Primary endpoint is pooled Pass@4. Use four Holm-corrected comparisons against the i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, and OSE-Tuned. Set familywise \(\alpha=.05\). Vote, remaining comparisons, and individual checkpoints are secondary.

Average three fresh decoding replicates within prompt. Use stratified paired prompt-level inference.

---

## 4.3 Exact 27-day schedule and kill criteria

| Period | Deliverables | Hard decision |
|---|---|---|
| **Week 1 — Dec 30–Jan 5** | Baseline repairs, schedule bank, development extraction, nested evaluation, optimizer tournament | Kill unsupported components before confirmation |
| **Week 2 — Jan 6–12** | Freeze configurations, run fresh confirmation, audit latency and stochastic reproducibility | No test-driven redesign |
| **Week 3 — Jan 13–19** | Statistical analysis, theorem proofs, figures, manuscript, adversarial review | Submit abstract **Jan 18** |
| **Week 4 — Jan 20–25** | Reproduction audit, claim calibration, supplementary material, final PDF | Submit full paper **Jan 25** |

These dates follow the [official GECCO 2027 schedule](https://gecco-2027.sigevo.org/Important-Dates).

### First five days — ruthless abort thresholds

| Date | Go criterion | Failure action |
|---|---|---|
| **Dec 30** | Reference parity, zero NaNs, demonstrable remasking, acceptable stochastic checks, projected GPU time ≤24 h | Repair or suspend affected comparisons |
| **Dec 31** | Both models have usable task accuracy, ≤10% truncation, and measurable schedule heterogeneity | Adjust generation budget before freezing |
| **Jan 1** | Nested out-of-fold Pass gain ≥3 pp over i.i.d. mixture, positive on both checkpoints, Vote degradation ≤1 pp | Kill stratification headline |
| **Jan 2** | Contextual partition beats strongest fixed partition by ≥2 pp and retains advantage under within-domain analysis | Remove router if failed |
| **Jan 3** | EA beats strongest matched-budget non-EA optimizer by ≥2 pp or reaches equivalent utility ≥2× faster, reproducible in ≥8/10 optimization seeds; simulated confirmation power ≥80% for intended primary claims | Remove evolutionary superiority claim if failed |

These are screening thresholds, not statistical proof. Power simulation must use measured prompt-level variance after replicate averaging.

**Final publication gate:** Require independently confirmed improvement over the identical mixture and a meaningful optimizer contribution for the full EvoStrata headline. If only the mechanism survives, reposition around sampling. If neither survives, submit the rigorous D4 optimizer-generalization study only if its independent findings warrant a full paper.

No post-confirmation architecture fishing.

---

## 4.4 What stays for ICML / NeurIPS / ICLR

Reserve the broader contribution for a genuinely different research question:

> How far can dependent sampling improve inference-time scaling while preserving a strong pretrained sampler’s marginal distribution?

That follow-up should include continuous noise-space stratification, learned conditional partitions, multiple sampler families, all four checkpoints, \(K\in\{2,4,8,16\}\), executable-code evaluation, and comparisons against antithetic sampling, randomized quasi-Monte Carlo, and learned stratified policies.

Introduce mid-denoising interaction only where its marginal guarantees can be established or its distributional changes explicitly characterized.

---

# Final judgment

**Hydrogen wins on behavioral representation. Astra wins on theoretical control and experimental identifiability. The hybrid is the strongest combined research bet.**

The paper’s decisive question is whether evolution discovers generalizable dependence structures that inexpensive competing optimizers cannot recover at comparable cost.

If the answer is yes, we have a credible GECCO contribution with an A* follow-up.

If the answer is no, another million rollouts and a more elaborate genotype will not rescue the evolutionary claim.
tokens used
39,706
# Round 2 — Astra 6.3: Cross-Examination & Convergence

## Executive verdict

**Hydrogen correctly identifies the architectural bottleneck. Its proposed solution substantially overstates both evolutionary necessity and statistical feasibility. My original proposal has cleaner mathematics but a potentially fatal effect-size problem.**

My revised recommendation is a tightly constrained hybrid:

> **EvoStrata — Contextual Evolution of Marginal-Preserving Diffusion Schedule Portfolios.**

Adopt Hydrogen’s time-varying schedules and contextual routing. Retain my balanced stratification, exact distributional guarantees, and matched-budget optimizer tournament. Eliminate online schedule evolution, unsupported diversity objectives, and premature four-backbone expansion.

Give this architecture **five days to earn the remaining 22**.

---

# 1. Direct attack on Hydrogen’s EvoSched-Router

## Attack 1 — Its supposed evolutionary irreplaceability is an illusion

Hydrogen claims that continuous schedules defeat k-DPP/GDiv and that contextual tree-set optimization makes evolution indispensable.

Its own algorithm contradicts this.

Phase 1 produces 72 cached schedules. Phase 2 selects four-element subsets from precisely that finite archive.

\[
\binom{72}{4}=1,028,790.
\]

My Round-1 exhaustive experiment evaluated all 194,580 four-member teams in approximately 5.6 CPU seconds per backbone. Linear extrapolation suggests roughly 30 seconds for Hydrogen’s archive at the original sample size, before accounting for additional prompts and implementation overhead.

That is an entirely credible exhaustive comparator.

**The deeper problem is that Hydrogen has conflated the size of the joint genotype space with the computational difficulty of optimizing it.**

For a fixed routing tree and additive deployment utility, each leaf can be optimized independently:

\[
\max_{S_1,\ldots,S_L}
\sum_{\ell=1}^{L}U_\ell(S_\ell)
=
\sum_{\ell=1}^{L}\max_{S_\ell}U_\ell(S_\ell).
\]

The advertised \(10^{18}\) combinations therefore provide no compelling complexity argument. Greedy tree construction with exhaustive leaf optimization, alternating optimization, and discrete local search are devastatingly relevant competitors.

Furthermore:

- k-DPP and GDiv can consume the same continuous schedule archive.
- Sobol-72 can challenge whether breeding 24 schedules contributes anything.
- Supervised contextual greedy selection can optimize complementary outcomes directly.
- **CMA-ES is itself an evolutionary algorithm.** Counting it as evidence against non-evolutionary alternatives is a category error.

Hydrogen must establish separate incremental benefits from schedule discovery, contextual routing, and evolutionary optimization. Its proposed experiment entangles all three.

## Attack 2 — The generalization argument and Bayes-gap theorem are unsound

Hydrogen’s proposed Theorem 2 contains a concrete mathematical error.

Knowing that policies 1 and 3 have marginal accuracies \(p\) and \(p-\epsilon\), with zero identical wrong-answer collisions, does not establish

\[
\operatorname{Pass@2}=1-\epsilon(1-p).
\]

Two policies can fail on precisely the same prompts while producing different incorrect answers.

Take \(p=0.5,\epsilon=0.1\). Let policy 3 solve a subset of policy 1’s successful prompts. Whenever both fail, assign distinct wrong answers.

Then \(W_{13}=0\), yet

\[
\operatorname{Pass@2}=0.5,
\]

while Hydrogen predicts \(0.95\).

The construction is repairable by specifying complementary correctness events. Even repaired, it demonstrates marginal-ranking suboptimality. Any competent complementarity-aware optimizer could exploit that gap.

The generalization argument is equally problematic. Even granting a fixed archive and four fixed leaves, the ordinary finite-class Hoeffding bound at \(N=240,\delta=0.05\) gives approximately

\[
\sqrt{\frac{4\log\binom{72}{4}+\log40}{480}}
\approx0.351.
\]

A **35-percentage-point bound** cannot justify confidence in a two-point improvement.

The actual system additionally learns split thresholds and generates schedules adaptively using development outcomes. Treating the resulting archive as fixed invalidates the claimed justification unless discovery is independently separated or included in the complexity analysis.

Worse, my exploratory exhaustive experiment already supplies a warning:

| Dream selection | Development Vote | Previously inspected holdout Vote |
|---|---:|---:|
| Global exact | 59.3% | 56.7% |
| Domain-specific exact | **70.7%** | **52.7%** |

Specialization bought 11.4 points on development and lost four points on the holdout.

Hydrogen proposes substantially more adaptive specialization with approximately 60 examples per domain. A minimum leaf size of 30 provides little protection.

## Attack 3 — Its GPU and statistical budget assumes away the hardest work

The historical B200 throughput of 40,235 trajectories/hour is genuine. It was measured on the existing checkpoints, generation lengths, batching configuration, and inference backend.

Hydrogen extrapolates 25,000/hour across longer mathematics and code generation, two additional architectures, continuous scoring, and corrected contemporary samplers.

That remains unmeasured.

Its own approximately 303,360-rollout upper estimate implies:

| Sustained throughput | GPU time |
|---:|---:|
| 25,000/hour | 12.1 h |
| 12,000/hour | 25.3 h |
| 8,000/hour | 37.9 h |

These estimates exclude important nested discovery reruns, baseline tuning, failures, and integration overhead. Thirty-eight GPU hours are manageable within 27 days. Discovering that the experimental design needs reconstruction after confirmation is considerably worse.

The statistical assumptions are more dangerous.

Hydrogen powers the study around a seven-point advantage over an incorrectly implemented OSE baseline. Our existing separation from k-DPP is approximately zero to one point.

At \(q=0.18\), eight comparisons, familywise \(\alpha=.01\), and 80% power, detecting two points requires approximately **7,450 independent prompts**. Its additional claim of 90% power for 5.5 points at familywise \(\alpha=.05\) requires approximately 960 prompts under the same approximation.

Three seeds do not triple the independent sample size.

**Hydrogen is budgeting to defeat yesterday’s weakest comparator while claiming victory over tomorrow’s strongest.**

---

# 2. Honest concessions and self-audit

## Concession 1 — Hydrogen has a better source of behavioral heterogeneity

My original construction stratifies two random variables governing the first selected positions at two decoding steps.

That might be scientifically elegant and empirically useless.

When multiple positions are committed simultaneously, changing the first sampled position can leave the entire committed set unchanged. At low rank-noise temperatures, several uniform intervals may also map to the same position.

Even when the commit set changes, the final answer may remain identical.

Hydrogen’s schedules intervene throughout decoding. They have a substantially more plausible mechanism for changing reasoning trajectories.

**I concede the representation advantage to Hydrogen.**

## Concession 2 — My theorem could guarantee an improvement too small to measure

Let \(p_j=\bar p+d_j\), with \(\sum_jd_j=0\). For small deviations, the stratification gain is approximately

\[
\Delta_{\text{Pass}}
\approx
\frac12(1-\bar p)^{K-2}\sum_jd_j^2.
\]

For \(K=4,\bar p=.5\), and a stratum accuracy standard deviation of five percentage points, the approximate gain is only **0.125 percentage points**.

That is practically invisible under our budget.

Moreover, marginal preservation prevents improving expected individual accuracy. Hydrogen can deliberately discard weak schedules and improve the marginal sampler itself.

My construction imposes a real opportunity cost.

## Concession 3 — My novelty and evolutionary claims also need discipline

[Learning Stratified Policies](https://arxiv.org/abs/2611.23154) already studies populations optimized for inference-time coverage. [DAST](https://arxiv.org/abs/2609.33038) already demonstrates diversity improvements while preserving output marginals.

AM–GM alone will not carry an A* paper.

My original 16-cell partition space also contains only 2,627,625 balanced partitions. That makes exhaustive and specialized combinatorial optimization credible threats.

Finally, Hydrogen is right that contextual routing deserves an actual experiment. Cross-domain inversion motivates it, although within-domain prediction remains unproven.

**My Round-1 weakness was prioritizing mathematical cleanliness before demonstrating enough conditional heterogeneity to matter.**

---

# 3. Head-to-head verdict

Scores represent prospective scientific potential under successful execution. They are subjective assessments, not predicted reviewer scores.

| Criterion | EvoSched-Router | Original Stratified Sampling | **Lean hybrid** |
|---|---:|---:|---:|
| A* novelty | 7.5 | 8.5 | **9.0** |
| Theoretical rigor | 5.0 | **9.0** | **9.0** |
| Evolutionary irreplaceability | 6.0 | 5.5 | **7.0** |
| Expected sampler competitiveness | **8.0** | 5.5 | 7.5 |
| B200 feasibility | 6.0 | **9.0** | 8.5 |
| 27-day execution safety | 5.0 | 7.5 | **8.0** |

### Expected wins against specific baselines

| Opponent | EvoSched-Router | Original stratification | Hybrid |
|---|---|---|---|
| k-DPP/GDiv | Plausible, routing-dependent | Uncertain | Plausible |
| Faithful OSE-Tuned | Plausible | Guaranteed weak Pass dominance only for identical base | Plausible |
| ReMDM | Unknown | Unknown | Unknown |
| EB-Sampler | Unknown | Unknown | Unknown |
| Random-Pareto | Serious threat | Serious threat | Serious threat |
| Exact/local optimization | Serious threat | Serious threat | Serious threat |

The hybrid wins my recommendation because it supplies experimentally separable scientific claims. It does **not** guarantee the largest raw accuracy improvement.

---

# 4. Converged #1 winning plan — EvoStrata

## 4.1 Exact unified specification

### A. Freeze 16 time-varying schedules

Replace Hydrogen’s adaptive nine-dimensional discovery stage with a preregistered \(4\times4\) schedule bank.

**Four position-ranking rules**

1. Confidence.
2. Top-two margin.
3. Negative entropy.
4. Negative entropy transitioning linearly to margin, using normalized scores.

**Four rank-noise schedules**

1. Constant \(\lambda=.5\).
2. Constant \(\lambda=4\).
3. Linear cooling \(4\rightarrow .5\).
4. Linear heating \(.5\rightarrow4\).

Use the rank-based sampling mechanism

\[
s_i(t)=-\operatorname{rank}_t(i)+\lambda(t)G_i.
\]

Maintain the native commitment budget and identical token-selection semantics across schedules.

This retains Hydrogen’s temporal heterogeneity while eliminating adaptive GPU discovery and its associated leakage.

### B. Evolve balanced contextual partitions

For each prompt, a depth-at-most-two tree selects a partition of the 16 schedules into four groups of four.

Use four step-zero features:

- Mean entropy.
- Entropy standard deviation.
- Mean top-two margin.
- Left–right entropy imbalance.

Use training-fold decile thresholds and minimum leaf support of 48 prompts. Exclude prompt length, digit fractions, and punctuation features from the primary router.

Independently sample one schedule uniformly from each group, execute its trajectory, and randomly permute output assignments.

The reference marginal is explicitly

\[
P_{\mathrm{mix}}(Y\mid x)=
\frac1{16}\sum_{m=1}^{16}P_m(Y\mid x).
\]

Every indexed output preserves this mixture exactly, conditional on the prompt. The original coverage inequality and collision identity survive unchanged.

**Critical limitation:** The guarantee applies against four independent draws from this mixture. It provides no dominance guarantee against individually tuned OSE, k-DPP, GDiv, ReMDM, or EB.

### C. Optimize actual deployment outcomes

Use three objectives:

\[
\max\left(
\widehat{\mathrm{Pass@4}},
\widehat{\mathrm{Vote@4}},
-\#\mathrm{splits}
\right).
\]

Use NSGA-II with population 64, 64 generations, balanced swaps, partition crossover, split mutation, and pruning. Run ten independent optimization seeds.

Select the highest inner-validation Pass solution among candidates within one percentage point of the strongest inner-validation Vote, breaking ties by simplicity.

**Cut** SQD, SoftPass optimization, SmoothVote optimization, adaptive schedule breeding, step-2 prefix branching, MBPP, MaskCross as a headline contribution, and four-model confirmation.

Retain the previous negative results as motivation or appendix evidence.

### D. Make evolutionary value falsifiable

Run identical development banks through:

- Random balanced partitions and simple row/column stratification.
- Exhaustive static balanced partition selection.
- Greedy CART with partition optimization.
- Multi-start pair-swap local search.
- Matched-budget Random-Pareto.
- Logistic contextual selection.
- k-DPP, GDiv, and exhaustive unrestricted four-schedule selection.

Compare at 256, 1,024 and 4,096 objective evaluations, reporting runtime and independent held-out utility. Report exhaustive optimization separately as an unrestricted reference.

If evolution loses, say so.

---

## 4.2 Exact experimental budget

**Primary checkpoints:** LLaDA-8B-Instruct and Dream-v0-Instruct-7B.

Use 240 development prompts per checkpoint, equally divided across GSM8K, Countdown-4, and disjoint MATH training items.

Lock 1,600 independent confirmation prompts comprising 600 GSM8K, 500 Countdown-4, and 500 MATH-500. Assign each prompt to one checkpoint using stratified randomization. Exclude previously inspected items.

| GPU allocation | Trajectories |
|---|---:|
| Development, \(2\times240\times16\times4\) | 30,720 |
| Sampler tuning, \(480\times10\times4\) | 19,200 |
| Confirmation, \(1600\times10\times3\times4\) | 192,000 |
| Integration and correctness checks | 4,096 |
| **Total** | **246,016** |

Projected runtime is 9.84 hours at 25,000/hour or 20.5 hours at 12,000/hour.

The ten confirmation methods are EvoStrata, identical i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, k-DPP, GDiv, exhaustive unrestricted team, OSE-Tuned, ReMDM, and EB-Sampler.

First repair the repository’s [score-noise implementation](src/pilots/idea_d/dllm_backend.py#L326-L339), [inactive remasking](src/pilots/idea_d/dllm_backend.py#L515-L522), and [entropy-budget implementation](src/pilots/idea_d/dllm_backend.py#L656-L666). Follow the published [OSE](https://arxiv.org/html/2612.30508v1), [ReMDM](https://arxiv.org/abs/2503.00307), and [EB-Sampler](https://arxiv.org/html/2505.24857v1) definitions. Label any fixed-budget modifications explicitly.

Primary endpoint is pooled Pass@4. Use four Holm-corrected comparisons against the i.i.d. mixture, strongest fixed partition, strongest non-EA contextual optimizer, and OSE-Tuned. Set familywise \(\alpha=.05\). Vote, remaining comparisons, and individual checkpoints are secondary.

Average three fresh decoding replicates within prompt. Use stratified paired prompt-level inference.

---

## 4.3 Exact 27-day schedule and kill criteria

| Period | Deliverables | Hard decision |
|---|---|---|
| **Week 1 — Dec 30–Jan 5** | Baseline repairs, schedule bank, development extraction, nested evaluation, optimizer tournament | Kill unsupported components before confirmation |
| **Week 2 — Jan 6–12** | Freeze configurations, run fresh confirmation, audit latency and stochastic reproducibility | No test-driven redesign |
| **Week 3 — Jan 13–19** | Statistical analysis, theorem proofs, figures, manuscript, adversarial review | Submit abstract **Jan 18** |
| **Week 4 — Jan 20–25** | Reproduction audit, claim calibration, supplementary material, final PDF | Submit full paper **Jan 25** |

These dates follow the [official GECCO 2027 schedule](https://gecco-2027.sigevo.org/Important-Dates).

### First five days — ruthless abort thresholds

| Date | Go criterion | Failure action |
|---|---|---|
| **Dec 30** | Reference parity, zero NaNs, demonstrable remasking, acceptable stochastic checks, projected GPU time ≤24 h | Repair or suspend affected comparisons |
| **Dec 31** | Both models have usable task accuracy, ≤10% truncation, and measurable schedule heterogeneity | Adjust generation budget before freezing |
| **Jan 1** | Nested out-of-fold Pass gain ≥3 pp over i.i.d. mixture, positive on both checkpoints, Vote degradation ≤1 pp | Kill stratification headline |
| **Jan 2** | Contextual partition beats strongest fixed partition by ≥2 pp and retains advantage under within-domain analysis | Remove router if failed |
| **Jan 3** | EA beats strongest matched-budget non-EA optimizer by ≥2 pp or reaches equivalent utility ≥2× faster, reproducible in ≥8/10 optimization seeds; simulated confirmation power ≥80% for intended primary claims | Remove evolutionary superiority claim if failed |

These are screening thresholds, not statistical proof. Power simulation must use measured prompt-level variance after replicate averaging.

**Final publication gate:** Require independently confirmed improvement over the identical mixture and a meaningful optimizer contribution for the full EvoStrata headline. If only the mechanism survives, reposition around sampling. If neither survives, submit the rigorous D4 optimizer-generalization study only if its independent findings warrant a full paper.

No post-confirmation architecture fishing.

---

## 4.4 What stays for ICML / NeurIPS / ICLR

Reserve the broader contribution for a genuinely different research question:

> How far can dependent sampling improve inference-time scaling while preserving a strong pretrained sampler’s marginal distribution?

That follow-up should include continuous noise-space stratification, learned conditional partitions, multiple sampler families, all four checkpoints, \(K\in\{2,4,8,16\}\), executable-code evaluation, and comparisons against antithetic sampling, randomized quasi-Monte Carlo, and learned stratified policies.

Introduce mid-denoising interaction only where its marginal guarantees can be established or its distributional changes explicitly characterized.

---

# Final judgment

**Hydrogen wins on behavioral representation. Astra wins on theoretical control and experimental identifiability. The hybrid is the strongest combined research bet.**

The paper’s decisive question is whether evolution discovers generalizable dependence structures that inexpensive competing optimizers cannot recover at comparable cost.

If the answer is yes, we have a credible GECCO contribution with an A* follow-up.

If the answer is no, another million rollouts and a more elaborate genotype will not rescue the evolutionary claim.
