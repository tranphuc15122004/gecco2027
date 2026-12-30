## 1. Brutal root-cause diagnosis

### The single most lethal structural flaw

**The paper establishes the value of heterogeneous decoding policies without establishing the incremental value of evolutionary optimization.**

There are three distinct scientific claims.

1. Unmasking order materially affects dLLM reasoning.
2. Complementary decoding policies improve inference-time scaling.
3. Evolution discovers better complementary policies than competing optimization techniques.

The evidence for (1) is strong. The evidence for (2) is promising, subject to the baseline corrections below. The evidence for (3) is presently weak.

GECCO reviewers will interrogate (3). A* ML reviewers will interrogate (2), its generality, and its mechanism.

### New evidence from an exhaustive experiment

The manuscript describes \(M=48\) as non-enumerable. At \(K=4\),

\[
\binom{48}{4}=194,580.
\]

I enumerated **every team on both FP16 development banks**, optimizing actual development Vote@4, breaking ties by Pass@4 and then lexicographic order. I evaluated the selected teams on the existing confirmatory banks.

The exhaustive scan took approximately **5.6 CPU seconds per backbone** using vectorized NumPy.

| Method | LLaDA Pass | LLaDA Vote | Dream Pass | Dream Vote |
|---|---:|---:|---:|---:|
| MO-EvoTeam Knee | 77.3 | 66.0 | 72.0 | 54.7 |
| k-DPP | 77.3 | 68.0 | 71.3 | 54.0 |
| GDiv | 77.3 | 68.0 | 70.7 | 56.0 |
| **Exact Vote-first selection** | **78.0** | **68.0** | 67.3 | **56.7** |
| Exact selection per domain | 76.0 | 66.7 | **74.0** | 52.7 |

All values are percentages. This is an exploratory post-review analysis of an already inspected holdout, not a new confirmatory experiment.

The exact global teams were `[0,11,27,28]` for LLaDA and `[8,10,15,41]` for Dream.

Two conclusions follow.

- Exact deployment-objective optimization already beats the evolutionary knee on Vote for both models.
- Domain-specific optimization substantially improves development Vote but generalizes worse than global selection on both models. D2 has a real overfitting problem before introducing symbolic evolution.

There is an even more damaging detail in the [saved confirmatory results](output/paper_d2/v3_fp16/confirmatory_results.json).

| Backbone | MO team | k-DPP team | MO vs k-DPP Pass wins/losses |
|---|---|---|---:|
| LLaDA | 7, 8, 27, 38 | 7, 8, 27, 39 | 3/3 |
| Dream | 1, 7, 8, 45 | 1, 7, 8, 46 | 2/1 |

**Both optimizers recover 75% identical teams on both backbones.** Increasing \(N\) cannot manufacture a substantive advantage if both methods converge to essentially the same intervention.

### Three baseline defects that must be fixed before submission

These are more urgent than adding another model.

| Baseline | Finding | Required action |
|---|---|---|
| OSE | The implementation adds Gumbel noise directly to confidence scores. Published OSE perturbs negative ordinal ranks. | Implement rank-based OSE and retune its own temperature scale. Rename existing results to score-noise sampling. |
| ReMDM | The remasking allowance is always zero under the reported decoding schedules. | Implement the actual remasking transition and record realized remask counts. |
| EB-Sampler | The implementation uses a cumulative entropy sum with a forced minimum commit count. Published EB subtracts maximum entropy from the sum. | Implement the published criterion and distinguish any fixed-budget modification. |

The [OSE algorithm, Eq. 1](https://arxiv.org/html/2612.30508v1) explicitly uses

\[
s_i=-\operatorname{rank}_i+\lambda G_i.
\]

The [current backend](src/pilots/idea_d/dllm_backend.py#L326-L339) implements \(s_i=p_i+\tau G_i\). These are materially different distributions, particularly when confidence scores saturate.

The [ReMDM loop](src/pilots/idea_d/dllm_backend.py#L515-L522) computes

\[
r_{\max}=\max(0,T_{\rm remaining}-M_{\rm masked}).
\]

Its subsequent commit rule removes \(\lceil M_{\rm masked}/T_{\rm remaining}\rceil\) masks. Starting with \(M_{\rm masked}\ge T_{\rm remaining}\), this preserves that inequality throughout decoding. Consequently, **zero tokens are remasked** at both \(64/20\) and \(128/32\). See the [original ReMDM paper](https://arxiv.org/abs/2503.00307).

The [EB implementation](src/pilots/idea_d/dllm_backend.py#L656-L666) differs from [published Eq. 2](https://arxiv.org/html/2505.24857v1).

Until corrected, withdraw claims of matching these published algorithms. The OSE temperature inversion and compute-multiplier claims also require re-evaluation.

---

## 2. Adversarial critique of D1–D4

GPU estimates below use the observed aggregate throughput of approximately 40,235 original-length trajectories/hour. Longer reasoning generations and block-diffusion backbones require separate calibration.

| Direction | Scientific upside | Fatal risk | Overfitting | Indicative GPU cost | 27-day verdict |
|---|---|---|---|---|---|
| D1 continuous schedules | High | Expensive black-box search with weak optimizer differentiation | Very high | 3–20+ h/model per modest search | Reject as main pivot |
| D2 prompt router | High | Learns dataset identity or length shortcuts | High | 1–3 h extraction, CPU search | Conditional go |
| D3 interacting trajectories | Very high | Interaction destroys cached factorization and can amplify shared errors | Extreme | 10–40+ h/model | A* research |
| D4 scale and rigor | Moderate | Better evidence may establish optimizer equivalence | Low–moderate | 5–12 h with controlled design | Mandatory |
| **D5 stratified sampling** | **Very high** | Conditional strata may carry insufficient success information | Moderate | 0.3–1 h pilot, larger validation needed | **A* priority** |

### D1 — Continuous or symbolic schedules

The premise that k-DPP and GDiv become undefined in continuous spaces is false.

A competitor can sample 128–512 schedules by Sobol sequences, evaluate them on development data, construct behavioral embeddings, and apply k-DPP or greedy selection. Continuous DPP formulations also exist.

CMA-ES, TPE, Bayesian optimization and random search become particularly serious competitors.

For a modest population of 32, 20 generations, 64 prompts and four trajectories,

\[
32\cdot20\cdot64\cdot4=163,840
\]

rollouts are required per optimizer run, approximately 4.1 hours at historical throughput. Five search seeds consume approximately 20 hours before independent testing.

**Verdict:** Continuous dimensionality creates computational difficulty. It does not demonstrate evolutionary necessity.

### D2 — Prompt-adaptive routing

This is the strongest near-term extension because the existing bank supports inexpensive counterfactual CPU evaluation.

Its central unknown is whether initial model features predict **which policies outperform others within the same domain**.

Cross-domain rank inversion alone provides no answer.

Required controls include:

- Domain-ID-only routing.
- Prompt-length-only routing.
- Regularized logistic routing.
- Shallow CART or gradient-boosted routing.
- Contextual k-DPP and conditional greedy selection.
- Within-domain permutation of router features.

My exhaustive per-domain experiment already demonstrates the danger. Dream development Vote increases from \(89/150\) to \(106/150\), while old-holdout Vote decreases from \(85/150\) to \(79/150\).

**Verdict:** Proceed only if conditional policy usefulness survives grouped, nested cross-validation.

### D3 — Coupled multi-trajectory decoding

D3 changes the inference distribution fundamentally. That gives it the greatest scientific potential among D1–D4.

However:

- Early consensus can synchronize incorrect trajectories.
- Enforced disagreement can destroy legitimate high-confidence commitments.
- Token positions across partially generated rationales may have incompatible semantics.
- Existing single-trajectory caches cannot evaluate interactions.
- The MaskCross experiment provides a warning about indiscriminate information exchange.

There is adjacent competition from [S³ trajectory search](https://arxiv.org/abs/2604.06260), [Order-Token Search](https://aclanthology.org/2026.emnlp-main.24/) and [learned scheduling](https://proceedings.mlr.press/v306/xu26ah.html).

Static k-DPP cannot directly reproduce state-dependent interaction. Particle resampling, contextual bandits, hand-designed repulsion and learned controllers can.

**Verdict:** Preserve the interaction idea, impose a mathematically controlled coupling mechanism, and develop it through D5.

### D4 — Scale and rigor

D4 is unavoidable. Correcting the baselines, increasing sample size and testing fresh stochastic realizations will determine whether there is a paper worth scaling.

However, archive pruning, regularization and additional benchmarks cannot establish an evolutionary advantage by themselves.

A plausible outcome is that Random-Pareto remains superior on test hypervolume because its weaker selection pressure reduces finite-sample overfitting. That would itself be an interesting evolutionary computation result.

**Verdict:** Execute immediately. Accept its scientific outcome even if it undermines the current method.

---

## 3. My #1 A* architecture — D5

# Marginal-Preserving Stratified Order Sampling

The central research question should be:

> Can we improve the probability that at least one diffusion trajectory solves a problem while preserving the exact single-trajectory sampling distribution and inference budget?

This gives a cleaner contribution than general-purpose evolutionary schedule optimization.

### 3.1 Representation

Let a frozen rank-based OSE sampler generate

\[
Y=F_\theta(x,U),
\]

where \(U\) contains all random variables used by the sampler.

Represent the first selected position of a Plackett–Luce draw using inverse-CDF sampling. This is distributionally equivalent to selecting the first element through Gumbel ranking.

Use two independent uniforms:

- \(u_1\) for the first position selection at the beginning of decoding.
- \(u_2\) for the first position selection at one-quarter of the decoding horizon.

Partition each uniform into four equal-probability intervals. This creates 16 equiprobable randomization cells.

\[
c=4\lfloor4u_1\rfloor+\lfloor4u_2\rfloor.
\]

For block-diffusion models, define decisions within the currently active block and use normalized progress.

The genotype is a depth-two routing tree:

\[
g=(T,\pi_1,\ldots,\pi_L),\qquad L\le4,
\]

where each leaf stores a permutation \(\pi_\ell\in S_{16}\), decoded into four groups of four cells.

A single leaf has

\[
\frac{16!}{(4!)^4\,4!}=2,627,625
\]

distinct unordered balanced partitions.

Each internal node selects one feature and one threshold from training-set deciles.

**Step-zero features**

1. Mean predictive entropy.
2. Entropy standard deviation.
3. Mean top-two probability margin.
4. Fraction of nearly tied position scores.
5. Fraction of predicted EOS or padding tokens.
6. Entropy difference between early and late positions.
7. Active-block length.
8. Log prompt length.

No labels, verifier outputs or future trajectory information enter the router.

### 3.2 Inference algorithm

For each prompt:

1. Run the ordinary initial model forward pass.
2. Extract the eight features.
3. Traverse the routing tree.
4. Obtain the four balanced cell groups.
5. Independently sample one cell uniformly from each group.
6. Sample the designated uniforms conditionally inside their cells. Draw every remaining random variable independently.
7. Randomly permute the four trajectory assignments.
8. Complete four parallel denoising trajectories.
9. Return ordinary plurality voting or verifier-assisted Pass@4.

The first forward pass can be shared where model semantics permit. The method requires no additional denoising step and no inter-trajectory token exchange.

### 3.3 Theorem — exact marginal preservation and coverage dominance

Fix a prompt \(x\). Partition the sampler's random space into \(K\) equal-probability strata \(A_1,\ldots,A_K\).

Let

\[
p_j=\Pr(Y\text{ correct}\mid U\in A_j,x),
\qquad
\bar p=\frac1K\sum_jp_j.
\]

Independently draw one trajectory within each stratum and randomly permute the outputs.

**Claim 1.** Each individually indexed output has exactly the original sampler's marginal distribution.

**Claim 2.** Stratification weakly dominates i.i.d. sampling on Pass@K.

\[
\begin{aligned}
P_{\rm strat}
&=1-\prod_{j=1}^{K}(1-p_j)\\
&\ge1-(1-\bar p)^K\\
&=P_{\rm iid}.
\end{aligned}
\]

The inequality follows immediately from AM–GM. It is strict when stratum success probabilities differ.

**Claim 3.** Expected pairwise conditional answer collisions decrease.

Let \(q_j(a)\) denote the conditional probability of answer \(a\) in stratum \(j\), and \(\bar q=K^{-1}\sum_jq_j\). For a uniformly chosen pair of distinct trajectories,

\[
C_{\rm iid}-C_{\rm strat}
=
\frac{1}{K(K-1)}
\sum_{j=1}^{K}\|q_j-\bar q\|_2^2
\ge0.
\]

The identity also applies when summing over the subset of incorrect answers, measuring unconditional wrong-answer pair collisions.

This gives an exact mechanistic connection between the intervention, coverage and collision reduction.

**There is no universal Vote@K guarantee.** Stratification can reduce repeated correct answers as well. That tension motivates the multi-objective formulation.

The AM–GM argument itself is elementary. The research contribution must come from the diffusion-specific construction, efficient partition learning, theoretical characterization and demonstrated scaling. Related work already includes [Learning Stratified Policies](https://arxiv.org/abs/2611.23154) and [joint initial noise design](https://arxiv.org/abs/2605.11311). A novelty claim must distinguish this proposal from both.

### 3.4 Objectives and evolutionary search

Use actual deployment objectives:

\[
\begin{aligned}
f_1(g)&=\widehat{\operatorname{Pass}}@4,\\
f_2(g)&=\widehat{\operatorname{Vote}}@4,\\
f_3(g)&=-\text{number of active decision nodes}.
\end{aligned}
\]

Use nested validation to select a final operating point. Report wrong-answer collisions as a mechanistic measurement initially.

Drop SQD from the primary optimization. Its empirical incremental value is currently unsupported.

**Evolutionary operators**

- Balanced crossover that preserves four cells per stratum.
- Within-leaf cell swaps.
- Threshold mutation.
- Feature replacement.
- Subtree crossover and pruning.
- Population 64, 80 generations, 10 independent search seeds.

The important computational property is that development trajectories can be generated **once per randomization cell**, then regrouped offline. Independent replicate banks allow estimation of partition generalization without introducing a GPU call per mutation.

### 3.5 Is evolution mathematically irreplaceable?

**No. None of D1–D5 can honestly guarantee that.**

For a finite genotype space, exhaustive optimization can recover the optimum. A sufficiently expressive RL policy can represent the same decisions. Random search has nonzero probability of recovering any feasible genotype.

The defensible distinctions are:

| Competitor | What D5 changes | Can competitor still win? |
|---|---|---|
| Static k-DPP / GDiv | Selects complementary conditional randomization strata while preserving a base marginal | Yes, through constrained or contextual extensions |
| Random-Pareto | Searches structured balanced partitions and routing trees | Yes |
| Logistic router | Supports nonlinear interactions and structured partition outputs | Yes |
| RL / contextual bandit | Uses reusable full-information development outcomes for feasible partitions | Yes |
| OSE-Tuned | Guarantees Pass dominance over the **same** i.i.d. base sampler | Different tuned samplers can win |
| ReMDM / EB-Sampler | Can potentially serve as alternative base samplers if their randomization supports conditioning | Yes |

The theorem establishes why **stratification** matters. The optimizer comparison establishes whether evolution is a useful way to discover good strata.

That separation is essential.

The most dangerous scientific outcome is that the 16 cells have nearly identical conditional accuracy. Under that outcome, the theoretical improvement is negligible. Kill the architecture early if that occurs.

---

## 4. Experimental blueprint — 1× B200

### 4.1 Models and benchmarks

Use exactly these four checkpoints.

| Model | Role |
|---|---|
| `GSAI-ML/LLaDA-8B-Instruct` | Original masked diffusion |
| `Dream-org/Dream-v0-Instruct-7B` | AR-initialized masked diffusion |
| `inclusionAI/LLaDA2.0-mini` | Block-diffusion MoE |
| `JetLM/SDAR-8B-Chat-b32` | Semi-autoregressive block diffusion |

For the latter two, preserve native block attention, active-mask constraints, logit alignment and cache semantics. Validate against their official generation routines. See the [LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini) and [SDAR](https://huggingface.co/JetLM/SDAR-8B-Chat-b32) model cards.

Describe these as four checkpoints spanning multiple decoding architectures. Calling them four independent model families overstates the architectural independence.

### 4.2 Sample allocation

Under the stated GPU budget I would prioritize a powered pooled comparison over four underpowered independent experiments.

| Benchmark | Unique confirmatory prompts | Prompts per model | Initial generation budget |
|---|---:|---:|---|
| GSM8K | 600 | 150 | 128 tokens / 32 steps |
| MATH-500 | 500 | 125 | 256 tokens / 64 steps |
| Countdown-4 | 500 | 125 | 64 tokens / 20 steps |
| **Total** | **1,600** | **400** | |

Randomly assign each prompt to one model, stratifying benchmark difficulty and MATH subject. Evaluate all compared methods on that same prompt-model pairing.

This supports a pooled inference claim over a prespecified model-task mixture. It does **not** support individually powered claims for every model.

Use 192 separate development prompts per model, with 64 from each domain. Draw mathematics development items from the MATH training partition, explicitly deduplicated against MATH-500. Exclude every previously used GSM8K prompt.

Countdown-4 should contain unique number-multiset/target pairs, with difficulty stratification by minimum solution complexity and number of valid expressions. Verify the actual returned expression.

Retain Sudoku as a diagnostic appendix. Reserve HumanEval and MBPP for the larger follow-up, where generation length, execution infrastructure and code-specific aggregation can be handled properly.

### 4.3 Statistical power

For paired binary comparisons, define

\[
q=P(A\ne B),\quad
\delta=P(A=1)-P(B=1).
\]

A conservative planning approximation is

\[
N\approx
\frac{q\left[
z_{1-\alpha/(2m)}+z_{1-\beta}
\right]^2}{\delta^2}.
\]

With four prespecified primary comparisons, familywise \(\alpha=0.01\), 80% power and \(q=0.20\):

| True absolute gain | Required unique prompts |
|---|---:|
| 8 pp | 467 |
| 5 pp | 1,196 |
| 4 pp | 1,868 |
| 3 pp | 3,320 |
| 2 pp | 7,469 |
| 1 pp | 29,876 |

At \(N=1,600\), approximate detectable effects are:

- **4.32 pp** for \(q=.20\).
- **4.83 pp** for \(q=.25\).
- **5.29 pp** for \(q=.30\).

At \(N=400\) per model, the detectable effect is approximately 8.64 pp for \(q=.20\).

With the original eight-comparison Holm family, 1,600 prompts detect roughly 4.55 pp at \(q=.20\).

**The claim that 300–500 prompts will settle a 1–2 pp difference is statistically indefensible.**

These calculations are planning approximations. Freeze the paired discordance estimate from development and validate exact operating characteristics by simulation before confirmation. No design guarantees \(p_{\rm Holm}<.01\).

### 4.4 Baseline competition

For the GECCO paper, train a constrained depth-two D2 controller using the same bank and actual Pass/Vote objectives.

Run the following optimizer tournament entirely on development data.

| Comparator | Configuration |
|---|---|
| Exact enumeration | All 194,580 static \(K=4\) teams |
| k-DPP | Greedy MAP with tuned quality scaling |
| GDiv | Greedy marginal coverage |
| Conditional k-DPP / GDiv | Per-domain or router-leaf estimates |
| Random-Pareto | Identical feasible representation, objective calls and archive capacity |
| Logistic router | L2-regularized per-policy or per-team outcome prediction |
| Contextual bandit | LinUCB and linear Thompson sampling with frozen test policy |
| BO | TPE or random-forest surrogate for mixed discrete variables |
| CMA-ES | Random-key encoding for teams or balanced partitions |
| Simple RL | REINFORCE with a learned baseline and the same feature set |
| CART / boosted trees | Direct prediction of development team utility |
| Domain-only selector | Exact Vote-first team per domain |
| OSE-Tuned | Faithful rank-based sampler, development grid \(\lambda\in\{0.5,1,2,4\}\) |
| ReMDM | Faithful remasking transitions, three development settings |
| EB-Sampler | Published entropy criterion, three development settings |

CMA-ES is itself evolutionary. Include it as an alternative evolutionary family, alongside genuinely non-evolutionary comparators.

Evaluate optimizer performance at 256, 1,024 and 4,096 unique objective evaluations with 10–20 search seeds. Report CPU time, held-out utility, attainment curves and generalization gaps. Give supervised methods access to the same development outcomes.

The four prespecified primary GECCO comparisons should pit the locked evolutionary router against:

1. Strongest development-selected static selector, including exhaustive search.
2. Strongest development-selected non-evolutionary structured optimizer.
3. Logistic router.
4. Faithful OSE-Tuned.

Primary endpoint is verifier-free Vote@4. Pass@4, HV3 and per-model analyses are secondary. Include ReMDM and EB-Sampler in the additional online audit and promote them to full confirmation if resources permit.

For D5, change the primary endpoint to Pass@4 and include its identical i.i.d. base sampler as the mandatory mechanistic control.

### 4.5 Fresh online protocol

The present extraction code reuses fixed policy seeds across prompts. That creates a risk of selecting favorable random-number realizations as part of the policy.

For the new experiment:

- Freeze prompt IDs, checkpoint revisions, feature definitions, aggregation and method configurations before testing.
- Assign random streams by `(split, model, prompt_id, replicate, trajectory, randomness_type)`.
- Use independent development and confirmation seed namespaces.
- Run three fresh online replicates per prompt-method pair.
- Use common random numbers across methods where their sampling semantics permit.
- Never treat three realizations of one prompt as three independent questions.
- Average paired method differences within prompt, then perform stratified prompt-level inference.
- Use a studentized paired test or stratified paired bootstrap with prompt clustering, with single-replicate exact McNemar as sensitivity analysis.
- Report confidence intervals, raw and Holm-adjusted p-values, absolute gains, discordance counts, actual NFE, peak memory and wall-clock latency.

Report the full seed distribution of optimizer performance separately from decoding variance.

### 4.6 GPU ledger

The existing historical rate is approximately 11.18 trajectories/s.

| Component | Trajectories |
|---|---:|
| Development, 4 models × 192 prompts × 48 policies × 2 draws | 73,728 |
| OSE, ReMDM and EB development tuning, ten configurations × four draws | 30,720 |
| Five primary methods × 1,600 prompts × 3 replicates × 4 | 96,000 |
| Ten additional methods × 192 stratified prompts × 3 replicates × 4 | 23,040 |
| Integration and correctness checks | 4,096 |
| **Total** | **227,584** |

At the old measured rate, this requires **5.66 GPU hours**.

At six trajectories/s, it requires **10.54 hours**. At five trajectories/s, it requires **12.64 hours**.

Thus the 12-hour plan requires roughly **5.27 sustained trajectories/s**, before setup overhead.

This is a conditional budget. MATH-500 and the two new backbones have unmeasured throughput. The historical 68-minute run cannot establish their cost.

If throughput is insufficient, prioritize corrected baselines and independent prompt count. Reduce secondary audit size and duplicated deterministic development draws first.

### 4.7 Strict Days 1–5 gates

| Day | Required experiment | Go condition | No-Go consequence |
|---|---|---|---|
| **1 — Dec 30** | Correct OSE, ReMDM, EB and measure all four adapters | Deterministic reference parity, stochastic distribution checks, realized remasking, projected runtime ≤12 h | Suspend published-baseline claims and reduce architecture breadth if necessary |
| **2 — Dec 31** | Fresh pilot, approximately 64 prompts/domain on original models | Useful accuracy range, acceptable truncation, stable extraction, measurable policy differences | Adjust generation length or remove failed benchmark from confirmatory plan |
| **3 — Jan 1** | Nested grouped D2 evaluation | ≥3 pp pooled Vote improvement over strongest static method, positive on both original models, meaningful gain over domain-only routing | Kill D2 headline |
| **4 — Jan 2** | Matched-budget optimizer tournament | EA ≥2 pp ahead of best non-EA router on grouped validation or ≥2× cheaper to reach equal prespecified utility, stable across search seeds | Remove evolutionary superiority claim |
| **5 — Jan 3** | Replication, power simulation and protocol freeze | Predicted detectable effect under measured discordance fits budget, no baseline defects, no material seed instability | Ship a calibrated D4 study or reconsider full-paper submission |

For MATH, investigate truncation explicitly. An apparent accuracy improvement caused by one policy producing shorter answers is a different mechanism from improved reasoning.

The D2 and optimizer thresholds are screening gates. They do not replace independent significance testing.

---

## 5. GECCO versus A* strategy

### GECCO 2027 — January 25

**Ship a rigorous evolutionary machine learning study of policy-team selection and its generalization limits.**

Suggested title:

> **When Does Evolution Improve Diffusion-LM Decoding? Multi-Objective Policy Teams under Finite Evaluation Budgets**

The paper should contain:

1. Verified policy heterogeneity and architectural inversion.
2. Corrected contemporary sampler comparisons.
3. Exact optimization at \(M=24,48,\ K=4\).
4. Genuine large-space optimization at \(K=8\).
5. Matched-budget search and generalization curves.
6. Fresh online multi-seed confirmation.
7. Conditional symbolic routing only if Days 3–4 pass.

The strongest possible GECCO contribution may be identifying a regime transition:

> At small development sizes, stronger optimization increases selection overfitting. At sufficient data or search-space complexity, structured evolutionary search improves held-out portfolio utility.

That hypothesis is falsifiable, directly relevant to evolutionary computation, and explains the current Random-Pareto findings. It needs experimental verification.

### Schedule

| Dates | Deliverable |
|---|---|
| Dec 30–Jan 3 | Baseline repairs, architecture gates, protocol freeze |
| Jan 4–8 | Development extraction and CPU optimizer tournament |
| Jan 9–12 | Locked online confirmation |
| Jan 13–15 | Statistical audit, figures and manuscript restructuring |
| Jan 16–17 | Independent adversarial review |
| **Jan 18** | Submit abstract |
| Jan 19–22 | Reproducibility audit and final revisions |
| Jan 23–24 | Final PDF and submission checks |
| **Jan 25** | Submit full paper |

The [official GECCO dates](https://gecco-2027.sigevo.org/Important-Dates) confirm both deadlines.

### ICML / NeurIPS / ICLR follow-up

Develop D5 independently as a general inference-time sampling contribution.

Suggested title:

> **Stratifying the Order: Marginal-Preserving Test-Time Scaling for Diffusion Language Models**

A credible A* paper would require:

- Exact marginal-preservation and coverage theory.
- Strong comparison against random stratification, antithetic order noise, Latin hypercube sampling and learned stratified policies.
- Demonstrated benefit beyond the identical i.i.d. base sampler.
- Multiple sampler families and architectural regimes.
- \(K\in\{2,4,8,16\}\) scaling.
- Larger mathematical and executable-code evaluations.
- A learned-versus-handcrafted partition comparison.
- Evidence that the gain persists under matched latency and NFE.

If logistic routing or BO discovers equally good partitions, use that result. The A* contribution remains scientifically meaningful because the distributional intervention has independent theoretical value.

## Final decision

| Strategy | My assessment |
|---|---|
| Submit current manuscript unchanged | **Reject recommendation** |
| D1 immediately | Excessive compute and optimization risk |
| D2 alone | Insufficient protection against routing overfit |
| D3 immediately | Excessive implementation risk |
| **D4 + gated D2** | **Best GECCO strategy** |
| **D5 marginal-preserving stratification** | **Best A* research bet** |

The highest-priority discovery from this review is that the strongest published sampler comparisons are currently compromised, and exhaustive four-member selection is inexpensive enough to challenge the central evolutionary argument directly.

**Fix those two problems before spending GPU time enlarging the experiment.** A clear accept requires discovering a reproducible scientific effect that survives strong competing explanations. More rollouts alone will not deliver it.
