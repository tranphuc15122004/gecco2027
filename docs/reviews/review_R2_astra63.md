# Working Peer-Review Draft — GECCO 2027

**Manuscript:** MO-EvoTeam: Fault-Tolerant Multi-Objective Evolution of Transferable Unmasking Order Teams for Masked Diffusion Language Models  
**Primary track:** EMO — Evolutionary Multiobjective Optimization  
**Secondary track:** EML — Evolutionary Machine Learning  
**Review scope:** Strictly double-blind assessment of the supplied manuscript dossier. No external references, artifacts, or unpublished results were consulted.

## 1. Review Verdict & Scores

| Criterion | Score / Assessment |
|---|---:|
| **Overall Score** | **5/10** |
| **Recommendation** | **Weak Reject** |
| Reviewer Confidence | 5/5 |
| Novelty | 6/10 |
| Technical Soundness | 5/10 |
| EMO/GECCO Fit | 5/10 |
| Experiments & Baselines | 6/10 |
| Statistical Rigor & Claim-Evidence Alignment | 3/10 |
| Clarity & Story | 6/10 |

**PC-level verdict.** The manuscript establishes a potentially useful inference-time ensemble selection problem for masked diffusion language models. The empirical evidence supports heterogeneous unmasking policies and their potential advantages over repeated sampling from the specified OSE configuration. It does not establish that evolutionary multiobjective optimization is necessary, that the proposed algorithm reliably improves upon strong subset-selection alternatives, or that its reported statistical significance survives an appropriate treatment of dependent observations.

The most consequential problem is that the manuscript's strongest positive result concerns **policy-bank construction and selection**, whereas its central algorithmic contribution concerns **Memetic NSGA-II**. The experimental design does not adequately isolate these contributions.

There are also numerical inconsistencies requiring reconciliation before the results can be considered fully auditable.

**I would vote against acceptance in the current form.** The paper is closer to a potentially competitive EML application paper than a Clear-Accept EMO contribution.

---

## 2. Paper Summary & Key Strengths

- **Problem formulation.** The manuscript formulates inference-time unmasking policy selection as fixed-cardinality multiobjective ensemble optimization, jointly considering verifier-assisted coverage and verifier-free consensus.
- **Empirical motivation.** Section 3.1 documents substantial policy sensitivity, including LLaDA Sudoku accuracy ranging from 0% to 78% and a specific policy changing from 78% on LLaDA to 0% on Dream.
- **Computational decomposition.** Separating GPU policy-bank extraction from CPU subset optimization permits extensive controlled comparisons over cached outcomes. The six banks contain 10,800 reported rollouts.
- **Meaningful baseline effort.** Tables A–B include k-DPP, Greedy-Submodular, single-objective evolution, scalarization, matched-budget Random-Pareto, and component ablations. These comparisons expose genuine weaknesses in the proposed method.
- **Informative negative findings.** The 115 wrong-parent-pair MaskCross pilot, confidence-offset analysis, and Dream sub-bank result provide useful evidence for further investigation, although their current mechanistic interpretations are overstated.

---

## 3. Fatal Flaws / Rejection Triggers (PC-Meeting Blockers)

### 3.1 Blocker 1 — The evolutionary optimizer has no established necessity or competitive advantage

Section 4.2 introduces Memetic NSGA-II with population 48, 60 generations, intersection-preserving crossover, mutation, and local search.

The principal search problem contains exactly

\[
\binom{24}{4}=10{,}626
\]

candidate teams.

Section 6 explicitly acknowledges that exhaustive enumeration is practical on CPU. Nevertheless, the dossier provides no exact Pareto-front benchmark.

This omission is particularly serious given the available results.

| Method | LLaDA HV3 | LLaDA Full HV | Dream HV3 | Dream Full HV |
|---|---:|---:|---:|---:|
| Scalarized-Sweep | 0.4686 | 0.4686 | 0.3548 | 0.3548 |
| Random-Pareto | **0.4705** | 0.4705 | 0.3625 | 0.3625 |
| MO-EvoTeam v2 | 0.4593 | **0.4847** | **0.3634** | **0.3922** |

Random-Pareto receives approximately the same number of unique evaluations as MO-EvoTeam, around 1,155–1,164.

On LLaDA, both Random-Pareto and Scalarized-Sweep exceed MO-EvoTeam on the restricted three-point metric. On Dream, the HV3 difference between MO-EvoTeam and Random-Pareto is only 0.0009, calculated from Table B.

Even for Full HV, Section 5.5 reports the following Holm-adjusted results.

| Comparison | LLaDA | Dream |
|---|---:|---:|
| MO vs Random-Pareto | 0.2227 | 0.0293 |
| MO vs Scalarized-Sweep | 0.1250 | 0.0625 |

Only one of these four comparisons reaches the conventional significance threshold under the manuscript's own disputed statistical procedure.

The argument that larger banks would eventually require evolutionary optimization is hypothetical. The submitted evidence concerns the bank actually evaluated.

**PC consequence:** The manuscript does not demonstrate why an EMO researcher should prefer the proposed optimizer over exact enumeration, random candidate generation followed by nondominated filtering, or scalarized optimization.

This is my strongest track-specific rejection trigger.

### 3.2 Blocker 2 — Statistical pseudo-replication undermines the headline significance claims

Sections 5.1 and 5.5 use:

- Ten randomly overlapping stratified 50/50 splits.
- Ten evolutionary seeds per split.
- Split-level Wilcoxon signed-rank tests with Holm correction.
- Pooled seed-0 Wilson intervals and exact McNemar tests with \(N=750\).

Each model has only **150 underlying tasks**, including 50 per domain.

The 750 pooled test observations are repeated evaluations of those tasks across overlapping splits. They cannot be treated as 750 independent task observations.

Moreover, shared training observations induce dependence between fitted teams across splits. Averaging evolutionary seeds reduces optimizer randomness but does not generate additional independent tasks.

The most problematic examples are the Dream comparisons in Section 5.5:

| Comparison | Wilcoxon \(p_{\text{Holm}}\) | Pooled McNemar \(p\) |
|---|---:|---:|
| MO vs Greedy, Vote@4 | 0.0391 | 0.00061 |
| MO vs v1, Vote@4 | 0.1523 | 0.00791 |

The pooled McNemar results cannot be used to rescue otherwise nonsignificant comparisons. The two procedures also differ in aggregation and multiplicity handling.

Holm correction addresses multiple comparisons. It does not repair dependence or invalid underlying sampling assumptions.

Consequently, neither the reported \(p\)-values nor the pooled Wilson intervals provide sufficient support for the Abstract's confirmatory language.

**PC consequence:** I would treat the current results primarily as descriptive estimates. The statistical evidence for algorithmic superiority requires reconstruction.

### 3.3 Blocker 3 — No reliable separation from strong deployable baselines

The practical application requires selecting a team before observing test outcomes. The relevant comparison therefore includes the quality of the selected deployment team.

| Model | Method | Pass@4 | Vote@4 | SingleHV |
|---|---|---:|---:|---:|
| LLaDA | Greedy | **0.7400** | 0.5987 | 0.4436 |
| | k-DPP | 0.7360 | 0.6040 | 0.4456 |
| | SO-EvoTeam | 0.7347 | 0.6120 | 0.4509 |
| | MO-Knee | 0.7307 | **0.6201** | **0.4543** |
| Dream | Greedy | 0.6480 | 0.4973 | 0.3232 |
| | k-DPP | 0.6453 | **0.5387** | 0.3484 |
| | MO-Knee | **0.6523** | 0.5349 | **0.3496** |

For LLaDA, MO-Knee loses coverage to all three strong alternatives shown above.

For Dream, k-DPP exceeds MO-Knee on Vote@4, and the SingleHV advantage is only 0.0012.

Section 5.5 reports:

- LLaDA SingleHV versus k-DPP, Greedy, and SO-EvoTeam: \(p_{\text{Holm}}=1.0000\).
- LLaDA Vote@4 versus these methods: \(p_{\text{Holm}}=0.1523\).
- Dream SingleHV versus k-DPP: \(p_{\text{Holm}}=1.0000\).
- Dream Vote@4 versus k-DPP: \(p_{\text{Holm}}=0.9688\).

These results do not demonstrate superiority. They also do not establish equivalence.

The large improvements over OSE are insufficient to identify the contribution of evolution because considerably simpler policy-bank methods also improve on OSE.

**PC consequence:** The manuscript establishes the competitiveness of heterogeneous policy selection, but the incremental value of MO-EvoTeam over strong selection methods remains unresolved.

### 3.4 Blocker 4 — Full-front hypervolume creates a structural comparison advantage

Section 5.2 compares the test-space hypervolume of an entire MO-EvoTeam archive against singleton outputs from k-DPP, Greedy, Top-K, and other methods.

With reference point \((0,0)\), a singleton achieves

\[
HV(\{(P,V)\})=PV.
\]

For an archive \(A\),

\[
HV(A)=\lambda\left(
\bigcup_{(P,V)\in A}[0,P]\times[0,V]
\right).
\]

Adding points cannot reduce hypervolume. A larger archive consequently has more opportunities to cover complementary regions of test space.

Full-front HV is a legitimate archive-quality measure when archive generation and reporting budgets are comparable. Here, it conflates optimizer quality, archive cardinality, and the availability of multiple candidate deployment decisions.

The Abstract's claim of the highest Full-Front HV is also contradicted by its own ablations.

| Model | MO-EvoTeam v2 | Without SoftPass |
|---|---:|---:|
| LLaDA | 0.4847 | **0.4861** |
| Dream | 0.3922 | **0.3956** |

Additionally, LLaDA's restricted HV3 ranking reverses the Full HV narrative.

- Random-Pareto: **0.4705**
- Scalarized-Sweep: **0.4686**
- MO-EvoTeam: **0.4593**

**PC consequence:** The principal EMO metric does not support the broad claim that the proposed method produces superior trade-offs under comparable deployment constraints.

### 3.5 Blocker 5 — Variant selection and numerical provenance are insufficiently controlled

The manuscript promotes SQD for in-model performance, A-SQD for transfer, Memetic 1-Swap as an algorithmic component, SoftPass as fault tolerance, and Z-Vote as a calibration extension. The evidence does not consistently support these choices.

More seriously, several reported numerical summaries require reconciliation.

**Example A — Dream per-domain results.**

Section 5.3 reports MO-Knee Pass@4 of 0.872, 0.612, and 0.668 across three equally sized domains. Their arithmetic mean is

\[
\frac{0.872+0.612+0.668}{3}=0.7173,
\]

whereas Table B reports 0.6523.

For Dream k-DPP, the same calculation gives

\[
\frac{0.892+0.592+0.668}{3}=0.7173,
\]

whereas Table B reports 0.6453.

These differences might arise from independently fitted domain-specific teams, different splits, or different aggregation procedures. The dossier does not explain the discrepancy.

**Example B — SingleHV aggregation.**

Dream OSE reports:

\[
\bar P=0.5365,\quad \bar V=0.3597,\quad
s_P=0.0355,\quad s_V=0.0277.
\]

If all quantities use the same observations and aggregation level,

\[
E[PV]=E[P]E[V]+\operatorname{Cov}(P,V),
\]

and the covariance magnitude cannot exceed the product of the standard deviations.

However,

\[
0.1979 >
0.5365(0.3597)+0.0355(0.0277).
\]

The reported SingleHV therefore requires a different aggregation hierarchy or an explanation of how the statistics were computed.

**PC consequence:** The numerical reporting is not sufficiently transparent to independently establish that the main, domain-specific, and statistical tables describe the same evaluation protocol.

---

## 4. Major Comments (Actionable)

### M1. Establish whether evolutionary search contributes anything beyond the objectives

**Location** | Sections 3.4, 4.2, 5.1–5.3, 6.2.

**Observation** | The exact training Pareto front is computationally accessible, yet unavailable in the results. NSGA-II uses approximately 1,155–1,164 unique evaluations per run from 10,626 possible teams.

**Why It Matters** | Without the exact front, it is impossible to distinguish objective quality, optimization error, selection error, and generalization error. Approximate search may even generalize better through implicit regularization, which would be an interesting finding requiring direct evidence.

**Concrete Requested Action** | Enumerate all feasible teams for each training split and report:

- Exact training-space three-objective hypervolume.
- Approximation quality relative to the exact training front.
- Exact Pareto-solution recovery and archive cardinality.
- Hypervolume versus unique evaluations and CPU time.
- Held-out performance using identical deployment rules for exact search, NSGA-II, Random-Pareto, and Scalarized-Sweep.
- The marginal contribution of crossover, mutation, and local search under matched budgets.

Include a substantially larger search problem if scalable evolutionary optimization remains the principal contribution.

### M2. Rebuild statistical inference around independent tasks

**Location** | Sections 5.1, 5.5, 6.7.

**Observation** | Overlapping split-level outcomes and repeated task-level observations are used for confirmatory significance claims.

**Why It Matters** | Algorithm seeds, split assignments, tasks, and domains represent different sources of uncertainty. Current inference does not adequately distinguish them.

**Concrete Requested Action** | Use an untouched independent test set for the cleanest confirmatory comparison. For the existing banks:

- Generate non-overlapping outer test folds with train-only team selection.
- Retain task identifiers and paired predictions.
- Report paired task-level effect sizes and uncertainty, preserving domain stratification.
- Account for dependence induced by overlapping training sets when making inference about the learning procedure.
- Include corrected repeated-resampling analysis as a sensitivity check.
- Report evolutionary-seed variability separately.
- Specify the complete Holm testing families, including endpoints and variants.

Remove the pooled \(N=750\) Wilson and McNemar analyses as evidence of independent-task significance.

A non-overlapping test-fold design prevents duplicate test observations within one partition but does not automatically eliminate dependence between fitted models.

### M3. Separate archive evaluation from deployment evaluation

**Location** | Sections 4.2, 5.1–5.3, 6.4.

**Observation** | The manuscript primarily emphasizes unrestricted archive HV while offering Knee, Cov, and Vote deployment points.

The deployment rankings are unstable.

| Model | Selection rule | Pass@4 | Vote@4 | SingleHV |
|---|---|---:|---:|---:|
| LLaDA | Knee | 0.7307 | **0.6201** | **0.4543** |
| | Cov | **0.7347** | 0.6133 | 0.4516 |
| | Vote | 0.7293 | 0.6185 | 0.4526 |
| Dream | Knee | 0.6523 | 0.5349 | 0.3496 |
| | Cov | 0.6464 | 0.5216 | 0.3377 |
| | Vote | **0.6560** | **0.5480** | **0.3599** |

The Vote-oriented rule does not maximize observed Vote on LLaDA. The coverage-oriented rule does not maximize observed Pass on Dream.

**Why It Matters** | Choosing the strongest reported selector separately for each architecture after seeing test performance introduces model-selection bias. The LLaDA and Dream results also demonstrate that train-space preference weights do not necessarily produce the desired test-space behavior.

**Concrete Requested Action** | Define three distinct evaluations:

1. **Primary deployment evaluation** using a single predeclared train-only selector.
2. **Restricted archive evaluation** using equal maximum archive cardinality and comparable train-only selection procedures.
3. **Unrestricted archive evaluation** as a supplementary diagnostic, accompanied by archive sizes and search budgets.

Explain precisely how Random-Pareto and Scalarized-Sweep obtain HV3 and why their HV3 and Full HV entries are identical in both tables.

Evaluate selection stability across seeds and splits, including how often Knee, Cov, and Vote return the same team.

### M4. Simplify the method and enforce variant discipline

**Location** | Sections 4.2–4.3, Tables A–B, Section 6.5.

**Observation** | Several promoted components have negligible, inconsistent, or negative incremental effects.

| Component | Evidence | Reviewer assessment |
|---|---|---|
| Memetic 1-Swap | LLaDA SingleHV 0.4544 without vs 0.4543 with, Dream 0.3496 both | Redundant at the evaluated budget |
| SoftPass | Removing it increases Full HV on both models | Mixed contribution |
| SmoothVote | Removing it lowers LLaDA Vote from 0.6201 to 0.5872 but increases Dream Vote from 0.5349 to 0.5368 | Architecture-dependent |
| SQD | Removing \(f_3\) reduces SingleHV from 0.4543 to 0.4354 and 0.3496 to 0.3311 | Promising component |
| A-SQD | SingleHV decreases to 0.4467 and 0.3386 | In-model benefit unsupported |
| Z-Vote | LLaDA Knee improves from 0.6201 to 0.6331, Dream declines from 0.5349 to 0.5317 | Mixed calibration effect |

**Why It Matters** | The manuscript risks presenting a collection of retrospectively selected improvements as a unified algorithm. Section 6 explicitly acknowledges that \(\alpha_w=0.35\) was not cross-validated.

**Concrete Requested Action** | Establish one default configuration before evaluation. Remove Memetic 1-Swap from the central contribution unless a limited-budget or larger-bank experiment demonstrates a reproducible advantage.

Evaluate \(\alpha_w\), including the SQD endpoint, using training-only sensitivity analysis. Any adaptive choice between SQD and A-SQD must occur inside the model-selection procedure.

Report the experimental costs of each component and distinguish exploratory variants from confirmatory results.

### M5. Resolve the policy-bank confound and strengthen inference-time baselines

**Location** | Sections 1.2, 2, 5.1–5.3, 6.6–6.8.

**Observation** | The Dream sub-bank finding directly challenges the necessity of the full factorial design.

| Dream configuration | Pass@4 | Vote@4 | SingleHV |
|---|---:|---:|---:|
| Full 24 policies | 0.652 | 0.535 | 0.3496 |
| Confidence-only 8 policies | **0.665** | **0.552** | **0.3680** |

The smaller bank has lower oracle coverage, 0.753 versus 0.873, but produces better selected deployment teams.

Meanwhile, OSE uses a specific configuration of uniform prior, confidence scoring, and temperature 0.35. No corresponding tuning study is reported.

**Why It Matters** | Improvements could arise primarily from policy diversification, better inductive bias, or reduced selection overfitting. The current design does not disentangle these effects.

**Concrete Requested Action** | Compare the following under identical training and test protocols:

- Exact and approximate search on the full and reduced banks.
- k-DPP, Greedy, and Random-Pareto on the same reduced banks.
- Repeated sampling from a train-selected individual heuristic.
- Train-selected OSE configurations and appropriate heterogeneous sampling controls.

Add matched-compute comparisons against applicable ReMDM, UnMaskFork, and Evolutionary Decoding configurations. Where exact matching is infeasible, report the actual computational and information requirements.

Separate comparisons against methods requiring external supervision or reward models.

### M6. Calibrate transfer and generalization claims

**Location** | Abstract, Sections 1.1–1.3, 5.3–5.4.

**Observation** | The evidence for transfer superiority is directional and endpoint-dependent.

| Transfer setting | SQD | A-SQD | k-DPP |
|---|---:|---:|---:|
| LLaDA → Dream | 0.607/0.533 | **0.627/0.553** | 0.607/0.533 |
| Dream → LLaDA | 0.733/0.593 | 0.733/0.593 | 0.733/0.593 |
| LODO average | 0.660/0.553 | 0.660/**0.560** | **0.663**/0.543 |

A-SQD provides no improvement over SQD or DPP for combined Dream → LLaDA transfer. Top-K achieves Vote 0.607 in that direction, and v1 achieves Pass 0.753.

On Countdown-3, the weakness is systematic.

| Setting | MO Pass/Vote | OSE-K4 Pass/Vote |
|---|---:|---:|
| LLaDA | 0.560/0.424 | **0.579/0.476** |
| Dream | **0.612**/0.244 | 0.520/**0.256** |
| Dream → LLaDA, SQD | 0.480/0.320 | **0.588/0.492** |

**Why It Matters** | A general transferable-order-policy claim requires robustness across directions, task types, and aggregation settings. An average can conceal substantial negative transfer.

**Concrete Requested Action** | Report each transfer fold separately with paired uncertainty. Specify whether source and target models share the same underlying task instances. If they do, distinguish cross-model transfer on shared prompts from transfer to unseen prompts on another architecture.

Investigate Countdown-3 separately, including canonicalization, multiple valid solutions, extraction failures, and whether answer voting fragments equivalent correct outputs.

Clearly distinguish transductive Z-Vote using unlabeled target confidences from deployment requiring no target calibration data.

### M7. Correct the Abstract and Introduction's claim–evidence mismatch

**Location** | Abstract, Sections 1.1–1.3, 3.3–3.4.

**Observation** | Several central claims exceed the evidence supplied.

| Manuscript claim | Evidence-based assessment |
|---|---|
| “Highest Full-Front 2D Hypervolume on both models” | Contradicted by the without-SoftPass ablation in both tables. |
| Significant Pass and Vote improvements over OSE | Section 5.5 does not supply the corresponding Pass@4 Wilcoxon results. Existing significance analysis also has dependence problems. |
| Significant improvements over v1 | The cited LLaDA values 0.0234 and 0.0312 correspond to Vote and SingleHV. Dream Vote gives 0.1523. |
| “Near-orthogonal cross-domain rankings” | Dream Sudoku versus GSM8K has \(\rho=0.500,\ p=0.013\). |
| Rankings “flip across architectures” | Individual inversions exist, while combined cross-model rank correlation is positive, \(\rho=0.614,\ p=0.001\). |
| A-SQD leads transfer | Supported for selected endpoints and directions only. |
| MaskCross demonstrates why crossover fails | The reported rescue rates establish an empirical negative result under a restricted pilot. No direct mechanism is identified. |
| “Zero test leakage” | Train-only optimization is described, but Section 3.4 uses test performance to inform method development. Independent confirmatory evaluation is not demonstrated. |

**Why It Matters** | The Abstract currently combines favorable outcomes from different variants, endpoints, and analysis protocols. This makes the evidence appear more uniform than the tables support.

**Concrete Requested Action** | Rewrite the principal claim around the observed heterogeneity of order policies, the advantage of selected teams over the evaluated OSE configuration, and the mixed competitiveness of the proposed multiobjective procedure against strong bank-selection alternatives.

Disclose the exploratory role of the v1 diagnostic test splits and reserve confirmatory language for independent validation.

---

## 5. Minor Comments, Theory/Presentation & Figure Critique

### 5.1 Theoretical correctness and contribution

#### A. The SoftPass limiting argument is mathematically incorrect as written

Section 4.2 defines

\[
f_1(S)=\frac1{|I_{\mathrm{tr}}|}
\sum_i(1-\delta^{m_i(S)}).
\]

The claim that the objective interpolates to mean individual accuracy as \(\delta\to1^-\) is incorrect for the unnormalized expression.

For every fixed \(m\),

\[
\lim_{\delta\to1^-}(1-\delta^m)=0.
\]

A properly normalized expression would be

\[
\widetilde f_1(S)=
\frac1{|I_{\mathrm{tr}}|}
\sum_i\frac{1-\delta^{m_i(S)}}{1-\delta^K}.
\]

Then

\[
\lim_{\delta\to1^-}\widetilde f_1(S)
=
\frac1{|I_{\mathrm{tr}}|}\sum_i\frac{m_i(S)}K.
\]

This normalization preserves rankings for fixed \(K\) and \(\delta\).

The monotonicity and submodularity claim is otherwise straightforward. The marginal contribution of a correct additional policy is proportional to

\[
(1-\delta)\delta^{m_i(S)},
\]

which decreases with \(m_i(S)\).

The more interesting theoretical question concerns the robustness interpretation. The expression \(1-\delta^m\) corresponds to survival of at least one correct prediction under independent failures with probability \(\delta\). The manuscript should explicitly state this assumption and justify the choice \(\delta=1/K\).

Without an evaluated failure model, “fault-tolerant” remains an interpretation of redundancy.

#### B. The PSD argument is incomplete

The correctness cosine Gram is PSD when properly defined. However, Section 3 reports policies with zero correctness on particular domains, making zero-norm correctness vectors a relevant edge case.

Specify the zero-vector convention.

The wrong-answer matrix \(W\) can be justified as a Gram matrix using task-and-answer indicator features for valid incorrect predictions. Adding a nonnegative diagonal correction preserves PSD, as does taking a convex combination with the correctness Gram.

The Schur product theorem supports the subsequent quality-weighted construction. It does not independently establish every preceding PSD claim.

Also clarify the distinction between the conditional collision statistic in Section 3.2 and the unconditional collision frequency incorporated into A-SQD.

#### C. SmoothVote requires explicit treatment of answer multiplicity

The expression

\[
\frac{\mathbb I[y_i^*\in T_i(S)]}{|T_i(S)|}
\]

is the expected accuracy under uniform tie-breaking when correctness corresponds to the specified canonical answer.

Two cases require definitions:

- All predictions are invalid, giving an empty tied set.
- Multiple distinct answers satisfy the task verifier.

The latter is particularly relevant to Countdown-3. If multiple canonical answers are correct, the numerator should account for all correct tied candidates.

“Unbiased” should refer explicitly to the assumed uniform tie-breaking distribution. Deployment uses a different confidence-based rule.

#### D. The theoretical EMO contribution is currently limited

The manuscript combines fixed-cardinality subset selection, concave-over-count coverage, expected plurality accuracy, log-determinant diversity, and standard NSGA-II operations.

The application-specific construction is potentially interesting. The dossier provides no substantive optimization guarantee, generalization bound, approximation analysis, or demonstrated new evolutionary search mechanism.

A theory-heavy paper is unnecessary for acceptance if the empirical optimization contribution is convincing. Here, both forms of evidence remain limited.

#### E. The optimization and evaluation spaces differ

Section 1.2 identifies out-of-sample generalization as the third goal. Section 4.2 actually optimizes a training-derived spectral surrogate \(f_3\).

The algorithm optimizes three training objectives and evaluates a two-dimensional test-space projection. This distinction should be explicit throughout.

The Split 0 correlations in Section 3.4 are exploratory evidence for surrogate usefulness. Values of \(r(\mathrm{GapP})=-0.042/-0.013\) are close to zero and do not justify the description “anti-overfitting.”

### 5.2 Experimental validity and reporting

- **Quantization.** All paper-scale results concern NF4 inference. Native BF16 is pending. The manuscript cannot establish precision robustness from the existing evidence. Quantization is particularly relevant because the policies explicitly depend on confidence, margins, and entropy.
- **Task scale.** Each model-domain cell contains only 50 tasks. Increasing the number of evolutionary runs cannot compensate for limited task diversity.
- **Task counting.** Clarify whether “300 tasks” means 300 unique prompts or 300 model–task combinations formed from shared prompts.
- **Stochastic policy realization.** The bank uses fixed policy seeds \(2000+j\). Establish whether observed performance persists under independent decoding realizations.
- **ECM interpretation.** LLaDA OSE-K8 Pass is 0.7427 versus MO-Knee 0.7307. Dream OSE-K8 Pass is 0.7101 versus 0.6523. These support a discrete tested-budget comparison. An exact continuous compute multiplier requires a defined interpolation or threshold procedure. Vote exceeding OSE-K12 establishes a lower bound over the measured range.
- **Offline cost.** Matched inference NFE excludes the cost of constructing the labeled bank and selecting teams. Report amortized costs and the deployment volume required to justify preprocessing.
- **MaskCross denominators.** Explain how rescue rates such as 0.0352 over 57 wrong-parent pairs and 0.0161 over 58 pairs were aggregated. Supply event counts, replicate structure, and paired uncertainty.
- **Confidence calibration.** A difference in group mean confidence does not by itself establish probability miscalibration. The reported offsets motivate calibration analysis but do not complete it.
- **Reproducibility.** Define the exact `center_out` and `second_half` functions, entropy scaling, crossover completion rule, local-search acceptance criterion, zero-range front normalization, confidence tie resolution, and OSE draw-selection procedure.

### 5.3 Figure and presentation critique

The supplied dossier contains tables and prose but no rendered figures. Consequently, visual quality, typography, and graphical accuracy cannot be evaluated directly.

For an eight-page submission, I would prioritize the following figures.

| Proposed figure | Purpose |
|---|---|
| Exact-front approximation versus evaluation budget | Establish whether evolutionary optimization earns its computational cost. |
| Matched-cardinality held-out Pareto fronts | Expose the difference between archive quality and deployment performance. |
| Paired performance differences across domains and models | Show uncertainty, Countdown-3 failures, and strong-baseline comparisons. |
| Policy-by-domain accuracy heatmap | Communicate the empirical motivation and architecture-specific inversions efficiently. |

Tables A–B contain too many simultaneous metrics and inconsistent boldface. For example, the nominal method receives emphasis even when an ablation reports a higher value.

Move implementation diagnostics such as SQLite WAL, `NaN=0`, worker counts, and `38/38 pytest` out of the main scientific narrative. These are useful artifact details but consume space needed for optimization methodology and statistical validity.

### 5.4 Track fit

| Dimension | EMO | EML |
|---|---|---|
| Problem relevance | High | High |
| Algorithmic novelty | Limited | Moderate application novelty |
| Evidence for evolutionary necessity | Weak | Still insufficient |
| Empirical application contribution | Moderate | More compelling |
| Current competitiveness | Weak Reject | Borderline potential after substantial revision |

**Recommended positioning:** EML is currently the more defensible primary track. EMO becomes compelling if the authors establish an optimization contribution through exact-front benchmarking, competitive search efficiency, and credible scaling beyond enumerable instances.

Changing tracks alone does not resolve the statistical or experimental deficiencies.

---

## 6. Prioritized "Path to Clear Accept (>= 8/10)" Action Checklist

Exactly five changes, ranked by expected impact on the acceptance decision.

### 1. [CPU-only] Establish the evolutionary contribution against exact optimization

- [ ] Enumerate all 10,626 teams on each \(K=4\) training split.
- [ ] Compare exact search, Random-Pareto, Scalarized-Sweep, and NSGA-II under identical objectives and deployment rules.
- [ ] Report approximation quality, evaluation efficiency, CPU time, archive cardinality, and held-out performance.
- [ ] Conduct matched-budget operator ablations.

**Acceptance criterion:** Demonstrate a reproducible optimization advantage or explicitly reframe the contribution around the objective formulation and team-selection problem.

### 2. [CPU-only + independent validation] Repair statistical inference and numerical provenance

- [ ] Reconcile Tables A–B with Section 5.3 and document the aggregation hierarchy.
- [ ] Replace pooled repeated-task inference with appropriate paired analysis.
- [ ] Separate task, split, and optimizer-seed uncertainty.
- [ ] Predeclare primary endpoints, comparisons, deployment rules, and multiplicity families.
- [ ] Validate the finalized method on untouched tasks for confirmatory claims.

**Acceptance criterion:** Establish whether practically meaningful improvements survive valid uncertainty estimation against k-DPP, Greedy, Random-Pareto, and Scalarized-Sweep.

### 3. [CPU-only] Make archive comparisons fair and lock the algorithmic variant

- [ ] Use identical reporting cardinalities and train-only selection procedures.
- [ ] Designate one default deployment rule.
- [ ] Evaluate SQD versus A-SQD without retrospective test-based switching.
- [ ] Remove unsupported Memetic complexity and quantify SoftPass sensitivity.
- [ ] Investigate the Dream confidence-only sub-bank advantage across selection algorithms.

**Acceptance criterion:** Show which components contribute reproducible value under a single coherent evaluation protocol.

### 4. [GPU-required] Expand external validity and competitive baselines

- [ ] Obtain native BF16 confirmation on both evaluated architectures.
- [ ] Increase independent task coverage, particularly for Countdown-3.
- [ ] Evaluate fresh stochastic decoding realizations.
- [ ] Include applicable ReMDM, UnMaskFork, and Evolutionary Decoding comparisons with transparent compute accounting.
- [ ] Evaluate a genuinely larger policy bank capable of testing the claimed evolutionary scaling advantage.

**Acceptance criterion:** Demonstrate that the contribution survives precision changes, independent data, competitive inference methods, and a search regime where exhaustive enumeration becomes burdensome.

### 5. [Writing + theory] Rebuild the scientific claim around demonstrated evidence

- [ ] Correct the SoftPass limit and complete the PSD and SmoothVote definitions.
- [ ] Distinguish optimization objectives, generalization surrogates, and evaluation metrics.
- [ ] Remove unsupported significance, mechanistic, and universal-superiority claims.
- [ ] Present negative transfer and architecture-dependent ablations prominently.
- [ ] Choose EMO or EML positioning according to the outcome of the optimizer benchmarks.

**Acceptance criterion:** Every central statement in the Abstract should be traceable to a directly corresponding result, comparison, statistical procedure, and evaluated configuration.

---

**Final Area Chair assessment — 5/10, Weak Reject.**

The empirical study provides a credible motivation for selecting heterogeneous unmasking policies. The proposed evolutionary algorithm has not established a sufficiently distinctive or statistically reliable advantage over simpler alternatives. The enumerable search space, dependent statistical analysis, unequal archive comparisons, and unresolved reporting inconsistencies prevent acceptance at the requested standard.

A Clear Accept requires new evidence. Editorial improvements and additional ablations on the same overlapping splits would be insufficient.