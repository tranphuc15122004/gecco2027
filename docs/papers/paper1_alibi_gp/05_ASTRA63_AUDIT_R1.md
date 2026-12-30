# Alibi-GP — Technical Supervisor & Area Chair Audit (R1)

**Specification Readiness Score: 4.5/10 — REVISE**

**Current recommendation: Weak Reject, with a credible path to acceptance after substantial revision.**

The proposal contains a potentially strong GECCO contribution in offline evolution of transferable, gated graph-intervention programs. The distinction between verifier-level interaction and reciprocal reconstruction is particularly promising. However, the current specification overstates causal identification, underestimates computational requirements, contains demonstrable bibliography errors, and overlooks directly competing research.

I read all five requested files, inspected the complete 886-line backend, checked the associated dataset-loading logic, verified the 28 arXiv records against primary metadata, and independently recalculated statistical power and compute requirements. **No files were modified.**

All paths below are relative to the repository root.

---

# P0 — Blocking findings

These must be resolved before committing to the full experimental campaign.

## P0.1 — A directly competing paper undermines the novelty narrative

**File:** `docs/papers/paper1_alibi_gp/01_LITERATURE_REVIEW_AND_POSITIONING.md:24–32`

> “None formally tests higher-order reciprocal reconstruction (epistatic alibis)”

The literature review misses **DiVR**, *Learning When Diffusion Language Models Should Regenerate* (Oh et al., November 2026, arXiv:2611.17320).

This is a serious collision. DiVR explicitly establishes that masking an erroneous token frequently regenerates the same error because surrounding context remains unchanged. Its Sudoku diagnostic reports original wrong-digit probability of 0.869, rising to 0.962 after sixteen steps. Reopening all incorrect cells repairs only 6/77 failures. Reopening surrounding reasoning improves recovery. [Primary paper, Section 2](https://arxiv.org/pdf/2611.17320)

Two further omissions deserve attention:

- [CoDR](https://arxiv.org/abs/2610.08833) performs training-free post-generation refinement using confidence drift.
- [DARD](https://arxiv.org/abs/2608.26574) explicitly addresses dependencies and contaminated verification contexts.

**Fix:** Rewrite the novelty claim around *reciprocal, cardinality-controlled reconstruction diagnostics and evolutionary synthesis of sparse intervention programs*. Add DiVR and CoDR to the positioning matrix. Include CoDR and contiguous-block regeneration as experimental baselines. Withdraw any suggestion that Alibi-GP discovers contextual error persistence itself.

## P0.2 — Proposition 1 contains a false maximality claim

**File:** `docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md:39–50`

> “maximal placebo-matched interaction ... = +1”

For four independent success probabilities in \([0,1]\),

\[
I=R_{11}-R_{10}-R_{01}+R_{00}\in[-2,2].
\]

The configuration \((R_{11},R_{10},R_{01},R_{00})=(1,0,0,1)\) yields \(I=2\).

The provided counterexample correctly produces \(I=1\), which is sufficient to establish threshold confounding. However, it does not establish the stated global maximum. Moreover, the conditional equality in the proposition omits \(F\), and deterministic repair does not itself establish statistical independence of the original errors.

**Fix:** Replace “maximal” with “unit positive interaction,” explicitly specify the independent repair kernel, hold \(F\) fixed throughout, and distinguish absence of cross-reconstruction effects from statistical independence. Retain this counterexample because its substantive insight is valuable.

## P0.3 — The factorial placebo construction does not guarantee exact cardinality

**File:** `docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md:26–30`

> “matched placebo sets ... disjoint from \(A\cup B\cup F\)”

This permits \(A_0\cap B_0\neq\varnothing\). Consequently,

\[
|A_0\cup B_0|=|A|+|B|-|A_0\cap B_0|.
\]

The fourth arm can therefore have fewer masks than the other three. Independent nearest-neighbor assignments can also reuse placebo positions.

Matching simultaneously on four discretized attributes may be impossible for short drafts, repeated numbers, or large coalitions. Restricting analysis to matchable drafts introduces selection bias.

**Fix:** Require pairwise disjointness of \(A,B,A_0,B_0,F\). Use one joint minimum-cost assignment without replacement, specify calipers and deterministic tie-breaking, and report match coverage, imbalance and excluded-draft characteristics. Require at least \(2(|A|+|B|)\) eligible reasoning positions.

## P0.4 — The reconstruction statistic is internally inconsistent and causally overinterpreted

**Files:**

- `docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md:52–60`
- `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:80`

> “comparing `mask A ∪ F` vs `mask A ∪ B_0 ∪ F`”

The primary \(\Delta_{\text{alibi}}\) formula correctly preserves mask cardinality. The proposed secondary baseline does not. The pilot then subtracts another undefined \(\Delta_{\text{alibi}}(A\leftarrow B_0)\), effectively introducing an inconsistent second contrast.

More fundamentally, positive reconstruction effects can arise from grammatical consistency, repeated literals, shared semantic context, or altered denoising schedules. A wrong final answer does not establish that the selected tokens themselves are erroneous.

**Fix:** Retain one explicitly defined contrast per direction:

\[
D_{A\leftarrow B}
=P(\tilde x_A=x_A\mid A,B_0,F\text{ masked})
-P(\tilde x_A=x_A\mid A,B,F\text{ masked}).
\]

Remove the unequal-cardinality subtraction. Define NLL as mean original-token negative log probability under the two masked contexts. Analyze correct-draft controls and matched non-error spans. Require both directional effects on the same coalition, with simultaneous uncertainty bounds.

Describe the observation as reciprocal reconstruction sensitivity. Reserve causal claims about erroneous reasoning for cases with independently established error locations.

## P0.5 — Four repair seeds cannot establish the proposed per-draft mechanism gate

**Files:**

- `docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md:32–37`
- `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:63–64,79–80`

> “\(I < +5\text{ pp}\) on \(\ge10\%\) of wrong drafts”

Four Bernoulli observations per arm produce interaction estimates in increments of 25 percentage points. A five-point per-draft threshold consequently has no meaningful resolution.

Under an independent equal-probability null with \(p=0.5\), the probability of observing \(\hat I>0.05\) with four seeds per arm is approximately **40.18%**. This alone demonstrates how easily a 10% prevalence criterion can be misleading.

The stated 6.25% single-seed calculation is correct only under independence between arms. Common random numbers invalidate that calculation.

**Fix:** Make the primary mechanism endpoint a population-level paired estimate over frozen coalitions. Preregister the resampling design, rewiring procedure, directional conjunction and multiplicity correction. Use substantially more draws on a prespecified subset if claiming individual-draft prevalence. Rewrite the kill threshold as an unambiguous logical expression.

## P0.6 — The supposedly complete BNF is neither closed nor numerically safe

**File:** `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:64–105`

> `Type ::= Scalar | Vec | EdgeType | Dir | Const`

> `DivSafe(a, b) = a / (b + 1e-6 * sign(b))`

Blocking defects include:

- `ConstInt` is absent from the declared type universe.
- `Vec_A` and `Vec_B` have no productions.
- `Mask` appears in prose without a formal type.
- Evolved \(k_A,k_B\) lack corresponding grammar productions.
- \(k_B\) has no explicit range.
- `sign(0)=0`, so `DivSafe(a,0)` divides by zero.
- Empty neighborhoods make `PropMean` and `PropMax` undefined.
- The extraction rule permits \(A=\varnothing\) or \(B=\varnothing\) whenever the other set supplies four positive positions.

**Fix:** Define a complete program root such as `Program ::= (Scalar, Vec, Vec, K, K)`, with bounded integer terminals. Specify protected division, finite-value clipping, empty reductions, rank ties, exclusion semantics, and minimum cardinality per coalition. Define whether shared nodes count once or multiple times. Property-test randomly generated programs and every variation operator for closure and deterministic execution.

## P0.7 — The power calculation ignores the declared Holm family

**File:** `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:55–62`

> “McNemar achieves `> 85%` power”

I independently computed exact two-sided McNemar power for a 2.5-point gain, 10% discordance, and discordant win probability \(0.625\), integrating over the random number of discordant pairs.

| Paired prompts | Unadjusted α=.05 | First Holm threshold α=.01 |
|---:|---:|---:|
| 400 | 29.8% | 12.6% |
| 1,600 | 87.4% | 70.2% |
| 2,200 | 95.6% | 86.3% |

The stated \(24\)-versus-\(16\) example correctly gives \(p=0.2682\). The prospective power claim applies only to an isolated comparison. Actual Holm power depends on the other hypotheses.

Furthermore, averaging three binary outcomes produces fractional values incompatible with ordinary McNemar. Majority voting changes the deployment estimand and inference cost.

**Fix:** Choose one primary deployment estimand. For binary one-shot outcomes use paired McNemar. For replicate-averaged performance use prompt-clustered inference. Increase confirmation size toward 2,200 or designate one primary comparison and make the others secondary. Select the strongest comparator exclusively on Dev. Use paired difference intervals instead of marginal Wilson intervals for gains.

## P0.8 — The full compute budget is substantially understated

**Files:**

- `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:111–120`
- `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:70–76,92–94`

> “Full 5-seed ... tournament ... `~350k` short repairs”

The nominal full search workload for Alibi-GP alone is

\[
64\times40\times32\times5=409,600
\]

candidate-case evaluations. Seven equally budgeted symbolic searches produce 2,867,200 opportunities before RL training, archive diagnostics, or parent reevaluation.

At the stated reference throughput of 1.8 repairs/s:

| Workload | GPU-hours |
|---|---:|
| 110,592 pilot repairs | 17.1 |
| 350,000 repairs | 54.0 |
| 409,600 repairs | 63.2 |
| Seven full search budgets | 442.5 |
| 180k–250k evaluation rollouts | 27.8–38.6 |

These assume one repair per opportunity. Abstention can reduce actual calls, but no measured firing-rate model supports the proposed totals. The periodic interaction diagnostics alone add 40,960 arm evaluations over five seeds before replication.

The pilot's 110,592 corresponds to six search configurations. The listed tournament contains eight methods, several requiring different accounting.

**Fix:** Produce a method-by-method resource ledger separating candidate evaluations, executed repairs, forward passes, draft generation, diagnostics and validation. Benchmark sustained instrumented throughput. Reduce population, generations or tournament breadth until the plan fits measured capacity with at least 20% contingency. The current January 1–7 allocation is unsupported.

## P0.9 — The verified bibliography contains incorrect and placeholder authors

**File:** `docs/papers/paper1_alibi_gp/references_verified.bib:2,70,84,112,133,147`

> “All arXiv IDs verified live”

All 28 arXiv identifiers resolve to matching titles. Author integrity nevertheless fails.

| Line | Defect | Verified correction |
|---|---|---|
| 70 | `Xu, Jimmy` | [Jiawei Xu](https://arxiv.org/abs/2606.23567), Minghui Liu, Aakriti Agrawal, Yifan Chen, Furong Huang |
| 84 | Dacheng Tao incorrectly placed fourth | [Rongcheng Tu is fourth and Tao is tenth](https://arxiv.org/abs/2608.00605) |
| 112 | `Anonymous` | [Moongyu Jeon, Dongjae Jeon, Bumjun Kim, Mingyu Kim, Albert No](https://arxiv.org/abs/2609.34509) |
| 133 | `Anonymous` | [Zian Su, Ziyang Huang, Kaiyuan Zhang, Xiangyu Zhang](https://arxiv.org/abs/2611.10369) |
| 147 | `Anonymous` | [Egor Shibaev, Danila Biktimirov, Ivan Klimov, Artem Makoian, Viacheslav Meshchaninov, Dmitry Vetrov](https://arxiv.org/abs/2611.22576) |

**Fix:** Regenerate the bibliography from authoritative metadata, preserve complete author order, and remove the blanket verification assertion until every field passes. The [GECCO 2027 submission policy](https://gecco-2027.sigevo.org/Call-for-Papers) explicitly identifies misused or hallucinated references as potential grounds for desk rejection.

---

# P1 — Important findings

## P1.1 — Regression-Tax algebra is correct, but gate necessity is unproven

**File:** `docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md:64–78`

> “Why the Abstention Gate ... Is Mandatory”

The unconditional identity and numerical examples are correct. The gated expression requires explicitly conditional rescue and regression probabilities among fired cases. Multiplying an already unconditional regression rate by \(q_0\) would double-count abstention.

Selectivity \(q_1/q_0>1\) alone does not guarantee improvement because conditional repair quality changes with selection.

**Fix:** Define fired-case denominators, handle zero firing and boundary accuracies, and distinguish conditional regression from overall correct-to-wrong incidence. Include ungated GP and a calibrated scalar-threshold gate as controls.

## P1.2 — Semantic duplicate rejection can bias the optimizer comparison

**File:** `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:120`

> “Jaccard similarity ... exceeds `0.98`”

The statistic is underspecified for empty masks, abstention, aggregation across drafts, and swapped coalition labels. Two programs may agree on the union \(A\cup B\) while producing completely different interaction diagnostics. A GPU-free rejection mechanism still changes the effective proposal distribution.

**Fix:** Use a fixed Train-only fingerprint set, formalize equivalence and empty-set conventions, apply identical filtering to applicable competing optimizers, cap retries, and report rejection rates, attempted proposals, CPU time and accepted evaluations. Include a filter-disabled sensitivity experiment.

## P1.3 — Evolutionary fitness is misaligned with deployment accuracy

**File:** `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:113–119`

> “`16` wrong + `16` right drafts rotated every generation”

Balanced minibatches implicitly impose \(a_0=0.5\). Deployment may have \(a_0=0.8\), making regressions substantially more expensive. NSGA-II survival also risks comparing parents and offspring evaluated on different cases.

**Fix:** Reweight stratified fitness by deployment prevalence. Evaluate competing survivors on shared cases and random streams. Define the epsilon schedule, case-level error, seed aggregation, interaction tie-breaks and parent reevaluation cost.

## P1.4 — The split plan is inconsistent with the pilot

**Files:**

- `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:8–15,74–77`
- `src/pilots/idea_d/tasks.py:287–321,474–489`

The formal Train allocation totals 1,000, while the pilot requests 1,200 including 400 MATH and 400 Countdown instances. The extra 200 have no assigned split.

I confirmed that all 50 Dev and 50 confirmatory prompts in `src/pilots/idea_d/data/gsm8k_splits.json` match official GSM8K test questions in both locally cached dataset revisions. The existing loader also falls back to `split="test"`.

**Fix:** Create separate pilot/discovery manifests or reduce pilot counts. Exclude previously exposed test IDs from untouched confirmation. Deduplicate Countdown by canonicalized operands and target across seed banks. Freeze a distinct mechanism-confirmation manifest and document how 500 eligible wrong drafts will be obtained.

## P1.5 — Backend defects are real, but Stage 0 omits major implementation work

**Files:**

- `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:24–30`
- `src/pilots/idea_d/dllm_backend.py:120–125,145–161,219–240,326–346,515–554,656–666`

All four reported defects are substantively confirmed. OSE perturbs continuous scores, token IDs are greedy, ReMDM's remaining-step constraint suppresses remasking, and EB-Sampler implements cumulative entropy with mandatory commits. The published [OSE](https://arxiv.org/pdf/2612.30508) and [EB-Sampler](https://arxiv.org/pdf/2505.24857) equations support the proposed corrections.

However, `_forward_logits` discards hidden states. No production path collects the nine proposed features. The backend's batch and scalar paths both require modification.

**Fix:** Expand Stage 0 to include trajectory capture, Dream alignment, snapshot timing, seed reproducibility, batch parity, masked-position invariants and architecture-specific adapters. Verify realized remasking over an eligible test suite, since individual stochastic trajectories may legitimately have zero remasks.

## P1.6 — Nominal NFE equality does not guarantee equal computation

**Files:**

- `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:31–49`
- `src/pilots/idea_d/dllm_backend.py:14–20,280–315,348–357`

> “Strictly Matched Total NFE & Measured Wall-Clock Seconds!”

The backend caps effective steps by remaining masked positions. With coding \(F=\varnothing\), four selected tokens can consume four evaluations despite a nominal budget of twelve. Batch latency divided by batch size measures amortized throughput, which differs from request latency.

**Fix:** Report realized sequence-level NFEs, batched model invocations, active tokens, gate firing, throughput and synchronized latency separately. Construct accuracy–cost curves at matched NFE and separately matched elapsed-time budgets. Charge every ensemble path and diagnostic forward pass used during deployment.

## P1.7 — Baseline promises exceed the actual ablation design

**Files:**

- `docs/papers/paper1_alibi_gp/01_LITERATURE_REVIEW_AND_POSITIONING.md:68–78`
- `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:34–49`

A graph MLP inspired by ReMaRL cannot substantiate a direct ReMaRL comparison. Likewise, a hidden-drift trigger omits LOCKR's trained planner and branch verification. Pointwise GP retains `lex_deg`, which already encodes non-local recurrence.

**Fix:** Label adaptations precisely. Add answer-only repair, random cardinality-matched repair, contiguous-span repair, gate-disabled GP, and an identical GP with conventional parent selection. Remove relational features from the strict pointwise ablation. Explicitly redistribute the removed crossover probability in mutation-only GP.

## P1.8 — Citation fidelity and publication status require correction

**Files:**

- `docs/papers/paper1_alibi_gp/01_LITERATURE_REVIEW_AND_POSITIONING.md:27–29,40`
- `docs/papers/paper1_alibi_gp/references_verified.bib:4–28,180–198`

[R²D](https://arxiv.org/pdf/2610.30744) reports 93.5% Sudoku and 98.5% 3-SAT under standard training. The advertised 97.5% and 99.3% involve trajectory correction training. [LOCKR](https://arxiv.org/pdf/2609.27220) provides empirical evidence of surface-feature limitations. “Proves” overstates that result.

Thirteen BibTeX entries truncate authors using `and others`. Several archived preprints have published versions, including [LLaDA](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html), [ReMDM](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d877ea0dd78bdbe54830670618c1de09-Abstract-Conference.html), [epsilon-lexicase, GECCO 2016](https://doi.org/10.1145/2908812.2908898), and [down-sampled lexicase, Artificial Life](https://doi.org/10.1162/artl_a_00341).

**Fix:** Correct experimental attribution, restore full author lists, upgrade publication records and add missing benchmark and backbone citations. Only 3/30 entries currently use explicit peer-reviewed venue records.

---

# P2 — Polish and scope discipline

## P2.1 — Eight pages are overloaded

**File:** `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:20`

> “`p.7` Causal Proof ... Fake-EA Ablations, Cross-Model & Code Transfer”

A single page cannot credibly establish all four.

**Fix:** Allocate one page to motivation and prior work, one to formal diagnostics, two to GP, one to protocol, two to results and ablations, and one to mechanism evidence and limitations. Move the complete BNF, nine-column matrix, extended transfer and additional plots into anonymized supplementary material.

## P2.2 — Remove unsupported precision and inconsistent terminology

**Files:**

- `docs/papers/paper1_alibi_gp/02_MOTIVATION_THEORY_AND_ANALYSIS.md:86`
- `docs/papers/paper1_alibi_gp/03_PROPOSED_METHOD_AND_SCOPE.md:53–56,120`
- `docs/papers/paper1_alibi_gp/01_LITERATURE_REVIEW_AND_POSITIONING.md:68`

The \(10^{30}\) search-space count lacks a derivation. The 0.2 ms graph computation and 2 ms filter claims lack measurements. “All other positions” conflicts with the lexical degree cap. Sudoku is promised despite its absence from the formal benchmark schedule.

**Fix:** Supply measurements and enumeration assumptions, specify deterministic neighbor truncation, and reconcile the benchmark list.

## P2.3 — Submission compliance needs an explicit milestone

**File:** `docs/papers/paper1_alibi_gp/04_EXPERIMENTAL_PROTOCOL_AND_EXECUTION_PLAN.md:88–97`

The January 18 abstract, January 25 full paper and eight-page limit excluding references are correct. The [official GECCO 2027 call](https://gecco-2027.sigevo.org/Call-for-Papers) also specifies a 200-word abstract, anonymous review formatting, expected runnable source code, and AI-use disclosure requirements.

**Fix:** Schedule anonymization, reproducibility testing and disclosure review before January 18. I could verify local LLaDA and Dream cache configurations, but the separate B200 storage location was unavailable here. Four-model availability therefore remains unconfirmed.

---

# Final readiness assessment

| Dimension | Score |
|---|---:|
| Mathematical and causal validity | 4/10 |
| Grammar and algorithm completeness | 5/10 |
| Statistical design | 5/10 |
| Literature and citation integrity | 5/10 |
| Compute and schedule feasibility | 3/10 |
| GECCO scope discipline | 5/10 |
| **Overall specification readiness** | **4.5/10** |

## Verdict — **REVISE**

**Authorize a reduced feasibility pilot only after resolving P0.1–P0.7. Do not authorize the full tournament under the current compute plan.**

The strongest submission would concentrate on LLaDA and Dream, rigorous matched controls, one frozen transferable GP program, and convincing evidence that evolutionary search contributes beyond grammar-constrained alternatives. Treat additional architectures and code transfer as extensions contingent on measured throughput.

The central research opportunity remains credible. Its acceptance prospects depend on demonstrating an identifiable reciprocal intervention effect, an independently valuable evolutionary contribution, and a reproducible computational advantage. The present specification establishes none of those three conclusively.