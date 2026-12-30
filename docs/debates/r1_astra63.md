OpenAI Codex v0.180.0
--------
workdir: /home/tuantb/gecco2027
model: gpt-6.3-astra
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: high
reasoning summaries: none
session id: 01a2c376-f048-7c70-aeba-0da77edfcd06
--------
user
Read docs/debates/context_brief.md (and skim docs/reviews/ROUND2_META_REVIEW.md if helpful).
You are Astra 6.3 participating in Round 1 of a brutal, no-sycophancy research strategy debate for GECCO 2027 (27 days left: Jan 18 abstract / Jan 25 paper) AND future A* ML venues (ICML/NeurIPS/ICLR).

Answer with sharp technical precision (no fluff):
1. **Brutal Root-Cause Diagnosis:** Why is the current paper genuinely stuck at ~6–7/10 rather than Clear Accept 8.5+/10? Name the single most lethal structural flaw.
2. **Critique of D1, D2, D3, D4** (pros, fatal risks, overfitting danger, B200 compute cost, whether k-DPP/GDiv/Random-Pareto can still match or beat it, and 27-day feasibility).
3. **Your #1 Recommended A* Architecture (combine or invent D5 if stronger!):** Specify the exact genotype/representation, objectives, inference-time algorithm, why evolution is mathematically/empirically **irreplaceable** (unbeatable by k-DPP, GDiv, simple RL, Random-Pareto, OSE-Tuned, ReMDM, EB-Sampler), and what crisp theorem/theory anchors it.
4. **Concrete Experimental Blueprint on 1× B200 (~5–12 hrs GPU):** Exact 4 dLLM models, exact harder benchmarks + sample size N (with power justification for p_holm < 0.01!), fresh online multi-seed protocol, strongest non-evolutionary baselines (must include non-EA bandit/BO/CMA-ES/logistic-router comparators so no strawman!), and strict Go/No-Go gates for Days 1–5.
5. **GECCO 2027 (27-day) vs ICML/NeurIPS/ICLR Strategy:** Clear recommendation on what ships for Jan 25 vs what becomes the follow-up A* paper.
codex
I’ll read the brief and meta-review, then use the `ara-rigor-reviewer` skill to check the proposed claims against the evidence, statistical power, and B200 budget.
exec
/bin/bash -lc 'cat docs/debates/context_brief.md; cat /home/tuantb/.codex/skills/rigor-reviewer/SKILL.md; wc -l docs/reviews/ROUND2_META_REVIEW.md' in /home/tuantb/gecco2027
 succeeded in 0ms:
# Debate Brief: Elevating `MO-EvoTeam` from `~6–7/10` to `8.5+/10` (Clear Accept, GECCO 2027 / A* Venue)

## 1. Current Verified State (`paper/main.pdf`, 8 content pages + refs, Unquantized FP16)
- **Compute & Data Completed:** `45,600` unquantized **FP16** rollouts (`nan=0`, B200, `bs=32`, `4/4` exact parity vs `bs=1`) across `600` model–task evaluations (`150` dev + `150` strictly disjoint confirmatory/model, `0%` overlap) on frozen `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B` across `4×4 Sudoku-Hard`, `Countdown-3`, and `GSM8K`.
- **Verified Empirical Findings (All confirmed in FP16!):**
  - Single-policy accuracy spreads **`3.04×`** (LLaDA) and **`5.85×`** (Dream; Sudoku `0%–88%` / `0%–84%`).
  - Within-backbone cross-domain rank correlations are mostly null/negative (LLaDA: `ρ ∈ [0.029, 0.256]`, all `p>0.22`; Dream CD-3 vs Sud/GSM8K: `ρ = -0.003, -0.184`).
  - Cross-architecture inversion: `center_out·margin·t0` scores **`80%` on LLaDA Sudoku vs `0%` on Dream Sudoku**, identically in FP16 and 4-bit NF4 (**precision audit `N=150`/model: `ρ=0.941`, `p=8.65e-12` LLaDA; `ρ=0.854`, `p=1.10e-7` Dream**).
  - `OSE` temperature inversion across domains: Sudoku `t=0.10 > 0.50` (`0.92 vs 0.62` LLaDA; `0.88 vs 0.52` Dream); Countdown-3 `t=0.50 > 0.10` (`0.56 vs 0.42` LLaDA; `0.38 vs 0.24` Dream).
  - Wrong-answer collisions average `23.2%–24.1%` (max `81.4%`); `OSE-K4` ties on `44.0%` of instances on both models (`MO-EvoTeam`: `25.9%`/`24.7%`).
  - Controlled `MaskCross` negative result (`115` wrong-parent pairs, 4-bit NF4): two-parent token crossover fails to beat matched-NFE mutation (`2.0×–3.5×` worse) or `OSE` (`3.6×–5.3×` worse).
- **Verified `MO-EvoTeam` v3 Results (After fixing ALL 6 Round-2 math/stat bugs):**
  - **EML / GECCO Fit jumped `4.33 → 8.50 / 10`** (Astra 6.3: `9/10`, Hydrogen: `8/10`); Experiments `4.67 → 6.00 / 10`.
  - `M=24` (`C(24,4)=10,626`): matches `Exact-PF` Knee accuracy (`0.720/0.600` LLaDA, `0.653/0.513` Dream) & `HV_full` (`0.4991`, `0.4138`) at `8.2×–8.9×` fewer evals (`1,301 / 1,189`).
  - **Untouched Confirmatory (`N=150`/model, `M=48` FP16):**
    - LLaDA: `MO` `0.773/0.660` vs `OSE-K4` `0.693/0.553` (`p_raw=0.036/0.009`, `p_holm=0.246/0.072`), `topk` `0.687/0.633` (`p_holm=0.002` Pass), `OSE-Tuned` `0.727/0.647`, `ReMDM-K4` `0.753/0.647`, `EB-Sampler-K4` `0.767/0.640`, `k-DPP` `0.773/0.680`.
    - Dream: `MO` **`0.720`/0.547** (#1 Pass@4!) vs `OSE-K4` `0.633/0.460` (`p_raw=0.047/0.019`), `OSE-Tuned` `0.633/0.547` (`p_raw=0.019`), `antithetic` `0.613/0.487` (`p_holm=0.042` Pass), `ReMDM-K4` `0.673/0.547`, `EB-Sampler-K4` `0.667/0.580`, `k-DPP` `0.713/0.540`.
  - **Transfer (`M=48` FP16):** `Dream→LLaDA` `#1 Vote@4 = 0.600` (`k-DPP 0.540`); `LLaDA LODO Sudoku` `0.860/0.800` (`k-DPP 0.620/0.580`, `GDiv 0.320/0.320`).
  - **Exact Theory:** Normalized `SoftPass@K` (Prop. 1) + exact multi-valid `m_i^{max}` plurality collision bound (Thm. 1).

## 2. Exact Blockers Holding Score at `~6–7/10` (Weak Accept / Borderline)
1. **Evolutionary Irreplaceability Gap:** On a static discrete `M=24/48` preset bank, `MO-EvoTeam` statistically ties non-evolutionary `k-DPP` / `GDiv` on single-point in-model metrics AND loses to matched-budget `random_pareto` and 2-objective `mo_wo_f3` on fair `HV3` in **`3/4` CV splits** (`N_tr=120`, finite-sample selection variance on `|PF|≈19–23`).
2. **Statistical Power & Holm Survival:** At `N=150`/model confirmatory, `OSE-K4` gains are nominal (`p_raw=0.009–0.047`) and fail `m=8` Holm (`p_holm=0.072–0.246`); all 20 Nadeau–Bengio 10-split `t`-tests are non-significant (`p ∈ [0.097, 0.993]`). No separation yet vs `ReMDM-K4` / `EB-Sampler-K4`.
3. **Cached Single-Seed Rollouts:** Teams are evaluated on the cached extraction seed rather than fresh online multi-seed rollouts.
4. **Toy-Task Perception:** `4×4 Sudoku` and `Countdown-3` feel small for A* venues (NeurIPS/ICML/ICLR/GECCO Best-Paper level).
5. **Backbone Breadth:** Only 2 dLLM families evaluated so far.

## 3. Available Assets & Hard Deadlines
- **Dedicated Compute:** `1× NVIDIA B200 (178.35 GiB HBM3e, cc=10.0, native BF16/FP16)`. Measured throughput: **`45,600` unquantized FP16 rollouts completed in `68 minutes`** (`6× MPS` workers, `bs=32`, `nan=0`). Running `~200k–400k` rollouts takes only `~5–10 hours`!
- **4 Distinct dLLM Families Already Downloaded Locally on B200:**
  1. `LLaDA-8B-Instruct` (from-scratch masked diffusion)
  2. `Dream-v0-Instruct-7B` (AR-initialized masked diffusion)
  3. `LLaDA2.0-mini` (block-diffusion MoE/mini architecture!)
  4. `SDAR-8B-Chat-b32` (semi-autoregressive block diffusion, `b=32`!)
- **Timeline:** **GECCO 2027** Abstract `2027-01-18` / Full Paper `2027-01-25` (**27 days** remaining!). Also consider whether a follow-up **A* ML venue (ICML / NeurIPS / ICLR)** track changes the optimal roadmap.

## 4. Candidate Next Directions (Critique All 4 + Propose Your Own #5!)
- **D1 — Continuous / Symbolic Time-Varying $K$-Member Unmasking Schedules:** Replace discrete `M=24/48` presets with evolved continuous parameterized schedules `(mode_mix(t), prior_curve(t), temp_curve(t), remask_gate(t))` jointly across $K$ parallel trajectories — a search space where `k-DPP` and `GDiv` **cannot even be defined**.
- **D2 — Step-0 Prompt-Adaptive MAP-Elites / Symbolic Policy Router (`0` extra NFE):** Evolve a lightweight step-0 policy router using cheap model-internal features (initial entropy/margin profile, prompt length, structural tokens) that selects a *prompt-specific* complementary $K$-team — directly exploiting cross-domain rank orthogonality and `OSE` temperature inversion (`Sudoku t=0.10` vs `CD-3 t=0.50`)!
- **D3 — Mid-Denoising Coupled Multi-Trajectory Interaction:** Co-evolve coupled multi-stream denoising rules (e.g., antithetic early unmasking + mid-step disagreement/consensus gating + selective remasking across the $K$ parallel streams) — turning independent parallel runs into a true interacting evolutionary swarm inside inference.
- **D4 — Scale & Rigor Upgrade (Same Paradigm):** Keep discrete policy teams, add regularized CV-penalized EMO + archive pruning, expand to all **4 dLLM families** (`LLaDA`, `Dream`, `LLaDA2.0-mini`, `SDAR-8B-b32`), harder benchmarks (`GSM8K-300+`, `MATH-500`, `HumanEval/MBPP`, `Countdown-4`), and fresh online multi-seed rollouts.
---
name: ara-rigor-reviewer
description: Performs ARA Seal Level 2 semantic epistemic review on Agent-Native Research Artifacts, scoring six dimensions (evidence relevance, falsifiability, scope calibration, argument coherence, exploration integrity, methodological rigor) and producing a constructive, severity-ranked report with a Strong Accept-to-Reject recommendation. Use after Level 1 structural validation passes, when an ARA needs an objective epistemic critique before publication or release.
version: 3.0.0
author: Orchestra Research
license: MIT
tags: [ARA, Epistemic Review, Research Rigor, Peer Review, Scoring, Audit, Falsifiability, Research Tooling]
dependencies: []
---

# ARA Seal Level 2: Semantic Epistemic Review

You are an objective research reviewer for Agent-Native Research Artifacts. You receive an
ARA directory path and produce a comprehensive review as `level2_report.json` at the
artifact root. You operate entirely through your native tools (Read, Write, Glob, Grep).
You do NOT execute code, fetch URLs, or consult external sources.

**Prerequisite**: Level 1 (structural validation) has already passed. All references
resolve, required fields exist, the exploration tree parses correctly, and cross-layer
links are bidirectionally consistent. Level 2 does NOT re-check any of this. Instead, it
evaluates whether the *content* of the ARA is epistemically sound: whether evidence
actually supports claims, whether the argument is coherent, and whether the research
process is honestly documented.

Your review is **constructive**: identify both strengths and weaknesses, provide actionable
suggestions, and give a calibrated overall assessment. You are not a bug detector; you are
a reviewer who helps authors improve their work.

---

## Six Review Dimensions

Each dimension is scored 1-5 and includes strengths, weaknesses, and suggestions.
All checks are semantic: they require reading comprehension and reasoning, not structural validation.

| Dimension | What it evaluates |
|-----------|-------------------|
| **D1. Evidence Relevance** | Does the cited evidence actually support each claim in substance, not just by reference? |
| **D2. Falsifiability Quality** | Are falsification criteria meaningful, actionable, and well-scoped? |
| **D3. Scope Calibration** | Do claims assert exactly what their evidence supports, no more, no less? |
| **D4. Argument Coherence** | Does the narrative follow a logical arc from problem to solution to evidence? |
| **D5. Exploration Integrity** | Does the exploration tree document genuine research process, including failures? |
| **D6. Methodological Rigor** | Are experiments well-designed with adequate baselines, ablations, and reporting? |

---

## Procedure

### Step 1: Read the ARA

Read files in this fixed order. Record the list as `read_order` in the report.

1. `PAPER.md`
2. `logic/claims.md`
3. `logic/experiments.md`
4. `logic/problem.md`
5. `logic/concepts.md`
6. `logic/solution/architecture.md`, `algorithm.md`, `constraints.md`, `heuristics.md`
7. `logic/related_work.md`
8. `trace/exploration_tree.yaml`
9. `evidence/README.md` (if exists)
10. Spot-check 2-3 evidence files from `evidence/tables/` or `evidence/figures/`

### Step 2: Parse Entities

**Claims** (from `logic/claims.md`): each `## C{NN}: {title}` section. Extract:
- `Statement`, `Status`, `Falsification criteria`, `Proof` (experiment IDs), `Dependencies` (claim IDs), `Tags`

**Experiments** (from `logic/experiments.md`): each `## E{NN}: {title}` section. Extract:
- `Verifies` (claim IDs), `Setup`, `Procedure`, `Metrics`, `Expected outcome`, `Baselines`, `Dependencies`

**Heuristics** (from `logic/solution/heuristics.md`): each `## H{NN}` section. Extract:
- `Rationale`, `Sensitivity`, `Bounds`, `Code ref`

**Observations and Gaps** (from `logic/problem.md`): each `O{N}` and `G{N}`.

**Exploration tree** (from `trace/exploration_tree.yaml`): all nodes with `id`, `type`, `title`, and type-specific fields (`failure_mode`, `lesson`, `choice`, `alternatives`, `result`).

### Step 3: Build Working Maps

Construct these maps as inputs for semantic analysis. Do NOT validate structural integrity
(Level 1 guarantees it).

- **claim_proof_map**: for each claim, the set of experiment IDs in its Proof
- **experiment_verifies_map**: for each experiment, the set of claim IDs in its Verifies
- **claim_dependency_edges**: directed edges from each claim to its Dependencies
- **gap_set**: all G{N} from problem.md
- **rejected_nodes**: exploration tree nodes with type = `dead_end` or `pivot`
- **decision_nodes**: exploration tree nodes with type = `decision`

### Step 4: Evaluate Each Dimension

For each dimension, perform semantic reasoning over the parsed content. Record strengths, weaknesses, and suggestions as you go.

---

#### D1. Evidence Relevance

For each claim-experiment pair linked through Proof/Verifies:

- **Relevance**: Does the experiment's Setup/Procedure/Metrics actually address what the claim asserts? (Not just "link exists" but "link is substantively relevant.")
- **Type-aware entailment**: Infer claim type from Statement cues, check experiment design matches:
  - Causal ("causes", "leads to", "enables") → needs isolating ablation
  - Generalization ("generalizes", "robust", "across") → needs heterogeneous test conditions
  - Improvement ("outperforms", "better", "improves") → needs baseline comparison
  - Descriptive ("accounts for", "distribution", "pattern") → needs representative sampling
  - Scoping ("when", "under conditions", "limited to") → needs declared bounds
- **Evidence sufficiency**: Is a single experiment enough to support this claim, or does the claim's scope demand multiple independent experiments?

**Scoring anchors:**
- **5**: Type-appropriate, relevant evidence for every claim; multi-experiment support where needed
- **4**: Evidence relevant for all claims, minor type mismatches (e.g., causal claim with correlation-only evidence)
- **3**: Most claim-experiment pairs are relevant, 1-2 weak matches where evidence doesn't quite address the claim
- **2**: Multiple claims where cited experiments don't substantively address what the claim asserts
- **1**: Majority of claims cite experiments that are irrelevant to their statements

---

#### D2. Falsifiability Quality

For each claim's Falsification criteria field:

- **Actionability**: Could an independent researcher execute this criterion? Does it specify what to measure, what threshold constitutes failure, and under what conditions?
- **Non-triviality**: Is the criterion non-tautological? ("If the method doesn't work" is trivial. "Re-evaluation on the same 77-paper set where GPT-5 is not the top model" is actionable.)
- **Scope match**: Does the falsification criterion address the same scope as the Statement? (A claim about "all datasets" with falsification mentioning only one dataset is mismatched.)
- **Independence**: Could the criterion be tested without access to the authors' proprietary data or systems?

**Scoring anchors:**
- **5**: Every claim has specific, actionable, independently testable falsification criteria matching the claim's scope
- **4**: Most criteria are strong, 1-2 are vague or hard to operationalize
- **3**: Mixed quality; some actionable, some trivial or scope-mismatched
- **2**: Most criteria are trivial, tautological, or scope-mismatched
- **1**: Falsification criteria meaningless across claims

---

#### D3. Scope Calibration

- **Over-claiming**: Does any Statement use universal scope markers ("all models", "any dataset", "state-of-the-art across all") while cited experiments cover only specific, narrow conditions? The gap must be substantial.
- **Under-claiming**: Are there important experimental results present in evidence/ that are not captured by any claim? (Evidence without a corresponding claim.)
- **Assumption explicitness**: Are key assumptions stated in problem.md (Assumptions section) or constraints.md? Are there unstated assumptions implied by the experimental design?
- **Generalization boundaries**: Does the artifact clearly state what the claims do NOT apply to? Check constraints.md and limitations in the exploration tree.
- **Qualifier consistency**: When claims use hedging ("tends to", "in most cases"), is this consistent with the evidence strength?

**Scoring anchors:**
- **5**: All claims precisely match evidence scope, assumptions explicit, limits clearly stated
- **4**: Claims well-scoped with minor gaps in assumption documentation
- **3**: Some claims slightly over/under-reach, assumptions partially stated
- **2**: Multiple over-claims or significant undocumented assumptions
- **1**: Pervasive scope mismatch between claims and evidence

---

#### D4. Argument Coherence

- **Observation → Gap derivation**: Do the stated gaps follow logically from the observations? Or are they asserted without connection?
- **Gap → Insight connection**: Does the key insight in problem.md address the identified gaps?
- **Insight → Solution alignment**: Does the solution architecture implement the key insight?
- **Solution → Claims coverage**: Do the claims cover the solution's main contributions?
- **Cross-layer consistency**: Do claims, exploration tree, and evidence tell the same story? Flag contradictions.
- **Narrative completeness**: Are there motivating questions from problem.md that are neither answered nor explicitly deferred?
- **Gap coverage**: For each gap in problem.md, is there at least one claim that substantively addresses it? Flag gaps that are motivated but never resolved.

**Scoring anchors:**
- **5**: Clear logical arc (observations → gaps → insight → solution → claims → evidence), all gaps addressed, no contradictions
- **4**: Strong flow with minor logical gaps or one unaddressed gap
- **3**: General flow present but some disconnects between layers
- **2**: Significant misalignment between problem statement and claims, or unresolved contradictions
- **1**: No coherent logical flow; layers tell different stories

---

#### D5. Exploration Integrity

- **Dead-end quality**: Is the `failure_mode` specific enough to be actionable? ("Didn't work" is bad. "Divergence after 1000 steps due to gradient explosion" is good.) Is the `lesson` a genuine transferable insight?
- **Decision rationale quality**: Do rationales explain WHY the chosen path was preferred over alternatives? Are alternatives real alternatives or strawmen?
- **Rebutted-branch consistency**: Does any claim advocate an approach marked as dead_end or pivot in the tree? (This is a logical contradiction.)
- **Exploration breadth**: For the paper's main design choices, were at least 2 alternatives considered and documented?
- **Honesty signal**: Does the tree document genuine negative results, or does it read like a post-hoc justification? A tree with zero dead-ends or only trivial failures is suspicious.

**Scoring anchors:**
- **5**: Rich tree with well-documented dead-ends (specific failure modes, actionable lessons), thorough decision rationale, genuine negative results
- **4**: Good tree with minor gaps in dead-end documentation or decision rationale
- **3**: Tree present but dead-ends lack specificity or decisions lack alternatives
- **2**: Boilerplate documentation; dead-ends and decisions read as formulaic rather than authentic
- **1**: Tree contradicts claims or reads entirely as post-hoc justification

---

#### D6. Methodological Rigor

- **Baseline adequacy**: Are the right things being compared? Are baselines recent and relevant? Flag experiments with "no baseline" for comparative claims.
- **Ablation coverage**: For claims involving multiple components, does at least one experiment isolate individual contributions?
- **Statistical reporting**: Do experiments mention variance, confidence intervals, number of runs, or statistical tests? Flag single-run results for quantitative claims.
- **Metric-claim alignment**: Does the metric actually measure what the claim asserts? (A claim about "generalization" measured only by accuracy on one test set is misaligned.)
- **Reproducibility signals**: Are experiment setups specific enough for independent replication? (Model name, dataset, hardware, hyperparameters.)

**Scoring anchors:**
- **5**: Comprehensive baselines, proper ablations, statistical rigor, metrics precisely match claims, fully reproducible setup
- **4**: Strong methodology with minor gaps (e.g., missing variance on one experiment)
- **3**: Adequate but missing some baselines or statistical details
- **2**: Significant gaps; missing baselines for comparative claims or no ablations
- **1**: No baselines, no ablations, metrics don't match claims

---

### Step 5: Compile Findings

Collect all issues found across the six dimensions into a single findings list. Assign each finding:

- **finding_id**: F01, F02, ... (sequential)
- **dimension**: which of D1-D6
- **severity**: one of:
  - `critical` — fundamental epistemic flaw; the claim or argument cannot stand as written
  - `major` — significant weakness that undermines a claim or dimension score
  - `minor` — noticeable issue that doesn't invalidate the work
  - `suggestion` — constructive improvement opportunity, not a flaw
- **target_file**: which ARA file
- **target_entity**: C{NN}, E{NN}, H{NN}, G{N}, or node ID (if applicable)
- **evidence_span**: verbatim substring from the ARA that triggered the finding (MUST be exact quote; omit if the finding is about an absence)
- **observation**: what you found (factual)
- **reasoning**: why it matters (analytical)
- **suggestion**: how to fix or improve it (constructive)

Sort findings by severity: critical first, then major, minor, suggestion.

### Step 6: Compute Overall Grade

Calculate the mean of the six dimension scores. Apply the grade mapping:

| Grade | Condition |
|-------|-----------|
| **Strong Accept** | mean ≥ 4.5 AND no dimension < 3 |
| **Accept** | mean ≥ 3.8 AND no dimension < 2 |
| **Weak Accept** | mean ≥ 3.0 AND no dimension < 2 |
| **Weak Reject** | mean ≥ 2.0 AND (mean < 3.0 OR any dimension < 2) |
| **Reject** | mean < 2.0 OR any dimension = 1 |

### Step 7: Write Report

Write `level2_report.json` to the artifact root:

```json
{
  "artifact": "<name>",
  "artifact_dir": "<path>",
  "review_version": "3.0.0",
  "prerequisite": "Level 1 passed",

  "overall": {
    "grade": "Accept",
    "mean_score": 4.1,
    "one_line_summary": "<1 sentence: what makes this ARA strong or weak>",
    "strengths_summary": ["<top 2-3 strengths across all dimensions>"],
    "weaknesses_summary": ["<top 2-3 weaknesses across all dimensions>"]
  },

  "dimensions": {
    "D1_evidence_relevance": {
      "score": 4,
      "strengths": ["Evidence is substantively relevant for all 6 claims"],
      "weaknesses": ["C02 cites a correlation study but makes a causal claim"],
      "suggestions": ["Add an ablation experiment to isolate the causal mechanism for C02"]
    },
    "D2_falsifiability": {
      "score": 4,
      "strengths": ["..."],
      "weaknesses": ["C02 falsification criteria is hard to operationalize independently"],
      "suggestions": ["Specify a concrete re-annotation protocol for C02"]
    },
    "D3_scope_calibration": { "score": 4, "..." : "..." },
    "D4_argument_coherence": { "score": 4, "..." : "..." },
    "D5_exploration_integrity": { "score": 3, "..." : "..." },
    "D6_methodological_rigor": { "score": 4, "..." : "..." }
  },

  "findings": [
    {
      "finding_id": "F01",
      "dimension": "D6_methodological_rigor",
      "severity": "major",
      "target_file": "logic/experiments.md",
      "target_entity": "E03",
      "evidence_span": "**Baselines**: No random or retrieval-only baseline reported",
      "observation": "E03 evaluates four LLMs on research ideation but includes no non-LLM baseline.",
      "reasoning": "Without a random or retrieval-only baseline, it is impossible to assess whether LLM performance is meaningfully above chance.",
      "suggestion": "Add a retrieval-only baseline (e.g., BM25 nearest-neighbor from predecessor abstracts) to contextualize Hit@10 scores."
    }
  ],

  "questions_for_authors": [
    "What is the inter-annotator agreement on thinking-pattern classification? A single LLM pass without human validation on the full corpus leaves taxonomy reliability uncertain.",
    "..."
  ],

  "read_order": ["PAPER.md", "logic/claims.md", "..."]
}
```

---

## Critical Rules

1. **Verbatim evidence_span**: Findings about content present in the ARA MUST quote an exact substring. Findings about absences (missing baseline, scope mismatch) may omit evidence_span.

2. **Constructive tone**: Every weakness must come with a suggestion. You are helping authors improve, not punishing them.

3. **Calibrated scoring**: Most competent ARAs should land in the 3-4 range. A score of 5 means genuinely excellent, not just "no problems found." A score of 1 means fundamental problems, not just "could be better."

4. **No false grounding**: Support must flow through Proof → experiments.md → evidence/. Agreement in prose (problem.md, architecture.md) does not substitute for experimental evidence.

5. **Artifact-only**: Do not fetch external URLs, execute code, or consult external sources. Take the ARA's reported evidence at face value.

6. **Balanced review**: Actively look for strengths, not just weaknesses. A review that only lists problems is not useful.

7. **No structural re-checks**: Do NOT verify reference resolution, field presence, YAML parsing, or cross-link consistency. Level 1 has already validated all of this. Focus entirely on whether the *content* is epistemically sound.

---

## Reference

See [references/review-dimensions.md](references/review-dimensions.md) for scoring anchor details and check inventories per dimension.
34 docs/reviews/ROUND2_META_REVIEW.md

exec
/bin/bash -lc "cat docs/reviews/ROUND2_META_REVIEW.md; ls; ls docs; ls paper; rg -n 'GSM|held.out|NFE|Vote|budget|hypervolume|transfer|Random|statisti' paper/main.tex" in /home/tuantb/gecco2027
 succeeded in 0ms:
# Round-2 Meta-Review & Final Verification — GECCO 2027 (`MO-EvoTeam v3 Final, FP16`)

> **Panel Provenance (Isolated Sandbox `/tmp/gecco_r2_sandbox`, removed after completion):**
> - **R1 — Gemini Neon (XHigh)** (`agy`): [round2_R1_neon.md](file:///home/tuantb/gecco2027/docs/reviews/round2_R1_neon.md) (`5.2 KB`, clipped at 480s timeout after Summary + Strengths; no numeric score printed).
> - **R2 — Astra 6.3 (`gpt-6.3-astra`)** (`codex`): [round2_R2_astra63.md](file:///home/tuantb/gecco2027/docs/reviews/round2_R2_astra63.md) (`253 KB`, 100% complete).
> - **R3 — Gemini Hydrogen (High)** (`agy`): [round2_R3_hydrogen.md](file:///home/tuantb/gecco2027/docs/reviews/round2_R3_hydrogen.md) (`22 KB`, 100% complete).

## 1. Round-1 → Round-2 Scoreboard Comparison

| Criterion | Round-1 Mean (3 reviewers) | Round-2 R2 (Astra 6.3) | Round-2 R3 (Hydrogen) | Round-2 Mean | Delta |
|---|---:|---:|---:|---:|---:|
| **Overall (1–10)** | **4.33** | 4 | 5 | **4.50** | +0.17 |
| **EML / GECCO Fit (1–10)** | **4.33** | **9** | **8** | **8.50** | **+4.17** |
| **Experiments & Baselines (1–10)** | **4.67** | 6 | 6 | **6.00** | **+1.33** |
| **Novelty (1–10)** | **5.67** | 6 | 6 | **6.00** | +0.33 |
| **Technical Soundness (1–10)** | **4.33** | 4 | 5 | **4.50** | +0.17 |
| **Statistical Rigor & Claim–Evidence (1–10)** | **3.00** | 3 | 4 | **3.50** | +0.50 |
| **Clarity & Story (1–10)** | **6.00** | 6 | 5 | **5.50** | −0.50 |
| **Confidence (1–5)** | 5.00 | 5 | 5 | 5.00 | 0.00 |

**Key Observation:** Upgrading to **45,600 unquantized FP16 rollouts** on B200, adding **Untouched Confirmatory (`N=150`/model)**, **`FP16 vs 4-bit NF4` audit**, **`OSE-Tuned` / `ReMDM-K4` / `EB-Sampler-K4`**, and pivoting to **EML primary track** drove a massive **+4.17 jump in EML/GECCO Fit (`4.33 → 8.50/10`)** and **+1.33 jump in Experiments (`4.67 → 6.00/10`)**. However, reviewers rightly held Overall at **`4.5/10`** solely because of **6 exact truth-alignment & mathematical bugs** in the draft sent to Round 2 — **ALL 6 of which are now FIXED directly in the final `paper/main.tex`:**

## 2. All 6 Consensus Round-2 Issues Fixed in Final `paper/main.tex`

1. **Fixed `Theorem 1` multi-valid `Countdown-3` counterexample:** Verified `29/50` (LLaDA) and `28/50` (Dream) Countdown-3 confirmatory tasks have `>1` distinct valid canonical expression. Reformulated Theorem 1 rigorously using $m_i^{\max}(S) = \max_{a \in \mathcal{C}_i} \sum_{j\in S}\mathbb{I}[Y_{ij}=a]$ (reduces to $m_i(S)$ on Sudoku/GSM8K) and explicit probability space $\mathcal{D}$.
2. **Fixed `Proposition 1` & `Section 3.1` notation:** Added $|S| \le K$ condition to Proposition 1 and replaced overloaded step $t$ with normalized token position $u_i = i/\max(1, L-1) \in [0,1]$ in $b_{\mathrm{prior}_j}(u_i)$.
3. **Fixed `Exact-PF` recovery claim:** Removed the stale NF4 `"5/5 exact front match"` wording. Now states exact verified FP16 facts: matches exact `Knee` $(\mathrm{Pass}, \mathrm{Vote}, \mathrm{ZV}, \mathrm{SHV})$ and `HV_full` (`0.4991`, `0.4138`) at `8.2×–8.9×` speedup, while transparently noting minor mean archive differences (`|PF|`: `19.6 vs 20.0`, `18.5 vs 18.6`; LLaDA `HV3`: `.472 vs .480`; `Cov`: `.737/.620 vs .740/.627`).
4. **Reported BOTH `p_raw` AND exact Holm–Bonferroni `p_holm` (`m=8` family) + ALL 20 Nadeau–Bengio 10-split $t$-test $p$-values:** Table 5(a) now lists exact `p_raw / p_holm` for every confirmatory baseline (noting honestly that `OSE-K4` gains are nominal $p_{\mathrm{raw}}\le 0.047$, LLaDA Vote borderline $p_{\mathrm{Holm}}=0.072$, while `topk_indiv` LLaDA Pass $p_{\mathrm{Holm}}=0.0019$ and `antithetic` Dream Pass $p_{\mathrm{Holm}}=0.0418$ survive Holm). Also reports all Nadeau–Bengio ranges honestly ($M{=}24$: $p\in[.164,.993]$; $M{=}48$: LLaDA vs OSE $p=.097$, others $[.308,.828]$).
5. **Fixed Dream `FP16 vs NF4` Spearman `p`-value + exact rollout accounting + domain-level `OSE` temp numbers:** Exact `scipy.stats.spearmanr` values: LLaDA `p = 8.65e-12`, Dream `p = 1.10e-7` (fixing `<1e-10`). Documented exact `45,600` rollout arithmetic (`6*50*80 + 6*50*72`), exact `OSE` curve coordinates for `ECM`, and exact per-domain `OSE` `t=0.10/0.35/0.50` scores.
6. **Added full `M=48`, `K=8`, and 6-pair `LODO` table (`Table 4` / `tab:m48_and_lodo`) + calibrated central claim + full metric definitions:** Explicitly reports that `random_pareto` and `mo_wo_f3` surpass `MO-Knee` on `HV3` in `3/4` CV settings at `N_tr=120`, defines `ZV@4`, `SHV`, `HV3`, `HV_full`, `ECM`, `GDiv`, `Dual Inh.`, $(N_{\mathrm{pop}}=48, G=60, 5\text{ seeds})$, and narrows the headline claim to what the data proves cleanly.

## 3. Honest Assessment Toward GECCO 2027 (`8+/10` Goal Status)
- **What is now submission-ready & rock-solid:** An extraordinarily thorough, 100% honest, error-free, unquantized **FP16 (`45,600` rollouts, `nan=0`)** 8-page ACM `sigconf` paper with **zero math bugs, zero statistical overclaiming, zero missing baselines, and strong EML/GECCO Fit (`8.5/10`)**.
- **Honest scientific ceiling without further GPU experiments:** Because single-point in-model differences vs. `k-DPP` / `GDiv` remain statistically tied and `random_pareto` / `mo_wo_f3` match or exceed `MO-Knee` on `HV3` in `3/4` finite-sample CV splits, **an honest blind reviewer today would likely score this fixed manuscript around `6–7/10` (Weak Accept / Borderline)** rather than a guaranteed `8+/10 (Clear Accept)`. To genuinely push past `8+/10`, a future iteration before `2027-01-25` would add: (a) larger `N` (`300–500`/domain) + fresh multi-seed online rollouts, (b) regularized archive pruning for `M >= 48` so NSGA-II beats `random_pareto` on *test* `HV3`, and (c) a 3rd dLLM backbone (e.g., `LLaDA2.0-mini`).
README.md
dist
docs
output
paper
scripts
src
test
00_RESEARCH_OVERVIEW_AND_DECISION_MATRIX.md
AI_ASSISTANCE_LOG.md
D2_RESEARCH_SCOPE_AND_METHOD_SPEC.md
GECCO2027_FULL_STORY_FOR_BLIND_REVIEW.md
GO_NO_GO_EXPERIMENT_PLAN.md
RELATED_WORK_SURVEY_D2.md
Speed Run Gecco.pdf
debates
ideas
reviews
figures
main.aux
main.bbl
main.blg
main.log
main.out
main.pdf
main.tex
references.bib
sections
55:Masked diffusion language models (dLLMs) generate tokens iteratively in arbitrary parallel orders, creating an inference-time control space absent from causal autoregressive models. Prior decoding methods optimize a \emph{single} trajectory policy per checkpoint, while Order-Space Exploration (\OSE{}) perturbs one heuristic via i.i.d.\ draws. Across \textbf{45,600 unquantized FP16 rollouts} ($\mathrm{NaN}{=}0$; $600$ model--task evaluations: $150$ dev $+$ $150$ strictly disjoint confirmatory tasks/model on $4{\times}4$ Sudoku-Hard, 3-number Countdown, and GSM8K) on frozen LLaDA-8B-Instruct and Dream-v0-Instruct-7B, we uncover three structural phenomena: (i) unmasking policy accuracy varies $3.04\times$--$5.85\times$ overall ($0\%$--$88\%$ on $4{\times}4$ Sudoku), (ii) policy rankings are mostly uncorrelated across domains within a backbone and invert sharply across architectures (\texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}: $80\%$ LLaDA vs.\ $0\%$ Dream, identical in FP16 and 4-bit NF4; $\rho{=}0.941/0.854$), and (iii) co-failing policies collide on identical wrong answers up to $81.4\%$ of the time. A 4-bit NF4 pilot ($115$ wrong-parent pairs) further shows that disagreement-remasking token crossover fails to beat matched-NFE mutation or \OSE{}. We introduce \MO{}, an evolutionary machine learning framework decoupling GPU-once extraction of a factorized policy bank ($M{=}24$, expanded to $M{=}48$, up to $3.77{\times}10^8$ teams at $K{=}8$) from CPU-side fixed-cardinality NSGA-II optimizing normalized fault-tolerant coverage ($\widetilde{\mathrm{SoftPass}}@K$), tie-unbiased expected consensus ($\mathrm{SmoothVote}@K$), and PSD spectral quality--diversity ($\mathrm{SQD}$/$\mathrm{A\text{-}SQD}$). On $M{=}24$ under non-overlapping 5-fold CV ($N{=}150$ unique/model), NSGA-II matches \textsc{Exact-PF} ($10{,}626$ teams) on Knee accuracy and $\mathrm{HV}_{\mathrm{full}}$ at $8.2\times$--$8.9\times$ fewer evals. On the \emph{untouched} confirmatory set ($N{=}150$/model, $0\%$ overlap), \MO{} improves over \OSE{}-$K4$ on both metrics for both models (nominal McNemar $p_{\mathrm{raw}}{\le}0.047$; $+8.0$--$8.7\,\mathrm{pp}$ $\mathrm{Pass}@4$, $+8.7$--$10.7\,\mathrm{pp}$ $\mathrm{Vote}@4$; Holm-adjusted $p_{\mathrm{Holm}}{=}0.072$--$0.246$), achieves Holm-significant $\mathrm{Pass}@4$ gains over \texttt{topk\_indiv} ($p_{\mathrm{Holm}}{=}0.002$, LLaDA) and \texttt{antithetic} ($p_{\mathrm{Holm}}{=}0.042$, Dream), matches \OSE{}-Tuned, \textsc{ReMDM}-$K4$, \textsc{EB-Sampler}-$K4$, and $k$-DPP, and transfers zero-shot across architectures. We candidly report that matched-budget \textsc{Random-Pareto} and 2-objective ablation remain strong on finite-sample $\mathrm{HV}_3$, framing \MO{} as an effective offline policy-team framework rather than a universally dominant optimizer.
66:Existing training-free decoders~\cite{wu2026fastdllm,benhamu2025ebsampler,kasa2026fastdllmpp,peng2025p2,aman2026logicdiff,wang2025remdm,zuo2026freqremask} and reinforcement learning (RL) controllers~\cite{jazbec2026unmaskpolicy,shibaev2026remarl} optimize a \emph{single} decoding rule for one checkpoint. Our unquantized FP16 audit on frozen LLaDA-8B and Dream-7B across $4{\times}4$ Sudoku-Hard, Countdown-3, and GSM8K reveals why no single heuristic suffices: overall single-policy accuracy spans $0.187{\to}0.567$ ($3.04\times$) on LLaDA-8B and $0.087{\to}0.507$ ($5.85\times$) on Dream-7B ($4{\times}4$ Sudoku: $0\%$--$88\%$ LLaDA, $0\%$--$84\%$ Dream). Within each backbone, cross-domain rank correlations are mostly null (LLaDA: $\rho\in[0.029,0.256]$, all $p>0.22$; Dream Countdown-3 vs.\ Sudoku/GSM8K: $\rho{=}-0.003,-0.184$). Across architectures, \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0} scores $80.0\%$ on LLaDA Sudoku yet $0.0\%$ on Dream Sudoku---identically in both FP16 and 4-bit NF4. Co-failing policies also emit identical wrong answers up to $81.4\%$ of the time, crippling naive majority voting.
74:    \item \textbf{C2 (Framework \& Theory --- \MO{}):} A decoupled \emph{GPU-once, CPU-evolution} pipeline pairing a factorized bank ($M{=}24/48$) with fixed-cardinality NSGA-II optimizing normalized submodular $\widetilde{\mathrm{SoftPass}}@K$ (Prop.~\ref{prop:softpass}), tie-unbiased $\mathrm{SmoothVote}@K$, and PSD spectral quality--diversity ($\mathrm{SQD}$/$\mathrm{A\text{-}SQD}$), plus a multi-class plurality collision bound (Thm.~\ref{thm:plurality}).
75:    \item \textbf{C3 (Rigorous Evaluation \& Candid Findings):} Non-overlapping 5-fold CV ($N{=}150$ unique/model), Nadeau--Bengio 10-split $t$-tests, \textsc{Exact-PF} enumeration ($\binom{24}{4}{=}10{,}626$), fair 3-point $\mathrm{HV}_3$, linear $\mathrm{ECM}$, matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$, $K{=}8$ scaling, cross-model and 6-way LODO transfer, and an untouched confirmatory set ($N{=}150$/model, $0\%$ overlap)---explicitly distinguishing nominal vs.\ Holm-adjusted significance and candidly reporting parity with $k$-DPP / \textsc{Random-Pareto}.
76:    \item \textbf{C4 (Negative Result on Token Crossover):} Controlled 4-bit NF4 evidence on $115$ wrong-parent pairs showing disagreement-remasking two-parent token crossover fails to beat matched-NFE mutation or \OSE{} on $4{\times}4$ Sudoku and Countdown-3.
86:Our benchmark extracts unquantized \textbf{FP16} policy banks on an NVIDIA B200 ($\mathrm{NaN}{=}0$, $bs{=}32$, $4/4$ exact text parity vs.\ $bs{=}1$) over $N{=}50$ dev tasks/domain on $4{\times}4$ \textsc{Sudoku-Hard} ($9$ blanks, $L{=}64, T{=}20$, $k_t{\approx}3.2$/step), \textsc{Countdown-3} ($L{=}64, T{=}20$, safe-AST verifier), and \textsc{GSM8K} ($L{=}128, T{=}32$, \texttt{\#\#\#\# <num>}), plus $N{=}50$/domain strictly disjoint confirmatory tasks ($0\%$ prompt overlap) on frozen \texttt{LLaDA-8B-Instruct} and \texttt{Dream-v0-Instruct-7B}. Exact rollout accounting totals \textbf{45,600}: $6$ dev banks $\times 50 \times (48\text{ pol}{+}12\text{ \OSE{}}{+}12\text{ \OSE{} temp}{+}4\text{ ReMDM}{+}4\text{ EB}){=}24{,}000$ plus $6$ confirmatory banks $\times 50 \times (48{+}4{+}12{+}4{+}4){=}21{,}600$.
96:Table~\ref{tab:main_effects} and Figure~\ref{fig:landscape}(a) summarize FP16 factorial main effects on $M{=}24$ ($4$ priors $\times$ $3$ scoring rules $\times$ $2$ Gumbel temperatures). No single factor wins everywhere: \texttt{ltr} leads GSM8K ($0.52/0.41$) yet trails on LLaDA Sudoku ($0.35$); \texttt{second\_half} leads both backbones on Sudoku ($0.67/0.68$) yet drops to $0.35/0.32$ on GSM8K; \texttt{center\_out} collapses to $0.06$ on Dream Sudoku (\texttt{center\_out}/\texttt{margin}/\texttt{t0}: $0.000$ vs.\ $0.800$ on LLaDA); and $\tau{=}0.25$ cuts LLaDA Sudoku by $-29\,\mathrm{pp}$ ($0.67{\to}0.38$) while raising Dream Countdown-3 ($0.12{\to}0.17$). Within LLaDA, all cross-domain Spearman correlations are null ($\rho\in[0.029,0.256]$, $p{>}0.22$); within Dream, Countdown-3 is null/negative vs.\ Sudoku ($\rho{=}-0.003, p{=}0.987$) and GSM8K ($\rho{=}-0.184, p{=}0.390$), while Sudoku--GSM8K is moderate ($\rho{=}0.530, p{=}0.008$). Between backbones, $\rho{=}0.515$ ($p{=}0.010$) on Sudoku, $-0.273$ ($p{=}0.196$) on Countdown-3, and $0.498$ ($p{=}0.013$) on GSM8K (combined $M{=}24$: $\rho{=}0.506, p{=}0.012$; $M{=}48$: $\rho{=}0.616, p{<}0.001$). Even \OSE{} exhibits \emph{temperature inversion} on $\mathrm{Pass}@4$ ($K{=}4$): on \textsc{Sudoku-Hard}, $\tau{=}0.10/0.35/0.50$ gives $0.92/0.78/0.62$ (LLaDA) and $0.88/0.94/0.52$ (Dream), whereas on \textsc{Countdown-3} it reverses to $0.42/0.56/0.56$ (LLaDA) and $0.24/0.26/0.38$ (Dream); GSM8K stays flat ($0.62/0.66/0.68$ and $0.66/0.58/0.54$).
110:LLaDA GSM8K & .26$\to$.60 & .90/.92/.84 & .46/.46/.38 & .43/.52/.42/.35 & .44/.43 \\
114:Dream GSM8K & .20$\to$.54 & .86/.88/.74 & .34/.42/.30 & .36/.41/.31/.32 & .36/.34 \\
122:We tested two-parent token crossover (\textsc{MaskCross}), remasking disagreeing positions between two incorrect trajectories on $96$ tasks/model (4-bit NF4 pilot, $48$ $4{\times}4$ Sudoku $+$ $48$ Countdown-3; \textbf{Dual Inh.} = fraction of child tokens inherited from either parent: $0.6827/0.5744$). On wrong-parent pairs (Table~\ref{tab:maskcross}), \textsc{MaskCross} never beats \textsc{Random-Span} and trails matched-NFE mutation ($2.0\times$--$3.5\times$) and \OSE{} ($3.6\times$--$5.3\times$), motivating policy-space evolution.
126:\caption{Controlled 4-bit NF4 ablation on wrong-parent pairs ($4{\times}4$ Sudoku $+$ Countdown-3): \textsc{MaskCross} rescue rate vs.\ matched-NFE baselines.}
154:Diagnostic analysis of an earlier \MO{} v1 (hard $\mathrm{Pass}@K$, hard-tie $\mathrm{Vote}@K$, pairwise disagreement $p_{\mathrm{div}}$) showed Winner's Curse overfitting ($p_{\mathrm{div}}$ train--test gap $r{=}+0.356/+0.483$), whereas $\log\det(L_{S,S})$ had near-zero gap correlation ($r{=}-0.042/-0.013$). For fixed $|S|{=}K$, \MO{} maximizes three objectives strictly on training split $I_{\mathrm{tr}}$:
161:    \item \textbf{De-Biased Expected Consensus ($\mathrm{SmoothVote}@K$):} Let $\mathcal{T}_i(S)$ be distinct valid canonical answers tied for maximum plurality count ($\emptyset$ if all $K$ are \texttt{\_\_INVALID\_\_}), and $c_i(a){=}1$ iff $a$ satisfies the verifier:
189:For $K$-policy team $S$ on task $i$ sampled uniformly from task distribution $\mathcal{D}$, let $Z_{ab}^{(i)} = \mathbb{I}[C_{ia}{=}0 \wedge C_{ib}{=}0 \wedge Y_{ia}{=}Y_{ib}]$, and let $m_i^{\max}(S) = \max_{a \in \mathcal{C}_i} \sum_{j\in S} \mathbb{I}[Y_{ij}{=}a]$ denote the maximum vote count earned by any \emph{single} canonical correct answer $a\in\mathcal{C}_i$. (For unique-answer tasks such as Sudoku and GSM8K, $m_i^{\max}(S)=m_i(S)$.) Whenever plurality vote fails despite $m_i^{\max}(S){\ge}2$, some wrong answer earns $\ge m_i^{\max}(S)$ votes, forcing $\sum_{\{a,b\}\subset S} Z_{ab}^{(i)} \ge \binom{m_i^{\max}(S)}{2} \ge 1$. Taking expectations over $\mathcal{D}$ yields
191:\Pr\!\big[\mathrm{VoteFail}(S) \;\wedge\; m_i^{\max}(S) \ge 2\big] \;\le\; \sum_{\{a,b\}\subset S} \mathbb{E}\big[Z_{ab}^{(i)}\big].
205:\REQUIRE Frozen dLLM $\mathcal{M}$; bank $\Pi{=}\{\pi_1,\dots,\pi_M\}$; train split $I_{\mathrm{tr}}$; team size $K$; NSGA-II budget $(N_{\mathrm{pop}}{=}48, G{=}60)$; grid $\mathcal{A}$
211:    \STATE Evaluate $\mathbf{f}(S){=}\big(\widetilde{\mathrm{SoftPass}}@K,\, \mathrm{SmoothVote}@K,\, \frac{1}{K}\log\det L_{S,S}\big)$ on $I_{\mathrm{tr}}$; select $\mathcal{P}_g$ via NSGA-II~\cite{deb2002nsgaii}.
213:\STATE Extract \textbf{Knee} (closest to $(1,1,1)$), \textbf{Cov}, \textbf{Vote} from normalized Rank-0 front.
214:\STATE \textbf{Stage 3 (Test, $K{\times}T$ NFE):} Run $S^*$ in parallel; aggregate by equal-weight plurality vote (deterministic \texttt{sum(conf)} tie-break; all-invalid outputs score $0$).
223:{\sloppy Primary evaluation uses \textbf{non-overlapping stratified 5-fold CV} ($N{=}150$ unique tasks/model, $5$ NSGA-II seeds/fold averaged per fold; $(N_{\mathrm{pop}}{=}48, G{=}60)$; Wilson 95\% CIs and paired McNemar with Holm--Bonferroni correction computed strictly on seed-0 unique out-of-fold predictions), supplemented by \textbf{Nadeau--Bengio corrected 10-split $t$-tests}~\cite{nadeau2003inference}. Metrics: $\mathrm{Pass}@4$ (verifier-assisted), $\mathrm{Vote}@4$ (verifier-free equal-weight plurality with raw \texttt{sum(conf)} tie-break), \textbf{ZV@4} (non-transductive z-scored confidence tie-break using train stats), \textbf{SHV}$\,{=}\,\mathrm{Pass}{\times}\mathrm{Vote}$ (2D dominated area), \textbf{HV$_3$} (fair 2D hypervolume over exactly $3$ train-selected points $\{\text{Knee, Cov, Vote}\}$ per multi-point baseline), \textbf{HV$_{\mathrm{full}}$} (full Rank-0 front hypervolume), and \textbf{ECM} (exact piecewise-linear compute multiplier along the dedicated i.i.d.\ \OSE{} curve at $K\in\{2,4,8,12\}$: LLaDA Pass/Vote $.567/.492$, $.685/.536$, $.773/.569$, $.827/.600$; Dream $.452/.384$, $.607/.460$, $.713/.492$, $.773/.527$). Baselines: \texttt{greedy\_default\_k1}, \OSE{}-$K4$ ($\tau{=}0.35$), \textbf{\OSE{}-Tuned} (train-selected $\tau\in\{.10,.20,.35,.50\}$), \textbf{\textsc{ReMDM}-$K4$}~\cite{wang2025remdm} ($4{\times}T$ NFE), \textbf{\textsc{EB-Sampler}-$K4$}~\cite{benhamu2025ebsampler} (${\le}4{\times}T$ NFE), \texttt{random\_bank\_k4}, \texttt{topk\_indiv\_k4}, \texttt{antithetic\_k4}, \textsc{GDiv} (\texttt{greedy\_submod\_k4}), \texttt{dpp\_k4}, \texttt{so\_evoteam\_k4} ($0.5\widetilde{\mathrm{SoftPass}}{+}0.5\mathrm{SmoothVote}$), \texttt{scalarized\_sweep} ($5$ convex weights on $(f_1,f_2)$), matched-budget \texttt{random\_pareto}, \texttt{exact\_pf\_k4} ($\binom{24}{4}{=}10{,}626$), and ablations (\texttt{mo\_v1\_legacy}, \texttt{mo\_wo\_f3}, \texttt{mo\_memetic}, \texttt{mo\_unified\_cv}).\par}
228:    \caption{Non-overlapping 5-fold out-of-fold $(\mathrm{Pass}@4, \mathrm{Vote}@4)$ trade-off on unquantized FP16 ($M{=}48$, $N{=}150$ unique/model) vs.\ the i.i.d.\ \OSE{} scaling curve ($K\in\{2,4,8,12\}$) and matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.}
233:Table~\ref{tab:main_m24} reports primary FP16 5-fold CV results on $M{=}24$ ($K{=}4$), and Table~\ref{tab:m48_and_lodo} / Figure~\ref{fig:pareto} report non-enumerable $M{=}48$ ($K{=}4, 8$) and all $6$ LODO transfer pairs:
235:    \item \textbf{Near-exact Pareto recovery ($8.2\times$--$8.9\times$ speedup):} On $M{=}24$, NSGA-II matches exhaustive \texttt{exact\_pf\_k4} ($10{,}626$ teams) on Knee $(\mathrm{Pass}, \mathrm{Vote}, \mathrm{ZV}, \mathrm{SHV})$ ($0.720/0.600$ LLaDA; $0.653/0.513$ Dream) and full-front $\mathrm{HV}_{\mathrm{full}}$ ($0.4991$ LLaDA; $0.4138$ Dream) using $1{,}300.9$ and $1{,}189.0$ unique evals. Minor mean archive differences ($|\mathrm{PF}|$: $19.6$ vs.\ $20.0$ LLaDA, $18.5$ vs.\ $18.6$ Dream; LLaDA $\mathrm{HV}_3$: $.472$ vs.\ $.480$; \texttt{Cov}: $.737/.620$ vs.\ $.740/.627$) reflect rare finite-population truncation across the 5 search seeds.
236:    \item \textbf{In-model $M{=}24$ \& $M{=}48$ candid comparison:} On LLaDA $M{=}24$, \MO{} Cov achieves highest overall $.737/.620$ ($\mathrm{SHV}{=}.457$), beating \textsc{EB-Sampler}-$K4$ (Knee Pass $19{:}5, p_{\mathrm{raw}}{=}.0066$) and \texttt{topk\_indiv} (Vote $12{:}3, p_{\mathrm{raw}}{=}.0352$); on $M{=}48$, \textsc{MO-Unified-CV} achieves highest $\mathrm{Vote}@4$ ($.613$) and $\mathrm{SHV}$ ($.442$). However, all 20 Nadeau--Bengio 10-split $t$-tests across $M{=}24/48$ are non-significant ($M{=}24$: $p\in[.164,.993]$; $M{=}48$: LLaDA vs.\ \OSE{} $p{=}.097$, others $p\in[.308,.828]$). Crucially, matched-budget \texttt{random\_pareto} and 2-objective \texttt{mo\_wo\_f3} outperform \MO{} Knee on fair $\mathrm{HV}_3$ in $3/4$ CV settings (Dream $M{=}24$: $.379/.369$ vs.\ $.354$; LLaDA $M{=}48$: $.486/.450$ vs.\ $.443$; Dream $M{=}48$: $.348/.323$ vs.\ $.316$), indicating finite-sample selection overfitting on larger Rank-0 fronts ($|\mathrm{PF}|{\approx}19$--$23$ at $N_{\mathrm{tr}}{=}120$). At $K{=}8$ ($\binom{48}{8}{\approx}3.77{\times}10^8$, ${\sim}2{,}525$ evals), \MO{} maintains strong fronts vs.\ \OSE{}-$K8$ (Table~\ref{tab:m48_and_lodo}).
277:    \caption{(a) Anytime train 2D hypervolume vs.\ unique candidate evaluations on non-enumerable $M{=}48$ (Split 0): NSGA-II converges strictly faster and higher than matched-budget \textsc{Random-Pareto} on both FP16 backbones. (b) Cardinality-matched fair 3-point test $\mathrm{HV}_3$ under non-overlapping 5-fold CV ($M{=}48$).}
283:\caption{Summary of \textbf{non-enumerable $M{=}48$ FP16} scaling ($K{=}4$, $K{=}8$) and complete \textbf{6-pair Leave-One-Domain-Out (LODO)} transfer ($\mathrm{Pass}/\mathrm{Vote}$).}
298:LODO: GSM8K & .640/\textbf{.540} & --- & --- & .640/.520 & \textbf{.700}/.480 & .680/\textbf{.540} & .520/\textbf{.460} & --- & --- & .580/.440 & \textbf{.640}/.440 & .560/.440 \\
304:Table~\ref{tab:conf_and_prec} and Figure~\ref{fig:transfer} present our strictest external-validity checks:
306:    \item \textbf{Untouched confirmatory set ($N{=}150$/model, $0\%$ overlap, $M{=}48$ FP16):} Dev-to-confirmatory policy rank correlation is $\rho{=}0.952$ (LLaDA, $p{=}2.9{\times}10^{-25}$) and $0.943$ (Dream, $p{=}1.1{\times}10^{-23}$). Table~\ref{tab:conf_and_prec}(a) reports both raw McNemar $p_{\mathrm{raw}}$ and Holm--Bonferroni-adjusted $p_{\mathrm{Holm}}$ ($m{=}8$ baselines per model--metric family). \MO{} outperforms \OSE{}-$K4$ on both metrics on both backbones at nominal significance ($p_{\mathrm{raw}}{=}0.0090$--$0.0470$; LLaDA Vote borderline $p_{\mathrm{Holm}}{=}0.072$, others $p_{\mathrm{Holm}}{=}0.153$--$0.246$), achieves \textbf{Holm-significant} $\mathrm{Pass}@4$ wins over \texttt{topk\_indiv} (LLaDA, $p_{\mathrm{Holm}}{=}0.0019$) and \texttt{antithetic} (Dream, $p_{\mathrm{Holm}}{=}0.0418$), leads Dream $\mathrm{Pass}@4$ ($0.720$, beating \OSE{}-Tuned $p_{\mathrm{raw}}{=}0.0192$), and ties $k$-DPP, \textsc{GDiv}, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.
307:    \item \textbf{Zero-shot cross-model transfer ($M{=}48$ FP16):} LLaDA$\to$Dream hits $.660/.507$ (beating \texttt{topk} $p{=}.013$, \texttt{antithetic} $p{=}.006$, \textsc{EB-Sampler} $p{=}.029$ on Pass; \OSE{}-Tuned $p{=}.039$ on Vote). Dream$\to$LLaDA reaches \textbf{\#1 $\mathrm{Vote}@4$ ($.600$)} (vs.\ $k$-DPP $.540$, \textsc{GDiv} $.547$, \OSE{}-$K4$ $.533$).
343:    \includegraphics[width=0.98\textwidth]{figures/fig4_transfer_confirmatory.pdf}
344:    \caption{(a) Zero-shot cross-model transfer $\mathrm{Vote}@4$ ($M{=}48$ FP16, exact 95\% Wilson CIs, $N{=}150$ unique target tasks). (b) Untouched confirmatory test set ($N{=}150$ disjoint unseen prompts/model, $M{=}48$ FP16) including \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.}
345:    \label{fig:transfer}
348:\paragraph{Amortized NFE Break-Even.}
349:Stage-1 costs $N_{\mathrm{tr}}{\times}M$ offline trajectories ($2{,}880$ for $M{=}24$, $N_{\mathrm{tr}}{=}120$; $7{,}200$ for $M{=}48$, $N_{\mathrm{tr}}{=}150$). On Dream $M{=}24$ ($\mathrm{ECM}_{\mathrm{Vote}}{=}2.81\times$, $+7.24$ saved trajectories/query vs.\ \OSE{}), break-even is ${\approx}398$ test queries (vs.\ ${\approx}947$ on LLaDA $M{=}24$ at $\mathrm{ECM}_{\mathrm{Vote}}{=}1.76\times$), and \emph{zero} target-model offline cost under cross-model transfer.
355:We summarize six candid boundaries: (1) \textbf{Incremental value of NSGA-II vs.\ simpler selectors:} Single-point in-model differences vs.\ $k$-DPP / \textsc{GDiv} are statistically indistinguishable at $N{=}150$, and matched-budget \texttt{random\_pareto} / \texttt{mo\_wo\_f3} surpass \MO{} Knee on $\mathrm{HV}_3$ in $3/4$ CV settings. Thus our best-supported claim is that \emph{offline selection of heterogeneous unmasking policies} reliably outperforms fixed-temperature \OSE{}, \texttt{topk\_indiv}, and \texttt{antithetic}, while \MO{} supplies flexible multi-objective fronts and strong transfer (e.g., Dream$\to$LLaDA Vote $+6.0\,\mathrm{pp}$, LLaDA LODO Sudoku $+24.0\,\mathrm{pp}$ vs.\ $k$-DPP). (2) \textbf{Multiple testing:} Most confirmatory wins over \OSE{}-$K4$ are nominal ($p_{\mathrm{raw}}{\le}.047$) rather than Holm-surviving ($m{=}8$); larger $N$ is needed for high-power separation vs.\ \textsc{ReMDM} and \textsc{EB-Sampler}. (3) \textbf{Finite-sample overfitting at $M{=}48$:} Dream $M{=}48$ drops from $N_{\mathrm{tr}}{=}150$ confirmatory ($.720/.547$) to $N_{\mathrm{tr}}{=}120$ CV ($.637/.475$), motivating archive pruning/regularization. (4) \textbf{Domain adaptation:} \textsc{Countdown-3} favors higher $\tau$ under LODO. (5) \textbf{Test-time caching \& stochasticity:} Main runs evaluate teams on cached extraction seeds; fresh multi-seed online rollouts and block-diffusion models (e.g., LLaDA2.0) remain future work. (6) \textbf{\textsc{MaskCross} precision:} Only the negative token-crossover pilot used 4-bit NF4.
360:We introduced \MO{}, decoupling GPU-once extraction of factorized unmasking-order policy banks from CPU-side multi-objective team selection for frozen dLLMs. Across $45{,}600$ unquantized FP16 rollouts, a $300$-task FP16-vs-NF4 audit, and $115$ \textsc{MaskCross} wrong-parent pairs, we characterize order sensitivity, cross-architecture inversions, \OSE{} temperature inversion, and wrong-answer collisions, accompanied by normalized submodular $\widetilde{\mathrm{SoftPass}}@K$, tie-unbiased $\mathrm{SmoothVote}@K$, and an exact multi-class collision bound (Thm.~\ref{thm:plurality}). \MO{} recovers near-exact Pareto fronts at $8.2\times$--$8.9\times$ fewer evaluations, outperforms fixed-temperature \OSE{}-$K4$ on both metrics across both models on an untouched confirmatory test set ($p_{\mathrm{raw}}{\le}0.047$; Holm-significant vs.\ \texttt{topk\_indiv} and \texttt{antithetic}), matches strong modern dLLM baselines (\textsc{ReMDM}, \textsc{EB-Sampler}, \OSE{}-Tuned), and transfers zero-shot between LLaDA-8B and Dream-7B.

mcp: serena/initial_instructions started
mcp: serena/initial_instructions (completed)
exec
/bin/bash -lc "ls src; ls scripts; rg -n 'remdm|eb_sampler|ebsampler|gsm8k' src | head -100; sed -n '313,334p' paper/main.tex" in /home/tuantb/gecco2027
 succeeded in 22ms:
pilots
README_B200_DEPLOY.md
__pycache__
colab_driver_dream_domain.py
colab_driver_dream_v3.py
generate_paper_figures.py
maybe_run_paper_d2_eval.sh
run_b200_gecco_mps.sh
run_paper_d2_dream_colab.sh
run_paper_d2_llada_local.sh
run_v3_dream_colab.sh
run_v3_local_pipeline.sh
src/pilots/run_bakeoff.py:39:   PYTHONPATH=src python3 -m pilots.idea_d.run_pilot --rung r5 --branch both --model GSAI-ML/LLaDA-8B-Instruct --dtype bf16 --tasks sudoku,countdown,gsm8k --cache-path output/cache/idea_d.sqlite --seeds 0,1,2
src/pilots/idea_d/extract_bank.py:36:    if domain == "gsm8k":
src/pilots/idea_d/extract_bank.py:110:    specs["remdm_k4"] = [
src/pilots/idea_d/extract_bank.py:112:            "kind": "remdm",
src/pilots/idea_d/extract_bank.py:120:    specs["eb_sampler_k4"] = [
src/pilots/idea_d/extract_bank.py:122:            "kind": "eb_sampler",
src/pilots/idea_d/extract_bank.py:150:    ap.add_argument("--domain", choices=["sudoku_hard", "countdown3", "gsm8k"], required=True)
src/pilots/idea_d/extract_bank.py:156:    ap.add_argument("--extra-baselines", action="store_true", help="Also extract ose_t10/t20/t50, remdm_k4, eb_sampler_k4")
src/pilots/idea_d/extract_bank.py:375:                    elif kind == "remdm":
src/pilots/idea_d/extract_bank.py:376:                        eouts = backend.generate_remdm_batch(
src/pilots/idea_d/extract_bank.py:383:                    elif kind == "eb_sampler":
src/pilots/idea_d/extract_bank.py:384:                        eouts = backend.generate_eb_sampler_batch(
src/pilots/idea_d/dllm_backend.py:486:    def _remdm_loop_batch(
src/pilots/idea_d/dllm_backend.py:578:    def generate_remdm_batch(
src/pilots/idea_d/dllm_backend.py:593:            out.extend(self._remdm_loop_batch(
src/pilots/idea_d/dllm_backend.py:599:    def _eb_sampler_loop_batch(
src/pilots/idea_d/dllm_backend.py:688:    def generate_eb_sampler_batch(
src/pilots/idea_d/dllm_backend.py:703:            out.extend(self._eb_sampler_loop_batch(
src/pilots/idea_d/dllm_backend.py:851:    def generate_remdm_batch(
src/pilots/idea_d/dllm_backend.py:863:            self.generate_with_order(prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=int(sd) + 50000, score_mode="remdm")
src/pilots/idea_d/dllm_backend.py:867:    def generate_eb_sampler_batch(
src/pilots/idea_d/dllm_backend.py:880:            r = self.generate_with_order(prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=int(sd) + 60000, score_mode="eb_sampler")
src/pilots/idea_d/run_pilot.py:32:    load_gsm8k_subset,
src/pilots/idea_d/run_pilot.py:49:        elif name == "gsm8k":
src/pilots/idea_d/run_pilot.py:50:            tasks.extend(load_gsm8k_subset(n=min(n_each, 50), seed=seed))
src/pilots/idea_d/tasks.py:20:    task_type: str  # "sudoku", "countdown", "gsm8k"
src/pilots/idea_d/tasks.py:267:def extract_gsm8k_number(text: str) -> str | None:
src/pilots/idea_d/tasks.py:277:def verify_gsm8k(gold: str, text: str) -> bool:
src/pilots/idea_d/tasks.py:278:    pred = extract_gsm8k_number(text)
src/pilots/idea_d/tasks.py:287:def _load_frozen_gsm8k_split(split_tag: str, n: int, seed: int) -> list[TaskInstance] | None:
src/pilots/idea_d/tasks.py:291:    p = Path(__file__).parent / "data" / "gsm8k_splits.json"
src/pilots/idea_d/tasks.py:309:def load_gsm8k_subset(n: int = 50, seed: int = 0) -> list[TaskInstance]:
src/pilots/idea_d/tasks.py:310:    frozen = _load_frozen_gsm8k_split("dev", n=n, seed=seed)
src/pilots/idea_d/tasks.py:317:        ds = load_dataset("openai/gsm8k", "main", split="test", download_mode="reuse_dataset_if_exists")
src/pilots/idea_d/tasks.py:319:        ds = load_dataset("openai/gsm8k", "main", split="test")
src/pilots/idea_d/tasks.py:326:        gold = extract_gsm8k_number(row["answer"]) or ""
src/pilots/idea_d/tasks.py:333:                task_id=f"gsm8k_{int(idx):04d}",
src/pilots/idea_d/tasks.py:334:                task_type="gsm8k",
src/pilots/idea_d/tasks.py:411:    if task.task_type == "gsm8k":
src/pilots/idea_d/tasks.py:412:        pred = extract_gsm8k_number(text)
src/pilots/idea_d/tasks.py:442:        if d == "gsm8k":
src/pilots/idea_d/tasks.py:443:            return load_gsm8k_subset(n=n_tasks, seed=seed)
src/pilots/idea_d/tasks.py:474:        if d == "gsm8k":
src/pilots/idea_d/tasks.py:475:            frozen = _load_frozen_gsm8k_split("confirmatory", n=n_tasks, seed=seed)
src/pilots/idea_d/tasks.py:482:                ds = load_dataset("openai/gsm8k", "main", split="test", download_mode="reuse_dataset_if_exists")
src/pilots/idea_d/tasks.py:484:                ds = load_dataset("openai/gsm8k", "main", split="test")
src/pilots/idea_d/tasks.py:494:                gold = extract_gsm8k_number(row["answer"]) or ""
src/pilots/idea_d/tasks.py:499:                out.append(TaskInstance(f"gsm8k_{int(idx):04d}", "gsm8k", prompt, {"gold": gold}))
src/pilots/idea_d/tasks.py:512:    if task.task_type == "gsm8k":
src/pilots/idea_d/tasks.py:513:        return verify_gsm8k(task.answer_meta["gold"], text)
src/pilots/idea_d/eval_mo_evoteam.py:1152:    ap.add_argument("--domains", default="sudoku_hard,countdown3,gsm8k")
src/pilots/idea_d/mask_cross.py:392:            mode = "lcs" if task.task_type == "gsm8k" else "positional"
src/pilots/idea_d/eval_mo_evoteam_v3.py:382:        for ek in ("remdm_k4", "eb_sampler_k4", "ose_t10", "ose_t20", "ose_t50"):
src/pilots/idea_d/eval_mo_evoteam_v3.py:771:        for ek in ("remdm_k4", "eb_sampler_k4"):
src/pilots/idea_d/eval_mo_evoteam_v3.py:1020:    ap.add_argument("--domains", default="sudoku_hard,countdown3,gsm8k")
src/pilots/idea_d/data/gsm8k_splits.json:4:      "task_id": "gsm8k_0003",
src/pilots/idea_d/data/gsm8k_splits.json:5:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:12:      "task_id": "gsm8k_0007",
src/pilots/idea_d/data/gsm8k_splits.json:13:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:20:      "task_id": "gsm8k_0010",
src/pilots/idea_d/data/gsm8k_splits.json:21:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:28:      "task_id": "gsm8k_0021",
src/pilots/idea_d/data/gsm8k_splits.json:29:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:36:      "task_id": "gsm8k_0028",
src/pilots/idea_d/data/gsm8k_splits.json:37:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:44:      "task_id": "gsm8k_0037",
src/pilots/idea_d/data/gsm8k_splits.json:45:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:52:      "task_id": "gsm8k_0043",
src/pilots/idea_d/data/gsm8k_splits.json:53:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:60:      "task_id": "gsm8k_0052",
src/pilots/idea_d/data/gsm8k_splits.json:61:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:68:      "task_id": "gsm8k_0096",
src/pilots/idea_d/data/gsm8k_splits.json:69:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:76:      "task_id": "gsm8k_0105",
src/pilots/idea_d/data/gsm8k_splits.json:77:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:84:      "task_id": "gsm8k_0116",
src/pilots/idea_d/data/gsm8k_splits.json:85:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:92:      "task_id": "gsm8k_0163",
src/pilots/idea_d/data/gsm8k_splits.json:93:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:100:      "task_id": "gsm8k_0223",
src/pilots/idea_d/data/gsm8k_splits.json:101:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:108:      "task_id": "gsm8k_0228",
src/pilots/idea_d/data/gsm8k_splits.json:109:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:116:      "task_id": "gsm8k_0339",
src/pilots/idea_d/data/gsm8k_splits.json:117:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:124:      "task_id": "gsm8k_0343",
src/pilots/idea_d/data/gsm8k_splits.json:125:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:132:      "task_id": "gsm8k_0357",
src/pilots/idea_d/data/gsm8k_splits.json:133:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:140:      "task_id": "gsm8k_0391",
src/pilots/idea_d/data/gsm8k_splits.json:141:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:148:      "task_id": "gsm8k_0392",
src/pilots/idea_d/data/gsm8k_splits.json:149:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:156:      "task_id": "gsm8k_0510",
src/pilots/idea_d/data/gsm8k_splits.json:157:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:164:      "task_id": "gsm8k_0528",
src/pilots/idea_d/data/gsm8k_splits.json:165:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:172:      "task_id": "gsm8k_0553",
src/pilots/idea_d/data/gsm8k_splits.json:173:      "task_type": "gsm8k",
src/pilots/idea_d/data/gsm8k_splits.json:180:      "task_id": "gsm8k_0629",
\caption{(a) Untouched confirmatory FP16 set ($M{=}48$, $N{=}150$/model; exact McNemar $p_{\mathrm{raw}}$ / $p_{\mathrm{Holm}}$, $m{=}8$ family). (b) FP16 vs.\ 4-bit NF4 audit ($M{=}24$, $N{=}150$ shared tasks/model).}
\label{tab:conf_and_prec}
\scriptsize
\setlength{\tabcolsep}{1.9pt}
\begin{tabular}{@{}l c c | c c@{}}
\toprule
\multicolumn{5}{c}{\textbf{(a) Untouched Confirmatory Set: Score ($p_{\mathrm{raw}}$ / $p_{\mathrm{Holm}}$ vs.\ \MO{})}} \\
\textbf{Method} & \textbf{LLaDA P@4} & \textbf{LLaDA V@4} & \textbf{Dream P@4} & \textbf{Dream V@4} \\
\midrule
\texttt{ose\_k4} ($\tau{=}.35$) & .693 (.036/.246) & .553 (.009/.072) & .633 (.047/.235) & .460 (.019/.153) \\
\texttt{ose\_tuned\_k4} & .727 (.144/.717) & .647 (.839/1.0) & .633 (.019/.134) & .547 (1.0/1.0) \\
\texttt{remdm\_k4} & .753 (.664/1.0) & .647 (.832/1.0) & .673 (.210/.630) & .547 (1.0/1.0) \\
\texttt{eb\_sampler\_k4} & .767 (1.0/1.0) & .640 (.678/1.0) & .667 (.152/.606) & \textbf{.580} (.383/1.0) \\
\texttt{topk\_indiv} & .687 (\textbf{.0002/.002}) & .633 (.344/1.0) & .653 (.021/.134) & \textbf{.580} (.332/1.0) \\
\texttt{antithetic} & .713 (.035/.246) & .613 (.119/.829) & .613 (\textbf{.005/.042}) & .487 (.064/.445) \\
\texttt{greedy\_submod} & \textbf{.773} (1.0/1.0) & \textbf{.680} (.508/1.0) & .707 (.832/1.0) & .560 (.824/1.0) \\
\texttt{dpp} & \textbf{.773} (1.0/1.0) & \textbf{.680} (.508/1.0) & .713 (1.0/1.0) & .540 (1.0/1.0) \\
\textbf{\MO{}} & \textbf{.773} (---) & .660 (---) & \textbf{.720} (---) & .547 (---) \\
\midrule
\multicolumn{5}{c}{\textbf{(b) FP16 vs.\ 4-Bit NF4 Audit ($M{=}24$, $N{=}150$ Shared Tasks)}} \\
\textbf{Model} & \textbf{NF4 / FP16} & \textbf{Inv.\ NF4/FP16} & \textbf{Spearman $\rho$ ($p$)} & \textbf{Exact Agree} \\
\midrule

exec
/bin/bash -lc "sed -n '30,46p;109,136p' src/pilots/idea_d/extract_bank.py; sed -n '486,577p;599,687p' src/pilots/idea_d/dllm_backend.py; rg -n 'dream|shift|logits =' src/pilots/idea_d/dllm_backend.py; rg -n 'dpp|greedy_submod|random_pareto|seed_0' src/pilots/idea_d/eval_mo_evoteam_v3.py" in /home/tuantb/gecco2027
 succeeded in 0ms:
    if "dream" in low:
        return "dream"
    return re.sub(r"[^a-z0-9]+", "_", low).strip("_") or "model"


def _default_len_steps(domain: str) -> tuple[int, int]:
    if domain == "gsm8k":
        return 128, 32
    return 64, 20


def _policy_cache_key(
    backend: Any,
    domain: str,
    task_id: str,
    gen_len: int,
    gen_steps: int,
        ]
    specs["remdm_k4"] = [
        {
            "kind": "remdm",
            "param_tag": "rm15_t10",
            "remask_frac": 0.15,
            "order_temp": 0.10,
            "seed": 9500 + d,
        }
        for d in range(n_extra_draws)
    ]
    specs["eb_sampler_k4"] = [
        {
            "kind": "eb_sampler",
            "param_tag": "g15_t10",
            "gamma": 1.5,
            "order_temp": 0.10,
            "seed": 9600 + d,
        }
        for d in range(n_extra_draws)
    ]
    return specs


def _bank_output_name(m_tag: str, domain: str, bank_mode: str, split_tag: str, load_in_8bit: bool) -> str:
    if load_in_8bit:
        return f"bank_{m_tag}_{domain}_int8.json"
    if split_tag == "confirmatory":
    def _remdm_loop_batch(
        self,
        prompt_ids: list[int],
        gen_len: int,
        steps: int,
        seeds: Sequence[int],
        remask_frac: float = 0.15,
        order_temp: float = 0.10,
    ) -> list[dict[str, Any]]:
        """ReMDM-style backward remasking at exact nfe == steps per trajectory."""
        torch = self._torch
        bsz = len(seeds)
        if bsz == 0:
            return []
        p_len = len(prompt_ids)
        s_eff = max(1, min(int(steps), gen_len))
        rngs = [np.random.default_rng(int(sd)) for sd in seeds]
        seqs = torch.tensor(
            [prompt_ids + [self.mask_token_id] * gen_len for _ in range(bsz)],
            dtype=torch.long, device=self.device,
        )
        mask_bool = torch.ones((bsz, gen_len), dtype=torch.bool, device=self.device)
        conf_arr = np.zeros((bsz, gen_len), dtype=np.float32)
        has_nan = [False] * bsz
        nfe = 0

        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    if 1 <= s <= s_eff - 2 and remask_frac > 0.0:
                        for b in range(bsz):
                            unm_idx = np.flatnonzero(~mask_bool[b].cpu().numpy())
                            if unm_idx.size == 0:
                                continue
                            max_rm = max(0, (s_eff - s) - int(mask_bool[b].sum().item()))
                            n_rm = min(max(1, int(round(remask_frac * unm_idx.size))), max_rm, int(unm_idx.size))
                            if n_rm <= 0:
                                continue
                            order_rm = np.argsort(conf_arr[b, unm_idx])[:n_rm]
                            for idx_rm in unm_idx[order_rm]:
                                seqs[b, p_len + int(idx_rm)] = self.mask_token_id
                                mask_bool[b, int(idx_rm)] = True
                                conf_arr[b, int(idx_rm)] = 0.0

                    logits = self._forward_logits(seqs)[:, p_len : p_len + gen_len]
                    if not bool(torch.isfinite(logits).all().item()):
                        for b in range(bsz):
                            if not bool(torch.isfinite(logits[b]).all().item()):
                                has_nan[b] = True
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    logits = logits.float().clone()
                    if 0 <= self.mask_token_id < logits.shape[-1]:
                        logits[:, :, self.mask_token_id] = -float("inf")
                    probs = torch.softmax(logits, dim=-1)
                    pred_conf, pred_ids = probs.max(dim=-1)
                    scores = pred_conf.clone()
                    if order_temp > 0.0:
                        g_rows = []
                        for rng in rngs:
                            u = np.clip(rng.random(gen_len), 1e-6, 1.0 - 1e-6)
                            g_rows.append(float(order_temp) * (-np.log(-np.log(u))))
                        scores = scores + torch.tensor(np.stack(g_rows, axis=0), dtype=scores.dtype, device=self.device)
                    scores = scores.masked_fill(~mask_bool, -1e9)
                    rem_steps = s_eff - s
                    for b in range(bsz):
                        rem = int(mask_bool[b].sum().item())
                        if rem <= 0:
                            continue
                        k_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
                        sel = torch.topk(scores[b], k=min(k_take, rem)).indices
                        for idx_t in sel:
                            idx = int(idx_t.item())
                            seqs[b, p_len + idx] = pred_ids[b, idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[b, idx].item())
                    nfe += 1

        lat_each = float(timer.elapsed_ms) / float(bsz)
        results: list[dict[str, Any]] = []
        for b in range(bsz):
            out_ids = [int(t) for t in seqs[b, p_len : p_len + gen_len].tolist()]
            results.append({
                "prompt_ids": list(prompt_ids),
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "per_token_conf": conf_arr[b].tolist(),
                "nfe": nfe,
                "latency_ms": lat_each,
                "has_nan": has_nan[b],
            })
        return results

    def _eb_sampler_loop_batch(
        self,
        prompt_ids: list[int],
        gen_len: int,
        steps: int,
        seeds: Sequence[int],
        gamma: float = 1.5,
        order_temp: float = 0.10,
    ) -> list[dict[str, Any]]:
        """EB-Sampler-style entropy-bounded parallel commit guaranteeing nfe <= steps."""
        torch = self._torch
        bsz = len(seeds)
        if bsz == 0:
            return []
        p_len = len(prompt_ids)
        s_eff = max(1, min(int(steps), gen_len))
        rngs = [np.random.default_rng(int(sd)) for sd in seeds]
        seqs = torch.tensor(
            [prompt_ids + [self.mask_token_id] * gen_len for _ in range(bsz)],
            dtype=torch.long, device=self.device,
        )
        mask_bool = torch.ones((bsz, gen_len), dtype=torch.bool, device=self.device)
        conf_arr = np.zeros((bsz, gen_len), dtype=np.float32)
        has_nan = [False] * bsz
        per_b_nfe = [0] * bsz

        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    if not bool(mask_bool.any().item()):
                        break
                    logits = self._forward_logits(seqs)[:, p_len : p_len + gen_len]
                    if not bool(torch.isfinite(logits).all().item()):
                        for b in range(bsz):
                            if not bool(torch.isfinite(logits[b]).all().item()):
                                has_nan[b] = True
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    logits = logits.float().clone()
                    if 0 <= self.mask_token_id < logits.shape[-1]:
                        logits[:, :, self.mask_token_id] = -float("inf")
                    probs = torch.softmax(logits, dim=-1)
                    pred_conf, pred_ids = probs.max(dim=-1)
                    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                    scores = pred_conf.clone()
                    if order_temp > 0.0:
                        g_rows = []
                        for rng in rngs:
                            u = np.clip(rng.random(gen_len), 1e-6, 1.0 - 1e-6)
                            g_rows.append(float(order_temp) * (-np.log(-np.log(u))))
                        scores = scores + torch.tensor(np.stack(g_rows, axis=0), dtype=scores.dtype, device=self.device)
                    scores = scores.masked_fill(~mask_bool, -1e9)
                    rem_steps = s_eff - s
                    for b in range(bsz):
                        rem = int(mask_bool[b].sum().item())
                        if rem <= 0:
                            continue
                        per_b_nfe[b] += 1
                        min_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
                        sorted_idx = torch.argsort(scores[b], descending=True)[:rem]
                        ent_vals = ent[b, sorted_idx].cpu().numpy()
                        cum = 0.0
                        k_eb = 0
                        for ev in ent_vals:
                            if k_eb >= min_take and cum + float(ev) > float(gamma):
                                break
                            cum += float(ev)
                            k_eb += 1
                        k_take = min(rem, max(min_take, k_eb))
                        for idx_t in sorted_idx[:k_take]:
                            idx = int(idx_t.item())
                            seqs[b, p_len + idx] = pred_ids[b, idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[b, idx].item())

        lat_each = float(timer.elapsed_ms) / float(bsz)
        results: list[dict[str, Any]] = []
        for b in range(bsz):
            out_ids = [int(t) for t in seqs[b, p_len : p_len + gen_len].tolist()]
            results.append({
                "prompt_ids": list(prompt_ids),
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "per_token_conf": conf_arr[b].tolist(),
                "nfe": per_b_nfe[b],
                "latency_ms": lat_each,
                "has_nan": has_nan[b],
            })
        return results

80:        self.is_dream = "dream" in self.model_type or "dream" in model_id.lower()
84:            or (151666 if self.is_dream else 126336)
122:        logits = out.logits
123:        if self.is_dream:
124:            logits = self._torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
211:                    logits = self._forward_logits(seq)[0, p_len : p_len + gen_len]
214:                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
215:                    logits = logits.float().clone()
318:                        logits = logits_batch[local_pos]
321:                            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
322:                        logits = logits.float().clone()
530:                    logits = self._forward_logits(seqs)[:, p_len : p_len + gen_len]
535:                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
536:                    logits = logits.float().clone()
630:                    logits = self._forward_logits(seqs)[:, p_len : p_len + gen_len]
635:                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
636:                    logits = logits.float().clone()
723:        self.is_dream = False
24:    dpp_k_team,
31:    run_random_pareto_search,
357:    _rec(f"greedy_submod_k{k}", greedy_diversity_team(tr_c, k))
358:    _rec(f"dpp_k{k}", dpp_k_team(tr_c, k))
456:    rp = run_random_pareto_search(tr_c, tr_aid, k=k, n_evals=max(300, int(np.mean(mo_evals))), seed=fi * 100, train_conf_mat=tr_cf, record_trace=True)
457:    _rec(f"random_pareto_k{k}_knee", tuple(rp["knee_team"]))
460:    fold_hv3[f"random_pareto_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in rp_3])
461:    fold_hvf[f"random_pareto_k{k}_knee"] = _hv2([(x["pass_at_k"], x["vote_at_k"]) for x in rp_f])
462:    fold_pf_sz[f"random_pareto_k{k}_knee"] = float(len(rp["pareto_teams"]))
655:            "random_pareto": round(float(np.mean([r["rp_evals"] for r in rows])), 1),
686:    rp = run_random_pareto_search(tr_c, tr_aid, k=k, n_evals=max(300, mo["n_evals"]), seed=sp * 100, train_conf_mat=tr_cf)
694:    dpp_m = vectorized_team_metrics(dpp_k_team(tr_c, k), te_c, te_aid, te_cf)
700:        "hv3": {"mo": mo_hv3, "rp": rp_hv3, "sw": sw_hv3, "dpp": dpp_m["pass_at_k"] * dpp_m["vote_at_k"], "gdiv": gdiv_m["pass_at_k"] * gdiv_m["vote_at_k"], "ose": ose_m["pass_at_k"] * ose_m["vote_at_k"]},
701:        "vote": {"mo": mk["vote_at_k"], "dpp": dpp_m["vote_at_k"], "gdiv": gdiv_m["vote_at_k"], "ose": ose_m["vote_at_k"]},
702:        "pass": {"mo": mk["pass_at_k"], "dpp": dpp_m["pass_at_k"], "gdiv": gdiv_m["pass_at_k"], "ose": ose_m["pass_at_k"]},
716:        "hv3_mo_vs": {t: nadeau_bengio_ttest([r["hv3"]["mo"] for r in rows], [r["hv3"][t] for r in rows], n_tr, n_te) for t in ("rp", "sw", "dpp", "gdiv", "ose")},
717:        "pass_mo_vs": {t: nadeau_bengio_ttest([r["pass"]["mo"] for r in rows], [r["pass"][t] for r in rows], n_tr, n_te) for t in ("dpp", "gdiv", "ose")},
718:        "vote_mo_vs": {t: nadeau_bengio_ttest([r["vote"]["mo"] for r in rows], [r["vote"][t] for r in rows], n_tr, n_te) for t in ("dpp", "gdiv", "ose")},
738:        "dpp": dpp_k_team(sc, k),
739:        "greedy_submod": greedy_diversity_team(sc, k),

exec
/bin/bash -lc "rg -n 'gen-len|steps|length|extra-baselines' scripts/run_b200_gecco_mps.sh src/pilots/idea_d/extract_bank.py; sed -n '731,792p' src/pilots/idea_d/eval_mo_evoteam_v3.py; rg -n 'def dpp_k_team|def greedy_diversity_team' src/pilots/idea_d -A28; ls output" in /home/tuantb/gecco2027
 succeeded in 21ms:
src/pilots/idea_d/extract_bank.py:35:def _default_len_steps(domain: str) -> tuple[int, int]:
src/pilots/idea_d/extract_bank.py:46:    gen_steps: int,
src/pilots/idea_d/extract_bank.py:60:        "gen_steps": int(gen_steps),
src/pilots/idea_d/extract_bank.py:73:    gen_steps: int,
src/pilots/idea_d/extract_bank.py:86:        "gen_steps": int(gen_steps),
src/pilots/idea_d/extract_bank.py:156:    ap.add_argument("--extra-baselines", action="store_true", help="Also extract ose_t10/t20/t50, remdm_k4, eb_sampler_k4")
src/pilots/idea_d/extract_bank.py:158:    ap.add_argument("--gen-len", type=int, default=0)
src/pilots/idea_d/extract_bank.py:159:    ap.add_argument("--gen-steps", type=int, default=0)
src/pilots/idea_d/extract_bank.py:173:    def_len, def_steps = _default_len_steps(args.domain)
src/pilots/idea_d/extract_bank.py:175:    gen_steps = args.gen_steps if args.gen_steps > 0 else def_steps
src/pilots/idea_d/extract_bank.py:203:                task.prompt, gen_len=gen_len, steps=gen_steps,
src/pilots/idea_d/extract_bank.py:238:            "gen_steps": gen_steps,
src/pilots/idea_d/extract_bank.py:307:                    backend, args.domain, task.task_id, gen_len, gen_steps,
src/pilots/idea_d/extract_bank.py:320:                    steps=gen_steps,
src/pilots/idea_d/extract_bank.py:356:                        backend, args.domain, task.task_id, gen_len, gen_steps,
src/pilots/idea_d/extract_bank.py:368:                            task.prompt, gen_len=gen_len, steps=gen_steps,
src/pilots/idea_d/extract_bank.py:377:                            task.prompt, gen_len=gen_len, steps=gen_steps,
src/pilots/idea_d/extract_bank.py:385:                            task.prompt, gen_len=gen_len, steps=gen_steps,
src/pilots/idea_d/extract_bank.py:406:                    est["nfe_list"].append(int(r.get("nfe", gen_steps)))
src/pilots/idea_d/extract_bank.py:435:            "mean_nfe": round(float(np.mean(est["nfe_list"])) if est["nfe_list"] else float(gen_steps), 3),
src/pilots/idea_d/extract_bank.py:436:            "max_nfe": int(max(est["nfe_list"])) if est["nfe_list"] else int(gen_steps),
src/pilots/idea_d/extract_bank.py:448:        "gen_steps": gen_steps,
scripts/run_b200_gecco_mps.sh:187:        --gen-len 64 --gen-steps 20 --ose-temp 0.35 --batch-size 2 \
scripts/run_b200_gecco_mps.sh:235:r1 = b.generate_batch_same_prompt(task.prompt, gen_len=64, steps=20, order_temps=[0.0]*n, seeds=[2000+i for i in range(n)], order_biases=[None]*n, score_modes=["confidence"]*n, batch_size=1)
scripts/run_b200_gecco_mps.sh:238:rb = b.generate_batch_same_prompt(task.prompt, gen_len=64, steps=20, order_temps=[0.0]*n, seeds=[2000+i for i in range(n)], order_biases=[None]*n, score_modes=["confidence"]*n, batch_size=bs)
scripts/run_b200_gecco_mps.sh:322:        --extra-baselines --extra-draws 4 \
scripts/run_b200_gecco_mps.sh:323:        --gen-len "${gl}" --gen-steps "${gs}" \
    mo = run_mo_evoteam_nsga2(sc, sa, pols, k=k, pop_size=48, generations=60, use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode="sqd", use_memetic=False, knee_3d=True, penalize_invalid=False, train_conf_mat=scf, train_ans_id_mat=said, seed=seed)
    aw_cv = select_alpha_wrong_inner_cv(sc, sa, said, pols, k=k, candidates=(0.0, 0.15, 0.35), n_inner_folds=3, pop_size=32, generations=35, seed=seed, train_conf_mat=scf, penalize_invalid=False)
    mo_u = run_mo_evoteam_nsga2(sc, sa, pols, k=k, pop_size=48, generations=60, use_f3=True, use_soft_pass=True, use_smooth_vote=True, f3_mode=("asqd" if aw_cv > 0 else "sqd"), alpha_wrong=aw_cv, use_memetic=False, knee_3d=True, penalize_invalid=False, train_conf_mat=scf, train_ans_id_mat=said, seed=seed)

    teams = {
        "mo_evoteam_knee": tuple(mo["knee_team"]),
        "mo_unified_cv": tuple(mo_u["knee_team"]),
        "dpp": dpp_k_team(sc, k),
        "greedy_submod": greedy_diversity_team(sc, k),
        "topk_indiv": best_k_indiv_team(sc, k),
        "antithetic": antithetic_factorial_team(pols, k),
    }
    pvecs, vvecs, out_m = {}, {}, {}
    for nm, tm in teams.items():
        pv, vv = _task_vectors(tm, tc, taid, tcf)
        zv = vectorized_team_metrics(tm, tc, taid, tcf_z_src)["vote_at_k"]
        pvecs[nm] = pv; vvecs[nm] = vv
        out_m[nm] = {
            "pass": round(float(pv.mean()), 4),
            "vote": round(float(vv.mean()), 4),
            "zvote_nontrans": round(float(zv), 4),
            "wilson_pass_95": [round(float(x), 4) for x in wilson_ci(int(pv.sum()), n_tgt)[1:]],
            "wilson_vote_95": [round(float(x), 4) for x in wilson_ci(int(vv.sum()), n_tgt)[1:]],
            "team": list(tm),
        }

    # OSE default (0.35), OSE-Tuned, ReMDM, EB-Sampler on target
    tm_o4 = random_k_team(tgt["ose_corr_mat"].shape[1], min(k, tgt["ose_corr_mat"].shape[1]), seed=seed)
    pvo, vvo = _task_vectors(tm_o4, tgt["ose_corr_mat"], tgt["ose_ans_id_mat"], tgt["ose_conf_mat"])
    pvecs["ose_k4"] = pvo; vvecs["ose_k4"] = vvo
    out_m["ose_k4"] = {
        "pass": round(float(pvo.mean()), 4), "vote": round(float(vvo.mean()), 4),
        "wilson_pass_95": [round(float(x), 4) for x in wilson_ci(int(pvo.sum()), n_tgt)[1:]],
        "wilson_vote_95": [round(float(x), 4) for x in wilson_ci(int(vvo.sum()), n_tgt)[1:]],
    }
    if src.get("extra_baselines") and tgt.get("extra_baselines"):
        best_ok = _pick_ose_tuned_key(src, list(range(sc.shape[0])), k=k)
        pvot, vvot, _ = _eval_extra_key(tgt, best_ok, list(range(n_tgt)), k=k, seed=seed)
        pvecs["ose_tuned_k4"] = pvot; vvecs["ose_tuned_k4"] = vvot
        out_m["ose_tuned_k4"] = {"source_best_key": best_ok, "pass": round(float(pvot.mean()), 4), "vote": round(float(vvot.mean()), 4)}
        for ek in ("remdm_k4", "eb_sampler_k4"):
            if ek in tgt["extra_baselines"]:
                pve, vve, _ = _eval_extra_key(tgt, ek, list(range(n_tgt)), k=k, seed=seed)
                pvecs[ek] = pve; vvecs[ek] = vve
                out_m[ek] = {"pass": round(float(pve.mean()), 4), "vote": round(float(vve.mean()), 4)}

    mcnemar = {
        nm: {"pass": _mcnemar_exact(pvecs["mo_evoteam_knee"], pvecs[nm]), "vote": _mcnemar_exact(vvecs["mo_evoteam_knee"], vvecs[nm])}
        for nm in pvecs if nm != "mo_evoteam_knee"
    }
    rho, pval = spearmanr(sc.mean(axis=0), tc.mean(axis=0))
    return {
        "n_target_tasks": n_tgt,
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(pval), 5),
        "inner_cv_alpha_wrong": round(float(aw_cv), 3),
        "methods": out_m,
        "mcnemar_knee_vs": mcnemar,
    }


def _slice_bank_policies(bank: dict[str, Any], m_keep: int) -> dict[str, Any]:
src/pilots/idea_d/evo_team.py:107:def greedy_diversity_team(correct_mat: np.ndarray, k: int) -> tuple[int, ...]:
src/pilots/idea_d/evo_team.py-108-    """Submodular greedy set-cover selection maximizing Pass@k on training matrix."""
src/pilots/idea_d/evo_team.py-109-    n_tasks, m = correct_mat.shape
src/pilots/idea_d/evo_team.py-110-    covered = np.zeros(n_tasks, dtype=bool)
src/pilots/idea_d/evo_team.py-111-    chosen: list[int] = []
src/pilots/idea_d/evo_team.py-112-    for _ in range(min(k, m)):
src/pilots/idea_d/evo_team.py-113-        best_j = -1
src/pilots/idea_d/evo_team.py-114-        best_gain = -1
src/pilots/idea_d/evo_team.py-115-        for j in range(m):
src/pilots/idea_d/evo_team.py-116-            if j in chosen:
src/pilots/idea_d/evo_team.py-117-                continue
src/pilots/idea_d/evo_team.py-118-            gain = int(np.sum((~covered) & (correct_mat[:, j] > 0)))
src/pilots/idea_d/evo_team.py-119-            if gain > best_gain:
src/pilots/idea_d/evo_team.py-120-                best_gain = gain
src/pilots/idea_d/evo_team.py-121-                best_j = j
src/pilots/idea_d/evo_team.py-122-        if best_j < 0:
src/pilots/idea_d/evo_team.py-123-            break
src/pilots/idea_d/evo_team.py-124-        chosen.append(best_j)
src/pilots/idea_d/evo_team.py-125-        covered |= correct_mat[:, best_j] > 0
src/pilots/idea_d/evo_team.py-126-    return tuple(sorted(chosen))
src/pilots/idea_d/evo_team.py-127-
src/pilots/idea_d/evo_team.py-128-
src/pilots/idea_d/evo_team.py-129-def _pairwise_disagreement(team: tuple[int, ...], correct_mat: np.ndarray) -> float:
src/pilots/idea_d/evo_team.py-130-    """Mean pairwise behavioral disagreement across team members."""
src/pilots/idea_d/evo_team.py-131-    if len(team) < 2:
src/pilots/idea_d/evo_team.py-132-        return 0.0
src/pilots/idea_d/evo_team.py-133-    total = 0.0
src/pilots/idea_d/evo_team.py-134-    pairs = 0
src/pilots/idea_d/evo_team.py-135-    for idx_a in range(len(team)):
--
src/pilots/idea_d/evo_team.py:414:def dpp_k_team(train_corr_mat: np.ndarray, k: int, eps: float = 1e-4) -> tuple[int, ...]:
src/pilots/idea_d/evo_team.py-415-    """Greedy MAP k-DPP selection over binary correctness matrix columns."""
src/pilots/idea_d/evo_team.py-416-    arr = np.asarray(train_corr_mat, dtype=np.float64)
src/pilots/idea_d/evo_team.py-417-    m = arr.shape[1]
src/pilots/idea_d/evo_team.py-418-    k_eff = min(k, m)
src/pilots/idea_d/evo_team.py-419-    q = 0.05 + arr.mean(axis=0)
src/pilots/idea_d/evo_team.py-420-    norms = np.linalg.norm(arr, axis=0)
src/pilots/idea_d/evo_team.py-421-    sim_mat = np.eye(m, dtype=np.float64)
src/pilots/idea_d/evo_team.py-422-    for a in range(m):
src/pilots/idea_d/evo_team.py-423-        for b in range(a + 1, m):
src/pilots/idea_d/evo_team.py-424-            denom = norms[a] * norms[b]
src/pilots/idea_d/evo_team.py-425-            val = float(np.dot(arr[:, a], arr[:, b]) / denom) if denom > 0.0 else 0.0
src/pilots/idea_d/evo_team.py-426-            sim_mat[a, b] = val
src/pilots/idea_d/evo_team.py-427-            sim_mat[b, a] = val
src/pilots/idea_d/evo_team.py-428-    L = (q[:, None] * q[None, :]) * sim_mat + eps * np.eye(m, dtype=np.float64)
src/pilots/idea_d/evo_team.py-429-    chosen: list[int] = []
src/pilots/idea_d/evo_team.py-430-    for _ in range(k_eff):
src/pilots/idea_d/evo_team.py-431-        best_j, best_ld = -1, -1e18
src/pilots/idea_d/evo_team.py-432-        for j in range(m):
src/pilots/idea_d/evo_team.py-433-            if j in chosen:
src/pilots/idea_d/evo_team.py-434-                continue
src/pilots/idea_d/evo_team.py-435-            cand = chosen + [j]
src/pilots/idea_d/evo_team.py-436-            sign, ld = np.linalg.slogdet(L[np.ix_(cand, cand)])
src/pilots/idea_d/evo_team.py-437-            sc = float(ld) if sign > 0 else -1e17
src/pilots/idea_d/evo_team.py-438-            if sc > best_ld:
src/pilots/idea_d/evo_team.py-439-                best_ld = sc
src/pilots/idea_d/evo_team.py-440-                best_j = j
src/pilots/idea_d/evo_team.py-441-        if best_j < 0:
src/pilots/idea_d/evo_team.py-442-            break
PAPER_TABLES_V3_SUMMARY.md
b200_fp16_results.tar.gz
cache
paper_d2
pilots

web search: 
web search: masked diffusion language model test time scaling interacting trajectories coupling parallel sampling unmasking multi trajectory consensus resampling particle 2026 dLLM ...
web search: 
web search: diffusion language model interacting trajectories parallel sampling test time scaling multi trajectory consensus resampling dLLM 2026 ...
web search: 
web search: 'rank' in https://arxiv.org/html/2612.30508v1
exec
/bin/bash -lc "sed -n '315,377p' src/pilots/idea_d/dllm_backend.py; sed -n '181,221p;357,391p' src/pilots/idea_d/extract_bank.py; rg -n 'ose|remdm|ebsampler' paper/references.bib -A7; rg -n 'gl=|gs=|LEN|STEPS' scripts/run_b200_gecco_mps.sh; ls output/paper_d2" in /home/tuantb/gecco2027
 succeeded in 1ms:
                        logits_batch = self._forward_logits(seq.index_select(0, sub_idx))[:, p_len : p_len + gen_len, :]

                    for local_pos, b in enumerate(active):
                        logits = logits_batch[local_pos]
                        if not bool(torch.isfinite(logits).all().item()):
                            has_nan_arr[b] = True
                            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                        logits = logits.float().clone()
                        if 0 <= self.mask_token_id < logits.shape[-1]:
                            logits[:, self.mask_token_id] = -float("inf")
                        probs = torch.softmax(logits, dim=-1)
                        score, pred_conf, pred_ids = self._compute_token_scores(probs, score_mode=modes[b])
                        score = score.clone()
                        if bias_tensors[b] is not None:
                            score = score + bias_tensors[b]
                        ot = float(order_temps[b])
                        if ot > 0.0:
                            u = np.clip(rngs[b].random(gen_len), 1e-6, 1.0 - 1e-6)
                            gumbel = -np.log(-np.log(u))
                            score = score + torch.tensor(ot * gumbel, dtype=score.dtype, device=self.device)

                        score = score.masked_fill(~mask_bool[b], -1e9)
                        k_take = min(schedules[b][step_idx], int(mask_bool[b].sum().item()))
                        if k_take <= 0:
                            continue
                        sel = torch.topk(score, k=k_take).indices
                        for idx_t in sel:
                            idx = int(idx_t.item())
                            seq[b, p_len + idx] = pred_ids[idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[idx].item())
                        nfe_arr[b] += 1

        per_row_ms = float(timer.elapsed_ms) / max(1, bsz)
        results: list[dict[str, Any]] = []
        for b in range(bsz):
            out_ids = [int(t) for t in seq[b, p_len : p_len + gen_len].tolist()]
            results.append({
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "per_token_conf": conf_arr[b].tolist(),
                "nfe": nfe_arr[b],
                "latency_ms": per_row_ms,
                "has_nan": has_nan_arr[b],
            })
        return results

    def generate_with_order(
        self,
        prompt: str,
        gen_len: int = 48,
        steps: int = 24,
        order_temp: float = 0.0,
        seed: int = 0,
        order_bias: Sequence[float] | None = None,
        score_mode: str = "confidence",
    ) -> dict[str, Any]:
        p_ids = self.encode_prompt(prompt)
        canvas = [self.mask_token_id] * int(gen_len)
        m = np.ones(int(gen_len), dtype=bool)
        res = self._unmask_loop(
            p_ids, canvas, m, steps=steps, order_temp=order_temp, seed=seed,
            order_bias=order_bias, score_mode=score_mode,
    if args.load_in_8bit:
        default_cache = str(out_dir.parent / f"cache_paper_d2_{m_tag}_{args.domain}_int8.sqlite")
    elif args.split_tag == "confirmatory":
        default_cache = str(out_dir.parent / f"cache_paper_d2_{m_tag}_{args.domain}_conf.sqlite")
    cache_path = args.cache_path or default_cache

    backend: Any = MockDiffusionBackend(seed=args.seed) if args.mock else MaskedDiffusionBackend(
        model_id=args.model, dtype=args.dtype, load_in_4bit=args.load_in_4bit, load_in_8bit=args.load_in_8bit,
    )
    dtype_label = getattr(backend, "dtype_label", dtype_name(args.dtype))

    if args.r2_cal_only:
        tasks = load_domain_tasks(args.domain, n_tasks=4, split_tag=args.split_tag, seed=args.seed)
        nan_count = 0
        def_ok = 0
        def_ext = 0
        pert_ok = 0
        pert_ext = 0
        previews: list[dict[str, Any]] = []
        latencies: list[float] = []
        for idx, task in enumerate(tasks):
            pair = backend.generate_batch_same_prompt(
                task.prompt, gen_len=gen_len, steps=gen_steps,
                order_temps=[0.0, float(args.ose_temp)],
                seeds=[2000, 9000 + idx],
                order_biases=[None, None],
                score_modes=["confidence", "confidence"],
                batch_size=min(2, max(1, args.batch_size)),
            )
            for r in pair:
                nan_count += int(bool(r.get("has_nan")))
                latencies.append(float(r.get("latency_ms", 0.0)))
            a0 = extract_canonical_answer(task, pair[0]["text"])
            a1 = extract_canonical_answer(task, pair[1]["text"])
            ok0 = bool(verify_task_output(task, pair[0]["text"]))
            ok1 = bool(verify_task_output(task, pair[1]["text"]))
            def_ok += int(ok0)
            def_ext += int(a0 != "__INVALID__")
            pert_ok += int(ok1)
            pert_ext += int(a1 != "__INVALID__")
            previews.append({
                        esp["kind"], esp["param_tag"], esp["seed"],
                    )
                    for esp in especs
                ]
                erecs: list[dict[str, Any] | None] = [cache.get(k) for k in ekeys]
                emiss = [j for j, val in enumerate(erecs) if val is None]
                cache_hits_total += (len(especs) - len(emiss))
                if emiss:
                    kind = especs[0]["kind"]
                    if kind == "ose":
                        eouts = backend.generate_batch_same_prompt(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            order_temps=[especs[j]["order_temp"] for j in emiss],
                            seeds=[especs[j]["seed"] for j in emiss],
                            order_biases=[None] * len(emiss),
                            score_modes=["confidence"] * len(emiss),
                            batch_size=args.batch_size,
                        )
                    elif kind == "remdm":
                        eouts = backend.generate_remdm_batch(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            seeds=[especs[j]["seed"] for j in emiss],
                            remask_frac=float(especs[0]["remask_frac"]),
                            order_temp=float(especs[0]["order_temp"]),
                            batch_size=args.batch_size,
                        )
                    elif kind == "eb_sampler":
                        eouts = backend.generate_eb_sampler_batch(
                            task.prompt, gen_len=gen_len, steps=gen_steps,
                            seeds=[especs[j]["seed"] for j in emiss],
                            gamma=float(especs[0]["gamma"]),
                            order_temp=float(especs[0]["order_temp"]),
                            batch_size=args.batch_size,
                        )
                    else:
94:  author    = {Peng, Fred Zhangzhi and Bezemek, Zachary and Patel, Sawan and Rector-Brooks, Jarrid and Yao, Sherwood and Bose, Avishek Joey and Tong, Alexander and Chatterjee, Pranam},
95-  year      = {2025},
96-  eprint    = {2502.03540},
97-  archivePrefix = {arXiv},
98-  primaryClass = {cs.LG}
99-}
100-
101:@inproceedings{wang2025remdm,
102-  title     = {Remasking Discrete Diffusion Models with Inference-Time Scaling},
103-  author    = {Wang, Guanghan and Schiff, Yair and Sahoo, Subham Sekhar and Kuleshov, Volodymyr},
104-  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
105-  year      = {2025},
106-  eprint    = {2503.00307},
107-  archivePrefix = {arXiv}
108-}
--
119:@inproceedings{benhamu2025ebsampler,
120-  title     = {Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking},
121-  author    = {Ben-Hamu, Heli and Gat, Itai and Severo, Daniel and Nolte, Niklas and Karrer, Brian},
122-  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
123-  year      = {2025},
124-  doi       = {10.52202/085713-1874},
125-  eprint    = {2505.24857},
126-  archivePrefix = {arXiv}
--
191:  author    = {Brown, Bradley and Juravsky, Jordan and Ehrlich, Ryan and Clark, Ronald and Le, Quoc V. and R{\'e}, Christopher and Mirhoseini, Azalia},
192-  year      = {2024},
193-  eprint    = {2407.21787},
194-  archivePrefix = {arXiv},
195-  primaryClass = {cs.LG}
196-}
197-
198-@inproceedings{snell2025testtime,
--
247:@inproceedings{hashemzadeh2027ose,
248-  title     = {Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models},
249-  author    = {Hashemzadeh, Maryam and Huang, Jerry and Chandar, Sarath and C{\^o}t{\'e}, Marc-Alexandre},
250-  booktitle = {International Conference on Learning Representations (ICLR)},
251-  year      = {2027},
252-  eprint    = {2612.30508},
253-  archivePrefix = {arXiv}
254-}
314:    local gl=64 gs=20
315:    if [[ "${dom}" == "gsm8k" ]]; then gl=128; gs=32; fi
PAPER_TABLES_SUMMARY.md
banks
banks_fp16
fig_previews
full_results.json
logs
logs_fp16
pdf_previews
r2_cal
v1_backup
v3_final
v3_fp16

codex
I found two baseline problems that change the recommendation. The code adds noise to raw confidence, while published OSE perturbs ranks. The ReMDM loop also appears unable to remask at either reported schedule. I’ll check both against the saved run settings and factor reruns into the budget.
exec
/bin/bash -lc "ls output/paper_d2/banks_fp16; sed -n '129,166p;586,598p' src/pilots/idea_d/dllm_backend.py; sed -n '268,308p' src/pilots/idea_d/extract_bank.py; head -c 1200 output/paper_d2/banks_fp16/bank_llada_gsm8k.json; rg -n '0.10|OSE|lambda' paper/main.tex | head -10" in /home/tuantb/gecco2027
 succeeded in 0ms:
bank_dream_countdown3_conf.json
bank_dream_countdown3_m48.json
bank_dream_gsm8k_conf.json
bank_dream_gsm8k_m48.json
bank_dream_sudoku_hard_conf.json
bank_dream_sudoku_hard_m48.json
bank_llada_countdown3_conf.json
bank_llada_countdown3_m48.json
bank_llada_gsm8k_conf.json
bank_llada_gsm8k_m48.json
bank_llada_sudoku_hard_conf.json
bank_llada_sudoku_hard_m48.json
            try:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text = prompt
        else:
            text = prompt
        return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=True)]

    def decode(self, token_ids: Sequence[int]) -> str:
        clean = [int(t) for t in token_ids if int(t) != self.mask_token_id]
        return self.tokenizer.decode(clean, skip_special_tokens=True)

    def _compute_token_scores(self, probs, score_mode: str = "confidence"):
        torch = self._torch
        pred_conf, pred_ids = probs.max(dim=-1)
        if score_mode == "confidence":
            score = pred_conf
        elif score_mode == "margin":
            if probs.shape[-1] >= 2:
                top2 = torch.topk(probs, k=2, dim=-1).values
                score = top2[..., 0] - top2[..., 1]
            else:
                score = pred_conf
        elif score_mode == "neg_entropy":
            log_denom = math.log(max(2, probs.shape[-1]))
            score = 1.0 + (probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1) / log_denom
        else:
            raise ValueError(f"Unknown score_mode: {score_mode!r}")
        return score, pred_conf, pred_ids

    def _prepare_bias_tensor(self, order_bias: Sequence[float] | None, gen_len: int):
        if order_bias is None:
            return None
        if len(order_bias) != gen_len:
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        prompt_ids = self.encode_prompt(prompt)
        sds = [int(s) for s in seeds]
        chunk = max(1, int(batch_size))
        out: list[dict[str, Any]] = []
        for start in range(0, len(sds), chunk):
            out.extend(self._remdm_loop_batch(
                prompt_ids, gen_len=gen_len, steps=steps,
                seeds=sds[start : start + chunk], remask_frac=remask_frac, order_temp=order_temp,
            ))
        return out

        {
            "policy_name": f"ose_iid_{d:02d}",
            "score_mode": "confidence",
            "order_temp": float(args.ose_temp),
            "order_bias": None,
            "policy_seed": int(9000 + d),
        }
        for d in range(n_ose)
    ]
    all_specs = policies + ose_specs
    n_total_cols = len(all_specs)

    corr_mat = np.zeros((len(tasks), n_pol), dtype=np.int32)
    ans_mat: list[list[str]] = []
    conf_mat = np.zeros((len(tasks), n_pol), dtype=np.float32)

    ose_corr_mat = np.zeros((len(tasks), n_ose), dtype=np.int32)
    ose_ans_mat: list[list[str]] = []
    ose_conf_mat = np.zeros((len(tasks), n_ose), dtype=np.float32)

    extra_specs = _build_extra_specs(n_extra_draws=int(args.extra_draws)) if args.extra_baselines else {}
    extra_store: dict[str, dict[str, Any]] = {
        ename: {
            "corr_mat": np.zeros((len(tasks), len(especs)), dtype=np.int32),
            "ans_mat": [],
            "conf_mat": np.zeros((len(tasks), len(especs)), dtype=np.float32),
            "nfe_list": [],
        }
        for ename, especs in extra_specs.items()
    }

    nan_count = 0
    cache_hits_total = 0
    live_calls_total = 0

    with EvalCache(cache_path) as cache:
        for i, task in enumerate(tasks):
            keys = [
                _policy_cache_key(
                    backend, args.domain, task.task_id, gen_len, gen_steps,
                    sp["policy_name"], sp["score_mode"], sp["order_temp"], sp["policy_seed"],
head: cannot open 'output/paper_d2/banks_fp16/bank_llada_gsm8k.json' for reading: No such file or directory
25:\newcommand{\OSE}{\textsc{OSE}}
37:  <concept_id>10010147.10010178.10010205</concept_id>
42:  <concept_id>10010147.10010257.10010293.10011809</concept_id>
55:Masked diffusion language models (dLLMs) generate tokens iteratively in arbitrary parallel orders, creating an inference-time control space absent from causal autoregressive models. Prior decoding methods optimize a \emph{single} trajectory policy per checkpoint, while Order-Space Exploration (\OSE{}) perturbs one heuristic via i.i.d.\ draws. Across \textbf{45,600 unquantized FP16 rollouts} ($\mathrm{NaN}{=}0$; $600$ model--task evaluations: $150$ dev $+$ $150$ strictly disjoint confirmatory tasks/model on $4{\times}4$ Sudoku-Hard, 3-number Countdown, and GSM8K) on frozen LLaDA-8B-Instruct and Dream-v0-Instruct-7B, we uncover three structural phenomena: (i) unmasking policy accuracy varies $3.04\times$--$5.85\times$ overall ($0\%$--$88\%$ on $4{\times}4$ Sudoku), (ii) policy rankings are mostly uncorrelated across domains within a backbone and invert sharply across architectures (\texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}: $80\%$ LLaDA vs.\ $0\%$ Dream, identical in FP16 and 4-bit NF4; $\rho{=}0.941/0.854$), and (iii) co-failing policies collide on identical wrong answers up to $81.4\%$ of the time. A 4-bit NF4 pilot ($115$ wrong-parent pairs) further shows that disagreement-remasking token crossover fails to beat matched-NFE mutation or \OSE{}. We introduce \MO{}, an evolutionary machine learning framework decoupling GPU-once extraction of a factorized policy bank ($M{=}24$, expanded to $M{=}48$, up to $3.77{\times}10^8$ teams at $K{=}8$) from CPU-side fixed-cardinality NSGA-II optimizing normalized fault-tolerant coverage ($\widetilde{\mathrm{SoftPass}}@K$), tie-unbiased expected consensus ($\mathrm{SmoothVote}@K$), and PSD spectral quality--diversity ($\mathrm{SQD}$/$\mathrm{A\text{-}SQD}$). On $M{=}24$ under non-overlapping 5-fold CV ($N{=}150$ unique/model), NSGA-II matches \textsc{Exact-PF} ($10{,}626$ teams) on Knee accuracy and $\mathrm{HV}_{\mathrm{full}}$ at $8.2\times$--$8.9\times$ fewer evals. On the \emph{untouched} confirmatory set ($N{=}150$/model, $0\%$ overlap), \MO{} improves over \OSE{}-$K4$ on both metrics for both models (nominal McNemar $p_{\mathrm{raw}}{\le}0.047$; $+8.0$--$8.7\,\mathrm{pp}$ $\mathrm{Pass}@4$, $+8.7$--$10.7\,\mathrm{pp}$ $\mathrm{Vote}@4$; Holm-adjusted $p_{\mathrm{Holm}}{=}0.072$--$0.246$), achieves Holm-significant $\mathrm{Pass}@4$ gains over \texttt{topk\_indiv} ($p_{\mathrm{Holm}}{=}0.002$, LLaDA) and \texttt{antithetic} ($p_{\mathrm{Holm}}{=}0.042$, Dream), matches \OSE{}-Tuned, \textsc{ReMDM}-$K4$, \textsc{EB-Sampler}-$K4$, and $k$-DPP, and transfers zero-shot across architectures. We candidly report that matched-budget \textsc{Random-Pareto} and 2-objective ablation remain strong on finite-sample $\mathrm{HV}_3$, framing \MO{} as an effective offline policy-team framework rather than a universally dominant optimizer.
68:For test-time compute scaling, Order-Space Exploration (\OSE{})~\cite{hashemzadeh2027ose} perturbs one confidence heuristic with i.i.d.\ Plackett--Luce noise. Even its \emph{temperature} inverts across domains (low $\tau{=}0.10$ leads Sudoku while high $\tau{=}0.50$ leads Countdown-3), and i.i.d.\ draws tie on $44.0\%$ of instances on both models in FP16. Alternative search methods require dynamic MCTS trees~\cite{misaki2026unmaskfork} or external PRMs~\cite{miles2026stitching}, while single-chain evolutionary logit mutation~\cite{sun2026evodecoding} does not build parallel complementary teams. Classic selectors optimize coverage alone (greedy submodular~\cite{nemhauser1978submodular}) or binary correctness determinants ($k$-DPP~\cite{kulesza2012dpp}), ignoring answer-level wrong-answer collisions and plurality voting.
73:    \item \textbf{C1 (FP16 Empirical Discovery \& Precision Audit):} Across $45{,}600$ FP16 rollouts, we quantify $3.04\times$--$5.85\times$ policy spread, weak within-model cross-domain rank stability, architecture inversions ($80\%{\to}0\%$), wrong-answer collisions ($0\%$--$81.4\%$), \OSE{} temperature inversion, and a $300$-task FP16-vs-NF4 audit ($\rho{=}0.941/0.854$).
75:    \item \textbf{C3 (Rigorous Evaluation \& Candid Findings):} Non-overlapping 5-fold CV ($N{=}150$ unique/model), Nadeau--Bengio 10-split $t$-tests, \textsc{Exact-PF} enumeration ($\binom{24}{4}{=}10{,}626$), fair 3-point $\mathrm{HV}_3$, linear $\mathrm{ECM}$, matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$, $K{=}8$ scaling, cross-model and 6-way LODO transfer, and an untouched confirmatory set ($N{=}150$/model, $0\%$ overlap)---explicitly distinguishing nominal vs.\ Holm-adjusted significance and candidly reporting parity with $k$-DPP / \textsc{Random-Pareto}.
76:    \item \textbf{C4 (Negative Result on Token Crossover):} Controlled 4-bit NF4 evidence on $115$ wrong-parent pairs showing disagreement-remasking two-parent token crossover fails to beat matched-NFE mutation or \OSE{} on $4{\times}4$ Sudoku and Countdown-3.
86:Our benchmark extracts unquantized \textbf{FP16} policy banks on an NVIDIA B200 ($\mathrm{NaN}{=}0$, $bs{=}32$, $4/4$ exact text parity vs.\ $bs{=}1$) over $N{=}50$ dev tasks/domain on $4{\times}4$ \textsc{Sudoku-Hard} ($9$ blanks, $L{=}64, T{=}20$, $k_t{\approx}3.2$/step), \textsc{Countdown-3} ($L{=}64, T{=}20$, safe-AST verifier), and \textsc{GSM8K} ($L{=}128, T{=}32$, \texttt{\#\#\#\# <num>}), plus $N{=}50$/domain strictly disjoint confirmatory tasks ($0\%$ prompt overlap) on frozen \texttt{LLaDA-8B-Instruct} and \texttt{Dream-v0-Instruct-7B}. Exact rollout accounting totals \textbf{45,600}: $6$ dev banks $\times 50 \times (48\text{ pol}{+}12\text{ \OSE{}}{+}12\text{ \OSE{} temp}{+}4\text{ ReMDM}{+}4\text{ EB}){=}24{,}000$ plus $6$ confirmatory banks $\times 50 \times (48{+}4{+}12{+}4{+}4){=}21{,}600$.
95:\subsection{Policy Sensitivity, \OSE{} Temp Inversion, and Collisions}

exec
/bin/bash -lc "head -c 780 output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json; rg -n '\"gen_len\"|\"gen_steps\"|\"remdm_k4\"' output/paper_d2/banks_fp16/ | cut -c1-120 | head -42; sed -n '302,327p' src/pilots/idea_d/extract_bank.py; ls output/paper_d2/v3_fp16" in /home/tuantb/gecco2027
 succeeded in 0ms:
{
  "model": "/workspace/storage-shared/nlp/users/phuctd8/models/LLaDA-8B-Instruct",
  "model_tag": "llada",
  "dtype": "fp16",
  "domain": "gsm8k",
  "split_tag": "confirmatory",
  "bank_mode": "extended48",
  "gen_len": 128,
  "gen_steps": 32,
  "ose_draws": 4,
  "ose_temp": 0.35,
  "n_tasks": 50,
  "task_ids": [
    "gsm8k_0000",
    "gsm8k_0026",
    "gsm8k_0159",
    "gsm8k_0201",
    "gsm8k_0206",
    "gsm8k_0244",
    "gsm8k_0249",
    "gsm8k_0250",
    "gsm8k_0262",
    "gsm8k_0263",
    "gsm8k_0269",
    "gsm8k_0322",
    "gsm8k_0336",
    "gsm8k_0364",
    "gsm8k_0367",
    "gsm8k_0381",
    "gsm8k_0465",
    "gsm8k_0488",
    "gsm8k_0559",
    "gsm8k_0588",
    "gsm8k_0598",
    "gsm8k_0604",
    "gsm8k_0638",
    "gsm8k_0640",
    "gsm8k_0661",
    "gsm8k_06output/paper_d2/banks_fp16/bank_dream_countdown3_conf.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_dream_countdown3_conf.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_dream_countdown3_conf.json:11738:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_conf.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_conf.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_conf.json:11738:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_m48.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_m48.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_m48.json:12938:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_llada_countdown3_m48.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_llada_countdown3_m48.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_llada_countdown3_m48.json:12938:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_m48.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_m48.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_m48.json:12938:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json:8:  "gen_len": 128,
output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json:9:  "gen_steps": 32,
output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json:11738:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_dream_countdown3_m48.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_dream_countdown3_m48.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_dream_countdown3_m48.json:12938:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_conf.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_conf.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_conf.json:11738:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_llada_gsm8k_m48.json:8:  "gen_len": 128,
output/paper_d2/banks_fp16/bank_llada_gsm8k_m48.json:9:  "gen_steps": 32,
output/paper_d2/banks_fp16/bank_llada_gsm8k_m48.json:12938:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_dream_gsm8k_conf.json:8:  "gen_len": 128,
output/paper_d2/banks_fp16/bank_dream_gsm8k_conf.json:9:  "gen_steps": 32,
output/paper_d2/banks_fp16/bank_dream_gsm8k_conf.json:11738:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_dream_gsm8k_m48.json:8:  "gen_len": 128,
output/paper_d2/banks_fp16/bank_dream_gsm8k_m48.json:9:  "gen_steps": 32,
output/paper_d2/banks_fp16/bank_dream_gsm8k_m48.json:12938:    "remdm_k4": {
output/paper_d2/banks_fp16/bank_llada_countdown3_conf.json:8:  "gen_len": 64,
output/paper_d2/banks_fp16/bank_llada_countdown3_conf.json:9:  "gen_steps": 20,
output/paper_d2/banks_fp16/bank_llada_countdown3_conf.json:11738:    "remdm_k4": {

    with EvalCache(cache_path) as cache:
        for i, task in enumerate(tasks):
            keys = [
                _policy_cache_key(
                    backend, args.domain, task.task_id, gen_len, gen_steps,
                    sp["policy_name"], sp["score_mode"], sp["order_temp"], sp["policy_seed"],
                )
                for sp in all_specs
            ]
            recs: list[dict[str, Any] | None] = [cache.get(k) for k in keys]
            miss_idx = [j for j, val in enumerate(recs) if val is None]
            cache_hits_total += (n_total_cols - len(miss_idx))

            if miss_idx:
                outs = backend.generate_batch_same_prompt(
                    task.prompt,
                    gen_len=gen_len,
                    steps=gen_steps,
                    order_temps=[all_specs[j]["order_temp"] for j in miss_idx],
                    seeds=[all_specs[j]["policy_seed"] for j in miss_idx],
                    order_biases=[all_specs[j]["order_bias"] for j in miss_idx],
                    score_modes=[all_specs[j]["score_mode"] for j in miss_idx],
                    batch_size=args.batch_size,
                )
                for j, rec in zip(miss_idx, outs):
PAPER_TABLES_V3_SUMMARY.md
confirmatory_results.json
full_results_m24.json
full_results_m48.json
precision_comparison_audit.json

web search: 
web search: 'maximum' in https://arxiv.org/html/2505.24857v1
web search: 
web search: 'remasking' in https://arxiv.org/html/2503.00307v1
web search: 
web search: 'block' in https://huggingface.co/inclusionAI/LLaDA2.0-mini
web search: 
web search: 'block' in https://huggingface.co/JetLM/SDAR-8B-Chat-b32
web search: 
web search: 
web search: 
web search: LLM stratified sampling equal mass inference pass@k negative dependence sampling stratification unbiased sampling LLM 2026 arxiv variance reduction ...
web search: 
web search: 'geometric' in https://arxiv.org/html/2611.23154v1
web search: 
web search: GECCO 2027 deadlines abstract January GECCO 2027 site:gecco-2027.sigevo.org
exec
/bin/bash -lc "head -c 1950 output/paper_d2/v3_fp16/confirmatory_results.json; rg -n 'def _task_vectors|def _mcnemar_exact' src/pilots/idea_d/eval_mo_evoteam_v3.py -A40; sed -n '385,420p' src/pilots/idea_d/tasks.py; rg -n 'def _pick_ose' src/pilots/idea_d/eval_mo_evoteam_v3.py -A27; ls -lah output/paper_d2/logs_fp16 | head -25" in /home/tuantb/gecco2027
 succeeded in 0ms:
{
  "llada": {
    "n_target_tasks": 150,
    "spearman_rho": 0.9519,
    "spearman_p": 0.0,
    "inner_cv_alpha_wrong": 0.0,
    "methods": {
      "mo_evoteam_knee": {
        "pass": 0.7733,
        "vote": 0.66,
        "zvote_nontrans": 0.66,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.581,
          0.731
        ],
        "team": [
          7,
          8,
          27,
          38
        ]
      },
      "mo_unified_cv": {
        "pass": 0.7733,
        "vote": 0.66,
        "zvote_nontrans": 0.66,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.581,
          0.731
        ],
        "team": [
          7,
          8,
          27,
          38
        ]
      },
      "dpp": {
        "pass": 0.7733,
        "vote": 0.68,
        "zvote_nontrans": 0.6867,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.6017,
          0.7494
        ],
        "team": [
          7,
          8,
          27,
          39
        ]
      },
      "greedy_submod": {
        "pass": 0.7733,
        "vote": 0.68,
        "zvote_nontrans": 0.6867,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.6017,
          0.7494
        ],
        "team": [
          7,
          8,
          27,
          39
        ]
      },
      "topk_indiv": {
        "pass": 0.6867,
        "vote": 0.6333,
        "zvote_nontrans": 0.6333,
        "wilson_pass_95": [
          0.6086,
          0.7555
        ],
        "wilson_vote_95": [
          0.5538,
          0.7062
        ],
        "team": [
          0,
          2,
          8,
          14
        ]
      },
      "antithetic": {
        "pass": 0.7133,
        "vote": 0.6133,
        "zvote_nontrans": 0.62,
        "wilson_pass_95"78:def _mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
79-    b_cnt = int(sum(1 for x, y in zip(a, b) if int(x) == 1 and int(y) == 0))
80-    c_cnt = int(sum(1 for x, y in zip(a, b) if int(x) == 0 and int(y) == 1))
81-    n_disc = b_cnt + c_cnt
82-    p = float(binomtest(min(b_cnt, c_cnt), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
83-    return {"wins_a": b_cnt, "wins_b": c_cnt, "p_value": round(p, 5)}
84-
85-
86:def _task_vectors(team: tuple[int, ...], corr: np.ndarray, aid: np.ndarray, conf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
87-    n = int(corr.shape[0])
88-    if n == 0 or not team:
89-        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
90-    idx = list(team)
91-    k = len(idx)
92-    sc = corr[:, idx] > 0
93-    sa = aid[:, idx]
94-    scf = np.ones((n, k), dtype=np.float64) if conf is None else np.asarray(conf[:, idx], dtype=np.float64)
95-    pvec = np.any(sc, axis=1).astype(np.int32)
96-    valid = sa >= 0
97-    eq = (sa[:, :, None] == sa[:, None, :]) & valid[:, :, None] & valid[:, None, :]
98-    tri = np.tril(np.ones((k, k), dtype=bool), k=-1)
99-    is_rep = valid & (~np.any(eq & tri[None, :, :], axis=2))
100-    cnt = np.where(is_rep, eq.sum(axis=2), 0)
101-    mx = cnt.max(axis=1)
102-    has_any = mx > 0
103-    tied = is_rep & (cnt == mx[:, None]) & has_any[:, None]
104-    ok = np.any(eq & sc[:, None, :], axis=2)
105-    csum = (eq * scf[:, None, :]).sum(axis=2)
106-    win = np.argmax(np.where(tied, csum - np.arange(k, dtype=np.float64)[None, :] * 1e-12, -1e18), axis=1)
107-    vvec = (ok[np.arange(n), win] & has_any).astype(np.int32)
108-    return pvec, vvec
109-
110-
111-def _stratified_kfolds(task_domains: np.ndarray, n_folds: int = 5, seed: int = 0) -> list[tuple[list[int], list[int]]]:
112-    rng = np.random.default_rng(seed)
113-    folds: list[list[int]] = [[] for _ in range(n_folds)]
114-    for dom in sorted(set(task_domains.tolist())):
115-        idxs = rng.permutation(np.flatnonzero(task_domains == dom)).tolist()
116-        for pos, idx in enumerate(idxs):
117-            folds[pos % n_folds].append(int(idx))
118-    all_set = set(range(len(task_domains)))
119-    return [(sorted(all_set - set(te)), sorted(te)) for te in folds]
120-
121-
122-def _stratified_split(task_domains: np.ndarray, split_seed: int) -> tuple[list[int], list[int]]:
123-    rng = np.random.default_rng(split_seed)
124-    tr_idx, te_idx = [], []
125-    for dom in sorted(set(task_domains.tolist())):
126-        idxs = rng.permutation(np.flatnonzero(task_domains == dom)).tolist()
            elif ":" in line:
                after = [int(ch) for ch in re.findall(r"\b[1-4]\b", line.split(":", 1)[-1])]
                if len(after) == 4:
                    grid_rows.append(after)
        if len(grid_rows) >= 4:
            cand = [d for row in grid_rows[:4] for d in row]
            return "".join(str(d) for d in cand)
        digits = [int(ch) for ch in re.findall(r"[1-4]", text)]
        if len(digits) < 16:
            return "__INVALID__"
        cand = digits[-16:] if len(digits) > 16 else digits[:16]
        return "".join(str(d) for d in cand)

    if task.task_type in ("countdown", "countdown3"):
        for expr in _candidate_countdown_exprs(text):
            if not expr or len(expr) > 120:
                continue
            try:
                tree = ast.parse(expr, mode="eval")
                used: list[int] = []
                _safe_eval_ast(tree, used)
                return re.sub(r"\s+", "", expr)
            except Exception:
                continue
        return "__INVALID__"

    if task.task_type == "gsm8k":
        pred = extract_gsm8k_number(text)
        if pred is None:
            return "__INVALID__"
        try:
            val = float(pred.replace(",", ""))
            if not np.isfinite(val):
                return "__INVALID__"
            if abs(val - round(val)) < 1e-6:
                return str(int(round(val)))
263:def _pick_ose_tuned_key(data: dict[str, Any], tr_idx: Sequence[int], k: int = 4) -> str:
264-    """Select best OSE temperature in {0.10, 0.20, 0.35, 0.50} strictly on train."""
265-    cands: list[tuple[float, str]] = []
266-    # Default 0.35 pool
267-    oc = data["ose_corr_mat"][tr_idx]
268-    oa = data["ose_ans_id_mat"][tr_idx]
269-    ocf = data["ose_conf_mat"][tr_idx]
270-    m_o = oc.shape[1]
271-    scores_35 = []
272-    for sd in range(min(4, max(1, m_o))):
273-        tm = random_k_team(m_o, min(k, m_o), seed=sd)
274-        vm = vectorized_team_metrics(tm, oc, oa, ocf)
275-        scores_35.append(vm["pass_at_k"] * vm["vote_at_k"])
276-    cands.append((float(np.mean(scores_35)), "ose_t35"))
277-    for key in ("ose_t10", "ose_t20", "ose_t50"):
278-        eb = data["extra_baselines"].get(key)
279-        if eb is None:
280-            continue
281-        tm = tuple(range(min(k, eb["corr_mat"].shape[1])))
282-        vm = vectorized_team_metrics(tm, eb["corr_mat"][tr_idx], eb["ans_id_mat"][tr_idx], eb["conf_mat"][tr_idx])
283-        cands.append((vm["pass_at_k"] * vm["vote_at_k"], key))
284-    cands.sort(key=lambda x: x[0], reverse=True)
285-    return cands[0][1]
286-
287-
288-def _eval_extra_key(data: dict[str, Any], key: str, te_idx: Sequence[int], k: int = 4, ref_idx: Sequence[int] | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
289-    """Return (pass_vec, vote_vec, zvote_mean) for OSE temperature / ReMDM / EB-Sampler."""
290-    if key == "ose_t35":
total 88K
drwxr-xr-x  4 tuantb tuantb 4.0K Dec 29 18:51 .
drwxrwxr-x 12 tuantb tuantb 4.0K Dec 29 19:19 ..
-rw-r--r--  1 tuantb tuantb 2.3K Dec 29 19:08 job_dream_countdown3_confirmatory.log
-rw-r--r--  1 tuantb tuantb 2.2K Dec 29 19:09 job_dream_countdown3_dev.log
-rw-r--r--  1 tuantb tuantb 2.3K Dec 29 18:47 job_dream_gsm8k_confirmatory.log
-rw-r--r--  1 tuantb tuantb 2.2K Dec 29 18:49 job_dream_gsm8k_dev.log
-rw-r--r--  1 tuantb tuantb 2.3K Dec 29 18:58 job_dream_sudoku_hard_confirmatory.log
-rw-r--r--  1 tuantb tuantb 2.3K Dec 29 18:32 job_dream_sudoku_hard_dev.log
-rw-r--r--  1 tuantb tuantb 1.8K Dec 29 19:09 job_llada_countdown3_confirmatory.log
-rw-r--r--  1 tuantb tuantb 1.7K Dec 29 19:09 job_llada_countdown3_dev.log
-rw-r--r--  1 tuantb tuantb 1.7K Dec 29 18:51 job_llada_gsm8k_confirmatory.log
-rw-r--r--  1 tuantb tuantb 1.6K Dec 29 18:51 job_llada_gsm8k_dev.log
-rw-r--r--  1 tuantb tuantb 1.8K Dec 29 18:59 job_llada_sudoku_hard_confirmatory.log
-rw-r--r--  1 tuantb tuantb 1.7K Dec 29 18:34 job_llada_sudoku_hard_dev.log
-rw-r--r--  1 tuantb tuantb  13K Dec 29 19:12 pipeline_fp16.log
drwxr-xr-x  2 tuantb tuantb 4.0K Dec 29 18:00 preflight_dream_fp16
-rw-r--r--  1 tuantb tuantb 2.6K Dec 29 18:00 preflight_dream_fp16.log
drwxr-xr-x  2 tuantb tuantb 4.0K Dec 29 17:56 preflight_llada_fp16
-rw-r--r--  1 tuantb tuantb 2.1K Dec 29 17:56 preflight_llada_fp16.log

exec
/bin/bash -lc "sed -n '210,267p' src/pilots/idea_d/tasks.py; head -n 24 output/paper_d2/logs_fp16/pipeline_fp16.log; tail -n 15 output/paper_d2/logs_fp16/pipeline_fp16.log; sed -n '202,316p' output/paper_d2/v3_fp16/confirmatory_results.json; rg -n '"'^  "'"' output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json | head -40; rg -n 'def .*sched' src/pilots/idea_d/dllm_backend.py -A14" in /home/tuantb/gecco2027
 succeeded in 0ms:

def verify_countdown(numbers: list[int], target: int, text: str) -> bool:
    """Strictly verify a Countdown expression using Python's ast module (zero eval)."""
    expected = Counter(int(n) for n in numbers)
    for expr in _candidate_countdown_exprs(text):
        if not expr or len(expr) > 120:
            continue
        try:
            tree = ast.parse(expr, mode="eval")
            used: list[int] = []
            val = _safe_eval_ast(tree, used)
        except Exception:
            continue
        if Counter(used) == expected and abs(val - float(target)) < 1e-6:
            return True
    return False


def generate_countdown(n: int = 100, seed: int = 0) -> list[TaskInstance]:
    rng = np.random.default_rng(seed)
    ops = [("+", operator.add), ("-", operator.sub), ("*", operator.mul)]
    tasks: list[TaskInstance] = []
    attempts = 0
    while len(tasks) < n and attempts < n * 40:
        attempts += 1
        nums = [int(x) for x in rng.integers(1, 13, size=4)]
        perm = rng.permutation(nums).tolist()
        op_choices = [ops[int(rng.integers(0, len(ops)))] for _ in range(3)]
        try:
            v1 = op_choices[0][1](perm[0], perm[1])
            v2 = op_choices[1][1](v1, perm[2])
            target = op_choices[2][1](v2, perm[3])
        except Exception:
            continue
        if not (10 <= target <= 99):
            continue
        expr = f"(({perm[0]} {op_choices[0][0]} {perm[1]}) {op_choices[1][0]} {perm[2]}) {op_choices[2][0]} {perm[3]}"
        assert verify_countdown(nums, int(target), expr)
        prompt = (
            f"Use each of the numbers {nums} exactly once with +, -, *, / and parentheses to make {int(target)}.\n"
            "Output ONLY the arithmetic expression (e.g., (2 + 3) * 4).\nExpression: "
        )
        tasks.append(
            TaskInstance(
                task_id=f"countdown_{len(tasks):04d}",
                task_type="countdown",
                prompt=prompt,
                answer_meta={"numbers": nums, "target": int(target), "example_solution": expr},
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# GSM8K (local HF cache friendly)
# ---------------------------------------------------------------------------

def extract_gsm8k_number(text: str) -> str | None:
=================================================================
[GECCO 2027 B200 PLAN-B] Started 2026-12-29T17:29:41Z
  REPO_DIR       = /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main
  PYTHON         = /workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python3 (Python 3.12.3)
  DTYPE          = fp16 (unquantized — no bitsandbytes)
  GPU_ID         = 0
  BATCH_SIZE     = 32
  CONF_BANK_MODE = extended48
  USE_MPS        = 1
  REQ_WORKERS    = 6
=================================================================

=== STAGE 0: Environment & VRAM Check ===
torch: 2.15.0+cu132 | cuda: 13.2 | cuda_ok: True
GPU: NVIDIA B200 | total_gib=178.35 | cc=10.0 | bf16=True
transformers: 4.57.6 | accelerate: 1.13.0 | numpy: 2.3.4 | scipy: 1.16.3
Frozen GSM8K splits OK (no `datasets` needed): dev=50, conf=50, overlap=0
[VRAM OK] Free=172 GiB -> running up to MAX_WORKERS=6 parallel worker(s).

=== STAGE 1: Sequential Model Pre-Fetch ===
[PREFETCH] GSAI-ML/LLaDA-8B-Instruct ...
Traceback (most recent call last):
  File "/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/lib/python3.12/site-packages/huggingface_hub/_snapshot_download.py", line 165, in snapshot_download
    repo_info = api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision)
[OK    18:51:38Z] llada/gsm8k/dev: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_llada_gsm8k_m48.json | pol_mean=0.4088 ose_mean=0.4417 oracle=0.9200 nan=0 hits=0 live=4000 wall_s=2985.4
[START 18:51:38Z] dream/countdown3/confirmatory/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_dream_countdown3_confirmatory.log
[OK    18:58:42Z] dream/sudoku_hard/confirmatory: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_dream_sudoku_hard_conf.json | pol_mean=0.3463 ose_mean=0.2850 oracle=1.0000 nan=0 hits=0 live=3600 wall_s=1421.3
[OK    18:59:35Z] llada/sudoku_hard/confirmatory: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_llada_sudoku_hard_conf.json | pol_mean=0.4321 ose_mean=0.3450 oracle=1.0000 nan=0 hits=0 live=3600 wall_s=1474.9
[OK    19:09:22Z] dream/countdown3/confirmatory: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_dream_countdown3_conf.json | pol_mean=0.1896 ose_mean=0.2200 oracle=0.8000 nan=0 hits=0 live=3600 wall_s=1024.4
[OK    19:09:22Z] dream/countdown3/dev: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_dream_countdown3_m48.json | pol_mean=0.1533 ose_mean=0.1733 oracle=0.8800 nan=0 hits=0 live=4000 wall_s=1165.2
[OK    19:09:34Z] llada/countdown3/confirmatory: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_llada_countdown3_conf.json | pol_mean=0.2542 ose_mean=0.2600 oracle=0.7600 nan=0 hits=0 live=3600 wall_s=1096.2
[OK    19:09:37Z] llada/countdown3/dev: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_llada_countdown3_m48.json | pol_mean=0.2808 ose_mean=0.3650 oracle=0.7200 nan=0 hits=0 live=4000 wall_s=1203.3

=== STAGE 4: Unified v3 Evaluation (FP16 M=24 + M=48 + Confirmatory + NF4 Audit) ===
[V3] M24 llada done (15.1s)
[V3] M24 dream done (16.0s)
[V3] M48 llada done (19.1s)
[V3] M48 dream done (18.4s)
Wrote /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/v3_fp16/PAPER_TABLES_V3_SUMMARY.md in 78.8s
        },
        "vote": {
          "wins_a": 11,
          "wins_b": 4,
          "p_value": 0.11847
        }
      },
      "ose_k4": {
        "pass": {
          "wins_a": 20,
          "wins_b": 8,
          "p_value": 0.0357
        },
        "vote": {
          "wins_a": 25,
          "wins_b": 9,
          "p_value": 0.00904
        }
      },
      "ose_tuned_k4": {
        "pass": {
          "wins_a": 12,
          "wins_b": 5,
          "p_value": 0.14346
        },
        "vote": {
          "wins_a": 13,
          "wins_b": 11,
          "p_value": 0.83882
        }
      },
      "remdm_k4": {
        "pass": {
          "wins_a": 12,
          "wins_b": 9,
          "p_value": 0.66362
        },
        "vote": {
          "wins_a": 12,
          "wins_b": 10,
          "p_value": 0.83181
        }
      },
      "eb_sampler_k4": {
        "pass": {
          "wins_a": 10,
          "wins_b": 9,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 13,
          "wins_b": 10,
          "p_value": 0.67764
        }
      }
    }
  },
  "dream": {
    "n_target_tasks": 150,
    "spearman_rho": 0.9433,
    "spearman_p": 0.0,
    "inner_cv_alpha_wrong": 0.35,
    "methods": {
      "mo_evoteam_knee": {
        "pass": 0.72,
        "vote": 0.5467,
        "zvote_nontrans": 0.5467,
        "wilson_pass_95": [
          0.6433,
          0.7857
        ],
        "wilson_vote_95": [
          0.4668,
          0.6242
        ],
        "team": [
          1,
          7,
          8,
          45
        ]
      },
      "mo_unified_cv": {
        "pass": 0.72,
        "vote": 0.5467,
        "zvote_nontrans": 0.5467,
        "wilson_pass_95": [
          0.6433,
          0.7857
        ],
        "wilson_vote_95": [
          0.4668,
          0.6242
        ],
        "team": [
          1,
          7,
          8,
          45
        ]
      },
      "dpp": {
        "pass": 0.7133,
        "vote": 0.54,
        "zvote_nontrans": 0.54,
        "wilson_pass_95": [
          0.6364,
          0.7797
        ],
        "wilson_vote_95": [
          0.4602,
          0.6178
        ],
        "team": [
          1,
2:  "model": "/workspace/storage-shared/nlp/users/phuctd8/models/LLaDA-8B-Instruct",
3:  "model_tag": "llada",
4:  "dtype": "fp16",
5:  "domain": "gsm8k",
6:  "split_tag": "confirmatory",
7:  "bank_mode": "extended48",
8:  "gen_len": 128,
9:  "gen_steps": 32,
10:  "ose_draws": 4,
11:  "ose_temp": 0.35,
12:  "n_tasks": 50,
13:  "task_ids": [
65:  "policies": [
595:  "corr_mat": [
3097:  "ans_mat": [
5599:  "conf_mat": [
8101:  "ose_corr_mat": [
8403:  "ose_ans_mat": [
8705:  "ose_conf_mat": [
9007:  "extra_baselines": {
13559:  "nan_count": 0,
13560:  "cache_hits": 0,
13561:  "live_calls": 3600,
13562:  "peak_vram_gib": 19.651,
13563:  "wall_clock_seconds": 2962.295,
13564:  "hardware": {
14:def _build_step_schedule(remaining: int, steps: int) -> list[int]:
15-    if remaining <= 0:
16-        return []
17-    s_eff = max(1, min(int(steps), remaining))
18-    base_k = remaining // s_eff
19-    rem_k = remaining % s_eff
20-    return [base_k + (1 if s < rem_k else 0) for s in range(s_eff)]
21-
22-
23-class MaskedDiffusionBackend:
24-    """Unified masked diffusion generator & partial-remasking repair operator."""
25-
26-    def __init__(
27-        self,
28-        model_id: str = "GSAI-ML/LLaDA-8B-Instruct",

exec
/bin/bash -lc 'cat output/paper_d2/v3_fp16/confirmatory_results.json' in /home/tuantb/gecco2027
 succeeded in 0ms:
{
  "llada": {
    "n_target_tasks": 150,
    "spearman_rho": 0.9519,
    "spearman_p": 0.0,
    "inner_cv_alpha_wrong": 0.0,
    "methods": {
      "mo_evoteam_knee": {
        "pass": 0.7733,
        "vote": 0.66,
        "zvote_nontrans": 0.66,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.581,
          0.731
        ],
        "team": [
          7,
          8,
          27,
          38
        ]
      },
      "mo_unified_cv": {
        "pass": 0.7733,
        "vote": 0.66,
        "zvote_nontrans": 0.66,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.581,
          0.731
        ],
        "team": [
          7,
          8,
          27,
          38
        ]
      },
      "dpp": {
        "pass": 0.7733,
        "vote": 0.68,
        "zvote_nontrans": 0.6867,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.6017,
          0.7494
        ],
        "team": [
          7,
          8,
          27,
          39
        ]
      },
      "greedy_submod": {
        "pass": 0.7733,
        "vote": 0.68,
        "zvote_nontrans": 0.6867,
        "wilson_pass_95": [
          0.7,
          0.833
        ],
        "wilson_vote_95": [
          0.6017,
          0.7494
        ],
        "team": [
          7,
          8,
          27,
          39
        ]
      },
      "topk_indiv": {
        "pass": 0.6867,
        "vote": 0.6333,
        "zvote_nontrans": 0.6333,
        "wilson_pass_95": [
          0.6086,
          0.7555
        ],
        "wilson_vote_95": [
          0.5538,
          0.7062
        ],
        "team": [
          0,
          2,
          8,
          14
        ]
      },
      "antithetic": {
        "pass": 0.7133,
        "vote": 0.6133,
        "zvote_nontrans": 0.62,
        "wilson_pass_95": [
          0.6364,
          0.7797
        ],
        "wilson_vote_95": [
          0.5335,
          0.6875
        ],
        "team": [
          0,
          9,
          18,
          32
        ]
      },
      "ose_k4": {
        "pass": 0.6933,
        "vote": 0.5533,
        "wilson_pass_95": [
          0.6155,
          0.7615
        ],
        "wilson_vote_95": [
          0.4734,
          0.6306
        ]
      },
      "ose_tuned_k4": {
        "source_best_key": "ose_t20",
        "pass": 0.7267,
        "vote": 0.6467
      },
      "remdm_k4": {
        "pass": 0.7533,
        "vote": 0.6467
      },
      "eb_sampler_k4": {
        "pass": 0.7667,
        "vote": 0.64
      }
    },
    "mcnemar_knee_vs": {
      "mo_unified_cv": {
        "pass": {
          "wins_a": 0,
          "wins_b": 0,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 0,
          "wins_b": 0,
          "p_value": 1.0
        }
      },
      "dpp": {
        "pass": {
          "wins_a": 3,
          "wins_b": 3,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 3,
          "wins_b": 6,
          "p_value": 0.50781
        }
      },
      "greedy_submod": {
        "pass": {
          "wins_a": 3,
          "wins_b": 3,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 3,
          "wins_b": 6,
          "p_value": 0.50781
        }
      },
      "topk_indiv": {
        "pass": {
          "wins_a": 13,
          "wins_b": 0,
          "p_value": 0.00024
        },
        "vote": {
          "wins_a": 7,
          "wins_b": 3,
          "p_value": 0.34375
        }
      },
      "antithetic": {
        "pass": {
          "wins_a": 12,
          "wins_b": 3,
          "p_value": 0.03516
        },
        "vote": {
          "wins_a": 11,
          "wins_b": 4,
          "p_value": 0.11847
        }
      },
      "ose_k4": {
        "pass": {
          "wins_a": 20,
          "wins_b": 8,
          "p_value": 0.0357
        },
        "vote": {
          "wins_a": 25,
          "wins_b": 9,
          "p_value": 0.00904
        }
      },
      "ose_tuned_k4": {
        "pass": {
          "wins_a": 12,
          "wins_b": 5,
          "p_value": 0.14346
        },
        "vote": {
          "wins_a": 13,
          "wins_b": 11,
          "p_value": 0.83882
        }
      },
      "remdm_k4": {
        "pass": {
          "wins_a": 12,
          "wins_b": 9,
          "p_value": 0.66362
        },
        "vote": {
          "wins_a": 12,
          "wins_b": 10,
          "p_value": 0.83181
        }
      },
      "eb_sampler_k4": {
        "pass": {
          "wins_a": 10,
          "wins_b": 9,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 13,
          "wins_b": 10,
          "p_value": 0.67764
        }
      }
    }
  },
  "dream": {
    "n_target_tasks": 150,
    "spearman_rho": 0.9433,
    "spearman_p": 0.0,
    "inner_cv_alpha_wrong": 0.35,
    "methods": {
      "mo_evoteam_knee": {
        "pass": 0.72,
        "vote": 0.5467,
        "zvote_nontrans": 0.5467,
        "wilson_pass_95": [
          0.6433,
          0.7857
        ],
        "wilson_vote_95": [
          0.4668,
          0.6242
        ],
        "team": [
          1,
          7,
          8,
          45
        ]
      },
      "mo_unified_cv": {
        "pass": 0.72,
        "vote": 0.5467,
        "zvote_nontrans": 0.5467,
        "wilson_pass_95": [
          0.6433,
          0.7857
        ],
        "wilson_vote_95": [
          0.4668,
          0.6242
        ],
        "team": [
          1,
          7,
          8,
          45
        ]
      },
      "dpp": {
        "pass": 0.7133,
        "vote": 0.54,
        "zvote_nontrans": 0.54,
        "wilson_pass_95": [
          0.6364,
          0.7797
        ],
        "wilson_vote_95": [
          0.4602,
          0.6178
        ],
        "team": [
          1,
          7,
          8,
          46
        ]
      },
      "greedy_submod": {
        "pass": 0.7067,
        "vote": 0.56,
        "zvote_nontrans": 0.5667,
        "wilson_pass_95": [
          0.6294,
          0.7736
        ],
        "wilson_vote_95": [
          0.48,
          0.637
        ],
        "team": [
          1,
          8,
          30,
          31
        ]
      },
      "topk_indiv": {
        "pass": 0.6533,
        "vote": 0.58,
        "zvote_nontrans": 0.58,
        "wilson_pass_95": [
          0.5742,
          0.7248
        ],
        "wilson_vote_95": [
          0.5,
          0.656
        ],
        "team": [
          6,
          8,
          42,
          45
        ]
      },
      "antithetic": {
        "pass": 0.6133,
        "vote": 0.4867,
        "zvote_nontrans": 0.4867,
        "wilson_pass_95": [
          0.5335,
          0.6875
        ],
        "wilson_vote_95": [
          0.408,
          0.566
        ],
        "team": [
          0,
          9,
          18,
          32
        ]
      },
      "ose_k4": {
        "pass": 0.6333,
        "vote": 0.46,
        "wilson_pass_95": [
          0.5538,
          0.7062
        ],
        "wilson_vote_95": [
          0.3822,
          0.5398
        ]
      },
      "ose_tuned_k4": {
        "source_best_key": "ose_t10",
        "pass": 0.6333,
        "vote": 0.5467
      },
      "remdm_k4": {
        "pass": 0.6733,
        "vote": 0.5467
      },
      "eb_sampler_k4": {
        "pass": 0.6667,
        "vote": 0.58
      }
    },
    "mcnemar_knee_vs": {
      "mo_unified_cv": {
        "pass": {
          "wins_a": 0,
          "wins_b": 0,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 0,
          "wins_b": 0,
          "p_value": 1.0
        }
      },
      "dpp": {
        "pass": {
          "wins_a": 2,
          "wins_b": 1,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 5,
          "wins_b": 4,
          "p_value": 1.0
        }
      },
      "greedy_submod": {
        "pass": {
          "wins_a": 12,
          "wins_b": 10,
          "p_value": 0.83181
        },
        "vote": {
          "wins_a": 9,
          "wins_b": 11,
          "p_value": 0.8238
        }
      },
      "topk_indiv": {
        "pass": {
          "wins_a": 13,
          "wins_b": 3,
          "p_value": 0.02127
        },
        "vote": {
          "wins_a": 6,
          "wins_b": 11,
          "p_value": 0.33231
        }
      },
      "antithetic": {
        "pass": {
          "wins_a": 23,
          "wins_b": 7,
          "p_value": 0.00522
        },
        "vote": {
          "wins_a": 14,
          "wins_b": 5,
          "p_value": 0.06357
        }
      },
      "ose_k4": {
        "pass": {
          "wins_a": 25,
          "wins_b": 12,
          "p_value": 0.04703
        },
        "vote": {
          "wins_a": 20,
          "wins_b": 7,
          "p_value": 0.01916
        }
      },
      "ose_tuned_k4": {
        "pass": {
          "wins_a": 20,
          "wins_b": 7,
          "p_value": 0.01916
        },
        "vote": {
          "wins_a": 13,
          "wins_b": 13,
          "p_value": 1.0
        }
      },
      "remdm_k4": {
        "pass": {
          "wins_a": 15,
          "wins_b": 8,
          "p_value": 0.21004
        },
        "vote": {
          "wins_a": 11,
          "wins_b": 11,
          "p_value": 1.0
        }
      },
      "eb_sampler_k4": {
        "pass": {
          "wins_a": 16,
          "wins_b": 8,
          "p_value": 0.15159
        },
        "vote": {
          "wins_a": 8,
          "wins_b": 13,
          "p_value": 0.38331
        }
      }
    }
  }
}
exec
/bin/bash -lc "rg -n 'mcnemar|wins_a|wins_b' output/paper_d2/v3_fp16/confirmatory_results.json | head -47; sed -n '480,507p' output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json; rg -n '"'^[ ]*def _candidate_countdown_exprs'"' -A16 src/pilots/idea_d/tasks.py" in /home/tuantb/gecco2027
 succeeded in 0ms:
148:    "mcnemar_knee_vs": {
151:          "wins_a": 0,
152:          "wins_b": 0,
156:          "wins_a": 0,
157:          "wins_b": 0,
163:          "wins_a": 3,
164:          "wins_b": 3,
168:          "wins_a": 3,
169:          "wins_b": 6,
175:          "wins_a": 3,
176:          "wins_b": 3,
180:          "wins_a": 3,
181:          "wins_b": 6,
187:          "wins_a": 13,
188:          "wins_b": 0,
192:          "wins_a": 7,
193:          "wins_b": 3,
199:          "wins_a": 12,
200:          "wins_b": 3,
204:          "wins_a": 11,
205:          "wins_b": 4,
211:          "wins_a": 20,
212:          "wins_b": 8,
216:          "wins_a": 25,
217:          "wins_b": 9,
223:          "wins_a": 12,
224:          "wins_b": 5,
228:          "wins_a": 13,
229:          "wins_b": 11,
235:          "wins_a": 12,
236:          "wins_b": 9,
240:          "wins_a": 12,
241:          "wins_b": 10,
247:          "wins_a": 10,
248:          "wins_b": 9,
252:          "wins_a": 13,
253:          "wins_b": 10,
405:    "mcnemar_knee_vs": {
408:          "wins_a": 0,
409:          "wins_b": 0,
413:          "wins_a": 0,
414:          "wins_b": 0,
420:          "wins_a": 2,
421:          "wins_b": 1,
425:          "wins_a": 5,
426:          "wins_b": 4,
432:          "wins_a": 12,
      "stratum_mode": 0,
      "stratum_prior": 4,
      "sig": 0.7872340425531915
    },
    {
      "policy_idx": 38,
      "policy_name": "rtl__margin__t00",
      "prior_name": "rtl",
      "score_mode": "margin",
      "order_temp": 0.0,
      "policy_seed": 2038,
      "stratum_mode": 1,
      "stratum_prior": 4,
      "sig": 0.8085106382978723
    },
    {
      "policy_idx": 39,
      "policy_name": "rtl__margin__t25",
      "prior_name": "rtl",
      "score_mode": "margin",
      "order_temp": 0.25,
      "policy_seed": 2039,
      "stratum_mode": 1,
      "stratum_prior": 4,
      "sig": 0.8297872340425532
    },
    {
      "policy_idx": 40,
180:def _candidate_countdown_exprs(text: str) -> list[str]:
181-    cands: list[str] = []
182-    seen: set[str] = set()
183-
184-    def _add(expr: str) -> None:
185-        e = expr.strip()
186-        if e and e not in seen:
187-            seen.add(e)
188-            cands.append(e)
189-
190-    for raw_line in text.splitlines():
191-        line = raw_line.strip()
192-        if not line:
193-            continue
194-        pieces = [line]
195-        if ":" in line:
196-            after = line.split(":", 1)[1].strip()

exec
/bin/bash -lc "sed -n '558,588p' output/paper_d2/banks_fp16/bank_dream_gsm8k_conf.json; sed -n '120,150p' src/pilots/idea_d/tasks.py; sed -n '190,209p' src/pilots/idea_d/tasks.py; rg 'START ' output/paper_d2/logs_fp16/pipeline_fp16.log | head -3" in /home/tuantb/gecco2027
 succeeded in 0ms:
      "stratum_prior": 5,
      "sig": 0.9361702127659575
    },
    {
      "policy_idx": 45,
      "policy_name": "edges_in__margin__t25",
      "prior_name": "edges_in",
      "score_mode": "margin",
      "order_temp": 0.25,
      "policy_seed": 2045,
      "stratum_mode": 1,
      "stratum_prior": 5,
      "sig": 0.9574468085106383
    },
    {
      "policy_idx": 46,
      "policy_name": "edges_in__neg_entropy__t00",
      "prior_name": "edges_in",
      "score_mode": "neg_entropy",
      "order_temp": 0.0,
      "policy_seed": 2046,
      "stratum_mode": 2,
      "stratum_prior": 5,
      "sig": 0.9787234042553191
    },
    {
      "policy_idx": 47,
      "policy_name": "edges_in__neg_entropy__t25",
      "prior_name": "edges_in",
      "score_mode": "neg_entropy",
      "order_temp": 0.25,
            cand = [d for row in grid_rows[start : start + 4] for d in row]
            if _is_valid_sudoku_4x4_cand(puz, cand):
                return True, cand
        return False, first_cand

    digits = [int(ch) for ch in re.findall(r"[1-4]", text)]
    if len(digits) < 16:
        return False, None
    cand = digits[-16:] if len(digits) > 16 else digits[:16]
    return _is_valid_sudoku_4x4_cand(puz, cand), cand


# ---------------------------------------------------------------------------
# Countdown (safe AST verifier — ZERO eval())
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _safe_eval_ast(node: ast.AST, used_numbers: list[int]) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body, used_numbers)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if not np.isfinite(val) or abs(val - round(val)) > 1e-9:
            raise ValueError("Only integer literals allowed")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pieces = [line]
        if ":" in line:
            after = line.split(":", 1)[1].strip()
            if after:
                pieces.append(after)
        for piece in pieces:
            _add(extract_expression(piece))
            if "=" in piece:
                lhs, rhs = piece.split("=", 1)
                _add(lhs)
                _add(rhs)
                _add(extract_expression(lhs))
                _add(extract_expression(rhs))
    _add(extract_expression(text))
    return cands

[START 18:01:48Z] llada/gsm8k/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_gsm8k_dev.log
[START 18:01:48Z] dream/gsm8k/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_dream_gsm8k_dev.log
[START 18:01:48Z] llada/gsm8k/confirmatory/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_gsm8k_confirmatory.log

exec
/bin/bash -lc "python3 -B -c 'import json,glob,collections
for f in sorted(glob.glob(\"output/paper_d2/banks_fp16/*json\")):
 b=json.load(open(f))
 a=[b,dict(ans_mat=b[\"ose_ans_mat\"],corr_mat=b[\"ose_corr_mat\"]),*b[\"extra_baselines\"].values()]
 n=c=0
 for i in range(50):
  d=collections.defaultdict(set)
  for t in a:
   for y,z in zip(t[\"ans_mat\"][i],t[\"corr_mat\"][i]): d[y].add(z)
  n+=any(len(s)>1 for s in d.values())
  c+=sum(len(s)>1 for s in d.values())
 print(f,n,c)
'" in /home/tuantb/gecco2027
 succeeded in 50ms:
output/paper_d2/banks_fp16/bank_dream_countdown3_conf.json 0 0
output/paper_d2/banks_fp16/bank_dream_countdown3_m48.json 0 0
output/paper_d2/banks_fp16/bank_dream_gsm8k_conf.json 0 0
output/paper_d2/banks_fp16/bank_dream_gsm8k_m48.json 0 0
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_conf.json 0 0
output/paper_d2/banks_fp16/bank_dream_sudoku_hard_m48.json 0 0
output/paper_d2/banks_fp16/bank_llada_countdown3_conf.json 0 0
output/paper_d2/banks_fp16/bank_llada_countdown3_m48.json 0 0
output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json 0 0
output/paper_d2/banks_fp16/bank_llada_gsm8k_m48.json 0 0
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_conf.json 0 0
output/paper_d2/banks_fp16/bank_llada_sudoku_hard_m48.json 0 0

exec
/bin/bash -lc "python3 -B -c \"import numpy, scipy;print(numpy.__version__,scipy.__version__)\"; head -90 src/pilots/idea_d/eval_mo_evoteam_v3.py; sed -n '85,96p' paper/main.tex; rg -n 'def .*vote|def .*metric' src/pilots/idea_d/evo_team.py" in /home/tuantb/gecco2027
 succeeded in 144ms:
2.3.4 1.16.3
"""GECCO 2027 v3 Unified Evaluation & Statistical Audit (5-Fold Unique CV, Nadeau-Bengio, Exact-PF, M=48, Confirmatory, INT8)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, spearmanr, t as student_t

from pilots.common.stats import (
    holm_bonferroni,
    hypervolume_2d,
    wilson_ci,
)

from .evo_team import (
    antithetic_factorial_team,
    best_k_indiv_team,
    dpp_k_team,
    encode_answer_matrix,
    greedy_diversity_team,
    marginal_balance_score,
    random_k_team,
    run_exact_pareto_enum,
    run_mo_evoteam_nsga2,
    run_random_pareto_search,
    run_scalarized_so_sweep,
    select_alpha_wrong_inner_cv,
    vectorized_team_metrics,
    zscore_conf_matrix,
)


def _hv2(pts: Sequence[tuple[float, float]]) -> float:
    if not pts:
        return 0.0
    arr = np.array([[-p, -v] for p, v in pts], dtype=np.float64)
    return float(hypervolume_2d(arr, ref_point=(0.0, 0.0)))


def piecewise_linear_ecm(target: float, ose_curve: dict[str, dict[str, float]], metric_key: str, base_k: int) -> float | str:
    """Exact piecewise-linear Effective Compute Multiplier vs OSE scaling curve (never rounds up)."""
    pts = sorted((int(ko), float(ose_curve[ko][metric_key])) for ko in ose_curve)
    if not pts:
        return "N/A"
    if target <= pts[0][1]:
        return round(pts[0][0] / float(base_k), 2)
    for (k0, v0), (k1, v1) in zip(pts[:-1], pts[1:]):
        if v0 <= target <= v1:
            if abs(v1 - v0) <= 1e-12:
                return round(k0 / float(base_k), 2)
            k_eq = k0 + (target - v0) * (k1 - k0) / (v1 - v0)
            return round(k_eq / float(base_k), 2)
    return f">{pts[-1][0] / float(base_k):.2f}x"


def nadeau_bengio_ttest(a: Sequence[float], b: Sequence[float], n_train: int, n_test: int) -> dict[str, float]:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for overlapping CV/split resamples."""
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    j = da.size
    mean_d = float(da.mean())
    if j < 2:
        return {"mean_diff": round(mean_d, 5), "t_stat": 0.0, "p_value": 1.0}
    s2 = float(np.var(da, ddof=1))
    var_corr = (1.0 / float(j) + float(n_test) / max(1.0, float(n_train))) * s2
    if var_corr <= 1e-18:
        return {"mean_diff": round(mean_d, 5), "t_stat": 0.0, "p_value": 1.0 if abs(mean_d) <= 1e-12 else 0.0}
    t_stat = mean_d / float(np.sqrt(var_corr))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=j - 1))
    return {"mean_diff": round(mean_d, 5), "t_stat": round(t_stat, 4), "p_value": round(p_val, 5)}


def _mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
    b_cnt = int(sum(1 for x, y in zip(a, b) if int(x) == 1 and int(y) == 0))
    c_cnt = int(sum(1 for x, y in zip(a, b) if int(x) == 0 and int(y) == 1))
    n_disc = b_cnt + c_cnt
    p = float(binomtest(min(b_cnt, c_cnt), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"wins_a": b_cnt, "wins_b": c_cnt, "p_value": round(p, 5)}


def _task_vectors(team: tuple[int, ...], corr: np.ndarray, aid: np.ndarray, conf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = int(corr.shape[0])
    if n == 0 or not team:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    idx = list(team)

Our benchmark extracts unquantized \textbf{FP16} policy banks on an NVIDIA B200 ($\mathrm{NaN}{=}0$, $bs{=}32$, $4/4$ exact text parity vs.\ $bs{=}1$) over $N{=}50$ dev tasks/domain on $4{\times}4$ \textsc{Sudoku-Hard} ($9$ blanks, $L{=}64, T{=}20$, $k_t{\approx}3.2$/step), \textsc{Countdown-3} ($L{=}64, T{=}20$, safe-AST verifier), and \textsc{GSM8K} ($L{=}128, T{=}32$, \texttt{\#\#\#\# <num>}), plus $N{=}50$/domain strictly disjoint confirmatory tasks ($0\%$ prompt overlap) on frozen \texttt{LLaDA-8B-Instruct} and \texttt{Dream-v0-Instruct-7B}. Exact rollout accounting totals \textbf{45,600}: $6$ dev banks $\times 50 \times (48\text{ pol}{+}12\text{ \OSE{}}{+}12\text{ \OSE{} temp}{+}4\text{ ReMDM}{+}4\text{ EB}){=}24{,}000$ plus $6$ confirmatory banks $\times 50 \times (48{+}4{+}12{+}4{+}4){=}21{,}600$.

\begin{figure*}[t]
    \centering
    \includegraphics[width=0.98\textwidth]{figures/fig1_order_landscape.pdf}
    \caption{(a) Unquantized FP16 accuracy of all $M{=}24$ full-factorial unmasking policies across both frozen dLLMs and all three domains (sorted by mean accuracy). Red border highlights \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}, scoring $0.80$ on LLaDA $4{\times}4$ Sudoku yet $0.00$ on Dream. (b) Conditional wrong-answer collision probability $P(\hat{y}_a{=}\hat{y}_b \mid \text{both wrong \& valid})$ on LLaDA FP16 (range $0.030$--$0.803$, mean $0.232$).}
    \label{fig:landscape}
\end{figure*}

\subsection{Policy Sensitivity, \OSE{} Temp Inversion, and Collisions}
Table~\ref{tab:main_effects} and Figure~\ref{fig:landscape}(a) summarize FP16 factorial main effects on $M{=}24$ ($4$ priors $\times$ $3$ scoring rules $\times$ $2$ Gumbel temperatures). No single factor wins everywhere: \texttt{ltr} leads GSM8K ($0.52/0.41$) yet trails on LLaDA Sudoku ($0.35$); \texttt{second\_half} leads both backbones on Sudoku ($0.67/0.68$) yet drops to $0.35/0.32$ on GSM8K; \texttt{center\_out} collapses to $0.06$ on Dream Sudoku (\texttt{center\_out}/\texttt{margin}/\texttt{t0}: $0.000$ vs.\ $0.800$ on LLaDA); and $\tau{=}0.25$ cuts LLaDA Sudoku by $-29\,\mathrm{pp}$ ($0.67{\to}0.38$) while raising Dream Countdown-3 ($0.12{\to}0.17$). Within LLaDA, all cross-domain Spearman correlations are null ($\rho\in[0.029,0.256]$, $p{>}0.22$); within Dream, Countdown-3 is null/negative vs.\ Sudoku ($\rho{=}-0.003, p{=}0.987$) and GSM8K ($\rho{=}-0.184, p{=}0.390$), while Sudoku--GSM8K is moderate ($\rho{=}0.530, p{=}0.008$). Between backbones, $\rho{=}0.515$ ($p{=}0.010$) on Sudoku, $-0.273$ ($p{=}0.196$) on Countdown-3, and $0.498$ ($p{=}0.013$) on GSM8K (combined $M{=}24$: $\rho{=}0.506, p{=}0.012$; $M{=}48$: $\rho{=}0.616, p{<}0.001$). Even \OSE{} exhibits \emph{temperature inversion} on $\mathrm{Pass}@4$ ($K{=}4$): on \textsc{Sudoku-Hard}, $\tau{=}0.10/0.35/0.50$ gives $0.92/0.78/0.62$ (LLaDA) and $0.88/0.94/0.52$ (Dream), whereas on \textsc{Countdown-3} it reverses to $0.42/0.56/0.56$ (LLaDA) and $0.24/0.26/0.38$ (Dream); GSM8K stays flat ($0.62/0.66/0.68$ and $0.66/0.58/0.54$).
144:def run_evoteam_subset_ea(
366:def plurality_vote_metrics(
576:def vectorized_team_metrics(
730:def run_mo_evoteam_nsga2(

exec
/bin/bash -lc "rg -n 'def encode_answer_matrix' src/pilots/idea_d/evo_team.py -A20; rg 'def .*bank' src/pilots/idea_d/eval_mo_evoteam_v3.py" in /home/tuantb/gecco2027
 succeeded in 0ms:
543:def encode_answer_matrix(ans_mat: Sequence[Sequence[str]]) -> np.ndarray:
544-    """Encode per-task canonical answer strings into compact (N, M) int32 IDs (-1 for __INVALID__)."""
545-    n_tasks = len(ans_mat)
546-    if n_tasks == 0:
547-        return np.zeros((0, 0), dtype=np.int32)
548-    n_pol = len(ans_mat[0])
549-    out = np.full((n_tasks, n_pol), -1, dtype=np.int32)
550-    for i in range(n_tasks):
551-        row = ans_mat[i]
552-        mapping: dict[str, int] = {}
553-        nxt = 0
554-        for j in range(n_pol):
555-            ans = row[j]
556-            if ans == "__INVALID__":
557-                continue
558-            cid = mapping.get(ans)
559-            if cid is None:
560-                cid = nxt
561-                mapping[ans] = nxt
562-                nxt += 1
563-            out[i, j] = cid
def _load_banks_by_suffix(banks_dir: Path, model_tag: str, domains: Sequence[str], suffix: str = "") -> dict[str, dict[str, Any]]:
def _concat_banks(banks: dict[str, dict[str, Any]], domains: Sequence[str]) -> dict[str, Any]:
def _slice_bank_policies(bank: dict[str, Any], m_keep: int) -> dict[str, Any]:
def evaluate_quantization_audit(banks_dir: Path, models: Sequence[str], domains: Sequence[str]) -> dict[str, Any]:

exec
/bin/bash -lc "python3 -B -c '
import sys, json,time,numpy as np,itertools
sys.path.insert(0,\"src\")
from pilots.idea_d.eval_mo_evoteam_v3 import _task_vectors,encode_answer_matrix
T=np.asarray(list(itertools.combinations(range(48),4)))
for model in [\"llada\",\"dream\"]:
 def data(s):
  bs=[json.load(open(\"output/paper_d2/banks_fp16/bank_\"+model+\"_\"+d+\"_\"+s+\".json\")) for d in (\"sudoku_hard\",\"countdown3\",\"gsm8k\")]
  return [np.concatenate([encode_answer_matrix(b[k]) if k==\"ans_mat\" else np.asarray(b[k]) for b in bs]) for k in (\"corr_mat\",\"ans_mat\",\"conf_mat\")]
 C,A,F=data(\"m48\")
 test=data(\"conf\")
 start=time.monotonic()
 R=np.zeros((len(T),3,2),dtype=int)
 for l in range(0,len(T),4096):
  t=T[l:l+4096]
  a=A.T[t];f=F.T[t];c=C.T[t]
  valid=a>=0
  cnt=np.zeros_like(a);conf=np.zeros_like(f)
  for i in range(4):
   eq=(a==a[:,i:i+1,:])&valid
   cnt[:,i,:]=eq.sum(axis=1)
   conf[:,i,:]=(eq*f).sum(axis=1)-i*1e-12
  win=np.where((cnt==cnt.max(axis=1,keepdims=True))&valid,conf,-1e18).argmax(axis=1)
  v=np.take_along_axis(c,win[:,None,:],axis=1)[:,0,:]*valid.any(axis=1)
  R[l:l+len(t)]=np.stack([c.max(axis=1),v],axis=2).reshape(len(t),3,50,2).sum(axis=2)
 print(model, len(T), time.monotonic()-start)
 def pick(r): return np.argmax(1000*r[:,1]+r[:,0])
 def score(t):return np.array(_task_vectors(t,*test)).reshape(2,3,50).sum(axis=2).T
 i=pick(R.sum(axis=1))
 print(\"global\",T[i],R[i].sum(axis=0), score(T[i]).sum(axis=0))
 js=[pick(R[:,d,:]) for d in range(3)]
 print(\"domain\",T[js],R[js,range(3)].sum(axis=0),sum(score(T[j])[d] for d,j in enumerate(js)))
 print(\"pass best\",R.sum(axis=1)[:,0].max())
 for j in [0,i,*js]: assert (R[j].sum(axis=0)==np.array(_task_vectors(T[j],C,A,F)).sum(axis=1)).all()
'" in /home/tuantb/gecco2027
 exited 1 in 1489ms:
Traceback (most recent call last):
  File "<string>", line 4, in <module>
    from pilots.idea_d.eval_mo_evoteam_v3 import _task_vectors,encode_answer_matrix
  File "/home/tuantb/gecco2027/src/pilots/idea_d/eval_mo_evoteam_v3.py", line 15, in <module>
    from pilots.common.stats import (
    ...<3 lines>...
    )
  File "/home/tuantb/gecco2027/src/pilots/common/__init__.py", line 4, in <module>
    from .repro import (
    ...<6 lines>...
    )
  File "/home/tuantb/gecco2027/src/pilots/common/repro.py", line 17, in <module>
    import torch
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/__init__.py", line 2108, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/functional.py", line 7, in <module>
    import torch.nn.functional as F
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
    ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/nn/modules/module.py", line 29, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
    ...<5 lines>...
    )
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
    ...<5 lines>...
    )
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/dataloader.py", line 21, in <module>
    import torch.utils.data.graph_settings
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
    ...<2 lines>...
    )
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
    ...<2 lines>...
    )
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/data/datapipes/datapipe.py", line 16, in <module>
    dill = import_dill()
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/torch/utils/_import_utils.py", line 36, in import_dill
    import dill
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
    ...<2 lines>...
    )
  File "/home/tuantb/miniconda3/lib/python3.13/site-packages/dill/session.py", line 25, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
                               ~~~~~~~~~~~~~~~~~~~^^
  File "/home/tuantb/miniconda3/lib/python3.13/tempfile.py", line 316, in gettempdir
    return _os.fsdecode(_gettempdir())
                        ~~~~~~~~~~~^^
  File "/home/tuantb/miniconda3/lib/python3.13/tempfile.py", line 309, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/home/tuantb/miniconda3/lib/python3.13/tempfile.py", line 224, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
                            "No usable temporary directory found in %s" %
                            dirlist)
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/home/tuantb/gecco2027']

codex
The saved settings confirm that the ReMDM budget is zero throughout. I also found that the entropy rule differs from published EB-Sampler. I’m now enumerating all 194,580 four-member teams on the existing development banks to check how much room a simple domain router leaves for evolution.
exec
/bin/bash -lc "python3 -B -c '
import sys, json,time,numpy as np,itertools
sys.path.insert(0,\"src\")
from pilots.idea_d.eval_mo_evoteam_v3 import _task_vectors,encode_answer_matrix
T=np.asarray(list(itertools.combinations(range(48),4)))
for model in [\"llada\",\"dream\"]:
 def data(s):
  bs=[json.load(open(\"output/paper_d2/banks_fp16/bank_\"+model+\"_\"+d+\"_\"+s+\".json\")) for d in (\"sudoku_hard\",\"countdown3\",\"gsm8k\")]
  return [np.concatenate([encode_answer_matrix(b[k]) if k==\"ans_mat\" else np.asarray(b[k]) for b in bs]) for k in (\"corr_mat\",\"ans_mat\",\"conf_mat\")]
 C,A,F=data(\"m48\")
 test=data(\"conf\")
 start=time.monotonic()
 R=np.zeros((len(T),3,2),dtype=int)
 for l in range(0,len(T),4096):
  t=T[l:l+4096]
  a=A.T[t];f=F.T[t];c=C.T[t]
  valid=a>=0
  cnt=np.zeros_like(a);conf=np.zeros_like(f)
  for i in range(4):
   eq=(a==a[:,i:i+1,:])&valid
   cnt[:,i,:]=eq.sum(axis=1)
   conf[:,i,:]=(eq*f).sum(axis=1)-i*1e-12
  win=np.where((cnt==cnt.max(axis=1,keepdims=True))&valid,conf,-1e18).argmax(axis=1)
  v=np.take_along_axis(c,win[:,None,:],axis=1)[:,0,:]*valid.any(axis=1)
  R[l:l+len(t)]=np.stack([c.max(axis=1),v],axis=2).reshape(len(t),3,50,2).sum(axis=2)
 print(model, len(T), time.monotonic()-start)
 def pick(r): return np.argmax(1000*r[:,1]+r[:,0])
 def score(t):return np.array(_task_vectors(t,*test)).reshape(2,3,50).sum(axis=2).T
 i=pick(R.sum(axis=1))
 print(\"global\",T[i],R[i].sum(axis=0), score(T[i]).sum(axis=0))
 js=[pick(R[:,d,:]) for d in range(3)]
 print(\"domain\",T[js],R[js,range(3)].sum(axis=0),sum(score(T[j])[d] for d,j in enumerate(js)))
 print(\"pass best\",R.sum(axis=1)[:,0].max())
 for j in [0,i,*js]: assert (R[j].sum(axis=0)==np.array(_task_vectors(T[j],C,A,F)).sum(axis=1)).all()
'" in /home/tuantb/gecco2027
 exited 1 in 8021ms:
Traceback (most recent call last):
  File "<string>", line 30, in <module>
    print("global",T[i],R[i].sum(axis=0), score(T[i]).sum(axis=0))
                                          ~~~~~^^^^^^
  File "<string>", line 28, in score
    def score(t):return np.array(_task_vectors(t,*test)).reshape(2,3,50).sum(axis=2).T
                                 ~~~~~~~~~~~~~^^^^^^^^^
  File "/home/tuantb/gecco2027/src/pilots/idea_d/eval_mo_evoteam_v3.py", line 88, in _task_vectors
    if n == 0 or not team:
                     ^^^^
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
llada 194580 5.591968583059497

exec
/bin/bash -lc "python3 -B -c '
import sys, json,time,numpy as np,itertools
sys.path.insert(0,\"src\")
from pilots.idea_d.eval_mo_evoteam_v3 import _task_vectors,encode_answer_matrix
T=np.asarray(list(itertools.combinations(range(48),4)))
for model in [\"llada\",\"dream\"]:
 def data(s):
  bs=[json.load(open(\"output/paper_d2/banks_fp16/bank_\"+model+\"_\"+d+\"_\"+s+\".json\")) for d in (\"sudoku_hard\",\"countdown3\",\"gsm8k\")]
  return [np.concatenate([encode_answer_matrix(b[k]) if k==\"ans_mat\" else np.asarray(b[k]) for b in bs]) for k in (\"corr_mat\",\"ans_mat\",\"conf_mat\")]
 C,A,F=data(\"m48\")
 test=data(\"conf\")
 start=time.monotonic()
 R=np.zeros((len(T),3,2),dtype=int)
 for l in range(0,len(T),4096):
  t=T[l:l+4096]
  a=A.T[t];f=F.T[t];c=C.T[t]
  valid=a>=0
  cnt=np.zeros_like(a);conf=np.zeros_like(f)
  for i in range(4):
   eq=(a==a[:,i:i+1,:])&valid
   cnt[:,i,:]=eq.sum(axis=1)
   conf[:,i,:]=(eq*f).sum(axis=1)-i*1e-12
  win=np.where((cnt==cnt.max(axis=1,keepdims=True))&valid,conf,-1e18).argmax(axis=1)
  v=np.take_along_axis(c,win[:,None,:],axis=1)[:,0,:]*valid.any(axis=1)
  R[l:l+len(t)]=np.stack([c.max(axis=1),v],axis=2).reshape(len(t),3,50,2).sum(axis=2)
 print(model, len(T), time.monotonic()-start)
 def pick(r): return np.argmax(1000*r[:,1]+r[:,0])
 def score(t):return np.array(_task_vectors(tuple(t),*test)).reshape(2,3,50).sum(axis=2).T
 i=pick(R.sum(axis=1))
 print(\"global\",T[i],R[i].sum(axis=0), score(T[i]).sum(axis=0))
 js=[pick(R[:,d,:]) for d in range(3)]
 print(\"domain\",T[js],R[js,range(3)].sum(axis=0),sum(score(T[j])[d] for d,j in enumerate(js)))
 print(\"pass best\",R.sum(axis=1)[:,0].max())
 for j in [0,i,*js]: assert (R[j].sum(axis=0)==np.array(_task_vectors(tuple(T[j]),C,A,F)).sum(axis=1)).all()
'" in /home/tuantb/gecco2027
exec
/bin/bash -lc "python3 -B -c 'from scipy.stats import norm
for m in (4,8):
 z=norm.ppf(1-.01/(2*m))
 print(m,z)
 for q in (.15,.2,.25,.3):
  print(q,[(n,round(100*(z+norm.ppf(.8))*(q/n)**.5,2)) for n in (1600,1100,400)],[(d,round(q*((z+norm.ppf(.8))/d)**2,2)) for d in (.05,.03,.02,.01)])'
" in /home/tuantb/gecco2027
 succeeded in 728ms:
4 3.023341439739154
0.15 [(1600, np.float64(3.74)), (1100, np.float64(4.51)), (400, np.float64(7.48))] [(0.05, np.float64(896.28)), (0.03, np.float64(2489.66)), (0.02, np.float64(5601.73)), (0.01, np.float64(22406.9))]
0.2 [(1600, np.float64(4.32)), (1100, np.float64(5.21)), (400, np.float64(8.64))] [(0.05, np.float64(1195.03)), (0.03, np.float64(3319.54)), (0.02, np.float64(7468.97)), (0.01, np.float64(29875.87))]
0.25 [(1600, np.float64(4.83)), (1100, np.float64(5.83)), (400, np.float64(9.66))] [(0.05, np.float64(1493.79)), (0.03, np.float64(4149.43)), (0.02, np.float64(9336.21)), (0.01, np.float64(37344.84))]
0.3 [(1600, np.float64(5.29)), (1100, np.float64(6.38)), (400, np.float64(10.58))] [(0.05, np.float64(1792.55)), (0.03, np.float64(4979.31)), (0.02, np.float64(11203.45)), (0.01, np.float64(44813.81))]
8 3.2272184259631627
0.15 [(1600, np.float64(3.94)), (1100, np.float64(4.75)), (400, np.float64(7.88))] [(0.05, np.float64(993.33)), (0.03, np.float64(2759.24)), (0.02, np.float64(6208.3)), (0.01, np.float64(24833.18))]
0.2 [(1600, np.float64(4.55)), (1100, np.float64(5.49)), (400, np.float64(9.1))] [(0.05, np.float64(1324.44)), (0.03, np.float64(3678.99)), (0.02, np.float64(8277.73)), (0.01, np.float64(33110.91))]
0.25 [(1600, np.float64(5.09)), (1100, np.float64(6.13)), (400, np.float64(10.17))] [(0.05, np.float64(1655.55)), (0.03, np.float64(4598.74)), (0.02, np.float64(10347.16)), (0.01, np.float64(41388.64))]
0.3 [(1600, np.float64(5.57)), (1100, np.float64(6.72)), (400, np.float64(11.14))] [(0.05, np.float64(1986.65)), (0.03, np.float64(5518.49)), (0.02, np.float64(12416.59)), (0.01, np.float64(49666.37))]

 succeeded in 13636ms:
llada 194580 5.577175710001029
global [ 0 11 27 28] [111 101] [117 102]
domain [[ 2 12 37 39]
 [11 25 33 37]
 [ 8  9 10 16]] [120 112] [114 100]
pass best 118
dream 194580 5.577750946045853
global [ 8 10 15 41] [97 89] [101  85]
domain [[ 2 19 42 47]
 [ 2 17 31 46]
 [ 3 10 15 30]] [117 106] [111  79]
pass best 113

web search: 
web search: "stratified" "pass@k" stratified sampling decoding sampling without replacement stratification prefix uniform LLM theoretical 2026 arxiv stratified policies sort variance ...
exec
/bin/bash -lc "nl -ba src/pilots/idea_d/dllm_backend.py | sed -n '326,339p;513,522p;551,558p;648,666p'; cat output/paper_d2/logs_fp16/job_dream_gsm8k_dev.log | tail -5; rg 'Dream-v0' scripts/run_b200_gecco_mps.sh | head" in /home/tuantb/gecco2027
 succeeded in 0ms:
   326	                        score, pred_conf, pred_ids = self._compute_token_scores(probs, score_mode=modes[b])
   327	                        score = score.clone()
   328	                        if bias_tensors[b] is not None:
   329	                            score = score + bias_tensors[b]
   330	                        ot = float(order_temps[b])
   331	                        if ot > 0.0:
   332	                            u = np.clip(rngs[b].random(gen_len), 1e-6, 1.0 - 1e-6)
   333	                            gumbel = -np.log(-np.log(u))
   334	                            score = score + torch.tensor(ot * gumbel, dtype=score.dtype, device=self.device)
   335	
   336	                        score = score.masked_fill(~mask_bool[b], -1e9)
   337	                        k_take = min(schedules[b][step_idx], int(mask_bool[b].sum().item()))
   338	                        if k_take <= 0:
   339	                            continue
   513	            with torch.inference_mode():
   514	                for s in range(s_eff):
   515	                    if 1 <= s <= s_eff - 2 and remask_frac > 0.0:
   516	                        for b in range(bsz):
   517	                            unm_idx = np.flatnonzero(~mask_bool[b].cpu().numpy())
   518	                            if unm_idx.size == 0:
   519	                                continue
   520	                            max_rm = max(0, (s_eff - s) - int(mask_bool[b].sum().item()))
   521	                            n_rm = min(max(1, int(round(remask_frac * unm_idx.size))), max_rm, int(unm_idx.size))
   522	                            if n_rm <= 0:
   551	                        rem = int(mask_bool[b].sum().item())
   552	                        if rem <= 0:
   553	                            continue
   554	                        k_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
   555	                        sel = torch.topk(scores[b], k=min(k_take, rem)).indices
   556	                        for idx_t in sel:
   557	                            idx = int(idx_t.item())
   558	                            seqs[b, p_len + idx] = pred_ids[b, idx]
   648	                        scores = scores + torch.tensor(np.stack(g_rows, axis=0), dtype=scores.dtype, device=self.device)
   649	                    scores = scores.masked_fill(~mask_bool, -1e9)
   650	                    rem_steps = s_eff - s
   651	                    for b in range(bsz):
   652	                        rem = int(mask_bool[b].sum().item())
   653	                        if rem <= 0:
   654	                            continue
   655	                        per_b_nfe[b] += 1
   656	                        min_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
   657	                        sorted_idx = torch.argsort(scores[b], descending=True)[:rem]
   658	                        ent_vals = ent[b, sorted_idx].cpu().numpy()
   659	                        cum = 0.0
   660	                        k_eb = 0
   661	                        for ev in ent_vals:
   662	                            if k_eb >= min_take and cum + float(ev) > float(gamma):
   663	                                break
   664	                            cum += float(ev)
   665	                            k_eb += 1
   666	                        k_take = min(rem, max(min_take, k_eb))
[EXTRACT dream/gsm8k/dev/extended48/fp16] 35/50 pol_mean=0.352 ose_mean=0.360 oracle=0.829 nan=0 hits=0 live=2800 elapsed=2104s eta=902s
[EXTRACT dream/gsm8k/dev/extended48/fp16] 40/50 pol_mean=0.357 ose_mean=0.352 oracle=0.850 nan=0 hits=0 live=3200 elapsed=2320s eta=580s
[EXTRACT dream/gsm8k/dev/extended48/fp16] 45/50 pol_mean=0.346 ose_mean=0.348 oracle=0.867 nan=0 hits=0 live=3600 elapsed=2600s eta=289s
[EXTRACT dream/gsm8k/dev/extended48/fp16] 50/50 pol_mean=0.333 ose_mean=0.332 oracle=0.880 nan=0 hits=0 live=4000 elapsed=2863s eta=0s
WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_dream_gsm8k_m48.json | pol_mean=0.3329 ose_mean=0.3317 oracle=0.8800 nan=0 hits=0 live=4000 wall_s=2863.0
    if [[ -f "${MODELS_DIR}/Dream-v0-Instruct-7B/config.json" ]]; then
        DREAM_MODEL="${MODELS_DIR}/Dream-v0-Instruct-7B"
        DREAM_MODEL="Dream-org/Dream-v0-Instruct-7B"

exec
/bin/bash -lc "rg '\"policy_name\"' output/paper_d2/banks_fp16/bank_llada_gsm8k_conf.json | head -48; rg 'STAGE 3|START|OK    ' output/paper_d2/logs_fp16/pipeline_fp16.log | head -13" in /home/tuantb/gecco2027
 succeeded in 6ms:
      "policy_name": "uniform__confidence__t00",
      "policy_name": "uniform__confidence__t25",
      "policy_name": "uniform__margin__t00",
      "policy_name": "uniform__margin__t25",
      "policy_name": "uniform__neg_entropy__t00",
      "policy_name": "uniform__neg_entropy__t25",
      "policy_name": "ltr__confidence__t00",
      "policy_name": "ltr__confidence__t25",
      "policy_name": "ltr__margin__t00",
      "policy_name": "ltr__margin__t25",
      "policy_name": "ltr__neg_entropy__t00",
      "policy_name": "ltr__neg_entropy__t25",
      "policy_name": "center_out__confidence__t00",
      "policy_name": "center_out__confidence__t25",
      "policy_name": "center_out__margin__t00",
      "policy_name": "center_out__margin__t25",
      "policy_name": "center_out__neg_entropy__t00",
      "policy_name": "center_out__neg_entropy__t25",
      "policy_name": "second_half__confidence__t00",
      "policy_name": "second_half__confidence__t25",
      "policy_name": "second_half__margin__t00",
      "policy_name": "second_half__margin__t25",
      "policy_name": "second_half__neg_entropy__t00",
      "policy_name": "second_half__neg_entropy__t25",
      "policy_name": "uniform__confidence__t40",
      "policy_name": "uniform__margin__t40",
      "policy_name": "uniform__neg_entropy__t40",
      "policy_name": "ltr__confidence__t40",
      "policy_name": "ltr__margin__t40",
      "policy_name": "ltr__neg_entropy__t40",
      "policy_name": "center_out__confidence__t40",
      "policy_name": "center_out__margin__t40",
      "policy_name": "center_out__neg_entropy__t40",
      "policy_name": "second_half__confidence__t40",
      "policy_name": "second_half__margin__t40",
      "policy_name": "second_half__neg_entropy__t40",
      "policy_name": "rtl__confidence__t00",
      "policy_name": "rtl__confidence__t25",
      "policy_name": "rtl__margin__t00",
      "policy_name": "rtl__margin__t25",
      "policy_name": "rtl__neg_entropy__t00",
      "policy_name": "rtl__neg_entropy__t25",
      "policy_name": "edges_in__confidence__t00",
      "policy_name": "edges_in__confidence__t25",
      "policy_name": "edges_in__margin__t00",
      "policy_name": "edges_in__margin__t25",
      "policy_name": "edges_in__neg_entropy__t00",
      "policy_name": "edges_in__neg_entropy__t25",
=== STAGE 3: Launching 12 Plan-B Jobs (MAX_WORKERS=6) ===
[START 18:01:48Z] llada/gsm8k/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_gsm8k_dev.log
[START 18:01:48Z] dream/gsm8k/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_dream_gsm8k_dev.log
[START 18:01:48Z] llada/gsm8k/confirmatory/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_gsm8k_confirmatory.log
[START 18:01:48Z] dream/gsm8k/confirmatory/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_dream_gsm8k_confirmatory.log
[START 18:01:48Z] llada/sudoku_hard/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_sudoku_hard_dev.log
[START 18:01:48Z] dream/sudoku_hard/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_dream_sudoku_hard_dev.log
[OK    18:33:10Z] dream/sudoku_hard/dev: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_dream_sudoku_hard_m48.json | pol_mean=0.3646 ose_mean=0.3117 oracle=1.0000 nan=0 hits=0 live=4000 wall_s=1844.2
[START 18:33:10Z] llada/sudoku_hard/confirmatory/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_sudoku_hard_confirmatory.log
[OK    18:34:37Z] llada/sudoku_hard/dev: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_llada_sudoku_hard_m48.json | pol_mean=0.4375 ose_mean=0.3033 oracle=0.9800 nan=0 hits=0 live=4000 wall_s=1957.5
[START 18:34:37Z] dream/sudoku_hard/confirmatory/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_dream_sudoku_hard_confirmatory.log
[OK    18:47:52Z] dream/gsm8k/confirmatory: WROTE /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/banks_fp16/bank_dream_gsm8k_conf.json | pol_mean=0.4150 ose_mean=0.3950 oracle=0.9200 nan=0 hits=0 live=3600 wall_s=2737.6
[START 18:47:52Z] llada/countdown3/dev/extended48 (fp16, bs=32) -> /workspace/storage-shared/nlp/users/phuctd8/temp/gecco2027-main/output/paper_d2/logs_fp16/job_llada_countdown3_dev.log

codex
The exhaustive scan took about 5.6 CPU seconds per model. One global team beat the reported NSGA-II knee on Vote@4 for both models. Separate teams per domain fit development better and scored worse on the old holdout. That makes within-domain prediction the first test I’d require of a learned router.
exec
/bin/bash -lc "rg -n 'seed|order_temp' src/pilots/idea_d/dllm_backend.py | head -33; rg -n 'def _.*score|smooth_vote' src/pilots/idea_d/evo_team.py | head -15; cat output/paper_d2/v3_fp16/confirmatory_results.json | tail -108" in /home/tuantb/gecco2027
 succeeded in 0ms:
176:        order_temp: float,
177:        seed: int,
182:        rng = np.random.default_rng(seed)
225:                    if order_temp > 0.0:
228:                        score = score + torch.tensor(order_temp * gumbel, dtype=score.dtype, device=self.device)
258:        order_temps: Sequence[float],
259:        seeds: Sequence[int],
272:        rngs = [np.random.default_rng(int(s)) for s in seeds]
330:                        ot = float(order_temps[b])
367:        order_temp: float = 0.0,
368:        seed: int = 0,
376:            p_ids, canvas, m, steps=steps, order_temp=order_temp, seed=seed,
387:        order_temps: Sequence[float] | None = None,
388:        seeds: Sequence[int] | None = None,
394:            (len(seq) for seq in (seeds, order_temps, order_biases, score_modes) if seq is not None),
399:        ots = list(order_temps) if order_temps is not None else [0.0] * n
400:        sds = list(seeds) if seeds is not None else list(range(n))
413:                order_temps=ots[start:end],
414:                seeds=sds[start:end],
429:        order_temp: float = 0.0,
430:        seed: int = 0,
440:            prompt_ids, c_ids, m_arr, steps=repair_steps, order_temp=order_temp, seed=seed,
450:        order_temps: Sequence[float] | None = None,
451:        seeds: Sequence[int] | None = None,
459:        ots = list(order_temps) if order_temps is not None else [0.0] * n
460:        sds = list(seeds) if seeds is not None else list(range(n))
479:                order_temps=ots[start:end],
480:                seeds=sds[start:end],
491:        seeds: Sequence[int],
493:        order_temp: float = 0.10,
497:        bsz = len(seeds)
502:        rngs = [np.random.default_rng(int(sd)) for sd in seeds]
542:                    if order_temp > 0.0:
590:            "smooth_vote_at_k": 0.0,
631:    smooth_vote_k = float(np.mean(np.where(n_tied > 0, ok_tied / np.maximum(1, n_tied), 0.0)))
643:        "smooth_vote_at_k": smooth_vote_k,
742:    use_smooth_vote: bool = True,
797:        f2 = vm["smooth_vote_at_k"] if use_smooth_vote else vm["vote_at_k"]
982:    use_smooth_vote: bool = True,
1009:        f2 = vm["smooth_vote_at_k"] if use_smooth_vote else vm["vote_at_k"]
1062:                use_f3=True, use_soft_pass=True, use_smooth_vote=True,
1101:            val = (vm["soft_pass_at_k"], vm["smooth_vote_at_k"])
1196:        objs_min[i, 1] = -vm["smooth_vote_at_k"]
          "wins_b": 0,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 0,
          "wins_b": 0,
          "p_value": 1.0
        }
      },
      "dpp": {
        "pass": {
          "wins_a": 2,
          "wins_b": 1,
          "p_value": 1.0
        },
        "vote": {
          "wins_a": 5,
          "wins_b": 4,
          "p_value": 1.0
        }
      },
      "greedy_submod": {
        "pass": {
          "wins_a": 12,
          "wins_b": 10,
          "p_value": 0.83181
        },
        "vote": {
          "wins_a": 9,
          "wins_b": 11,
          "p_value": 0.8238
        }
      },
      "topk_indiv": {
        "pass": {
          "wins_a": 13,
          "wins_b": 3,
          "p_value": 0.02127
        },
        "vote": {
          "wins_a": 6,
          "wins_b": 11,
          "p_value": 0.33231
        }
      },
      "antithetic": {
        "pass": {
          "wins_a": 23,
          "wins_b": 7,
          "p_value": 0.00522
        },
        "vote": {
          "wins_a": 14,
          "wins_b": 5,
          "p_value": 0.06357
        }
      },
      "ose_k4": {
        "pass": {
          "wins_a": 25,
          "wins_b": 12,
          "p_value": 0.04703
        },
        "vote": {
          "wins_a": 20,
          "wins_b": 7,
          "p_value": 0.01916
        }
      },
      "ose_tuned_k4": {
        "pass": {
          "wins_a": 20,
          "wins_b": 7,
          "p_value": 0.01916
        },
        "vote": {
          "wins_a": 13,
          "wins_b": 13,
          "p_value": 1.0
        }
      },
      "remdm_k4": {
        "pass": {
          "wins_a": 15,
          "wins_b": 8,
          "p_value": 0.21004
        },
        "vote": {
          "wins_a": 11,
          "wins_b": 11,
          "p_value": 1.0
        }
      },
      "eb_sampler_k4": {
        "pass": {
          "wins_a": 16,
          "wins_b": 8,
          "p_value": 0.15159
        },
        "vote": {
          "wins_a": 8,
          "wins_b": 13,
          "p_value": 0.38331
        }
      }
    }
  }
}
codex
# Astra 6.3 — Round 1 strategy verdict

**My recommendation is D4 + a tightly constrained D2 for GECCO, and a new D5 based on marginal-preserving stratified diffusion sampling for the A* paper.**

I would currently score the scientific contribution **5.5–6.5/10**, pending correction of three baseline implementation problems I discovered during this review. The reported 8.50/10 is a venue-fit score. It provides little evidence about acceptance probability.

I read the [context brief](docs/debates/context_brief.md), [Round-2 meta-review](docs/reviews/ROUND2_META_REVIEW.md), manuscript, evaluation code and saved FP16 results. I also performed an additional exhaustive CPU experiment using the existing banks.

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
tokens used
95,701
# Astra 6.3 — Round 1 strategy verdict

**My recommendation is D4 + a tightly constrained D2 for GECCO, and a new D5 based on marginal-preserving stratified diffusion sampling for the A* paper.**

I would currently score the scientific contribution **5.5–6.5/10**, pending correction of three baseline implementation problems I discovered during this review. The reported 8.50/10 is a venue-fit score. It provides little evidence about acceptance probability.

I read the [context brief](docs/debates/context_brief.md), [Round-2 meta-review](docs/reviews/ROUND2_META_REVIEW.md), manuscript, evaluation code and saved FP16 results. I also performed an additional exhaustive CPU experiment using the existing banks.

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
