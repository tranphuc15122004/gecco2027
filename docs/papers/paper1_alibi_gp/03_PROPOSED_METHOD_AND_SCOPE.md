# Paper 1 (`Alibi-GP`) — Locked Paper Scope & Complete Method Specification

> **Title (Working):** *Breaking Epistatic Alibis: Evolving Gated Bidirectional Graph-Intervention Programs for Diffusion Language Models*
> **Target Venue:** GECCO 2027 — Genetic Programming (GP) / Evolutionary Machine Learning (EML) Track (`8` content pages ACM `sigconf` + unlimited references)
> **Abstract Deadline:** `2027-01-18` · **Full Paper Deadline:** `2027-01-25`
> **Zero-Overlap Guarantee vs Paper 2 (`Twin-QD`):** Paper 1 studies *offline GP over bidirectional token-graph repair programs on frozen masked dLLMs* (GECCO 2027). Paper 2 studies *coevolutionary decision-incompatibility illumination & QD planning on continuous visual JEPA world models* (ICML/NeurIPS/ICLR). Zero shared datasets, zero shared models, zero shared methods, zero shared figures.

---

## 1. Locked Scope & 8-Page ACM `sigconf` Blueprint

| In-Scope (Committed) | Out-of-Scope (Explicitly Excluded) |
|---|---|
| Frozen masked dLLMs (100% locally cached: `LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) | Any weight fine-tuning, SFT, DPO, or RL training of the dLLM backbone |
| Offline evolution of a single interpretable, 2-head relational graph program → **1-shot gated repair at test time** | Online per-prompt evolutionary search loops (left to `Evolutionary Decoding` `2608.00605` baseline) |
| Domain-general graph primitives ($E_{\text{hid}}, E_{\text{lex}}, E_{\text{span}}$) — zero math-only hardcoding | Math-specific rules (`SameNumber`, `NextEquation`, regex calculators) |
| Verifiable benchmarks: `GSM8K`, `MATH-500`, `Countdown-4` + zero-shot code transfer `HumanEval`/`MBPP` | Open-ended subjective LLM-as-a-judge benchmarks |
| Matched-NFE & matched-wall-clock comparisons vs. all SOTA Dec-2026 baselines | Unmatched-compute comparisons or omitted hetero-temp SC (`2612.37904`) |

**8-Page ACM `sigconf` Layout (De-congested; Details in Anonymized Supplement):** `p.1` Intro + Motivation (`Fig 1`) · `p.2` Formal Diagnostics (Prop 1, pairwise-disjoint 2×2, $D_{A\leftarrow B}$, Regression-Tax) · `p.3–4` `Alibi-GP` Method (Graph $\mathcal{G}(x)$, Architecture Diagram, Alg 1; *full BNF in Supplement*) · `p.5` Experimental Protocol, Splits & Matched-NFE/Time Accounting · `p.6–7` Main Results, Matched-NFE Curves (`Fig 2–3`) & Fake-EA Ablations · `p.8` Mechanism Anatomy (`Fig 4`), Limitations, Disclosure & Conclusion *(9-col matrix, full BNF, extended `SDAR`/`LLaDA2.0-mini`/code transfer & qualitative galleries in anonymized supplement)*.

---

## 2. Stage 0 — Mandatory Prerequisite Repairs & Trajectory Instrumentation (`src/pilots/idea_d/dllm_backend.py`)

Before running **ANY** pilot or baseline, complete **all 5 backend work items** (`~1.0–1.5 days` + unit tests):
1. **`OSE` (`arXiv:2612.30508`, Eq. 1):** Replace score-noise `p_i + τ·G_i` with rank-based Plackett–Luce `s_i = -rank_i + λ·G_i` across both scalar and batched paths (with tuned `λ` grid).
2. **`ReMDM` (`arXiv:2503.00307`):** Fix the structural bug where `M_s ≥ T_s` keeps `r_max = max(0, T_rem - M_masked) == 0`. Implement true backward remasking transition and verify `realized_remask_count > 0` across an eligible multi-prompt suite (allowing individual stochastic draws to have 0 remasks).
3. **`EB-Sampler` (`arXiv:2505.24857`, Eq. 2):** Replace cumulative entropy sum + forced min-commit with published `sum(H) - max(H) <= γ` criterion (explicitly labeling any fixed-NFE cap).
4. **True Stochastic Token-Temperature Sampling:** Current code commits **argmax token IDs** (`L145–161`, `L326–344`). Add proper multinomial/top-$p$ sampling at explicit token temperature $\tau_{\text{tok}}$ so **per-path heterogeneous-temperature SC (`arXiv:2612.37904`)** is reproduced faithfully.
5. **Hidden-State & Trajectory Feature Capture (New Code!):** Current `_forward_logits` discards hidden states. Add optional `return_hidden_states` hook, snapshot buffers for `LLaDA` and `Dream` alignment, fixed-seed reproducibility tests, masked-position invariants, and `bs=1` vs batched parity tests. *(Verify exact cached model directory availability on the B200 before scheduling `LLaDA2.0-mini` or `SDAR-8B-Chat-b32`.)*

---

## 3. Stage A — Draft Caching & Domain-General Bidirectional Token Graph $\mathcal{G}(x)$

Generate one frozen draft $x = (x_1, \dots, x_L)$ per problem using a strong base sampler (e.g., default confidence unmasking, $T$ steps; stochastic baseline variant also tested), recording trajectory tensors **once** at draft-generation time so GP evolution never recomputes expensive full draft rollouts:

### 3.1 Node Feature Vector $\mathbf{f}_i \in \mathbb{R}^9$ (for every response token $i \in \{1..L\}$)
All features are domain-general and computed online during draft denoising:
1. `conf`: final committed token probability $p_{i, x_i} \in [0, 1]$.
2. `margin`: final top-1 minus top-2 probability margin $m_i \in [0, 1]$.
3. `entropy`: normalized final step entropy $H_i / \log |V| \in [0, 1]$.
4. `rev_time`: normalized reveal step $t_{\text{rev}}(i) / T \in [0, 1]$.
5. `flip_cnt`: normalized count of argmax prediction changes prior to commit $f_i / T \in [0, 1]$.
6. `hid_drift`: cosine drift $1 - \langle \hat{h}_{i, t_{\text{chk}}}, \hat{h}_{i, t_{\text{rev}}(i)} \rangle$ between commit step and checkpoint $t_{\text{chk}}$ (final-layer normalized hidden state, aligned with `LOCKR` `arXiv:2609.27220`).
7. `hid_curv`: normalized discrete second-difference curvature $\|\hat{h}_{i,t} - 2\hat{h}_{i,t-\Delta} + \hat{h}_{i,t-2\Delta}\|_2$ sampled at fixed snapshots (3 snapshots stored as FP16/INT8).
8. `lex_deg`: normalized count of other positions sharing the same exact/lowercased-stripped token literal (`0..1`).
9. `rel_pos`: normalized token position $i / L \in [0, 1]$.

*Answer/tail region $F$:* Designated deterministically (last segment after answer marker or trailing $L_{\text{tail}} = 16$ response tokens; identical across all methods and ablations). For coding tasks (`HumanEval`/`MBPP`), $F = \varnothing$ so programs act over the full body.

### 3.2 Sparse Bidirectional Edge Relations (Computed Once per Draft — Measured in Stage 0)
For typical reasoning lengths $L \le 512$, computing the normalized final-layer hidden cosine matrix $C = \hat{H}\hat{H}^\top \in \mathbb{R}^{L \times L}$ explicitly avoids storing large tensors (exact latency profiled in Stage 0; tiled blocks used for $L > 512$, zero FlashAttention claims!). From $C$ and token IDs, extract **three degree-capped sparse adjacency lists** ($k_{\text{deg}} = 8$ per node, deterministic tie-breaking by lowest index delta then lowest token index, excluding self-loops and $F$):
- **`E_hid` (Semantic/Hidden Affinity):** Top-$k_{\text{deg}}$ neighbors by cosine similarity $C_{ij}$ above percentile threshold.
- **`E_lex` (Lexical/Literal Recurrence):** Up to $k_{\text{deg}}$ nearest/deterministic positions sharing an identical normalized literal/token (non-stopword tokens with `len >= 1` digits or `len >= 2` alphanumerics — unifies repeated numbers in math, variable names in code, and repeated digits in Sudoku!).
- **`E_span` (Local Spatial Window):** Immediate neighbors $0 < |i - j| \le w$ ($w = 4$).

Each edge relation supports **three directional masks**: `both` (bidirectional, default), `upstream` ($j < i$: look backward), and `downstream` ($j > i$: look forward). Note that GP can **select** any mask — empirically discovering whether optimal repairs are upstream, downstream, or bidirectional!

---

## 4. Stage B — Strongly-Typed 2-Head GP Grammar (Closed, Total & Numerically Safe BNF)

Every individual is a **strictly typed, tree-counted program** `Program ::= (Gate, Vec, Vec, ConstInt, ConstInt)` with **unique-AST node cap $\le 36$** (shared DAG nodes counted *once* for complexity; max depth `6`):
- **Head 1 (`Gate` $\to$ `Scalar`):** Abstention gate. **If `Gate(x) <= 0` or fewer than `4` eligible tokens remain, abstain completely** (keep draft $x$, `0` repair NFE!).
- **Head 2 (`Vec_A, Vec_B, k_A, k_B` $\to$ `(A, B)`):** Disjoint variable-cardinality sets $A, B \subseteq \{1..L\} \setminus F$ with explicit bounds $k_A, k_B \in \{2, 3, 4, 5, 6, 8\}$ (hard global cap $|A \cup B| \le k_{\max} = 16$).

```bnf
Type     ::= Scalar | Vec | Mask | EdgeType | Dir | Const | ConstInt

Program  ::= (Scalar, Vec, Vec, ConstInt, ConstInt)   # (gate, score_A, score_B, k_A, k_B)

Scalar   ::= Max(Vec) | Mean(Vec) | Std(Vec) | Q90(Vec) | Q10(Vec)
           | DotMean(Vec, Vec)
           | SAdd(Scalar, Scalar) | SSub(Scalar, Scalar) | SMul(Scalar, Scalar)
           | SDivSafe(Scalar, Scalar) | SThreshold(Scalar, Const)
           | Const

Vec      ::= conf | margin | entropy | rev_time | flip_cnt | hid_drift
           | hid_curv | lex_deg | rel_pos
           | RankNorm(Vec)          # average-tie rank in [0, 1]; 0.5 if len <= 1
           | VAdd(Vec, Vec) | VSub(Vec, Vec) | VMul(Vec, Vec) | VNeg(Vec)
           | VDivSafe(Vec, Vec) | Sigmoid(Vec) | Abs(Vec)
           | MaxEl(Vec, Vec) | MinEl(Vec, Vec) | Scale(Vec, Const)
           | GateIfGt(Vec, Vec, Const, Vec)    # returns arg4 where arg1 > arg2 + arg3, else arg1
           | PropMean(Vec, EdgeType, Dir)    # returns 0.0 for nodes with empty deg
           | PropMax(Vec, EdgeType, Dir)     # returns 0.0 for nodes with empty deg
           | TwoHopMax(Vec, EdgeType, Dir)   # 2-hop spread, returns 0.0 if empty
           | MaskToVec(Mask)                 # casts {0,1} -> {0.0, 1.0}
           | ExcludeMask(Vec, Mask)          # sets masked indices to sentinel -10.0

Mask     ::= TopKMask(Vec, ConstInt)         # top min(k, n_elig) eligible; lower-index tie-break
EdgeType ::= E_hid | E_lex | E_span
Dir      ::= both | upstream | downstream
Const    ::= ephemeral float in [-2.0, 2.0]
ConstInt ::= ephemeral int in {2, 3, 4, 5, 6, 8}
```

### Total, Closed Safety Semantics (Property-Tested Before Any GPU Run!)
- **Protected Division & Bounds:** `DivSafe(a, b) = a / (b + eps)` if `b >= 0` else `a / (b - eps)` (`eps = 1e-6`); **never divides by zero!** Gaussian mutations clip `Const` back into `[-2.0, 2.0]`; depth-violating crossovers (`depth > 6` or unique nodes `> 36`) are rejected and retried (fallback: return parent copy).
- **Finite Clipping & Empty Reductions:** All `Scalar` and `Vec` outputs replace `NaN/Inf -> 0.0` *then* clip to `[-10.0, 10.0]` (`ExcludeMask` writes `-10.0`, never `-inf`, preserving clean consistency!); `TopKMask` selects `min(k, n_elig)` (`0` if empty); `Max/Mean/Std/Q90/Q10/DotMean` return `0.0` on empty eligible sets; `RankNorm` uses average ties mapped to `[0, 1]` (`0.5` if constant/singleton).
- **Disjoint Non-Empty Coalition Extraction (`Vec_A, Vec_B, k_A, k_B -> (A, B)`):**
  1. Exclude prompt tokens and $F$. If eligible count `< 4`, abstain.
  2. Select `A`: top `k_A` eligible tokens with `score_A > 0` (deterministic tie-break by lowest index). **If `|A| < 2`, fall back to abstaining** (guarantees valid non-empty pair `(A, B)` for every firing!).
  3. Remove `A` from eligible pool; select `B`: top `k_B` remaining tokens with `score_B > 0` (capped so `|A| + |B| <= 16`). **If `|B| < 2`, abstain.**
  4. Property-test `10,000` random programs + every crossover/mutation operator to assert **100% type closure, finiteness, and deterministic outputs** before launching GPU search!

---

## 5. Stage C — Evolutionary Engine (`Alibi-GP` Algorithm 1)

- **Population & Generations (Budgeted Realistically to Fit 1× B200!):** `pop_size = 32`, `generations = 20`, `5` independent GP seeds (`32 × 20 × 24 × 5 = 76,800` candidate-case evaluations for full `Alibi-GP` — trimmed *before* launch to fit measured throughput with `≥ 20%` contingency; scale up only if pilot measures `> 5` repairs/s!).
- **Objectives (Prevalence-Weighted & Shared-Case NSGA-II):**
  1. $f_1(G)$ **(maximize):** **Deployment-prevalence-weighted** net minibatch accuracy $\hat{a}_0 \cdot \overline{\text{Acc}}_{\text{right}} + (1 - \hat{a}_0) \cdot \overline{\text{Acc}}_{\text{wrong}}$ (where $\hat{a}_0$ is measured base draft accuracy on `Train` — fixing the `a_0 = 0.5` balanced-batch distortion!).
  2. $f_2(G)$ **(minimize):** Overall correct-to-wrong regression incidence $\hat{a}_0 \cdot q_0 \cdot r_{\text{regress}}^{\mid \text{fired}}$ (separate logging of conditional $r_{\text{regress}}^{\mid \text{fired}}$).
  3. $f_3(G)$ **(minimize):** Unique AST node count $|G|$ (parsimony).
  - **Shared-Case Survival:** Before each `NSGA-II` survival step, re-evaluate surviving parents & offspring on the **identical current minibatch & shared random streams** (charging every re-evaluation in the compute ledger!).
  - **Periodic Interaction Diagnostic (Tie-Break Only):** Every `5` generations, evaluate top-`4` Pareto elites on `32` held-out discovery wrong drafts (`20` draws total per seed → `~2,560` extra calls/seed, explicitly budgeted!).
- **Selection:** Hybrid **Down-Sampled Epsilon-Lexicase** (`arXiv:2106.06085`, `arXiv:1905.13266`, Helmuth & Spector 2021, binary exact-match error with `ε = 0` on accuracy cases; minibatch `m = 24` stratified `12` wrong + `12` right rotated per generation, *reweighted to $\hat{a}_0$ for $f_1$*!) + **NSGA-II** (Deb et al., 2002) environmental survival.
- **Variation Operators:** `45%` type-preserving subtree crossover (`50%` bias to `Gate↔Gate` or `Coal↔Coal`), `20%` subtree mutation, `15%` relation/direction rewiring, `10%` ephemeral constant Gaussian perturbation (`σ = 0.25`), `10%` hoist/shrink mutation. *(For **Mutation-Only GP**, redistribute the `45%` crossover mass proportionally across the remaining mutation operators so total variation probability = `100%`.)*
- **Semantic Duplicate Filter (Identical Across All Applicable Searchers):** Evaluate candidate $G$ on a **fixed Train-only `64`-draft fingerprint set** (CPU only). On each draft $d$, represent output as `ABSTAIN` if gate `<= 0` else ordered pair `(A_d, B_d)`; pairwise similarity is `1.0` if both `ABSTAIN`, `0.0` if only one abstains, else `0.5 * (Jacc(A_d, A'_d) + Jacc(B_d, B'_d))`. Reject & re-mutate if mean similarity across the `64` drafts **`> 0.98`** (max `5` retries/offspring). Report rejection rates, attempted proposals, CPU time, and accepted GPU evaluations; include a filter-disabled sensitivity run.
- **Explicit Parent Re-Evaluation Accounting:** Re-evaluating `32` parents across `19` rotating-minibatch transitions (`5` seeds) adds **`72,960` candidate-case evaluations** (explicitly charged in Doc 04's compute ledger!).
- **Final Program Selection (Zero Test Leakage):** Pick the single frozen program on an **independent `Dev` split** (separate from GP Evolution `Train` and untouched `Confirmation`!) maximizing `Dev` net accuracy subject to `Dev` regression rate `≤ 2.5%` (ties broken by smallest AST size).
