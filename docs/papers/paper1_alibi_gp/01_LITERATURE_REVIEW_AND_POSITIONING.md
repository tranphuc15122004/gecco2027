# Paper 1 (`Alibi-GP`) — Literature Review & Competitive Positioning

> **Target Venue:** GECCO 2027 (GP / EML Track, `Jan 18` Abstract / `Jan 25` Full Paper)
> **Grounding Policy:** Every arXiv ID, author list, date, and empirical claim below is strictly verified from live `export.arxiv.org` metadata retrieved `2026-12-29`. No unverified IDs or fabricated metrics are used.

---

## 1. Five-Theme Literature Review

### Theme 1 — Masked Diffusion Language Models & Foundation Backbones
Masked diffusion language models (dLLMs) generate text by iteratively predicting and unmasking masked positions using bidirectional Transformer backbones rather than causal left-to-right factorization. **LLaDA** (`arXiv:2502.09992`, Nie et al., 2025) demonstrated from-scratch pre-training and SFT of an 8B masked diffusion LLM rivaling autoregressive models on likelihood and instruction-following benchmarks. **Dream 7B** (`arXiv:2508.15487`, Ye et al., 2025) initialized a 7B masked diffusion LLM with adapted weights, producing a structurally distinct open-weight family alongside later block-diffusion and MoE/fast variants. Because their attention is bidirectional at every denoising step, intermediate errors are not merely propagated strictly forward in sequence order — committed tokens at *any* position condition predictions at *every* remaining position.

### Theme 2 — Unmasking-Order Selection, Parallel Acceleration & Schedule Ensembling
Standard dLLM decoding commits the highest-confidence positions first, creating strong sensitivity to reveal order and diversity collapse under naive temperature scaling:
- **EB-Sampler** (`arXiv:2505.24857`, Ben-Hamu et al., May 2025) accelerates unmasking via an entropy-bounded parallel-commit criterion ($\sum_{i \in S} H_i - \max_{i \in S} H_i \le \gamma$).
- **TPP/EGI** (`arXiv:2609.34509`, Sep 2026) traces diversity collapse to Low-Confidence Remasking (LCR) filtering and replaces it with Top-Probability Position Selection (TPP) plus Entropy-Guided Initialization (EGI).
- **OSE** (*Sample the Order, Not the Token*, `arXiv:2612.30508`, Hashemzadeh et al., Dec 2026) injects one-parameter Plackett–Luce Gumbel perturbations into negative ordinal position ranks ($s_i = -\operatorname{rank}_i + \lambda G_i$), raising output diversity `2–5×` without collapsing generation length.
- **HEX** (*Hidden Semi-Autoregressive Experts*, `arXiv:2510.05040`, Lee et al., Oct 2025 / ICLR 2026) ensembles heterogeneous block-size unmasking schedules via majority vote, achieving large training-free gains (`GSM8K` `24.72% → 88.10%`, `MATH` `16.40% → 40.00%`, `ARC-C` `54.18% → 87.80%`, `TruthfulQA` `28.36% → 57.46%`).
- **From Coupling to Adaptation** (`arXiv:2612.14222`, Budagam et al., Dec 2026) documents scheduler ranking instability across `6 schedulers × 3 MDLMs × 4 tasks × 3 budgets` and uses early-step prediction/selection-error proxies to route a single scheduler per input (`69–85%` of oracle gain, `58–64%` compute savings).
- **Reveal Policies in DLMs** (`arXiv:2612.37904`, Xu & Bouyarmane, Dec 2026) characterizes the polytope of reachable final-answer laws under causal reveal policies and gives an exact finite-ensemble vote formula (`r = 0.94–0.96`). Crucially, on held-out `GSM8K` with 4 full-length paths, **mixing reveal policies beats SC by `+2.0 pp` on `LLaDA-1.5`, ties SC on `Dream-7B`, and per-path heterogeneous-temperature SC ties the reveal-policy mix on both models**.

*Gap in Theme 2:* These works focus on **unmasking order and schedule mixing across independent paths**. They neither diagnose nor break *post-commitment self-reinforcing token coalitions* inside a trajectory, making **hetero-temp SC (`2612.37904`) and `HEX` (`2510.05040`) mandatory matched-NFE baselines**.

### Theme 3 — Iterative Remasking, Trajectory Repair & Verifier-Guided Search
Once a token is committed incorrectly, non-remasking samplers cannot erase it:
- **ReMDM** (`arXiv:2503.00307`, Wang et al., Mar 2025) introduces inference-time backward remasking transitions for discrete diffusion models.
- **R²D** (*Random Remasking Scales Masked Diffusion Inference*, `arXiv:2610.30744`, Zhou et al., Oct 2026) reformulates inference as a reward-free Random Remask–Denoise Markov chain (under standard training: `93.5%` Sudoku / `98.5%` 3-SAT; with additional trajectory correction training: `>97%` Sudoku / `>99%` 3-SAT; also beats `LLaDA2.1-mini` official Q-mode on `HumanEval+`).
- **CoDR** (*Training-Free Confidence-Drift Remasking*, `arXiv:2610.08833`, Wu et al., Sep 2026) monitors confidence drift after commitment to revoke unreliable early tokens training-free.
- **DARD** (*Dependency-Aware Revocable Decoding*, `arXiv:2608.26574`, Park et al., Aug 2026) explicitly models dependencies and contaminated verification contexts during revocable parallel decoding.
- **DiVR** (*Learning When Diffusion Language Models Should Regenerate*, `arXiv:2611.17320`, Oh et al., Nov 2026) **is our closest direct prior on contextual error persistence**: on Sudoku, masking isolated erroneous tokens frequently regenerates the exact original error when surrounding context remains fixed, while reopening surrounding reasoning improves recovery (and hidden states carry more decodable error signal than token confidence).
- **Frequency-Aware Remasking** (`arXiv:2611.10486`, Zuo et al., Nov 2026) couples two-stage compute allocation with tracking how often each token's prediction flips across denoising steps (`MATH-500` `+3.73 pp` LLaDA / `+7.33 pp` Dream; `HumanEval` coverage `+11.39` / `+10.98 pp`).
- **LOCKR** (`arXiv:2609.27220`, Zhao et al., Sep 2026) identifies **"stable-but-wrong lock-in"**, provides strong empirical evidence that surface signals (`confidence`, `entropy`, `margin`, `answer stability`) are *insufficient* to distinguish correct vs. erroneous lock-in, and trains a hidden-state trajectory-guided planner (`+2.21` to `+5.37 pp`, `22–41%` repair rate across 2 dLLMs × 3 math benchmarks).
- **Search, Guidance & Draft Correction:** **UnMaskFork** (`arXiv:2602.04344`, Misaki & Akiba, Feb 2026) uses deterministic branching; **S³** (`arXiv:2604.06260`, Bilal et al., Apr 2026) uses verifier-guided step resampling (explicitly admitting it does *not* beat Best-of-K at matched compute); **PG-DLM** (`arXiv:2507.08390`, Dang et al., Jul 2025) uses Particle Gibbs MCMC for reward-guided refinement; **RFG** (`arXiv:2509.25604`, Chen et al., Sep 2025) uses post-trained vs. reference LLR guidance; **DCGC** (`arXiv:2608.25428`, Oh et al., Aug 2026) requires SFT + Dynamic Dual-CFG for global correction.

*Gap in Theme 3 (Narrowed Rigorously — We Do NOT Claim to Discover Contextual Error Persistence!):* **`DiVR` (`2611.17320`) already established contextual error persistence**, `CoDR` (`2610.08833`) exploits confidence drift, `DARD` (`2608.26574`) tracks contaminated verification dependencies, and `LOCKR` (`2609.27220`) trains a hidden-state repair planner. **The exact unoccupied contribution of `Alibi-GP` is twofold:** (1) a **cardinality-controlled, reciprocal reconstruction diagnostic** separating true bidirectional mutual reconstruction $(A \leftrightarrow B)$ from one-way cascades and additive-threshold artifacts; and (2) **offline evolutionary synthesis (STGP) of sparse, interpretable, gated relational-graph intervention programs** transferring zero-shot across frozen dLLM architectures without training neural planners per model.

### Theme 4 — Learned Reveal/Remask Policies & Marginal-Preserving Parallel Sampling
- **RL-Trained Order/Remask Policies:** **SAS** (`arXiv:2606.23567`, Jun 2026), **ReMaRL** (`arXiv:2611.22576`, Nov 2026; ~0.3M-param GRPO policy on frozen `LLaDA-8B-Instruct`), and **FEROM** (`arXiv:2611.10369`, Nov 2026; Rao-Blackwellized marginal policy gradients) optimize unmask/remask decisions via RL. Unlike `Alibi-GP`, they produce **opaque neural policies** tied to a single backbone's training distribution and do not test causal coalition reconstruction.
- **Population & Correlated Sampling Context:** **Learning Stratified Policies** (`arXiv:2611.23154`, Mahajan et al., Nov 2026) trains $k$ LoRA adapters for `pass@k` (*owns the term "stratified policies"* — strictly avoided in `Alibi-GP`); **DAST** (`arXiv:2609.33038`, Sato, Sep 2026) and **QuasiMoTTo** (`arXiv:2607.01179`, Li et al., Jul 2026) provide marginal-preserving diversity in AR token space.

### Theme 5 — Evolutionary Computation, Strongly-Typed GP & LLM Inference Optimization
- **Strongly-Typed Genetic Programming (`STGP`, Montana, *Evolutionary Computation*, 1995):** Enforces type safety across heterogeneous vector, graph, edge, and boolean operations during subtree crossover and mutation — enabling discovery of interpretable algorithmic programs.
- **Selection for Hard Specialist Cases:** **Epsilon-Lexicase Selection** (`arXiv:1905.13266`, La Cava et al., 2019) and **Down-Sampled Lexicase Selection** (`arXiv:2106.06085`, Helmuth & Spector, 2021; `arXiv:2205.15931`, Boldi et al., 2022) retain specialists solving rare hard instances that scalar mean accuracy discards, paired with **NSGA-II** (Deb et al., *IEEE TEVC*, 2002) for multi-objective Pareto archiving (accuracy vs. regression vs. program size).
- **Direct EC × LLM Collisions (Carefully Separated!):**
  - **Evolutionary Decoding** (`arXiv:2608.00605`, Sun et al., Aug 2026) runs **online evolution over token reasoning states** during decoding (step-wise selection + block-wise mutation on `LLaDA 2.0`). `Alibi-GP` evolves an **offline transferable intervention program** executed *once* at deployment — zero per-prompt evolution loop!
  - **InferOpt** (`arXiv:2610.04473`, Chen et al., Oct 2026) performs constrained multi-objective black-box search over *static LLM serving knobs* (e.g., per-layer KV retention, expert counts). `Alibi-GP` synthesizes **variable-topology relational graph programs** with an evolved abstention gate that operate on instance-specific token graphs — *not* fixed knob vectors!

---

## 2. Nine-Column Competitive Positioning Matrix

| Method (`arXiv ID` / Venue) | Offline Program vs Online Search | Training-Free Backbone? | Non-Local Graph Interaction? | Explicit Abstention Gate? | Causal Epistasis Test? | EC / Search Role | Zero-Shot Cross-Model Transfer? | Inference Cost (vs 1 Draft) |
|---|---|---|---|---|---|---|---|---|
| **`Alibi-GP` (Paper 1, Proposed)** | **Offline GP program → 1-shot test execution** | **Yes** (frozen weights) | **Yes** (bidirectional $E_{\text{hid}}, E_{\text{lex}}, E_{\text{span}}$) | **Yes** (evolved $\mathcal{T}_{\text{gate}}$) | **Yes** (pairwise-disjoint 2×2 + $D_{A\leftarrow B}$) | **STGP + Down-Sampled $\varepsilon$-Lexicase + NSGA-II** | **Yes** (tested `LLaDA ↔ Dream`; opt. 2 more) | **1× draft + gated short repair** (matched NFE & wall-clock) |
| **`DiVR` (`2611.17320`)** | Trained regeneration policy | Yes (trains regen head) | Context reopening (block/surrounding) | Yes (learned trigger) | Diagnostic isolation check (no 2×2/placebo) | None | Backbone-coupled | Draft + learned regeneration |
| **`CoDR` (`2610.08833`)** | Training-free post-gen drift remasking | Yes | No (per-token drift) | Drift threshold | No | None | Yes | Draft + drift-triggered remask |
| **`DARD` (`2608.26574`)** | Online dependency-aware revocable decoding | Yes | Verification dependency tracking | Token reliability | No | None | Yes | Revocable parallel steps |
| `LOCKR` (`2609.27220`) | Trained trajectory planner | Yes (trains planner) | No (hidden-state trajectory trigger + branch) | Yes (planner trigger) | No | None | Requires planner transfer check | Draft + selective branch repair |
| `Frequency-Aware Remasking` (`2611.10486`) | Online pointwise rule | Yes | No (per-token flip freq) | Two-stage hard-item gate | No | None | Yes | Stage-1 fast + Stage-2 hard-item rollouts |
| `Evolutionary Decoding` (`2608.00605`) | **Online per-prompt** state EA | Yes | Block mutation (not graph program) | No | No | Step-wise selection + block mutation | Yes | High (multi-candidate online loop) |
| `R²D` (`2610.30744`) | Online Markov remasking | Yes | No (random masks) | No | No | None | Yes | Matched/scaled remask–denoise sweeps |
| `ReMDM` (`2503.00307`) | Online backward transition | Yes | No (pointwise) | No | No | None | Yes | Same / scaled step budget |
| `HEX` (`2510.05040`, ICLR'26) | Multi-path block ensemble | Yes | No | No | No | None | Yes | $K$ parallel paths (vote) |
| `Reveal Policies` (`2612.37904`) | Multi-path policy mix / hetero-temp SC | Yes (train-tuned mix) | No | No | No | None (exact vote formula) | Needs tuning per model | $K$ parallel paths (vote) |
| `OSE` (`2612.30508`) | Online rank-noise sampling | Yes | No | No | No | None | Yes | $K$ parallel paths (vote) |
| `ReMaRL` (`2611.22576`) | Learned 0.3M RL policy | Yes (trains RL head) | Implicit neural | Implicit | No | None (GRPO) | Weak (backbone-coupled) | 4–32 model calls |
| `InferOpt` (`2610.04473`) | Offline knob tuner | Yes | No (flat config vector) | No | No | Constrained MO black-box search | Hardware/model-specific | Static serving config |

---

## 3. Adversarial Reviewer Preemption Playbook (Top 6 Attacks)

1. **"Isn't `Alibi-GP` just rediscovering 'remask all repeated numbers in math'?"**
   *Defense:* Two mandatory killers: (a) **Simple Lexical-Repetition Heuristic** is a primary baseline — if it matches `Alibi-GP`, the Go/No-Go pilot kills the paper immediately; (b) `Alibi-GP`'s grammar contains **zero math-specific primitives** (no `SameNumber`, no `NextEquation`) and evolved programs are evaluated **zero-shot on `Countdown`/`Sudoku` and `HumanEval`/`MBPP` code**.
2. **"Your 2×2 interaction $I(A,B)$ could just be a mask-count threshold or additive error-removal threshold, not mutual 'alibi' reconstruction!"**
   *Defense:* Cardinality-matched placebos ($A_0, B_0$ matching position, token type, confidence, reveal time) kill count confounding, AND the **Directional Bidirectional Cross-Reconstruction Test $D_{A\leftarrow B}$** directly tests whether *keeping $B$ causes remasked $A$ to regenerate its exact original tokens* more often than keeping placebo $B_0$ (and symmetrically $B \leftarrow A$, controlled against correct-draft non-error spans!).
3. **"Why use GP instead of `Grammar-CEM`, `Random Search`, `Local AST Search`, or `ReMaRL`?"**
   *Defense:* We benchmark all four at **strictly matched rollout & GPU budgets**, plus **Mutation-Only GP** (explicitly isolating whether subtree crossover helps!) and **Pointwise-Only GP** (isolating whether graph edges help!). If non-EA search matches GP, we withdraw the EA-superiority claim.
4. **"Unconditionally repairing every draft destroys already-correct answers!"**
   *Defense:* Explicit **evolved Abstention Gate $\mathcal{T}_{\text{gate}}(x)$** + explicit **Correct-to-Wrong regression objective** in `NSGA-II` Pareto selection, proven against the exact Regression-Tax Inequality (see Doc 02).
5. **"Isn't this scooped by `DiVR` (`2611.17320`), `CoDR` (`2610.08833`), `DARD` (`2608.26574`), `LOCKR` (`2609.27220`), or `Evolutionary Decoding` (`2608.00605`)?"**
   *Defense:* We explicitly credit **`DiVR` (`2611.17320`)** for demonstrating contextual error persistence (reopening surrounding reasoning improves recovery over isolated cell remasking). `Alibi-GP`'s distinct contributions are: (a) **cardinality-controlled reciprocal reconstruction sensitivity** ($D_{A\leftarrow B}, D_{B\leftarrow A}$) controlling for grammatical/literal consistency via correct-draft & non-error controls, and (b) **offline STGP synthesis of sparse, interpretable, zero-shot transferable intervention programs** rather than a trained neural head (`DiVR`/`LOCKR`) or online per-prompt state evolution (`Evolutionary Decoding`). `CoDR` and contiguous-block regeneration are direct experimental baselines.
6. **"How do you compare fairly against multi-path `Hetero-Temp SC` (`2612.37904`) and `HEX` (`2510.05040`)?"**
   *Defense:* Two strict evaluations: (i) **Single-draft repair regime** (fixed draft + matched repair NFE across all repair baselines), and (ii) **End-to-end matched total-NFE deployment regime** where `draft + gated repair` (including hidden-state extraction wall-clock!) competes directly against `Hetero-Temp SC`, `HEX`, `OSE`, and `R²D` at identical total forward-pass count and measured wall-clock seconds.
