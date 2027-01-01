# LNDI — Problem Specification & Literature Positioning (Method-Agnostic)

> **Date:** `2027-01-01`
> **Status:** Active Problem-First Specification (`Twin-QD`, coevolution, and `R_twin` are **strictly paused** and archived in [paper2_twin_qd/](file:///home/tuantb/gecco2027/docs/papers/paper2_twin_qd/)).
> **Target Venue:** **ICML / NeurIPS / ICLR** *(note: a pure diagnostic contribution has weaker fit for GECCO unless it yields a substantive black-box optimization or landscape-geometry finding).*
> **Grounding & Audit:** Audited read-only by **Codex Astra 6.3** (`gpt-6.3-astra`, `--effort high`) on `2027-01-01` — see [03_ASTRA63_AUDIT_20270101.md](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/03_ASTRA63_AUDIT_20270101.md). All arXiv entries verified via `export.arxiv.org` in [references_verified.bib](file:///home/tuantb/gecco2027/docs/papers/paper2_lndi_diagnostic/references_verified.bib).

---

## 1. Central Scientific Question & Problem-First Thesis

**LNDI (Latent-Near Decision Incompatibility)** is investigated strictly **independently of any proposed solver**:

> **When frozen self-supervised latent world models encounter physically distinct histories requiring incompatible decisions, how frequently does their representation or predictive objective fail to preserve that distinction, and how much closed-loop performance does this cost?**

### Core Conceptual Axis: *Preserved* vs. *Missing* Information
Direct inspection of the actual `DINO-WM` checkpoint `proprio_encoder` affine projection weights (`models/proprio.py:58–69`) establishes an informative structural contrast across the three cached checkpoints in `data_cache/dino_wm/checkpoints/outputs/`:

| Environment | `k, F` | `proprio_encoder` Projection | Observed State Preserved? | Diagnostic Role |
|---|---:|---|---|---|
| **`Wall` (`wall_single`)** | `1, 5` | `10 × 2`, **full rank 2**, `σ_min ≈ 1.582` | **Yes — exact `(x, y)` is mathematically invertible** | **Fixed-layout `(32, 30)` information-preservation control:** any LNDI here cannot be blamed on missing coordinates or history loss; it isolates **downstream predictor / cost utilization failure (Mechanism C)**! |
| **`Push-T` (`pusht`)** | `3, 5` | `10 × 4`, **full rank 4** | Agent pose & velocity preserved; **block linear/angular velocities omitted** | Contact physics + potentially hidden block-dynamics testbed (can exhibit **A, B, or C**) |
| **`PointMaze` (`point_maze`)** | `3, 5` | `10 × 4`, **full rank 4** | Both position and velocity observed *(upstream `conf/plan_point_maze.yaml:37–41` sets `α = 0` on terminal proprio cost!)* | Observed-momentum control *(subject to Step-0 compatibility gate; dropped cleanly if `mujoco_py`/data parity fails)* |

---

## 2. Literature Review & Defensible Positioning (4 Branches)

### Branch 1 — Classical Foundations: Perceptual Aliasing, State Abstraction & Value Equivalence
- **Perceptual Aliasing** (*Whitehead & Ballard, 1991*): Distinct ground states yield identical sensor observations ($o_1 = o_2$) while requiring conflicting actions, breaking Markov control.
- **State Abstraction Taxonomy** (*Li, Walsh, & Littman, 2006*): Characterizes $M^*, Q^*, V^*, \pi^*, a^*$ abstractions; collapsing states with opposing optimal actions violates $\pi^*$/$Q^*$ fidelity.
- **Approximate State Abstraction** (*Abel, Hershkowitz, & Littman, ICML 2016*, `arXiv:1701.04113`): Extends exact equivalence classes to approximate aggregation bounds.
- **Value Equivalence Principle** (*Grimm et al., NeurIPS 2020*, `arXiv:2011.03506`; *Proper Value Equivalence*, NeurIPS 2021, `arXiv:2106.10316`): Models only need to preserve Bellman updates over specified policy and value-function classes.
- *Positioning caution:* LNDI **is** a modern empirical variant of perceptual aliasing / approximate abstraction inside frozen self-supervised latent world models where raw observations may differ clearly ($o_1 \neq o_2$). **Do NOT claim formal violation of Value Equivalence** without specifying the corresponding policy and value-function classes, and **do NOT treat two nearby continuous embeddings as an exact equivalence class**.

### Branch 2 — Under-Abstraction vs. Over-Abstraction in Representation Learning
- **DBC** (*Zhang et al., ICLR 2021*, `arXiv:2006.10742`), **JEPA-Bisim** (*Toso et al., Feb 2026*, `arXiv:2602.18639`), and **DSSF** (*Zhang et al., Dec 2026*, `arXiv:2612.42044`) address behavioral relevance and distractor invariance — largely by **retraining or redesigning encoders/state constructors**.
- *Positioning nuance:* Avoid claiming bisimulation only removes distractors (it covers behavioral relevance broadly). LNDI focuses specifically on **frozen, decision-agnostic self-supervised world models** operating on clean benchmark observations where decision-critical distinctions are either erased or **left unexploited in distance/prediction**.

### Branch 3 — 2026 Latent World-Model Failure Analysis, Geometry & Planning Limits
- **Single-state action / failure audits:**
  - **CureWM** (*Xu et al., Oct 2026*, `arXiv:2610.09134`): Failure insensitivity / excessive optimism under perturbed actions from a single state; repairs by fine-tuning the world model.
  - **Round-Trip Check** (*Tian et al., Nov 2026*, `arXiv:2611.27124`): Over-optimized latent plans act as adversarial examples exploiting model errors.
  - **Do Latent World Models Really Select the Right Actions?** (*Zhang & Li, Sep 2026*, `arXiv:2609.05461`): Direct simulator evaluation of model-ranked action candidates (threatens any naive single-state action-ranking claim!).
  - **LeWM Misjudgment** (*Lei, Dec 2026*, `arXiv:2612.32755`): Hidden velocity, action distinctions, scoring errors, and realized-endpoint rescoring — **includes `DINO-WM` experiments**.
- **Optimizer & horizon confounders:**
  - **Measuring the Planner** (*Yin et al., Nov 2026*, `arXiv:2611.41001`): Separates optimizer error from world-model error; documents 5-step action-block bias (`rate-matched` planning is mandatory).
  - **The Planning Limits of Latent World Models** (*Alrasheed et al., Sep 2026*, `arXiv:2609.39235`): Horizon-dependent planning failures occur **even with perfect prediction**.
- **Reactive stall fixes:** **EKR** (*Zhao et al., Nov 2026*, `arXiv:2611.22470`) and **When World Models Stall** (*Lin et al., Dec 2026*, `arXiv:2612.37206`).
- **Representation geometry & cue loss (closest threats!):**
  - **SCALE** (*Hu et al., Aug 2026*, `arXiv:2608.16287`): Shows task-relevant information can remain **decodable** while contributing little to latent distance — directly ruling out naive "small distance = encoder erased it" claims!
  - **Topology Governs Steerability** (*Das & Khetan, Dec 2026*, `arXiv:2612.18975`): Geometry/topology of single physical variables in `V-JEPA 2`.
  - **Tunnel Room** (*Dagade & Gillin, Dec 2026*, `arXiv:2612.42557`): Hand-crafted color-cue benchmark demonstrating lost decision-critical cues and planning failures.

### Branch 4 — QD & Coevolutionary Red-Teaming *(Context Only — Method Paused)*
- **HRI-QD** (`arXiv:2012.04283`), **GAME** (*Anne et al., May 2025*, `arXiv:2505.06617`), **Q-DIG** (*Srikanth et al., Mar 2026*, `arXiv:2603.12510`), and **Q-DEG** (*Zhao et al., Oct 2026*, `arXiv:2610.14415`) use QD/coevolution to discover single-policy or VLA failure prompts/environments. Mentioned only as context; **no QD solver is used in this Problem-First diagnostic study**.

### Summary Positioning Table

| Work | Unit of Analysis | Frozen WM on Clean Standard Envs? | Natural Planning Occupancy? | Alternative-Action Regret Challenge? | Separates Preserved vs. Missing Info? |
|---|---|---|---|---|---|
| **LNDI Diagnostic (This Study)** | **Paired, shared-goal histories $(h_1, h_2)$** | **Yes (`DINO-WM`: `Wall`, `Push-T`, opt. `PointMaze`)** | **Yes (prospective shared-goal MPC bank)** | **Yes (finite-library $\mathcal{R}_{\text{shared}}, \mathcal{R}_{\text{first}}$)** | **Yes (T0–T4 + `Pred→Realized→Phys` bridge)** |
| `Tunnel Room` (`2612.42557`) | Single state + cue edit | Hand-crafted cue room | No (controlled probe) | No | Cue intervention only |
| `SCALE` (`2608.16287`) | Single-state geometry | Yes | Partial | No | Decodable vs distance-weighted |
| `Select Right Actions` (`2609.05461`) | Single state × candidates | Yes | Yes | Single-state ranking | No |
| `LeWM Misjudgment` (`2612.32755`) | Single state × actions | Yes (`LeWM` + `DINO-WM`) | Partial | Action scoring audit | Velocity / endpoint rescoring |
| `CureWM` (`2610.09134`) | Single state × action grid | Retrained/fine-tuned | No | No | Optimism / failure insensitivity |
| `Round-Trip` (`2611.27124`) | Single state × CEM | Yes | Yes | No | Adversarial latent mirage |
| `Planning Limits` (`2609.39235`) | Single episode | Oracle / latent WM | Yes | Horizon sensitivity | Separates horizon limit |
| `Measuring Planner` (`2611.41001`) | Single episode | Yes | Yes | Optimizer gap | Separates planner vs WM |
| `DBC`/`JEPA-Bisim`/`DSSF` | State representation | Retrained encoder | Varies | No | Learns invariant space |

**Exact Defensible Novelty:** *Paired, shared-goal, execution-verified decision incompatibility measured under natural planning occupancy, challenged against alternative actions, and localized across preserved versus missing information.*

---

## 3. Formal Problem Definitions (Post-Audit v2)

Let $\mathcal{M}$ be a physical environment with reachable full histories $h$, states $s$, observations $o$, feasible block-constant action sequences $a \in \mathcal{U}$ (respecting frameskip $F$), shared goal $g$, and normalized benchmark-aligned physical utility $J(h, a; g) \in [0, 1]$. Let $\mathcal{W} = (E, f_\theta, \mathrm{Cost}_{\text{WM}})$ be a frozen latent world model mapping full history context $h$ (both observations and historical actions!) to predicted return $\widehat{J}(h, a; g) = -\,\mathrm{Cost}_{\text{WM}}(\hat{z}(h, a), E(g))$.

### 3.1 Three Distinct Proximity Metrics (Fixing P0.2)
Never conflate observation distance with total planner input distance:
1. **Observation-Embedding Proximity:** $d_{\text{obs}}(h_1, h_2)$ computed from visual + proprio latents using **fixed retrieval weights frozen separately from planning-objective weights**.
2. **Full Predictor-Input Proximity:** $d_{\text{in}}(h_1, h_2)$ including **historical action embeddings** actually fed to $f_\theta$ (`env_adapter.py:636–659`).
3. **Functional Score Proximity:** $\eta(h_1, h_2) = \sup_{b \in \mathcal{B}} |\widehat{Q}_1(b) - \widehat{Q}_2(b)|$ over a common candidate bank $\mathcal{B}$.

*Finite-Library Decision Bridge (replacing overstated informal claims on Proposition 1 — fixing P0.6):*
> If $\sup_{b \in \mathcal{B}} |\widehat{Q}_1(b) - \widehat{Q}_2(b)| \le \eta$ and state 1's winning action $b_1^*$ exceeds every alternative in $\mathcal{B}$ by margin $> 2\eta$, then any deterministic argmax planner maximizing $\widehat{Q}$ over $\mathcal{B}$ **must also select $b_1^*$ at state 2**.

*(True Unidentifiability / Proposition 1 applies strictly when planner effective inputs are identical, not merely nearby.)*

### 3.2 Candidate Preference Reversal vs. Finite-Library Decision Incompatibility (Fixing P0.3)
Given a **common feasible plan pool** $\mathcal{P}$ and candidate pair $(u, v) \in \mathcal{P}$:
- Physical signed margins: $m_1 = J(h_1, u; g) - J(h_1, v; g)$, $m_2 = J(h_2, v; g) - J(h_2, u; g)$.
- Predicted signed margins: $\hat{m}_1 = \widehat{J}(h_1, u; g) - \widehat{J}(h_1, v; g)$, $\hat{m}_2 = \widehat{J}(h_2, v; g) - \widehat{J}(h_2, u; g)$.

**Crucial distinction:** A **Candidate Preference Reversal** ($\min(m_1, m_2) \ge \gamma$, $\gamma = 0.10$) does **NOT** prove decision incompatibility (e.g., if a third action $w \in \mathcal{P}$ yields $0.92$ on both states while $u,v$ yield $0.90/0.60$, shared regret is `0`!). We therefore separate:
1. **Persistent Preference Reversal:** $\min(m_1, m_2) \ge \gamma$ confirmed across **two independent batches** of `20` prefix-perturbed replays (`≥ 16/20` in **each** batch, reported with Wilson 95% CIs).
2. **Decomposed WM Ranking Failure (Fixing P1.2):** Do **NOT** use a single loose threshold `min(m̂_i) ≤ ε_pred` *(which accepted `3,172/3,200` evaluations and `70/72` reversals in B200!)*. Always report **four disjoint categories**:
   - **Confident Inversion:** $\max(\hat{m}_1, \hat{m}_2) < -\epsilon_{\text{pred}}$
   - **Wrong Sign (at least one side):** $\min(\hat{m}_1, \hat{m}_2) < 0$ (not confident inversion)
   - **Ambiguity (both small):** $|\hat{m}_1| \le \epsilon_{\text{pred}}$ and $|\hat{m}_2| \le \epsilon_{\text{pred}}$
   - **Correctly Discriminated:** $\min(\hat{m}_1, \hat{m}_2) > \epsilon_{\text{pred}}$
3. **Finite-Library Decision Incompatibility (conditional on searched menu $\mathcal{P}$ & continuation budget):**
   - Open-loop shared regret: $\mathcal{R}_{\text{shared}}(\mathcal{P}) = \min_{w \in \mathcal{P}} \max_{i \in \{1,2\}} [\widehat{V}_i - J(h_i, w; g)]$
   - Closed-loop first-block regret: $\mathcal{R}_{\text{first}}(\mathcal{B}, \mathcal{C}) = \min_{b \in \mathcal{B}} \max_{i \in \{1,2\}} [\widehat{V}_i - \widehat{Q}_i(b)]$, where $\widehat{Q}_i(b) = \max_{c \in \mathcal{C}} J(h_i, b \oplus c; g)$ and $\widehat{V}_i = \max_{b \in \mathcal{B}} \widehat{Q}_i(b)$.
   - Always labeled **menu-relative / finite-library** (never claiming global continuous nonexistence).

### 3.3 Three Mechanisms + Missing Utilization Sub-Decomposition
- **Mechanism A (Encoder Information Loss):** Information absent from frozen latent context $z$ (T1) yet decodable from raw model-window observations `o_{t-k+1:t}` + proprio/actions (T2).
- **Mechanism B (History Window Insufficiency):** Information absent from T2 yet recovered by extended history `o_{t-k-Δk+1:t}` + past actions (T3) **strictly outperforming all 3 temporal controls**.
- **Mechanism C (Downstream Prediction / Scoring Failure):** Information **preserved** in frozen latent context (T1 > T0, as guaranteed for `Wall` coordinates!), yet unused by $\mathcal{W}$. Further decomposed via the mandatory diagnostic bridge:
  $$\text{Predicted endpoint score } \widehat{J}_{\text{pred}} \;\longrightarrow\; \text{Realized endpoint latent score } \widehat{J}_{\text{real}} \;\longrightarrow\; \text{Physical utility } J$$
  separating **dynamics predictor error ($f_\theta$)** from **latent goal-cost misalignment ($\mathrm{Cost}_{\text{WM}}(z_{\text{real}}, z_g)$)**!
- **Mixed / Unresolved:** Explicitly permitted; do not force mutually exclusive labels when multiple mechanisms overlap.
