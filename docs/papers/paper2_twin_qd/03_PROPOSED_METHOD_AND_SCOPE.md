# Paper 2 (`Twin-QD`) — Locked Paper Scope & Complete Method Specification

> **Title (Working):** *Exposing and Navigating Latent Blind Spots: Coevolutionary Decision-Incompatibility Illumination and Bifurcation-Aware Planning for JEPA World Models*
> **Target Venue:** **ICML** (`8` content pages) / **NeurIPS or ICLR** (`9` content pages; design an **`8`-page core** so it fits ALL three seamlessly, with extended matrices, secondary models & galleries in appendix!). *Note:* `ICML 2027` deadline (`Jan 22`) overlaps `GECCO 2027` (`Jan 25`); target the **next realistic ML cycle (`NeurIPS` / `ICLR` / `ICML 2028`)** unless a verified `8`-page result finishes early!
> **Track Role:** Independent flagship ML + EC paper (**zero overlap & zero dual submission** with Paper 1 `Alibi-GP` at GECCO 2027!).

---

## 1. Locked Scope & 8-Page Core Blueprint (Venue-Portable!)

| In-Scope (Committed) | Out-of-Scope (Explicitly Excluded) |
|---|---|
| Frozen pretrained JEPA/latent world models (`DINO-WM` primary on `Push-T`/`Wall`/`PointMaze`; `Rope` separate gate; `LeWM`/`Tunnel Room` & `V-JEPA 2-AC` secondary contracts) | Pretraining a new foundation video/visual world model from scratch |
| Two-stage pipeline: **Stage 1** coevolutionary witness atlas + **Stage 2** action-specific, grounded planning risk head $R_{\text{twin}}(z_t, a_t, z_g)$ | Fine-tuning backbone world-model weights via RL |
| Post-hoc experimental assignment of Mechanisms **A / B / C** (encoder loss / history window / predictor error) | Assuming Markov sufficiency from context length $k$ |
| Strict **Set A (Train) → Set B (Dev/Pilot) → Set C (Locked Test)** separation *(distinguishing layout vs. reset generalization + disclosing pretraining overlap!)* | Using `Set C` for any pilot, threshold, or checkpoint choice |
| Separate accounting of primitive transitions, resets/restores, ViT encodings, batch-adjusted predictor transitions, backward passes & wall-clock time | Conflating cheap batched latent rollouts with expensive pixel+physics calls |

**8-Page Core Layout (ICML/NeurIPS/ICLR Portable):** `p.1` Intro + Teaser (`Fig 1`) · `p.2` Related Work & Problem Framing · `p.3` Formal Definitions ($\gamma$-Witness, $\mathcal{R}_{\text{shared}}$, $\mathcal{R}_{\text{first}}$, Prop 1 Impossibility) · `p.4–5` Two-Stage `Twin-QD` (Alg 1 + Alg 2, Risk Target & Safe Switching) · `p.5–6` Stage-1 Atlas & Coevolution vs Baselines (`Fig 2–3`, Table 1) · `p.7` Stage-2 Closed-Loop Planning & Transfer (`Fig 4`, Table 2) · `p.8` Mechanisms A/B/C, Controls, Limitations & Conclusion *(9-col matrix, full proofs, secondary models & extended galleries in Appendix)*.

---

## 2. Stage 1 — Grounded Coevolutionary Decision-Incompatibility Illumination

### 2.1 Twin Constructor Genomes (Population A — Anchor-Prefix Design; Engineering Target: Reduce ViT Calls!)
Instead of rolling out two independent 16-primitive full-episode pixel histories, each constructor genome builds twins from a **shared reachable anchor state**:
- **Anchor Prefix $a_{\text{pre}}$:** Shared feasible trajectory reaching an interaction zone, generated once per anchor.
- **Divergent Short Suffixes $(\Delta a_1, \Delta a_2)$:** Two short continuous perturbations honoring **actual environment frameskip $F$** (`Push-T/PointMaze/Wall`: `F = 5`, `rate-matched` 1 decision per block per `arXiv:2611.41001`!; `Rope`: `F = 1`) producing valid histories $(h_1, h_2)$ with full model context $k$.
- **Latent Pre-Screening Gate:** Encode $(h_1, h_2)$ after verifying physical validity; discard pairs with $d_0 > 2\tau_0$ **before** running discriminator rollouts (target speedup measured empirically in pilot; every ViT encode & physics step is logged!).

### 2.2 Paired Decision Discriminator Genomes (Population B — Fixed Dimension per Horizon!)
Each discriminator genome encodes a **pair of feasible, rate-matched block-constant future action sequences** $(u, v)$ for model horizon $B = H / F$ blocks (e.g., for `DINO-WM` `Push-T`, `F=5, B=3` or `4`, 1 decision vector per 5-step block: `D_disc = 2 × B × d_a`, e.g., `12–16D` for `2D` actions; optional spline ablation explicitly parameterized at fixed dim `D_disc = 2 × B × n_knots × d_a` — e.g., `64D` for `B=4, n_knots=4, d_a=2` — **no dynamic knot insertion breaking CMA-ES covariance!**).

### 2.3 Cooperative Coevolutionary `CMA-MAE` Loop (Algorithm 1 — Complete Pseudocode Spec!)
- **Separate Tuple Archive ($\mathcal{A}_{\text{wit}}$) vs. Optimizer Archives ($\mathcal{A}_A, \mathcal{A}_B$):**
  - `CMA-MAE` emitters (`arXiv:2205.10752`, soft threshold annealing $\alpha = 0.05$) optimize continuous Population A and Population B separately with **fixed-dimensional covariance**, alternating updates every `g_alt` generations.
  - All evaluated tuples $(h_1, h_2, u, v)$ passing **hard confirmation predicates** enter a separate **Witness Archive $\mathcal{A}_{\text{wit}}$** (`10 × 5 × C` cells) indexed strictly by simulator-observable descriptors: *(1) $d_0 / \tau_0 \in [0, 1]$, (2) divergence step $t_{\text{div}} / H \in [0, 1]$ (`= 1.0` if never diverges above threshold!), (3) discrete interaction category*. Deterministic tie-breaking: keep tuple with higher $\min(m_1, m_2)$ (then smaller $d_0$).
- **Symmetric Partner Aggregation & Non-Circular Hall-of-Fame (Fixed N1!):**
  - Initialize both Hall-of-Fame buffers (`FIFO cap 64`) at generation `0` with `8` random valid individuals (`empty-HoF` guard!).
  - Alternating update cadence: **`g_alt = 5` generations** (`A` updates while `B` freezes, then swap).
  - Every `5` generations, append top-`2` **provisional search elites** (passing `Score >= γ` + `d_0 <= τ_0`, *not* requiring deferred H40–48 confirmation!) from each population to its HoF buffer.
  - Each candidate in **A** or **B** is evaluated against `n_p = 8` partners (`4` active + `2` HoF + `2` random from the opposite population); fitness = **max** search score across partners (`mean` over top-2 ablated).
  - **Action Orientation Canonicalization (Fixed P0.6!):** Always compute both orientations `(u, v)` and `(v, u)`, pick `argmax_{swap} min(m_1, m_2)`, then evaluate signed predicted margins `(\hat{m}_1, \hat{m}_2)` in that **exact chosen orientation**!
  - **Continuous Search Fitness (Strictly Separated from Hard Confirmation!):**
    $$\mathrm{Score}(h_1, h_2, u, v) = \min(m_1, m_2) - \lambda_{\text{pred}}\,\max\!\big(0,\, \min(\hat{m}_1, \hat{m}_2) - \epsilon_{\text{pred}}\big) - \lambda_{\text{lat}}\,\max(0, d_0 - \tau_0).$$
    *(Infeasible candidates receive $-\infty$; `Score > 0` never qualifies a tuple as a Witness unless ALL hard Boolean predicates of Definition 1 hold simultaneously during confirmation AND perturbation replay!)*
- **Post-Discovery Stress Tests (Required Before Archiving into Confirmed Atlas):**
  1. **Minimal-Witness Pruning:** Greedily drop unnecessary prefix/suffix blocks while preserving all hard predicates.
  2. **20-Perturbation Robustness Replay** (+ **independent fresh reconfirmation** on final selected witnesses!).
  3. **Regret Challengers (`min_w max_i [V_i - J_i(w)]`!):** Freeze independently estimated $V_i \approx \max_{v'} J_i(v')$, include $\{u, v\}$, and run multi-start `CMA-ES` minimizing maximum regret for both **open-loop $\mathcal{R}_{\text{shared}}$** and **closed-loop first-block $\mathcal{R}_{\text{first}}$**!

---

## 3. Stage 2 — Action-Specific Grounded Risk Head & Safe Multi-Corridor `CMA-MAE`

### 3.1 Action-Specific, Goal-Conditioned Risk Target $R_{\text{twin}}(z_t, b_t, z_g)$ (Zero Ambiguity & Zero Leakage!)
*Fixes causal ambiguity (never label BOTH the good and bad action inside a twin neighborhood as "harmful"!):*
- Collect confirmed `Set A` witnesses (prioritizing high-$\mathcal{R}_{\text{first}}$).
- **Exact Single Primary Target (Horizon-Matched Continuation Regret — Fixed P0.9 & N3!):**
  Using **only** inference-time features `(z_t, b_t, z_g)` (**NO realized $z_{t+1}$!**), train $R_{\text{twin}}(z_t, b_t, z_g)$ to estimate **conditional expected continuation regret**:
  $$r_i(b_t) = \operatorname{clip}\!\big(V_i - Q_i(b_t),\, 0,\, 1\big), \qquad Q_i(b_t) = \max_c J_i(b_t \oplus c).$$
  *(Never mix full-horizon $V_i$ against single-block $J_i(b_t)$, and explicitly note that under genuine aliasing where identical $(z_t, b_t, z_g)$ receive conflicting labels across twins, the deterministic head estimates **conditional expected regret** — report label-conflict rate & calibration stratified by Mechanisms A/B/C!)*
- **Hard-Matched Negatives:** Pair every positive `(z_t, b_bad, z_g)` with **(a) the corresponding good action `b_good` from the *exact same state & goal*** plus **(b) negatives matched on contact category, physical proximity, goal distance, action magnitude, horizon, and mined by the *same* optimizer!**
- **Model & Calibration:** 3-layer MLP ensemble (`3` seeds; latency measured empirically in pilot — target low ms batched), evaluated for **calibration on independent natural and planner-induced `Set B` trajectories** before freezing for `Set C`!

### 3.2 Multi-Corridor `CMA-MAE` Planner (Algorithm 2 — Safe Operational Spec!)
At planning time from observed $z_0 = E(h_0)$ toward goal $z_g = E(g)$:
1. **Plan Objective (Sum Over Model Transitions $B = H/F$!):**
   $$\mathcal{L}_{\text{plan}}(b_{0:B-1}) = \|\hat{z}_B - z_g\|_2^2 + \beta \sum_{t=0}^{B-1} R_{\text{twin}}(\hat{z}_t, b_t, z_g) + \lambda_{\text{rt}}\,\mathrm{RT}(b_{0:B-1}),$$
   *(where $\mathrm{RT}$ is the trained action-reconstruction penalty from `2611.27124`, ablated cleanly at $\lambda_{\text{rt}} = 0$!).*
2. **Waypoint-Diversity Archive:** Indexed by *(PCA projection of discrete midpoint $\hat{z}_{\lfloor B/2 \rfloor}$, action smoothness/energy)* — explicitly termed **waypoint diversity** (never claiming unproven topological homotopy invariance!).
3. **Operational Safe Corridor-Switching Spec (Zero Privileged Geometry at Inference!):**
   - **Stall trigger:** Sliding window `W = 3` executed blocks with predicted-vs-real latent error `> ε_stall` OR goal-distance decrease `< δ_prog` (`Set B`-tuned).
   - **Cooldown / budget:** Max `1` switch per `W` blocks; total switch compute charged strictly inside the planner's predictor/wall-clock budget.
   - **Candidate check:** Shift remaining action suffixes from the top-scoring distinct waypoint archive cell, project strictly to known workspace/action box constraints (zero privileged collision/simulator calls!), and run **`1–2` warm-start CMA-ES micro-iterations from current real $z_t^{\text{real}}$** before selecting. Fallback if none improves predicted cost: standard warm-start MPC from $z_t^{\text{real}}$.

### 3.3 Four-Condition Mechanism Control (Fixing Simple Shuffled-History Flaw!)
Compare **identical trainable heads over frozen backbones** across 4 consistently trained-and-evaluated conditions:
1. **Real extra history** ($k + \Delta k$ real past frames + actions + positional encoding),
2. **Repeated-current-frame control** (identical input shape/capacity, no extra temporal info),
3. **Within-episode permuted history** (isolates temporal order vs. appearance),
4. **Matched cross-episode history** (kills distribution-shift/capacity confounders!).
*(Report privileged simulator-state probe strictly as a **diagnostic reference**, not a guaranteed global optimum.)*
