# Paper 2 (`Twin-QD`) — Motivation, Formal Theory & Mathematical Analysis

> **Central Hypothesis:** Several failure modes documented across late-2026 latent world-model benchmarks — adversarial cost collapse (`arXiv:2611.27124`), closed-loop limit cycles (`arXiv:2612.37206`), endpoint ranking inversions (`arXiv:2612.32755`), and cue erasure (`arXiv:2612.42557`) — admit a **candidate unifying mechanism**: **latent-near preference reversals** where two physically realizable histories $(h_1, h_2)$ map to nearby latents $(E(h_1) \approx E(h_2))$ while requiring **incompatible optimal actions** under real environment dynamics. Cooperative coevolutionary Quality-Diversity (`Twin-QD`) tests this mechanism empirically and distills discovered witnesses into an action-specific planning risk model.

---

## 1. Three Experimentally Assigned Failure Mechanisms (Never Assumed a Priori!)

A model's context length $k$ does **not** guarantee Markov sufficiency: a simulator can be Markov internally while standard observations omit variables (e.g., `DINO-WM`'s `Push-T` exposes agent velocity but omits full block-dynamics state), and discarding a visible color cue is *spatial encoder loss* even in a Markov environment. We therefore assign mechanisms **experimentally post-hoc** by comparing four probes — *(i) raw observation context, (ii) frozen latent $E(h)$, (iii) extended past observation/action history, and (iv) privileged simulator state* — on identical held-out witnesses:

| Mechanism | Operational Diagnostic (Post-Hoc!) | Meaning |
|---|---|---|
| **Mechanism A (Encoder Representation Loss)** | Raw current observation context suffices, yet frozen latent $E(h)$ fails to separate $(h_1, h_2)$ | Spatial/contact/cue aliasing inside the encoder |
| **Mechanism B (Insufficient History Window)** | Current observation context fails too, yet extended past observations/actions recover the reversal | Temporal/hysteresis information lost outside encoder window |
| **Mechanism C (Predictor / Cost Exploitation)** | Linear/nonlinear probe on frozen $E(h)$ *retains* the distinction, yet predictor $f_\theta$ or planning cost fails to exploit it | Dynamics/metric error rather than encoder erasure |

---

## 2. Formal Definitions: From Divergence to True Decision Incompatibility

Let $h_1, h_2$ be two **physically reachable** environment histories obeying all simulator constraints from valid resets, carrying the **full context window** expected by $E$. Let $z_i = E(h_i)$ denote the encoded planning state, let $g$ be a shared goal image/state, and let $u, v \in \mathcal{U}$ be two feasible future action sequences (aligned with the world model's action-block structure, e.g., blocks of 5 steps on `DINO-WM` per `arXiv:2611.41001`).

Denote:
- **Normalized true simulator return:** $J_i(u) \in [0, 1]$, defined explicitly per environment via calibrated min-max clipping (e.g., `Push-T` IoU coverage, `Wall`/`PointMaze` normalized negative goal distance clipped to `[0, 1]`, `Rope` normalized negative Chamfer distance clipped to `[0, 1]`),
- **World-model predicted return:** $\widehat{J}_i(u) = -\,\mathrm{Cost}_{\text{WM}}(\widehat{z}_i(u), z_g)$, **calibrated independently** to its own natural-pair margin scale (never equated raw to physical return units!).

### 2.1 Definition 1 — Latent-Near Preference-Reversal Witness
Define the **signed physical preference margins** $m_1 = J_1(u) - J_1(v)$ and $m_2 = J_2(v) - J_2(u)$, and their **signed predicted margins** $\hat{m}_1 = \widehat{J}_1(u) - \widehat{J}_1(v)$ and $\hat{m}_2 = \widehat{J}_2(v) - \widehat{J}_2(u)$. A tuple $(h_1, h_2, u, v, g)$ (canonicalized so $m_1 \ge m_2$) is a **$\gamma$-Latent-Near Preference-Reversal Witness** if all four hard predicates hold:
1. **Latent Proximity:** $d_0 = d(E(h_1), E(h_2)) \le \tau_0$, where $\tau_0 = \max(\text{5th pct conditional natural-pair } d_0,\, 10^{-6})$ (explicit zero-distance guard; proximity alone does *not* prove impossibility of separation by a downstream probe!).
2. **Signed Predicted Blindness:** $\min(\hat{m}_1, \hat{m}_2) \le \epsilon_{\text{pred}}$, with $\epsilon_{\text{pred}}$ frozen as the **10th percentile of positive predicted margins** on `Set B` natural pairs (separately classifying *confident inversion*: $\max(\hat{m}_1, \hat{m}_2) < -\epsilon_{\text{pred}}$; *ambiguity*: both $|\hat{m}_i| \le \epsilon_{\text{pred}}$; and *one-sided failure*: otherwise).
3. **Strict Real-Physics Preference Reversal:** $\min(m_1, m_2) \ge \gamma$ with $\gamma \ge 0.10$ ($10\%$ of normalized return range).
4. **Local Reset Persistence:** Across `M_rep = 20` independent small physical reset perturbations around $(h_1, h_2)$, the reversal persists in **`≥ 16/20` (`80%`)** of replays *(reported honestly with its Wilson 95% CI `[58.4%, 91.9%]`, and independently reconfirmed on fresh perturbations — never treating `16/20` as proof of true persistence `≥ 80%`, since true `p=0.70` still passes `≥16/20` `23.75%` of the time!)*.

### 2.2 Definition 2 — Open-Loop Shared Regret ($\mathcal{R}_{\text{shared}}$) & Closed-Loop First-Block Regret ($\mathcal{R}_{\text{first}}$)
First estimate per-history reference values $V_i \approx \max_{v \in \mathcal{U}} J_i(v)$ **independently** via multi-start `CMA-ES` and freeze them. Then evaluate:
- **Open-Loop Shared-Action Regret (correcting $\min(J_1, J_2)$ mismatch!):**
  $$\mathcal{R}_{\text{shared}}(\mathcal{U}) = \min_{w \in \mathcal{U}} \max_{i \in \{1, 2\}} \left[V_i - J_i(w)\right].$$
  Challenged directly by minimizing $\max_i [V_i - J_i(w)]$ (NOT $\max \min_i J_i(w)$ — when $(V_1, V_2) = (1.0, 0.5)$, action `(0.80, 0.40)` has regret `0.20` while `(0.55, 0.50)` has regret `0.45`!). We include $u, v$ in $\mathcal{U}$ and report residual regret conditional on the searched library & budget (never claiming nonexistence over all continuous actions).
- **Closed-Loop First-Block Regret (Directly Links Stage 1 to Receding-Horizon MPC!):**
  $$\mathcal{R}_{\text{first}} = \min_{b} \max_{i \in \{1, 2\}} \left[V_i - Q_i(b)\right], \qquad Q_i(b) = \max_{c} J_i(b \oplus c),$$
  where $b$ is the **first actually committed action block** and $c$ is a history-specific continuation. **Prioritize high-$\mathcal{R}_{\text{first}}$ witnesses** when training Stage-2 $R_{\text{twin}}$!

---

## 3. Proposition 1: Impossibility Result for Ungrounded Robustness

**Proposition 1 (Unidentifiability Under Shared Predictor & Perturbation Ball).** *Let $\mathcal{E}_1$ and $\mathcal{E}_2$ be two environments sharing an identical latent encoder $E$, frozen dynamics predictor $f_\theta$, goal $z_g$, and ungrounded latent perturbation set $\mathcal{B}(z, a) = \{\delta : \delta^\top \Sigma_{\text{err}}^{-1}\delta \le \rho^2\}$, yet possessing **disjoint optimal-action sets** ($A_1^* \cap A_2^* = \varnothing$). Then any planner $\pi(E, f_\theta, z_g, \mathcal{B})$ observing only those shared quantities induces the **exact same action distribution** in both environments and must suffer strictly positive regret in at least one.* $\square$

*(Proof is immediate by symmetry of inputs to $\pi$.)* This clean information-theoretic limitation shows that resolving blind spots shared across identical predictor landscapes requires **additional distinguishing information** (simulator-grounded witness distillation $R_{\text{twin}}$ is *one* candidate source — evaluated empirically against ungrounded residual noise and alternative signals in Stage 2!).

---

## 4. Why Cooperative Coevolution + `CMA-MAE` Is Hypothesized to Help (Falsifiably Tested!)

Finding latent-near preference reversals can involve **strong partner coupling**: a twin pair $(h_1, h_2)$ may show little reversal under typical random futures, while a specific future action pair $(u, v)$ exposes it sharply (we explicitly **measure** random-partner success probability and partner-interaction variance instead of assuming it is zero!).

- **Why simpler optimizers are hypothesized to struggle (all benchmarked directly!):**
  - **Exact Enumeration:** Continuous paired history × continuous actions — intractable.
  - **Gradient Descent (GD):** Differentiating through $f_\theta$ alone cannot optimize non-differentiable contact physics and may exploit model errors (`2611.27124`).
  - **Unimodal `CEM`:** May collapse onto a single aliasing corner, reducing failure-mode diversity.
  - **`BO / TPE`:** Poor scaling on high-D non-stationary partner-coupled discontinuous returns.
  - **`k-DPP`:** Passive subset selection only — cannot synthesize new discriminating futures $(u, v)$.
- **Toughest Non-Coevolutionary Competitor:** **`Natural NN Retrieval + Alternating Best-Response CMA-ES`**, evaluated strictly head-to-head at matched simulator transitions, resets, ViT encodings, predictor rollouts, and wall-clock time.
