# Paper 2 (`Twin-QD`) — Literature Review & Competitive Positioning

> **Target Venue:** ICML / NeurIPS / ICLR (separate manuscript from Paper 1 `Alibi-GP` — zero dual submission!)
> **Grounding Policy:** Every arXiv ID, author list, date, and abstract fact below is strictly verified from live `export.arxiv.org` metadata retrieved `2026-12-29`. No unverified IDs or fabricated metrics are used.

---

## 1. Five-Theme Literature Review

### Theme 1 — JEPA & Pretrained Latent World Models for Visual Planning
Joint-Embedding Predictive Architectures predict future representations in latent space rather than reconstructing pixels:
- **I-JEPA** (`arXiv:2301.08243`, Assran et al., 2023) established self-supervised latent target prediction without pixel reconstruction.
- **DINO-WM** (`arXiv:2411.04983`, Zhou, Pan, LeCun, Pinto, Nov 2024) trains action-conditioned latent world models over frozen DINOv2 features from offline trajectories for zero-shot test-time planning (`Push-T`, `Wall`, `PointMaze`, `Rope`).
- **V-JEPA 2** (`arXiv:2506.09985`, Assran, Bardes, Fan et al., Jun 2025) scales self-supervised video prediction to action-conditioned planning and control.
- **Recent Architectural & Fast Variants:** **LeWorldModel** (`arXiv:2603.19312`, Maes et al., Mar 2026), **Fast LeWorldModel** (`arXiv:2606.26217`, Gao & Xu, Jun 2026), **LeFlow** (`arXiv:2608.24855`, Huang et al., Aug 2026 — planning via flow matching on LeWM), **IMPULSE** (`arXiv:2610.23968`, Jin & Chou, Oct 2026 — contact-conditioned feature forecasting in V-JEPA 2 space), **LS-JEPA** (`arXiv:2612.40732`, Liu & Wang, Dec 2026 — joint long/short-term forward & inverse dynamics), **Beyond Single Goal Images** (`arXiv:2612.01869`, Höftmann et al., Dec 2026 — learned goal metrics), and **Language-Reasoning JEPA** (`arXiv:2612.35332`, Laitenberger et al., Dec 2026 — extending latent world-model planning to language).

### Theme 2 — The Late-2026 Crisis in Latent World Model Planning (Our Exact Launchpad!)
Between November and December 2026, a wave of independent papers exposed severe, interlocking failure modes of JEPA-style latent planning:
- **Adversarial Mirages — *A Plan or an Adversarial Example?*** (`arXiv:2611.27124`, Tian, Wen, Li, Nov 2026): On released `DINO-WM` and `LeWM`, running more CEM iterations lowers predicted latent cost **yet loses up to half of the problems CEM had already solved** — proving planners exploit adversarial pockets in the world model! Trains a lightweight **action-reconstruction network** and applies its round-trip discrepancy as a **planning penalty**.
- **Closed-Loop Stalls — *When World Models Stall*** (`arXiv:2612.37206`, Lin et al., Dec 2026): Latent planning objectives are Markovian and memoryless; model mismatch, non-convex latent geometry, or multi-branch scale asymmetries trap receding-horizon controllers in **closed-loop limit cycles (stalls)**.
- **Memory-Based Escape — *Episodic Kernel Repulsion (EKR)*** (`arXiv:2611.22470`, Zhao et al., Nov 2026): Adds a training-free top-$k$ Gaussian repulsion penalty against a novelty-gated episodic memory of visited latents to escape flat basins behind walls and dead ends.
- **Planner vs. Model Separation — *Measuring the Planner*** (`arXiv:2611.41001`, Yin et al., Nov 2026): Bounds the planner's share of failed episodes on `Push-T`, `Wall`, and `PointMaze`, and documents a crucial structural bias: these models **read actions in blocks of five** and training actions vary mostly from block to block.
- **Action Misjudgment & Representation Loss:** **How World Models Misjudge Actions (LeWM)** (`arXiv:2612.32755`, Lei, Dec 2026) shows realized-endpoint scoring ranks actions better than predicted-endpoint scoring across `Reacher`, `TwoRoom`, `Cube`, and `Push-T`. **Tunnel Room** (`arXiv:2612.42557`, Dagade & Gillin, Dec 2026) proves JEPA models learn *where tunnels are* separately from *where small color/shape cues lead*. **Topology Governs Steerability** (`arXiv:2612.18975`, Das & Khetan, Dec 2026) analyzes causal geometry of physical variables in `V-JEPA 2`.

*Unified Gap Across Theme 2:* Existing works either **diagnose passive failures** (`2611.27124`, `2612.32755`, `2612.42557`), **bound planner error** (`2611.41001`), or **patch single-trajectory replanning reactively after stalling** (`2612.37206`, `2611.22470`). None **actively coevolves physically realizable pairs of histories + discriminating future actions to expose latent-near preference reversals**, nor distills those grounded counterexamples into a **proactive, multi-corridor QD planner**!

### Theme 3 — Representation Robustness & Latent State Construction
- **DSSF** (`arXiv:2612.42044`, Zhang et al., Dec 2026) improves latent state construction to filter out task-irrelevant backgrounds and distractors in JEPA visual planning. Complementary to `Twin-QD`: even clean, distractor-free representations can collapse physically distinct contact/hysteresis states requiring opposite actions.

### Theme 4 — Quality-Diversity, Cooperative Coevolution & Black-Box Optimization
- **MAP-Elites** (`arXiv:1504.04909`, Mouret & Clune, 2015) illuminates diverse high-performing niches across low-dimensional behavior descriptors.
- **QD Scenario Generation & State Abstraction Precursors:** **Fontaine & Nikolaidis** (`arXiv:2012.04283`, Dec 2020) pioneered QD-generated robotic failure scenarios in shared autonomy; **Abel, Hershkowitz, & Littman** (`arXiv:1701.04113`, Jan 2017) formalized approximate state abstraction bounds. `Twin-QD` extends beyond prior scenario generation by **actively coevolving paired latent-near decision-reversal witnesses (`R_first` + `R_shared` regret challengers)** and testing **downstream risk distillation** into held-out closed-loop planning!
- **CMA-ME** (`arXiv:1912.02400`, Fontaine, Togelius, Nikolaidis, Hoover, GECCO 2020) and **CMA-MAE** (`arXiv:2205.10752`, Fontaine & Nikolaidis, GECCO 2023) attach full-covariance CMA-ES emitters with soft archive-value annealing ($\alpha$) to illuminate continuous high-dimensional spaces without prematurely abandoning objective quality.
- **JEPA as a Transferable Optimizer (`JEPA-PS`)** (`arXiv:2611.23608`, Debnath & Choudhury, Nov 2026) uses JEPA to learn black-box optimization from reward-agnostic pretraining — opposite direction from `Twin-QD` (we use Coevolutionary QD to *audit and steer* JEPA world models!).
- **Generic Hyperparameter Tuning Collision Check:** **InferOpt** (`arXiv:2610.04473`, Chen et al., Oct 2026) tunes static LLM serving configurations — completely unrelated to coevolving physical trajectory pairs and future action discriminators inside continuous world models.

---

## 2. Nine-Column Competitive Positioning Matrix

| Method (`arXiv ID`) | Primary Goal | Active Search for Failure Witnesses? | Decision-Reversal Criterion? | Separates Regime A (Markov) vs B (Hysteresis)? | Grounded Risk Distillation? | EC / QD Role | Planner / Loop Architecture | Requires Retraining World Model? |
|---|---|---|---|---|---|---|---|---|
| **`Twin-QD` (Paper 2, Proposed)** | **Expose latent-near preference reversals & navigate blind spots** | **Yes** (cooperative coev) | **Yes** (signed $\min m_i \ge \gamma$, $\min \hat{m}_i \le \epsilon_{\text{pred}}$) | **Yes** (empirically diagnosed A / B / C!) | **Yes** (action-specific regret head $R_{\text{twin}}$) | **Coevolutionary `CMA-MAE` (2-pop + multi-corridor planner)** | Multi-corridor QD + feasibility-checked switching | **No** (frozen WM; lightweight $R_{\text{twin}}$) |
| `Round-Trip Check` (`2611.27124`) | Penalize adversarial latent plans | No | No | No | Trained action-reconstruction penalty | None | CEM + round-trip penalty | No |
| `When World Models Stall` (`2612.37206`) | Prevent closed-loop stalls | No (runtime history) | No | No | No | None | Execution-conditioned replanning | No |
| `EKR` (`2611.22470`) | Escape flat/wall latent traps | No | No | No | Episodic memory kernel | None | Receding-horizon + top-$k$ repulsion | No |
| `LeWM Misjudgment` (`2612.32755`) | Audit action ranking errors | Manual/controlled probes | Action ranking only | Partial (4 envs) | No | None | Analysis + endpoint scoring | No |
| `Tunnel Room` (`2612.42557`) | Probe preserved visual cues | Hand-crafted benchmark | No | Cue-loss only | No | None | Diagnostic benchmark | No |
| `Measuring the Planner` (`2611.41001`) | Bound planner vs model error | No (5-step block analysis) | No | No | No | None | Planner competence audit | No |
| `DSSF` (`2612.42044`) | Denoise latent state | No | No | No | No | None | Visual state encoder | Yes (state construction) |
| `DINO-WM` / `V-JEPA 2` (`2411.04983` / `2506.09985`) | Base latent world models | No | No | No | No | None | Standard CEM / GD | Base pretrained WM |

---

## 3. Adversarial Reviewer Preemption Playbook (Top 6 Attacks)

1. **"On `Push-T`, doesn't `DINO-WM` omit some physical state variables, making Regime A vs B ambiguous?"**
   *Defense:* Correct — we **never assume** Markov sufficiency from context length $k$! Instead, **Mechanisms A, B, and C are assigned *experimentally post-hoc*** via controlled probes comparing raw observation, frozen latent, extended history, and privileged simulator state on identical held-out witnesses.
2. **"Couldn't open-loop divergent futures $(u, v)$ still share a safe *first action block* under receding-horizon MPC?"**
   *Defense:* Yes! We explicitly separate **open-loop regret $\mathcal{R}_{\text{shared}}$** from **closed-loop first-block regret $\mathcal{R}_{\text{first}} = \min_b \max_i [V_i - Q_i(b)]$** (where $Q_i(b) = \max_c J_i(b \oplus c)$), and prioritize first-block witnesses when training the action-specific risk head $R_{\text{twin}}$!
3. **"Why not use ungrounded latent perturbations ($\delta_t^\top \Sigma_{\text{err}}^{-1}\delta_t \le \rho^2$) instead of simulator-grounded witnesses?"**
   *Defense:* Our impossibility proposition proves that any planner observing only a shared predictor and ungrounded perturbation ball must output identical decision distributions on two environments with opposite true optima. Whether simulator-grounded $R_{\text{twin}}$ beats ungrounded residual noise in practice is tested directly as an empirical hypothesis!
4. **"What about `DINO-WM`'s 5-step action-block training & *search-distribution* bias (`arXiv:2611.41001`)?"**
   *Defense:* `2611.41001` shows the key is **rate-matched search** (one decision per block, not merely tensor shape!). All Stage-1/Stage-2 comparisons include **rate-matched CEM**, **held-block CMA-ES**, and matched spline controls while logging block-mean variance, within-block variation, clipping, and training-range violations — and we respect each environment's actual frameskip (`Push-T/PointMaze/Wall`: `frameskip=5`; `Rope`: `frameskip=1`!).
5. **"Couldn't `Natural Nearest-Neighbor Retrieval + Alternating Best-Response CMA-ES` replace 2-population coevolution?"**
   *Defense:* Both are **mandatory Stage-1 killer baselines** at strictly matched simulator transitions, ViT encodings, predictor rollouts, and reset counts! We also measure *natural-pair prevalence* separately from evolutionary discovery frequency so we never exaggerate rarity.
6. **"Isn't `R_twin` just overfitting to the specific training environments?"**
   *Defense:* Strict **Train-Layout → Held-Out Test-Layout separation** (unseen obstacle geometry, object starts, and goals), plus a **Shuffled-History control** (proving genuine state/history signal vs. added network capacity) and **Cross-Planner Replay** (`2611.41001` — checking witnesses break `CEM`, `GD`, and `CMA-ES` alike!).
