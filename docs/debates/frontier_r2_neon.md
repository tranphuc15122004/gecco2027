Cross-examination of [frontier_ea_ideation_brief.md](file:///home/tuantb/gecco2027/docs/debates/frontier_ea_ideation_brief.md), [frontier_r1_astra63.md](file:///home/tuantb/gecco2027/docs/debates/frontier_r1_astra63.md), and [frontier_r1_neon.md](file:///home/tuantb/gecco2027/docs/debates/frontier_r1_neon.md).

**Headline verdict:** Astra and Neon independently converged on the exact same three frontiers (**dLLMs**, **JEPA World Models**, **Flow Matching**) and independently abandoned Looped LLMs (zero cached checkpoints + fast-moving Dec-2026 wave `2612.33405`/`2612.44397`). Yet **none of the 6 solo Round-1 proposals survives hostile review intact**—including all three of my own (`CaRe-GP`, `Co-CMA-MAE`, `Shell-Evo`), two of which contain outright mathematical or technical errors that would trigger desk-level technical rejection at GECCO or ICML/NeurIPS. Fortunately, on both **dLLMs** and **JEPA**, Astra's and Neon's fatal flaws are exact mirror images: fusing the matched pairs yields two genuinely scoop-proof `9+/10` papers.

---

## 1. Unified Scorecard Table (All 6 Solo Proposals + 3 Fused Hybrids)

> **Scale:** All columns `1–10`. For **Collision Risk**, **higher = worse** (`1` = wide-open white space, `10` = dead-on scoop). Scores reflect *post-autopsy* reality before any fixes for the 6 solo proposals, and post-fix strength for the 3 hybrids.

| Proposal | Frontier | Novelty | Scientific Wow | EA Indisp. | GECCO 27d Feas. | ICML/NeurIPS Appeal | Collision Risk ↓ | **Overall GECCO** | **Overall ML** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Astra #1:** *The Alibi Effect* | dLLMs | 8.5 | 8.5 | 7.5 | 7.4 | 7.5 | 5.5 | **7.7** | **7.4** |
| **Neon #1:** *CaRe-GP* | dLLMs | 7.5 | 7.4 | 8.0 | 7.8 | 6.9 | 6.5 | **7.5** | **6.9** |
| **🔥 Hybrid 1: `Alibi-GP`** *(Astra #1 × Neon #1)* | **dLLMs** | **8.8** | **9.0** | **8.9** | **9.2** | **8.4** | **3.0** | **9.0** | **8.4** |
| **Astra #2:** *False Twins* | JEPA | 9.2 | 9.2 | 8.0 | 4.5 | 8.3 | 3.5 | **5.7** | **8.2** |
| **Neon #2:** *Co-CMA-MAE* | JEPA | 8.1 | 7.8 | 8.6 | 5.8 | 7.4 | 5.0 | **6.7** | **7.4** |
| **🔥 Hybrid 2: `Twin-QD`** *(Astra #2 × Neon #2)* | **JEPA** | **9.4** | **9.5** | **9.3** | **5.5** | **9.3** | **2.5** | **7.2** | **9.3** |
| **Astra #3:** *Evolution Without Bias* | Flow | 7.8 | 6.8 | 5.2 | 5.0 | 6.5 | 6.8 | **5.4** | **6.3** |
| **Neon #3:** *Shell-Evo* | Flow | 8.0 | 7.8 | 7.5 | 6.0 | 7.4 | 6.0 | **6.6** | **7.3** |
| **Hybrid 3:** *Exact-Block Shell-Evo* *(Astra #3 × Neon #3)* | Flow | 8.4 | 8.1 | 8.2 | 5.8 | 8.1 | 5.2 | **6.8** | **7.9** |

---

## 2. Ruthless Autopsy & Kill-Shots on All 6 Proposals

### Pair 1: Diffusion LLMs (`dLLMs`)

#### 💀 Autopsy of Neon #1 (`CaRe-GP`) — *Harsh Self-Audit*
1. **Blatant Technical Error ("FlashAttention-Compatible" Claim):** Neon proposes `affinity_backprop(v) = softmax(H_t H_t^T / tau_a) ⊙ 1_{j<i} · v` and claims it is "FlashAttention-compatible without materializing full attention matrices." **False.** Hidden states $H_t \in \mathbb{R}^{L \times 4096}$ have dimension $4096$, whereas FlashAttention caps `head_dim` at $256$. You *must* materialize the $L \times L$ matrix (which is cheap for $L \le 512$, ~1 MB, making the FlashAttention claim doubly embarrassing—an unforced technical error that destroys reviewer trust).
2. **Conceptual Blunder — Autoregressive Bias on Bidirectional dLLMs:** Hardcoding the strictly causal mask $\mathbf{1}_{j<i}$ ("Upstream Lock-In Blindness") imports autoregressive thinking into **bidirectional** masked dLLMs (`LLaDA-8B`, `Dream-7B`). In global or semi-AR dLLMs, a prematurely committed *downstream* token (e.g., an early high-confidence `= 42` or closing syntax token) routinely corrupts *earlier* tokens $j < i$. Forcing unidirectional back-propagation blinds GP to half the failure graph.
3. **Recurrent 3-Tree Evolution Is Unstable & Under-Budgeted:** Simultaneously evolving three coupled trees $(\mathcal{T}_M, \mathcal{T}_U, \mathcal{T}_R)$ where $M_t = \mathcal{T}_M(M_{t-1}, \dots)$ feeds recursively over $T=64\text{–}128$ steps with `exp`/`log` primitives will trigger numerical blowup (`NaN`/saturation) on the vast majority of crossovers. Worse, `50 gens × 48 pop = 2,400` evaluations is far too sparse to solve 3-way epistatic credit assignment ($\mathcal{T}_M$ has zero fitness until $\mathcal{T}_R$ evolves to read it), risking collapse into a degenerate "remask $\approx 0$" local optimum because remasking inside a fixed $T$ budget forces higher parallel unmasking rates later.
4. **Missing Causal Proof & Secret `LOCKR` (`2609.27220`) Collision:** Neon's pilot only measures accuracy plus a correlational "Upstream Lock-In Dissolution Rate." Without a placebo-matched factorial intervention, reviewers will dismiss `CaRe-GP` as "an overengineered GP wrapper around `LOCKR` (`2609.27220`) + `Frequency-Aware Remasking` (`2611.10486`)."
5. **Throughput Extrapolation Trap:** Extrapolating `45,600 rollouts / 68 min` assumes fast batched decoding without per-step Python AST interpretation, hidden-state history buffering ($h_t, h_{t-1}, h_{t-2}$), and per-step $L \times L$ affinity matmuls. Running all three at every step $t=1..T$ will inflate wall-clock by $2\text{–}4\times$.

#### 💀 Autopsy of Astra #1 (*The Alibi Effect*)
1. **Hidden Statistical Confounder in Epistasis $\epsilon_x(A, B)$:** Astra defines $\epsilon_x(A, B) = R_x(A \cup B) - R_x(A) - R_x(B) + R_x(\varnothing)$ and controls mask cardinality by replacing absent sets with matched placebos $P_A, P_B$ ($|S|=12$ across all four arms). **This kills cardinality confounding, NOT additive-threshold confounding!** Suppose $A$ and $B$ simply contain 6 + 6 *independently erroneous* tokens while $P_A, P_B$ contain matched-confidence *irrelevant* tokens. If flipping the final answer obeys a simple additive step threshold $\mathbb{I}(\text{\# errors removed} \ge 9)$, then $R(A \cup P_B)=0$, $R(B \cup P_A)=0$, $R(P_A \cup P_B)=0$, and $R(A \cup B)=1 \implies \epsilon_x = +1$ **with ZERO mutual "alibi" reconstruction between $A$ and $B$!** Proving an *alibi* strictly requires measuring **directional cross-reconstruction**: $P(A \text{ reconstructs wrong } a \mid B\text{ kept}) \gg P(A \text{ reconstructs wrong } a \mid B\text{ masked})$.
2. **The Correct-to-Wrong Regression Killer (Missing Abstention Gate):** At test time, you do not know whether draft $x$ is right or wrong. Firing a 12-token + answer-region repair unconditionally on *every* draft (where 75–85% of GSM8K drafts are already right!) creates lethal arithmetic: rescuing 15% of the 20% wrong drafts yields $+3.0\text{ pp}$, while breaking just 3.5% of the 80% right drafts costs $-2.8\text{ pp}$ (net $+0.2\text{ pp}$ = DOA!). Astra sets a `<4%` regression cap but includes **no trigger/abstention mechanism** in the genotype to avoid touching healthy drafts!
3. **Rigid `6+6` Post-Hoc Budget & The "Simple Number-Deletion" Cliff:** Hardcoding $|A|=6, |B|=6$ tokens on a *completed* draft fails whenever an error propagates across 3 derived equations (`3*14=42`, `42+8=50`), leaving unmasked downstream derivations as third-party alibis, or when the corrected number changes token length. Simultaneously, including math-specific primitives (`SameNumber`, `NextEquation`) invites the lethal reviewer kill-shot: *"Your 48-instruction GP just rediscovered 'remask all repeated numbers in GSM8K.'"*
4. **27-Day Compute Trap:** Astra budgets `0.8–1.3M` short repairs = `80–160 B200 hours` (**3.3–6.7 solid 24/7 GPU-days**), dangerously tight once you add debugging, 4-arm factorial controls, and multi-model confirmation inside a 20-day pre-abstract sprint.

---

### Pair 2: JEPA & Latent World Models

#### 💀 Autopsy of Neon #2 (`Co-CMA-MAE`) — *Harsh Self-Audit*
1. **NUCLEAR MATHEMATICAL KILL-SHOT — Smooth-Mirage Blindness of $\Sigma_{\text{err}}$:** Neon's parasites add latent perturbations $\delta_t$ drawn from a **state-independent** global residual ellipsoid $\delta_t^\top \Sigma_{\text{err}}^{-1} \delta_t \le \rho^2$. Two fatal consequences:
   - *First*, world-model error is violently **state-and-action-dependent** (near-zero in free space, discontinuous at contact corners). A global $\rho$ big enough to simulate contact failure will trivially break *physically valid* free-space plans (inducing minimax paralysis); a small $\rho$ cannot reach real contact errors.
   - *Second*—and far deadlier—**a JEPA world model can be smoothly, confidently, and robustly WRONG!** If the predictor hallucinated a smooth low-curvature passage through an obstacle or mis-modeled contact spin (`2611.27124`, `2612.32755`), its local Jacobian around that mirage can be *flat*! Purely imagined latent perturbations $\delta_t$ only probe *predictor Lipschitz sensitivity*, NOT true latent-vs-physics divergence. `Co-CMA-MAE` will happily certify a smooth mirage as a "broad robust ridge"!
2. **Coevolutionary Instability + Composite Baseline Threat:** Tuning `CMA-MAE` archive learning rate $\alpha$, parasite ellipsoid $\rho$, and hall-of-fame cadence to prevent Red-Queen cycling is notoriously fragile. If `CEM + Round-Trip Check (2611.27124) + Episodic Kernel Repulsion (2611.22470)` plus a 5-member predictor-dropout penalty matches `Co-CMA-MAE`, the coevolution machinery looks gratuitous.
3. **27-Day Uncached Environment Risk:** `DINO-WM` and `V-JEPA 2` are **not cached locally**; getting legacy `pymunk`/`mujoco`/`dm_control` + `DINO-WM` running cleanly under `torch 2.15.0+cu132` on Blackwell `cc=10.0` risks burning 3–6 days before Hour 0 of real science.

#### 💀 Autopsy of Astra #2 (*False Twins*)
1. **NUCLEAR SCIENTIFIC KILL-SHOT — The Quasistatic Markov Vacuity on `Push-T`:** Astra's flagship motivation ("two objects in identical visual configurations, one carrying momentum toward the target, one moving away") **collapses on its own primary benchmark (`Push-T`)**! `Push-T` is a **quasistatic, high-friction Markovian simulator**: once you enforce Astra's own fairness rule ("require full model context $k$-frame history when constructing $z_i$"), two trajectories with visually identical final $k$ frames have **identical physical states**—no hidden momentum exists! On `Push-T` with full context, "False Twins" can ONLY exist via **sub-patch ViT spatial aliasing** (e.g., a 2-pixel T-block corner shift invisible to DINOv2's patch grid that bifurcates clockwise vs. counter-clockwise spin)—which has *nothing* to do with 16-primitive divergent pasts $h_1, h_2$! Failing to separate **Spatial/Contact Aliasing Twins** (Markovian `Push-T`/`Wall`) from **Temporal/Hysteresis Twins** (non-Markovian `Rope`/occluded/dynamic physics) will get the paper shredded on Page 2.
2. **45-Million-ViT-Frame Compute & CPU-Simulator Bottleneck:** Astra proposes `0.5–1.5M` paired trajectory evaluations (`100–220 B200 hours + substantial CPU simulation`). Each paired evaluation executes *two* 6–16 primitive CPU histories + renders pixels + runs a heavy ViT encoder (`DINOv2`/`V-JEPA 2`) on ~30 frames + rolls out future $u$ in real physics! That is **~45 million ViT frame encodings** plus CPU-bound physics bottlenecks—completely infeasible in 27 days and unnecessarily wasteful even on a 3-month track.
3. **Pure Diagnostic + Weak EA Justification Against Alternating CMA-ES:** Without a native closed-loop planning architecture, `False Twins` risks being pigeonholed as an "adversarial test-case generator" whose bolted-on history-augmentation fix may fail to generalize beyond synthetic contact corners—and on Markovian spatial-aliasing twins, simple single-population QD or restarted alternating CMA-ES over $(s, \Delta s, u)$ could match 2-population coevolution over full histories $h_1, h_2$.

---

### Pair 3: Flow Matching

#### 💀 Autopsy of Neon #3 (`Shell-Evo`) — *Harsh Self-Audit*
1. **OUTRIGHT MATHEMATICAL BUG in `Mask-SLERP`:** Neon claims that applying pointwise SLERP $x^{\text{child}}(h,w) = \frac{\sin((1-M(h,w))\Omega)}{\sin\Omega} x^{(A)}(h,w) + \frac{\sin(M(h,w)\Omega)}{\sin\Omega} x^{(B)}(h,w)$ using the *global* parent angle $\Omega = \arccos(\rho_{\text{global}})$ preserves exact marginal variance at every pixel $(h,w)$ "for *any* ancestor correlation $\rho$." **MATHEMATICALLY FALSE!** By Generation 2 of spatial crossover, parents share spatially heterogeneous ancestry—e.g., identical on the left half ($\rho_{\text{local}} = 1$) and independent on the right half ($\rho_{\text{local}} = 0$), giving $\rho_{\text{global}} = 0.5$ ($\Omega = \pi/3$). At any seam pixel with $M(h,w)=0.5$:
   - Where $\rho_{\text{local}} = 1$: $x^{\text{child}} = \frac{2}{\sqrt{3}} x \implies$ **variance jumps $+33.3\%$!**
   - Where $\rho_{\text{local}} = 0$: $\operatorname{Var}(x^{\text{child}}) = \frac{2}{3} \implies$ **variance collapses $-33.3\%$!**
   Worse, Neon's mid-ODE splicing at $t^* \in (0, 0.4]$ assumes $x_{t^*}$ still lives on an isotropic Gaussian shell $\mathcal{S}^{D-1}(\sqrt{D})$—**also false**, since at $t^* > 0$ the flow marginal is an anisotropic, spatially correlated data-noise mixture!
2. **Global MMDiT Attention Bleed & `SMC` (`2610.25479`) NFE Advantage:** `FLUX` and `SD3.5` use global multimodal self-attention from Step 1 (and `FLUX.1-schnell` is 4-step distilled), heavily entangling left/right lighting, scale, and layout. Meanwhile, `Noise-Rejuvenated SMC` (`2610.25479`) prunes bad particles mid-ODE to save NFE, whereas full-rollout GA pays full NFE per child.
3. **Detector Goodharting + Uncached Downloads:** Evolving $65{,}536\text{D}$ noise directly against `GenEval`'s object detector/OCR invites adversarial texture artifacts unless strictly audited by held-out human/VLM aesthetics—on top of downloading uncached `FLUX`/`SD3.5` + verifiers.

#### 💀 Autopsy of Astra #3 (*Evolution Without Bias*)
1. **High-D Gaussian Isotropy Curse (Fatal ~80% Fake-EA Risk):** Astra evolves a *single frozen*, prompt/class-agnostic Gaussian-measure-preserving map $T(Z)$ to minimize $\operatorname{Cov}(Y, Y')$ on *unseen* classes $c$. Because the failure region $F_c = \{z : G_c(z)\text{ fails}\}$ rotates arbitrarily across unseen classes $c$ in isotropic $\mathbb{R}^D$, the *only* failure geometry reliably shared across classes is **(i) radial norm outliers** ($\|Z\|^2$) and **(ii) low-frequency global polarity**—which are **trivially captured by 1-line Antithetic Sign Flip ($-Z$) + Radial Quantile Reversal ($q \mapsto 1-q$)**! Evolving 40-instruction GP programs of Givens rotations and block permutations risks overfitting training-class coordinates and losing to `-Z` + `1-q` on held-out classes.
2. **Tiny Ceiling & `QuasiMoTTo`/`DAST` (`2607.01179`, `2609.33038`) Collision:** At typical $p = 0.70$, independent sampling already achieves $0.91$ `Success@2`. Burning `50–150 B200 hours` (`0.6–1.2M` generated images on uncached `SiT`) to chase a `+1.0 pp` margin over simple antithetic/radial coupling—for $K=2$ only, while `DAST` (`2609.33038`) and `QuasiMoTTo` (`2607.01179`) already own marginal-preserving diversity—is a terrible ROI for both GECCO and ICML/NeurIPS.

> **Why Pair 3 (`Flow Matching`) Loses Even After Fusing:** Combining Astra's exact block-disjoint measure-preserving transforms (fixing Neon's `Mask-SLERP` bug) with Neon's per-prompt compositional Lexicase GA yields a respectable `~7.9/10` ML runner-up, **but it still loses on 27-day readiness to `Alibi-GP` (0% vs. 100% local cache) and loses on scientific ceiling to `Twin-QD` (global DiT attention & verifier Goodharting vs. clean physical ground-truth simulators).**

---

## 3. Final Top 2 Converged Winners

---

### 🏆 Winner #1 for GECCO 2027 (27-Day Sprint): **`Alibi-GP`**
**Title:** *Breaking Epistatic Alibis: Evolving Gated Bidirectional Graph-Intervention Programs for Diffusion Language Models*
**Target:** **GECCO 2027 (GP / EML Track — Clear Accept / Best-Paper Contender, `9.0/10`)**
**Checkpoints:** **100% Locally Cached** (`LLaDA-8B-Instruct`, `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`; zero downloads; ~0.5-day backend fix in `dllm_backend.py`).

#### 1. Exact Fused Architecture (Best of Astra #1 + Neon #1)
- **Scientific Phenomenon:** **Bidirectional Epistatic Alibis** in masked dLLMs—wrong reasoning survives pointwise remaskers (`ReMDM` `2503.00307`, `R²D` `2610.30744`, `Frequency-Aware` `2611.10486`) and local hidden-drift triggers (`LOCKR` `2609.27220`) because multiple tokens linked across the *bidirectional* token graph mutually reconstruct one another when any single member is remasked.
- **Domain-General Bidirectional Token Graph $\mathcal{G}(x)$ (Constructed Once at Intervention Checkpoint $t_{\text{chk}}$):**
  Nodes $i \in \{1..L\}$ carry compact trajectory features from the draft: token confidence $p_i$, margin $m_i$, reveal time $t_{\text{rev}}(i)$, cumulative flip count $f_i$, and **hidden-state trajectory curvature / cosine drift** $\|\Delta^2 h_i\|_2, \langle \hat{h}_{i,t}, \hat{h}_{i,t-\Delta}\rangle$ (absorbing `LOCKR` `2609.27220`).
  Sparse edges combine **three domain-general relations** (zero math-only hardcoding!):
  1. $E_{\text{hid}}$: Top-$k$ **bidirectional** hidden-state cosine neighbors from explicit $L \times L$ normalized $\hat{H}\hat{H}^\top$ ($<0.2\text{ ms}$ for $L \le 512$, no bogus FlashAttention claim).
  2. $E_{\text{lex}}$: Exact/stem lexical & literal token recurrence (unifies repeated numbers in math, repeated variable names in code, and repeated digits/cells in Sudoku!).
  3. $E_{\text{span}}$: Bidirectional local neighborhood ($\pm w$ tokens) plus directional masks (`upstream` $j<i$, `downstream` $j>i$) so GP *discovers* directionality rather than assuming it!
- **Clean 2-Head Strongly-Typed GP Genotype $G = (\mathcal{T}_{\text{gate}}, \mathcal{T}_{\text{coal}})$ (Max 36 Nodes Total, No Unstable Recurrent $M_t$):**
  - **Head 1 — Abstention / Trigger Gate $\mathcal{T}_{\text{gate}} \to \mathbb{R}$:** Aggregates global/quantile trajectory conflict (e.g., max hidden curvature, flip-vs-confidence discrepancy) and outputs a scalar trigger. **If $\mathcal{T}_{\text{gate}}(x) \le 0$, abstain (zero repair, zero regression, zero extra compute!).**
  - **Head 2 — Non-Local Coalition Selector $\mathcal{T}_{\text{coal}} \to S \subseteq \{1..L\}$:** Typed graph-vector DAG using primitives `{TopK, GraphProp(E_hid/E_lex/E_span, dir), Union, Intersect, Diff, Rank, Filter, Threshold}` that starts from high-conflict seed nodes and propagates across $\mathcal{G}(x)$ to output a **variable-cardinality coalition** $S$ ($|S| \in [4, k_{\max}]$) plus answer/tail region $F$ (or outputs a clean 2-part split $(A, B)$ during diagnostic analysis).
- **Single-Shot Surgical Execution (Offline Evolution, Fast Deployment):**
  Evolution runs offline with **Epsilon-Lexicase Selection + NSGA-II Pareto archiving** over $(\text{Net Held-Out Accuracy}, -\text{Correct-to-Wrong Rate}, -\text{AST Size})$ using pop 48 × 40 gens on rotating 32-problem minibatches drawn from a **multi-domain evolution split** (`GSM8K-train` + `MATH-train` + `Countdown/Sudoku`), evaluated **once per draft** at a single late checkpoint ($t_{\text{chk}} = 0.75T$, spending the remaining $0.25T$ steps regenerating $S \cup F$ at **strictly matched $1\times$ total NFE**, OR matched $T+12$ NFE vs. independent resampling/hetero-temp SC `2612.37904`).
  - **Total Compute:** ~250k–350k short 12–16 step repairs $\approx$ **28–45 B200 hours (~1.5–2 GPU-days)** across 5 GP seeds + ablations + zero-shot transfer to `Dream-v0-Instruct-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`, and **cross-domain `HumanEval/MBPP` code**!

#### 2. Fatal Flaws Eliminated
| Eliminated Flaw | Source | How `Alibi-GP` Kills It |
| :--- | :--- | :--- |
| Unstable 3-tree step-by-step recurrence & FlashAttention error | Neon #1 | Single-shot intervention at $t_{\text{chk}}$; explicit $L \times L$ $\hat{H}\hat{H}^\top$; no recurrent $M_t$. |
| Autoregressive `1_{j<i}` bias on bidirectional dLLMs | Neon #1 | Bidirectional $E_{\text{hid}}, E_{\text{lex}}, E_{\text{span}}$ with selectable directional filters. |
| Correct-to-Wrong regression tax (unconditional repair) | Astra #1 | Explicit evolved **Abstention Gate** $\mathcal{T}_{\text{gate}}$ + Pareto penalty on regressions. |
| Rigid `6+6` token budget & math-only `"SameNumber"` shortcut | Astra #1 | Variable-size coalition $|S| \in [4, k_{\max}]$ + domain-general $E_{\text{lex}}/E_{\text{hid}}$ verified zero-shot on **Code (`HumanEval/MBPP`)** & **Logic (`Countdown/Sudoku`)**. |
| `80–160h` compute blowup | Astra #1 | 1-arm fitness during GP evolution (~35h total); 4-arm factorial + cross-reconstruction run *only* on frozen elites & diagnostic cohorts. |

#### 3. Decisive Causal Control (Destroys Every Reviewer Objection)
Run **TWO complementary causal tests** on 500 unseen incorrect drafts (with matched-cardinality placebos $P_A, P_B$ matched on position, token type, and confidence):
1. **Placebo-Matched 2×2 Factorial Epistasis:** Measure $\epsilon_x(A, B) = R_x(A \cup B) - R_x(A \cup P_B) - R_x(B \cup P_A) + R_x(P_A \cup P_B)$ across fresh repair seeds.
2. **Directional Bidirectional Cross-Reconstruction Test (Kills Additive-Threshold Confounding!):** For the discovered coalition partition $(A, B)$, measure:
   $$\Delta_{\text{alibi}}(A \leftarrow B) = P\!\big(\text{remasked } A \text{ reconstructs original wrong } a_{\text{orig}} \mid B \text{ kept}\big) - P\!\big(\text{remasked } A \text{ reconstructs } a_{\text{orig}} \mid B \text{ masked}\big)$$
   compared against masking matched placebo $P_B$. **If $\Delta_{\text{alibi}}(A \leftarrow B) \gg \Delta_{\text{alibi}}(A \leftarrow P_B)$ AND symmetrically for $B \leftarrow A$, you have an airtight, falsifiable causal proof of reciprocal alibis**—not mere threshold nonlinearity!
3. **Mandatory Non-EA & SOTA Comparators (Strictly Matched NFE):** `LOCKR`-style hidden-drift remasking (`2609.27220`), `Frequency-Aware Remasking` (`2611.10486`), corrected `ReMDM` (`2503.00307`), `EB-Sampler` (`2505.24857`), `R²D` (`2610.30744`), **Pointwise-Only GP** (zero graph edges — isolates non-local coalition discovery!), **Simple Lexical-Repetition Heuristic** (remask all repeated literals/numbers — kills the Fake-EA critique!), Random/Local Program Search, TPE, CEM, and multi-path **Hetero-Temp SC** (`2612.37904`) + `OSE` (`2612.30508`) + `HEX` (`2510.05040`) at matched total NFE.

#### 4. Concrete 48-Hour Go/No-Go Gate (`1× B200`, Zero Downloads)
- **Hours 0–10:** Fix all 4 `dllm_backend.py` defects (OSE, ReMDM, EB-Sampler, stochastic sampling); generate 1,200 independent training drafts (`LLaDA-8B-Instruct` on `GSM8K-train`, `MATH-train`, `Countdown`) and cache trajectories + hidden states.
- **Hours 10–22 (Mechanism Proof First!):** On 300 wrong drafts, run both the **Placebo-Matched 2×2 Factorial** and **Cross-Reconstruction Test** ($\Delta_{\text{alibi}}$) using graph-coupled candidate coalitions vs. matched placebos.
- **Hours 22–40 (Mini-Evolution):** Run 2 seeds of `Alibi-GP` vs. **Pointwise-Only GP**, **Lexical-Repetition Heuristic**, **Random Program Search**, and **`LOCKR`+`Frequency-Aware`** at matched rollout budget.
- **Hours 40–48 (Zero-Shot Confirmation):** Freeze best program; evaluate on 400 unseen `MATH-500` + `Countdown` + 150 `HumanEval`/`MBPP` problems on `LLaDA-8B-Instruct` AND zero-shot on `Dream-v0-Instruct-7B`.
- **Hard Kill Thresholds (Abort immediately if ANY fails):**
  1. Cross-reconstruction drop $\Delta_{\text{alibi}}(A \leftarrow B) - \Delta_{\text{alibi}}(A \leftarrow P_B) < +10\text{ pp}$ OR placebo-controlled factorial epistasis $< +5\text{ pp}$ on $\ge 10\%$ of wrong drafts.
  2. `Alibi-GP` fails to beat *all* of `{LOCKR-style, Frequency-Aware, Lexical-Repetition Heuristic, Pointwise-Only GP, Random Program Search}` by **$\ge +2.5\text{ pp}$ net accuracy** at matched NFE on held-out `MATH-500`/`Countdown`.
  3. Correct-to-Wrong regression exceeds **$2.0\%$** of initially correct drafts (testing $\mathcal{T}_{\text{gate}}$).
  4. Zero-shot transfer to `Dream-v0-Instruct-7B` OR cross-domain `HumanEval/MBPP` fails to stay positive over pointwise remasking.

---

### 🏆 Winner #2 (#1 Overall for 2–3 Month ICML / NeurIPS / ICLR Track): **`Twin-QD`**
**Title:** *Exposing and Navigating Latent Blind Spots: Coevolutionary False-Twin Illumination and Bifurcation-Aware Quality-Diversity Planning for JEPA World Models*
**Target:** **ICML / NeurIPS / ICLR (Spotlight / Oral Contender, `9.3/10`)** — *explicitly NOT crammed into the 27-day GECCO sprint due to uncached external checkpoints & physics integration.*

#### 1. Exact Fused Architecture (Best of Astra #2 + Neon #2)
`Twin-QD` unifies Astra's **real-physics grounded witness discovery** with Neon's **covariance-adapting QD planning (`CMA-MAE`)** into a rigorous **Two-Stage Science + Control** program:

- **Stage 1 — Grounded Coevolutionary False-Twin Illumination (Diagnostic Atlas):**
  Instead of Astra's wasteful 16-primitive full-episode pixel histories (45M ViT frames!) and instead of Neon's ungrounded latent noise $\delta_t$, Stage 1 runs **Cooperative Coevolutionary `CMA-MAE`** across **two cleanly separated physical regimes**:
  - *Regime A — Spatial/Contact Aliasing Twins (Full Markov Observability: `Push-T`, `Wall`):* Constructor genomes encode a **reachable anchor trajectory + minimal physical perturbation** generating two valid states $(s_1, s_2)$ (with full $k$-frame context histories $h_1, h_2$!) that collapse inside the JEPA encoder's indistinguishable neighborhood ($d_0 = d(E(h_1), E(h_2)) < 5\text{th pct}$).
  - *Regime B — Temporal/Hysteresis Twins (Out-of-Window Dynamics: deformable `Rope`, `Granular`, or occluded `V-JEPA 2-AC` tabletop):* Constructor genomes encode compact paired action prefixes reaching visually convergent $k$-frame windows with distinct latent physical configurations.
  - **Coevolving Discriminator Population (Full-Covariance `CMA-ES`):** Variable-length action splines $u \in \mathbb{R}^{H \times d_a}$ maximizing **Real Physical Divergence minus Imagined Divergence** ($D_{\text{real}}(u) - \lambda \widehat{D}(u)$) subject to $d_0 \le \tau_0$ and perturbation reproducibility.
  - **QD Archive (`CMA-MAE`):** Illuminated over $(d_0,\; \text{divergence time } t_{\text{div}},\; \text{contact/interaction mode})$, cutting ViT encodings by **$>10\times$** via compact anchor-prefix construction + latent pre-screening before physics rollout!
- **Stage 2 — Constructive Bifurcation-Aware `CMA-MAE` Planning (Fixing Neon's Smooth-Mirage Blindness!):**
  Distill the Stage-1 False-Twin Archive (discovered *strictly* on Training Layouts/Objects) into a lightweight **Grounded Bifurcation Risk Predictor** $R_{\text{twin}}(z_t, a_t)$ (predicting where JEPA latent states sit near physically bifurcating blind spots, trained solely on Stage-1 witnesses + negative natural pairs).
  Plug $R_{\text{twin}}$ into Neon's **Multi-Homotopy `CMA-MAE` Planner**:
  - Hosts evolve temporally correlated action trajectories $a_{1:H} \in \mathbb{R}^{H \times d_a}$ via full-covariance CMA-ES emitters archived by **Latent Detour Ratio × Mid-Horizon Waypoint** (proactively mapping multiple topological corridors around obstacles, solving Markovian stalling `2612.37206`/`2611.22470`).
  - Objective minimizes imagined goal distance **plus** Grounded Bifurcation Risk $\beta \sum_t R_{\text{twin}}(\hat{z}_t, a_t)$ (steering *around* both razor-thin adversarial needles `2611.27124` AND smoothly-confident aliasing cliffs!).
  - During online closed-loop execution, real-observation divergence triggers **zero-replan corridor switching** across the illuminated QD archive.

#### 2. Fatal Flaws Eliminated
| Eliminated Flaw | Source | How `Twin-QD` Kills It |
| :--- | :--- | :--- |
| Smooth-mirage blindness of state-independent $\Sigma_{\text{err}}$ parasites | Neon #2 | Replaces ungrounded latent $\delta_t$ with **real-physics grounded False-Twin witnesses** ($R_{\text{twin}}$), exposing *flat, confident* predictor blind spots! |
| Quasistatic Markov vacuity ("momentum" on `Push-T`) | Astra #2 | Explicitly separates **Regime A (Spatial/Contact Aliasing under full $k$-frame Markov context)** from **Regime B (Temporal/Deformable Hysteresis)**. |
| 45M ViT frame bottleneck (`100–220h` + CPU jam) | Astra #2 | Anchor-prefix twin constructors + latent-first pre-filtering cut ViT encodings $>10\times$. |
| Pure diagnostic / weak bolted-on fix | Astra #2 | Stage-2 `CMA-MAE` turns witnesses into a transferable, closed-loop multi-homotopy planner directly outperforming `2612.37206` + `2611.22470` + `2611.27124`. |
| 27-day external checkpoint & Blackwell env suicide | Both #2 | Explicitly assigned to the **2–3 month ML flagship track** (zero deadline gambling!). |

#### 3. Decisive Causal Control
1. **Grounded Twins vs. Ungrounded Perturbations (Directly Tests Fusion Value):** Compare Stage-2 `Twin-QD` against **Nominal `CMA-MAE` + Isotropic/Residual Latent Perturbations** (Neon's original ungrounded idea) at matched rollouts—proving real-physics False Twins catch smooth mirages that purely imagined latent noise misses!
2. **Disjoint Generalization Transfer (Kills Overfitting):** Discover Stage-1 False Twins strictly on **Train Environments/Object Configurations (Set A)**; freeze $R_{\text{twin}}$ and test Stage-2 `Twin-QD` planning on **unseen Layouts/Goal/Object Configurations (Set B)** against the strongest Dec-2026 composite baseline: **`CEM + Round-Trip Check (2611.27124) + Episodic Kernel Repulsion (2611.22470)`**, plus `GD`, `Pure CMA-ES`, `Alternating Best-Response CMA-ES`, and `DSSF` (`2612.42044`) where compatible.
3. **Cross-Planner Decoupling (`2611.41001`):** Replay Stage-1 False Twins under `CEM`, `GD`, and `CMA-ES` planners to prove the failure belongs to the **JEPA representation**, not one optimizer.

#### 4. Concrete 48-Hour Go/No-Go Gate (Executed *After* GECCO Submission)
- **Hours 0–16:** Download `DINO-WM` (`Push-T`, `Wall`, `Rope`) on B200; verify deterministic headless physics + `torch 2.15` Blackwell compatibility + measure paired throughput (hard stop if env setup fails past Hour 16).
- **Hours 16–32:** Collect 10,000 natural pairs (full $k$-frame context!) to calibrate natural $d_0, \widehat{D}, D_{\text{real}}$ percentiles; run Stage-1 **Coevolutionary `CMA-MAE`** vs. **Alternating Best-Response CMA-ES** and **Random/Sobol** (20k paired evals) on `Push-T` (Regime A) and `Rope` (Regime B).
- **Hours 32–48:** Verify reset-perturbation robustness ($\ge 70\%$ survival across 10 small perturbations); train lightweight $R_{\text{twin}}$ on Train-Layout witnesses and run 50 held-out Test-Layout episodes of `Twin-QD` vs. `CEM + Round-Trip + Episodic Repulsion` and `Nominal CMA-MAE + Residual Noise`.
- **Hard Kill Thresholds:**
  1. Fewer than **25 reproducible, perturbation-robust False Twins** emerge under *full* $k$-frame model context (with $d_0 < 5\text{th pct}$, $\widehat{D} < 20\text{th pct}$, $D_{\text{real}} > 80\text{th pct}$), OR Coevolutionary `CMA-MAE` fails to discover $\ge 1.8\times$ more distinct witness niches than Alternating CMA-ES.
  2. `Twin-QD` fails to beat *both* `CEM + Round-Trip + Episodic Repulsion` AND `Nominal CMA-MAE + Residual Noise` by **$\ge +8\text{ pp}$ task success rate** (and $\ge 25\%$ mirage reduction) on **held-out layouts** at matched predictor rollouts.

---

### Bottom-Line Execution Order
1. **Today (`Dec 29` $\to$ `Jan 25` — GECCO 2027):** Execute **`Alibi-GP`** immediately (48h pilot on cached `LLaDA-8B-Instruct` & `Dream-v0-Instruct-7B` finishes `Dec 31`; zero external dependencies; lock abstract by `Jan 18`).
2. **Post-GECCO (`Feb` $\to$ `May` — ICML/NeurIPS/ICLR Flagship):** Launch **`Twin-QD`** as a completely separate, non-overlapping manuscript on `DINO-WM` + `V-JEPA 2-AC`.
