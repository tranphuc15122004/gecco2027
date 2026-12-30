# Paper 1 (`Alibi-GP`) — Motivation, Formal Theory & Causal Analysis

> **Central Thesis:** Incorrect reasoning in masked diffusion language models (dLLMs) persists under pointwise remasking not merely because individual error tokens appear confident, but because **multiple distributed tokens form *bidirectional epistatic alibis*** — mutually reconstructing one another across bidirectional self-attention whenever any subset is masked alone. Discovering and dissolving these coalitions requires (1) non-local bidirectional graph intervention, (2) an explicit abstention gate to defeat the regression tax, and (3) a causal test stronger than standard 2×2 interaction.

---

## 1. Motivation: Why Pointwise Remasking & AR-Biased Backprop Fail

### 1.1 Pointwise Blindness
Existing training-free remaskers (`ReMDM` `arXiv:2503.00307`, `R²D` `arXiv:2610.30744`, `Frequency-Aware Remasking` `arXiv:2611.10486`) compute a **marginal scalar score** $s_i$ for each committed position $i$ using only local token statistics (confidence, entropy, margin, or flip frequency). Consider a GSM8K draft containing:
- Early wrong derivation at positions $A$: `= 42`,
- Later dependent equation & conclusion at positions $B$: `42 + 8 = 50 ... #### 50`.

When only $A$ is remasked, the bidirectional Transformer observes $B$ (`42 + 8 = 50`), so the conditional distribution $p_\theta(x_A \mid x_{\setminus A})$ peaks sharply on reconstructing **`42`** — *the exact original error*. Symmetrically, when only $B$ is remasked, observing $A$ (`= 42`) forces $p_\theta(x_B \mid x_{\setminus B})$ to reconstruct **`42 + 8 = 50`**. Neither token can escape the wrong basin alone; **each acts as an alibi for the other**.

### 1.2 Why Bidirectional (Not AR-Causal) Graphs Matter
Unlike left-to-right autoregressive models, masked dLLMs (`LLaDA` `arXiv:2502.09992`, `Dream 7B` `arXiv:2508.15487`) attend bidirectionally at every denoising step. Sequence position $j < i$ does **not** imply causal precedence in unmasking time: a prematurely committed *downstream* token (e.g., an anchor answer digit or closing code brace revealed early at $t=10$) can corrupt an *upstream* intermediate step revealed later at $t=40$. Hardcoding an autoregressive mask $\mathbf{1}_{j<i}$ would blind the repair algorithm to half of the interaction graph. Therefore, `Alibi-GP` constructs a **bidirectional sparse graph** with *selectable* directional edge filters (`upstream`, `downstream`, `both`) so evolution discovers the true directionality empirically per task regime.

---

## 2. Formal Causal Framework (Killing Three Statistical Confounders)

Let $x = (x_1, \dots, x_L)$ be a completed dLLM draft with designated answer/tail region $F \subseteq \{1,\dots,L\}$, and let $y^*(x)$ be the ground-truth verifier outcome. For any reasoning-token intervention set $S \subseteq \{1,\dots,L\} \setminus F$, define the expected repair accuracy under fresh stochastic repair kernel $\mathcal{K}_r$ ($T_r$ denoising steps over masked $S \cup F$):
$$R_x(S) = \mathbb{E}_{\tilde{x} \sim \mathcal{K}_r(x,\, S \cup F)}\!\left[\mathbb{I}\!\left(\mathrm{Verify}(\tilde{x}) = 1\right)\right].$$

### 2.1 Pairwise-Disjoint Placebo-Matched 2×2 Factorial Interaction (Kills Cardinality Confounding)
Raw interaction $\epsilon_x(A,B) = R_x(A\cup B) - R_x(A) - R_x(B) + R_x(\varnothing)$ confounds *coalition synergy* with *mask size* (masking $|A|+|B|$ tokens gives more freedom than masking $|A|$ alone). To guarantee **exact equal cardinality across all four factorial arms**, we require the five sets $(A, B, A_0, B_0, F)$ to be **pairwise disjoint** ($A\cap B = A_0\cap B_0 = A\cap A_0 = A\cap B_0 = B\cap A_0 = B\cap B_0 = \varnothing$, all disjoint from $F$), which requires at least $2(|A|+|B|)$ eligible reasoning tokens in draft $x$.

Placebos $(A_0, B_0)$ satisfy $|A_0| = |A|$, $|B_0| = |B|$ and are constructed via **one joint minimum-cost bipartite assignment without replacement** (`scipy.optimize.linear_sum_assignment` minimizing unweighted sum of bin distances with hard calipers):
- **Bins & Hard Calipers:** token category (`exact match required`: digit/number, punctuation/op, alpha-word, other), normalized position bin (`5` equal bins, caliper `≤ 1` bin), final confidence bin (`5` quantile bins, caliper `≤ 1` bin), and reveal-time bin (`5` quantile bins, caliper `≤ 1` bin).
- **Deterministic Tie-Breaking:** Sort eligible nodes by ascending token index before assignment; infeasible edges set to $+\infty$. Any draft failing full matched assignment is logged and excluded (reporting **match coverage, post-match standardized mean difference, and excluded-draft accuracy/length**!). All four factorial arms mask **exactly $|A| + |B|$ reasoning tokens** plus $F$:
$$I_x(A, B;\, A_0, B_0) = R_x(A \cup B) - R_x(A \cup B_0) - R_x(A_0 \cup B) + R_x(A_0 \cup B_0) \in [-2, +2].$$

**Exact Stochastic Null & Resolution Warning (Population-Level Primary Endpoint!):**
- Under **independent** single-seed Bernoulli draws across the four arms with equal success probability $p = 0.5$, the probability of observing a spurious joint-only rescue $(1, 0, 0, 0)$ is $p(1-p)^3|_{p=0.5} = 1/16 = 6.25\%$ (note: common random numbers alter this joint probability).
- Even with $S_{\text{rep}} = 4$ repair draws per arm, per-draft $\hat{I}_x$ only takes discrete multiples of **$0.25$ (`25 pp`)** — under an independent equal-probability null ($p=0.5$), $P(\hat{I}_x > 0.05) \approx \mathbf{40.18\%}$! Thus **per-draft `I > 5 pp` prevalence screening at `S_rep = 4` is statistically invalid**.
- **Required Design (Anti-Simpson's-Paradox Conjunction!):** Because $\bar{D}_{A\leftarrow B} > 0$ and $\bar{D}_{B\leftarrow A} > 0$ across the population can hide two *disjoint one-way* halves (`(0.2, 0)` and `(0, 0.2)` $\implies$ mean `(0.1, 0.1)`!), our primary mechanism endpoint reports **BOTH**:
  1. **Population-level paired mean** $\bar{I}$ and $(\bar{D}_{A\leftarrow B}, \bar{D}_{B\leftarrow A})$ over frozen coalitions (with `B = 10,000` stratified question-clustered bootstrap replicates, simultaneous Bonferroni/max-$t$ 95% CIs, and `100` degree-preserving edge-swap graph rewirings), **AND**
  2. **Same-coalition conjunction statistic** $\bar{D}_{\min} = \frac{1}{N}\sum_{x} \min\!\big(\hat{D}_{A\leftarrow B}(x),\; \hat{D}_{B\leftarrow A}(x)\big)$ evaluated with **high replication (`S_rep = 16` draws/arm)** on a prespecified diagnostic subset (`N = 100` wrong vs `N = 100` matched correct drafts) — proving reciprocal reconstruction occurs **on the same coalitions**, not merely averaged across disjoint one-way subgroups!

### 2.2 Proposition 1 (Additive-Threshold Confounding — Why $I_x > 0$ Alone Is Insufficient!)
**Proposition 1.** *There exists a draft $x$ and fixed answer region $F$ with zero cross-reconstruction influence between $A$ and $B$ under the masked conditional distribution (i.e., $p_\theta(x_A \mid x_{\setminus (A\cup F)}) = p_\theta(x_A \mid x_{\setminus (A\cup B\cup F)})$ and symmetrically for $B$) that nevertheless achieves **unit positive placebo-matched interaction** $I_x(A,B;\,A_0,B_0) = +1$ (note the global algebraic range is $I_x \in [-2, +2]$, achieved at $(1,0,0,1) \mapsto +2$).*

**Proof (Explicit Counterexample).** Suppose $A$ and $B$ each contain $m=6$ *distinct* erroneous tokens with **independent** per-token repair kernel (each masked error token repaired with probability $1$, zero dependence on whether the other set is masked), while disjoint matched placebos $A_0, B_0$ contain $6$ *irrelevant* tokens. Let the verifier succeed iff fewer than $\tau = 6$ erroneous tokens remain:
$$\mathrm{Verify}(\tilde{x}) = \mathbb{I}\!\left(\text{\# erroneous tokens left in } \tilde{x} < 6\right).$$
Then arm $(A_0 \cup B_0)$ leaves `12` errors ($R=0$); $(A \cup B_0)$ leaves `6` ($R=0$); $(A_0 \cup B)$ leaves `6` ($R=0$); and $(A \cup B)$ leaves `0` ($R=1$). Thus $I_x = 1 - 0 - 0 + 0 = +1$ **despite complete absence of cross-reconstruction effects between $A$ and $B$**. *(Note: absence of cross-reconstruction under the repair kernel does not by itself imply statistical independence of the original generation errors.)* $\square$

### 2.3 The Decisive Fix: Directional Bidirectional Cross-Reconstruction Sensitivity ($D_{A\leftarrow B}$)
To separate *reciprocal reconstruction sensitivity* from Proposition 1's threshold confounding, we measure **exactly ONE cardinality-matched contrast per direction** (zero unequal-cardinality subtractions!):
$$D_{A\leftarrow B}(x) = P_{\mathcal{K}_r}\!\left(\tilde{x}_A = x_A^{\text{orig}} \;\middle|\; A \cup B_0 \cup F \text{ masked}\right) - P_{\mathcal{K}_r}\!\left(\tilde{x}_A = x_A^{\text{orig}} \;\middle|\; A \cup B \cup F \text{ masked}\right),$$
and symmetrically $D_{B\leftarrow A}(x)$ swapping $(A, A_0)$ with $(B, B_0)$. As a low-variance continuous complement using the exact same two masked contexts ($|A|+|B|+|F|$ masked tokens in both!), define the **mean original-token NLL shift**:
$$D^{\mathrm{NLL}}_{A\leftarrow B}(x) = \frac{1}{|A|}\sum_{i\in A}\!\Big[-\log p_\theta\!\big(x_i^{\text{orig}} \mid x_{\setminus (A\cup B\cup F)}\big) + \log p_\theta\!\big(x_i^{\text{orig}} \mid x_{\setminus (A\cup B_0\cup F)}\big)\Big].$$

- **Important Epistemic Guardrail:** Positive $D_{A\leftarrow B}$ and $D_{B\leftarrow A}$ can also arise from ordinary grammatical consistency, repeated literals, or shared topic context — and a wrong final answer does *not* guarantee that every token in $A \cup B$ is itself erroneous. We therefore describe this quantity honestly as **reciprocal reconstruction sensitivity**, **always compare wrong drafts against matched correct-draft controls and matched non-error spans** (defined strictly as spans on `correct` drafts sharing the same lexical/hidden-neighbor degree), and reserve causal "error alibi" claims strictly for instances with independently verified error locations (e.g., `Countdown` invalid-arithmetic step checks).

---

## 3. Exact Regression-Tax Inequality (Why the Abstention Gate $\mathcal{T}_{\text{gate}}$ Is Mandatory)

At deployment, ground-truth correctness is unknown. Let $a_0 = P(\mathrm{Verify}(x) = 1)$ be base draft accuracy, $r_{\text{rescue}} = P(\mathrm{Verify}(\tilde{x})=1 \mid \mathrm{Verify}(x)=0)$ be the rescue rate on wrong drafts, and $r_{\text{regress}} = P(\mathrm{Verify}(\tilde{x})=0 \mid \mathrm{Verify}(x)=1)$ be the regression rate on correct drafts. For an *unconditional* repair operator applied to every draft:
$$\Delta_{\text{net}} = (1 - a_0)\, r_{\text{rescue}} - a_0\, r_{\text{regress}} > 0 \iff r_{\text{regress}} < \frac{1 - a_0}{a_0}\, r_{\text{rescue}}.$$

| Base Draft Accuracy $a_0$ | Max Allowed Regression Ratio $r_{\text{regress}} / r_{\text{rescue}}$ | If $r_{\text{rescue}} = 15\%$, Max $r_{\text{regress}}$ to Break Even | If $r_{\text{regress}} = 3.5\%$, Net Gain $\Delta_{\text{net}}$ |
|---:|---:|---:|---:|
| `50%` (e.g., hard `MATH-500`) | `1.000` | `15.0%` | `+5.75 pp` |
| `70%` (e.g., `Countdown-4`) | `0.429` | `6.4%` | `+2.05 pp` |
| **`80%` (e.g., `GSM8K`)** | **`0.250`** | **`3.75%`** | **`+0.20 pp` (DEAD!)** |
| `85%` (strong checkpoint) | `0.176` | `2.65%` | **`-0.73 pp` (NET LOSS!)** |

**With an Evolved Abstention Gate $\mathcal{T}_{\text{gate}}(x) > 0$:** Let $q_0 = P(\text{gate fires} \mid \text{correct})$ and $q_1 = P(\text{gate fires} \mid \text{wrong})$ be the firing rates, and let **$r_{\text{rescue}}^{\mid \text{fired}} = P(\text{correct after repair} \mid \text{wrong},\, \text{fired})$** and **$r_{\text{regress}}^{\mid \text{fired}} = P(\text{wrong after repair} \mid \text{correct},\, \text{fired})$** be the **conditional** rescue and regression rates *among fired cases only* (when $q_0 = 0$ or $q_1 = 0$, the corresponding term vanishes identically). For $0 < a_0 < 1$:
$$\Delta_{\text{net}}^{\text{gated}} = (1 - a_0)\, q_1\, r_{\text{rescue}}^{\mid \text{fired}} - a_0\, q_0\, r_{\text{regress}}^{\mid \text{fired}}.$$
Note that selectivity $q_1/q_0 > 1$ alone does **not** guarantee $\Delta_{\text{net}}^{\text{gated}} > 0$ because conditional rates $(r_{\text{rescue}}^{\mid \text{fired}}, r_{\text{regress}}^{\mid \text{fired}})$ vary with which drafts the gate selects! We therefore compare **gated GP** directly against **ungated GP** and a **calibrated scalar-threshold gate** in ablations, tracking conditional regression separately from overall correct-to-wrong incidence $a_0 q_0 r_{\text{regress}}^{\mid \text{fired}}$.

---

## 4. Why Strongly-Typed GP & Crossover Are Scientifically Testable (Not Assumed!)

Unlike generic knob tuning (`InferOpt` `arXiv:2610.04473`) or fixed 16-schedule partitioning, evolving a 2-head relational graph program $(\mathcal{T}_{\text{gate}}, \mathcal{T}_{\text{coal}})$ creates three genuine properties suited to EC:
1. **Structural Epistasis Between Subprograms:** A graph-propagation operator $\mathcal{T}_A$ retrieving neighbors of a downstream conflict seed has zero marginal utility unless paired with an appropriate seed detector $\mathcal{T}_D$ and an abstention gate $\mathcal{T}_{\text{gate}}$ calibrated to its intervention aggressiveness.
2. **Non-Separable Variable-Topology AST Space:** Exact enumeration is intractable across typed variable-size relational DAGs with continuous constants, standard gradient backprop cannot differentiate through hard `TopK` graph masks and exact-match terminal verifiers, and `k-DPP` can only subset an existing pool — it cannot synthesize novel compositional graph rules.
3. **Strict Falsifiability of the EC Mechanism (No Dogma!):** We do *not* claim non-EA methods are mathematically impossible (`Grammar-CEM`, `Local AST Search`, `TPE`, and neural RL policies like `ReMaRL` `arXiv:2611.22576` can all search discrete programs/policies). Instead, we test head-to-head whether **subtree crossover + down-sampled $\varepsilon$-lexicase selection** discovers higher-accuracy, lower-regression, more interpretable programs at **matched GPU rollout budgets**. If `Mutation-Only GP`, `Grammar-CEM`, or `Simple Lexical-Repetition` matches `Alibi-GP`, the EC claim is cleanly falsified and reported honestly.
