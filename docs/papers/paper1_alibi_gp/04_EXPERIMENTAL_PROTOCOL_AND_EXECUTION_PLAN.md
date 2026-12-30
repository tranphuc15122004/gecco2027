# Paper 1 (`Alibi-GP`) — Experimental Protocol, Baselines & 27-Day Execution Plan

---

## 1. Strict Split Governance & Local Model Assets

### 1.1 Zero-Leakage Splits (Fixed JSON Manifests Before Hour 1)
*Important repo fix:* Existing `gsm8k_splits.json` samples from the test partition — **NEVER use it for GP evolution!** Create explicit disjoint manifests:

| Benchmark | Pilot / Discovery (`Train`) | Program Selection (`Dev`) | Mechanism Confirm *(disjoint wrong drafts)* | Untouched `Confirmation` | Domain Role |
|---|---:|---:|---:|---:|---|
| **`GSM8K`** | `400` *(HF `train`)* | `200` *(HF `train`)* | `200` *(HF `train`, held-out)* | `800` *(HF `test`, **excl. old 100 IDs!**)* | Multi-step word arithmetic |
| **`MATH` / `MATH-500`** | `400` *(HF `train`, L3–L5)* | `150` *(HF `train`)* | `200` *(HF `train`, held-out)* | `500` *(`MATH-500`)* | Hard symbolic math |
| **`Countdown-4`** | `400` *(canon-dedup bank 0)* | `150` *(bank 1)* | `200` *(bank 2)* | `900` *(bank 3, canon-dedup)* | Constraint propagation / planning |
| **`HumanEval` + `MBPP`** *(ext.)* | `0` *(zero exposure!)* | `0` | `0` | `164 + 257` *(zero-shot)* | Out-of-domain code transfer *(contingency)* |

*(Note: Total `Confirmation` = **`2,200` unique prompts** excluding every previously exposed ID in `src/pilots/idea_d/data/gsm8k_splits.json`; `Countdown-4` deduplicated by canonicalized `(sorted_operands, target)` across all 4 banks. `src/pilots/idea_d/tasks.py` must be patched to remove silent fallback to `split="test"`!)*

### 1.2 Backbones (Priority Tiered for 27-Day Reality)
- **Core Mandatory (must verify on B200 storage before Hour 1):** `LLaDA-8B-Instruct` (`arXiv:2502.09992`, evolution source) and `Dream-v0-Instruct-7B` (`arXiv:2508.15487`, symmetric zero-shot transfer).
- **Contingency Extensions (only after core `LLaDA` + `Dream` confirmation finishes!):** `LLaDA2.0-mini` and `SDAR-8B-Chat-b32` (plus `HumanEval`/`MBPP` code transfer).

---

## 2. Killer Baseline Matrix (Matched NFE & Matched Wall-Clock!)

Two strictly separated evaluation tables prevent apples-to-oranges claims:

### Table A — Single-Draft Repair & EC-Indispensability Tournament (Fixed Draft $x$, Matched Repair Steps $T_r = 12$ & Max $|S| \le 16$)
| Category | Baseline | Purpose / Reproduction Fidelity Note |
|---|---|---|
| **Trivial Floor** | No-Repair Base Draft | Reference `0`-repair accuracy ($a_0$) |
| **Fake-EA Killers** | **Answer-Only, Random Cardinality-Matched, Contiguous-Span, & Simple Lexical-Repetition Heuristics** | Kills *"GP just found repeated numbers / contiguous block regen / more masking!"* |
| **Fake-EA Killers** | **Strict Pointwise-Only GP** *(drops `E_hid/E_lex/E_span` AND `lex_deg`!)* + **Gate-Disabled GP** + **Scalar-Threshold Gate** + **Standard Tournament-Selection GP** | Cleanly isolates relational graph, abstention gate, and $\varepsilon$-lexicase! |
| **Fake-EA Killers** | **Mutation-Only GP** *(crossover mass redistributed to 100%)*, **Random Grammar**, **Local AST Search**, **Grammar-CEM**, **TPE** | Strictly matched GPU repair-eval budgets, duplicate filter & wall-clock! |
| **Neural Policy** | **Graph-MLP Mask Policy (`ReMaRL`-inspired adaptation, NOT full `ReMaRL` claim!)** | Explicitly labeled adaptation; tests interpretability & transfer vs `Alibi-GP` |
| **dLLM Remaskers** | Repaired `ReMDM` (`2503.00307`), `R²D` (`2610.30744`), **`CoDR` (`2610.08833`)**, `Frequency-Aware` (`2611.10486`), **`DiVR`-style block regen** & **`LOCKR`-style hidden-drift trigger** *(explicitly labeled adaptations where trained heads unavailable!)* | Direct comparison against all late-2026 repair/remasking competitors |

### Table B — End-to-End Test-Time Scaling (Strictly Matched Total NFE & Measured Wall-Clock Seconds!)
Compare `Base Draft + Alibi-GP Gated Repair` (charging **100%** of draft NFE + repair NFE + hidden-state extraction ms!) against:
- **Repaired `OSE-Tuned`** (`arXiv:2612.30508`, rank-based Eq. 1)
- **Per-Path Heterogeneous-Temperature SC** (`arXiv:2612.37904` — *mandatory killer baseline with true stochastic token sampling!*)
- **`HEX`** (`arXiv:2510.05040`, heterogeneous block-size majority vote)
- **Repaired `EB-Sampler`** (`arXiv:2505.24857`, Eq. 2) & **`TPP/EGI`** (`arXiv:2609.34509`)
- **Online `Evolutionary Decoding`** (`arXiv:2608.00605`, faithful matched-NFE adaptation)
- **Bonus Stacking Test:** Does `Alibi-GP` **compound additively** on top of `HEX` / `Hetero-Temp SC` (repairing each parallel branch before voting)?

---

## 3. Statistical Power & Rigor Protocol

- **Independent Inferential Unit:** The unique test prompt $i$ (never pseudo-replicate repeated repair seeds as independent prompts!).
- **Primary Deployment Estimand (Clean Single Binary Outcome per Prompt!):** Use **one-shot frozen `Alibi-GP` outcome** (`0/1` exact match per prompt, fixed seed) for exact two-sided McNemar tests (never average 3 binary seeds into fractional McNemar inputs!). Report separate prompt-clustered bootstrap 95% CIs for the 3-replicate mean sensitivity check, **plus paired difference CIs** (not marginal Wilson CIs alone!).
- **Realized Compute Reporting (Never Nominal NFE Alone!):** Log (1) realized sequence-level NFEs (accounting for early mask exhaustion when `len < T_r`), (2) batched forward calls, (3) active tokens, (4) gate firing rate, (5) amortized throughput, and (6) synchronized single-request latency.
- **Holm–Bonferroni Family (`m = 5`, `FWER α = 0.05`, `N = 2,200` pooled confirmation prompts; strongest comparator inside families 4 & 5 selected exclusively on `Dev`!):**
  1. `Alibi-GP` vs. `No-Repair Base Draft`
  2. `Alibi-GP` vs. `Simple Lexical-Repetition Heuristic`
  3. `Alibi-GP` vs. `Strict Pointwise-Only GP`
  4. `Alibi-GP` vs. Dev-selected strongest Dec-2026 repair baseline
  5. `Alibi-GP` vs. Dev-selected strongest matched-budget non-EA program search
- **Exact Prospective Power (Independently Verified, Two-Sided Exact McNemar, `+2.5 pp` Gain, `10%` Discordance):**
  - `N = 400`: `29.8%` (`α=0.05`) / `12.6%` (`α=0.01`, 1st Holm step) → *pilot only!*
  - `N = 1,600`: `87.4%` (`α=0.05`) / `70.2%` (`α=0.01`) → *underpowered for Holm!*
  - **`N = 2,200`: `95.6%` (`α=0.05`) / `86.3%` (`α=0.01`) → ADEQUATE POWER!**
- **Mechanism Confirmation (`Mechanism Confirm` disjoint split, targeting `≥ 300` matched wrong drafts + matched correct-draft controls + non-error spans):**
  Primary endpoint is the **population-level paired mean** $\bar{I}$ and **joint directional reconstruction** $(D_{A\leftarrow B}, D_{B\leftarrow A})$ over frozen coalitions (with disjoint confirmation seeds, simultaneous cluster-bootstrap 95% CIs, and degree-preserving rewired-graph null).

---

## 4. Dependency-Ordered Stage 0 + 48-Hour Go/No-Go Pilot & Honest Compute Ledger

*(Stage 0 [`1.0–1.5 days`: 5 backend/hook items + unit tests + **measured repairs/s benchmark**] is a **hard prerequisite milestone** BEFORE Day 1 of the 48-hour Go/No-Go pilot!)*

| Method / Stage | Exact Budget Formula | Max Repair Calls | Est. GPU-h (`@1.8/s`)* |
|---|---|---:|---:|
| **Pilot: Draft Caching** | `1,200` `Train` drafts (`400`×`3` domains) | `1,200` full drafts | `~1.0–2.0h` |
| **Pilot: Mechanism Screen** *(uses preregistered deterministic graph-pair seed: top-flip node $A$ + top-`E_hid`/`E_lex` neighbor set $B$!)* | `100` wrong + `100` correct × `4` arms × **`16` draws/arm** (`S_rep=16` for same-coalition $\bar{D}_{\min}$!) + `100` rewired controls | `14,400` short repairs | `~2.2h` |
| **Pilot: Mini-Search (`3` learned searchers × `2` seeds + `4` zero-search heuristics)** | `Alibi-GP`, `Pointwise-GP`, `Grammar-CEM` (`24×10×16×2` offspring + `24×9×16×2` parent re-evals = **`43,776`**) | **`43,776`** | `~6.8h` |
| **Pilot: Dev Eval (`7` methods total!)** | `400` `Dev` prompts × `7` methods (`LLaDA`) + `200` × `3` (`Dream`) | `3,400` | `~0.5h` |
| **TOTAL 48h PILOT** | *(+ `≥ 20%` contingency for profiling/debugging)* | **`~61.6k` repairs + `1.2k` drafts** | **`~11.5–14h` (FEASIBLE!)** |
| **Full Campaign (ONLY if Pilot PASSES!)** | `Alibi-GP` `5` seeds (`76.8k` off. + **`73.0k` parent re-eval**) + `3` core search comparators `3` seeds (`134.8k` incl. parent re-eval) + `2,200×2×8` + diagnostics (`41k`) | **`~361k` repairs** *(pre-abstention savings!)* | **`~56h` + 20% margin = `~67h` (`~2.8` GPU-days)** |

*\*Scale wall-clock linearly from measured Stage-0 repairs/s; `LLaDA2.0-mini`, `SDAR-8B`, `HumanEval/MBPP`, & `ReMaRL`-adapted MLP run ONLY if sustained throughput permits.*

### Hard Numerical Kill Thresholds (Abort Paper 1 Immediately if ANY Fails)
1. **Same-Coalition Mechanism Gate (Kills Simpson's Paradox!):** Lower 95% simultaneous CI of **same-coalition minimum** $\bar{D}_{\min} = \mathrm{mean}(\min(\hat{D}_{A\leftarrow B}, \hat{D}_{B\leftarrow A}))$ on wrong drafts (with `S_rep = 16`) fails to exceed both `0` and matched correct-draft / rewired-graph controls, **OR** population mean $\bar{I}$ lower 95% CI $\le 0$.
2. **Heuristic Killer Gate:** `Alibi-GP` fails to beat `Frequency-Aware`, `CoDR`, `LOCKR`-style, AND `Simple Lexical-Repetition` on `Dev` (matched realized NFE & wall-clock).
3. **EC Indispensability Gate:** `Alibi-GP` fails to beat `Strict Pointwise-Only GP` and `Grammar-CEM` in consistent direction across seeds.
4. **Regression Gate:** Overall correct-to-wrong incidence exceeds `2.5%` (or net gain $\Delta_{\text{net}}^{\text{gated}} \le 0$).
5. **Transfer Gate:** Zero-shot transfer to `Dream-v0-Instruct-7B` drops below pointwise remasking.

---

## 5. 27-Day Execution Schedule & GECCO 2027 Compliance (`Dec 29 – Jan 25`)

| Dates | Milestone | Key Deliverable |
|---|---|---|
| **Dec 29 – Dec 31** | Stage 0 (5 backend/hook items) + **48h Go/No-Go Pilot** | Verified backend, `~31k` pilot repairs, measured repairs/s |
| **Jan 1 – Jan 7** | Full budgeted tournament (`~62h` max incl. 20% margin) | `5`-seed `Alibi-GP` + core comparators + ablations |
| **Jan 8 – Jan 13** | Locked **`N=2,200`** Confirmation (`LLaDA` + `Dream`) + Table B + mechanism split *(ext.: `SDAR`/`LLaDA2.0-mini`/code if headroom)* | Final powered stats & qualitative alibi gallery |
| **Jan 14 – Jan 17** | 8p ACM `sigconf` draft + Supplement + **anonymization, 200-word abstract, AI-use disclosure & runnable code check** *(per official GECCO 2027 CFP!)* | Submission-ready blind PDF + clean-room zip |
| **Jan 18** | **GECCO 2027 Abstract Submission (200-word limit)** | Frozen claims & abstract |
| **Jan 19 – Jan 25** | Final verification & **Full Paper Submission** | Submitted! |
