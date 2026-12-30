# Frontier EA × Modern AI Ideation Brief (`GECCO 2027` & `ICML / NeurIPS / ICLR`)

> **Date:** `2026-12-29`
> **Purpose:** Divergent ideation + ruthless adversarial cross-examination between **Gemini Neon High (`gemini-4-neon-high`)** and **Astra 6.3 (`gpt-6.3-astra`)** to discover genuinely novel, scoop-proof, **`8+/10` Clear-Accept** research directions that **authentically fuse Evolutionary Computation (EA / GP / QD / MAP-Elites / CMA-ES / CMA-ME / NSGA-II / Coevolution)** with **frontier 2025–2026 AI paradigms (`JEPA / World Models`, `dLLMs`, `Flow Matching`, `Looped / Recurrent-Depth LLMs`)**.
>
> **Strict Grounding Rule:** Cite **ONLY** the verified arXiv IDs and facts listed below (all retrieved live from `export.arxiv.org` on `2026-12-29`). Never invent arXiv IDs, checkpoint names you are unsure exist, or fabricated numbers.

---

## 1. User's Goal, Timeline & Hardware Assets

- **Goal:** Build a research paper that **genuinely requires Evolutionary Computation (EC)** — strong enough for **`GECCO 2027` (`Jan 18` Abstract / `Jan 25` Full Paper — 27 days away)** — while connecting directly to **hot frontier AI topics (`JEPA / World Models`, `dLLMs`, `Flow Matching`, `Looped / Recurrent-Depth LLMs`)** so it also commands interest from **`ICML / NeurIPS / ICLR`** reviewers (either as a flagship GECCO paper or a clean 2-paper EC + ML research program).
- **Important Academic Rule:** No dual submission of the same manuscript. We design ONE flagship paper for GECCO 2027 (or a 2–3 month ICML/NeurIPS/ICLR track if the strongest idea genuinely needs more time).
- **Available Hardware:**
  - **Primary:** `1× NVIDIA B200` (`178.35 GiB VRAM`, `cc=10.0`, `torch 2.15.0+cu132`, `transformers 4.57.6`, `accelerate 1.13.0`, `scipy 1.16.3`, `numpy 2.3.4`, `scikit-learn 1.8.0`). Throughput reference: `~45,600` FP16 8B dLLM rollouts in `~68 min` via `6× MPS`.
  - **Already Cached Locally on B200 (`MODELS_DIR`, zero download cost):**
    `LLaDA-8B-Instruct`, `LLaDA-8B-Base`, `Dream-v0-Instruct-7B`, `Dream-v0-Base-7B`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `bge-m3`.
  - **External Open HF Checkpoints:** Downloadable via proxy on the B200 if justified (MUST note download/setup/environment risk inside the 27-day GECCO budget!). Be cautious: only rely on well-known open checkpoints (`Huginn`, `Ouro`, `V-JEPA 2`, `I-JEPA`, `DINO-WM`, `SiT`, `FLUX`/`SD3.5`, etc.) and flag download/integration risk explicitly if unverified locally.
- **Verified Local Repo Defects (if building on existing dLLM repo):** `src/pilots/idea_d/dllm_backend.py` currently has 3 baseline bugs (`OSE` score-noise vs rank-noise, `ReMDM` 0 remasks, `EB-Sampler` Eq. 2 mismatch) + argmax-only token commit (no stochastic token temperature sampling). Fix cost: ~0.5 day.

---

## 2. The Five Iron Laws of an `8+/10` Clear-Accept EA × Frontier-AI Paper

1. **Law 1 — EA Indispensability (No Fake EA!):**
   - Search space MUST be genuinely **non-enumerable**, **non-differentiable**, **high-dimensional / continuous / programmatic / combinatorial with strong epistasis or multimodality** (e.g., continuous dynamical programs, symbolic GP trees/algorithms, coevolutionary adversarial pairs, high-D latent/control spaces, open-ended QD archives).
   - **FORBIDDEN:** "NSGA-II over a 16/48 lookup table", "depth-2 tree over 4 features", or generic hyperparameter-knob tuning wrappers (`InferOpt`, `arXiv:2610.04473`, already owns constrained MO search over LLM inference knobs!).
   - MUST name exact matched-budget non-EA comparators (`Random`, `Sobol`, `Local Search / Coordinate Descent`, `BO/TPE`, `CEM`, `k-DPP`, `Greedy`, `Gradient/SFT` if applicable) and explain **mathematically/mechanistically WHY EA/GP/QD/CMA-ES/Coevolution outperforms them**.
2. **Law 2 — Scoop-Proof Positioning:**
   - Must differentiate cleanly against the live `2025–2026` arXiv radar below.
3. **Law 3 — Scientific Phenomenon / Mechanism (Not Just Engineering):**
   - Must uncover a surprising, falsifiable phenomenon or principle (e.g., phase transitions, deceptive latent traps, overthinking / spectral sharpening cliffs, adversarial world-model exploits, multi-objective failure frontiers, discovery of unexpected symbolic algorithms).
4. **Law 4 — Honest Killer Baselines & Matched Compute:**
   - Strict matched NFE / wall-clock / forward-pass budgets; zero toy-only benchmarks; explicit failure modes reported honestly.
5. **Law 5 — Realistic 27-Day Execution + 48-Hour Falsification (Go/No-Go) Pilot:**
   - Every proposal must include a concrete 48-hour Go/No-Go test on `1× B200` with numerical kill thresholds before committing full compute.

---

## 3. Verified Live `2025–2026` arXiv Competitive Radar (`export.arxiv.org`, `2026-12-29`)

### A. Diffusion LLMs (`dLLMs`)
- `2510.05040` (2025-10-06, ICLR 2026) — **HEX**: Training-free majority vote over heterogeneous block-size schedules (`GSM8K` `24.72% → 88.10%`, `MATH` `16.40% → 40.00%`).
- `2612.37904` (2026-12-22) — **Reveal Policies in Diffusion Language Models**: Polytope of reachable answer laws + exact finite-ensemble vote formula; **per-path hetero-temp SC ties 4-path reveal-policy mixing on `LLaDA-1.5` and `Dream-7B` `GSM8K`!**
- `2612.14222` (2026-12-09) — **From Coupling to Adaptation**: Scheduler ranking instability (`6×3×4×3`) + early-step prediction/selection proxies for per-input routing.
- `2612.30508` (2026-12-18) — **OSE**: Rank-based Plackett–Luce order perturbation + majority vote (`2–5×` diversity).
- `2608.00605` (2026-08-01) — **Evolutionary Decoding**: Training-free step-wise selection + block-wise mutation on LLaDA 2.0 to escape the diffusion confidence trap.
- `2609.27220` (2026-09-23) — **LOCKR**: Hidden-state trajectory planner detecting/repairing stable-but-wrong lock-in (shows surface signals like entropy/confidence/margin fail!).
- `2611.10486` (2026-11-07) — **Frequency-Aware Remasking**: Two-stage adaptive allocation + flip-frequency remasking (`MATH-500` `+3.73/+7.33 pp`).
- `2609.34509` (2026-09-28) — **TPP/EGI**: Shows LCR traps diversity; Top-Probability Position + Entropy-Guided Initialization restores diversity.
- `2610.30744` (2026-10-22) — **R²D**: Training-free Random Remask-Denoise Markov chain scaling (`>97%` hard Sudoku, `>99%` 3-SAT).
- `2604.06260` (2026-04-07) — **S³**: Stratified Scaling Search (admits failing to beat Best-of-K at matched compute).
- `2611.23154` (2026-11-17) — **Learning Stratified Policies**: LoRA adapter population for `pass@k` (*owns "stratified policies" terminology*).
- `2609.33038` (2026-09-27) — **DAST** & `2607.01179` (2026-07-01) — **QuasiMoTTo**: Marginal-preserving diversity & QMC coupling in AR token space.
- `2503.00307` — **ReMDM**; `2505.24857` — **EB-Sampler**; `2606.23567` — **SAS** (GRPO order policy); `2611.22576` — **ReMaRL**; `2611.10369` — **FEROM**.

### B. `JEPA` & Latent World Model Planning (Hot Dec-2026 Wave!)
- `2612.37206` (2026-12-22) — **When World Models Stall: Execution-Conditioned Planning in Latent Space**: Points out latent world-model planning objectives are Markovian/memoryless; when mismatch/non-convexity stalls progress, replanning repeats the same failing plan.
- `2611.22470` (2026-11-17) — **Escaping Latent Traps by Remembering: Training-Free Episodic Kernel Repulsion for World-Model Planning**.
- `2611.27124` (2026-11-20) — **A Plan or an Adversarial Example? A Round-Trip Check for Latent World Models**: Highlights that latent planners exploit adversarial pockets in world-model latent space!
- `2611.41001` (2026-11-30) — **Measuring the Planner in Latent World Model Evaluation**.
- `2611.23608` (2026-11-17) — **JEPA as a Transferable Optimizer: Learning and Understanding Black-Box Optimization from Reward-Agnostic Pretraining**.
- `2612.42557` (2026-12-26) — **Tunnel Room: Probing What JEPA World Models Preserve**.
- `2612.42044` (2026-12-25) — **DSSF: Robust Latent State Construction for JEPA-Based Visual Planning**.
- `2612.35332` (2026-12-21) — **Language-Reasoning JEPA: A Latent World Model for Planning over Language**.
- `2612.32755` (2026-12-20) — **How World Models Misjudge Actions: A Case Study of LeWM**.
- `2612.40732` (2026-12-24) — **LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning**.

### C. Flow Matching Inference-Time Scaling & Steering
- `2612.16641` (2026-12-10) — **OT-Steering: Inference-time Scaling and Steering of Diffusion Models Via Optimal Transport**.
- `2610.25479` (2026-10-18) — **Test-Time Scaling of Text-to-Image Flow Matching Models with Noise-Rejuvenated Sequential Monte Carlo**.
- `2611.28265` (2026-11-20) — **DeFlowCritic: Dense Latent Reward Alignment for Text-to-Image Flow Matching Models**.
- `2612.32426` (2026-12-19) — **VoronoiFlow: Diverse yet Realistic Human Motion Prediction via Multi-Hypothesis Flow Matching**.
- `2610.14588` (2026-10-10) — **Flow-Support-Weighted Proposals for Test-Time Verified VLA Policies**.

### D. Looped / Recurrent-Depth LLMs (Exploding Dec-2026 Wave!)
- `2612.44397` (2026-12-28) — **ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models**: Converts post-trained non-recurrent Transformers into looped models with 3 passes through middle layers via SFT.
- `2612.33405` (2026-12-20) — **When Looping Breaks Benign Overfitting: Spectral Sharpening and Statistical Overthinking in Looped Transformers**: Shows running extra loops at test time degrades accuracy beyond trained depth due to spectral sharpening / statistical overthinking (not just unstable dynamics!).
- `2612.43564` (2026-12-27) — **FastLoop: Accelerating Inference of Looped Language Models**.
- `2612.44395` (2026-12-28) — **Shortcut Learning Across Recurrent Depths in Language Models**.
- `2612.35043` (2026-12-21) — **The Depth Tax: How Looped Language Models Spend Recurrence Across Languages**.
- `2612.39608` (2026-12-23) — **Polyphase Looped Language Models**.
- `2612.35519` (2026-12-21) — **OmegaLoop: Towards Scalable Deep Looping in Language Models**.
- `2612.39723` (2026-12-23) — **Marlin: Recurrent KV Memory for Looped Language Models**.
- `2612.43807` (2026-12-27) — **The Watermelon Game: Can Looped Transformers Compose What They Learn Apart?**

### E. Generic MO/EA LLM Inference & QD Collisions (AVOID!)
- `2610.04473` (2026-10-03) — **InferOpt: Constrained Multi-Objective Search for LLM Inference Configurations** (*directly owns generic constrained MO black-box knob tuning for LLM serving — DO NOT propose another knob tuner!*).
- `2611.34760` (2026-11-25) — **One Model, Many Modes: Evolving System Prompt Ensembles for Creative Generation**.
- `2610.23470` (2026-10-16) — **QD-Rec: Open-Ended Evolution of Recommendations via Quality-Diversity**.
