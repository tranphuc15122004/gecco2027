OpenAI Codex v0.180.0
--------
workdir: /tmp/gecco_r2_sandbox
model: gpt-6.3-astra
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: high
reasoning summaries: none
session id: 01a2c341-850b-7b01-af3f-68169462e817
--------
user
You are a rigorous, independent, double-blind Program Committee reviewer for GECCO 2027 (Primary Track: EML - Evolutionary Machine Learning; Secondary: EMO).
Read ONLY the anonymized submission files in the current directory: DOSSIER.md, main.tex, sections/related_work.tex, references.bib, and PAPER_TABLES_V3_SUMMARY.md.
Write a candid, evidence-bounded peer review (no sycophancy, check EVERY number, theorem, proof, baseline, statistical claim, and limitation for consistency!).
Structure your review with:
1. Summary (3-5 sentences)
2. Strengths (evidence-backed)
3. Weaknesses & Concerns (severity-ranked: Critical / Major / Minor)
4. Mathematical & Statistical Rigor Audit (verify Prop 1, Thm 1, SoftPass, SmoothVote, W_psd, 5-fold CV, Nadeau-Bengio, McNemar/Holm, HV3, ECM, confirmatory set, FP16 vs NF4 audit)
5. Questions for Authors
6. Actionable Improvements for Camera-Ready
7. Numeric Scores Table: Overall (1-10), Confidence (1-5), Novelty (1-10), Technical Soundness (1-10), EML/GECCO Fit (1-10), Experiments & Baselines (1-10), Statistical Rigor & Claim-Evidence (1-10), Clarity & Story (1-10), Recommendation (Strong Accept / Accept / Weak Accept / Borderline / Weak Reject / Reject).
codex
I’ll read only the five named files, cross-check the claims against the tables and proofs, and distinguish what I can verify from what would require raw results.
exec
/bin/bash -lc 'wc -lc DOSSIER.md main.tex sections/related_work.tex references.bib PAPER_TABLES_V3_SUMMARY.md; cat DOSSIER.md' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
   27  3059 DOSSIER.md
  344 39439 main.tex
   52 10494 sections/related_work.tex
  391 16416 references.bib
  164 14454 PAPER_TABLES_V3_SUMMARY.md
  978 83862 total
# GECCO 2027 Double-Blind Submission Dossier — `MO-EvoTeam` (v3 Final, Unquantized FP16)

> **Double-Blind Anonymized Manuscript Bundle:**
> - Primary ACM `sigconf` LaTeX: `main.tex` (8 content pages + references)
> - Related Work section: `sections/related_work.tex`
> - Bibliography: `references.bib` (37 references)
> - Exact Verified Experimental Summary: `PAPER_TABLES_V3_SUMMARY.md`
> - Primary Track: **EML** (*Evolutionary Machine Learning*); Secondary Track: **EMO** (*Evolutionary Multi-Objective Optimization*)

## Key Empirical & Methodological Scope
1. **Unquantized FP16 on NVIDIA B200 (`45,600` rollouts, `nan=0`, `bs=32` w/ `4/4` exact parity vs `bs=1`):**
   - 2 distinct frozen dLLMs: `LLaDA-8B-Instruct` (from scratch) and `Dream-v0-Instruct-7B` (AR-initialized).
   - 3 verifiable reasoning domains: `4×4 Sudoku-Hard` (9 blanks, `L=64, T=20`), `Countdown-3` (`L=64, T=20`, safe-AST verifier), `GSM8K` (`L=128, T=32`).
   - `600` model–task evaluations: `150` dev tasks/model (`50`/domain) + `150` strictly disjoint untouched confirmatory tasks/model (`0%` prompt overlap).
2. **Precision-Robustness Audit (`FP16 vs 4-bit NF4`, `N=150` shared tasks/model):**
   - LLaDA: Spearman `rho=0.9405` (`p<1e-10`), exact agreement `85.7%`, mean `0.4175 vs 0.4058`, `center_out·margin·t0` on Sudoku `0.800 vs 0.780`.
   - Dream: Spearman `rho=0.8541` (`p<1e-10`), exact agreement `78.3%`, mean `0.3069 vs 0.2717` (invalid drops `16.0%→14.2%`, Sudoku `45.3%→38.4%`), `center_out·margin·t0` on Sudoku `0.000 vs 0.000`.
3. **Additional Non-Enumerable & Baseline Coverage:**
   - Expanded `M=48` bank (`C(48,4)=194,580`; `C(48,8)≈3.77×10^8` teams at `K=8`).
   - `Exact-PF` exhaustive enumeration (`C(24,4)=10,626` teams) verifying `5/5` fold match at `8.2×–8.9×` speedup.
   - Strong matched-NFE dLLM baselines: `OSE-K4 (τ=0.35)`, `OSE-Tuned (train-selected τ∈{0.10, 0.20, 0.35, 0.50})`, `ReMDM-K4` (exact `4×T` NFE), `EB-Sampler-K4` (`<=4×T` NFE).
   - Non-overlapping stratified 5-fold CV (`N=150` unique/model, zero pseudo-replication), exact Wilson 95% CIs, exact paired McNemar + Holm–Bonferroni, Nadeau–Bengio corrected 10-split `t`-tests, fair cardinality-matched 3-point `HV3` for every multi-point baseline, piecewise-linear `ECM`, non-transductive `Z-Vote@K`, zero-shot cross-model transfer, and leave-one-domain-out transfer.
4. **Theory & Negative Result:**
   - **Proposition 1:** Normalized `SoftPass@K` (`(1-δ^m)/(1-δ^K)`) monotonicity, `[0,1]` bounds, submodularity, exact limits `δ→0+ = Pass@K`, `δ→1- = mean(m/K)`.
   - **Theorem 1:** Wrong-answer collision Markov bound on multi-class plurality failure (`Pr[VoteFail ∧ m_i ≥ 2] ≤ Σ W_{ab}`), treating `__INVALID__` as a shared failure symbol inside PSD `W_psd`.
   - **Algorithm 1:** Decoupled GPU-once, CPU-NSGA-II pipeline.
   - **Controlled Negative Result (`MaskCross`, 4-bit NF4 pilot, `115` wrong-parent pairs):** Disagreement-remasking token crossover fails to beat matched-NFE mutation or `OSE` on `4×4` Sudoku and `Countdown-3`.

exec
/bin/bash -lc 'cat -n main.tex | head -n 185' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
     1	\documentclass[sigconf,anonymous,review]{acmart}
     2	
     3	% Remove ACM copyright boilerplate for clean anonymous review draft
     4	\settopmatter{printacmref=false}
     5	\renewcommand\footnotetextcopyrightpermission[1]{}
     6	\acmConference[GECCO '27]{Genetic and Evolutionary Computation Conference}{July 2027}{Anonymous Review}
     7	\acmYear{2027}
     8	\pagestyle{plain}
     9	
    10	\usepackage{amsmath}
    11	\usepackage{amsfonts}
    12	\usepackage{amsthm}
    13	\usepackage{booktabs}
    14	\usepackage{graphicx}
    15	\usepackage{multirow}
    16	\usepackage{xcolor}
    17	\usepackage{algorithm}
    18	\usepackage{algorithmic}
    19	\usepackage{enumitem}
    20	
    21	\newtheorem{proposition}{Proposition}
    22	\newtheorem{theorem}{Theorem}
    23	
    24	\newcommand{\MO}{\textsc{MO-EvoTeam}}
    25	\newcommand{\OSE}{\textsc{OSE}}
    26	
    27	\begin{document}
    28	
    29	\title[MO-EvoTeam: Complementary Unmasking Order Teams for dLLMs]{MO-EvoTeam: Multi-Objective Evolution of Transferable Complementary Unmasking Order Teams for Masked Diffusion Language Models}
    30	
    31	\author{Anonymous Authors}
    32	\affiliation{\institution{Double-Blind Submission --- GECCO 2027}}
    33	
    34	\begin{CCSXML}
    35	<ccs2012>
    36	 <concept>
    37	  <concept_id>10010147.10010178.10010205</concept_id>
    38	  <concept_desc>Computing methodologies~Search methodologies</concept_desc>
    39	  <concept_significance>500</concept_significance>
    40	 </concept>
    41	 <concept>
    42	  <concept_id>10010147.10010257.10010293.10011809</concept_id>
    43	  <concept_desc>Computing methodologies~Bio-inspired approaches</concept_desc>
    44	  <concept_significance>500</concept_significance>
    45	 </concept>
    46	</ccs2012>
    47	\end{CCSXML}
    48	
    49	\ccsdesc[500]{Computing methodologies~Search methodologies}
    50	\ccsdesc[500]{Computing methodologies~Bio-inspired approaches}
    51	
    52	\keywords{Masked diffusion language models, evolutionary machine learning, multi-objective optimization, test-time scaling, ensemble selection}
    53	
    54	\begin{abstract}\sloppy
    55	Masked diffusion language models (dLLMs) generate tokens iteratively in arbitrary parallel orders, creating an inference-time control space absent from causal autoregressive models. Prior decoding methods optimize a \emph{single} trajectory policy per checkpoint, while Order-Space Exploration (\OSE{}) perturbs one heuristic via i.i.d.\ draws. Using \textbf{45,600 unquantized FP16 rollouts} ($\mathrm{NaN}{=}0$) across $600$ model--task evaluations ($150$ dev $+$ $150$ strictly disjoint confirmatory tasks/model on $4{\times}4$ Sudoku-Hard, 3-number Countdown, and GSM8K) on frozen LLaDA-8B-Instruct and Dream-v0-Instruct-7B, we uncover three structural phenomena: (i) unmasking policy accuracy varies $3.04\times$--$5.85\times$ overall ($0\%$--$88\%$ on $4{\times}4$ Sudoku), (ii) policy rankings are weakly correlated across domains within a backbone and invert sharply across architectures (\texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}: $80\%$ on LLaDA vs.\ $0\%$ on Dream, confirmed identically in both FP16 and 4-bit NF4; $\rho{=}0.941/0.854$), and (iii) co-failing policies emit identical wrong answers up to $81.4\%$ of the time. A controlled 4-bit NF4 ablation on $115$ wrong-parent pairs further shows that disagreement-remasking token crossover fails to beat matched-NFE mutation or \OSE{}. We introduce \MO{}, an evolutionary machine learning framework decoupling GPU-once extraction of a factorized policy bank ($M{=}24$, expanded to non-enumerable $M{=}48$, up to $3.77{\times}10^8$ teams at $K{=}8$) from CPU-side fixed-cardinality NSGA-II optimizing normalized fault-tolerant submodular coverage ($\widetilde{\mathrm{SoftPass}}@K$), tie-unbiased expected consensus ($\mathrm{SmoothVote}@K$), and PSD spectral quality--diversity ($\mathrm{SQD}$ / collision-aware $\mathrm{A\text{-}SQD}$). Under non-overlapping 5-fold CV ($N{=}150$ unique/model), \MO{} recovers exact $10{,}626$-team Pareto fronts on $5/5$ folds at $8.2\times$--$8.9\times$ speedup; on the \emph{untouched} confirmatory set ($N{=}150$/model, $0\%$ overlap), it significantly beats \OSE{}-$K4$ on both metrics for both backbones ($p{\le}0.047$; $+8.0$--$8.7\,\mathrm{pp}$ $\mathrm{Pass}@4$, $+8.7$--$10.7\,\mathrm{pp}$ $\mathrm{Vote}@4$), beats \OSE{}-Tuned on Dream $\mathrm{Pass}@4$ ($p{=}0.0192$), achieves competitive parity with \textsc{ReMDM}-$K4$, \textsc{EB-Sampler}-$K4$, and $k$-DPP, and transfers zero-shot across architectures ($\mathrm{Vote}@4{=}0.600$ on Dream$\to$LLaDA).
    56	\end{abstract}
    57	
    58	\maketitle
    59	
    60	% ==========================================================================
    61	\section{Introduction}
    62	\label{sec:intro}
    63	
    64	Masked diffusion language models (dLLMs)---such as LLaDA-8B~\cite{nie2025llada}, trained from scratch without causal masking, and Dream-7B~\cite{ye2025dream}, initialized from autoregressive (AR) Qwen2---generate sequences by iteratively unmasking a canvas of \texttt{[MASK]} tokens over $T$ denoising steps. Unlike AR models restricted to left-to-right decoding, dLLMs expose an explicit \emph{unmasking order} decision at every step.
    65	
    66	Existing training-free decoders~\cite{wu2026fastdllm,benhamu2025ebsampler,kasa2026fastdllmpp,peng2025p2,aman2026logicdiff,wang2025remdm,zuo2026freqremask} and reinforcement learning (RL) controllers~\cite{jazbec2026unmaskpolicy,shibaev2026remarl} optimize a \emph{single} decoding rule for one fixed checkpoint. Our unquantized FP16 audit on frozen LLaDA-8B and Dream-7B across $4{\times}4$ Sudoku-Hard, Countdown-3, and GSM8K reveals why no single heuristic suffices: overall single-policy accuracy spans $0.187{\to}0.567$ ($3.04\times$) on LLaDA-8B and $0.087{\to}0.507$ ($5.85\times$) on Dream-7B, with $4{\times}4$ Sudoku spanning $0\%$--$88\%$ (LLaDA) and $0\%$--$84\%$ (Dream). Within each backbone, cross-domain rank correlations are mostly null (LLaDA: $\rho\in[0.029,0.256]$, all $p>0.22$; Dream Countdown-3 vs.\ Sudoku/GSM8K: $\rho{=}-0.003,-0.184$). Across architectures, \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0} scores $80.0\%$ on LLaDA Sudoku yet $0.0\%$ on Dream Sudoku---confirmed in both unquantized FP16 and 4-bit NF4. Moreover, co-failing policies collide on identical wrong answers up to $81.4\%$ of the time, crippling naive majority voting.
    67	
    68	For test-time compute scaling, Order-Space Exploration (\OSE{})~\cite{hashemzadeh2027ose} perturbs a single confidence heuristic with i.i.d.\ Plackett--Luce noise. However, even its \emph{temperature} inverts across domains (low $\tau{=}0.10$ dominates Sudoku while high $\tau{=}0.50$ dominates Countdown-3), and i.i.d.\ draws exhibit a $44.0\%$ plurality-vote tie rate on both models in FP16. Alternative search methods require dynamic MCTS trees~\cite{misaki2026unmaskfork} or external PRMs~\cite{miles2026stitching}, while single-chain evolutionary logit mutation~\cite{sun2026evodecoding} does not build parallel complementary teams. Classic subset selectors optimize either coverage alone (greedy submodular set cover~\cite{nemhauser1978submodular}) or binary correctness determinants ($k$-DPP~\cite{kulesza2012dpp}), ignoring answer-level wrong-answer collisions and non-submodular plurality voting.
    69	
    70	\paragraph{Contributions (EML Primary / EMO Secondary).}
    71	We formulate complementary unmasking-team selection as an offline evolutionary machine learning (EML) problem over a frozen dLLM's factorized policy space:
    72	\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]
    73	    \item \textbf{C1 (Unquantized FP16 Discovery \& Precision Audit):} Characterization across $45{,}600$ FP16 rollouts of $3.04\times$--$5.85\times$ policy spread, weak within-model cross-domain rank stability, architecture-level inversions ($80\%{\to}0\%$), wrong-answer collisions ($0\%$--$81.4\%$), \OSE{} temperature inversion across domains, and a $300$-task FP16-vs-NF4 audit ($\rho{=}0.941$ LLaDA, $0.854$ Dream).
    74	    \item \textbf{C2 (Algorithm \& Theory --- \MO{}):} A decoupled \emph{GPU-once, CPU-evolution} framework pairing a factorized bank ($M{=}24$ / non-enumerable $M{=}48$) with fixed-cardinality NSGA-II optimizing normalized submodular $\widetilde{\mathrm{SoftPass}}@K$ (Prop.~\ref{prop:softpass}), tie-unbiased $\mathrm{SmoothVote}@K$, and PSD spectral quality--diversity ($\mathrm{SQD}$/$\mathrm{A\text{-}SQD}$), grounded by a multi-class plurality collision bound (Thm.~\ref{thm:plurality}).
    75	    \item \textbf{C3 (Rigorous Evaluation & Transfer):} Non-overlapping 5-fold CV ($N{=}150$ unique/model), Nadeau--Bengio 10-split $t$-tests, \textsc{Exact-PF} enumeration ($\binom{24}{4}{=}10{,}626$), fair 3-point $\mathrm{HV}_3$, linear $\mathrm{ECM}$, matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$, $K{=}8$ non-enumerable scaling ($\binom{48}{8}{\approx}3.77{\times}10^8$), zero-shot cross-model and LODO transfer, plus an untouched confirmatory set ($N{=}150$/model, $0\%$ prompt overlap).
    76	    \item \textbf{C4 (Negative Result on Token Crossover):} Controlled evidence on $115$ wrong-parent pairs (4-bit NF4) showing disagreement-remasking two-parent token crossover fails to beat matched-NFE mutation or \OSE{} on $4{\times}4$ Sudoku and Countdown-3.
    77	\end{itemize}
    78	
    79	% ==========================================================================
    80	\input{sections/related_work}
    81	
    82	% ==========================================================================
    83	\section{Empirical and Mechanistic Analysis}
    84	\label{sec:analysis}
    85	
    86	Our primary benchmark extracts unquantized \textbf{FP16} policy banks on an NVIDIA B200 ($\mathrm{NaN}{=}0$, $bs{=}32$, verified $4/4$ exact text parity vs.\ $bs{=}1$) over $N{=}50$ dev tasks/domain across $4{\times}4$ \textsc{Sudoku-Hard} ($9$ blanks, $L{=}64, T{=}20$), \textsc{Countdown-3} ($L{=}64, T{=}20$, safe-AST verifier), and \textsc{GSM8K} ($L{=}128, T{=}32$, \texttt{\#\#\#\# <num>}), plus $N{=}50$/domain strictly disjoint confirmatory tasks ($0\%$ prompt overlap) on frozen \texttt{LLaDA-8B-Instruct} and \texttt{Dream-v0-Instruct-7B} ($45{,}600$ total FP16 rollouts, including $12$ dedicated i.i.d.\ \OSE{} draws at $\tau{=}0.35$ and matched-NFE \OSE{} temperature sweep, \textsc{ReMDM}, and \textsc{EB-Sampler}).
    87	
    88	\begin{figure*}[t]
    89	    \centering
    90	    \includegraphics[width=0.98\textwidth]{figures/fig1_order_landscape.pdf}
    91	    \caption{(a) Unquantized FP16 accuracy of all $M{=}24$ full-factorial unmasking policies across both frozen dLLMs and all three domains (sorted by mean accuracy). Red border highlights \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}, scoring $0.80$ on LLaDA $4{\times}4$ Sudoku yet collapsing to $0.00$ on Dream. (b) Conditional wrong-answer collision probability $P(\hat{y}_a{=}\hat{y}_b \mid \text{both wrong \& valid})$ on LLaDA FP16 (range $0.030$--$0.803$, mean $0.232$).}
    92	    \label{fig:landscape}
    93	\end{figure*}
    94	
    95	\subsection{Policy Sensitivity, \OSE{} Temp Inversion, and Collisions}
    96	Table~\ref{tab:main_effects} and Figure~\ref{fig:landscape}(a) report FP16 factorial main effects on $M{=}24$ ($4$ priors $\times$ $3$ scoring rules $\times$ $2$ Gumbel temperatures). No single factor wins everywhere: \texttt{ltr} leads LLaDA GSM8K ($0.52$) and Dream GSM8K ($0.41$) yet trails badly on LLaDA Sudoku ($0.35$); \texttt{second\_half} leads both backbones on Sudoku ($0.67/0.68$) yet drops to $0.35/0.32$ on GSM8K; \texttt{center\_out} collapses to $0.06$ on Dream Sudoku (\texttt{center\_out}/\texttt{margin}/\texttt{t0}: $0.000$ vs.\ $0.800$ on LLaDA); and $\tau{=}0.25$ cuts LLaDA Sudoku by $-29\,\mathrm{pp}$ ($0.67{\to}0.38$) while raising Dream Countdown-3 ($0.12{\to}0.17$). Within LLaDA, all cross-domain Spearman correlations are null ($\rho\in[0.029,0.256]$, all $p>0.22$); within Dream, Countdown-3 is uncorrelated or negative vs.\ Sudoku ($\rho{=}-0.003, p{=}0.987$) and GSM8K ($\rho{=}-0.184, p{=}0.390$), while Sudoku--GSM8K is moderate ($\rho{=}0.530, p{=}0.008$). Between LLaDA and Dream, rank correlation is $\rho{=}0.515$ ($p{=}0.010$) on Sudoku, $-0.273$ ($p{=}0.196$) on Countdown-3, and $0.498$ ($p{=}0.013$) on GSM8K (combined $M{=}24$: $\rho{=}0.506, p{=}0.012$; $M{=}48$: $\rho{=}0.616, p{<}0.001$). Crucially, even \OSE{} exhibits \emph{temperature inversion}: in FP16, \texttt{ose\_t10} beats \texttt{ose\_t50} on Sudoku while \texttt{ose\_t50} outperforms on noisy search tasks, confirming no single fixed \OSE{} temperature suffices.
    97	
    98	\begin{table}[t]
    99	\centering
   100	\caption{FP16 policy spread and factorial main effects ($N{=}50$/domain; \texttt{O24}/\texttt{O48}/\texttt{O12}: oracle over $M{=}24$, $M{=}48$, and $12$ \OSE{} draws).}
   101	\label{tab:main_effects}
   102	\scriptsize
   103	\setlength{\tabcolsep}{2.4pt}
   104	\begin{tabular}{@{}l c c c c c@{}}
   105	\toprule
   106	\textbf{Model / Dom.} & \textbf{Min$\to$Max} & \textbf{O24/48/12} & \textbf{C/M/NegE} & \textbf{U/L/Ctr/2nd} & \textbf{t0 / t.25} \\
   107	\midrule
   108	LLaDA Sud.\ $4{\times}4$ & .00$\to$.88 & .98/.98/.94 & .65/.68/.25 & .62/.35/.47/.67 & .67/.38 \\
   109	LLaDA CD-3 & .12$\to$.46 & .66/.72/.70 & .30/.31/.28 & .29/.35/.28/.26 & .30/.29 \\
   110	LLaDA GSM8K & .26$\to$.60 & .90/.92/.84 & .46/.46/.38 & .43/.52/.42/.35 & .44/.43 \\
   111	\midrule
   112	Dream Sud.\ $4{\times}4$ & .00$\to$.84 & 1.0/1.0/.98 & .56/.47/.25 & .48/.48/.06/.68 & .49/.36 \\
   113	Dream CD-3 & .02$\to$.32 & .58/.88/.60 & .16/.14/.14 & .15/.14/.14/.14 & .12/.17 \\
   114	Dream GSM8K & .20$\to$.54 & .86/.88/.74 & .34/.42/.30 & .36/.41/.31/.32 & .36/.34 \\
   115	\bottomrule
   116	\end{tabular}
   117	\end{table}
   118	
   119	Figure~\ref{fig:landscape}(b) shows conditional wrong-answer collisions averaging $0.232{\pm}0.166$ (range $0.030$--$0.803$) on LLaDA and $0.241{\pm}0.157$ (range $0.000$--$0.814$) on Dream. Mean token confidence exhibits a $+0.0475$ offset between \texttt{margin} ($0.9205$) and \texttt{neg\_entropy} ($0.8730$) on LLaDA---exceeding the $+0.0343$ correct-vs-wrong gap ($0.9238$ vs.\ $0.8895$)---and $+0.0212$ vs.\ $+0.0346$ on Dream. Under 5-fold CV, \OSE{}-$K4$ ties on $44.0\%$ of instances on \emph{both} models, whereas \MO{} cuts ties to $25.9\%$ (LLaDA) and $24.7\%$ (Dream). Unextractable (\texttt{\_\_INVALID\_\_}) outputs average $6.1\%$ ($0.0\%$--$34.0\%$) on LLaDA and $14.2\%$ ($0.7\%$--$38.0\%$) on Dream in FP16---confirming high invalid rates on Sudoku stem primarily from format/order behavior rather than 4-bit quantization.
   120	
   121	\subsection{Negative Result: Token-Level Crossover (\textsc{MaskCross})}
   122	Prior to policy-team evolution, we tested two-parent token-level crossover (\textsc{MaskCross}), remasking disagreeing positions between two incorrect trajectories on $96$ tasks/model (4-bit NF4 pilot, $48$ $4{\times}4$ Sudoku $+$ $48$ Countdown-3; dual-parent inheritance $0.6827/0.5744$). Strictly on wrong-parent pairs (Table~\ref{tab:maskcross}), \textsc{MaskCross} never beats \textsc{Random-Span} and trails matched-NFE single-parent mutation by $2.0\times$--$3.5\times$ and \OSE{} by $3.6\times$--$5.3\times$. Mixing conflicting partial assignments breaks global constraints, motivating policy-space evolution.
   123	
   124	\begin{table}[t]
   125	\centering
   126	\caption{Controlled 4-bit NF4 ablation on wrong-parent pairs ($4{\times}4$ Sudoku $+$ Countdown-3): \textsc{MaskCross} rescue rate vs.\ matched-NFE baselines.}
   127	\label{tab:maskcross}
   128	\scriptsize
   129	\setlength{\tabcolsep}{3.5pt}
   130	\begin{tabular}{@{}l c c c c c c@{}}
   131	\toprule
   132	\textbf{Model} & \textbf{Pairs} & \textbf{MaskCross} & \textbf{RandSpan} & \textbf{Mutation} & \textbf{OSE} & \textbf{Dual Inh.} \\
   133	\midrule
   134	LLaDA-8B & 57 & 0.0352 & 0.0352 & 0.1241 & \textbf{0.1259} & 0.6827 \\
   135	Dream-7B & 58 & 0.0161 & 0.0185 & 0.0323 & \textbf{0.0854} & 0.5744 \\
   136	\bottomrule
   137	\end{tabular}
   138	\end{table}
   139	
   140	% ==========================================================================
   141	\section{Method: \MO{}}
   142	\label{sec:method}
   143	
   144	\MO{} decouples GPU inference from CPU multi-objective search in three leak-free stages (Algorithm~\ref{alg:mo_evoteam}).
   145	
   146	\subsection{Stage 1: GPU-Once Factorized Policy Bank}
   147	At denoising step $t$, for every masked position $i\in\mathcal{M}_t$ (with \texttt{[MASK]} logit masked to $-\infty$), policy $\pi_j \in \Pi$ scores priority via
   148	\begin{equation}
   149	s_j^{(t)}(i) = \phi_{\mathrm{mode}_j}\!\big(p_i^{(t)}\big) + b_{\mathrm{prior}_j}(i) + \tau_j g_i^{(t)}, \quad g_i^{(t)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0,1),
   150	\end{equation}
   151	committing the top-$k_t$ positions. The $M{=}24$ bank crosses $3$ scoring rules (\texttt{confidence}: $\max_v p_{iv}$; \texttt{margin}: $p_{i,(1)}{-}p_{i,(2)}$; \texttt{neg\_entropy}: $1{+}\sum_v p_{iv}\log p_{iv}/\log V$), $4$ priors (\texttt{uniform}: $0$; \texttt{ltr}: $0.18(1{-}2t)$; \texttt{center\_out}: $0.18(1{-}4|t{-}0.5|)$; \texttt{second\_half}: $\pm 0.18$ split at $t{=}0.5$), and $2$ temperatures ($\tau\in\{0.0,0.25\}$, seed $2000{+}j$). The extended $M{=}48$ superset ($\binom{48}{4}{=}194{,}580$; \mbox{$\binom{48}{8}{\approx}3.77{\times}10^8$}) adds $\tau{=}0.40$ across all $12$ prior--mode pairs plus \texttt{rtl} and \texttt{edges\_in} priors at $\tau\in\{0.0,0.25\}$. Policies sharing a prompt run in zero-padding batches, storing correctness $C$, verifier-free canonical answers $Y$ (\texttt{-1} for \texttt{\_\_INVALID\_\_}), and mean confidences $P$.
   152	
   153	\subsection{Stage 2: Anti-Overfit Multi-Objective Evolution}
   154	Diagnostic exploration on an earlier \MO{} v1 (hard $\mathrm{Pass}@K$, hard-tie $\mathrm{Vote}@K$, pairwise disagreement $p_{\mathrm{div}}$) revealed Winner's Curse overfitting: $p_{\mathrm{div}}$ rewarded pairing $0\%$-accuracy policies with strong ones (train--test gap $r{=}+0.356/+0.483$), whereas $\log\det(L_{S,S})$ exhibited near-zero gap correlation ($r{=}-0.042/-0.013$). Given fixed $|S|{=}K$, \MO{} maximizes three objectives strictly on training split $I_{\mathrm{tr}}$:
   155	\begin{enumerate}[leftmargin=1.4em,itemsep=1.5pt,topsep=2pt]\sloppy
   156	    \item \textbf{Normalized Fault-Tolerant Coverage ($\widetilde{\mathrm{SoftPass}}@K$):}
   157	    \begin{equation}
   158	    f_1(S) = \frac{1}{|I_{\mathrm{tr}}|}\sum_{i\in I_{\mathrm{tr}}} \frac{1 - \delta^{m_i(S)}}{1 - \delta^K}, \quad m_i(S) = \sum_{j\in S} C_{i,j}, \quad \delta = \frac{1}{K}.
   159	    \label{eq:softpass}
   160	    \end{equation}
   161	    \item \textbf{De-Biased Expected Consensus ($\mathrm{SmoothVote}@K$):} Let $\mathcal{T}_i(S)$ be distinct valid canonical answers tied for maximum plurality count ($\emptyset$ if all $K$ are \texttt{\_\_INVALID\_\_}), and $c_i(a){=}1$ iff $a$ satisfies the verifier:
   162	    \begin{equation}
   163	    f_2(S) = \frac{1}{|I_{\mathrm{tr}}|}\sum_{i\in I_{\mathrm{tr}}} \frac{\sum_{a\in\mathcal{T}_i(S)} c_i(a)}{\max(1, |\mathcal{T}_i(S)|)},
   164	    \label{eq:smoothvote}
   165	    \end{equation}
   166	    which equals expected accuracy under uniform random tie-breaking and handles multi-valid Countdown-3 expressions.
   167	    \item \textbf{Spectral Quality--Diversity ($\mathrm{SQD}$ / $\mathrm{A\text{-}SQD}$):} With $q_j{=}0.05{+}\frac{1}{|I_{\mathrm{tr}}|}\sum_i C_{i,j}$, correctness cosine Gram $S^{\mathrm{corr}}_{ab}{=}\cos(C_{:,a}, C_{:,b})$ ($0$ off-diagonal if zero-norm; $1$ diagonal), and wrong-answer collision Gram (treating \texttt{\_\_INVALID\_\_} as a shared failure symbol):
   168	    \begin{equation}
   169	    W_{ab} = \frac{1}{|I_{\mathrm{tr}}|}\sum_{i\in I_{\mathrm{tr}}} \mathbb{I}\!\big[C_{ia}{=}0 \wedge C_{ib}{=}0 \wedge Y_{ia}{=}Y_{ib}\big].
   170	    \end{equation}
   171	    Setting $W_{\mathrm{psd}}{=}W{+}\operatorname{diag}(\max(0, 1{-}\operatorname{diag}(W)))$, $S{=}(1{-}\alpha_w)S^{\mathrm{corr}}{+}\alpha_w W_{\mathrm{psd}}$, and $L{=}(qq^\top)\odot S + \varepsilon I$ ($\varepsilon{=}10^{-4}$), we maximize
   172	    \begin{equation}
   173	    f_3(S) = \frac{1}{K}\log\det(L_{S,S}).
   174	    \label{eq:sqd}
   175	    \end{equation}
   176	    Here $\alpha_w{=}0$ gives $\mathrm{SQD}$; \textsc{MO-Unified-CV} selects $\alpha_w\in\{0.0,0.15,0.35\}$ strictly via train-only 3-fold inner CV.
   177	\end{enumerate}
   178	
   179	\begin{proposition}[Normalized $\widetilde{\mathrm{SoftPass}}@K$]
   180	\label{prop:softpass}
   181	For fixed $K\ge 2$ and $\delta\in(0,1)$, $f_1(S)$ in Eq.~\eqref{eq:softpass} is monotone non-decreasing, normalized to $[0,1]$, and submodular in $S$, with $\lim_{\delta\to 0^+} f_1(S) = \mathrm{Pass}@K(S)$ and $\lim_{\delta\to 1^-} f_1(S) = \frac{1}{K}\sum_{j\in S}\hat{p}_j$.
   182	\end{proposition}
   183	\begin{proof}[Proof sketch]
   184	Discrete marginal gain $g(m+1)-g(m)=\frac{(1-\delta)\delta^m}{1-\delta^K}>0$ strictly decreases in $m$; composition with modular $m_i(S)$ preserves monotonicity and submodularity. As $\delta{\to}0^+$, $g(0){=}0$ and $g(m){\to}1$ ($m{\ge}1$). By L'H\^opital's rule, $\lim_{\delta\to 1^-} g(m){=}m/K$.
   185	\end{proof}

exec
/bin/bash -lc 'cat -n main.tex | tail -n +186; cat -n PAPER_TABLES_V3_SUMMARY.md' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
   186	
   187	\begin{theorem}[Wrong-Answer Collision Bound on Plurality Failure]
   188	\label{thm:plurality}
   189	For $K$-policy team $S$ on task $i$, let $Z_{ab}^{(i)} = \mathbb{I}[C_{ia}{=}0 \wedge C_{ib}{=}0 \wedge Y_{ia}{=}Y_{ib}]$. Whenever plurality vote fails despite $m_i(S){\ge}2$ correct policies, some wrong answer attracts at least $m_i(S)$ votes, forcing $\sum_{\{a,b\}\subset S} Z_{ab}^{(i)} \ge \binom{m_i(S)}{2} \ge 1$. By Markov's inequality,
   190	\begin{equation}
   191	\Pr\!\big[\mathrm{VoteFail}(S) \;\wedge\; m_i(S) \ge 2\big] \;\le\; \sum_{\{a,b\}\subset S} W_{ab}.
   192	\label{eq:collision_bound}
   193	\end{equation}
   194	\end{theorem}
   195	\begin{proof}
   196	If $\tilde{y}\neq y_i^*$ wins or ties plurality against $m_i(S){\ge}2$ correct policies, at least $m_i(S)$ distinct policies fail with $\tilde{y}$, creating $\ge \binom{m_i(S)}{2}\ge 1$ colliding pairs $\{a,b\}$. Taking expectations yields $\Pr[\mathrm{VoteFail}(S)\wedge m_i(S)\ge 2] \le \mathbb{E}\big[\sum_{\{a,b\}\subset S} Z_{ab}^{(i)}\big] = \sum_{\{a,b\}\subset S} W_{ab}$.
   197	\end{proof}
   198	$W_{\mathrm{psd}}$ is guaranteed PSD (sum of rank-1 task--answer outer products plus non-negative diagonal shift), so $L\succ 0$ by the Schur product theorem. (Unlike $f_1$, $\log\det(L_{S,S})$ is submodular but not guaranteed monotone when $q_j$ induces eigenvalues $<1$.)
   199	
   200	\begin{algorithm}[t]
   201	\caption{\MO{}: Decoupled Policy-Team Evolution}
   202	\label{alg:mo_evoteam}
   203	\scriptsize
   204	\begin{algorithmic}[1]
   205	\REQUIRE Frozen dLLM $\mathcal{M}$; bank $\Pi{=}\{\pi_1,\dots,\pi_M\}$; train split $I_{\mathrm{tr}}$; team size $K$; NSGA-II budget $(N_{\mathrm{pop}}, G)$; grid $\mathcal{A}$
   206	\STATE \textbf{Stage 1 (GPU-once):} Run $\pi_j \in \Pi$ on $I_{\mathrm{tr}}$; cache $C$, canonical verifier-free answers $Y$ (\texttt{-1} for \texttt{\_\_INVALID\_\_}), and mean confidences $P$.
   207	\STATE \textbf{Stage 2 (CPU):} Build $S^{\mathrm{corr}}, W_{\mathrm{psd}}$ on $I_{\mathrm{tr}}$; pick $\alpha_w^*\in\mathcal{A}$ via 3-fold inner CV (\textsc{MO-Unified-CV}) or set $\alpha_w^*{=}0$ ($\mathrm{SQD}$).
   208	\STATE Form $L=(qq^\top)\odot((1{-}\alpha_w^*)S^{\mathrm{corr}}{+}\alpha_w^* W_{\mathrm{psd}})+\varepsilon I$; init unique population $\mathcal{P}_0$.
   209	\FOR{$g = 1$ \TO $G$}
   210	    \STATE Intersection-preserving crossover ($p_c{=}0.7$), 1-swap mutation ($p_m{=}0.8$); skip cached duplicates.
   211	    \STATE Evaluate $\mathbf{f}(S){=}\big(\widetilde{\mathrm{SoftPass}}@K,\, \mathrm{SmoothVote}@K,\, \frac{1}{K}\log\det L_{S,S}\big)$ on $I_{\mathrm{tr}}$; select $\mathcal{P}_g$ via NSGA-II~\cite{deb2002nsgaii}.
   212	\ENDFOR
   213	\STATE Extract \textbf{Knee} (closest to $(1,1,1)$), \textbf{Cov}, \textbf{Vote} from normalized Rank-0 front.
   214	\STATE \textbf{Stage 3 (Test, $K{\times}T$ NFE):} Run $S^*$ in parallel; aggregate via equal-weight plurality vote (deterministic \texttt{sum(conf)} tie-break).
   215	\end{algorithmic}
   216	\end{algorithm}
   217	
   218	% ==========================================================================
   219	\section{Experimental Setup and Results}
   220	\label{sec:experiments}
   221	
   222	\subsection{Protocol and Baselines}
   223	{\sloppy To eliminate pseudo-replication, our \textbf{primary evaluation} uses \textbf{non-overlapping stratified 5-fold CV} ($N{=}150$ unique out-of-fold tasks/model; exact Wilson 95\% CIs and paired McNemar with Holm--Bonferroni correction computed on unique tasks), supplemented by \textbf{Nadeau--Bengio corrected 10-split $t$-tests}~\cite{nadeau2003inference}, exact \textbf{piecewise-linear $\mathrm{ECM}$} along the \OSE{} curve ($K\in\{2,4,8,12\}$), and fair \textbf{cardinality-matched 3-point $\mathrm{HV}_3$} ($\{\text{Knee, Cov, Vote}\}$ from \emph{every} multi-point baseline). Baselines include \texttt{greedy\_default\_k1}, \OSE{}-$K4$ ($\tau{=}0.35$), \textbf{\OSE{}-Tuned} (train-selected $\tau\in\{.10,.20,.35,.50\}$), \textbf{\textsc{ReMDM}-$K4$}~\cite{wang2025remdm} (exact $4{\times}T$ NFE), \textbf{\textsc{EB-Sampler}-$K4$}~\cite{benhamu2025ebsampler} (${\le}4{\times}T$ NFE), \texttt{random\_bank\_k4}, \texttt{topk\_indiv\_k4}, \texttt{antithetic\_k4}, \texttt{greedy\_submod\_k4}, \texttt{dpp\_k4}, \texttt{so\_evoteam\_k4} ($0.5\widetilde{\mathrm{SoftPass}}{+}0.5\mathrm{SmoothVote}$), \texttt{scalarized\_sweep} ($5$ weights on $(f_1,f_2)$), matched-budget \texttt{random\_pareto}, \texttt{exact\_pf\_k4} ($\binom{24}{4}{=}10{,}626$), and ablations (\texttt{mo\_v1\_legacy}, \texttt{mo\_wo\_f3}, \texttt{mo\_memetic}, \texttt{mo\_unified\_cv}).\par}
   224	
   225	\begin{figure*}[t]
   226	    \centering
   227	    \includegraphics[width=0.98\textwidth]{figures/fig2_pareto_geometry.pdf}
   228	    \caption{Non-overlapping 5-fold out-of-fold $(\mathrm{Pass}@4, \mathrm{Vote}@4)$ trade-off on unquantized FP16 ($M{=}48$, $N{=}150$ unique/model) vs.\ the i.i.d.\ \OSE{} scaling curve ($K\in\{2,4,8,12\}$) and matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.}
   229	    \label{fig:pareto}
   230	\end{figure*}
   231	
   232	\subsection{In-Model FP16 Results: $M{=}24$, Non-Enumerable $M{=}48$, and $K{=}8$}
   233	Table~\ref{tab:main_m24} reports the primary FP16 5-fold CV results on $M{=}24$ ($K{=}4$), and Figure~\ref{fig:pareto} plots $M{=}48$ vs.\ modern dLLM baselines:
   234	\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]\sloppy
   235	    \item \textbf{Exact Pareto recovery ($8.2\times$--$8.9\times$ speedup):} On $M{=}24$, NSGA-II matches exhaustive \texttt{exact\_pf\_k4} ($10{,}626$ teams) on $5/5$ folds on both backbones using $1{,}300.9$ (LLaDA) and $1{,}189.0$ (Dream) unique evals. Memetic 1-swap adds zero gain at $M{=}24$ and negligible shift at $M{=}48$ ($\pm 0.004$).
   236	    \item \textbf{FP16 $M{=}24$ gains over dLLM baselines:} On LLaDA, \MO{} Knee ($0.720/0.600$, $\mathrm{HV}_3{=}0.472$) beats \OSE{}-$K4$ ($0.700/0.533$), \OSE{}-Tuned ($0.700/0.553$), \textsc{ReMDM}-$K4$ ($0.667/0.560$), \textsc{EB-Sampler}-$K4$ ($0.627/0.547$; Pass $19{:}5, p_{\mathrm{raw}}{=}0.0066$), and \texttt{topk\_indiv} (Vote $12{:}3, p_{\mathrm{raw}}{=}0.0352$); \MO{} Cov hits \textbf{highest overall} $0.737/0.620$ ($\mathrm{SHV}{=}0.457$). On Dream, \MO{} Knee ($0.653/0.513$, $\mathrm{HV}_3{=}0.354$) leads \OSE{}-$K4$ ($0.587/0.467$, $\mathrm{ECM}_{\mathrm{Vote}}{=}2.81\times$), \OSE{}-Tuned ($0.593/0.487$), \textsc{ReMDM}-$K4$ ($0.607/0.473$), and \textsc{EB-Sampler}-$K4$ ($0.580/0.500$) numerically, while tying statistically with $k$-DPP ($0.667/0.540$) and \textsc{GDiv} ($0.673/0.540$).
   237	    \item \textbf{Non-enumerable $M{=}48$ ($K{=}4$ & $K{=}8$) scaling:} Expanding $M{=}24{\to}48$ raises bank oracle sharply: LLaDA $0.847{\to}0.873$, Dream $0.813{\to}0.920$ ($+10.7\,\mathrm{pp}$). At $K{=}4$ ($\binom{48}{4}{=}194{,}580$ teams, $\sim 1{,}855$ evals, Figure~\ref{fig:convergence}), LLaDA \textsc{MO-Unified-CV} achieves the \textbf{highest $\mathrm{Vote}@4$ ($0.613$)} and $\mathrm{SHV}$ ($0.442$) across all methods (vs.\ \OSE{}-$K4$ $0.533$, \OSE{}-Tuned $0.553$, $k$-DPP $0.573$, \textsc{GDiv} $0.560$). On Dream $M{=}48$ with smaller $N_{\mathrm{tr}}{=}120$, larger $|\mathrm{PF}|{=}22.8$ exhibits finite-sample selection variance (\MO{} Knee $0.637/0.475$ vs.\ $k$-DPP $0.667/0.527$); when given full $N_{\mathrm{tr}}{=}150$ on the confirmatory split (Table~\ref{tab:conf_and_prec}), \MO{} immediately rebounds to \textbf{\#1 $\mathrm{Pass}@4$ ($0.720$)}. At $K{=}8$ ($\binom{48}{8}{\approx}3.77{\times}10^8$ teams, $\sim 2{,}525$ evals), \MO{} maintains strong coverage--consensus fronts (\texttt{LLaDA}: $0.780/0.602$, $\mathrm{HV}_3{=}0.507$ vs.\ \OSE{}-$K8$ $0.747/0.553$; \texttt{Dream}: $0.753/0.511$, $\mathrm{HV}_3{=}0.400$ vs.\ \OSE{}-$K8$ $0.693/0.480$, $k$-DPP $0.700/0.527$).
   238	\end{itemize}
   239	
   240	\begin{table*}[t]
   241	\centering
   242	\caption{Primary non-overlapping stratified 5-fold CV results on \textbf{unquantized FP16} ($M{=}24$, $K{=}4$, $N{=}150$ unique tasks/model). $\mathrm{HV}_3$ evaluates exactly $3$ train-selected points per multi-point method. \textsc{Exact-PF} recovers the same teams as \MO{} on $5/5$ folds at $8.2\times$--$8.9\times$ higher cost.}
   243	\label{tab:main_m24}
   244	\scriptsize
   245	\setlength{\tabcolsep}{3.6pt}
   246	\begin{tabular}{@{}l c c c c c c c | c c c c c c c@{}}
   247	\toprule
   248	& \multicolumn{7}{c|}{\textbf{LLaDA-8B FP16} ($\text{Oracle}{=}0.847$, $\text{ECM}_{\mathrm{P}}{=}1.39\times$, $\text{ECM}_{\mathrm{V}}{=}1.76\times$)} & \multicolumn{7}{c}{\textbf{Dream-7B FP16} ($\text{Oracle}{=}0.813$, $\text{ECM}_{\mathrm{P}}{=}1.44\times$, $\text{ECM}_{\mathrm{V}}{=}2.81\times$)} \\
   249	\textbf{Method} & \textbf{P@4} & \textbf{V@4} & \textbf{ZV@4} & \textbf{SHV} & \textbf{HV$_3$} & \textbf{HV$_{\mathrm{full}}$} & \textbf{$|$PF$|$} & \textbf{P@4} & \textbf{V@4} & \textbf{ZV@4} & \textbf{SHV} & \textbf{HV$_3$} & \textbf{HV$_{\mathrm{full}}$} & \textbf{$|$PF$|$} \\
   250	\midrule
   251	\texttt{greedy\_default\_k1} & .533 & .533 & .533 & .284 & .288 & .288 & 1.0 & .360 & .360 & .360 & .130 & .133 & .133 & 1.0 \\
   252	\texttt{ose\_k4} ($\tau{=}0.35$) & .700 & .533 & .527 & .373 & .381 & .381 & 1.0 & .587 & .467 & .407 & .274 & .279 & .279 & 1.0 \\
   253	\texttt{ose\_tuned\_k4} & .700 & .553 & .553 & .387 & .387 & .387 & 1.0 & .593 & .487 & .500 & .289 & .299 & .299 & 1.0 \\
   254	\texttt{remdm\_k4} & .667 & .560 & .560 & .373 & .376 & .376 & 1.0 & .607 & .473 & .480 & .287 & .293 & .293 & 1.0 \\
   255	\texttt{eb\_sampler\_k4} & .627 & .547 & .553 & .343 & .348 & .348 & 1.0 & .580 & .500 & .507 & .290 & .292 & .292 & 1.0 \\
   256	\texttt{random\_bank\_k4} & .673 & .573 & .567 & .386 & .392 & .392 & 1.0 & .653 & .453 & .467 & .296 & .303 & .303 & 1.0 \\
   257	\texttt{topk\_indiv\_k4} & .667 & .540 & .533 & .360 & .364 & .364 & 1.0 & .593 & .527 & .507 & .313 & .320 & .320 & 1.0 \\
   258	\texttt{antithetic\_k4} & .727 & .573 & .587 & .417 & .422 & .422 & 1.0 & .580 & .507 & .500 & .294 & .298 & .298 & 1.0 \\
   259	\texttt{greedy\_submod\_k4} & .727 & .580 & .587 & .422 & .425 & .425 & 1.0 & \textbf{.673} & \textbf{.540} & \textbf{.567} & \textbf{.364} & .367 & .367 & 1.0 \\
   260	\texttt{dpp\_k4} & .713 & .587 & .600 & .419 & .424 & .424 & 1.0 & .667 & \textbf{.540} & .527 & .360 & .363 & .363 & 1.0 \\
   261	\texttt{so\_evoteam\_k4} & .700 & .567 & .573 & .397 & .402 & .402 & 1.0 & .633 & .513 & .513 & .325 & .329 & .329 & 1.0 \\
   262	\texttt{scalarized\_sweep} & .700 & .587 & .587 & .411 & .449 & .449 & 4.6 & .647 & .520 & .527 & .336 & .365 & .382 & 4.2 \\
   263	\texttt{random\_pareto} & .687 & .560 & .553 & .385 & .446 & .447 & 4.8 & .647 & .513 & .520 & .332 & \textbf{.379} & .407 & 4.8 \\
   264	\midrule
   265	\texttt{mo\_v1\_legacy} & .693 & .593 & .600 & .411 & .428 & \textbf{.506} & 17.0 & .647 & .493 & .507 & .319 & .352 & \textbf{.427} & 15.6 \\
   266	\texttt{mo\_wo\_f3} & .700 & .587 & .587 & .411 & .449 & .449 & 7.0 & .647 & .527 & .533 & .341 & .369 & .399 & 7.8 \\
   267	\texttt{exact\_pf\_k4\_knee} & .720 & .600 & .587 & .432 & \textbf{.480} & .499 & 20.0 & .653 & .513 & .500 & .335 & .354 & .414 & 18.6 \\
   268	\texttt{mo\_evoteam\_knee} & .720 & .600 & .587 & .432 & .472 & .499 & 19.6 & .653 & .513 & .500 & .335 & .354 & .414 & 18.5 \\
   269	\texttt{mo\_evoteam\_cov} & \textbf{.737} & \textbf{.620} & \textbf{.613} & \textbf{.457} & .464 & .464 & 1.0 & .667 & .520 & .500 & .347 & .350 & .350 & 1.0 \\
   270	\texttt{mo\_unified\_cv} & .693 & .567 & .567 & .393 & .424 & .497 & 19.4 & .640 & .520 & .513 & .333 & .356 & .423 & 22.8 \\
   271	\bottomrule
   272	\end{tabular}
   273	\end{table*}
   274	
   275	\begin{figure*}[t]
   276	    \centering
   277	    \includegraphics[width=0.98\textwidth]{figures/fig3_convergence_scaling.pdf}
   278	    \caption{(a) Anytime train 2D hypervolume vs.\ unique candidate evaluations on non-enumerable $M{=}48$ (Split 0): NSGA-II converges strictly faster and higher than matched-budget \textsc{Random-Pareto} on both FP16 backbones. (b) Cardinality-matched fair 3-point test $\mathrm{HV}_3$ under non-overlapping 5-fold CV ($M{=}48$).}
   279	    \label{fig:convergence}
   280	\end{figure*}
   281	
   282	\subsection{Untouched Confirmatory Set, Transfer, and Precision Audit}
   283	Table~\ref{tab:conf_and_prec} and Figure~\ref{fig:transfer} report our three strictest external-validity checks:
   284	\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]
   285	    \item \textbf{Untouched confirmatory test set ($N{=}150$/model, $0\%$ overlap, $M{=}48$ FP16):} Dev-to-confirmatory policy rank correlation is extraordinarily high ($\rho{=}0.952$ LLaDA, $0.943$ Dream; $p{<}10^{-10}$). On \emph{both} backbones, \MO{} significantly outperforms \OSE{}-$K4$ on \emph{both} metrics (LLaDA: $+8.0\,\mathrm{pp}$ $\mathrm{Pass}@4$ $p{=}0.0357$, $+10.7\,\mathrm{pp}$ $\mathrm{Vote}@4$ $p{=}0.0090$; Dream: $+8.7\,\mathrm{pp}$ $p{=}0.0470$, $+8.7\,\mathrm{pp}$ $p{=}0.0192$), beats \texttt{topk\_indiv} and \texttt{antithetic} on $\mathrm{Pass}@4$ ($p{\le}0.0352$), and on Dream achieves the \textbf{highest $\mathrm{Pass}@4$ ($0.720$) overall}, beating \OSE{}-Tuned ($p{=}0.0192$). On LLaDA, \MO{} beats \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$ on both metrics numerically ($0.773/0.660$ vs.\ $0.727/0.647$, $0.753/0.647$, $0.767/0.640$), while statistically tied with $k$-DPP and \textsc{GDiv}.
   286	    \item \textbf{Zero-shot cross-model and LODO transfer ($M{=}48$ FP16):} Transfer succeeds in both directions: LLaDA$\to$Dream hits $0.660/0.507$ (beating \texttt{topk} $p{=}0.0127$, \texttt{antithetic} $p{=}0.0059$, \textsc{EB-Sampler} $p{=}0.0290$ on Pass and \OSE{}-Tuned $p{=}0.0385$ on Vote), and Dream$\to$LLaDA reaches \textbf{\#1 $\mathrm{Vote}@4$ ($0.600$)} (vs.\ $k$-DPP $0.540$, \textsc{GDiv} $0.547$, \OSE{}-$K4$ $0.533$). In leave-one-domain-out transfer, \MO{} dramatically beats $k$-DPP and \textsc{GDiv} on unseen \texttt{sudoku\_hard} on LLaDA ($0.860/0.800$ vs.\ $0.620/0.580$ and $0.320/0.320$), while trailing \OSE{}-$K4$ on unseen \texttt{countdown3} ($0.500/0.420$ vs.\ $0.680/0.500$).
   287	    \item \textbf{FP16 vs.\ 4-bit NF4 precision audit ($N{=}150$/model):} Table~\ref{tab:conf_and_prec}(b) confirms strong policy-ranking stability ($\rho{=}0.941$ LLaDA, $0.854$ Dream; exact task-policy agreement $85.7\%/78.3\%$). Unquantized FP16 boosts Dream accuracy ($+3.5\,\mathrm{pp}$ overall, $+9.3\,\mathrm{pp}$ on Sudoku) and reduces Dream Sudoku invalid rate ($45.3\%{\to}38.4\%$), while preserving the \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0} inversion ($0.800$ vs.\ $0.000$ in FP16; $0.780$ vs.\ $0.000$ in NF4).
   288	\end{itemize}
   289	
   290	\begin{table}[t]
   291	\centering
   292	\caption{(a) Untouched confirmatory FP16 test set ($M{=}48$, $N{=}150$ brand-new prompts/model; $^*$ exact McNemar $p{<}0.05$ vs.\ \MO{}). (b) FP16 vs.\ 4-bit NF4 precision audit ($M{=}24$, $N{=}150$ shared tasks/model).}
   293	\label{tab:conf_and_prec}
   294	\scriptsize
   295	\setlength{\tabcolsep}{2.7pt}
   296	\begin{tabular}{@{}l c c | c c@{}}
   297	\toprule
   298	\multicolumn{5}{c}{\textbf{(a) Untouched Confirmatory Set (Pass@4 / Vote@4)}} \\
   299	\textbf{Method} & \textbf{LLaDA P@4} & \textbf{LLaDA V@4} & \textbf{Dream P@4} & \textbf{Dream V@4} \\
   300	\midrule
   301	\texttt{ose\_k4} ($\tau{=}0.35$) & .693$^*$ & .553$^*$ & .633$^*$ & .460$^*$ \\
   302	\texttt{ose\_tuned\_k4} & .727 & .647 & .633$^*$ & .547 \\
   303	\texttt{remdm\_k4} & .753 & .647 & .673 & .547 \\
   304	\texttt{eb\_sampler\_k4} & .767 & .640 & .667 & \textbf{.580} \\
   305	\texttt{topk\_indiv} & .687$^*$ & .633 & .653$^*$ & \textbf{.580} \\
   306	\texttt{antithetic} & .713$^*$ & .613 & .613$^*$ & .487 \\
   307	\texttt{greedy\_submod} & \textbf{.773} & \textbf{.680} & .707 & .560 \\
   308	\texttt{dpp} & \textbf{.773} & \textbf{.680} & .713 & .540 \\
   309	\textbf{\MO{} (Knee)} & \textbf{.773} & .660 & \textbf{.720} & .547 \\
   310	\midrule
   311	\multicolumn{5}{c}{\textbf{(b) FP16 vs.\ 4-Bit NF4 Audit ($M{=}24$, $N{=}150$ Shared Tasks)}} \\
   312	\textbf{Model} & \textbf{NF4 / FP16} & \textbf{Inv.\ NF4/FP16} & \textbf{Spearman $\rho$} & \textbf{Exact Agree} \\
   313	\midrule
   314	LLaDA-8B & .406 / .418 & .050 / .061 & \textbf{.941} ($p{<}10^{-10}$) & .857 \\
   315	Dream-7B & .272 / .307 & .160 / .142 & \textbf{.854} ($p{<}10^{-10}$) & .783 \\
   316	\bottomrule
   317	\end{tabular}
   318	\end{table}
   319	
   320	\begin{figure*}[t]
   321	    \centering
   322	    \includegraphics[width=0.98\textwidth]{figures/fig4_transfer_confirmatory.pdf}
   323	    \caption{(a) Zero-shot cross-model transfer $\mathrm{Vote}@4$ ($M{=}48$ FP16, exact 95\% Wilson CIs, $N{=}150$ unique target tasks). (b) Untouched confirmatory test set ($N{=}150$ disjoint unseen prompts/model, $M{=}48$ FP16) including \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.}
   324	    \label{fig:transfer}
   325	\end{figure*}
   326	
   327	\paragraph{Amortized NFE Break-Even.}
   328	Stage-1 extraction costs $N_{\mathrm{tr}}{\times}M$ offline trajectories ($120{\times}24{=}2{,}880$ per $M{=}24$ split; $150{\times}48{=}7{,}200$ for $M{=}48$). At linear $\mathrm{ECM}_{\mathrm{Vote}}{=}2.81\times$ on Dream ($+7.24$ saved trajectories/query vs.\ \OSE{}), $M{=}24$ breaks even after ${\approx}398$ test queries---and has \emph{zero} target-model offline cost under zero-shot cross-model transfer.
   329	
   330	% ==========================================================================
   331	\section{Discussion and Limitations}
   332	\label{sec:limitations}
   333	
   334	We highlight five candid boundaries: (1) \textbf{Statistical parity vs.\ $k$-DPP / \textsc{GDiv}:} While \MO{} consistently dominates \OSE{}-$K4$, \texttt{topk\_indiv}, and \texttt{antithetic} and delivers competitive Pareto fronts matching \textsc{ReMDM}-$K4$ and \textsc{EB-Sampler}-$K4$, single-point in-model differences vs.\ $k$-DPP and \textsc{GDiv} are statistically indistinguishable at $N{=}150$. \MO{}'s distinctive value is unified multi-objective front recovery ($M{=}48, K{=}8$), exact Pareto equivalence at $8.2\times$--$8.9\times$ speedup, and strong zero-shot transfer (e.g., Dream$\to$LLaDA Vote $+6.0\,\mathrm{pp}$ vs.\ $k$-DPP; LLaDA LODO Sudoku $+24.0\,\mathrm{pp}$ vs.\ $k$-DPP). (2) \textbf{Finite-sample selection at $M{=}48$:} On Dream $M{=}48$, selecting from $|\mathrm{PF}|{\approx}23$ points at $N_{\mathrm{tr}}{=}120$ hurts test $\mathrm{Vote}@4$ ($0.475$), whereas $N_{\mathrm{tr}}{=}150$ on the confirmatory split lifts \MO{} to $0.720/0.547$; stronger archive pruning or regularization for large $M$ is promising future work. (3) \textbf{Domain scope:} \textsc{Countdown-3} still favors higher temperature under LODO; adding dynamic task-adaptive temperature selection would help. (4) \textbf{Precision:} All main results use unquantized FP16; \textsc{MaskCross} alone used 4-bit NF4. (5) \textbf{Backbone count:} We evaluate two distinct dLLM families (LLaDA, Dream); extending to block-diffusion (LLaDA2.0) and larger math/coding benchmarks remains open.
   335	
   336	\section{Conclusion}
   337	\label{sec:conclusion}
   338	
   339	We introduced \MO{}, a decoupled evolutionary machine learning framework evolving transferable teams of factorized unmasking order policies for frozen dLLMs. Across $45{,}600$ unquantized FP16 rollouts, a $300$-task FP16-vs-NF4 audit, and $115$ \textsc{MaskCross} wrong-parent pairs, we characterize order sensitivity, cross-architecture inversions, \OSE{} temperature inversion, and wrong-answer collisions. Grounded by normalized submodular $\widetilde{\mathrm{SoftPass}}@K$, tie-unbiased $\mathrm{SmoothVote}@K$, and a plurality-vote collision bound, \MO{} recovers exact Pareto fronts at $8.2\times$--$8.9\times$ fewer evaluations, scales to $3.77{\times}10^8$ teams at $K{=}8$, significantly beats \OSE{}-$K4$ on both metrics across both models on an untouched confirmatory test set ($p{\le}0.047$), matches strong modern dLLM baselines (\textsc{ReMDM}, \textsc{EB-Sampler}, \OSE{}-Tuned), and transfers zero-shot between LLaDA-8B and Dream-7B.
   340	
   341	\bibliographystyle{ACM-Reference-Format}
   342	\bibliography{references}
   343	
   344	\end{document}
     1	# MO-EvoTeam v3 (GECCO 2027) — Final Verified Experimental Summary
     2	
     3	## Bank `M24` — Non-Overlapping 5-Fold Unique CV (N=150, Zero Pseudo-Replication)
     4	### `llada` (`K=4`, `Oracle=0.847`, `ECM Pass=1.39`, `ECM Vote=1.76`, `Evals={'mo_evoteam': 1300.9, 'random_pareto': 1300.6, 'scalarized_sweep': 1871.4}`)
     5	| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
     6	|---|---:|---:|---:|---:|---:|---:|---:|---|
     7	| `antithetic_k4` | 0.7267 | 0.5733 | 0.5867 | 0.4166 | 0.4218 | 0.4218 | 1.0 | [0.493, 0.650] |
     8	| `dpp_k4` | 0.7133 | 0.5867 | 0.6000 | 0.4185 | 0.4236 | 0.4236 | 1.0 | [0.507, 0.662] |
     9	| `eb_sampler_k4` | 0.6267 | 0.5467 | 0.5533 | 0.3426 | 0.3478 | 0.3478 | 1.0 | [0.467, 0.624] |
    10	| `exact_pf_k4_cov` | 0.7400 | 0.6267 | 0.6200 | 0.4637 | 0.4718 | 0.4718 | 1.0 | [0.547, 0.700] |
    11	| `exact_pf_k4_knee` | 0.7200 | 0.6000 | 0.5867 | 0.4320 | 0.4802 | 0.4991 | 20.0 | [0.520, 0.675] |
    12	| `exact_pf_k4_vote` | 0.7267 | 0.5600 | 0.5600 | 0.4069 | 0.4111 | 0.4111 | 1.0 | [0.480, 0.637] |
    13	| `greedy_default_k1` | 0.5333 | 0.5333 | 0.5333 | 0.2844 | 0.2876 | 0.2876 | 1.0 | [0.454, 0.611] |
    14	| `greedy_submod_k4` | 0.7267 | 0.5800 | 0.5867 | 0.4215 | 0.4251 | 0.4251 | 1.0 | [0.500, 0.656] |
    15	| `mo_evoteam_k4_cov` | 0.7373 | 0.6200 | 0.6133 | 0.4571 | 0.4640 | 0.4640 | 1.0 | — |
    16	| `mo_evoteam_k4_knee` | 0.7200 | 0.6000 | 0.5867 | 0.4320 | 0.4720 | 0.4991 | 19.6 | [0.520, 0.675] |
    17	| `mo_evoteam_k4_vote` | 0.7227 | 0.5613 | 0.5613 | 0.4057 | 0.4104 | 0.4104 | 1.0 | [0.480, 0.637] |
    18	| `mo_memetic_k4_knee` | 0.7200 | 0.6000 | 0.5867 | 0.4320 | 0.4802 | 0.4991 | 20.0 | [0.520, 0.675] |
    19	| `mo_unified_cv_k4_knee` | 0.6933 | 0.5667 | 0.5667 | 0.3929 | 0.4240 | 0.4973 | 19.4 | [0.487, 0.643] |
    20	| `mo_v1_legacy_k4_knee` | 0.6933 | 0.5933 | 0.6000 | 0.4114 | 0.4282 | 0.5060 | 17.0 | [0.513, 0.669] |
    21	| `mo_wo_f3_k4_knee` | 0.7000 | 0.5867 | 0.5867 | 0.4107 | 0.4489 | 0.4489 | 7.0 | [0.507, 0.662] |
    22	| `ose_k4` | 0.7000 | 0.5333 | 0.5267 | 0.3733 | 0.3809 | 0.3809 | 1.0 | [0.454, 0.611] |
    23	| `ose_t10` | 0.6533 | 0.5667 | 0.5667 | 0.3702 | 0.3771 | 0.3771 | 1.0 | [0.487, 0.643] |
    24	| `ose_t20` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
    25	| `ose_t50` | 0.6200 | 0.4600 | 0.4667 | 0.2852 | 0.2900 | 0.2900 | 1.0 | [0.382, 0.540] |
    26	| `ose_tuned_k4` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
    27	| `random_bank_k4` | 0.6733 | 0.5733 | 0.5667 | 0.3860 | 0.3918 | 0.3918 | 1.0 | [0.493, 0.650] |
    28	| `random_pareto_k4_knee` | 0.6867 | 0.5600 | 0.5533 | 0.3845 | 0.4462 | 0.4469 | 4.8 | [0.480, 0.637] |
    29	| `remdm_k4` | 0.6667 | 0.5600 | 0.5600 | 0.3733 | 0.3758 | 0.3758 | 1.0 | [0.480, 0.637] |
    30	| `scalarized_sweep_k4_knee` | 0.7000 | 0.5867 | 0.5867 | 0.4107 | 0.4489 | 0.4489 | 4.6 | [0.507, 0.662] |
    31	| `so_evoteam_k4` | 0.7000 | 0.5667 | 0.5733 | 0.3967 | 0.4024 | 0.4024 | 1.0 | [0.487, 0.643] |
    32	| `topk_indiv_k4` | 0.6667 | 0.5400 | 0.5333 | 0.3600 | 0.3636 | 0.3636 | 1.0 | [0.460, 0.618] |
    33	
    34	**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.6038`, `sw: HV3 p=0.4145`, `dpp: HV3 p=0.9925`, `gdiv: HV3 p=0.9006`, `ose: HV3 p=0.1636`
    35	
    36	### `dream` (`K=4`, `Oracle=0.813`, `ECM Pass=1.44`, `ECM Vote=2.81`, `Evals={'mo_evoteam': 1189.0, 'random_pareto': 1188.6, 'scalarized_sweep': 1765.8}`)
    37	| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
    38	|---|---:|---:|---:|---:|---:|---:|---:|---|
    39	| `antithetic_k4` | 0.5800 | 0.5067 | 0.5000 | 0.2939 | 0.2980 | 0.2980 | 1.0 | [0.427, 0.586] |
    40	| `dpp_k4` | 0.6667 | 0.5400 | 0.5267 | 0.3600 | 0.3629 | 0.3629 | 1.0 | [0.460, 0.618] |
    41	| `eb_sampler_k4` | 0.5800 | 0.5000 | 0.5067 | 0.2900 | 0.2920 | 0.2920 | 1.0 | [0.421, 0.579] |
    42	| `exact_pf_k4_cov` | 0.6667 | 0.5200 | 0.5000 | 0.3467 | 0.3500 | 0.3500 | 1.0 | [0.441, 0.598] |
    43	| `exact_pf_k4_knee` | 0.6533 | 0.5133 | 0.5000 | 0.3354 | 0.3542 | 0.4138 | 18.6 | [0.434, 0.592] |
    44	| `exact_pf_k4_vote` | 0.6467 | 0.5200 | 0.5200 | 0.3363 | 0.3402 | 0.3402 | 1.0 | [0.441, 0.598] |
    45	| `greedy_default_k1` | 0.3600 | 0.3600 | 0.3600 | 0.1296 | 0.1329 | 0.1329 | 1.0 | [0.288, 0.439] |
    46	| `greedy_submod_k4` | 0.6733 | 0.5400 | 0.5667 | 0.3636 | 0.3673 | 0.3673 | 1.0 | [0.460, 0.618] |
    47	| `mo_evoteam_k4_cov` | 0.6667 | 0.5200 | 0.5000 | 0.3467 | 0.3500 | 0.3500 | 1.0 | — |
    48	| `mo_evoteam_k4_knee` | 0.6533 | 0.5133 | 0.5000 | 0.3354 | 0.3542 | 0.4138 | 18.5 | [0.434, 0.592] |
    49	| `mo_evoteam_k4_vote` | 0.6453 | 0.5200 | 0.5227 | 0.3356 | 0.3394 | 0.3394 | 1.0 | [0.441, 0.598] |
    50	| `mo_memetic_k4_knee` | 0.6533 | 0.5133 | 0.5000 | 0.3354 | 0.3542 | 0.4138 | 18.6 | [0.434, 0.592] |
    51	| `mo_unified_cv_k4_knee` | 0.6400 | 0.5200 | 0.5133 | 0.3328 | 0.3562 | 0.4227 | 22.8 | [0.441, 0.598] |
    52	| `mo_v1_legacy_k4_knee` | 0.6467 | 0.4933 | 0.5067 | 0.3190 | 0.3520 | 0.4269 | 15.6 | [0.414, 0.573] |
    53	| `mo_wo_f3_k4_knee` | 0.6467 | 0.5267 | 0.5333 | 0.3406 | 0.3693 | 0.3989 | 7.8 | [0.447, 0.605] |
    54	| `ose_k4` | 0.5867 | 0.4667 | 0.4067 | 0.2738 | 0.2791 | 0.2791 | 1.0 | [0.389, 0.546] |
    55	| `ose_t10` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
    56	| `ose_t20` | 0.5600 | 0.4133 | 0.4000 | 0.2315 | 0.2333 | 0.2333 | 1.0 | [0.338, 0.493] |
    57	| `ose_t50` | 0.4800 | 0.3400 | 0.3400 | 0.1632 | 0.1636 | 0.1636 | 1.0 | [0.269, 0.419] |
    58	| `ose_tuned_k4` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
    59	| `random_bank_k4` | 0.6533 | 0.4533 | 0.4667 | 0.2962 | 0.3029 | 0.3029 | 1.0 | [0.376, 0.533] |
    60	| `random_pareto_k4_knee` | 0.6467 | 0.5133 | 0.5200 | 0.3320 | 0.3791 | 0.4071 | 4.8 | [0.434, 0.592] |
    61	| `remdm_k4` | 0.6067 | 0.4733 | 0.4800 | 0.2872 | 0.2929 | 0.2929 | 1.0 | [0.395, 0.553] |
    62	| `scalarized_sweep_k4_knee` | 0.6467 | 0.5200 | 0.5267 | 0.3363 | 0.3653 | 0.3824 | 4.2 | [0.441, 0.598] |
    63	| `so_evoteam_k4` | 0.6333 | 0.5133 | 0.5133 | 0.3251 | 0.3293 | 0.3293 | 1.0 | [0.434, 0.592] |
    64	| `topk_indiv_k4` | 0.5933 | 0.5267 | 0.5067 | 0.3125 | 0.3202 | 0.3202 | 1.0 | [0.447, 0.605] |
    65	
    66	**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.6642`, `sw: HV3 p=0.5651`, `dpp: HV3 p=0.6889`, `gdiv: HV3 p=0.7248`, `ose: HV3 p=0.4292`
    67	
    68	## Bank `M48` — Non-Overlapping 5-Fold Unique CV (N=150, Zero Pseudo-Replication)
    69	### `llada` (`K=4`, `Oracle=0.873`, `ECM Pass=1.47`, `ECM Vote=2.65`, `Evals={'mo_evoteam': 1856.9, 'random_pareto': 1856.4, 'scalarized_sweep': 2795.8}`)
    70	| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
    71	|---|---:|---:|---:|---:|---:|---:|---:|---|
    72	| `antithetic_k4` | 0.7000 | 0.5600 | 0.5600 | 0.3920 | 0.3956 | 0.3956 | 1.0 | [0.480, 0.637] |
    73	| `dpp_k4` | 0.7667 | 0.5733 | 0.5800 | 0.4396 | 0.4433 | 0.4433 | 1.0 | [0.493, 0.650] |
    74	| `eb_sampler_k4` | 0.6267 | 0.5467 | 0.5533 | 0.3426 | 0.3478 | 0.3478 | 1.0 | [0.467, 0.624] |
    75	| `greedy_default_k1` | 0.5333 | 0.5333 | 0.5333 | 0.2844 | 0.2876 | 0.2876 | 1.0 | [0.454, 0.611] |
    76	| `greedy_submod_k4` | 0.7200 | 0.5600 | 0.5267 | 0.4032 | 0.4051 | 0.4051 | 1.0 | [0.480, 0.637] |
    77	| `mo_evoteam_k4_cov` | 0.7400 | 0.5840 | 0.5973 | 0.4322 | 0.4363 | 0.4363 | 1.0 | — |
    78	| `mo_evoteam_k4_knee` | 0.7267 | 0.5907 | 0.5907 | 0.4292 | 0.4432 | 0.5124 | 18.5 | [0.507, 0.662] |
    79	| `mo_evoteam_k4_vote` | 0.7200 | 0.5893 | 0.5960 | 0.4243 | 0.4286 | 0.4286 | 1.0 | [0.500, 0.656] |
    80	| `mo_memetic_k4_knee` | 0.7267 | 0.5867 | 0.5867 | 0.4263 | 0.4373 | 0.5133 | 19.2 | [0.507, 0.662] |
    81	| `mo_unified_cv_k4_knee` | 0.7200 | 0.6133 | 0.6267 | 0.4416 | 0.4616 | 0.5113 | 16.2 | [0.533, 0.688] |
    82	| `mo_v1_legacy_k4_knee` | 0.7200 | 0.5867 | 0.6000 | 0.4224 | 0.4562 | 0.4907 | 14.0 | [0.507, 0.662] |
    83	| `mo_wo_f3_k4_knee` | 0.7000 | 0.5867 | 0.5800 | 0.4107 | 0.4504 | 0.4769 | 8.4 | [0.507, 0.662] |
    84	| `ose_k4` | 0.7000 | 0.5333 | 0.5267 | 0.3733 | 0.3809 | 0.3809 | 1.0 | [0.454, 0.611] |
    85	| `ose_t10` | 0.6533 | 0.5667 | 0.5667 | 0.3702 | 0.3771 | 0.3771 | 1.0 | [0.487, 0.643] |
    86	| `ose_t20` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
    87	| `ose_t50` | 0.6200 | 0.4600 | 0.4667 | 0.2852 | 0.2900 | 0.2900 | 1.0 | [0.382, 0.540] |
    88	| `ose_tuned_k4` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
    89	| `random_bank_k4` | 0.6533 | 0.5467 | 0.5400 | 0.3572 | 0.3767 | 0.3767 | 1.0 | [0.467, 0.624] |
    90	| `random_pareto_k4_knee` | 0.6933 | 0.5933 | 0.5867 | 0.4114 | 0.4856 | 0.5020 | 4.6 | [0.513, 0.669] |
    91	| `remdm_k4` | 0.6667 | 0.5600 | 0.5600 | 0.3733 | 0.3758 | 0.3758 | 1.0 | [0.480, 0.637] |
    92	| `scalarized_sweep_k4_knee` | 0.7000 | 0.5667 | 0.5667 | 0.3967 | 0.4458 | 0.4676 | 5.8 | [0.487, 0.643] |
    93	| `so_evoteam_k4` | 0.7000 | 0.5667 | 0.5800 | 0.3967 | 0.4009 | 0.4009 | 1.0 | [0.487, 0.643] |
    94	| `topk_indiv_k4` | 0.6667 | 0.5400 | 0.5333 | 0.3600 | 0.3636 | 0.3636 | 1.0 | [0.460, 0.618] |
    95	
    96	**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.5135`, `sw: HV3 p=0.8280`, `dpp: HV3 p=0.5623`, `gdiv: HV3 p=0.3079`, `ose: HV3 p=0.0972`
    97	
    98	### `dream` (`K=4`, `Oracle=0.920`, `ECM Pass=1.29`, `ECM Vote=1.54`, `Evals={'mo_evoteam': 1854.6, 'random_pareto': 1854.2, 'scalarized_sweep': 2784.2}`)
    99	| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
   100	|---|---:|---:|---:|---:|---:|---:|---:|---|
   101	| `antithetic_k4` | 0.5600 | 0.4733 | 0.4733 | 0.2651 | 0.2680 | 0.2680 | 1.0 | [0.395, 0.553] |
   102	| `dpp_k4` | 0.6667 | 0.5267 | 0.5133 | 0.3511 | 0.3553 | 0.3553 | 1.0 | [0.447, 0.605] |
   103	| `eb_sampler_k4` | 0.5800 | 0.5000 | 0.5067 | 0.2900 | 0.2920 | 0.2920 | 1.0 | [0.421, 0.579] |
   104	| `greedy_default_k1` | 0.3600 | 0.3600 | 0.3600 | 0.1296 | 0.1329 | 0.1329 | 1.0 | [0.288, 0.439] |
   105	| `greedy_submod_k4` | 0.6800 | 0.4933 | 0.4867 | 0.3355 | 0.3371 | 0.3371 | 1.0 | [0.414, 0.573] |
   106	| `mo_evoteam_k4_cov` | 0.6347 | 0.4707 | 0.4693 | 0.2987 | 0.3011 | 0.3011 | 1.0 | — |
   107	| `mo_evoteam_k4_knee` | 0.6373 | 0.4747 | 0.4760 | 0.3025 | 0.3162 | 0.4111 | 22.8 | [0.395, 0.553] |
   108	| `mo_evoteam_k4_vote` | 0.6280 | 0.4773 | 0.4840 | 0.2998 | 0.3016 | 0.3016 | 1.0 | [0.402, 0.559] |
   109	| `mo_memetic_k4_knee` | 0.6333 | 0.4733 | 0.4733 | 0.2998 | 0.3180 | 0.4138 | 24.2 | [0.395, 0.553] |
   110	| `mo_unified_cv_k4_knee` | 0.6400 | 0.4667 | 0.4667 | 0.2987 | 0.3211 | 0.3962 | 22.8 | [0.389, 0.546] |
   111	| `mo_v1_legacy_k4_knee` | 0.6133 | 0.5000 | 0.5067 | 0.3067 | 0.3769 | 0.4100 | 17.8 | [0.421, 0.579] |
   112	| `mo_wo_f3_k4_knee` | 0.6200 | 0.4667 | 0.4600 | 0.2893 | 0.3233 | 0.3587 | 9.2 | [0.389, 0.546] |
   113	| `ose_k4` | 0.5867 | 0.4667 | 0.4067 | 0.2738 | 0.2791 | 0.2791 | 1.0 | [0.389, 0.546] |
   114	| `ose_t10` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
   115	| `ose_t20` | 0.5600 | 0.4133 | 0.4000 | 0.2315 | 0.2333 | 0.2333 | 1.0 | [0.338, 0.493] |
   116	| `ose_t50` | 0.4800 | 0.3400 | 0.3400 | 0.1632 | 0.1636 | 0.1636 | 1.0 | [0.269, 0.419] |
   117	| `ose_tuned_k4` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
   118	| `random_bank_k4` | 0.5000 | 0.3933 | 0.3733 | 0.1967 | 0.2100 | 0.2100 | 1.0 | [0.319, 0.473] |
   119	| `random_pareto_k4_knee` | 0.6600 | 0.5067 | 0.5267 | 0.3344 | 0.3476 | 0.3836 | 5.2 | [0.427, 0.586] |
   120	| `remdm_k4` | 0.6067 | 0.4733 | 0.4800 | 0.2872 | 0.2929 | 0.2929 | 1.0 | [0.395, 0.553] |
   121	| `scalarized_sweep_k4_knee` | 0.6200 | 0.4733 | 0.4867 | 0.2935 | 0.3424 | 0.3440 | 5.0 | [0.395, 0.553] |
   122	| `so_evoteam_k4` | 0.6133 | 0.4667 | 0.4600 | 0.2862 | 0.2876 | 0.2876 | 1.0 | [0.389, 0.546] |
   123	| `topk_indiv_k4` | 0.5933 | 0.5400 | 0.5333 | 0.3204 | 0.3262 | 0.3262 | 1.0 | [0.460, 0.618] |
   124	
   125	**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.6776`, `sw: HV3 p=0.6789`, `dpp: HV3 p=0.7451`, `gdiv: HV3 p=0.5449`, `ose: HV3 p=0.4393`
   126	
   127	## Untouched Confirmatory Held-Out Test Set (0% Prompt Overlap with Dev!)
   128	### `llada` (`N_conf = 150`, `inner-CV alpha_w = 0.0`)
   129	| Method | `Pass@4` | `Vote@4` | McNemar `p` vs `MO-Knee` (P / V) |
   130	|---|---:|---:|---:|
   131	| `mo_evoteam_knee` | 0.7733 | 0.6600 | — |
   132	| `mo_unified_cv` | 0.7733 | 0.6600 | 1.0000 / 1.0000 |
   133	| `dpp` | 0.7733 | 0.6800 | 1.0000 / 0.5078 |
   134	| `greedy_submod` | 0.7733 | 0.6800 | 1.0000 / 0.5078 |
   135	| `topk_indiv` | 0.6867 | 0.6333 | 0.0002 / 0.3438 |
   136	| `antithetic` | 0.7133 | 0.6133 | 0.0352 / 0.1185 |
   137	| `ose_k4` | 0.6933 | 0.5533 | 0.0357 / 0.0090 |
   138	| `ose_tuned_k4` | 0.7267 | 0.6467 | 0.1435 / 0.8388 |
   139	| `remdm_k4` | 0.7533 | 0.6467 | 0.6636 / 0.8318 |
   140	| `eb_sampler_k4` | 0.7667 | 0.6400 | 1.0000 / 0.6776 |
   141	
   142	### `dream` (`N_conf = 150`, `inner-CV alpha_w = 0.35`)
   143	| Method | `Pass@4` | `Vote@4` | McNemar `p` vs `MO-Knee` (P / V) |
   144	|---|---:|---:|---:|
   145	| `mo_evoteam_knee` | 0.7200 | 0.5467 | — |
   146	| `mo_unified_cv` | 0.7200 | 0.5467 | 1.0000 / 1.0000 |
   147	| `dpp` | 0.7133 | 0.5400 | 1.0000 / 1.0000 |
   148	| `greedy_submod` | 0.7067 | 0.5600 | 0.8318 / 0.8238 |
   149	| `topk_indiv` | 0.6533 | 0.5800 | 0.0213 / 0.3323 |
   150	| `antithetic` | 0.6133 | 0.4867 | 0.0052 / 0.0636 |
   151	| `ose_k4` | 0.6333 | 0.4600 | 0.0470 / 0.0192 |
   152	| `ose_tuned_k4` | 0.6333 | 0.5467 | 0.0192 / 1.0000 |
   153	| `remdm_k4` | 0.6733 | 0.5467 | 0.2100 / 1.0000 |
   154	| `eb_sampler_k4` | 0.6667 | 0.5800 | 0.1516 / 0.3833 |
   155	
   156	## Precision-Robustness Audit (`4-bit NF4` vs Unquantized High-Precision)
   157	- **`llada` (`N=150`):** NF4 mean `0.4058` vs FP16 `0.4175` | inv `0.05` vs `0.0608` | Spearman `ρ=0.9405` (`p=0.0`) | exact_agree `0.8567` | `center_out·margin·t0`: `0.52` vs `0.5467`
   158	  - `sudoku_hard` (`N=50`): NF4 `0.4992` vs FP16 `0.5275` | inv `0.1425` vs `0.1767` | `ρ=0.9268` | `center_out·margin·t0`: `0.78` vs `0.8`
   159	  - `countdown3` (`N=50`): NF4 `0.305` vs FP16 `0.295` | inv `0.0067` vs `0.005` | `ρ=0.4774` | `center_out·margin·t0`: `0.34` vs `0.32`
   160	  - `gsm8k` (`N=50`): NF4 `0.4133` vs FP16 `0.43` | inv `0.0008` vs `0.0008` | `ρ=0.812` | `center_out·margin·t0`: `0.44` vs `0.52`
   161	- **`dream` (`N=150`):** NF4 mean `0.2717` vs FP16 `0.3069` | inv `0.1603` vs `0.1422` | Spearman `ρ=0.8541` (`p=0.0`) | exact_agree `0.7825` | `center_out·margin·t0`: `0.1667` vs `0.14`
   162	  - `sudoku_hard` (`N=50`): NF4 `0.3325` vs FP16 `0.425` | inv `0.4525` vs `0.3842` | `ρ=0.8635` | `center_out·margin·t0`: `0.0` vs `0.0`
   163	  - `countdown3` (`N=50`): NF4 `0.2067` vs FP16 `0.145` | inv `0.0183` vs `0.0358` | `ρ=0.2831` | `center_out·margin·t0`: `0.18` vs `0.14`
   164	  - `gsm8k` (`N=50`): NF4 `0.2758` vs FP16 `0.3508` | inv `0.01` vs `0.0067` | `ρ=0.5716` | `center_out·margin·t0`: `0.32` vs `0.28`

exec
/bin/bash -lc 'cat -n sections/related_work.tex; cat -n references.bib' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
     1	\section{Related Work}
     2	\label{sec:related_work}
     3	
     4	Our work sits at the intersection of masked diffusion language models (dLLMs), test-time compute scaling via structured diversity, and evolutionary multi-objective ensemble selection. Below we position \textsc{MO-EvoTeam} against each research thread and summarize the closest methods in Table~\ref{tab:related_work}.
     5	
     6	\subsection{Masked Diffusion Language Models and Unmasking Control}
     7	Discrete diffusion formulations established iterative denoising over categorical token spaces via absorbing-state Markov transitions \cite{austin2021d3pm}, score-entropy ratio estimation for continuous-time discrete distributions \cite{lou2024sedd}, and simplified Rao--Blackwellized masked diffusion objectives that match autoregressive (AR) perplexity scaling \cite{sahoo2024mdlm,shi2024md4}. Building on these foundations, open-weight dLLMs now rival comparable AR models on reasoning, coding, and instruction following: LLaDA \cite{nie2025llada} trained an 8B masked diffusion model from scratch without causal masking, LLaDA~1.5 \cite{zhu2026llada15} introduced variance-reduced preference optimization to curb ELBO estimator noise during alignment, LLaDA2.0 \cite{bie2025llada2} converted and scaled block-diffusion architectures up to 100B parameters, and Dream~7B \cite{ye2025dream} leveraged AR initialization with context-adaptive noise rescheduling for arbitrary-order generation.
     8	
     9	Because dLLMs reveal tokens iteratively across bidirectional contexts rather than left-to-right, the \emph{unmasking order} and \emph{remasking rule} directly govern both reasoning correctness and inference throughput. A broad line of training-free decoders optimizes single trajectories: Fast-dLLM \cite{wu2026fastdllm} introduces block-wise approximate KV caching with confidence-threshold parallel decoding; EB-Sampler \cite{benhamu2025ebsampler} bounds joint dependence error via an entropy-bounded unmasking rule; and Fast-dLLM++ \cite{kasa2026fastdllmpp} selects parallel commit sets from sorted Fr\'echet confidence profiles. Complementary schedule-design methods alter \emph{which} tokens are committed or revised: Path Planning (P2) \cite{peng2025p2} decomposes sampling into planning and denoising stages, LogicDiff \cite{aman2026logicdiff} orders unmasking by inferred logical role (premise, connective, conclusion) to avoid deferring reasoning glue tokens, ReMDM \cite{wang2025remdm} derives a principled backward remasking sampler enabling iterative error revision, and Frequency-Aware Remasking \cite{zuo2026freqremask} scales compute by reallocating revision frequency across positions. Beyond hand-crafted rules, reinforcement learning (RL) methods formulate single-trajectory decoding as a Markov decision process: Jazbec et al.\ \cite{jazbec2026unmaskpolicy} train a lightweight confidence-based unmasking policy, while ReMaRL \cite{shibaev2026remarl} learns to jointly unmask, retain, and remask tokens in frozen dLLMs via group-relative policy optimization.
    10	
    11	Crucially, every method above searches for a \emph{single} optimal decoding rule or controller tuned to a single checkpoint. In contrast, our empirical study demonstrates that individual unmasking policies exhibit extreme task- and architecture-specific sensitivity—with weak cross-domain rank stability within each backbone and dramatic individual policy inversions between LLaDA-8B and Dream-7B on constraint puzzles---so no single policy suffices across problems or backbones. This directly motivates evolving \emph{complementary multi-trajectory teams}.
    12	
    13	\subsection{Test-Time Scaling, Order Diversity, and Correlated Sampling}
    14	Inference-time scaling improves reasoning accuracy without modifying backbone weights. For AR models, self-consistency \cite{wang2023selfconsistency} aggregates independent temperature-sampled chains by majority vote, repeated-sampling studies quantify $\mathrm{pass}@k$ coverage gains across orders of magnitude of compute \cite{brown2024monkeys}, and Snell et al.\ \cite{snell2025testtime} characterize compute-optimal allocation between sampling and revision. Recognizing that i.i.d.\ sampling wastes budget on duplicate trajectories, QuasiMoTTo \cite{li2026quasimotto} couples AR rollouts via Quasi-Monte Carlo (QMC) sequences mapped through inverse-CDF arithmetic coding, preserving individual sample marginals while cutting rollout counts by 25--47\% at matched $\mathrm{pass}@k$.
    15	
    16	In dLLMs, naïve token-temperature scaling collapses generation length and accuracy, prompting four distinct 2026--2027 test-time scaling strategies. Order-Space Exploration (OSE) \cite{hashemzadeh2027ose} introduces a one-parameter Plackett--Luce perturbation over position rankings to diversify the unmasking schedule without corrupting token marginals; however, its draws remain \emph{independent and identically distributed} around a single default scoring heuristic. UnMaskFork \cite{misaki2026unmaskfork} treats deterministic partial unmasking as a Monte Carlo tree search over action branches (optionally switching across multiple dLLM checkpoints), incurring dynamic tree-management overhead at runtime. Reward-Guided Stitching \cite{miles2026stitching} generates pools of noisy diffusion rollouts and invokes an external process reward model (PRM) to score and stitch intermediate reasoning steps. Evolutionary Decoding \cite{sun2026evodecoding} counters local confidence traps inside LLaDA2.0 via step-wise selection and block-wise logit mutation within a \emph{single} decoding chain. None of these approaches construct a \emph{correlated, training-free team} of factorized unmasking policies that jointly optimizes $\mathrm{pass}@k$ coverage and verifier-free majority-vote accuracy, nor do they evaluate zero-shot policy-team transfer across heterogeneous dLLM architectures. \textsc{MO-EvoTeam} fills this unoccupied niche by bringing QMC-inspired marginal-preserving complementarity to dLLM order space via offline evolutionary multi-objective search.
    17	
    18	\subsection{Evolutionary Multi-Objective Ensemble Selection and LLM Evolution}
    19	Selecting compact, mutually complementary subsets is a foundational problem in evolutionary computation. Multi-objective algorithms such as NSGA-II \cite{deb2002nsgaii} and quality-diversity archives such as MAP-Elites \cite{mouret2015mapelites} maintain diverse Pareto or behaviorally partitioned solution sets. In ensemble learning, classic methods explicitly trade individual accuracy against negative error correlation \cite{liu1999ncl}, multi-objective ensemble diversity \cite{chandra2006divace}, and Pareto ensemble pruning \cite{qian2015pareto}. Outside evolutionary search, greedy submodular maximization \cite{nemhauser1978submodular} and determinantal point processes (DPPs) \cite{kulesza2012dpp} provide strong diversity-driven subset baselines that we include directly in our comparative evaluation.
    20	
    21	In parallel, evolutionary computation paired with LLMs predominantly evolves \emph{text artifacts}—code diffs in Evolution through Large Models \cite{lehman2023elm}, natural-language instructions in EvoPrompt \cite{guo2024evoprompt}, self-referential mutation prompts in Promptbreeder \cite{fernando2024promptbreeder}, and executable programs in FunSearch \cite{romera2024funsearch}. A natural dLLM analogue is token-level two-parent crossover via partial remasking; however, our controlled ablation on frozen LLaDA-8B and Dream-7B shows that token-space recombination fails to outperform matched-NFE single-parent remasking mutation and independent order sampling. \textsc{MO-EvoTeam} therefore shifts the evolutionary genotype from tokens or prompts to compact, architecture-agnostic \emph{teams of unmasking policies} ($\text{scoring rule} \times \text{positional prior} \times \text{order noise}$). Caching the policy bank once on GPU decouples expensive model inference from search, enabling fast CPU-side multi-objective evolution and zero-shot cross-architecture deployment with exact parallel execution at test time.
    22	
    23	\begin{table*}[t]
    24	\centering
    25	\caption{Positioning of \textsc{MO-EvoTeam} relative to the closest dLLM decoding, test-time scaling, and correlated sampling methods.}
    26	\label{tab:related_work}
    27	\small
    28	\setlength{\tabcolsep}{4.5pt}
    29	\begin{tabular}{@{}l l l c c c c@{}}
    30	\toprule
    31	\textbf{Method} & \textbf{Model} & \textbf{Primary Search / Control Space} & \textbf{\shortstack{Correlated\\Team ($K$)}} & \textbf{\shortstack{No Ext.\\PRM/RL}} & \textbf{\shortstack{Joint Pass@$K$\\\& Maj@$K$}} & \textbf{\shortstack{Cross-Arch.\\Transfer}} \\
    32	\midrule
    33	ReMDM \cite{wang2025remdm} & dLLM & Remasking schedule (single traj.) & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
    34	EB-Sampler \cite{benhamu2025ebsampler} & dLLM & Entropy-bounded parallel commit & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
    35	Fast-dLLM \cite{wu2026fastdllm} & dLLM & KV cache + threshold commit & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
    36	Fast-dLLM++ \cite{kasa2026fastdllmpp} & dLLM & Fr\'echet confidence profile & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
    37	Learning Unmask. Pol. \cite{jazbec2026unmaskpolicy} & dLLM & RL single-trajectory policy & $\times$ & $\times$ (RL) & $\times$ & $\times$ \\
    38	ReMaRL \cite{shibaev2026remarl} & dLLM & RL unmask/remask controller & $\times$ & $\times$ (RL) & $\times$ & $\times$ \\
    39	Freq.-Aware Remask \cite{zuo2026freqremask} & dLLM & Frequency-aware remasking & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
    40	QuasiMoTTo \cite{li2026quasimotto} & AR LLM & QMC token-CDF coupling & $\checkmark$ & $\checkmark$ & $\circ$ (Pass@$K$) & $\times$ \\
    41	UnMaskFork \cite{misaki2026unmaskfork} & dLLM & MCTS deterministic branching & $\circ$ (tree) & $\checkmark$ & $\times$ & $\circ$ (multi-model) \\
    42	Reward-Guided Stitch \cite{miles2026stitching} & dLLM & Step-level PRM stitching & $\circ$ (pool) & $\times$ (PRM) & $\times$ & $\times$ \\
    43	Evol. Decoding \cite{sun2026evodecoding} & dLLM & Block-wise logit mutation & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
    44	OSE \cite{hashemzadeh2027ose} & dLLM & i.i.d.\ Plackett--Luce order & $\times$ (i.i.d.) & $\checkmark$ & $\circ$ (vote) & $\times$ \\
    45	\midrule
    46	\textbf{\textsc{MO-EvoTeam} (Ours)} & \textbf{dLLM} & \textbf{Factorized order-policy teams} & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ \\
    47	\bottomrule
    48	\end{tabular}
    49	
    50	\vspace{2pt}
    51	{\footnotesize Symbols: $\checkmark$ = fully supported; $\circ$ = partially supported or single-objective focus; $\times$ = not addressed.}
    52	\end{table*}
     1	% Verified bibliography for MO-EvoTeam-dLLM (GECCO 2027)
     2	% Audited against live arXiv API, OpenAlex, and Crossref on 2026-12-28.
     3	% 36 verified entries: 25 peer-reviewed (69.4%), 11 arXiv preprints (30.6%).
     4	
     5	% =====================================================================
     6	% Pillar 1: Masked Diffusion Language Models
     7	% =====================================================================
     8	
     9	@inproceedings{austin2021d3pm,
    10	  title     = {Structured Denoising Diffusion Models in Discrete State-Spaces},
    11	  author    = {Austin, Jacob and Johnson, Daniel D. and Ho, Jonathan and Tarlow, Daniel and van den Berg, Rianne},
    12	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    13	  year      = {2021},
    14	  eprint    = {2107.03006},
    15	  archivePrefix = {arXiv},
    16	  url       = {https://proceedings.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html}
    17	}
    18	
    19	@inproceedings{lou2024sedd,
    20	  title     = {Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution},
    21	  author    = {Lou, Aaron and Meng, Chenlin and Ermon, Stefano},
    22	  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
    23	  series    = {PMLR},
    24	  volume    = {235},
    25	  year      = {2024},
    26	  eprint    = {2310.16834},
    27	  archivePrefix = {arXiv},
    28	  note      = {Oral presentation},
    29	  url       = {https://proceedings.mlr.press/v235/lou24a.html}
    30	}
    31	
    32	@inproceedings{sahoo2024mdlm,
    33	  title     = {Simple and Effective Masked Diffusion Language Models},
    34	  author    = {Sahoo, Subham Sekhar and Arriola, Marianne and Schiff, Yair and Gokaslan, Aaron and Marroquin, Edgar and Chiu, Justin T. and Rush, Alexander and Kuleshov, Volodymyr},
    35	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    36	  year      = {2024},
    37	  eprint    = {2406.07524},
    38	  archivePrefix = {arXiv}
    39	}
    40	
    41	@inproceedings{shi2024md4,
    42	  title     = {Simplified and Generalized Masked Diffusion for Discrete Data},
    43	  author    = {Shi, Jiaxin and Han, Kehang and Wang, Zhe and Doucet, Arnaud and Titsias, Michalis K.},
    44	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    45	  year      = {2024},
    46	  eprint    = {2406.04329},
    47	  archivePrefix = {arXiv}
    48	}
    49	
    50	@inproceedings{nie2025llada,
    51	  title     = {Large Language Diffusion Models},
    52	  author    = {Nie, Shen and Zhu, Fengqi and You, Zebin and Zhang, Xiaolu and Ou, Jingyang and Hu, Jun and Zhou, Jun and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
    53	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    54	  year      = {2025},
    55	  doi       = {10.52202/085713-1689},
    56	  eprint    = {2502.09992},
    57	  archivePrefix = {arXiv}
    58	}
    59	
    60	@inproceedings{zhu2026llada15,
    61	  title     = {{LLaDA} 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models},
    62	  author    = {Zhu, Fengqi and Wang, Rongzhen and Nie, Shen and Zhang, Xiaolu and Wu, Chunwei and Hu, Jun and Zhou, Jun and Chen, Jianfei and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
    63	  booktitle = {Proceedings of the Association for Computational Linguistics (ACL)},
    64	  year      = {2026},
    65	  doi       = {10.18653/v1/2026.acl-long.524},
    66	  eprint    = {2505.19223},
    67	  archivePrefix = {arXiv}
    68	}
    69	
    70	@misc{bie2025llada2,
    71	  title     = {{LLaDA2.0}: Scaling Up Diffusion Language Models to {100B}},
    72	  author    = {Bie, Tiwei and Cao, Maosong and Chen, Kun and Du, Lun and Gong, Mingliang and Gong, Zhuochen and Gu, Yanmei and Hu, Jiaqi and Huang, Zenan and Lan, Zhenzhong and Li, Chengxi and Li, Chongxuan and Li, Jianguo and Li, Zehuan and Liu, Huabin and Liu, Lin and Lu, Guoshan and Lu, Xiaocheng and Ma, Yuxin and Tan, Jianfeng and Wei, Lanning and Wen, Ji-Rong and Xing, Yipeng and Zhang, Xiaolu and Zhao, Junbo and Zheng, Da and Zhou, Jun and Zhou, Junlin and Zhou, Zhanchao and Zhu, Liwang and Zhuang, Yihong},
    73	  year      = {2025},
    74	  eprint    = {2512.15745},
    75	  archivePrefix = {arXiv},
    76	  primaryClass = {cs.CL}
    77	}
    78	
    79	@misc{ye2025dream,
    80	  title     = {Dream {7B}: Diffusion Large Language Models},
    81	  author    = {Ye, Jiacheng and Xie, Zhihui and Zheng, Lin and Gao, Jiahui and Wu, Zirui and Jiang, Xin and Li, Zhenguo and Kong, Lingpeng},
    82	  year      = {2025},
    83	  eprint    = {2508.15487},
    84	  archivePrefix = {arXiv},
    85	  primaryClass = {cs.CL}
    86	}
    87	
    88	% =====================================================================
    89	% Pillar 2: Unmasking Order, Remasking & Decoding Control in dLLMs
    90	% =====================================================================
    91	
    92	@misc{peng2025p2,
    93	  title     = {Path Planning for Masked Diffusion Model Sampling},
    94	  author    = {Peng, Fred Zhangzhi and Bezemek, Zachary and Patel, Sawan and Rector-Brooks, Jarrid and Yao, Sherwood and Bose, Avishek Joey and Tong, Alexander and Chatterjee, Pranam},
    95	  year      = {2025},
    96	  eprint    = {2502.03540},
    97	  archivePrefix = {arXiv},
    98	  primaryClass = {cs.LG}
    99	}
   100	
   101	@inproceedings{wang2025remdm,
   102	  title     = {Remasking Discrete Diffusion Models with Inference-Time Scaling},
   103	  author    = {Wang, Guanghan and Schiff, Yair and Sahoo, Subham Sekhar and Kuleshov, Volodymyr},
   104	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
   105	  year      = {2025},
   106	  eprint    = {2503.00307},
   107	  archivePrefix = {arXiv}
   108	}
   109	
   110	@inproceedings{wu2026fastdllm,
   111	  title     = {Fast-{dLLM}: Training-free Acceleration of Diffusion {LLM} by Enabling {KV} Cache and Parallel Decoding},
   112	  author    = {Wu, Chengyue and Zhang, Hao and Xue, Shuchen and Liu, Zhijian and Diao, Shizhe and Zhu, Ligeng and Luo, Ping and Han, Song and Xie, Enze},
   113	  booktitle = {International Conference on Learning Representations (ICLR)},
   114	  year      = {2026},
   115	  eprint    = {2505.22618},
   116	  archivePrefix = {arXiv}
   117	}
   118	
   119	@inproceedings{benhamu2025ebsampler,
   120	  title     = {Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking},
   121	  author    = {Ben-Hamu, Heli and Gat, Itai and Severo, Daniel and Nolte, Niklas and Karrer, Brian},
   122	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
   123	  year      = {2025},
   124	  doi       = {10.52202/085713-1874},
   125	  eprint    = {2505.24857},
   126	  archivePrefix = {arXiv}
   127	}
   128	
   129	@inproceedings{jazbec2026unmaskpolicy,
   130	  title     = {Learning Unmasking Policies for Diffusion Language Models},
   131	  author    = {Jazbec, Metod and Olausson, Theo X. and B{\'e}thune, Louis and Ablin, Pierre and Kirchhof, Michael and Monteiro, Jo{\~a}o and Turrisi, Victor and Ramapuram, Jason and Cuturi, Marco},
   132	  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
   133	  year      = {2026},
   134	  note      = {Oral spotlight},
   135	  eprint    = {2512.09106},
   136	  archivePrefix = {arXiv}
   137	}
   138	
   139	@misc{aman2026logicdiff,
   140	  title     = {{LogicDiff}: Logic-Guided Denoising Improves Zero-Shot Reasoning in Masked Diffusion Language Models},
   141	  author    = {Aman, Shaik},
   142	  year      = {2026},
   143	  eprint    = {2603.26771},
   144	  archivePrefix = {arXiv},
   145	  primaryClass = {cs.CL}
   146	}
   147	
   148	@misc{kasa2026fastdllmpp,
   149	  title     = {Fast-{dLLM++}: Fr{\'e}chet Profile Decoding for Faster Diffusion {LLM} Inference},
   150	  author    = {Kasa, Siva Rajesh and Dai, Yasong and Negi, Sumit and Li, Hongdong},
   151	  year      = {2026},
   152	  eprint    = {2606.02955},
   153	  archivePrefix = {arXiv},
   154	  primaryClass = {cs.CL}
   155	}
   156	
   157	@misc{zuo2026freqremask,
   158	  title     = {Test-Time Scaling for Diffusion Language Models with Frequency-Aware Remasking},
   159	  author    = {Zuo, Bowen and Yu, Yue and Zhou, Dongruo and Zhu, Yinglun},
   160	  year      = {2026},
   161	  eprint    = {2611.10486},
   162	  archivePrefix = {arXiv},
   163	  primaryClass = {cs.LG}
   164	}
   165	
   166	@misc{shibaev2026remarl,
   167	  title     = {{ReMaRL}: Learning to Unmask and Remask in Frozen Diffusion Language Models},
   168	  author    = {Shibaev, Egor and Biktimirov, Danila and Klimov, Ivan and Makoian, Artem and Meshchaninov, Viacheslav and Vetrov, Dmitry},
   169	  year      = {2026},
   170	  eprint    = {2611.22576},
   171	  archivePrefix = {arXiv},
   172	  primaryClass = {cs.LG}
   173	}
   174	
   175	% =====================================================================
   176	% Pillar 3: Test-Time Scaling, Correlated Sampling & Diffusion Search
   177	% =====================================================================
   178	
   179	@inproceedings{wang2023selfconsistency,
   180	  title     = {Self-Consistency Improves Chain of Thought Reasoning in Language Models},
   181	  author    = {Wang, Xuezhi and Wei, Jason and Schuurmans, Dale and Le, Quoc and Chi, Ed and Narang, Sharan and Chowdhery, Aakanksha and Zhou, Denny},
   182	  booktitle = {International Conference on Learning Representations (ICLR)},
   183	  year      = {2023},
   184	  eprint    = {2203.11171},
   185	  archivePrefix = {arXiv},
   186	  url       = {https://openreview.net/forum?id=1PL1NIMMrw}
   187	}
   188	
   189	@misc{brown2024monkeys,
   190	  title     = {Large Language Monkeys: Scaling Inference Compute with Repeated Sampling},
   191	  author    = {Brown, Bradley and Juravsky, Jordan and Ehrlich, Ryan and Clark, Ronald and Le, Quoc V. and R{\'e}, Christopher and Mirhoseini, Azalia},
   192	  year      = {2024},
   193	  eprint    = {2407.21787},
   194	  archivePrefix = {arXiv},
   195	  primaryClass = {cs.LG}
   196	}
   197	
   198	@inproceedings{snell2025testtime,
   199	  title     = {Scaling {LLM} Test-Time Compute Optimally can be More Effective than Scaling Model Parameters},
   200	  author    = {Snell, Charlie and Lee, Jaehoon and Xu, Kelvin and Kumar, Aviral},
   201	  booktitle = {International Conference on Learning Representations (ICLR)},
   202	  year      = {2025},
   203	  eprint    = {2408.03314},
   204	  archivePrefix = {arXiv},
   205	  url       = {https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html}
   206	}
   207	
   208	@inproceedings{misaki2026unmaskfork,
   209	  title     = {{UnMaskFork}: Test-Time Scaling for Masked Diffusion via Deterministic Action Branching},
   210	  author    = {Misaki, Kou and Akiba, Takuya},
   211	  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
   212	  series    = {PMLR},
   213	  volume    = {306},
   214	  year      = {2026},
   215	  eprint    = {2602.04344},
   216	  archivePrefix = {arXiv},
   217	  url       = {https://proceedings.mlr.press/v306/misaki26a.html}
   218	}
   219	
   220	@inproceedings{miles2026stitching,
   221	  title     = {Test-Time Scaling with Diffusion Language Models via Reward-Guided Stitching},
   222	  author    = {Miles, Roy and Toker, Aysim and Oncescu, Andreea-Maria and Deng, Jiankang and Elezi, Ismail},
   223	  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
   224	  year      = {2026},
   225	  eprint    = {2602.22871},
   226	  archivePrefix = {arXiv}
   227	}
   228	
   229	@misc{li2026quasimotto,
   230	  title     = {{QuasiMoTTo}: Quasi-{Monte Carlo} Test-Time Scaling},
   231	  author    = {Li, Michael Y. and Zhan, Anthony and Gandhi, Kanishk and Goodman, Noah D. and Fox, Emily B.},
   232	  year      = {2026},
   233	  eprint    = {2607.01179},
   234	  archivePrefix = {arXiv},
   235	  primaryClass = {cs.LG}
   236	}
   237	
   238	@misc{sun2026evodecoding,
   239	  title     = {Escaping Confidence Trap: Evolutionary Decoding for Mathematical Reasoning in Diffusion {LLMs}},
   240	  author    = {Sun, Zhenhong and Zhao, Hanqing and Bian, Yatao and Tu, Rongcheng and Xie, Liuyue and Zhang, Xu and Wang, Jue and Modolo, Davide and Dong, Daoyi and Tao, Dacheng},
   241	  year      = {2026},
   242	  eprint    = {2608.00605},
   243	  archivePrefix = {arXiv},
   244	  primaryClass = {cs.CL}
   245	}
   246	
   247	@inproceedings{hashemzadeh2027ose,
   248	  title     = {Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models},
   249	  author    = {Hashemzadeh, Maryam and Huang, Jerry and Chandar, Sarath and C{\^o}t{\'e}, Marc-Alexandre},
   250	  booktitle = {International Conference on Learning Representations (ICLR)},
   251	  year      = {2027},
   252	  eprint    = {2612.30508},
   253	  archivePrefix = {arXiv}
   254	}
   255	
   256	% =====================================================================
   257	% Pillar 4: Evolutionary Multi-Objective Opt., QD & Ensemble Selection
   258	% =====================================================================
   259	
   260	@article{deb2002nsgaii,
   261	  title   = {A fast and elitist multiobjective genetic algorithm: {NSGA-II}},
   262	  author  = {Deb, K. and Pratap, A. and Agarwal, S. and Meyarivan, T.},
   263	  journal = {IEEE Transactions on Evolutionary Computation},
   264	  volume  = {6},
   265	  number  = {2},
   266	  pages   = {182--197},
   267	  year    = {2002},
   268	  doi     = {10.1109/4235.996017}
   269	}
   270	
   271	@misc{mouret2015mapelites,
   272	  title     = {Illuminating search spaces by mapping elites},
   273	  author    = {Mouret, Jean-Baptiste and Clune, Jeff},
   274	  year      = {2015},
   275	  eprint    = {1504.04909},
   276	  archivePrefix = {arXiv},
   277	  primaryClass = {cs.AI}
   278	}
   279	
   280	@article{liu1999ncl,
   281	  title   = {Ensemble learning via negative correlation},
   282	  author  = {Liu, Y. and Yao, X.},
   283	  journal = {Neural Networks},
   284	  volume  = {12},
   285	  number  = {10},
   286	  pages   = {1399--1404},
   287	  year    = {1999},
   288	  doi     = {10.1016/s0893-6080(99)00073-8}
   289	}
   290	
   291	@article{chandra2006divace,
   292	  title   = {Ensemble Learning Using Multi-Objective Evolutionary Algorithms},
   293	  author  = {Chandra, Arjun and Yao, Xin},
   294	  journal = {Journal of Mathematical Modelling and Algorithms},
   295	  volume  = {5},
   296	  number  = {4},
   297	  pages   = {417--445},
   298	  year    = {2006},
   299	  doi     = {10.1007/s10852-005-9020-3}
   300	}
   301	
   302	@inproceedings{qian2015pareto,
   303	  title     = {Pareto Ensemble Pruning},
   304	  author    = {Qian, Chao and Yu, Yang and Zhou, Zhi-Hua},
   305	  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
   306	  volume    = {29},
   307	  year      = {2015},
   308	  doi       = {10.1609/aaai.v29i1.9579}
   309	}
   310	
   311	@article{nemhauser1978submodular,
   312	  title   = {An analysis of approximations for maximizing submodular set functions---{I}},
   313	  author  = {Nemhauser, G. L. and Wolsey, L. A. and Fisher, M. L.},
   314	  journal = {Mathematical Programming},
   315	  volume  = {14},
   316	  number  = {1},
   317	  pages   = {265--294},
   318	  year    = {1978},
   319	  doi     = {10.1007/bf01588971}
   320	}
   321	
   322	@article{kulesza2012dpp,
   323	  title   = {Determinantal Point Processes for Machine Learning},
   324	  author  = {Kulesza, Alex and Taskar, Ben},
   325	  journal = {Foundations and Trends in Machine Learning},
   326	  volume  = {5},
   327	  number  = {2--3},
   328	  pages   = {123--286},
   329	  year    = {2012},
   330	  doi     = {10.1561/2200000044}
   331	}
   332	
   333	% =====================================================================
   334	% Pillar 5: Evolutionary Computation with LLMs
   335	% =====================================================================
   336	
   337	@incollection{lehman2023elm,
   338	  title     = {Evolution through Large Models},
   339	  author    = {Lehman, Joel and Gordon, Jonathan and Jain, Shawn and Ndousse, Kamal and Yeh, Cathy and Stanley, Kenneth O.},
   340	  booktitle = {Handbook of Evolutionary Machine Learning},
   341	  series    = {Genetic and Evolutionary Computation},
   342	  publisher = {Springer},
   343	  year      = {2023},
   344	  doi       = {10.1007/978-981-99-3814-8_11},
   345	  eprint    = {2206.08896},
   346	  archivePrefix = {arXiv}
   347	}
   348	
   349	@inproceedings{guo2024evoprompt,
   350	  title     = {{EvoPrompt}: Connecting {LLMs} with Evolutionary Algorithms Yields Powerful Prompt Optimizers},
   351	  author    = {Guo, Qingyan and Wang, Rui and Guo, Junliang and Li, Bei and Song, Kaitao and Tan, Xu and Liu, Guoqing and Bian, Jiang and Yang, Yujiu},
   352	  booktitle = {International Conference on Learning Representations (ICLR)},
   353	  year      = {2024},
   354	  eprint    = {2309.08532},
   355	  archivePrefix = {arXiv},
   356	  url       = {https://proceedings.iclr.cc/paper_files/paper/2024/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html}
   357	}
   358	
   359	@inproceedings{fernando2024promptbreeder,
   360	  title     = {Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution},
   361	  author    = {Fernando, Chrisantha and Banarse, Dylan and Michalewski, Henryk and Osindero, Simon and Rockt{\"a}schel, Tim},
   362	  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
   363	  series    = {PMLR},
   364	  volume    = {235},
   365	  year      = {2024},
   366	  eprint    = {2309.16797},
   367	  archivePrefix = {arXiv},
   368	  url       = {https://proceedings.mlr.press/v235/fernando24a.html}
   369	}
   370	
   371	@article{romera2024funsearch,
   372	  title   = {Mathematical discoveries from program search with large language models},
   373	  author  = {Romera-Paredes, Bernardino and Barekatain, Mohammadamin and Novikov, Alexander and Balog, Matej and Kumar, M. Pawan and Dupont, Emilien and Ruiz, Francisco J. R. and Ellenberg, Jordan S. and Wang, Pengming and Fawzi, Omar and Kohli, Pushmeet and Fawzi, Alhussein},
   374	  journal = {Nature},
   375	  volume  = {625},
   376	  number  = {7995},
   377	  pages   = {468--475},
   378	  year    = {2024},
   379	  doi     = {10.1038/s41586-023-06924-6}
   380	}
   381	
   382	@article{nadeau2003inference,
   383	  author  = {Nadeau, Claude and Bengio, Yoshua},
   384	  title   = {Inference for the Generalization Error},
   385	  journal = {Machine Learning},
   386	  volume  = {52},
   387	  number  = {3},
   388	  pages   = {239--281},
   389	  year    = {2003},
   390	  doi     = {10.1023/A:1024068626366}
   391	}

exec
/bin/bash -lc 'cat main.tex' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
\documentclass[sigconf,anonymous,review]{acmart}

% Remove ACM copyright boilerplate for clean anonymous review draft
\settopmatter{printacmref=false}
\renewcommand\footnotetextcopyrightpermission[1]{}
\acmConference[GECCO '27]{Genetic and Evolutionary Computation Conference}{July 2027}{Anonymous Review}
\acmYear{2027}
\pagestyle{plain}

\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amsthm}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{algorithm}
\usepackage{algorithmic}
\usepackage{enumitem}

\newtheorem{proposition}{Proposition}
\newtheorem{theorem}{Theorem}

\newcommand{\MO}{\textsc{MO-EvoTeam}}
\newcommand{\OSE}{\textsc{OSE}}

\begin{document}

\title[MO-EvoTeam: Complementary Unmasking Order Teams for dLLMs]{MO-EvoTeam: Multi-Objective Evolution of Transferable Complementary Unmasking Order Teams for Masked Diffusion Language Models}

\author{Anonymous Authors}
\affiliation{\institution{Double-Blind Submission --- GECCO 2027}}

\begin{CCSXML}
<ccs2012>
 <concept>
  <concept_id>10010147.10010178.10010205</concept_id>
  <concept_desc>Computing methodologies~Search methodologies</concept_desc>
  <concept_significance>500</concept_significance>
 </concept>
 <concept>
  <concept_id>10010147.10010257.10010293.10011809</concept_id>
  <concept_desc>Computing methodologies~Bio-inspired approaches</concept_desc>
  <concept_significance>500</concept_significance>
 </concept>
</ccs2012>
\end{CCSXML}

\ccsdesc[500]{Computing methodologies~Search methodologies}
\ccsdesc[500]{Computing methodologies~Bio-inspired approaches}

\keywords{Masked diffusion language models, evolutionary machine learning, multi-objective optimization, test-time scaling, ensemble selection}

\begin{abstract}\sloppy
Masked diffusion language models (dLLMs) generate tokens iteratively in arbitrary parallel orders, creating an inference-time control space absent from causal autoregressive models. Prior decoding methods optimize a \emph{single} trajectory policy per checkpoint, while Order-Space Exploration (\OSE{}) perturbs one heuristic via i.i.d.\ draws. Using \textbf{45,600 unquantized FP16 rollouts} ($\mathrm{NaN}{=}0$) across $600$ model--task evaluations ($150$ dev $+$ $150$ strictly disjoint confirmatory tasks/model on $4{\times}4$ Sudoku-Hard, 3-number Countdown, and GSM8K) on frozen LLaDA-8B-Instruct and Dream-v0-Instruct-7B, we uncover three structural phenomena: (i) unmasking policy accuracy varies $3.04\times$--$5.85\times$ overall ($0\%$--$88\%$ on $4{\times}4$ Sudoku), (ii) policy rankings are weakly correlated across domains within a backbone and invert sharply across architectures (\texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}: $80\%$ on LLaDA vs.\ $0\%$ on Dream, confirmed identically in both FP16 and 4-bit NF4; $\rho{=}0.941/0.854$), and (iii) co-failing policies emit identical wrong answers up to $81.4\%$ of the time. A controlled 4-bit NF4 ablation on $115$ wrong-parent pairs further shows that disagreement-remasking token crossover fails to beat matched-NFE mutation or \OSE{}. We introduce \MO{}, an evolutionary machine learning framework decoupling GPU-once extraction of a factorized policy bank ($M{=}24$, expanded to non-enumerable $M{=}48$, up to $3.77{\times}10^8$ teams at $K{=}8$) from CPU-side fixed-cardinality NSGA-II optimizing normalized fault-tolerant submodular coverage ($\widetilde{\mathrm{SoftPass}}@K$), tie-unbiased expected consensus ($\mathrm{SmoothVote}@K$), and PSD spectral quality--diversity ($\mathrm{SQD}$ / collision-aware $\mathrm{A\text{-}SQD}$). Under non-overlapping 5-fold CV ($N{=}150$ unique/model), \MO{} recovers exact $10{,}626$-team Pareto fronts on $5/5$ folds at $8.2\times$--$8.9\times$ speedup; on the \emph{untouched} confirmatory set ($N{=}150$/model, $0\%$ overlap), it significantly beats \OSE{}-$K4$ on both metrics for both backbones ($p{\le}0.047$; $+8.0$--$8.7\,\mathrm{pp}$ $\mathrm{Pass}@4$, $+8.7$--$10.7\,\mathrm{pp}$ $\mathrm{Vote}@4$), beats \OSE{}-Tuned on Dream $\mathrm{Pass}@4$ ($p{=}0.0192$), achieves competitive parity with \textsc{ReMDM}-$K4$, \textsc{EB-Sampler}-$K4$, and $k$-DPP, and transfers zero-shot across architectures ($\mathrm{Vote}@4{=}0.600$ on Dream$\to$LLaDA).
\end{abstract}

\maketitle

% ==========================================================================
\section{Introduction}
\label{sec:intro}

Masked diffusion language models (dLLMs)---such as LLaDA-8B~\cite{nie2025llada}, trained from scratch without causal masking, and Dream-7B~\cite{ye2025dream}, initialized from autoregressive (AR) Qwen2---generate sequences by iteratively unmasking a canvas of \texttt{[MASK]} tokens over $T$ denoising steps. Unlike AR models restricted to left-to-right decoding, dLLMs expose an explicit \emph{unmasking order} decision at every step.

Existing training-free decoders~\cite{wu2026fastdllm,benhamu2025ebsampler,kasa2026fastdllmpp,peng2025p2,aman2026logicdiff,wang2025remdm,zuo2026freqremask} and reinforcement learning (RL) controllers~\cite{jazbec2026unmaskpolicy,shibaev2026remarl} optimize a \emph{single} decoding rule for one fixed checkpoint. Our unquantized FP16 audit on frozen LLaDA-8B and Dream-7B across $4{\times}4$ Sudoku-Hard, Countdown-3, and GSM8K reveals why no single heuristic suffices: overall single-policy accuracy spans $0.187{\to}0.567$ ($3.04\times$) on LLaDA-8B and $0.087{\to}0.507$ ($5.85\times$) on Dream-7B, with $4{\times}4$ Sudoku spanning $0\%$--$88\%$ (LLaDA) and $0\%$--$84\%$ (Dream). Within each backbone, cross-domain rank correlations are mostly null (LLaDA: $\rho\in[0.029,0.256]$, all $p>0.22$; Dream Countdown-3 vs.\ Sudoku/GSM8K: $\rho{=}-0.003,-0.184$). Across architectures, \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0} scores $80.0\%$ on LLaDA Sudoku yet $0.0\%$ on Dream Sudoku---confirmed in both unquantized FP16 and 4-bit NF4. Moreover, co-failing policies collide on identical wrong answers up to $81.4\%$ of the time, crippling naive majority voting.

For test-time compute scaling, Order-Space Exploration (\OSE{})~\cite{hashemzadeh2027ose} perturbs a single confidence heuristic with i.i.d.\ Plackett--Luce noise. However, even its \emph{temperature} inverts across domains (low $\tau{=}0.10$ dominates Sudoku while high $\tau{=}0.50$ dominates Countdown-3), and i.i.d.\ draws exhibit a $44.0\%$ plurality-vote tie rate on both models in FP16. Alternative search methods require dynamic MCTS trees~\cite{misaki2026unmaskfork} or external PRMs~\cite{miles2026stitching}, while single-chain evolutionary logit mutation~\cite{sun2026evodecoding} does not build parallel complementary teams. Classic subset selectors optimize either coverage alone (greedy submodular set cover~\cite{nemhauser1978submodular}) or binary correctness determinants ($k$-DPP~\cite{kulesza2012dpp}), ignoring answer-level wrong-answer collisions and non-submodular plurality voting.

\paragraph{Contributions (EML Primary / EMO Secondary).}
We formulate complementary unmasking-team selection as an offline evolutionary machine learning (EML) problem over a frozen dLLM's factorized policy space:
\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]
    \item \textbf{C1 (Unquantized FP16 Discovery \& Precision Audit):} Characterization across $45{,}600$ FP16 rollouts of $3.04\times$--$5.85\times$ policy spread, weak within-model cross-domain rank stability, architecture-level inversions ($80\%{\to}0\%$), wrong-answer collisions ($0\%$--$81.4\%$), \OSE{} temperature inversion across domains, and a $300$-task FP16-vs-NF4 audit ($\rho{=}0.941$ LLaDA, $0.854$ Dream).
    \item \textbf{C2 (Algorithm \& Theory --- \MO{}):} A decoupled \emph{GPU-once, CPU-evolution} framework pairing a factorized bank ($M{=}24$ / non-enumerable $M{=}48$) with fixed-cardinality NSGA-II optimizing normalized submodular $\widetilde{\mathrm{SoftPass}}@K$ (Prop.~\ref{prop:softpass}), tie-unbiased $\mathrm{SmoothVote}@K$, and PSD spectral quality--diversity ($\mathrm{SQD}$/$\mathrm{A\text{-}SQD}$), grounded by a multi-class plurality collision bound (Thm.~\ref{thm:plurality}).
    \item \textbf{C3 (Rigorous Evaluation & Transfer):} Non-overlapping 5-fold CV ($N{=}150$ unique/model), Nadeau--Bengio 10-split $t$-tests, \textsc{Exact-PF} enumeration ($\binom{24}{4}{=}10{,}626$), fair 3-point $\mathrm{HV}_3$, linear $\mathrm{ECM}$, matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$, $K{=}8$ non-enumerable scaling ($\binom{48}{8}{\approx}3.77{\times}10^8$), zero-shot cross-model and LODO transfer, plus an untouched confirmatory set ($N{=}150$/model, $0\%$ prompt overlap).
    \item \textbf{C4 (Negative Result on Token Crossover):} Controlled evidence on $115$ wrong-parent pairs (4-bit NF4) showing disagreement-remasking two-parent token crossover fails to beat matched-NFE mutation or \OSE{} on $4{\times}4$ Sudoku and Countdown-3.
\end{itemize}

% ==========================================================================
\input{sections/related_work}

% ==========================================================================
\section{Empirical and Mechanistic Analysis}
\label{sec:analysis}

Our primary benchmark extracts unquantized \textbf{FP16} policy banks on an NVIDIA B200 ($\mathrm{NaN}{=}0$, $bs{=}32$, verified $4/4$ exact text parity vs.\ $bs{=}1$) over $N{=}50$ dev tasks/domain across $4{\times}4$ \textsc{Sudoku-Hard} ($9$ blanks, $L{=}64, T{=}20$), \textsc{Countdown-3} ($L{=}64, T{=}20$, safe-AST verifier), and \textsc{GSM8K} ($L{=}128, T{=}32$, \texttt{\#\#\#\# <num>}), plus $N{=}50$/domain strictly disjoint confirmatory tasks ($0\%$ prompt overlap) on frozen \texttt{LLaDA-8B-Instruct} and \texttt{Dream-v0-Instruct-7B} ($45{,}600$ total FP16 rollouts, including $12$ dedicated i.i.d.\ \OSE{} draws at $\tau{=}0.35$ and matched-NFE \OSE{} temperature sweep, \textsc{ReMDM}, and \textsc{EB-Sampler}).

\begin{figure*}[t]
    \centering
    \includegraphics[width=0.98\textwidth]{figures/fig1_order_landscape.pdf}
    \caption{(a) Unquantized FP16 accuracy of all $M{=}24$ full-factorial unmasking policies across both frozen dLLMs and all three domains (sorted by mean accuracy). Red border highlights \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0}, scoring $0.80$ on LLaDA $4{\times}4$ Sudoku yet collapsing to $0.00$ on Dream. (b) Conditional wrong-answer collision probability $P(\hat{y}_a{=}\hat{y}_b \mid \text{both wrong \& valid})$ on LLaDA FP16 (range $0.030$--$0.803$, mean $0.232$).}
    \label{fig:landscape}
\end{figure*}

\subsection{Policy Sensitivity, \OSE{} Temp Inversion, and Collisions}
Table~\ref{tab:main_effects} and Figure~\ref{fig:landscape}(a) report FP16 factorial main effects on $M{=}24$ ($4$ priors $\times$ $3$ scoring rules $\times$ $2$ Gumbel temperatures). No single factor wins everywhere: \texttt{ltr} leads LLaDA GSM8K ($0.52$) and Dream GSM8K ($0.41$) yet trails badly on LLaDA Sudoku ($0.35$); \texttt{second\_half} leads both backbones on Sudoku ($0.67/0.68$) yet drops to $0.35/0.32$ on GSM8K; \texttt{center\_out} collapses to $0.06$ on Dream Sudoku (\texttt{center\_out}/\texttt{margin}/\texttt{t0}: $0.000$ vs.\ $0.800$ on LLaDA); and $\tau{=}0.25$ cuts LLaDA Sudoku by $-29\,\mathrm{pp}$ ($0.67{\to}0.38$) while raising Dream Countdown-3 ($0.12{\to}0.17$). Within LLaDA, all cross-domain Spearman correlations are null ($\rho\in[0.029,0.256]$, all $p>0.22$); within Dream, Countdown-3 is uncorrelated or negative vs.\ Sudoku ($\rho{=}-0.003, p{=}0.987$) and GSM8K ($\rho{=}-0.184, p{=}0.390$), while Sudoku--GSM8K is moderate ($\rho{=}0.530, p{=}0.008$). Between LLaDA and Dream, rank correlation is $\rho{=}0.515$ ($p{=}0.010$) on Sudoku, $-0.273$ ($p{=}0.196$) on Countdown-3, and $0.498$ ($p{=}0.013$) on GSM8K (combined $M{=}24$: $\rho{=}0.506, p{=}0.012$; $M{=}48$: $\rho{=}0.616, p{<}0.001$). Crucially, even \OSE{} exhibits \emph{temperature inversion}: in FP16, \texttt{ose\_t10} beats \texttt{ose\_t50} on Sudoku while \texttt{ose\_t50} outperforms on noisy search tasks, confirming no single fixed \OSE{} temperature suffices.

\begin{table}[t]
\centering
\caption{FP16 policy spread and factorial main effects ($N{=}50$/domain; \texttt{O24}/\texttt{O48}/\texttt{O12}: oracle over $M{=}24$, $M{=}48$, and $12$ \OSE{} draws).}
\label{tab:main_effects}
\scriptsize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}l c c c c c@{}}
\toprule
\textbf{Model / Dom.} & \textbf{Min$\to$Max} & \textbf{O24/48/12} & \textbf{C/M/NegE} & \textbf{U/L/Ctr/2nd} & \textbf{t0 / t.25} \\
\midrule
LLaDA Sud.\ $4{\times}4$ & .00$\to$.88 & .98/.98/.94 & .65/.68/.25 & .62/.35/.47/.67 & .67/.38 \\
LLaDA CD-3 & .12$\to$.46 & .66/.72/.70 & .30/.31/.28 & .29/.35/.28/.26 & .30/.29 \\
LLaDA GSM8K & .26$\to$.60 & .90/.92/.84 & .46/.46/.38 & .43/.52/.42/.35 & .44/.43 \\
\midrule
Dream Sud.\ $4{\times}4$ & .00$\to$.84 & 1.0/1.0/.98 & .56/.47/.25 & .48/.48/.06/.68 & .49/.36 \\
Dream CD-3 & .02$\to$.32 & .58/.88/.60 & .16/.14/.14 & .15/.14/.14/.14 & .12/.17 \\
Dream GSM8K & .20$\to$.54 & .86/.88/.74 & .34/.42/.30 & .36/.41/.31/.32 & .36/.34 \\
\bottomrule
\end{tabular}
\end{table}

Figure~\ref{fig:landscape}(b) shows conditional wrong-answer collisions averaging $0.232{\pm}0.166$ (range $0.030$--$0.803$) on LLaDA and $0.241{\pm}0.157$ (range $0.000$--$0.814$) on Dream. Mean token confidence exhibits a $+0.0475$ offset between \texttt{margin} ($0.9205$) and \texttt{neg\_entropy} ($0.8730$) on LLaDA---exceeding the $+0.0343$ correct-vs-wrong gap ($0.9238$ vs.\ $0.8895$)---and $+0.0212$ vs.\ $+0.0346$ on Dream. Under 5-fold CV, \OSE{}-$K4$ ties on $44.0\%$ of instances on \emph{both} models, whereas \MO{} cuts ties to $25.9\%$ (LLaDA) and $24.7\%$ (Dream). Unextractable (\texttt{\_\_INVALID\_\_}) outputs average $6.1\%$ ($0.0\%$--$34.0\%$) on LLaDA and $14.2\%$ ($0.7\%$--$38.0\%$) on Dream in FP16---confirming high invalid rates on Sudoku stem primarily from format/order behavior rather than 4-bit quantization.

\subsection{Negative Result: Token-Level Crossover (\textsc{MaskCross})}
Prior to policy-team evolution, we tested two-parent token-level crossover (\textsc{MaskCross}), remasking disagreeing positions between two incorrect trajectories on $96$ tasks/model (4-bit NF4 pilot, $48$ $4{\times}4$ Sudoku $+$ $48$ Countdown-3; dual-parent inheritance $0.6827/0.5744$). Strictly on wrong-parent pairs (Table~\ref{tab:maskcross}), \textsc{MaskCross} never beats \textsc{Random-Span} and trails matched-NFE single-parent mutation by $2.0\times$--$3.5\times$ and \OSE{} by $3.6\times$--$5.3\times$. Mixing conflicting partial assignments breaks global constraints, motivating policy-space evolution.

\begin{table}[t]
\centering
\caption{Controlled 4-bit NF4 ablation on wrong-parent pairs ($4{\times}4$ Sudoku $+$ Countdown-3): \textsc{MaskCross} rescue rate vs.\ matched-NFE baselines.}
\label{tab:maskcross}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}l c c c c c c@{}}
\toprule
\textbf{Model} & \textbf{Pairs} & \textbf{MaskCross} & \textbf{RandSpan} & \textbf{Mutation} & \textbf{OSE} & \textbf{Dual Inh.} \\
\midrule
LLaDA-8B & 57 & 0.0352 & 0.0352 & 0.1241 & \textbf{0.1259} & 0.6827 \\
Dream-7B & 58 & 0.0161 & 0.0185 & 0.0323 & \textbf{0.0854} & 0.5744 \\
\bottomrule
\end{tabular}
\end{table}

% ==========================================================================
\section{Method: \MO{}}
\label{sec:method}

\MO{} decouples GPU inference from CPU multi-objective search in three leak-free stages (Algorithm~\ref{alg:mo_evoteam}).

\subsection{Stage 1: GPU-Once Factorized Policy Bank}
At denoising step $t$, for every masked position $i\in\mathcal{M}_t$ (with \texttt{[MASK]} logit masked to $-\infty$), policy $\pi_j \in \Pi$ scores priority via
\begin{equation}
s_j^{(t)}(i) = \phi_{\mathrm{mode}_j}\!\big(p_i^{(t)}\big) + b_{\mathrm{prior}_j}(i) + \tau_j g_i^{(t)}, \quad g_i^{(t)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0,1),
\end{equation}
committing the top-$k_t$ positions. The $M{=}24$ bank crosses $3$ scoring rules (\texttt{confidence}: $\max_v p_{iv}$; \texttt{margin}: $p_{i,(1)}{-}p_{i,(2)}$; \texttt{neg\_entropy}: $1{+}\sum_v p_{iv}\log p_{iv}/\log V$), $4$ priors (\texttt{uniform}: $0$; \texttt{ltr}: $0.18(1{-}2t)$; \texttt{center\_out}: $0.18(1{-}4|t{-}0.5|)$; \texttt{second\_half}: $\pm 0.18$ split at $t{=}0.5$), and $2$ temperatures ($\tau\in\{0.0,0.25\}$, seed $2000{+}j$). The extended $M{=}48$ superset ($\binom{48}{4}{=}194{,}580$; \mbox{$\binom{48}{8}{\approx}3.77{\times}10^8$}) adds $\tau{=}0.40$ across all $12$ prior--mode pairs plus \texttt{rtl} and \texttt{edges\_in} priors at $\tau\in\{0.0,0.25\}$. Policies sharing a prompt run in zero-padding batches, storing correctness $C$, verifier-free canonical answers $Y$ (\texttt{-1} for \texttt{\_\_INVALID\_\_}), and mean confidences $P$.

\subsection{Stage 2: Anti-Overfit Multi-Objective Evolution}
Diagnostic exploration on an earlier \MO{} v1 (hard $\mathrm{Pass}@K$, hard-tie $\mathrm{Vote}@K$, pairwise disagreement $p_{\mathrm{div}}$) revealed Winner's Curse overfitting: $p_{\mathrm{div}}$ rewarded pairing $0\%$-accuracy policies with strong ones (train--test gap $r{=}+0.356/+0.483$), whereas $\log\det(L_{S,S})$ exhibited near-zero gap correlation ($r{=}-0.042/-0.013$). Given fixed $|S|{=}K$, \MO{} maximizes three objectives strictly on training split $I_{\mathrm{tr}}$:
\begin{enumerate}[leftmargin=1.4em,itemsep=1.5pt,topsep=2pt]\sloppy
    \item \textbf{Normalized Fault-Tolerant Coverage ($\widetilde{\mathrm{SoftPass}}@K$):}
    \begin{equation}
    f_1(S) = \frac{1}{|I_{\mathrm{tr}}|}\sum_{i\in I_{\mathrm{tr}}} \frac{1 - \delta^{m_i(S)}}{1 - \delta^K}, \quad m_i(S) = \sum_{j\in S} C_{i,j}, \quad \delta = \frac{1}{K}.
    \label{eq:softpass}
    \end{equation}
    \item \textbf{De-Biased Expected Consensus ($\mathrm{SmoothVote}@K$):} Let $\mathcal{T}_i(S)$ be distinct valid canonical answers tied for maximum plurality count ($\emptyset$ if all $K$ are \texttt{\_\_INVALID\_\_}), and $c_i(a){=}1$ iff $a$ satisfies the verifier:
    \begin{equation}
    f_2(S) = \frac{1}{|I_{\mathrm{tr}}|}\sum_{i\in I_{\mathrm{tr}}} \frac{\sum_{a\in\mathcal{T}_i(S)} c_i(a)}{\max(1, |\mathcal{T}_i(S)|)},
    \label{eq:smoothvote}
    \end{equation}
    which equals expected accuracy under uniform random tie-breaking and handles multi-valid Countdown-3 expressions.
    \item \textbf{Spectral Quality--Diversity ($\mathrm{SQD}$ / $\mathrm{A\text{-}SQD}$):} With $q_j{=}0.05{+}\frac{1}{|I_{\mathrm{tr}}|}\sum_i C_{i,j}$, correctness cosine Gram $S^{\mathrm{corr}}_{ab}{=}\cos(C_{:,a}, C_{:,b})$ ($0$ off-diagonal if zero-norm; $1$ diagonal), and wrong-answer collision Gram (treating \texttt{\_\_INVALID\_\_} as a shared failure symbol):
    \begin{equation}
    W_{ab} = \frac{1}{|I_{\mathrm{tr}}|}\sum_{i\in I_{\mathrm{tr}}} \mathbb{I}\!\big[C_{ia}{=}0 \wedge C_{ib}{=}0 \wedge Y_{ia}{=}Y_{ib}\big].
    \end{equation}
    Setting $W_{\mathrm{psd}}{=}W{+}\operatorname{diag}(\max(0, 1{-}\operatorname{diag}(W)))$, $S{=}(1{-}\alpha_w)S^{\mathrm{corr}}{+}\alpha_w W_{\mathrm{psd}}$, and $L{=}(qq^\top)\odot S + \varepsilon I$ ($\varepsilon{=}10^{-4}$), we maximize
    \begin{equation}
    f_3(S) = \frac{1}{K}\log\det(L_{S,S}).
    \label{eq:sqd}
    \end{equation}
    Here $\alpha_w{=}0$ gives $\mathrm{SQD}$; \textsc{MO-Unified-CV} selects $\alpha_w\in\{0.0,0.15,0.35\}$ strictly via train-only 3-fold inner CV.
\end{enumerate}

\begin{proposition}[Normalized $\widetilde{\mathrm{SoftPass}}@K$]
\label{prop:softpass}
For fixed $K\ge 2$ and $\delta\in(0,1)$, $f_1(S)$ in Eq.~\eqref{eq:softpass} is monotone non-decreasing, normalized to $[0,1]$, and submodular in $S$, with $\lim_{\delta\to 0^+} f_1(S) = \mathrm{Pass}@K(S)$ and $\lim_{\delta\to 1^-} f_1(S) = \frac{1}{K}\sum_{j\in S}\hat{p}_j$.
\end{proposition}
\begin{proof}[Proof sketch]
Discrete marginal gain $g(m+1)-g(m)=\frac{(1-\delta)\delta^m}{1-\delta^K}>0$ strictly decreases in $m$; composition with modular $m_i(S)$ preserves monotonicity and submodularity. As $\delta{\to}0^+$, $g(0){=}0$ and $g(m){\to}1$ ($m{\ge}1$). By L'H\^opital's rule, $\lim_{\delta\to 1^-} g(m){=}m/K$.
\end{proof}

\begin{theorem}[Wrong-Answer Collision Bound on Plurality Failure]
\label{thm:plurality}
For $K$-policy team $S$ on task $i$, let $Z_{ab}^{(i)} = \mathbb{I}[C_{ia}{=}0 \wedge C_{ib}{=}0 \wedge Y_{ia}{=}Y_{ib}]$. Whenever plurality vote fails despite $m_i(S){\ge}2$ correct policies, some wrong answer attracts at least $m_i(S)$ votes, forcing $\sum_{\{a,b\}\subset S} Z_{ab}^{(i)} \ge \binom{m_i(S)}{2} \ge 1$. By Markov's inequality,
\begin{equation}
\Pr\!\big[\mathrm{VoteFail}(S) \;\wedge\; m_i(S) \ge 2\big] \;\le\; \sum_{\{a,b\}\subset S} W_{ab}.
\label{eq:collision_bound}
\end{equation}
\end{theorem}
\begin{proof}
If $\tilde{y}\neq y_i^*$ wins or ties plurality against $m_i(S){\ge}2$ correct policies, at least $m_i(S)$ distinct policies fail with $\tilde{y}$, creating $\ge \binom{m_i(S)}{2}\ge 1$ colliding pairs $\{a,b\}$. Taking expectations yields $\Pr[\mathrm{VoteFail}(S)\wedge m_i(S)\ge 2] \le \mathbb{E}\big[\sum_{\{a,b\}\subset S} Z_{ab}^{(i)}\big] = \sum_{\{a,b\}\subset S} W_{ab}$.
\end{proof}
$W_{\mathrm{psd}}$ is guaranteed PSD (sum of rank-1 task--answer outer products plus non-negative diagonal shift), so $L\succ 0$ by the Schur product theorem. (Unlike $f_1$, $\log\det(L_{S,S})$ is submodular but not guaranteed monotone when $q_j$ induces eigenvalues $<1$.)

\begin{algorithm}[t]
\caption{\MO{}: Decoupled Policy-Team Evolution}
\label{alg:mo_evoteam}
\scriptsize
\begin{algorithmic}[1]
\REQUIRE Frozen dLLM $\mathcal{M}$; bank $\Pi{=}\{\pi_1,\dots,\pi_M\}$; train split $I_{\mathrm{tr}}$; team size $K$; NSGA-II budget $(N_{\mathrm{pop}}, G)$; grid $\mathcal{A}$
\STATE \textbf{Stage 1 (GPU-once):} Run $\pi_j \in \Pi$ on $I_{\mathrm{tr}}$; cache $C$, canonical verifier-free answers $Y$ (\texttt{-1} for \texttt{\_\_INVALID\_\_}), and mean confidences $P$.
\STATE \textbf{Stage 2 (CPU):} Build $S^{\mathrm{corr}}, W_{\mathrm{psd}}$ on $I_{\mathrm{tr}}$; pick $\alpha_w^*\in\mathcal{A}$ via 3-fold inner CV (\textsc{MO-Unified-CV}) or set $\alpha_w^*{=}0$ ($\mathrm{SQD}$).
\STATE Form $L=(qq^\top)\odot((1{-}\alpha_w^*)S^{\mathrm{corr}}{+}\alpha_w^* W_{\mathrm{psd}})+\varepsilon I$; init unique population $\mathcal{P}_0$.
\FOR{$g = 1$ \TO $G$}
    \STATE Intersection-preserving crossover ($p_c{=}0.7$), 1-swap mutation ($p_m{=}0.8$); skip cached duplicates.
    \STATE Evaluate $\mathbf{f}(S){=}\big(\widetilde{\mathrm{SoftPass}}@K,\, \mathrm{SmoothVote}@K,\, \frac{1}{K}\log\det L_{S,S}\big)$ on $I_{\mathrm{tr}}$; select $\mathcal{P}_g$ via NSGA-II~\cite{deb2002nsgaii}.
\ENDFOR
\STATE Extract \textbf{Knee} (closest to $(1,1,1)$), \textbf{Cov}, \textbf{Vote} from normalized Rank-0 front.
\STATE \textbf{Stage 3 (Test, $K{\times}T$ NFE):} Run $S^*$ in parallel; aggregate via equal-weight plurality vote (deterministic \texttt{sum(conf)} tie-break).
\end{algorithmic}
\end{algorithm}

% ==========================================================================
\section{Experimental Setup and Results}
\label{sec:experiments}

\subsection{Protocol and Baselines}
{\sloppy To eliminate pseudo-replication, our \textbf{primary evaluation} uses \textbf{non-overlapping stratified 5-fold CV} ($N{=}150$ unique out-of-fold tasks/model; exact Wilson 95\% CIs and paired McNemar with Holm--Bonferroni correction computed on unique tasks), supplemented by \textbf{Nadeau--Bengio corrected 10-split $t$-tests}~\cite{nadeau2003inference}, exact \textbf{piecewise-linear $\mathrm{ECM}$} along the \OSE{} curve ($K\in\{2,4,8,12\}$), and fair \textbf{cardinality-matched 3-point $\mathrm{HV}_3$} ($\{\text{Knee, Cov, Vote}\}$ from \emph{every} multi-point baseline). Baselines include \texttt{greedy\_default\_k1}, \OSE{}-$K4$ ($\tau{=}0.35$), \textbf{\OSE{}-Tuned} (train-selected $\tau\in\{.10,.20,.35,.50\}$), \textbf{\textsc{ReMDM}-$K4$}~\cite{wang2025remdm} (exact $4{\times}T$ NFE), \textbf{\textsc{EB-Sampler}-$K4$}~\cite{benhamu2025ebsampler} (${\le}4{\times}T$ NFE), \texttt{random\_bank\_k4}, \texttt{topk\_indiv\_k4}, \texttt{antithetic\_k4}, \texttt{greedy\_submod\_k4}, \texttt{dpp\_k4}, \texttt{so\_evoteam\_k4} ($0.5\widetilde{\mathrm{SoftPass}}{+}0.5\mathrm{SmoothVote}$), \texttt{scalarized\_sweep} ($5$ weights on $(f_1,f_2)$), matched-budget \texttt{random\_pareto}, \texttt{exact\_pf\_k4} ($\binom{24}{4}{=}10{,}626$), and ablations (\texttt{mo\_v1\_legacy}, \texttt{mo\_wo\_f3}, \texttt{mo\_memetic}, \texttt{mo\_unified\_cv}).\par}

\begin{figure*}[t]
    \centering
    \includegraphics[width=0.98\textwidth]{figures/fig2_pareto_geometry.pdf}
    \caption{Non-overlapping 5-fold out-of-fold $(\mathrm{Pass}@4, \mathrm{Vote}@4)$ trade-off on unquantized FP16 ($M{=}48$, $N{=}150$ unique/model) vs.\ the i.i.d.\ \OSE{} scaling curve ($K\in\{2,4,8,12\}$) and matched-NFE \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.}
    \label{fig:pareto}
\end{figure*}

\subsection{In-Model FP16 Results: $M{=}24$, Non-Enumerable $M{=}48$, and $K{=}8$}
Table~\ref{tab:main_m24} reports the primary FP16 5-fold CV results on $M{=}24$ ($K{=}4$), and Figure~\ref{fig:pareto} plots $M{=}48$ vs.\ modern dLLM baselines:
\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]\sloppy
    \item \textbf{Exact Pareto recovery ($8.2\times$--$8.9\times$ speedup):} On $M{=}24$, NSGA-II matches exhaustive \texttt{exact\_pf\_k4} ($10{,}626$ teams) on $5/5$ folds on both backbones using $1{,}300.9$ (LLaDA) and $1{,}189.0$ (Dream) unique evals. Memetic 1-swap adds zero gain at $M{=}24$ and negligible shift at $M{=}48$ ($\pm 0.004$).
    \item \textbf{FP16 $M{=}24$ gains over dLLM baselines:} On LLaDA, \MO{} Knee ($0.720/0.600$, $\mathrm{HV}_3{=}0.472$) beats \OSE{}-$K4$ ($0.700/0.533$), \OSE{}-Tuned ($0.700/0.553$), \textsc{ReMDM}-$K4$ ($0.667/0.560$), \textsc{EB-Sampler}-$K4$ ($0.627/0.547$; Pass $19{:}5, p_{\mathrm{raw}}{=}0.0066$), and \texttt{topk\_indiv} (Vote $12{:}3, p_{\mathrm{raw}}{=}0.0352$); \MO{} Cov hits \textbf{highest overall} $0.737/0.620$ ($\mathrm{SHV}{=}0.457$). On Dream, \MO{} Knee ($0.653/0.513$, $\mathrm{HV}_3{=}0.354$) leads \OSE{}-$K4$ ($0.587/0.467$, $\mathrm{ECM}_{\mathrm{Vote}}{=}2.81\times$), \OSE{}-Tuned ($0.593/0.487$), \textsc{ReMDM}-$K4$ ($0.607/0.473$), and \textsc{EB-Sampler}-$K4$ ($0.580/0.500$) numerically, while tying statistically with $k$-DPP ($0.667/0.540$) and \textsc{GDiv} ($0.673/0.540$).
    \item \textbf{Non-enumerable $M{=}48$ ($K{=}4$ & $K{=}8$) scaling:} Expanding $M{=}24{\to}48$ raises bank oracle sharply: LLaDA $0.847{\to}0.873$, Dream $0.813{\to}0.920$ ($+10.7\,\mathrm{pp}$). At $K{=}4$ ($\binom{48}{4}{=}194{,}580$ teams, $\sim 1{,}855$ evals, Figure~\ref{fig:convergence}), LLaDA \textsc{MO-Unified-CV} achieves the \textbf{highest $\mathrm{Vote}@4$ ($0.613$)} and $\mathrm{SHV}$ ($0.442$) across all methods (vs.\ \OSE{}-$K4$ $0.533$, \OSE{}-Tuned $0.553$, $k$-DPP $0.573$, \textsc{GDiv} $0.560$). On Dream $M{=}48$ with smaller $N_{\mathrm{tr}}{=}120$, larger $|\mathrm{PF}|{=}22.8$ exhibits finite-sample selection variance (\MO{} Knee $0.637/0.475$ vs.\ $k$-DPP $0.667/0.527$); when given full $N_{\mathrm{tr}}{=}150$ on the confirmatory split (Table~\ref{tab:conf_and_prec}), \MO{} immediately rebounds to \textbf{\#1 $\mathrm{Pass}@4$ ($0.720$)}. At $K{=}8$ ($\binom{48}{8}{\approx}3.77{\times}10^8$ teams, $\sim 2{,}525$ evals), \MO{} maintains strong coverage--consensus fronts (\texttt{LLaDA}: $0.780/0.602$, $\mathrm{HV}_3{=}0.507$ vs.\ \OSE{}-$K8$ $0.747/0.553$; \texttt{Dream}: $0.753/0.511$, $\mathrm{HV}_3{=}0.400$ vs.\ \OSE{}-$K8$ $0.693/0.480$, $k$-DPP $0.700/0.527$).
\end{itemize}

\begin{table*}[t]
\centering
\caption{Primary non-overlapping stratified 5-fold CV results on \textbf{unquantized FP16} ($M{=}24$, $K{=}4$, $N{=}150$ unique tasks/model). $\mathrm{HV}_3$ evaluates exactly $3$ train-selected points per multi-point method. \textsc{Exact-PF} recovers the same teams as \MO{} on $5/5$ folds at $8.2\times$--$8.9\times$ higher cost.}
\label{tab:main_m24}
\scriptsize
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{@{}l c c c c c c c | c c c c c c c@{}}
\toprule
& \multicolumn{7}{c|}{\textbf{LLaDA-8B FP16} ($\text{Oracle}{=}0.847$, $\text{ECM}_{\mathrm{P}}{=}1.39\times$, $\text{ECM}_{\mathrm{V}}{=}1.76\times$)} & \multicolumn{7}{c}{\textbf{Dream-7B FP16} ($\text{Oracle}{=}0.813$, $\text{ECM}_{\mathrm{P}}{=}1.44\times$, $\text{ECM}_{\mathrm{V}}{=}2.81\times$)} \\
\textbf{Method} & \textbf{P@4} & \textbf{V@4} & \textbf{ZV@4} & \textbf{SHV} & \textbf{HV$_3$} & \textbf{HV$_{\mathrm{full}}$} & \textbf{$|$PF$|$} & \textbf{P@4} & \textbf{V@4} & \textbf{ZV@4} & \textbf{SHV} & \textbf{HV$_3$} & \textbf{HV$_{\mathrm{full}}$} & \textbf{$|$PF$|$} \\
\midrule
\texttt{greedy\_default\_k1} & .533 & .533 & .533 & .284 & .288 & .288 & 1.0 & .360 & .360 & .360 & .130 & .133 & .133 & 1.0 \\
\texttt{ose\_k4} ($\tau{=}0.35$) & .700 & .533 & .527 & .373 & .381 & .381 & 1.0 & .587 & .467 & .407 & .274 & .279 & .279 & 1.0 \\
\texttt{ose\_tuned\_k4} & .700 & .553 & .553 & .387 & .387 & .387 & 1.0 & .593 & .487 & .500 & .289 & .299 & .299 & 1.0 \\
\texttt{remdm\_k4} & .667 & .560 & .560 & .373 & .376 & .376 & 1.0 & .607 & .473 & .480 & .287 & .293 & .293 & 1.0 \\
\texttt{eb\_sampler\_k4} & .627 & .547 & .553 & .343 & .348 & .348 & 1.0 & .580 & .500 & .507 & .290 & .292 & .292 & 1.0 \\
\texttt{random\_bank\_k4} & .673 & .573 & .567 & .386 & .392 & .392 & 1.0 & .653 & .453 & .467 & .296 & .303 & .303 & 1.0 \\
\texttt{topk\_indiv\_k4} & .667 & .540 & .533 & .360 & .364 & .364 & 1.0 & .593 & .527 & .507 & .313 & .320 & .320 & 1.0 \\
\texttt{antithetic\_k4} & .727 & .573 & .587 & .417 & .422 & .422 & 1.0 & .580 & .507 & .500 & .294 & .298 & .298 & 1.0 \\
\texttt{greedy\_submod\_k4} & .727 & .580 & .587 & .422 & .425 & .425 & 1.0 & \textbf{.673} & \textbf{.540} & \textbf{.567} & \textbf{.364} & .367 & .367 & 1.0 \\
\texttt{dpp\_k4} & .713 & .587 & .600 & .419 & .424 & .424 & 1.0 & .667 & \textbf{.540} & .527 & .360 & .363 & .363 & 1.0 \\
\texttt{so\_evoteam\_k4} & .700 & .567 & .573 & .397 & .402 & .402 & 1.0 & .633 & .513 & .513 & .325 & .329 & .329 & 1.0 \\
\texttt{scalarized\_sweep} & .700 & .587 & .587 & .411 & .449 & .449 & 4.6 & .647 & .520 & .527 & .336 & .365 & .382 & 4.2 \\
\texttt{random\_pareto} & .687 & .560 & .553 & .385 & .446 & .447 & 4.8 & .647 & .513 & .520 & .332 & \textbf{.379} & .407 & 4.8 \\
\midrule
\texttt{mo\_v1\_legacy} & .693 & .593 & .600 & .411 & .428 & \textbf{.506} & 17.0 & .647 & .493 & .507 & .319 & .352 & \textbf{.427} & 15.6 \\
\texttt{mo\_wo\_f3} & .700 & .587 & .587 & .411 & .449 & .449 & 7.0 & .647 & .527 & .533 & .341 & .369 & .399 & 7.8 \\
\texttt{exact\_pf\_k4\_knee} & .720 & .600 & .587 & .432 & \textbf{.480} & .499 & 20.0 & .653 & .513 & .500 & .335 & .354 & .414 & 18.6 \\
\texttt{mo\_evoteam\_knee} & .720 & .600 & .587 & .432 & .472 & .499 & 19.6 & .653 & .513 & .500 & .335 & .354 & .414 & 18.5 \\
\texttt{mo\_evoteam\_cov} & \textbf{.737} & \textbf{.620} & \textbf{.613} & \textbf{.457} & .464 & .464 & 1.0 & .667 & .520 & .500 & .347 & .350 & .350 & 1.0 \\
\texttt{mo\_unified\_cv} & .693 & .567 & .567 & .393 & .424 & .497 & 19.4 & .640 & .520 & .513 & .333 & .356 & .423 & 22.8 \\
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[t]
    \centering
    \includegraphics[width=0.98\textwidth]{figures/fig3_convergence_scaling.pdf}
    \caption{(a) Anytime train 2D hypervolume vs.\ unique candidate evaluations on non-enumerable $M{=}48$ (Split 0): NSGA-II converges strictly faster and higher than matched-budget \textsc{Random-Pareto} on both FP16 backbones. (b) Cardinality-matched fair 3-point test $\mathrm{HV}_3$ under non-overlapping 5-fold CV ($M{=}48$).}
    \label{fig:convergence}
\end{figure*}

\subsection{Untouched Confirmatory Set, Transfer, and Precision Audit}
Table~\ref{tab:conf_and_prec} and Figure~\ref{fig:transfer} report our three strictest external-validity checks:
\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]
    \item \textbf{Untouched confirmatory test set ($N{=}150$/model, $0\%$ overlap, $M{=}48$ FP16):} Dev-to-confirmatory policy rank correlation is extraordinarily high ($\rho{=}0.952$ LLaDA, $0.943$ Dream; $p{<}10^{-10}$). On \emph{both} backbones, \MO{} significantly outperforms \OSE{}-$K4$ on \emph{both} metrics (LLaDA: $+8.0\,\mathrm{pp}$ $\mathrm{Pass}@4$ $p{=}0.0357$, $+10.7\,\mathrm{pp}$ $\mathrm{Vote}@4$ $p{=}0.0090$; Dream: $+8.7\,\mathrm{pp}$ $p{=}0.0470$, $+8.7\,\mathrm{pp}$ $p{=}0.0192$), beats \texttt{topk\_indiv} and \texttt{antithetic} on $\mathrm{Pass}@4$ ($p{\le}0.0352$), and on Dream achieves the \textbf{highest $\mathrm{Pass}@4$ ($0.720$) overall}, beating \OSE{}-Tuned ($p{=}0.0192$). On LLaDA, \MO{} beats \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$ on both metrics numerically ($0.773/0.660$ vs.\ $0.727/0.647$, $0.753/0.647$, $0.767/0.640$), while statistically tied with $k$-DPP and \textsc{GDiv}.
    \item \textbf{Zero-shot cross-model and LODO transfer ($M{=}48$ FP16):} Transfer succeeds in both directions: LLaDA$\to$Dream hits $0.660/0.507$ (beating \texttt{topk} $p{=}0.0127$, \texttt{antithetic} $p{=}0.0059$, \textsc{EB-Sampler} $p{=}0.0290$ on Pass and \OSE{}-Tuned $p{=}0.0385$ on Vote), and Dream$\to$LLaDA reaches \textbf{\#1 $\mathrm{Vote}@4$ ($0.600$)} (vs.\ $k$-DPP $0.540$, \textsc{GDiv} $0.547$, \OSE{}-$K4$ $0.533$). In leave-one-domain-out transfer, \MO{} dramatically beats $k$-DPP and \textsc{GDiv} on unseen \texttt{sudoku\_hard} on LLaDA ($0.860/0.800$ vs.\ $0.620/0.580$ and $0.320/0.320$), while trailing \OSE{}-$K4$ on unseen \texttt{countdown3} ($0.500/0.420$ vs.\ $0.680/0.500$).
    \item \textbf{FP16 vs.\ 4-bit NF4 precision audit ($N{=}150$/model):} Table~\ref{tab:conf_and_prec}(b) confirms strong policy-ranking stability ($\rho{=}0.941$ LLaDA, $0.854$ Dream; exact task-policy agreement $85.7\%/78.3\%$). Unquantized FP16 boosts Dream accuracy ($+3.5\,\mathrm{pp}$ overall, $+9.3\,\mathrm{pp}$ on Sudoku) and reduces Dream Sudoku invalid rate ($45.3\%{\to}38.4\%$), while preserving the \texttt{center\_out}$\cdot$\texttt{margin}$\cdot$\texttt{t0} inversion ($0.800$ vs.\ $0.000$ in FP16; $0.780$ vs.\ $0.000$ in NF4).
\end{itemize}

\begin{table}[t]
\centering
\caption{(a) Untouched confirmatory FP16 test set ($M{=}48$, $N{=}150$ brand-new prompts/model; $^*$ exact McNemar $p{<}0.05$ vs.\ \MO{}). (b) FP16 vs.\ 4-bit NF4 precision audit ($M{=}24$, $N{=}150$ shared tasks/model).}
\label{tab:conf_and_prec}
\scriptsize
\setlength{\tabcolsep}{2.7pt}
\begin{tabular}{@{}l c c | c c@{}}
\toprule
\multicolumn{5}{c}{\textbf{(a) Untouched Confirmatory Set (Pass@4 / Vote@4)}} \\
\textbf{Method} & \textbf{LLaDA P@4} & \textbf{LLaDA V@4} & \textbf{Dream P@4} & \textbf{Dream V@4} \\
\midrule
\texttt{ose\_k4} ($\tau{=}0.35$) & .693$^*$ & .553$^*$ & .633$^*$ & .460$^*$ \\
\texttt{ose\_tuned\_k4} & .727 & .647 & .633$^*$ & .547 \\
\texttt{remdm\_k4} & .753 & .647 & .673 & .547 \\
\texttt{eb\_sampler\_k4} & .767 & .640 & .667 & \textbf{.580} \\
\texttt{topk\_indiv} & .687$^*$ & .633 & .653$^*$ & \textbf{.580} \\
\texttt{antithetic} & .713$^*$ & .613 & .613$^*$ & .487 \\
\texttt{greedy\_submod} & \textbf{.773} & \textbf{.680} & .707 & .560 \\
\texttt{dpp} & \textbf{.773} & \textbf{.680} & .713 & .540 \\
\textbf{\MO{} (Knee)} & \textbf{.773} & .660 & \textbf{.720} & .547 \\
\midrule
\multicolumn{5}{c}{\textbf{(b) FP16 vs.\ 4-Bit NF4 Audit ($M{=}24$, $N{=}150$ Shared Tasks)}} \\
\textbf{Model} & \textbf{NF4 / FP16} & \textbf{Inv.\ NF4/FP16} & \textbf{Spearman $\rho$} & \textbf{Exact Agree} \\
\midrule
LLaDA-8B & .406 / .418 & .050 / .061 & \textbf{.941} ($p{<}10^{-10}$) & .857 \\
Dream-7B & .272 / .307 & .160 / .142 & \textbf{.854} ($p{<}10^{-10}$) & .783 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[t]
    \centering
    \includegraphics[width=0.98\textwidth]{figures/fig4_transfer_confirmatory.pdf}
    \caption{(a) Zero-shot cross-model transfer $\mathrm{Vote}@4$ ($M{=}48$ FP16, exact 95\% Wilson CIs, $N{=}150$ unique target tasks). (b) Untouched confirmatory test set ($N{=}150$ disjoint unseen prompts/model, $M{=}48$ FP16) including \OSE{}-Tuned, \textsc{ReMDM}-$K4$, and \textsc{EB-Sampler}-$K4$.}
    \label{fig:transfer}
\end{figure*}

\paragraph{Amortized NFE Break-Even.}
Stage-1 extraction costs $N_{\mathrm{tr}}{\times}M$ offline trajectories ($120{\times}24{=}2{,}880$ per $M{=}24$ split; $150{\times}48{=}7{,}200$ for $M{=}48$). At linear $\mathrm{ECM}_{\mathrm{Vote}}{=}2.81\times$ on Dream ($+7.24$ saved trajectories/query vs.\ \OSE{}), $M{=}24$ breaks even after ${\approx}398$ test queries---and has \emph{zero} target-model offline cost under zero-shot cross-model transfer.

% ==========================================================================
\section{Discussion and Limitations}
\label{sec:limitations}

We highlight five candid boundaries: (1) \textbf{Statistical parity vs.\ $k$-DPP / \textsc{GDiv}:} While \MO{} consistently dominates \OSE{}-$K4$, \texttt{topk\_indiv}, and \texttt{antithetic} and delivers competitive Pareto fronts matching \textsc{ReMDM}-$K4$ and \textsc{EB-Sampler}-$K4$, single-point in-model differences vs.\ $k$-DPP and \textsc{GDiv} are statistically indistinguishable at $N{=}150$. \MO{}'s distinctive value is unified multi-objective front recovery ($M{=}48, K{=}8$), exact Pareto equivalence at $8.2\times$--$8.9\times$ speedup, and strong zero-shot transfer (e.g., Dream$\to$LLaDA Vote $+6.0\,\mathrm{pp}$ vs.\ $k$-DPP; LLaDA LODO Sudoku $+24.0\,\mathrm{pp}$ vs.\ $k$-DPP). (2) \textbf{Finite-sample selection at $M{=}48$:} On Dream $M{=}48$, selecting from $|\mathrm{PF}|{\approx}23$ points at $N_{\mathrm{tr}}{=}120$ hurts test $\mathrm{Vote}@4$ ($0.475$), whereas $N_{\mathrm{tr}}{=}150$ on the confirmatory split lifts \MO{} to $0.720/0.547$; stronger archive pruning or regularization for large $M$ is promising future work. (3) \textbf{Domain scope:} \textsc{Countdown-3} still favors higher temperature under LODO; adding dynamic task-adaptive temperature selection would help. (4) \textbf{Precision:} All main results use unquantized FP16; \textsc{MaskCross} alone used 4-bit NF4. (5) \textbf{Backbone count:} We evaluate two distinct dLLM families (LLaDA, Dream); extending to block-diffusion (LLaDA2.0) and larger math/coding benchmarks remains open.

\section{Conclusion}
\label{sec:conclusion}

We introduced \MO{}, a decoupled evolutionary machine learning framework evolving transferable teams of factorized unmasking order policies for frozen dLLMs. Across $45{,}600$ unquantized FP16 rollouts, a $300$-task FP16-vs-NF4 audit, and $115$ \textsc{MaskCross} wrong-parent pairs, we characterize order sensitivity, cross-architecture inversions, \OSE{} temperature inversion, and wrong-answer collisions. Grounded by normalized submodular $\widetilde{\mathrm{SoftPass}}@K$, tie-unbiased $\mathrm{SmoothVote}@K$, and a plurality-vote collision bound, \MO{} recovers exact Pareto fronts at $8.2\times$--$8.9\times$ fewer evaluations, scales to $3.77{\times}10^8$ teams at $K{=}8$, significantly beats \OSE{}-$K4$ on both metrics across both models on an untouched confirmatory test set ($p{\le}0.047$), matches strong modern dLLM baselines (\textsc{ReMDM}, \textsc{EB-Sampler}, \OSE{}-Tuned), and transfers zero-shot between LLaDA-8B and Dream-7B.

\bibliographystyle{ACM-Reference-Format}
\bibliography{references}

\end{document}

exec
/bin/bash -lc 'cat PAPER_TABLES_V3_SUMMARY.md' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
# MO-EvoTeam v3 (GECCO 2027) — Final Verified Experimental Summary

## Bank `M24` — Non-Overlapping 5-Fold Unique CV (N=150, Zero Pseudo-Replication)
### `llada` (`K=4`, `Oracle=0.847`, `ECM Pass=1.39`, `ECM Vote=1.76`, `Evals={'mo_evoteam': 1300.9, 'random_pareto': 1300.6, 'scalarized_sweep': 1871.4}`)
| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `antithetic_k4` | 0.7267 | 0.5733 | 0.5867 | 0.4166 | 0.4218 | 0.4218 | 1.0 | [0.493, 0.650] |
| `dpp_k4` | 0.7133 | 0.5867 | 0.6000 | 0.4185 | 0.4236 | 0.4236 | 1.0 | [0.507, 0.662] |
| `eb_sampler_k4` | 0.6267 | 0.5467 | 0.5533 | 0.3426 | 0.3478 | 0.3478 | 1.0 | [0.467, 0.624] |
| `exact_pf_k4_cov` | 0.7400 | 0.6267 | 0.6200 | 0.4637 | 0.4718 | 0.4718 | 1.0 | [0.547, 0.700] |
| `exact_pf_k4_knee` | 0.7200 | 0.6000 | 0.5867 | 0.4320 | 0.4802 | 0.4991 | 20.0 | [0.520, 0.675] |
| `exact_pf_k4_vote` | 0.7267 | 0.5600 | 0.5600 | 0.4069 | 0.4111 | 0.4111 | 1.0 | [0.480, 0.637] |
| `greedy_default_k1` | 0.5333 | 0.5333 | 0.5333 | 0.2844 | 0.2876 | 0.2876 | 1.0 | [0.454, 0.611] |
| `greedy_submod_k4` | 0.7267 | 0.5800 | 0.5867 | 0.4215 | 0.4251 | 0.4251 | 1.0 | [0.500, 0.656] |
| `mo_evoteam_k4_cov` | 0.7373 | 0.6200 | 0.6133 | 0.4571 | 0.4640 | 0.4640 | 1.0 | — |
| `mo_evoteam_k4_knee` | 0.7200 | 0.6000 | 0.5867 | 0.4320 | 0.4720 | 0.4991 | 19.6 | [0.520, 0.675] |
| `mo_evoteam_k4_vote` | 0.7227 | 0.5613 | 0.5613 | 0.4057 | 0.4104 | 0.4104 | 1.0 | [0.480, 0.637] |
| `mo_memetic_k4_knee` | 0.7200 | 0.6000 | 0.5867 | 0.4320 | 0.4802 | 0.4991 | 20.0 | [0.520, 0.675] |
| `mo_unified_cv_k4_knee` | 0.6933 | 0.5667 | 0.5667 | 0.3929 | 0.4240 | 0.4973 | 19.4 | [0.487, 0.643] |
| `mo_v1_legacy_k4_knee` | 0.6933 | 0.5933 | 0.6000 | 0.4114 | 0.4282 | 0.5060 | 17.0 | [0.513, 0.669] |
| `mo_wo_f3_k4_knee` | 0.7000 | 0.5867 | 0.5867 | 0.4107 | 0.4489 | 0.4489 | 7.0 | [0.507, 0.662] |
| `ose_k4` | 0.7000 | 0.5333 | 0.5267 | 0.3733 | 0.3809 | 0.3809 | 1.0 | [0.454, 0.611] |
| `ose_t10` | 0.6533 | 0.5667 | 0.5667 | 0.3702 | 0.3771 | 0.3771 | 1.0 | [0.487, 0.643] |
| `ose_t20` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
| `ose_t50` | 0.6200 | 0.4600 | 0.4667 | 0.2852 | 0.2900 | 0.2900 | 1.0 | [0.382, 0.540] |
| `ose_tuned_k4` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
| `random_bank_k4` | 0.6733 | 0.5733 | 0.5667 | 0.3860 | 0.3918 | 0.3918 | 1.0 | [0.493, 0.650] |
| `random_pareto_k4_knee` | 0.6867 | 0.5600 | 0.5533 | 0.3845 | 0.4462 | 0.4469 | 4.8 | [0.480, 0.637] |
| `remdm_k4` | 0.6667 | 0.5600 | 0.5600 | 0.3733 | 0.3758 | 0.3758 | 1.0 | [0.480, 0.637] |
| `scalarized_sweep_k4_knee` | 0.7000 | 0.5867 | 0.5867 | 0.4107 | 0.4489 | 0.4489 | 4.6 | [0.507, 0.662] |
| `so_evoteam_k4` | 0.7000 | 0.5667 | 0.5733 | 0.3967 | 0.4024 | 0.4024 | 1.0 | [0.487, 0.643] |
| `topk_indiv_k4` | 0.6667 | 0.5400 | 0.5333 | 0.3600 | 0.3636 | 0.3636 | 1.0 | [0.460, 0.618] |

**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.6038`, `sw: HV3 p=0.4145`, `dpp: HV3 p=0.9925`, `gdiv: HV3 p=0.9006`, `ose: HV3 p=0.1636`

### `dream` (`K=4`, `Oracle=0.813`, `ECM Pass=1.44`, `ECM Vote=2.81`, `Evals={'mo_evoteam': 1189.0, 'random_pareto': 1188.6, 'scalarized_sweep': 1765.8}`)
| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `antithetic_k4` | 0.5800 | 0.5067 | 0.5000 | 0.2939 | 0.2980 | 0.2980 | 1.0 | [0.427, 0.586] |
| `dpp_k4` | 0.6667 | 0.5400 | 0.5267 | 0.3600 | 0.3629 | 0.3629 | 1.0 | [0.460, 0.618] |
| `eb_sampler_k4` | 0.5800 | 0.5000 | 0.5067 | 0.2900 | 0.2920 | 0.2920 | 1.0 | [0.421, 0.579] |
| `exact_pf_k4_cov` | 0.6667 | 0.5200 | 0.5000 | 0.3467 | 0.3500 | 0.3500 | 1.0 | [0.441, 0.598] |
| `exact_pf_k4_knee` | 0.6533 | 0.5133 | 0.5000 | 0.3354 | 0.3542 | 0.4138 | 18.6 | [0.434, 0.592] |
| `exact_pf_k4_vote` | 0.6467 | 0.5200 | 0.5200 | 0.3363 | 0.3402 | 0.3402 | 1.0 | [0.441, 0.598] |
| `greedy_default_k1` | 0.3600 | 0.3600 | 0.3600 | 0.1296 | 0.1329 | 0.1329 | 1.0 | [0.288, 0.439] |
| `greedy_submod_k4` | 0.6733 | 0.5400 | 0.5667 | 0.3636 | 0.3673 | 0.3673 | 1.0 | [0.460, 0.618] |
| `mo_evoteam_k4_cov` | 0.6667 | 0.5200 | 0.5000 | 0.3467 | 0.3500 | 0.3500 | 1.0 | — |
| `mo_evoteam_k4_knee` | 0.6533 | 0.5133 | 0.5000 | 0.3354 | 0.3542 | 0.4138 | 18.5 | [0.434, 0.592] |
| `mo_evoteam_k4_vote` | 0.6453 | 0.5200 | 0.5227 | 0.3356 | 0.3394 | 0.3394 | 1.0 | [0.441, 0.598] |
| `mo_memetic_k4_knee` | 0.6533 | 0.5133 | 0.5000 | 0.3354 | 0.3542 | 0.4138 | 18.6 | [0.434, 0.592] |
| `mo_unified_cv_k4_knee` | 0.6400 | 0.5200 | 0.5133 | 0.3328 | 0.3562 | 0.4227 | 22.8 | [0.441, 0.598] |
| `mo_v1_legacy_k4_knee` | 0.6467 | 0.4933 | 0.5067 | 0.3190 | 0.3520 | 0.4269 | 15.6 | [0.414, 0.573] |
| `mo_wo_f3_k4_knee` | 0.6467 | 0.5267 | 0.5333 | 0.3406 | 0.3693 | 0.3989 | 7.8 | [0.447, 0.605] |
| `ose_k4` | 0.5867 | 0.4667 | 0.4067 | 0.2738 | 0.2791 | 0.2791 | 1.0 | [0.389, 0.546] |
| `ose_t10` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
| `ose_t20` | 0.5600 | 0.4133 | 0.4000 | 0.2315 | 0.2333 | 0.2333 | 1.0 | [0.338, 0.493] |
| `ose_t50` | 0.4800 | 0.3400 | 0.3400 | 0.1632 | 0.1636 | 0.1636 | 1.0 | [0.269, 0.419] |
| `ose_tuned_k4` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
| `random_bank_k4` | 0.6533 | 0.4533 | 0.4667 | 0.2962 | 0.3029 | 0.3029 | 1.0 | [0.376, 0.533] |
| `random_pareto_k4_knee` | 0.6467 | 0.5133 | 0.5200 | 0.3320 | 0.3791 | 0.4071 | 4.8 | [0.434, 0.592] |
| `remdm_k4` | 0.6067 | 0.4733 | 0.4800 | 0.2872 | 0.2929 | 0.2929 | 1.0 | [0.395, 0.553] |
| `scalarized_sweep_k4_knee` | 0.6467 | 0.5200 | 0.5267 | 0.3363 | 0.3653 | 0.3824 | 4.2 | [0.441, 0.598] |
| `so_evoteam_k4` | 0.6333 | 0.5133 | 0.5133 | 0.3251 | 0.3293 | 0.3293 | 1.0 | [0.434, 0.592] |
| `topk_indiv_k4` | 0.5933 | 0.5267 | 0.5067 | 0.3125 | 0.3202 | 0.3202 | 1.0 | [0.447, 0.605] |

**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.6642`, `sw: HV3 p=0.5651`, `dpp: HV3 p=0.6889`, `gdiv: HV3 p=0.7248`, `ose: HV3 p=0.4292`

## Bank `M48` — Non-Overlapping 5-Fold Unique CV (N=150, Zero Pseudo-Replication)
### `llada` (`K=4`, `Oracle=0.873`, `ECM Pass=1.47`, `ECM Vote=2.65`, `Evals={'mo_evoteam': 1856.9, 'random_pareto': 1856.4, 'scalarized_sweep': 2795.8}`)
| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `antithetic_k4` | 0.7000 | 0.5600 | 0.5600 | 0.3920 | 0.3956 | 0.3956 | 1.0 | [0.480, 0.637] |
| `dpp_k4` | 0.7667 | 0.5733 | 0.5800 | 0.4396 | 0.4433 | 0.4433 | 1.0 | [0.493, 0.650] |
| `eb_sampler_k4` | 0.6267 | 0.5467 | 0.5533 | 0.3426 | 0.3478 | 0.3478 | 1.0 | [0.467, 0.624] |
| `greedy_default_k1` | 0.5333 | 0.5333 | 0.5333 | 0.2844 | 0.2876 | 0.2876 | 1.0 | [0.454, 0.611] |
| `greedy_submod_k4` | 0.7200 | 0.5600 | 0.5267 | 0.4032 | 0.4051 | 0.4051 | 1.0 | [0.480, 0.637] |
| `mo_evoteam_k4_cov` | 0.7400 | 0.5840 | 0.5973 | 0.4322 | 0.4363 | 0.4363 | 1.0 | — |
| `mo_evoteam_k4_knee` | 0.7267 | 0.5907 | 0.5907 | 0.4292 | 0.4432 | 0.5124 | 18.5 | [0.507, 0.662] |
| `mo_evoteam_k4_vote` | 0.7200 | 0.5893 | 0.5960 | 0.4243 | 0.4286 | 0.4286 | 1.0 | [0.500, 0.656] |
| `mo_memetic_k4_knee` | 0.7267 | 0.5867 | 0.5867 | 0.4263 | 0.4373 | 0.5133 | 19.2 | [0.507, 0.662] |
| `mo_unified_cv_k4_knee` | 0.7200 | 0.6133 | 0.6267 | 0.4416 | 0.4616 | 0.5113 | 16.2 | [0.533, 0.688] |
| `mo_v1_legacy_k4_knee` | 0.7200 | 0.5867 | 0.6000 | 0.4224 | 0.4562 | 0.4907 | 14.0 | [0.507, 0.662] |
| `mo_wo_f3_k4_knee` | 0.7000 | 0.5867 | 0.5800 | 0.4107 | 0.4504 | 0.4769 | 8.4 | [0.507, 0.662] |
| `ose_k4` | 0.7000 | 0.5333 | 0.5267 | 0.3733 | 0.3809 | 0.3809 | 1.0 | [0.454, 0.611] |
| `ose_t10` | 0.6533 | 0.5667 | 0.5667 | 0.3702 | 0.3771 | 0.3771 | 1.0 | [0.487, 0.643] |
| `ose_t20` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
| `ose_t50` | 0.6200 | 0.4600 | 0.4667 | 0.2852 | 0.2900 | 0.2900 | 1.0 | [0.382, 0.540] |
| `ose_tuned_k4` | 0.7000 | 0.5533 | 0.5533 | 0.3873 | 0.3869 | 0.3869 | 1.0 | [0.473, 0.631] |
| `random_bank_k4` | 0.6533 | 0.5467 | 0.5400 | 0.3572 | 0.3767 | 0.3767 | 1.0 | [0.467, 0.624] |
| `random_pareto_k4_knee` | 0.6933 | 0.5933 | 0.5867 | 0.4114 | 0.4856 | 0.5020 | 4.6 | [0.513, 0.669] |
| `remdm_k4` | 0.6667 | 0.5600 | 0.5600 | 0.3733 | 0.3758 | 0.3758 | 1.0 | [0.480, 0.637] |
| `scalarized_sweep_k4_knee` | 0.7000 | 0.5667 | 0.5667 | 0.3967 | 0.4458 | 0.4676 | 5.8 | [0.487, 0.643] |
| `so_evoteam_k4` | 0.7000 | 0.5667 | 0.5800 | 0.3967 | 0.4009 | 0.4009 | 1.0 | [0.487, 0.643] |
| `topk_indiv_k4` | 0.6667 | 0.5400 | 0.5333 | 0.3600 | 0.3636 | 0.3636 | 1.0 | [0.460, 0.618] |

**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.5135`, `sw: HV3 p=0.8280`, `dpp: HV3 p=0.5623`, `gdiv: HV3 p=0.3079`, `ose: HV3 p=0.0972`

### `dream` (`K=4`, `Oracle=0.920`, `ECM Pass=1.29`, `ECM Vote=1.54`, `Evals={'mo_evoteam': 1854.6, 'random_pareto': 1854.2, 'scalarized_sweep': 2784.2}`)
| Method | `Pass@4` | `Vote@4` | `Z-Vote@4` | `SHV` | Fair `HV3` | `HV Full` | `|PF|` | Wilson 95% CI (Vote) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `antithetic_k4` | 0.5600 | 0.4733 | 0.4733 | 0.2651 | 0.2680 | 0.2680 | 1.0 | [0.395, 0.553] |
| `dpp_k4` | 0.6667 | 0.5267 | 0.5133 | 0.3511 | 0.3553 | 0.3553 | 1.0 | [0.447, 0.605] |
| `eb_sampler_k4` | 0.5800 | 0.5000 | 0.5067 | 0.2900 | 0.2920 | 0.2920 | 1.0 | [0.421, 0.579] |
| `greedy_default_k1` | 0.3600 | 0.3600 | 0.3600 | 0.1296 | 0.1329 | 0.1329 | 1.0 | [0.288, 0.439] |
| `greedy_submod_k4` | 0.6800 | 0.4933 | 0.4867 | 0.3355 | 0.3371 | 0.3371 | 1.0 | [0.414, 0.573] |
| `mo_evoteam_k4_cov` | 0.6347 | 0.4707 | 0.4693 | 0.2987 | 0.3011 | 0.3011 | 1.0 | — |
| `mo_evoteam_k4_knee` | 0.6373 | 0.4747 | 0.4760 | 0.3025 | 0.3162 | 0.4111 | 22.8 | [0.395, 0.553] |
| `mo_evoteam_k4_vote` | 0.6280 | 0.4773 | 0.4840 | 0.2998 | 0.3016 | 0.3016 | 1.0 | [0.402, 0.559] |
| `mo_memetic_k4_knee` | 0.6333 | 0.4733 | 0.4733 | 0.2998 | 0.3180 | 0.4138 | 24.2 | [0.395, 0.553] |
| `mo_unified_cv_k4_knee` | 0.6400 | 0.4667 | 0.4667 | 0.2987 | 0.3211 | 0.3962 | 22.8 | [0.389, 0.546] |
| `mo_v1_legacy_k4_knee` | 0.6133 | 0.5000 | 0.5067 | 0.3067 | 0.3769 | 0.4100 | 17.8 | [0.421, 0.579] |
| `mo_wo_f3_k4_knee` | 0.6200 | 0.4667 | 0.4600 | 0.2893 | 0.3233 | 0.3587 | 9.2 | [0.389, 0.546] |
| `ose_k4` | 0.5867 | 0.4667 | 0.4067 | 0.2738 | 0.2791 | 0.2791 | 1.0 | [0.389, 0.546] |
| `ose_t10` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
| `ose_t20` | 0.5600 | 0.4133 | 0.4000 | 0.2315 | 0.2333 | 0.2333 | 1.0 | [0.338, 0.493] |
| `ose_t50` | 0.4800 | 0.3400 | 0.3400 | 0.1632 | 0.1636 | 0.1636 | 1.0 | [0.269, 0.419] |
| `ose_tuned_k4` | 0.5933 | 0.4867 | 0.5000 | 0.2888 | 0.2989 | 0.2989 | 1.0 | [0.408, 0.566] |
| `random_bank_k4` | 0.5000 | 0.3933 | 0.3733 | 0.1967 | 0.2100 | 0.2100 | 1.0 | [0.319, 0.473] |
| `random_pareto_k4_knee` | 0.6600 | 0.5067 | 0.5267 | 0.3344 | 0.3476 | 0.3836 | 5.2 | [0.427, 0.586] |
| `remdm_k4` | 0.6067 | 0.4733 | 0.4800 | 0.2872 | 0.2929 | 0.2929 | 1.0 | [0.395, 0.553] |
| `scalarized_sweep_k4_knee` | 0.6200 | 0.4733 | 0.4867 | 0.2935 | 0.3424 | 0.3440 | 5.0 | [0.395, 0.553] |
| `so_evoteam_k4` | 0.6133 | 0.4667 | 0.4600 | 0.2862 | 0.2876 | 0.2876 | 1.0 | [0.389, 0.546] |
| `topk_indiv_k4` | 0.5933 | 0.5400 | 0.5333 | 0.3204 | 0.3262 | 0.3262 | 1.0 | [0.460, 0.618] |

**Nadeau–Bengio Corrected 10-Split `t`-test (`MO-Knee` vs):** `rp: HV3 p=0.6776`, `sw: HV3 p=0.6789`, `dpp: HV3 p=0.7451`, `gdiv: HV3 p=0.5449`, `ose: HV3 p=0.4393`

## Untouched Confirmatory Held-Out Test Set (0% Prompt Overlap with Dev!)
### `llada` (`N_conf = 150`, `inner-CV alpha_w = 0.0`)
| Method | `Pass@4` | `Vote@4` | McNemar `p` vs `MO-Knee` (P / V) |
|---|---:|---:|---:|
| `mo_evoteam_knee` | 0.7733 | 0.6600 | — |
| `mo_unified_cv` | 0.7733 | 0.6600 | 1.0000 / 1.0000 |
| `dpp` | 0.7733 | 0.6800 | 1.0000 / 0.5078 |
| `greedy_submod` | 0.7733 | 0.6800 | 1.0000 / 0.5078 |
| `topk_indiv` | 0.6867 | 0.6333 | 0.0002 / 0.3438 |
| `antithetic` | 0.7133 | 0.6133 | 0.0352 / 0.1185 |
| `ose_k4` | 0.6933 | 0.5533 | 0.0357 / 0.0090 |
| `ose_tuned_k4` | 0.7267 | 0.6467 | 0.1435 / 0.8388 |
| `remdm_k4` | 0.7533 | 0.6467 | 0.6636 / 0.8318 |
| `eb_sampler_k4` | 0.7667 | 0.6400 | 1.0000 / 0.6776 |

### `dream` (`N_conf = 150`, `inner-CV alpha_w = 0.35`)
| Method | `Pass@4` | `Vote@4` | McNemar `p` vs `MO-Knee` (P / V) |
|---|---:|---:|---:|
| `mo_evoteam_knee` | 0.7200 | 0.5467 | — |
| `mo_unified_cv` | 0.7200 | 0.5467 | 1.0000 / 1.0000 |
| `dpp` | 0.7133 | 0.5400 | 1.0000 / 1.0000 |
| `greedy_submod` | 0.7067 | 0.5600 | 0.8318 / 0.8238 |
| `topk_indiv` | 0.6533 | 0.5800 | 0.0213 / 0.3323 |
| `antithetic` | 0.6133 | 0.4867 | 0.0052 / 0.0636 |
| `ose_k4` | 0.6333 | 0.4600 | 0.0470 / 0.0192 |
| `ose_tuned_k4` | 0.6333 | 0.5467 | 0.0192 / 1.0000 |
| `remdm_k4` | 0.6733 | 0.5467 | 0.2100 / 1.0000 |
| `eb_sampler_k4` | 0.6667 | 0.5800 | 0.1516 / 0.3833 |

## Precision-Robustness Audit (`4-bit NF4` vs Unquantized High-Precision)
- **`llada` (`N=150`):** NF4 mean `0.4058` vs FP16 `0.4175` | inv `0.05` vs `0.0608` | Spearman `ρ=0.9405` (`p=0.0`) | exact_agree `0.8567` | `center_out·margin·t0`: `0.52` vs `0.5467`
  - `sudoku_hard` (`N=50`): NF4 `0.4992` vs FP16 `0.5275` | inv `0.1425` vs `0.1767` | `ρ=0.9268` | `center_out·margin·t0`: `0.78` vs `0.8`
  - `countdown3` (`N=50`): NF4 `0.305` vs FP16 `0.295` | inv `0.0067` vs `0.005` | `ρ=0.4774` | `center_out·margin·t0`: `0.34` vs `0.32`
  - `gsm8k` (`N=50`): NF4 `0.4133` vs FP16 `0.43` | inv `0.0008` vs `0.0008` | `ρ=0.812` | `center_out·margin·t0`: `0.44` vs `0.52`
- **`dream` (`N=150`):** NF4 mean `0.2717` vs FP16 `0.3069` | inv `0.1603` vs `0.1422` | Spearman `ρ=0.8541` (`p=0.0`) | exact_agree `0.7825` | `center_out·margin·t0`: `0.1667` vs `0.14`
  - `sudoku_hard` (`N=50`): NF4 `0.3325` vs FP16 `0.425` | inv `0.4525` vs `0.3842` | `ρ=0.8635` | `center_out·margin·t0`: `0.0` vs `0.0`
  - `countdown3` (`N=50`): NF4 `0.2067` vs FP16 `0.145` | inv `0.0183` vs `0.0358` | `ρ=0.2831` | `center_out·margin·t0`: `0.18` vs `0.14`
  - `gsm8k` (`N=50`): NF4 `0.2758` vs FP16 `0.3508` | inv `0.01` vs `0.0067` | `ρ=0.5716` | `center_out·margin·t0`: `0.32` vs `0.28`

exec
/bin/bash -lc 'cat references.bib' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
% Verified bibliography for MO-EvoTeam-dLLM (GECCO 2027)
% Audited against live arXiv API, OpenAlex, and Crossref on 2026-12-28.
% 36 verified entries: 25 peer-reviewed (69.4%), 11 arXiv preprints (30.6%).

% =====================================================================
% Pillar 1: Masked Diffusion Language Models
% =====================================================================

@inproceedings{austin2021d3pm,
  title     = {Structured Denoising Diffusion Models in Discrete State-Spaces},
  author    = {Austin, Jacob and Johnson, Daniel D. and Ho, Jonathan and Tarlow, Daniel and van den Berg, Rianne},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2021},
  eprint    = {2107.03006},
  archivePrefix = {arXiv},
  url       = {https://proceedings.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html}
}

@inproceedings{lou2024sedd,
  title     = {Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution},
  author    = {Lou, Aaron and Meng, Chenlin and Ermon, Stefano},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {235},
  year      = {2024},
  eprint    = {2310.16834},
  archivePrefix = {arXiv},
  note      = {Oral presentation},
  url       = {https://proceedings.mlr.press/v235/lou24a.html}
}

@inproceedings{sahoo2024mdlm,
  title     = {Simple and Effective Masked Diffusion Language Models},
  author    = {Sahoo, Subham Sekhar and Arriola, Marianne and Schiff, Yair and Gokaslan, Aaron and Marroquin, Edgar and Chiu, Justin T. and Rush, Alexander and Kuleshov, Volodymyr},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024},
  eprint    = {2406.07524},
  archivePrefix = {arXiv}
}

@inproceedings{shi2024md4,
  title     = {Simplified and Generalized Masked Diffusion for Discrete Data},
  author    = {Shi, Jiaxin and Han, Kehang and Wang, Zhe and Doucet, Arnaud and Titsias, Michalis K.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024},
  eprint    = {2406.04329},
  archivePrefix = {arXiv}
}

@inproceedings{nie2025llada,
  title     = {Large Language Diffusion Models},
  author    = {Nie, Shen and Zhu, Fengqi and You, Zebin and Zhang, Xiaolu and Ou, Jingyang and Hu, Jun and Zhou, Jun and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  doi       = {10.52202/085713-1689},
  eprint    = {2502.09992},
  archivePrefix = {arXiv}
}

@inproceedings{zhu2026llada15,
  title     = {{LLaDA} 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models},
  author    = {Zhu, Fengqi and Wang, Rongzhen and Nie, Shen and Zhang, Xiaolu and Wu, Chunwei and Hu, Jun and Zhou, Jun and Chen, Jianfei and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
  booktitle = {Proceedings of the Association for Computational Linguistics (ACL)},
  year      = {2026},
  doi       = {10.18653/v1/2026.acl-long.524},
  eprint    = {2505.19223},
  archivePrefix = {arXiv}
}

@misc{bie2025llada2,
  title     = {{LLaDA2.0}: Scaling Up Diffusion Language Models to {100B}},
  author    = {Bie, Tiwei and Cao, Maosong and Chen, Kun and Du, Lun and Gong, Mingliang and Gong, Zhuochen and Gu, Yanmei and Hu, Jiaqi and Huang, Zenan and Lan, Zhenzhong and Li, Chengxi and Li, Chongxuan and Li, Jianguo and Li, Zehuan and Liu, Huabin and Liu, Lin and Lu, Guoshan and Lu, Xiaocheng and Ma, Yuxin and Tan, Jianfeng and Wei, Lanning and Wen, Ji-Rong and Xing, Yipeng and Zhang, Xiaolu and Zhao, Junbo and Zheng, Da and Zhou, Jun and Zhou, Junlin and Zhou, Zhanchao and Zhu, Liwang and Zhuang, Yihong},
  year      = {2025},
  eprint    = {2512.15745},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

@misc{ye2025dream,
  title     = {Dream {7B}: Diffusion Large Language Models},
  author    = {Ye, Jiacheng and Xie, Zhihui and Zheng, Lin and Gao, Jiahui and Wu, Zirui and Jiang, Xin and Li, Zhenguo and Kong, Lingpeng},
  year      = {2025},
  eprint    = {2508.15487},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

% =====================================================================
% Pillar 2: Unmasking Order, Remasking & Decoding Control in dLLMs
% =====================================================================

@misc{peng2025p2,
  title     = {Path Planning for Masked Diffusion Model Sampling},
  author    = {Peng, Fred Zhangzhi and Bezemek, Zachary and Patel, Sawan and Rector-Brooks, Jarrid and Yao, Sherwood and Bose, Avishek Joey and Tong, Alexander and Chatterjee, Pranam},
  year      = {2025},
  eprint    = {2502.03540},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}

@inproceedings{wang2025remdm,
  title     = {Remasking Discrete Diffusion Models with Inference-Time Scaling},
  author    = {Wang, Guanghan and Schiff, Yair and Sahoo, Subham Sekhar and Kuleshov, Volodymyr},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  eprint    = {2503.00307},
  archivePrefix = {arXiv}
}

@inproceedings{wu2026fastdllm,
  title     = {Fast-{dLLM}: Training-free Acceleration of Diffusion {LLM} by Enabling {KV} Cache and Parallel Decoding},
  author    = {Wu, Chengyue and Zhang, Hao and Xue, Shuchen and Liu, Zhijian and Diao, Shizhe and Zhu, Ligeng and Luo, Ping and Han, Song and Xie, Enze},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2505.22618},
  archivePrefix = {arXiv}
}

@inproceedings{benhamu2025ebsampler,
  title     = {Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking},
  author    = {Ben-Hamu, Heli and Gat, Itai and Severo, Daniel and Nolte, Niklas and Karrer, Brian},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
  doi       = {10.52202/085713-1874},
  eprint    = {2505.24857},
  archivePrefix = {arXiv}
}

@inproceedings{jazbec2026unmaskpolicy,
  title     = {Learning Unmasking Policies for Diffusion Language Models},
  author    = {Jazbec, Metod and Olausson, Theo X. and B{\'e}thune, Louis and Ablin, Pierre and Kirchhof, Michael and Monteiro, Jo{\~a}o and Turrisi, Victor and Ramapuram, Jason and Cuturi, Marco},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year      = {2026},
  note      = {Oral spotlight},
  eprint    = {2512.09106},
  archivePrefix = {arXiv}
}

@misc{aman2026logicdiff,
  title     = {{LogicDiff}: Logic-Guided Denoising Improves Zero-Shot Reasoning in Masked Diffusion Language Models},
  author    = {Aman, Shaik},
  year      = {2026},
  eprint    = {2603.26771},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

@misc{kasa2026fastdllmpp,
  title     = {Fast-{dLLM++}: Fr{\'e}chet Profile Decoding for Faster Diffusion {LLM} Inference},
  author    = {Kasa, Siva Rajesh and Dai, Yasong and Negi, Sumit and Li, Hongdong},
  year      = {2026},
  eprint    = {2606.02955},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

@misc{zuo2026freqremask,
  title     = {Test-Time Scaling for Diffusion Language Models with Frequency-Aware Remasking},
  author    = {Zuo, Bowen and Yu, Yue and Zhou, Dongruo and Zhu, Yinglun},
  year      = {2026},
  eprint    = {2611.10486},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}

@misc{shibaev2026remarl,
  title     = {{ReMaRL}: Learning to Unmask and Remask in Frozen Diffusion Language Models},
  author    = {Shibaev, Egor and Biktimirov, Danila and Klimov, Ivan and Makoian, Artem and Meshchaninov, Viacheslav and Vetrov, Dmitry},
  year      = {2026},
  eprint    = {2611.22576},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}

% =====================================================================
% Pillar 3: Test-Time Scaling, Correlated Sampling & Diffusion Search
% =====================================================================

@inproceedings{wang2023selfconsistency,
  title     = {Self-Consistency Improves Chain of Thought Reasoning in Language Models},
  author    = {Wang, Xuezhi and Wei, Jason and Schuurmans, Dale and Le, Quoc and Chi, Ed and Narang, Sharan and Chowdhery, Aakanksha and Zhou, Denny},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2203.11171},
  archivePrefix = {arXiv},
  url       = {https://openreview.net/forum?id=1PL1NIMMrw}
}

@misc{brown2024monkeys,
  title     = {Large Language Monkeys: Scaling Inference Compute with Repeated Sampling},
  author    = {Brown, Bradley and Juravsky, Jordan and Ehrlich, Ryan and Clark, Ronald and Le, Quoc V. and R{\'e}, Christopher and Mirhoseini, Azalia},
  year      = {2024},
  eprint    = {2407.21787},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}

@inproceedings{snell2025testtime,
  title     = {Scaling {LLM} Test-Time Compute Optimally can be More Effective than Scaling Model Parameters},
  author    = {Snell, Charlie and Lee, Jaehoon and Xu, Kelvin and Kumar, Aviral},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2408.03314},
  archivePrefix = {arXiv},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html}
}

@inproceedings{misaki2026unmaskfork,
  title     = {{UnMaskFork}: Test-Time Scaling for Masked Diffusion via Deterministic Action Branching},
  author    = {Misaki, Kou and Akiba, Takuya},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {306},
  year      = {2026},
  eprint    = {2602.04344},
  archivePrefix = {arXiv},
  url       = {https://proceedings.mlr.press/v306/misaki26a.html}
}

@inproceedings{miles2026stitching,
  title     = {Test-Time Scaling with Diffusion Language Models via Reward-Guided Stitching},
  author    = {Miles, Roy and Toker, Aysim and Oncescu, Andreea-Maria and Deng, Jiankang and Elezi, Ismail},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2602.22871},
  archivePrefix = {arXiv}
}

@misc{li2026quasimotto,
  title     = {{QuasiMoTTo}: Quasi-{Monte Carlo} Test-Time Scaling},
  author    = {Li, Michael Y. and Zhan, Anthony and Gandhi, Kanishk and Goodman, Noah D. and Fox, Emily B.},
  year      = {2026},
  eprint    = {2607.01179},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}

@misc{sun2026evodecoding,
  title     = {Escaping Confidence Trap: Evolutionary Decoding for Mathematical Reasoning in Diffusion {LLMs}},
  author    = {Sun, Zhenhong and Zhao, Hanqing and Bian, Yatao and Tu, Rongcheng and Xie, Liuyue and Zhang, Xu and Wang, Jue and Modolo, Davide and Dong, Daoyi and Tao, Dacheng},
  year      = {2026},
  eprint    = {2608.00605},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}

@inproceedings{hashemzadeh2027ose,
  title     = {Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models},
  author    = {Hashemzadeh, Maryam and Huang, Jerry and Chandar, Sarath and C{\^o}t{\'e}, Marc-Alexandre},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2612.30508},
  archivePrefix = {arXiv}
}

% =====================================================================
% Pillar 4: Evolutionary Multi-Objective Opt., QD & Ensemble Selection
% =====================================================================

@article{deb2002nsgaii,
  title   = {A fast and elitist multiobjective genetic algorithm: {NSGA-II}},
  author  = {Deb, K. and Pratap, A. and Agarwal, S. and Meyarivan, T.},
  journal = {IEEE Transactions on Evolutionary Computation},
  volume  = {6},
  number  = {2},
  pages   = {182--197},
  year    = {2002},
  doi     = {10.1109/4235.996017}
}

@misc{mouret2015mapelites,
  title     = {Illuminating search spaces by mapping elites},
  author    = {Mouret, Jean-Baptiste and Clune, Jeff},
  year      = {2015},
  eprint    = {1504.04909},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI}
}

@article{liu1999ncl,
  title   = {Ensemble learning via negative correlation},
  author  = {Liu, Y. and Yao, X.},
  journal = {Neural Networks},
  volume  = {12},
  number  = {10},
  pages   = {1399--1404},
  year    = {1999},
  doi     = {10.1016/s0893-6080(99)00073-8}
}

@article{chandra2006divace,
  title   = {Ensemble Learning Using Multi-Objective Evolutionary Algorithms},
  author  = {Chandra, Arjun and Yao, Xin},
  journal = {Journal of Mathematical Modelling and Algorithms},
  volume  = {5},
  number  = {4},
  pages   = {417--445},
  year    = {2006},
  doi     = {10.1007/s10852-005-9020-3}
}

@inproceedings{qian2015pareto,
  title     = {Pareto Ensemble Pruning},
  author    = {Qian, Chao and Yu, Yang and Zhou, Zhi-Hua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {29},
  year      = {2015},
  doi       = {10.1609/aaai.v29i1.9579}
}

@article{nemhauser1978submodular,
  title   = {An analysis of approximations for maximizing submodular set functions---{I}},
  author  = {Nemhauser, G. L. and Wolsey, L. A. and Fisher, M. L.},
  journal = {Mathematical Programming},
  volume  = {14},
  number  = {1},
  pages   = {265--294},
  year    = {1978},
  doi     = {10.1007/bf01588971}
}

@article{kulesza2012dpp,
  title   = {Determinantal Point Processes for Machine Learning},
  author  = {Kulesza, Alex and Taskar, Ben},
  journal = {Foundations and Trends in Machine Learning},
  volume  = {5},
  number  = {2--3},
  pages   = {123--286},
  year    = {2012},
  doi     = {10.1561/2200000044}
}

% =====================================================================
% Pillar 5: Evolutionary Computation with LLMs
% =====================================================================

@incollection{lehman2023elm,
  title     = {Evolution through Large Models},
  author    = {Lehman, Joel and Gordon, Jonathan and Jain, Shawn and Ndousse, Kamal and Yeh, Cathy and Stanley, Kenneth O.},
  booktitle = {Handbook of Evolutionary Machine Learning},
  series    = {Genetic and Evolutionary Computation},
  publisher = {Springer},
  year      = {2023},
  doi       = {10.1007/978-981-99-3814-8_11},
  eprint    = {2206.08896},
  archivePrefix = {arXiv}
}

@inproceedings{guo2024evoprompt,
  title     = {{EvoPrompt}: Connecting {LLMs} with Evolutionary Algorithms Yields Powerful Prompt Optimizers},
  author    = {Guo, Qingyan and Wang, Rui and Guo, Junliang and Li, Bei and Song, Kaitao and Tan, Xu and Liu, Guoqing and Bian, Jiang and Yang, Yujiu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2309.08532},
  archivePrefix = {arXiv},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2024/hash/9156b0f6dfa9bbd18c79cc459ef5d61c-Abstract-Conference.html}
}

@inproceedings{fernando2024promptbreeder,
  title     = {Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution},
  author    = {Fernando, Chrisantha and Banarse, Dylan and Michalewski, Henryk and Osindero, Simon and Rockt{\"a}schel, Tim},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {235},
  year      = {2024},
  eprint    = {2309.16797},
  archivePrefix = {arXiv},
  url       = {https://proceedings.mlr.press/v235/fernando24a.html}
}

@article{romera2024funsearch,
  title   = {Mathematical discoveries from program search with large language models},
  author  = {Romera-Paredes, Bernardino and Barekatain, Mohammadamin and Novikov, Alexander and Balog, Matej and Kumar, M. Pawan and Dupont, Emilien and Ruiz, Francisco J. R. and Ellenberg, Jordan S. and Wang, Pengming and Fawzi, Omar and Kohli, Pushmeet and Fawzi, Alhussein},
  journal = {Nature},
  volume  = {625},
  number  = {7995},
  pages   = {468--475},
  year    = {2024},
  doi     = {10.1038/s41586-023-06924-6}
}

@article{nadeau2003inference,
  author  = {Nadeau, Claude and Bengio, Yoshua},
  title   = {Inference for the Generalization Error},
  journal = {Machine Learning},
  volume  = {52},
  number  = {3},
  pages   = {239--281},
  year    = {2003},
  doi     = {10.1023/A:1024068626366}
}

exec
/bin/bash -lc 'cat sections/related_work.tex' in /tmp/gecco_r2_sandbox
 succeeded in 0ms:
\section{Related Work}
\label{sec:related_work}

Our work sits at the intersection of masked diffusion language models (dLLMs), test-time compute scaling via structured diversity, and evolutionary multi-objective ensemble selection. Below we position \textsc{MO-EvoTeam} against each research thread and summarize the closest methods in Table~\ref{tab:related_work}.

\subsection{Masked Diffusion Language Models and Unmasking Control}
Discrete diffusion formulations established iterative denoising over categorical token spaces via absorbing-state Markov transitions \cite{austin2021d3pm}, score-entropy ratio estimation for continuous-time discrete distributions \cite{lou2024sedd}, and simplified Rao--Blackwellized masked diffusion objectives that match autoregressive (AR) perplexity scaling \cite{sahoo2024mdlm,shi2024md4}. Building on these foundations, open-weight dLLMs now rival comparable AR models on reasoning, coding, and instruction following: LLaDA \cite{nie2025llada} trained an 8B masked diffusion model from scratch without causal masking, LLaDA~1.5 \cite{zhu2026llada15} introduced variance-reduced preference optimization to curb ELBO estimator noise during alignment, LLaDA2.0 \cite{bie2025llada2} converted and scaled block-diffusion architectures up to 100B parameters, and Dream~7B \cite{ye2025dream} leveraged AR initialization with context-adaptive noise rescheduling for arbitrary-order generation.

Because dLLMs reveal tokens iteratively across bidirectional contexts rather than left-to-right, the \emph{unmasking order} and \emph{remasking rule} directly govern both reasoning correctness and inference throughput. A broad line of training-free decoders optimizes single trajectories: Fast-dLLM \cite{wu2026fastdllm} introduces block-wise approximate KV caching with confidence-threshold parallel decoding; EB-Sampler \cite{benhamu2025ebsampler} bounds joint dependence error via an entropy-bounded unmasking rule; and Fast-dLLM++ \cite{kasa2026fastdllmpp} selects parallel commit sets from sorted Fr\'echet confidence profiles. Complementary schedule-design methods alter \emph{which} tokens are committed or revised: Path Planning (P2) \cite{peng2025p2} decomposes sampling into planning and denoising stages, LogicDiff \cite{aman2026logicdiff} orders unmasking by inferred logical role (premise, connective, conclusion) to avoid deferring reasoning glue tokens, ReMDM \cite{wang2025remdm} derives a principled backward remasking sampler enabling iterative error revision, and Frequency-Aware Remasking \cite{zuo2026freqremask} scales compute by reallocating revision frequency across positions. Beyond hand-crafted rules, reinforcement learning (RL) methods formulate single-trajectory decoding as a Markov decision process: Jazbec et al.\ \cite{jazbec2026unmaskpolicy} train a lightweight confidence-based unmasking policy, while ReMaRL \cite{shibaev2026remarl} learns to jointly unmask, retain, and remask tokens in frozen dLLMs via group-relative policy optimization.

Crucially, every method above searches for a \emph{single} optimal decoding rule or controller tuned to a single checkpoint. In contrast, our empirical study demonstrates that individual unmasking policies exhibit extreme task- and architecture-specific sensitivity—with weak cross-domain rank stability within each backbone and dramatic individual policy inversions between LLaDA-8B and Dream-7B on constraint puzzles---so no single policy suffices across problems or backbones. This directly motivates evolving \emph{complementary multi-trajectory teams}.

\subsection{Test-Time Scaling, Order Diversity, and Correlated Sampling}
Inference-time scaling improves reasoning accuracy without modifying backbone weights. For AR models, self-consistency \cite{wang2023selfconsistency} aggregates independent temperature-sampled chains by majority vote, repeated-sampling studies quantify $\mathrm{pass}@k$ coverage gains across orders of magnitude of compute \cite{brown2024monkeys}, and Snell et al.\ \cite{snell2025testtime} characterize compute-optimal allocation between sampling and revision. Recognizing that i.i.d.\ sampling wastes budget on duplicate trajectories, QuasiMoTTo \cite{li2026quasimotto} couples AR rollouts via Quasi-Monte Carlo (QMC) sequences mapped through inverse-CDF arithmetic coding, preserving individual sample marginals while cutting rollout counts by 25--47\% at matched $\mathrm{pass}@k$.

In dLLMs, naïve token-temperature scaling collapses generation length and accuracy, prompting four distinct 2026--2027 test-time scaling strategies. Order-Space Exploration (OSE) \cite{hashemzadeh2027ose} introduces a one-parameter Plackett--Luce perturbation over position rankings to diversify the unmasking schedule without corrupting token marginals; however, its draws remain \emph{independent and identically distributed} around a single default scoring heuristic. UnMaskFork \cite{misaki2026unmaskfork} treats deterministic partial unmasking as a Monte Carlo tree search over action branches (optionally switching across multiple dLLM checkpoints), incurring dynamic tree-management overhead at runtime. Reward-Guided Stitching \cite{miles2026stitching} generates pools of noisy diffusion rollouts and invokes an external process reward model (PRM) to score and stitch intermediate reasoning steps. Evolutionary Decoding \cite{sun2026evodecoding} counters local confidence traps inside LLaDA2.0 via step-wise selection and block-wise logit mutation within a \emph{single} decoding chain. None of these approaches construct a \emph{correlated, training-free team} of factorized unmasking policies that jointly optimizes $\mathrm{pass}@k$ coverage and verifier-free majority-vote accuracy, nor do they evaluate zero-shot policy-team transfer across heterogeneous dLLM architectures. \textsc{MO-EvoTeam} fills this unoccupied niche by bringing QMC-inspired marginal-preserving complementarity to dLLM order space via offline evolutionary multi-objective search.

\subsection{Evolutionary Multi-Objective Ensemble Selection and LLM Evolution}
Selecting compact, mutually complementary subsets is a foundational problem in evolutionary computation. Multi-objective algorithms such as NSGA-II \cite{deb2002nsgaii} and quality-diversity archives such as MAP-Elites \cite{mouret2015mapelites} maintain diverse Pareto or behaviorally partitioned solution sets. In ensemble learning, classic methods explicitly trade individual accuracy against negative error correlation \cite{liu1999ncl}, multi-objective ensemble diversity \cite{chandra2006divace}, and Pareto ensemble pruning \cite{qian2015pareto}. Outside evolutionary search, greedy submodular maximization \cite{nemhauser1978submodular} and determinantal point processes (DPPs) \cite{kulesza2012dpp} provide strong diversity-driven subset baselines that we include directly in our comparative evaluation.

In parallel, evolutionary computation paired with LLMs predominantly evolves \emph{text artifacts}—code diffs in Evolution through Large Models \cite{lehman2023elm}, natural-language instructions in EvoPrompt \cite{guo2024evoprompt}, self-referential mutation prompts in Promptbreeder \cite{fernando2024promptbreeder}, and executable programs in FunSearch \cite{romera2024funsearch}. A natural dLLM analogue is token-level two-parent crossover via partial remasking; however, our controlled ablation on frozen LLaDA-8B and Dream-7B shows that token-space recombination fails to outperform matched-NFE single-parent remasking mutation and independent order sampling. \textsc{MO-EvoTeam} therefore shifts the evolutionary genotype from tokens or prompts to compact, architecture-agnostic \emph{teams of unmasking policies} ($\text{scoring rule} \times \text{positional prior} \times \text{order noise}$). Caching the policy bank once on GPU decouples expensive model inference from search, enabling fast CPU-side multi-objective evolution and zero-shot cross-architecture deployment with exact parallel execution at test time.

\begin{table*}[t]
\centering
\caption{Positioning of \textsc{MO-EvoTeam} relative to the closest dLLM decoding, test-time scaling, and correlated sampling methods.}
\label{tab:related_work}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}l l l c c c c@{}}
\toprule
\textbf{Method} & \textbf{Model} & \textbf{Primary Search / Control Space} & \textbf{\shortstack{Correlated\\Team ($K$)}} & \textbf{\shortstack{No Ext.\\PRM/RL}} & \textbf{\shortstack{Joint Pass@$K$\\\& Maj@$K$}} & \textbf{\shortstack{Cross-Arch.\\Transfer}} \\
\midrule
ReMDM \cite{wang2025remdm} & dLLM & Remasking schedule (single traj.) & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
EB-Sampler \cite{benhamu2025ebsampler} & dLLM & Entropy-bounded parallel commit & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
Fast-dLLM \cite{wu2026fastdllm} & dLLM & KV cache + threshold commit & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
Fast-dLLM++ \cite{kasa2026fastdllmpp} & dLLM & Fr\'echet confidence profile & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
Learning Unmask. Pol. \cite{jazbec2026unmaskpolicy} & dLLM & RL single-trajectory policy & $\times$ & $\times$ (RL) & $\times$ & $\times$ \\
ReMaRL \cite{shibaev2026remarl} & dLLM & RL unmask/remask controller & $\times$ & $\times$ (RL) & $\times$ & $\times$ \\
Freq.-Aware Remask \cite{zuo2026freqremask} & dLLM & Frequency-aware remasking & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
QuasiMoTTo \cite{li2026quasimotto} & AR LLM & QMC token-CDF coupling & $\checkmark$ & $\checkmark$ & $\circ$ (Pass@$K$) & $\times$ \\
UnMaskFork \cite{misaki2026unmaskfork} & dLLM & MCTS deterministic branching & $\circ$ (tree) & $\checkmark$ & $\times$ & $\circ$ (multi-model) \\
Reward-Guided Stitch \cite{miles2026stitching} & dLLM & Step-level PRM stitching & $\circ$ (pool) & $\times$ (PRM) & $\times$ & $\times$ \\
Evol. Decoding \cite{sun2026evodecoding} & dLLM & Block-wise logit mutation & $\times$ & $\checkmark$ & $\times$ & $\times$ \\
OSE \cite{hashemzadeh2027ose} & dLLM & i.i.d.\ Plackett--Luce order & $\times$ (i.i.d.) & $\checkmark$ & $\circ$ (vote) & $\times$ \\
\midrule
\textbf{\textsc{MO-EvoTeam} (Ours)} & \textbf{dLLM} & \textbf{Factorized order-policy teams} & $\checkmark$ & $\checkmark$ & $\checkmark$ & $\checkmark$ \\
\bottomrule
\end{tabular}

\vspace{2pt}
{\footnotesize Symbols: $\checkmark$ = fully supported; $\circ$ = partially supported or single-objective focus; $\times$ = not addressed.}
\end{table*}

codex
I found two issues that affect the main claims. The plurality proof assumes all correct votes go to one answer, and the reported front sizes differ from exhaustive search. I’m checking the statistical tables next, including which comparisons survive Holm correction.
exec
/bin/bash -lc "python3 -B -c 'import math
print(math.comb(48,8))
from scipy import stats
for n,rs in [(24,[.9405,.8541,.029,.256,-.003,-.184,.530,.515,-.273,.498,.506]),(48,[.616,.952,.943])]:
 for r in rs:print(n,r,2*stats.t.sf(abs(r)*math.sqrt((n-2)/(1-r*r)),n-2))'" in /tmp/gecco_r2_sandbox
 succeeded in 687ms:
377348994
24 0.9405 8.646486573447893e-12
24 0.8541 1.1012108015851959e-07
24 0.029 0.8929961222700706
24 0.256 0.22726429295334005
24 -0.003 0.9888999187282133
24 -0.184 0.38941730356130577
24 0.53 0.007724917032635087
24 0.515 0.010017159700995882
24 -0.273 0.19680486459017366
24 0.498 0.01326775015064292
24 0.506 0.01164423082054798
48 0.616 3.1523913107417918e-06
48 0.952 2.7429482712880706e-25
48 0.943 1.2958820138933838e-23

codex
All 36 reported confirmatory McNemar values are compatible with the published margins. If the four fixed-OSE comparisons form one Holm family, only LLaDA Vote survives. I also found nine cross-validation rows with rates that require more explanation than the stated 150 binary outcomes.
codex
# GECCO 2027 — Double-Blind Program Committee Review

**Submission:** MO-EvoTeam: Multi-Objective Evolution of Transferable Complementary Unmasking Order Teams for Masked Diffusion Language Models  
**Primary track:** EML  
**Secondary track:** EMO  
**Recommendation:** **Weak Reject (4/10)**  
**Reviewer confidence:** **5/5**

**Scope of review.** I examined exclusively the five authorized submission files. I independently checked the mathematical arguments, numerical consistency of the 98 cross-validation result rows, 94 reported Wilson intervals, 36 confirmatory McNemar comparisons, combinatorial counts, and correspondence between the manuscript and experimental summary. Raw predictions, execution logs, figures, implementation details, and external publications were outside the permitted evidence. Accordingly, I distinguish demonstrable errors from claims that remain unverifiable.

---

## 1. Summary

The paper proposes MO-EvoTeam, an offline evolutionary framework for selecting complementary unmasking policies for frozen masked diffusion language models. It combines a factorized policy bank with fixed-cardinality NSGA-II optimizing softened coverage, expected plurality accuracy, and a determinant-based quality-diversity objective. Experiments on LLaDA-8B and Dream-7B report improvements over fixed-temperature Order-Space Exploration, cross-architecture transfer, and substantial reductions in candidate evaluations relative to exhaustive enumeration. The application is interesting and appropriate for GECCO, but an incorrect theorem, inconsistencies in the reported Pareto recovery, inadequately documented statistical aggregation, and weak evidence for the incremental benefit of evolutionary optimization prevent acceptance in its present form.

---

## 2. Strengths

### S1. Interesting and practically relevant evolutionary representation

Representing an individual as a fixed-cardinality subset of decoding policies is a sensible application of evolutionary ensemble selection. The genotype is compact, interpretable, and compatible with different frozen architectures.

The separation between expensive GPU inference and inexpensive CPU search is particularly attractive. Once the correctness and answer matrices have been extracted, alternative objectives, subset selectors, and evolutionary operators can be evaluated without additional model inference.

This is a credible EML contribution.

### S2. Substantial empirical evidence of policy sensitivity

The factorial characterization provides useful observations.

- LLaDA single-policy accuracy spans approximately 18.7%–56.7%.
- Dream spans approximately 8.7%–50.7%.
- The `center_out·margin·t0` policy achieves 80% on LLaDA Sudoku and 0% on Dream Sudoku in FP16.
- The corresponding NF4 results are 78% and 0%.

The architecture-dependent reversal is compelling descriptive evidence. The reported domain-dependent behavior also provides a reasonable motivation for complementary ensembles.

### S3. Considerably stronger baseline coverage than a typical preliminary application paper

The submission includes:

- Fixed and train-tuned OSE.
- ReMDM and EB-Sampler.
- Random, antithetic, individual-accuracy, greedy and DPP selectors.
- Single-objective evolution and scalarization.
- Random Pareto search.
- Exhaustive enumeration.
- Objective and memetic ablations.

The inclusion of an exhaustive small-instance comparator and a separate confirmatory evaluation is particularly welcome.

### S4. The confirmatory evaluation contains genuine positive evidence

The reported confirmatory gains over fixed-temperature OSE are numerically correct.

| Backbone | Metric | MO-Knee | OSE-K4 | Difference |
|---|---|---:|---:|---:|
| LLaDA | Pass@4 | .7733 | .6933 | +8.00 pp |
| LLaDA | Vote@4 | .6600 | .5533 | +10.67 pp |
| Dream | Pass@4 | .7200 | .6333 | +8.67 pp |
| Dream | Vote@4 | .5467 | .4600 | +8.67 pp |

All four nominal McNemar results are compatible with these margins. The problems arise primarily in multiplicity handling, interpretation, and attribution of the improvement to evolution.

### S5. Useful negative results and partial acknowledgment of limitations

The MaskCross pilot, weaker Dream results at larger bank size, and failure on leave-one-domain-out Countdown are scientifically informative. Reporting them improves the submission.

The paper also acknowledges the absence of statistically demonstrated superiority over greedy selection and DPP, although other parts of the manuscript overstate what this implies.

---

## 3. Weaknesses & Concerns

### Critical

#### C1. Theorem 1 is false under the paper's stated voting semantics

**Location:** `main.tex`, lines 161–166 and 187–197.

The paper explicitly permits multiple distinct valid answers, particularly for Countdown. The theorem nevertheless assumes that all correct policies contribute to the same plurality count.

Consider a four-policy team producing

| Policy | Answer | Correct? |
|---|---|---|
| 1 | \(A\) | Yes |
| 2 | \(B\) | Yes |
| 3 | \(X\) | No |
| 4 | \(Y\) | No |

All four answers are distinct. There are two correct policies, but each answer receives one vote. A deterministic confidence tie-break can select \(X\), and uniform tie-breaking fails with probability \(1/2\).

Meanwhile,

\[
m_i(S)=2,\qquad
\sum_{\{a,b\}\subset S} Z_{ab}^{(i)}=0.
\]

The claimed inequality therefore fails.

This directly affects a named theoretical contribution and the motivation for the collision-aware objective. A corrected theorem is possible, as discussed in Section 4.

#### C2. The headline claim of exact Pareto-front recovery contradicts the supplied results

**Location:** `main.tex`, lines 55, 235, 242, 334, 339; experimental summary, lines 10–18 and 42–50.

The manuscript repeatedly claims exact Pareto recovery on five of five folds for both architectures.

The supplied results show:

| Model | Method | Mean PF size | HV3 | Full HV |
|---|---|---:|---:|---:|
| LLaDA | Exact-PF | 20.0 | .4802 | .4991 |
| LLaDA | MO-Knee | 19.6 | .4720 | .4991 |
| Dream | Exact-PF | 18.6 | .3542 | .4138 |
| Dream | MO-Knee | 18.5 | .3542 | .4138 |

The LLaDA coverage-selected teams also differ:

- Exact-PF Cov achieves .7400/.6267.
- MO-Cov achieves .7373/.6200.

Identical rounded full hypervolume does not establish equality of Pareto sets. Identical Knee performance does not establish equality of archived teams.

Moreover, a mean PF size of 18.5 cannot arise from five integer-valued front sizes without another averaging dimension.

The memetic variant more closely matches exhaustive enumeration, including its LLaDA HV3. The paper appears to conflate several definitions of recovery.

**The exact-recovery claim must be withdrawn or demonstrated directly through fold-level set comparisons.**

#### C3. Reported CV results are incompatible with the stated single-prediction-per-task protocol

The primary evaluation is described as 150 unique out-of-fold tasks per model, with binary Pass and deterministic Vote outcomes.

Such accuracies must be integer multiples of \(1/150\), subject to rounding.

Multiple entries violate this requirement.

| Configuration | Reported metric | Implied successes out of 150 |
|---|---|---:|
| LLaDA M24 MO-Cov | Pass .7373 | 110.595 |
| LLaDA M24 MO-Vote | Vote .5613 | 84.195 |
| Dream M24 MO-Vote | Pass .6453 | 96.795 |
| LLaDA M48 MO-Knee | Vote .5907 | 88.605 |
| Dream M48 MO-Knee | Pass .6373 | 95.595 |
| Dream M48 MO-Knee | Vote .4747 | 71.205 |
| Dream M48 MO-Vote | Pass .6280 | 94.200 |

Nine of the 98 CV rows contain at least one incompatible Pass, Vote, or Z-Vote value.

These values are consistent with an additional averaging dimension, possibly five evolutionary seeds. That would be a reasonable experimental design, but it requires explicit reporting and a corresponding statistical procedure.

The current description prevents verification of the claimed absence of pseudo-replication and leaves the relationship between reported means, Wilson intervals, and paired tests unresolved.

### Major

#### M1. The confirmatory significance narrative does not establish the stated multiplicity-controlled result

The manuscript advertises Holm–Bonferroni correction, while the confirmatory table marks nominal exact McNemar significance.

For the four headline comparisons against fixed-temperature OSE, only one survives Holm correction across those four comparisons.

| Comparison | Raw \(p\) | Holm-adjusted \(p\) |
|---|---:|---:|
| LLaDA Vote | .00904 | **.03616** |
| Dream Vote | .01916 | .05747 |
| LLaDA Pass | .03570 | .07140 |
| Dream Pass | .04703 | .07140 |

If the family includes all 32 external-baseline comparisons in the confirmatory table, only LLaDA Pass against `topk_indiv` survives at 5%.

The appropriate family depends on the prespecified hypotheses. The paper does not supply such a specification.

The authors may report nominal results or justify a particular confirmatory testing strategy, including a genuinely prespecified conjunctive hypothesis. They cannot present the current collection of individual comparisons as established Holm-controlled discoveries.

#### M2. The experimental evidence does not demonstrate that evolutionary optimization is necessary

This is my central GECCO-specific concern.

The strongest contribution appears to be the construction and supervised selection of a heterogeneous policy bank. The evidence for the additional value of NSGA-II is substantially weaker.

The cardinality-matched HV3 results are revealing.

| Setting | MO-Knee | Random Pareto | Scalarized sweep | DPP | Greedy |
|---|---:|---:|---:|---:|---:|
| LLaDA M24 | **.4720** | .4462 | .4489 | .4236 | .4251 |
| Dream M24 | .3542 | **.3791** | .3653 | .3629 | .3673 |
| LLaDA M48 | .4432 | **.4856** | .4458 | .4433 | .4051 |
| Dream M48 | .3162 | .3476 | .3424 | **.3553** | .3371 |

MO-Knee loses to matched-budget Random Pareto in three of four configurations. It also loses to scalarization in three of four.

The confirmatory set reinforces this concern.

- LLaDA greedy and DPP match MO's Pass and exceed its Vote by two percentage points.
- Dream DPP trails MO by only one correct Pass instance.
- Dream EB-Sampler and individual top-k achieve .580 Vote against MO's .5467.

The paper establishes that complementary policy selection is promising. It does not establish a reliable practical advantage for the proposed evolutionary optimizer.

#### M3. The proposed collision-aware objective lacks convincing empirical support

The third objective is presented as central to the anti-overfitting contribution. Its benefit is inconsistent.

| Setting | MO-Knee HV3 | Without \(f_3\) | Difference |
|---|---:|---:|---:|
| LLaDA M24 | .4720 | .4489 | +.0231 |
| Dream M24 | .3542 | .3693 | −.0151 |
| LLaDA M48 | .4432 | .4504 | −.0072 |
| Dream M48 | .3162 | .3233 | −.0071 |

Removing \(f_3\) improves HV3 in three of four settings.

Furthermore, the default SQD variant sets \(\alpha_w=0\), so its objective contains no wrong-answer collision term. The confirmatory Unified-CV selects zero on LLaDA and .35 on Dream, yet its aggregate results equal the default Knee results on both models.

The manuscript needs to distinguish evidence for determinant regularization, evidence for wrong-answer collision awareness, and evidence for the overall policy-bank approach.

#### M4. ECM and the amortization argument are insufficiently specified and partially inconsistent

The paper claims exact piecewise-linear interpolation along OSE performance at \(K=2,4,8,12\). The complete curves and computational procedure are absent.

Several reported values cannot be recovered by straightforward interpolation of the reported aggregate results.

For example, Dream M24 Pass gives

\[
\mathrm{ECM}
=
1+\frac{0.6533-0.5867}{0.6933-0.5867}
\approx1.625,
\]

while the paper reports 1.44.

More seriously, LLaDA M24 Vote reaches .600 against OSE's .5333 at \(K=4\) and approximately .553 at \(K=8\). A reported ECM of 1.76 corresponds to \(K=7.04\), which cannot reach .600 under linear interpolation between those two points.

Averaging separately interpolated fold-level values could produce different results. That procedure is undocumented.

Consequently, the claimed 398-query break-even remains conditional on an unverified ECM estimate.

#### M5. The precision audit contains an implausible significance claim and overstates robustness

For the stated 24 policies, Dream's \(\rho=.8541\) yields approximately

\[
p=1.10\times10^{-7}
\]

under the conventional two-sided Spearman \(t\)-approximation. The manuscript reports \(p<10^{-10}\). The summary reports literal \(p=0.0\) for both architectures.

The discrepancy requires explanation.

Domain-specific precision stability is also considerably weaker than the overall narrative suggests. Dream Countdown has \(\rho=.2831\), and LLaDA Countdown has \(\rho=.4774\).

The conclusion that high Sudoku invalidity stems primarily from order and formatting is plausible but remains a causal interpretation unsupported by a controlled decomposition.

#### M6. Transfer and scalability evidence is incomplete

The summary contains detailed M24 and M48 K4 tables, but no corresponding detailed tables for:

- M48 K8.
- Cross-model transfer.
- Leave-one-domain-out transfer.
- OSE scaling curves.
- Per-fold convergence.
- Per-seed Pareto recovery.

The K8 search space is genuinely large. The manuscript nevertheless supplies insufficient evidence that approximately 2,525 evaluations recover a high-quality approximation to its front.

The LLaDA-to-Dream transfer significance results also require clarification. If the comparator is the reported Dream OSE-Tuned CV baseline, .5067 versus .4867 represents only three additional successes. An exact two-sided McNemar test cannot yield \(p=.0385\) from a three-success difference. A differently tuned transfer baseline could explain this discrepancy, but its score and selection protocol are missing.

#### M7. Reproducibility is inadequate for an evolutionary computation submission

Important missing details include:

- Actual NSGA-II population size and generation count.
- Number and identities of evolutionary seeds.
- Parent selection and tournament configuration.
- Archive management and duplicate handling.
- Complete crossover and repair procedures.
- Objective normalization and Knee tie-breaking.
- Definition and implementation of the extended positional priors.
- The token commitment schedule \(k_t\).
- DPP kernel construction and subset selection algorithm.
- Greedy, antithetic and random baseline implementations.
- OSE temperature selection criterion.
- ReMDM and EB-Sampler schedules and realized inference costs.
- Z-Vote definition and training-only calibration procedure.
- Canonical answer extraction for every domain.

These details materially affect both reproducibility and fairness.

### Minor

1. **The phrase “non-enumerable M48” is misleading.** The K4 space contains 194,580 subsets, only about 18.3 times the enumerated M24 space. The authors should benchmark exhaustive K4 evaluation before declaring it impractical.

2. **The related-work section claims marginal-preserving complementarity.** The proposed heterogeneous policies have different priorities and noise distributions. No target marginal distribution or proof of preservation is supplied.

3. **“Training-free” requires qualification.** Backbone weights are frozen, but team selection uses labeled development examples and verifier outcomes.

4. **“Exact Wilson” is incorrect terminology.** Wilson score intervals are approximate confidence intervals.

5. **The bibliography contains 37 entries, all cited.** Its introductory comment claims 36 entries and a 25/11 publication split. There are 11 `@misc` entries and 26 remaining entries. External bibliographic accuracy cannot be established from the authorized files.

6. **There are unescaped LaTeX ampersands** in `main.tex` lines 75 and 237. These should be corrected before compilation.

7. The paper frequently uses “majority” and “plurality” interchangeably. The implemented aggregation rule is plurality.

---

## 4. Mathematical & Statistical Rigor Audit

### 4.1 Proposition 1 — SoftPass

**Verdict: Correct with a necessary domain clarification.**

Define

\[
g(m)=\frac{1-\delta^m}{1-\delta^K},
\qquad 0<\delta<1.
\]

The discrete marginal gain is

\[
g(m+1)-g(m)
=
\frac{(1-\delta)\delta^m}{1-\delta^K}.
\]

It is positive and decreasing. Since \(m_i(S)\) is a nonnegative modular function, the resulting sum is monotone and submodular.

Both limits are correct:

\[
\lim_{\delta\to0^+}g(m)=\mathbf 1[m>0],
\]

\[
\lim_{\delta\to1^-}g(m)=\frac{m}{K}.
\]

The normalization to \([0,1]\) requires \(|S|\le K\), or equivalently \(m_i(S)\le K\). On the unrestricted power set, the upper bound fails whenever \(m_i(S)>K\).

The proposition should explicitly distinguish the unrestricted submodular extension from the cardinality-constrained feasible domain.

The choice \(\delta=1/K\) is reasonable but heuristic. No theoretical or empirical comparison justifies its optimality.

### 4.2 SmoothVote

**Verdict: Correct expectation, incomplete alignment with deployment.**

The objective

\[
\frac{\sum_{a\in\mathcal T_i}c_i(a)}
{\max(1,|\mathcal T_i|)}
\]

correctly represents expected accuracy under uniform tie-breaking among distinct valid plurality winners.

It correctly returns zero when all predictions are invalid, assuming the numerator is an empty sum.

However, deployment uses deterministic summed confidence. The training objective is consequently an unbiased estimate of a different decision rule.

The distinction matters because the reported tie rates are substantial:

- OSE-K4 reaches 44% on both models.
- MO reaches approximately 25%.

The expression “de-biased” needs a precise estimand. A comparison between uniform ties, deterministic confidence ties, and calibrated ties would directly address this issue.

The LLaDA tie rate of 25.9% also cannot arise from a single set of 150 binary tie indicators, reinforcing the unidentified averaging issue.

### 4.3 Theorem 1 — Wrong-answer collision bound

**Verdict: Incorrect as stated.**

The counterexample in C1 is sufficient to invalidate the theorem.

A valid repair defines

\[
r_i(S)=
\max_{a:c_i(a)=1}
\sum_{j\in S}\mathbf 1[Y_{ij}=a],
\]

with \(r_i=0\) if there is no correct answer.

Whenever plurality fails and \(r_i\ge2\), a wrong winning answer must occur at least \(r_i\) times. Thus

\[
\mathbf 1[\mathrm{VoteFail}\land r_i\ge2]
\le
\sum_{\{a,b\}\subset S}Z_{ab}^{(i)}.
\]

Taking expectations yields the corrected bound.

A stronger version follows for \(s\ge2\):

\[
\Pr[\mathrm{VoteFail}\land r_i\ge s]
\le
\frac{\sum_{\{a,b\}\subset S}W_{ab}}
{\binom{s}{2}}.
\]

The original formulation using \(m_i\) is valid if all correct answers collapse into one canonical class. The submission must establish this property for every verifier.

Two additional qualifications are essential:

- The empirical training matrix \(W\) establishes a bound under the empirical training distribution. Generalization to unseen tasks requires additional assumptions.
- The bound can exceed one and become vacuous. Its empirical tightness should be reported.

Finally, maximizing the log determinant does not directly minimize the collision sum appearing in the theorem. The connection currently provides motivation rather than an optimization guarantee.

### 4.4 \(W_{\mathrm{psd}}\), SQD and log-determinant properties

**Verdict: Mathematically sound.**

Define an indicator vector for every task-answer pair,

\[
u_{i,y,j}=\mathbf 1[C_{ij}=0,\ Y_{ij}=y].
\]

Then

\[
W=\frac1n\sum_i\sum_y u_{i,y}u_{i,y}^{\top}
\succeq0.
\]

The proposed diagonal adjustment is nonnegative and preserves positive semidefiniteness.

The correctness cosine matrix is PSD under the stated zero-column convention, which amounts to assigning mutually orthogonal unit vectors to zero-norm policies.

For \(\alpha_w\in[0,1]\), the convex combination remains PSD. Consequently,

\[
L=\operatorname{diag}(q)S\operatorname{diag}(q)
+\varepsilon I\succ0.
\]

The principal-submatrix log determinant is submodular for positive-definite \(L\), and monotonicity is not generally guaranteed.

One conceptual mismatch remains. The descriptive collision statistic conditions on both answers being wrong and valid. The optimization matrix uses unconditional wrong-answer agreement and includes shared invalid outputs. These quantities should be separately named and analyzed.

### 4.5 Five-fold CV and Wilson intervals

**Verdict: Good design intention, unresolved implementation.**

The nominal sample arithmetic is correct.

| Quantity | Verified value |
|---|---:|
| Development examples/model | 150 |
| Confirmatory examples/model | 150 |
| Domains | 3 |
| Examples/domain/split | 50 |
| Outer training size | 120 |
| Outer test size | 30 |
| Combined model-task evaluations | 600 |

I recalculated the supplied Wilson intervals.

Of the 94 reported CV Vote intervals, 89 correspond to Vote rates compatible with integer successes out of 150. All 89 reproduce to the displayed precision.

Five additional intervals correspond to fractional Vote rates. Two examples do not even match the nearest integer success count.

| Summary row | Vote | Reported CI | Wilson CI from nearest count |
|---|---:|---|---|
| LLaDA M48 Knee | .5907 | [.507, .662] | [.513, .669] |
| LLaDA M48 Vote | .5893 | [.500, .656] | [.507, .662] |

This suggests that the reported intervals and reported means may represent different aggregations.

Furthermore, out-of-fold predictions share overlapping training data. Unique test prompts remove repeated test-instance counting, but they do not automatically establish independence of all prediction errors.

The paper should distinguish task-level uncertainty, decoder randomness, and evolutionary search variability.

### 4.6 Nadeau–Bengio corrected tests

**Verdict: Reported results provide no significant HV3 advantage.**

The usual corrected statistic for \(r\) repeated train/test splits is approximately

\[
t=
\frac{\bar d}
{\sqrt{\left(\frac1r+
\frac{n_{\mathrm{test}}}{n_{\mathrm{train}}}\right)s_d^2}}.
\]

For ten 80/20 splits, the variance multiplier would be \(0.10+0.25=0.35\).

The summary reports the following corrected \(p\)-values.

| Setting | Random Pareto | Sweep | DPP | Greedy | OSE |
|---|---:|---:|---:|---:|---:|
| LLaDA M24 | .6038 | .4145 | .9925 | .9006 | .1636 |
| Dream M24 | .6642 | .5651 | .6889 | .7248 | .4292 |
| LLaDA M48 | .5135 | .8280 | .5623 | .3079 | .0972 |
| Dream M48 | .6776 | .6789 | .7451 | .5449 | .4393 |

None of the 20 comparisons is significant at .05, even before multiple-comparison correction.

The split-level differences, variance estimates, train/test proportions, and degrees of freedom are unavailable. Independent reproduction of these \(p\)-values is therefore impossible.

These results should appear prominently in the manuscript. They materially qualify the argument for superior evolutionary front quality.

### 4.7 McNemar and Holm–Bonferroni

**Verdict: Raw arithmetic is credible, adjusted inference is inadequately reported.**

For discordant paired outcomes \(b,c\), the exact two-sided McNemar probability is

\[
p=\min\left(
1,\,
2\Pr[\operatorname{Binomial}(b+c,1/2)
\le\min(b,c)]
\right).
\]

The two reported development comparisons reproduce exactly:

| Comparison | Discordant outcomes | Recomputed \(p\) |
|---|---:|---:|
| LLaDA M24 Pass vs EB | 19:5 | .006611 |
| LLaDA M24 Vote vs top-k | 12:3 | .035156 |

All 36 confirmatory \(p\)-values are compatible with their reported margins and at least one feasible paired contingency table.

The four fixed-OSE results imply the following discordant outcomes.

| Comparison | MO wins | MO losses | Exact \(p\) |
|---|---:|---:|---:|
| LLaDA Pass | 20 | 8 | .035698 |
| LLaDA Vote | 25 | 9 | .009041 |
| Dream Pass | 25 | 12 | .047031 |
| Dream Vote | 20 | 7 | .019157 |

The Dream Pass comparison against OSE-Tuned, despite identical aggregate OSE Pass accuracy, is compatible with 20:7 discordances and \(p=.019157\). This is statistically possible because paired overlap can differ.

The authors should report the full discordance tables, prespecified comparison families, and adjusted probabilities.

Failure to reject a null hypothesis also does not demonstrate statistical equivalence. Claims of “competitive parity” need either a prespecified equivalence margin or more cautious descriptive language.

### 4.8 HV3 and Pareto evaluation

**Verdict: Sensible motivation, insufficient definition and inconsistent interpretation.**

All 98 supplied SHV values are compatible with the product of the underlying aggregate Pass and Vote rates to reported rounding.

All reported HV3 values are no greater than their corresponding full-front HV values.

However, singleton methods frequently have different SHV and HV3 values. For instance:

- LLaDA OSE-K4 has SHV .3733 and HV3 .3809.
- Dream DPP has SHV .3600 and HV3 .3629.

This is consistent with computing the product of aggregate means for SHV and averaging fold-level products for HV3. The paper never establishes that definition.

The manuscript must specify:

1. The hypervolume reference point.
2. Whether values are calculated per fold or after pooling.
3. Whether fronts are evaluated in two or three objectives.
4. How duplicate Knee, Cov and Vote points are handled.
5. How archives containing fewer than three unique points are handled.
6. Whether test-set information is used to discard dominated candidates.

The distinction between training-objective front recovery and held-out two-dimensional hypervolume is especially important.

### 4.9 Search-space size, candidate budget and inference cost

**Verdict: Combinatorial arithmetic is correct. Several interpretations require qualification.**

| Quantity | Independent calculation |
|---|---:|
| \(\binom{24}{4}\) | 10,626 |
| \(\binom{48}{4}\) | 194,580 |
| \(\binom{48}{8}\) | 377,348,994 |
| M24 LLaDA evaluation ratio | 8.168× |
| M24 Dream evaluation ratio | 8.937× |
| M24 extraction, \(120\times24\) | 2,880 |
| M48 extraction, \(150\times48\) | 7,200 |

The reported 8.2×–8.9× candidate-evaluation ratios are correct.

Actual runtime speedup is unestablished. NSGA-II incurs selection, crossover, archive, and duplicate-management overhead. Exhaustive evaluation may benefit from vectorization.

At K8, 2,525 evaluations cover approximately **0.000669%** of the search space. This makes convergence and repeated-seed analyses particularly important.

The 45,600-rollout total also needs an explicit accounting. With 600 model-task evaluations, it implies 76 rollouts per evaluation on average. A straightforward additive interpretation of 48 bank members, 12 dedicated OSE draws, 12 additional temperature-sweep draws, four ReMDM draws and four EB-Sampler draws gives 80. Reuse or unequal allocations may explain the difference.

The reported `NaN=0`, B200 execution and batch parity cannot be independently verified. Four parity examples constitute a useful smoke test.

### 4.10 ECM and amortized break-even

**Verdict: Break-even arithmetic passes conditionally. The underlying ECM does not.**

Using the paper's stated Dream ECM,

\[
4(2.81-1)=7.24
\]

saved trajectories per query, and

\[
2880/7.24=397.79.
\]

Thus the approximately 398-query calculation is internally correct.

Its practical meaning depends on:

- Correct ECM interpolation.
- Comparable per-trajectory costs.
- The evaluation domain mixture.
- The distinction between sequential NFE and realized parallel latency.
- The comparator's own offline tuning cost.

The zero-shot target extraction argument is plausible conditional on a fully source-selected team and no target-model calibration.

### 4.11 Confirmatory set

**Verdict: Valuable evaluation, limited evidence of evolutionary superiority.**

The confirmatory accuracies all correspond to valid integer counts.

| Method | LLaDA Pass | LLaDA Vote | Dream Pass | Dream Vote |
|---|---:|---:|---:|---:|
| MO-Knee | 116/150 | 99/150 | 108/150 | 82/150 |
| DPP | 116/150 | 102/150 | 107/150 | 81/150 |
| Greedy | 116/150 | 102/150 | 106/150 | 84/150 |
| OSE-Tuned | 109/150 | 97/150 | 95/150 | 82/150 |
| ReMDM | 113/150 | 97/150 | 101/150 | 82/150 |
| EB-Sampler | 115/150 | 96/150 | 100/150 | 87/150 |

MO's Dream Pass result is indeed the highest among the reported methods, by one instance over DPP.

Approximate Wilson intervals for MO are:

| Model | Pass@4 | Vote@4 |
|---|---|---|
| LLaDA | [.700, .833] | [.581, .731] |
| Dream | [.643, .786] | [.467, .624] |

The claim that Dream performance rebounds because training size increases from 120 to 150 is unsupported. The evaluation tasks change simultaneously. A controlled learning curve on a fixed test population is necessary to establish that explanation.

The asserted 0% prompt overlap and untouched status cannot be verified from the provided aggregate files.

### 4.12 FP16 versus NF4

**Verdict: Descriptive aggregate results are internally consistent, with important qualifications.**

The domain-level means reproduce the reported overall statistics to rounding.

| Backbone | NF4 accuracy | FP16 accuracy | Change | NF4 invalid | FP16 invalid |
|---|---:|---:|---:|---:|---:|
| LLaDA | .4058 | .4175 | +1.17 pp | .0500 | .0608 |
| Dream | .2717 | .3069 | +3.52 pp | .1603 | .1422 |

The Dream Sudoku improvement is approximately 9.25 percentage points. Its invalid rate decreases by approximately 6.83 points.

However:

- LLaDA Sudoku invalidity increases from .1425 to .1767.
- Dream Countdown accuracy decreases from .2067 to .1450.
- LLaDA Countdown decreases from .3050 to .2950.
- Dream exact agreement is only .7825, implying 21.75% disagreement under the reported agreement definition.

The overall rank correlations are encouraging, though they mask substantial domain heterogeneity.

The abstract's statement that the 80%-to-0% inversion is confirmed “identically” across precisions is numerically inaccurate. NF4 gives 78%-to-0%.

The authors should also define whether exact agreement refers to correctness indicators, canonical answers, or full generated text.

### 4.13 Remaining numerical and limitation checks

| Claim | Audit result |
|---|---|
| 3.04×–5.85× policy spread | Compatible with underlying integer counts of 85/28 and 76/13. |
| M24 to M48 oracle gains | Correct from domain-level oracle averages. |
| Dream oracle improvement | Approximately +10.67 pp, correct. |
| Confidence gaps on LLaDA | .9205−.8730=.0475 and .9238−.8895=.0343, correct. |
| Collision maximum of 81.4% | Consistent with the stated Dream range, raw collision counts unavailable. |
| Cross-domain Spearman results | Broadly consistent with conventional \(M=24\) approximations. |
| Dev-confirmatory rank correlations | Reported significance plausible at \(M=48\). |
| OSE temperature inversion | Domain-specific OSE scores are missing. |
| MaskCross pair count | \(57+58=115\), correct. |
| MaskCross mutation ratios | 3.53× and 2.01×, consistent with rounding. |
| MaskCross OSE ratios | 3.58× and 5.30×, consistent with rounding. |
| MaskCross rescue rates | Require additional denominators or averaging beyond 57 and 58 binary trials. |
| LLaDA M24 highest Cov result | Exact-PF Cov exceeds MO-Cov in both metrics in the supplied summary. |
| Memetic zero gain at M24 | Knee accuracy unchanged, LLaDA HV3 improves from .4720 to .4802. |
| LLaDA M48 best Unified-CV Vote/SHV | Correct among the listed methods. |
| Consistent dominance over top-k and antithetic | Contradicted by multiple reported Vote results. |
| K8 and LODO claims | Insufficient detailed evidence for independent reproduction. |

The five listed limitations are relevant but incomplete. Missing limitations include stochastic policy caching, test-time randomness, confidence calibration, multiple-testing uncertainty, possible selection bias across method variants, and limited evidence for the incremental contribution of evolution.

---

## 5. Questions for Authors

1. **Theorem 1:** How does the proof handle two different verifier-correct Countdown expressions receiving one vote each? Are all correct expressions mapped to one canonical answer class?

2. **Pareto recovery:** What exactly matched exhaustive enumeration on five of five folds? Please provide front membership, precision, recall, and symmetric differences for every fold and seed.

3. **Statistical unit:** Why do several CV metrics imply fractional successes among 150 unique prompts? Which dimensions were averaged, and which predictions entered Wilson and McNemar calculations?

4. **Multiplicity:** What was the prespecified confirmatory hypothesis family? Which results survive Holm correction under that family?

5. **Evolutionary contribution:** How do the authors explain Random Pareto outperforming MO-Knee on HV3 in three of four reported settings?

6. **Third objective:** What evidence establishes that collision-aware SQD improves generalization, given the results without \(f_3\) and the identical confirmatory performance of Unified-CV and default Knee?

7. **ECM:** Can the authors provide every OSE curve coordinate, interpolation rule, aggregation order, and handling of nonmonotonic curves?

8. **Transfer:** Which source and target prompts overlap across architectures? Are all hyperparameters, normalization statistics, and comparator choices selected exclusively from the source?

9. **Precision audit:** Which statistical test produces \(p<10^{-10}\) for Dream's \(\rho=.8541\) with 24 policies?

10. **Computational accounting:** How do the individual rollout categories sum to 45,600, and what are the measured CPU search times and realized inference costs?

11. **Stochasticity:** Are the selected teams evaluated on fresh stochastic rollouts? How sensitive are results to the extraction seed?

12. **MaskCross:** What are the rescue-rate denominators, number of descendants per pair, paired confidence intervals, and statistical tests?

---

## 6. Actionable Improvements for Camera-Ready

### Essential corrections

1. **Repair Theorem 1** using maximum correct-answer multiplicity, or establish a single-correct-class canonicalization assumption.

2. **Correct the Pareto-recovery narrative.** Report exact membership comparisons. Use approximate recovery or equivalent held-out HV terminology where justified.

3. **Resolve the CV aggregation inconsistency.** Provide a task-by-fold-by-seed evaluation specification and recompute confidence intervals using the appropriate statistical unit.

4. **Report raw and adjusted significance together.** Explicitly separate exploratory and confirmatory hypotheses and disclose all comparison families.

5. **Correct and document ECM.** Publish the four OSE coordinates per model, metric and evaluation split, together with interpolation pseudocode.

6. **Reconcile the precision significance discrepancies, rollout accounting and LaTeX errors.**

### Experiments needed to support the central EML contribution

7. Evaluate NSGA-II, random Pareto, greedy selection, DPP, scalarization and local search using identical objective evaluations, initialization resources, and multiple independent search seeds.

8. Enumerate M48 K4 if computationally feasible. This would provide an exceptionally useful intermediate-scale benchmark for exact Pareto approximation.

9. Report repeated-seed K8 convergence with uncertainty bands, final archive quality, unique evaluations and wall-clock time.

10. Separate the contribution of each design choice through controlled ablations of SoftPass, SmoothVote, SQD, collision weighting, and the evolutionary optimizer.

11. Evaluate selected teams using fresh stochastic trajectories to quantify robustness beyond the cached bank.

12. Provide a fixed-test-set learning curve to investigate the proposed finite-sample explanation for Dream.

### Presentation and framing

The manuscript would benefit from a narrower central claim:

> Offline selection of heterogeneous unmasking policies can improve coverage and consensus over fixed-temperature order sampling, while evolutionary optimization provides a flexible way to construct alternative coverage–consensus trade-offs.

That claim is substantially better supported by the supplied evidence. Stronger claims concerning exact recovery, consistent superiority, statistical equivalence, and marginal-preserving sampling require further demonstration.

Several of these changes are substantive research revisions. I would not regard all of them as routine camera-ready edits.

---

## 7. Numeric Scores

| Criterion | Score | Rationale |
|---|---:|---|
| **Overall** | **4/10** | Promising application with unresolved central mathematical and empirical claims. |
| **Confidence** | **5/5** | Direct counterexample and independently reproducible numerical inconsistencies. |
| Novelty | 6/10 | Interesting dLLM policy-team representation and integration of established ensemble-selection techniques. |
| Technical Soundness | 4/10 | Valid SoftPass and PSD reasoning, incorrect collision theorem and unsupported exact-recovery claim. |
| EML/GECCO Fit | 9/10 | Strong alignment with evolutionary ensemble selection and multi-objective optimization. |
| Experiments & Baselines | 6/10 | Broad comparator coverage and separate holdout, weakened by incomplete protocols and missing scalability evidence. |
| Statistical Rigor & Claim-Evidence | 3/10 | Unresolved aggregation, multiplicity, ECM and significance discrepancies. |
| Clarity & Story | 6/10 | Clear motivation and coherent pipeline, excessive claims and insufficient operational definitions. |
| **Recommendation** | **Weak Reject** | **Substantial revision required.** |

### Final assessment

MO-EvoTeam addresses an interesting problem with a promising representation, meaningful experimental investment, and strong topical fit for GECCO. The confirmatory gains against fixed-temperature OSE are credible at the descriptive and nominal-test levels.

My recommendation is driven by three independent problems: **the invalid plurality theorem, the contradiction between exact Pareto-recovery claims and reported archive results, and the unresolved statistical aggregation protocol.** The additional absence of convincing evidence that NSGA-II improves over simpler policy selectors makes these issues particularly consequential for an EML submission.

I would support reconsideration of a substantially revised version that resolves these problems and establishes the incremental value of evolutionary search.
tokens used
64,250
# GECCO 2027 — Double-Blind Program Committee Review

**Submission:** MO-EvoTeam: Multi-Objective Evolution of Transferable Complementary Unmasking Order Teams for Masked Diffusion Language Models  
**Primary track:** EML  
**Secondary track:** EMO  
**Recommendation:** **Weak Reject (4/10)**  
**Reviewer confidence:** **5/5**

**Scope of review.** I examined exclusively the five authorized submission files. I independently checked the mathematical arguments, numerical consistency of the 98 cross-validation result rows, 94 reported Wilson intervals, 36 confirmatory McNemar comparisons, combinatorial counts, and correspondence between the manuscript and experimental summary. Raw predictions, execution logs, figures, implementation details, and external publications were outside the permitted evidence. Accordingly, I distinguish demonstrable errors from claims that remain unverifiable.

---

## 1. Summary

The paper proposes MO-EvoTeam, an offline evolutionary framework for selecting complementary unmasking policies for frozen masked diffusion language models. It combines a factorized policy bank with fixed-cardinality NSGA-II optimizing softened coverage, expected plurality accuracy, and a determinant-based quality-diversity objective. Experiments on LLaDA-8B and Dream-7B report improvements over fixed-temperature Order-Space Exploration, cross-architecture transfer, and substantial reductions in candidate evaluations relative to exhaustive enumeration. The application is interesting and appropriate for GECCO, but an incorrect theorem, inconsistencies in the reported Pareto recovery, inadequately documented statistical aggregation, and weak evidence for the incremental benefit of evolutionary optimization prevent acceptance in its present form.

---

## 2. Strengths

### S1. Interesting and practically relevant evolutionary representation

Representing an individual as a fixed-cardinality subset of decoding policies is a sensible application of evolutionary ensemble selection. The genotype is compact, interpretable, and compatible with different frozen architectures.

The separation between expensive GPU inference and inexpensive CPU search is particularly attractive. Once the correctness and answer matrices have been extracted, alternative objectives, subset selectors, and evolutionary operators can be evaluated without additional model inference.

This is a credible EML contribution.

### S2. Substantial empirical evidence of policy sensitivity

The factorial characterization provides useful observations.

- LLaDA single-policy accuracy spans approximately 18.7%–56.7%.
- Dream spans approximately 8.7%–50.7%.
- The `center_out·margin·t0` policy achieves 80% on LLaDA Sudoku and 0% on Dream Sudoku in FP16.
- The corresponding NF4 results are 78% and 0%.

The architecture-dependent reversal is compelling descriptive evidence. The reported domain-dependent behavior also provides a reasonable motivation for complementary ensembles.

### S3. Considerably stronger baseline coverage than a typical preliminary application paper

The submission includes:

- Fixed and train-tuned OSE.
- ReMDM and EB-Sampler.
- Random, antithetic, individual-accuracy, greedy and DPP selectors.
- Single-objective evolution and scalarization.
- Random Pareto search.
- Exhaustive enumeration.
- Objective and memetic ablations.

The inclusion of an exhaustive small-instance comparator and a separate confirmatory evaluation is particularly welcome.

### S4. The confirmatory evaluation contains genuine positive evidence

The reported confirmatory gains over fixed-temperature OSE are numerically correct.

| Backbone | Metric | MO-Knee | OSE-K4 | Difference |
|---|---|---:|---:|---:|
| LLaDA | Pass@4 | .7733 | .6933 | +8.00 pp |
| LLaDA | Vote@4 | .6600 | .5533 | +10.67 pp |
| Dream | Pass@4 | .7200 | .6333 | +8.67 pp |
| Dream | Vote@4 | .5467 | .4600 | +8.67 pp |

All four nominal McNemar results are compatible with these margins. The problems arise primarily in multiplicity handling, interpretation, and attribution of the improvement to evolution.

### S5. Useful negative results and partial acknowledgment of limitations

The MaskCross pilot, weaker Dream results at larger bank size, and failure on leave-one-domain-out Countdown are scientifically informative. Reporting them improves the submission.

The paper also acknowledges the absence of statistically demonstrated superiority over greedy selection and DPP, although other parts of the manuscript overstate what this implies.

---

## 3. Weaknesses & Concerns

### Critical

#### C1. Theorem 1 is false under the paper's stated voting semantics

**Location:** `main.tex`, lines 161–166 and 187–197.

The paper explicitly permits multiple distinct valid answers, particularly for Countdown. The theorem nevertheless assumes that all correct policies contribute to the same plurality count.

Consider a four-policy team producing

| Policy | Answer | Correct? |
|---|---|---|
| 1 | \(A\) | Yes |
| 2 | \(B\) | Yes |
| 3 | \(X\) | No |
| 4 | \(Y\) | No |

All four answers are distinct. There are two correct policies, but each answer receives one vote. A deterministic confidence tie-break can select \(X\), and uniform tie-breaking fails with probability \(1/2\).

Meanwhile,

\[
m_i(S)=2,\qquad
\sum_{\{a,b\}\subset S} Z_{ab}^{(i)}=0.
\]

The claimed inequality therefore fails.

This directly affects a named theoretical contribution and the motivation for the collision-aware objective. A corrected theorem is possible, as discussed in Section 4.

#### C2. The headline claim of exact Pareto-front recovery contradicts the supplied results

**Location:** `main.tex`, lines 55, 235, 242, 334, 339; experimental summary, lines 10–18 and 42–50.

The manuscript repeatedly claims exact Pareto recovery on five of five folds for both architectures.

The supplied results show:

| Model | Method | Mean PF size | HV3 | Full HV |
|---|---|---:|---:|---:|
| LLaDA | Exact-PF | 20.0 | .4802 | .4991 |
| LLaDA | MO-Knee | 19.6 | .4720 | .4991 |
| Dream | Exact-PF | 18.6 | .3542 | .4138 |
| Dream | MO-Knee | 18.5 | .3542 | .4138 |

The LLaDA coverage-selected teams also differ:

- Exact-PF Cov achieves .7400/.6267.
- MO-Cov achieves .7373/.6200.

Identical rounded full hypervolume does not establish equality of Pareto sets. Identical Knee performance does not establish equality of archived teams.

Moreover, a mean PF size of 18.5 cannot arise from five integer-valued front sizes without another averaging dimension.

The memetic variant more closely matches exhaustive enumeration, including its LLaDA HV3. The paper appears to conflate several definitions of recovery.

**The exact-recovery claim must be withdrawn or demonstrated directly through fold-level set comparisons.**

#### C3. Reported CV results are incompatible with the stated single-prediction-per-task protocol

The primary evaluation is described as 150 unique out-of-fold tasks per model, with binary Pass and deterministic Vote outcomes.

Such accuracies must be integer multiples of \(1/150\), subject to rounding.

Multiple entries violate this requirement.

| Configuration | Reported metric | Implied successes out of 150 |
|---|---|---:|
| LLaDA M24 MO-Cov | Pass .7373 | 110.595 |
| LLaDA M24 MO-Vote | Vote .5613 | 84.195 |
| Dream M24 MO-Vote | Pass .6453 | 96.795 |
| LLaDA M48 MO-Knee | Vote .5907 | 88.605 |
| Dream M48 MO-Knee | Pass .6373 | 95.595 |
| Dream M48 MO-Knee | Vote .4747 | 71.205 |
| Dream M48 MO-Vote | Pass .6280 | 94.200 |

Nine of the 98 CV rows contain at least one incompatible Pass, Vote, or Z-Vote value.

These values are consistent with an additional averaging dimension, possibly five evolutionary seeds. That would be a reasonable experimental design, but it requires explicit reporting and a corresponding statistical procedure.

The current description prevents verification of the claimed absence of pseudo-replication and leaves the relationship between reported means, Wilson intervals, and paired tests unresolved.

### Major

#### M1. The confirmatory significance narrative does not establish the stated multiplicity-controlled result

The manuscript advertises Holm–Bonferroni correction, while the confirmatory table marks nominal exact McNemar significance.

For the four headline comparisons against fixed-temperature OSE, only one survives Holm correction across those four comparisons.

| Comparison | Raw \(p\) | Holm-adjusted \(p\) |
|---|---:|---:|
| LLaDA Vote | .00904 | **.03616** |
| Dream Vote | .01916 | .05747 |
| LLaDA Pass | .03570 | .07140 |
| Dream Pass | .04703 | .07140 |

If the family includes all 32 external-baseline comparisons in the confirmatory table, only LLaDA Pass against `topk_indiv` survives at 5%.

The appropriate family depends on the prespecified hypotheses. The paper does not supply such a specification.

The authors may report nominal results or justify a particular confirmatory testing strategy, including a genuinely prespecified conjunctive hypothesis. They cannot present the current collection of individual comparisons as established Holm-controlled discoveries.

#### M2. The experimental evidence does not demonstrate that evolutionary optimization is necessary

This is my central GECCO-specific concern.

The strongest contribution appears to be the construction and supervised selection of a heterogeneous policy bank. The evidence for the additional value of NSGA-II is substantially weaker.

The cardinality-matched HV3 results are revealing.

| Setting | MO-Knee | Random Pareto | Scalarized sweep | DPP | Greedy |
|---|---:|---:|---:|---:|---:|
| LLaDA M24 | **.4720** | .4462 | .4489 | .4236 | .4251 |
| Dream M24 | .3542 | **.3791** | .3653 | .3629 | .3673 |
| LLaDA M48 | .4432 | **.4856** | .4458 | .4433 | .4051 |
| Dream M48 | .3162 | .3476 | .3424 | **.3553** | .3371 |

MO-Knee loses to matched-budget Random Pareto in three of four configurations. It also loses to scalarization in three of four.

The confirmatory set reinforces this concern.

- LLaDA greedy and DPP match MO's Pass and exceed its Vote by two percentage points.
- Dream DPP trails MO by only one correct Pass instance.
- Dream EB-Sampler and individual top-k achieve .580 Vote against MO's .5467.

The paper establishes that complementary policy selection is promising. It does not establish a reliable practical advantage for the proposed evolutionary optimizer.

#### M3. The proposed collision-aware objective lacks convincing empirical support

The third objective is presented as central to the anti-overfitting contribution. Its benefit is inconsistent.

| Setting | MO-Knee HV3 | Without \(f_3\) | Difference |
|---|---:|---:|---:|
| LLaDA M24 | .4720 | .4489 | +.0231 |
| Dream M24 | .3542 | .3693 | −.0151 |
| LLaDA M48 | .4432 | .4504 | −.0072 |
| Dream M48 | .3162 | .3233 | −.0071 |

Removing \(f_3\) improves HV3 in three of four settings.

Furthermore, the default SQD variant sets \(\alpha_w=0\), so its objective contains no wrong-answer collision term. The confirmatory Unified-CV selects zero on LLaDA and .35 on Dream, yet its aggregate results equal the default Knee results on both models.

The manuscript needs to distinguish evidence for determinant regularization, evidence for wrong-answer collision awareness, and evidence for the overall policy-bank approach.

#### M4. ECM and the amortization argument are insufficiently specified and partially inconsistent

The paper claims exact piecewise-linear interpolation along OSE performance at \(K=2,4,8,12\). The complete curves and computational procedure are absent.

Several reported values cannot be recovered by straightforward interpolation of the reported aggregate results.

For example, Dream M24 Pass gives

\[
\mathrm{ECM}
=
1+\frac{0.6533-0.5867}{0.6933-0.5867}
\approx1.625,
\]

while the paper reports 1.44.

More seriously, LLaDA M24 Vote reaches .600 against OSE's .5333 at \(K=4\) and approximately .553 at \(K=8\). A reported ECM of 1.76 corresponds to \(K=7.04\), which cannot reach .600 under linear interpolation between those two points.

Averaging separately interpolated fold-level values could produce different results. That procedure is undocumented.

Consequently, the claimed 398-query break-even remains conditional on an unverified ECM estimate.

#### M5. The precision audit contains an implausible significance claim and overstates robustness

For the stated 24 policies, Dream's \(\rho=.8541\) yields approximately

\[
p=1.10\times10^{-7}
\]

under the conventional two-sided Spearman \(t\)-approximation. The manuscript reports \(p<10^{-10}\). The summary reports literal \(p=0.0\) for both architectures.

The discrepancy requires explanation.

Domain-specific precision stability is also considerably weaker than the overall narrative suggests. Dream Countdown has \(\rho=.2831\), and LLaDA Countdown has \(\rho=.4774\).

The conclusion that high Sudoku invalidity stems primarily from order and formatting is plausible but remains a causal interpretation unsupported by a controlled decomposition.

#### M6. Transfer and scalability evidence is incomplete

The summary contains detailed M24 and M48 K4 tables, but no corresponding detailed tables for:

- M48 K8.
- Cross-model transfer.
- Leave-one-domain-out transfer.
- OSE scaling curves.
- Per-fold convergence.
- Per-seed Pareto recovery.

The K8 search space is genuinely large. The manuscript nevertheless supplies insufficient evidence that approximately 2,525 evaluations recover a high-quality approximation to its front.

The LLaDA-to-Dream transfer significance results also require clarification. If the comparator is the reported Dream OSE-Tuned CV baseline, .5067 versus .4867 represents only three additional successes. An exact two-sided McNemar test cannot yield \(p=.0385\) from a three-success difference. A differently tuned transfer baseline could explain this discrepancy, but its score and selection protocol are missing.

#### M7. Reproducibility is inadequate for an evolutionary computation submission

Important missing details include:

- Actual NSGA-II population size and generation count.
- Number and identities of evolutionary seeds.
- Parent selection and tournament configuration.
- Archive management and duplicate handling.
- Complete crossover and repair procedures.
- Objective normalization and Knee tie-breaking.
- Definition and implementation of the extended positional priors.
- The token commitment schedule \(k_t\).
- DPP kernel construction and subset selection algorithm.
- Greedy, antithetic and random baseline implementations.
- OSE temperature selection criterion.
- ReMDM and EB-Sampler schedules and realized inference costs.
- Z-Vote definition and training-only calibration procedure.
- Canonical answer extraction for every domain.

These details materially affect both reproducibility and fairness.

### Minor

1. **The phrase “non-enumerable M48” is misleading.** The K4 space contains 194,580 subsets, only about 18.3 times the enumerated M24 space. The authors should benchmark exhaustive K4 evaluation before declaring it impractical.

2. **The related-work section claims marginal-preserving complementarity.** The proposed heterogeneous policies have different priorities and noise distributions. No target marginal distribution or proof of preservation is supplied.

3. **“Training-free” requires qualification.** Backbone weights are frozen, but team selection uses labeled development examples and verifier outcomes.

4. **“Exact Wilson” is incorrect terminology.** Wilson score intervals are approximate confidence intervals.

5. **The bibliography contains 37 entries, all cited.** Its introductory comment claims 36 entries and a 25/11 publication split. There are 11 `@misc` entries and 26 remaining entries. External bibliographic accuracy cannot be established from the authorized files.

6. **There are unescaped LaTeX ampersands** in `main.tex` lines 75 and 237. These should be corrected before compilation.

7. The paper frequently uses “majority” and “plurality” interchangeably. The implemented aggregation rule is plurality.

---

## 4. Mathematical & Statistical Rigor Audit

### 4.1 Proposition 1 — SoftPass

**Verdict: Correct with a necessary domain clarification.**

Define

\[
g(m)=\frac{1-\delta^m}{1-\delta^K},
\qquad 0<\delta<1.
\]

The discrete marginal gain is

\[
g(m+1)-g(m)
=
\frac{(1-\delta)\delta^m}{1-\delta^K}.
\]

It is positive and decreasing. Since \(m_i(S)\) is a nonnegative modular function, the resulting sum is monotone and submodular.

Both limits are correct:

\[
\lim_{\delta\to0^+}g(m)=\mathbf 1[m>0],
\]

\[
\lim_{\delta\to1^-}g(m)=\frac{m}{K}.
\]

The normalization to \([0,1]\) requires \(|S|\le K\), or equivalently \(m_i(S)\le K\). On the unrestricted power set, the upper bound fails whenever \(m_i(S)>K\).

The proposition should explicitly distinguish the unrestricted submodular extension from the cardinality-constrained feasible domain.

The choice \(\delta=1/K\) is reasonable but heuristic. No theoretical or empirical comparison justifies its optimality.

### 4.2 SmoothVote

**Verdict: Correct expectation, incomplete alignment with deployment.**

The objective

\[
\frac{\sum_{a\in\mathcal T_i}c_i(a)}
{\max(1,|\mathcal T_i|)}
\]

correctly represents expected accuracy under uniform tie-breaking among distinct valid plurality winners.

It correctly returns zero when all predictions are invalid, assuming the numerator is an empty sum.

However, deployment uses deterministic summed confidence. The training objective is consequently an unbiased estimate of a different decision rule.

The distinction matters because the reported tie rates are substantial:

- OSE-K4 reaches 44% on both models.
- MO reaches approximately 25%.

The expression “de-biased” needs a precise estimand. A comparison between uniform ties, deterministic confidence ties, and calibrated ties would directly address this issue.

The LLaDA tie rate of 25.9% also cannot arise from a single set of 150 binary tie indicators, reinforcing the unidentified averaging issue.

### 4.3 Theorem 1 — Wrong-answer collision bound

**Verdict: Incorrect as stated.**

The counterexample in C1 is sufficient to invalidate the theorem.

A valid repair defines

\[
r_i(S)=
\max_{a:c_i(a)=1}
\sum_{j\in S}\mathbf 1[Y_{ij}=a],
\]

with \(r_i=0\) if there is no correct answer.

Whenever plurality fails and \(r_i\ge2\), a wrong winning answer must occur at least \(r_i\) times. Thus

\[
\mathbf 1[\mathrm{VoteFail}\land r_i\ge2]
\le
\sum_{\{a,b\}\subset S}Z_{ab}^{(i)}.
\]

Taking expectations yields the corrected bound.

A stronger version follows for \(s\ge2\):

\[
\Pr[\mathrm{VoteFail}\land r_i\ge s]
\le
\frac{\sum_{\{a,b\}\subset S}W_{ab}}
{\binom{s}{2}}.
\]

The original formulation using \(m_i\) is valid if all correct answers collapse into one canonical class. The submission must establish this property for every verifier.

Two additional qualifications are essential:

- The empirical training matrix \(W\) establishes a bound under the empirical training distribution. Generalization to unseen tasks requires additional assumptions.
- The bound can exceed one and become vacuous. Its empirical tightness should be reported.

Finally, maximizing the log determinant does not directly minimize the collision sum appearing in the theorem. The connection currently provides motivation rather than an optimization guarantee.

### 4.4 \(W_{\mathrm{psd}}\), SQD and log-determinant properties

**Verdict: Mathematically sound.**

Define an indicator vector for every task-answer pair,

\[
u_{i,y,j}=\mathbf 1[C_{ij}=0,\ Y_{ij}=y].
\]

Then

\[
W=\frac1n\sum_i\sum_y u_{i,y}u_{i,y}^{\top}
\succeq0.
\]

The proposed diagonal adjustment is nonnegative and preserves positive semidefiniteness.

The correctness cosine matrix is PSD under the stated zero-column convention, which amounts to assigning mutually orthogonal unit vectors to zero-norm policies.

For \(\alpha_w\in[0,1]\), the convex combination remains PSD. Consequently,

\[
L=\operatorname{diag}(q)S\operatorname{diag}(q)
+\varepsilon I\succ0.
\]

The principal-submatrix log determinant is submodular for positive-definite \(L\), and monotonicity is not generally guaranteed.

One conceptual mismatch remains. The descriptive collision statistic conditions on both answers being wrong and valid. The optimization matrix uses unconditional wrong-answer agreement and includes shared invalid outputs. These quantities should be separately named and analyzed.

### 4.5 Five-fold CV and Wilson intervals

**Verdict: Good design intention, unresolved implementation.**

The nominal sample arithmetic is correct.

| Quantity | Verified value |
|---|---:|
| Development examples/model | 150 |
| Confirmatory examples/model | 150 |
| Domains | 3 |
| Examples/domain/split | 50 |
| Outer training size | 120 |
| Outer test size | 30 |
| Combined model-task evaluations | 600 |

I recalculated the supplied Wilson intervals.

Of the 94 reported CV Vote intervals, 89 correspond to Vote rates compatible with integer successes out of 150. All 89 reproduce to the displayed precision.

Five additional intervals correspond to fractional Vote rates. Two examples do not even match the nearest integer success count.

| Summary row | Vote | Reported CI | Wilson CI from nearest count |
|---|---:|---|---|
| LLaDA M48 Knee | .5907 | [.507, .662] | [.513, .669] |
| LLaDA M48 Vote | .5893 | [.500, .656] | [.507, .662] |

This suggests that the reported intervals and reported means may represent different aggregations.

Furthermore, out-of-fold predictions share overlapping training data. Unique test prompts remove repeated test-instance counting, but they do not automatically establish independence of all prediction errors.

The paper should distinguish task-level uncertainty, decoder randomness, and evolutionary search variability.

### 4.6 Nadeau–Bengio corrected tests

**Verdict: Reported results provide no significant HV3 advantage.**

The usual corrected statistic for \(r\) repeated train/test splits is approximately

\[
t=
\frac{\bar d}
{\sqrt{\left(\frac1r+
\frac{n_{\mathrm{test}}}{n_{\mathrm{train}}}\right)s_d^2}}.
\]

For ten 80/20 splits, the variance multiplier would be \(0.10+0.25=0.35\).

The summary reports the following corrected \(p\)-values.

| Setting | Random Pareto | Sweep | DPP | Greedy | OSE |
|---|---:|---:|---:|---:|---:|
| LLaDA M24 | .6038 | .4145 | .9925 | .9006 | .1636 |
| Dream M24 | .6642 | .5651 | .6889 | .7248 | .4292 |
| LLaDA M48 | .5135 | .8280 | .5623 | .3079 | .0972 |
| Dream M48 | .6776 | .6789 | .7451 | .5449 | .4393 |

None of the 20 comparisons is significant at .05, even before multiple-comparison correction.

The split-level differences, variance estimates, train/test proportions, and degrees of freedom are unavailable. Independent reproduction of these \(p\)-values is therefore impossible.

These results should appear prominently in the manuscript. They materially qualify the argument for superior evolutionary front quality.

### 4.7 McNemar and Holm–Bonferroni

**Verdict: Raw arithmetic is credible, adjusted inference is inadequately reported.**

For discordant paired outcomes \(b,c\), the exact two-sided McNemar probability is

\[
p=\min\left(
1,\,
2\Pr[\operatorname{Binomial}(b+c,1/2)
\le\min(b,c)]
\right).
\]

The two reported development comparisons reproduce exactly:

| Comparison | Discordant outcomes | Recomputed \(p\) |
|---|---:|---:|
| LLaDA M24 Pass vs EB | 19:5 | .006611 |
| LLaDA M24 Vote vs top-k | 12:3 | .035156 |

All 36 confirmatory \(p\)-values are compatible with their reported margins and at least one feasible paired contingency table.

The four fixed-OSE results imply the following discordant outcomes.

| Comparison | MO wins | MO losses | Exact \(p\) |
|---|---:|---:|---:|
| LLaDA Pass | 20 | 8 | .035698 |
| LLaDA Vote | 25 | 9 | .009041 |
| Dream Pass | 25 | 12 | .047031 |
| Dream Vote | 20 | 7 | .019157 |

The Dream Pass comparison against OSE-Tuned, despite identical aggregate OSE Pass accuracy, is compatible with 20:7 discordances and \(p=.019157\). This is statistically possible because paired overlap can differ.

The authors should report the full discordance tables, prespecified comparison families, and adjusted probabilities.

Failure to reject a null hypothesis also does not demonstrate statistical equivalence. Claims of “competitive parity” need either a prespecified equivalence margin or more cautious descriptive language.

### 4.8 HV3 and Pareto evaluation

**Verdict: Sensible motivation, insufficient definition and inconsistent interpretation.**

All 98 supplied SHV values are compatible with the product of the underlying aggregate Pass and Vote rates to reported rounding.

All reported HV3 values are no greater than their corresponding full-front HV values.

However, singleton methods frequently have different SHV and HV3 values. For instance:

- LLaDA OSE-K4 has SHV .3733 and HV3 .3809.
- Dream DPP has SHV .3600 and HV3 .3629.

This is consistent with computing the product of aggregate means for SHV and averaging fold-level products for HV3. The paper never establishes that definition.

The manuscript must specify:

1. The hypervolume reference point.
2. Whether values are calculated per fold or after pooling.
3. Whether fronts are evaluated in two or three objectives.
4. How duplicate Knee, Cov and Vote points are handled.
5. How archives containing fewer than three unique points are handled.
6. Whether test-set information is used to discard dominated candidates.

The distinction between training-objective front recovery and held-out two-dimensional hypervolume is especially important.

### 4.9 Search-space size, candidate budget and inference cost

**Verdict: Combinatorial arithmetic is correct. Several interpretations require qualification.**

| Quantity | Independent calculation |
|---|---:|
| \(\binom{24}{4}\) | 10,626 |
| \(\binom{48}{4}\) | 194,580 |
| \(\binom{48}{8}\) | 377,348,994 |
| M24 LLaDA evaluation ratio | 8.168× |
| M24 Dream evaluation ratio | 8.937× |
| M24 extraction, \(120\times24\) | 2,880 |
| M48 extraction, \(150\times48\) | 7,200 |

The reported 8.2×–8.9× candidate-evaluation ratios are correct.

Actual runtime speedup is unestablished. NSGA-II incurs selection, crossover, archive, and duplicate-management overhead. Exhaustive evaluation may benefit from vectorization.

At K8, 2,525 evaluations cover approximately **0.000669%** of the search space. This makes convergence and repeated-seed analyses particularly important.

The 45,600-rollout total also needs an explicit accounting. With 600 model-task evaluations, it implies 76 rollouts per evaluation on average. A straightforward additive interpretation of 48 bank members, 12 dedicated OSE draws, 12 additional temperature-sweep draws, four ReMDM draws and four EB-Sampler draws gives 80. Reuse or unequal allocations may explain the difference.

The reported `NaN=0`, B200 execution and batch parity cannot be independently verified. Four parity examples constitute a useful smoke test.

### 4.10 ECM and amortized break-even

**Verdict: Break-even arithmetic passes conditionally. The underlying ECM does not.**

Using the paper's stated Dream ECM,

\[
4(2.81-1)=7.24
\]

saved trajectories per query, and

\[
2880/7.24=397.79.
\]

Thus the approximately 398-query calculation is internally correct.

Its practical meaning depends on:

- Correct ECM interpolation.
- Comparable per-trajectory costs.
- The evaluation domain mixture.
- The distinction between sequential NFE and realized parallel latency.
- The comparator's own offline tuning cost.

The zero-shot target extraction argument is plausible conditional on a fully source-selected team and no target-model calibration.

### 4.11 Confirmatory set

**Verdict: Valuable evaluation, limited evidence of evolutionary superiority.**

The confirmatory accuracies all correspond to valid integer counts.

| Method | LLaDA Pass | LLaDA Vote | Dream Pass | Dream Vote |
|---|---:|---:|---:|---:|
| MO-Knee | 116/150 | 99/150 | 108/150 | 82/150 |
| DPP | 116/150 | 102/150 | 107/150 | 81/150 |
| Greedy | 116/150 | 102/150 | 106/150 | 84/150 |
| OSE-Tuned | 109/150 | 97/150 | 95/150 | 82/150 |
| ReMDM | 113/150 | 97/150 | 101/150 | 82/150 |
| EB-Sampler | 115/150 | 96/150 | 100/150 | 87/150 |

MO's Dream Pass result is indeed the highest among the reported methods, by one instance over DPP.

Approximate Wilson intervals for MO are:

| Model | Pass@4 | Vote@4 |
|---|---|---|
| LLaDA | [.700, .833] | [.581, .731] |
| Dream | [.643, .786] | [.467, .624] |

The claim that Dream performance rebounds because training size increases from 120 to 150 is unsupported. The evaluation tasks change simultaneously. A controlled learning curve on a fixed test population is necessary to establish that explanation.

The asserted 0% prompt overlap and untouched status cannot be verified from the provided aggregate files.

### 4.12 FP16 versus NF4

**Verdict: Descriptive aggregate results are internally consistent, with important qualifications.**

The domain-level means reproduce the reported overall statistics to rounding.

| Backbone | NF4 accuracy | FP16 accuracy | Change | NF4 invalid | FP16 invalid |
|---|---:|---:|---:|---:|---:|
| LLaDA | .4058 | .4175 | +1.17 pp | .0500 | .0608 |
| Dream | .2717 | .3069 | +3.52 pp | .1603 | .1422 |

The Dream Sudoku improvement is approximately 9.25 percentage points. Its invalid rate decreases by approximately 6.83 points.

However:

- LLaDA Sudoku invalidity increases from .1425 to .1767.
- Dream Countdown accuracy decreases from .2067 to .1450.
- LLaDA Countdown decreases from .3050 to .2950.
- Dream exact agreement is only .7825, implying 21.75% disagreement under the reported agreement definition.

The overall rank correlations are encouraging, though they mask substantial domain heterogeneity.

The abstract's statement that the 80%-to-0% inversion is confirmed “identically” across precisions is numerically inaccurate. NF4 gives 78%-to-0%.

The authors should also define whether exact agreement refers to correctness indicators, canonical answers, or full generated text.

### 4.13 Remaining numerical and limitation checks

| Claim | Audit result |
|---|---|
| 3.04×–5.85× policy spread | Compatible with underlying integer counts of 85/28 and 76/13. |
| M24 to M48 oracle gains | Correct from domain-level oracle averages. |
| Dream oracle improvement | Approximately +10.67 pp, correct. |
| Confidence gaps on LLaDA | .9205−.8730=.0475 and .9238−.8895=.0343, correct. |
| Collision maximum of 81.4% | Consistent with the stated Dream range, raw collision counts unavailable. |
| Cross-domain Spearman results | Broadly consistent with conventional \(M=24\) approximations. |
| Dev-confirmatory rank correlations | Reported significance plausible at \(M=48\). |
| OSE temperature inversion | Domain-specific OSE scores are missing. |
| MaskCross pair count | \(57+58=115\), correct. |
| MaskCross mutation ratios | 3.53× and 2.01×, consistent with rounding. |
| MaskCross OSE ratios | 3.58× and 5.30×, consistent with rounding. |
| MaskCross rescue rates | Require additional denominators or averaging beyond 57 and 58 binary trials. |
| LLaDA M24 highest Cov result | Exact-PF Cov exceeds MO-Cov in both metrics in the supplied summary. |
| Memetic zero gain at M24 | Knee accuracy unchanged, LLaDA HV3 improves from .4720 to .4802. |
| LLaDA M48 best Unified-CV Vote/SHV | Correct among the listed methods. |
| Consistent dominance over top-k and antithetic | Contradicted by multiple reported Vote results. |
| K8 and LODO claims | Insufficient detailed evidence for independent reproduction. |

The five listed limitations are relevant but incomplete. Missing limitations include stochastic policy caching, test-time randomness, confidence calibration, multiple-testing uncertainty, possible selection bias across method variants, and limited evidence for the incremental contribution of evolution.

---

## 5. Questions for Authors

1. **Theorem 1:** How does the proof handle two different verifier-correct Countdown expressions receiving one vote each? Are all correct expressions mapped to one canonical answer class?

2. **Pareto recovery:** What exactly matched exhaustive enumeration on five of five folds? Please provide front membership, precision, recall, and symmetric differences for every fold and seed.

3. **Statistical unit:** Why do several CV metrics imply fractional successes among 150 unique prompts? Which dimensions were averaged, and which predictions entered Wilson and McNemar calculations?

4. **Multiplicity:** What was the prespecified confirmatory hypothesis family? Which results survive Holm correction under that family?

5. **Evolutionary contribution:** How do the authors explain Random Pareto outperforming MO-Knee on HV3 in three of four reported settings?

6. **Third objective:** What evidence establishes that collision-aware SQD improves generalization, given the results without \(f_3\) and the identical confirmatory performance of Unified-CV and default Knee?

7. **ECM:** Can the authors provide every OSE curve coordinate, interpolation rule, aggregation order, and handling of nonmonotonic curves?

8. **Transfer:** Which source and target prompts overlap across architectures? Are all hyperparameters, normalization statistics, and comparator choices selected exclusively from the source?

9. **Precision audit:** Which statistical test produces \(p<10^{-10}\) for Dream's \(\rho=.8541\) with 24 policies?

10. **Computational accounting:** How do the individual rollout categories sum to 45,600, and what are the measured CPU search times and realized inference costs?

11. **Stochasticity:** Are the selected teams evaluated on fresh stochastic rollouts? How sensitive are results to the extraction seed?

12. **MaskCross:** What are the rescue-rate denominators, number of descendants per pair, paired confidence intervals, and statistical tests?

---

## 6. Actionable Improvements for Camera-Ready

### Essential corrections

1. **Repair Theorem 1** using maximum correct-answer multiplicity, or establish a single-correct-class canonicalization assumption.

2. **Correct the Pareto-recovery narrative.** Report exact membership comparisons. Use approximate recovery or equivalent held-out HV terminology where justified.

3. **Resolve the CV aggregation inconsistency.** Provide a task-by-fold-by-seed evaluation specification and recompute confidence intervals using the appropriate statistical unit.

4. **Report raw and adjusted significance together.** Explicitly separate exploratory and confirmatory hypotheses and disclose all comparison families.

5. **Correct and document ECM.** Publish the four OSE coordinates per model, metric and evaluation split, together with interpolation pseudocode.

6. **Reconcile the precision significance discrepancies, rollout accounting and LaTeX errors.**

### Experiments needed to support the central EML contribution

7. Evaluate NSGA-II, random Pareto, greedy selection, DPP, scalarization and local search using identical objective evaluations, initialization resources, and multiple independent search seeds.

8. Enumerate M48 K4 if computationally feasible. This would provide an exceptionally useful intermediate-scale benchmark for exact Pareto approximation.

9. Report repeated-seed K8 convergence with uncertainty bands, final archive quality, unique evaluations and wall-clock time.

10. Separate the contribution of each design choice through controlled ablations of SoftPass, SmoothVote, SQD, collision weighting, and the evolutionary optimizer.

11. Evaluate selected teams using fresh stochastic trajectories to quantify robustness beyond the cached bank.

12. Provide a fixed-test-set learning curve to investigate the proposed finite-sample explanation for Dream.

### Presentation and framing

The manuscript would benefit from a narrower central claim:

> Offline selection of heterogeneous unmasking policies can improve coverage and consensus over fixed-temperature order sampling, while evolutionary optimization provides a flexible way to construct alternative coverage–consensus trade-offs.

That claim is substantially better supported by the supplied evidence. Stronger claims concerning exact recovery, consistent superiority, statistical equivalence, and marginal-preserving sampling require further demonstration.

Several of these changes are substantive research revisions. I would not regard all of them as routine camera-ready edits.

---

## 7. Numeric Scores

| Criterion | Score | Rationale |
|---|---:|---|
| **Overall** | **4/10** | Promising application with unresolved central mathematical and empirical claims. |
| **Confidence** | **5/5** | Direct counterexample and independently reproducible numerical inconsistencies. |
| Novelty | 6/10 | Interesting dLLM policy-team representation and integration of established ensemble-selection techniques. |
| Technical Soundness | 4/10 | Valid SoftPass and PSD reasoning, incorrect collision theorem and unsupported exact-recovery claim. |
| EML/GECCO Fit | 9/10 | Strong alignment with evolutionary ensemble selection and multi-objective optimization. |
| Experiments & Baselines | 6/10 | Broad comparator coverage and separate holdout, weakened by incomplete protocols and missing scalability evidence. |
| Statistical Rigor & Claim-Evidence | 3/10 | Unresolved aggregation, multiplicity, ECM and significance discrepancies. |
| Clarity & Story | 6/10 | Clear motivation and coherent pipeline, excessive claims and insufficient operational definitions. |
| **Recommendation** | **Weak Reject** | **Substantial revision required.** |

### Final assessment

MO-EvoTeam addresses an interesting problem with a promising representation, meaningful experimental investment, and strong topical fit for GECCO. The confirmatory gains against fixed-temperature OSE are credible at the descriptive and nominal-test levels.

My recommendation is driven by three independent problems: **the invalid plurality theorem, the contradiction between exact Pareto-recovery claims and reported archive results, and the unresolved statistical aggregation protocol.** The additional absence of convincing evidence that NSGA-II improves over simpler policy selectors makes these issues particularly consequential for an EML submission.

I would support reconsideration of a substantially revised version that resolves these problems and establishes the incremental value of evolutionary search.
