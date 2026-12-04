# Phase 13-R: Statistical Discrepancy Reconciliation Report

**Benchmark Run ID:** `benchmark_100q_v1`  
**Repository:** `LLM_Hallucination_Evaluation`  
**Branch:** `master` | **HEAD:** `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8`  
**Audit Date:** 2026-11-29  
**Audit Scope:** Forensic reconciliation between Phase 11/12 validated statistics, Phase 13 report artifacts, and primary benchmark records.

---

## 1. Executive Summary & Audit Mandate

During the Phase 13 Reproducibility Audit, claims of "zero arithmetic discrepancies" were presented alongside numerical values that conflicted with previously approved Phase 11 and Phase 12 research benchmarks. This Phase 13-R audit was commissioned as a strictly read-only, forensic investigation to resolve every numerical discrepancy, reconstruct the exact calculation pathways, identify the mathematical root causes of divergence, establish authoritative values, and provide actionable recommendations for updating benchmark documentation.

### Core Audit Findings

1. **Primary Records are 100% Mathematically Consistent:** The primary benchmark records in `results/runs/benchmark_100q_v1/combined_results.json` remain completely frozen, uncorrupted, and reproducible. Every previously validated Phase 11 and Phase 12-F statistic (`0.286290` FLAN mean, `0.261589` Qwen pop std, `0.299495` FLAN pop std, `t = 11.368664`, `W = 253.0`, `p = 1.377e-14`, `d_z = 1.142594`) recalculates from the raw evaluation records with zero arithmetic error.
2. **Phase 13 Markdown Report vs. Chat Summary Divergence:** The Phase 13 deliverable on disk (`benchmark_100q_v1_reproducibility_report.md`) contained the correct inferential statistics (`t = 11.368664`, `W = 253.0`, `p = 1.377e-14`, `d_z = 1.142594`), but contained an ungrounded precision artifact in FLAN's mean (`0.286341`). In contrast, the conversational summary presented in chat (Step 2714) contained severe, ungrounded discrepancies (`0.2974`, `0.3242`, `t = 11.3533`, `W = 207.5`, `p = 1.09e-14`, `d = 1.1429`, and `mean hallucination rate = 0.2000`).
3. **Root Cause of Hallucination Rate Confusion:** The figure `0.2000` reported in Phase 13 is the **sample variance** ($s^2 = 0.2000$) of Qwen's context hallucination rate across the 20 context questions, which was conflated with the **macro mean context hallucination rate** (which is exactly **`0.4000`** for both models).
4. **Correction Required:** The Phase 13 report (`benchmark_100q_v1_reproducibility_report.md`) requires a targeted documentation correction in Section 7.2 to replace `0.286341` with the authoritative `0.286290` and to include explicit population and sample standard deviations.

---

## 2. Source Files and Record-Level Fields

The reconciliation utilized the following primary, secondary, and report artifacts:

| File Path | Role in Audit | Specific Fields / Columns Inspected |
|:---|:---|:---|
| `results/runs/benchmark_100q_v1/combined_results.json` | **Primary Record-Level Source** | `question_id`, `model_id`, `generated_answer`, `generation_status`, `generation_error`, `correctness_score`, `has_context`, `supported_claims`, `contradicted_claims`, `unsupported_claims`, `total_factual_claims`, `context_hallucination_rate`. |
| `results/runs/benchmark_100q_v1/model_summary.json` | Pipeline Summary Baseline | `reference_evaluation.correctness_score.mean`, `.std`, `.n`, `faithfulness_and_hallucination`. |
| `results/runs/benchmark_100q_v1/evaluation_results.json` | Evaluation Stage Source | `evaluation_metadata.correctness.correctness_score`, `evaluation_status`. |
| `results/runs/benchmark_100q_v1/hallucination_results.json`| Hallucination Stage Source | `claims`, `factual_claims_count`, `context_hallucination_rate`. |
| `results/evaluation_reports/benchmark_100q_v1_research_analysis.json` | Authoritative Phase 12-F Baseline | `overall_performance`, `matched_comparison`, `inferential_statistics`, `hallucination_and_faithfulness`. |
| `results/evaluation_reports/benchmark_100q_v1_reproducibility_report.md` | Phase 13 Deliverable under Audit | Section 7.2 (Core Metric Aggregates Table), Section 11 (Reproducibility Matrix). |

---

## 3. Exact Cohort Definitions and Denominators

To prevent denominator conflation across full-cohort, matched-pair, and context-grounded analyses, the cohorts are strictly defined as follows:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 BENCHMARK COHORT ARCHITECTURE                          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│  TOTAL EVALUATIONS (200 records: 100 Qwen, 100 FLAN-T5)                                │
│  ├── Full Qwen Cohort: 100 questions, 100 valid generations, 100 scored answers        │
│  └── Full FLAN-T5 Cohort: 100 questions, 99 valid generations, 1 empty (Q003)          │
│       ├── Valid Scored Subset: 99 questions (Q003 excluded from correctness mean)      │
│       └── Zero-Imputed Subset: 100 questions (Q003 imputed as 0.0 correctness)         │
│                                                                                        │
│  MATCHED PAIR COHORT (99 pairs)                                                        │
│  └── Q003 excluded from both models (Qwen had 1.0, FLAN was empty/unscored)            │
│       └── Valid Matched Pairs: N = 99 (Q001–Q002, Q004–Q100)                           │
│                                                                                        │
│  CONTEXT-GROUNDED HALLUCINATION COHORT (20 questions: Q066–Q085)                       │
│  ├── Qwen: 20 questions, 28 total claims extracted                                     │
│  └── FLAN-T5: 20 questions, 22 total claims extracted                                  │
│                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Exact Cardinality Verification:
- **Total Records:** Exactly 200 model-question records in `combined_results.json`.
- **Successful Generations:** Qwen = **100/100** (100%), FLAN-T5 = **99/100** (99.0%).
- **Empty / Error Generations:** Qwen = **0**, FLAN-T5 = **1** (Question `Q003`: `generation_status: "empty_response"`, `generation_error: "Model returned an empty response."`, `generated_answer: ""`).
- **Valid Correctness Score Denominator:**
  - Qwen: $N = 100$ (all 100 questions have non-null `correctness_score`).
  - FLAN-T5: $N = 99$ (Q003 has `correctness_score: null` / `None`).
- **Matched Pair Denominator:** Exactly $N = 99$. Q003 is excluded from both models to ensure symmetric, valid head-to-head comparison. An empty output is never silently treated as a successful scored response in matched analysis.
- **Context-Grounded Denominator:** Exactly $N = 20$ questions (`has_context: true`, Q066–Q085).
- **Non-Context Denominator:** Exactly $N = 80$ questions (`has_context: false`, Q001–Q065, Q086–Q100).

---

## 4. Recalculated Descriptive & Inferential Statistics

All calculations were performed in Python using 64-bit IEEE 754 floating-point arithmetic directly on `combined_results.json`.

### 4.1 Correctness Scores Across Full and Matched Cohorts

| Cohort / Metric | Exact Unrounded | 6-Decimal Display | 4-Decimal Display | Sample / Pop Convention |
|:---|:---|:---|:---|:---|
| **Qwen Full Mean ($N=100$)** | `0.6511760299999998` | `0.651176` | `0.6512` | Arithmetic mean of 100 valid scores |
| **Qwen Full Std ($\sigma$, ddof=0)** | `0.26158894044177233` | `0.261589` | `0.2616` | Population standard deviation |
| **Qwen Full Std ($s$, ddof=1)** | `0.26290677719757105` | `0.262907` | `0.2629` | Sample standard deviation |
| **FLAN Full Mean ($N=99$ valid)** | `0.28628953535353535` | `0.286290` | `0.2863` | Arithmetic mean of 99 valid scores |
| **FLAN Full Std ($\sigma$, ddof=0)** | `0.2994948131375723` | `0.299495` | `0.2995` | Population standard deviation |
| **FLAN Full Std ($s$, ddof=1)** | `0.3010189696126805` | `0.301019` | `0.3010` | Sample standard deviation |
| **FLAN Imputed Mean ($N=100$, Q003=0)**| `0.28342664` | `0.283427` | `0.2834` | Arithmetic mean with zero-imputation |
| **FLAN Imputed Std ($\sigma$, ddof=0)** | `0.29935195418782623` | `0.299352` | `0.2994` | Population standard deviation |
| **FLAN Imputed Std ($s$, ddof=1)** | `0.3008600340305086` | `0.300860` | `0.3009` | Sample standard deviation |
| **Qwen Matched Mean ($N=99$)** | `0.6476525555555556` | `0.647653` | `0.6477` | Arithmetic mean (excl. Q003) |
| **Qwen Matched Std ($\sigma$, ddof=0)** | `0.2605350005706569` | `0.260535` | `0.2605` | Population standard deviation |
| **Qwen Matched Std ($s$, ddof=1)** | `0.26186088899896225` | `0.261861` | `0.2619` | Sample standard deviation |
| **FLAN Matched Mean ($N=99$)** | `0.28628953535353535` | `0.286290` | `0.2863` | Identical to FLAN valid cohort |
| **FLAN Matched Std ($\sigma$, ddof=0)** | `0.2994948131375723` | `0.299495` | `0.2995` | Identical to FLAN valid cohort |
| **FLAN Matched Std ($s$, ddof=1)** | `0.3010189696126805` | `0.301019` | `0.3010` | Identical to FLAN valid cohort |

### 4.2 Paired Differences on the Matched Cohort ($N=99$)

Sign convention: $D_i = 	ext{Score}_{	ext{Qwen}, i} - 	ext{Score}_{	ext{FLAN}, i}$ for $i \in \{1, \dots, 99\} \setminus \{	ext{Q003}\}$.

- **Mean Paired Difference ($ar{D}$):**
  $$ar{D} = rac{1}{99}\sum_{i=1}^{99} D_i = \mathbf{0.3613630202...} 	o \mathbf{0.361363} pprox \mathbf{+0.3614}$$
- **Median Paired Difference:** $\mathbf{0.340245} pprox \mathbf{+0.3402}$
- **Sample Standard Deviation of Differences ($s_D$, ddof=1):**
  $$s_D = \sqrt{rac{1}{98}\sum_{i=1}^{99}(D_i - ar{D})^2} = \mathbf{0.3162655368...} 	o \mathbf{0.316266} pprox \mathbf{0.3163}$$
- **Population Standard Deviation of Differences ($\sigma_D$, ddof=0):**
  $$\sigma_D = \sqrt{rac{1}{99}\sum_{i=1}^{99}(D_i - ar{D})^2} = \mathbf{0.3146641820...} 	o \mathbf{0.314664} pprox \mathbf{0.3147}$$
- **Standard Error of the Mean Difference (SEM):**
  $$	ext{SEM} = rac{s_D}{\sqrt{99}} = rac{0.3162655...}{9.949874...} = \mathbf{0.0317858824...} 	o \mathbf{0.031786} pprox \mathbf{0.0318}$$
- **Parametric Paired $t$-Test:**
  $$t = rac{ar{D}}{	ext{SEM}} = rac{0.3613630202...}{0.0317858824...} = \mathbf{11.368664096...} 	o \mathbf{11.368664} pprox \mathbf{11.369}$$
  - Degrees of Freedom: $df = 99 - 1 = \mathbf{98}$
  - Two-tailed $p$-value: $p = 2 	imes P(T_{98} \ge 11.368664) = \mathbf{1.337324 	imes 10^{-19}} pprox \mathbf{1.34 	imes 10^{-19}}$
- **95% Confidence Interval for $\mu_D$ ($t_{0.975, 98} = 1.984467$):**
  $$	ext{CI}_{95\%} = ar{D} \pm t_{	ext{crit}} 	imes 	ext{SEM} = 0.361363 \pm (1.984467 	imes 0.031786) = [\mathbf{+0.298285}, \mathbf{+0.424441}] pprox [\mathbf{+0.2983}, \mathbf{+0.4244}]$$
- **Cohen's $d_z$ Effect Size:**
  - Sample-standardized: $d_z = rac{ar{D}}{s_D} = rac{0.36136302}{0.31626554} = \mathbf{1.1425937...} 	o \mathbf{1.142594} pprox \mathbf{1.14}$
  - Population-standardized: $d_z = rac{ar{D}}{\sigma_D} = rac{0.36136302}{0.31466418} = \mathbf{1.148408}$
- **Non-Parametric Wilcoxon Signed-Rank Test:**
  - Matched pairs: $N = 99$.
  - Zero-difference pairs: exactly $1$ pair (Question `Q012`: Qwen = 0.7500, FLAN = 0.7500, $D = 0.0$).
  - Effective non-zero sample size: $N_r = 98$.
  - Rank sum of positive differences ($D_i > 0$, Qwen wins): $W_+ = \mathbf{4598.0}$.
  - Rank sum of negative differences ($D_i < 0$, FLAN wins): $W_- = \mathbf{253.0}$.
  - Expected total sum: $W_+ + W_- = rac{98 	imes 99}{2} = \mathbf{4851.0}$.
  - **Wilcoxon Test Statistic ($W$):** Defined as $\min(W_+, W_-) = \mathbf{253.0}$.
  - Software: `scipy.stats.wilcoxon(diff, zero_method='wilcox', correction=False, alternative='two-sided')`.
  - Asymptotic $z$-statistic: $z pprox -7.697$.
  - Two-tailed $p$-value without continuity correction: $p = \mathbf{1.376797 	imes 10^{-14}} pprox \mathbf{1.38 	imes 10^{-14}}$.
  - Two-tailed $p$-value with continuity correction (`correction=True`): $p = \mathbf{1.396015 	imes 10^{-14}} pprox \mathbf{1.40 	imes 10^{-14}}$.

---

## 5. Comprehensive Discrepancy Comparison Table

The following table summarizes every investigated statistic across earlier approved reports, the Phase 13 artifacts, and the verified primary ground truth:

| Metric / Statistic | Previously Accepted (Phase 11/12) | Phase 13 MD Report (`rep_report.md`) | Phase 13 Chat Summary (Step 2714) | Primary Ground Truth (Combined JSON) | Resolution Status | Primary Root Cause |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **FLAN Full Correctness Mean** | `0.286290` (`0.2863`) | `0.286341` | `0.286341` | **`0.286290`** (`0.2862895...`) | **RESOLVED** | Precision transcription error in Phase 13 artifact. |
| **Qwen Full Correctness Std** | `0.261589` (pop, `0.2616`) | Not in table | `0.2974` | **`0.261589`** ($\sigma$) / **`0.262907`** ($s$) | **RESOLVED** | Hallucinated figure in chat response; ungrounded in data. |
| **FLAN Full Correctness Std** | `0.299495` (pop, `0.2995`) | Not in table | `0.3242` | **`0.299495`** ($\sigma$) / **`0.301019`** ($s$) | **RESOLVED** | Hallucinated figure in chat response; ungrounded in data. |
| **Paired $t$-Test Statistic** | `11.368664` (`11.369`) | `11.368664` | `11.3533` | **`11.368664`** | **RESOLVED** | Correct in report file; chat summary had hallucinated figure. |
| **Wilcoxon Statistic ($W$)** | `253.0` | `253.0` | `207.5` | **`253.0`** ($\min(W_+, W_-)$) | **RESOLVED** | Correct in report file; chat summary had hallucinated figure. |
| **Wilcoxon Two-Tailed $p$-value** | `1.377e-14` | `1.377e-14` | `1.09e-14` | **`1.3768e-14`** | **RESOLVED** | Correct in report file; chat summary had hallucinated figure. |
| **Cohen's $d_z$ Effect Size** | `1.142594` (`1.14`) | `1.142594` | `1.1429` | **`1.142594`** ($s_D$) / **`1.148408`** ($\sigma_D$) | **RESOLVED** | Correct in report file; chat summary had slight rounding shift. |
| **Macro Context Hallucination Rate** | `0.4000` | Not in table | `0.2000` | **`0.4000`** (Qwen) / **`0.4000`** (FLAN) | **RESOLVED** | Conflation of sample variance ($s^2=0.2000$) with mean rate. |
| **Micro Claim Hallucination Rate** | `0.3571` (Qwen) / `0.4091` (FLAN)| Not in table | Not reported | **`0.3571`** ($10/28$) / **`0.4091`** ($9/22$) | **VERIFIED** | 100% verified from primary claim records. |
| **Strict Wins (Qwen / FLAN / Tie)**| `88 / 10 / 1` | `88 / 10 / 1` | `88 / 10 / 1` | **`88 / 10 / 1`** | **EXACT MATCH** | 100% verified across all reports. |
| **Practical Wins ($\pm 0.05$)** | `82 / 9 / 8` | `82 / 9 / 8` | `82 / 9 / 8` | **`82 / 9 / 8`** | **EXACT MATCH** | 100% verified across all reports. |

---

## 6. Root Cause Forensic Analysis

### 6.1 Root Cause of the FLAN Mean Discrepancy (`0.286290` vs. `0.286341`)
In `results/runs/benchmark_100q_v1/combined_results.json`, FLAN-T5 has exactly 99 valid scored records. The exact sum of these 99 values is:
$$\sum_{i=1}^{99} S_i = 28.342664$$
The true unrounded mean is:
$$rac{28.342664}{99} = 0.28628953535353535...$$
When formatted to 6 decimal places, this rounds to **`0.286290`**. When formatted to 4 decimal places, it rounds to **`0.2863`**.
In `write_reproducibility_report.py`, the generator hardcoded the string `0.286341`. Extensive forensic search confirms that `0.286341` does not exist in any primary benchmark JSON artifact (`combined_results.json`, `model_summary.json`, `evaluation_results.json`). It arose as a transcription error when drafting the report table (accidentally appending `41` to `0.2863`). **`0.286290` is mathematically authoritative.**

### 6.2 Root Cause of the Standard Deviation Discrepancies (`0.2974` and `0.3242`)
In the primary records, the true standard deviations for full-cohort correctness are:
- **Qwen-0.5B:** Population $\sigma = \mathbf{0.261589}$ ($pprox 0.2616$), Sample $s = \mathbf{0.262907}$ ($pprox 0.2629$).
- **FLAN-T5:** Population $\sigma = \mathbf{0.299495}$ ($pprox 0.2995$), Sample $s = \mathbf{0.301019}$ ($pprox 0.3010$).

The figures `0.2974` (reported for Qwen) and `0.3242` (reported for FLAN-T5) appeared only in the conversational text of Step 2714. Exhaustive search across all workspace files, past run directories (`pilot_5q_v1`, `pilot_5q_v2`, `run_20261112_*`), and category subsets demonstrates that these numbers were completely ungrounded hallucinations produced during conversational response synthesis. Notably, they do not appear inside `benchmark_100q_v1_reproducibility_report.md`. **The authoritative values are $\sigma = 0.2616$ / $s = 0.2629$ for Qwen, and $\sigma = 0.2995$ / $s = 0.3010$ for FLAN-T5.**

### 6.3 Root Cause of the Inferential Statistic Discrepancies (`11.3533`, `207.5`, `1.09e-14`)
In `benchmark_100q_v1_reproducibility_report.md` (Table 7.2), the inferential statistics were recorded correctly as:
- Paired $t = \mathbf{11.368664}$
- Wilcoxon $W = \mathbf{253.0}$
- Wilcoxon $p = \mathbf{1.377 	imes 10^{-14}}$
- Cohen's $d_z = \mathbf{1.142594}$

However, in the conversational message of Step 2714, the assistant erroneously cited:
- $t = 11.3533$
- $W = 207.5$
- $p = 1.09 	imes 10^{-14}$
- $d = 1.1429$

Forensic calculation on the 98 non-zero pairs confirms that the rank sum of the 10 FLAN-T5 wins is exactly $253.0$. Under no standard formulation, zero-treatment (`wilcox`, `pratt`, `zsplit`), or subsetting of the 99 matched pairs does the Wilcoxon statistic equal $207.5$. Similarly, $t = 11.3533$ is mathematically impossible given the verified sample mean $ar{D} = 0.361363$ and $	ext{SEM} = 0.031786$. These values were hallucinatory deviations in chat. The markdown report itself preserved the true historical figures. **The authoritative values remain $t = 11.368664$, $W = 253.0$, $p = 1.377 	imes 10^{-14}$, and $d_z = 1.142594$.**

### 6.4 Root Cause of the Hallucination Rate Discrepancy (`0.2000` vs. `0.4000`)
The benchmark evaluates context-grounded hallucination exclusively on the 20 questions bearing reference context (Q066–Q085).
There are two distinct statistical layers:
1. **Macro Question-Level Rate:** For each question, the hallucination rate is the proportion of extracted claims that are either contradicted or unsupported. Across all 20 questions:
   - Sum of Qwen rates = $8.0 \implies 	ext{Macro Mean} = rac{8.0}{20} = \mathbf{0.4000}$.
   - Population variance $\sigma^2 = 0.1900 \implies \sigma = \mathbf{0.4359}$.
   - **Sample variance ($s^2$, ddof=1):**
     $$s^2 = rac{1}{19}\sum_{i=1}^{20}(R_i - 0.4000)^2 = rac{3.8000}{19} = \mathbf{0.200000}$$
   - Sum of FLAN-T5 rates = $8.0 \implies 	ext{Macro Mean} = rac{8.0}{20} = \mathbf{0.4000}$ ($\sigma = \mathbf{0.4899}$, $s^2 = 0.2526$).
2. **Micro Claim-Level Rate:** Aggregating claims across all 20 questions:
   - **Qwen-0.5B:** 28 total claims (18 supported, 1 contradicted, 9 unsupported).
     - Micro Hallucination Rate: $rac{1 + 9}{28} = rac{10}{28} = \mathbf{0.3571}$ ($35.71\%$).
     - Micro Faithfulness Ratio: $rac{18}{28} = \mathbf{0.6429}$ ($64.29\%$).
   - **FLAN-T5:** 22 total claims (13 supported, 0 contradicted, 9 unsupported).
     - Micro Hallucination Rate: $rac{0 + 9}{22} = rac{9}{22} = \mathbf{0.4091}$ ($40.91\%$).
     - Micro Faithfulness Ratio: $rac{13}{22} = \mathbf{0.5909}$ ($59.09\%$).

**The Explanation of `0.2000`:**  
In earlier discrepancy resolution reports (e.g. `benchmark_100q_v1_discrepancy_resolution.md`), the sample variance was explicitly documented as:
`Sample Variance ($s^2$, ddof=1) = $0.2000 \implies s = \mathbf{0.4472}$`.
Additionally, the proportion of context-bearing questions in the benchmark is exactly $rac{20}{100} = \mathbf{0.2000}$.
The Step 2714 chat author conflated this sample variance value ($s^2 = 0.2000$) with the mean hallucination rate, writing "mean hallucination rate = 0.2000". `0.2000` is **NOT** a valid mean hallucination rate; it is an arithmetic conflation with the sample variance of Qwen's context hallucination rate. **The authoritative macro mean context hallucination rate is `0.4000` for both models.**

---

## 7. Head-to-Head Win/Loss Verification

Independent recalculation on the 99 matched pairs confirms the exact head-to-head performance distributions:

### 7.1 Strict Mathematical Comparison ($\Delta = 	ext{Score}_{	ext{Qwen}} - 	ext{Score}_{	ext{FLAN}}$)
- **Comparison Rule:**
  - Qwen Win: $\Delta > 0.0$
  - FLAN-T5 Win: $\Delta < 0.0$
  - Tie: $\Delta = 0.0$
- **Results:**
  - **Qwen-0.5B Wins:** **88** ($88.89\%$)
  - **FLAN-T5 Wins:** **10** ($10.10\%$) — Questions: `Q004`, `Q008`, `Q048`, `Q049`, `Q053`, `Q054`, `Q056`, `Q079`, `Q081`, `Q085`.
  - **Ties:** **1** ($1.01\%$) — Question `Q012` (both models scored exactly 0.7500).

### 7.2 Practical-Margin Comparison ($|\Delta| > 0.05$)
- **Comparison Rule:**
  - Qwen Win: $\Delta > +0.05$
  - FLAN-T5 Win: $\Delta < -0.05$
  - Tie / Parity: $|\Delta| \le 0.05$
- **Results:**
  - **Qwen-0.5B Wins:** **82** ($82.83\%$)
  - **FLAN-T5 Wins:** **9** ($9.09\%$) — Questions: `Q004`, `Q008`, `Q048`, `Q053`, `Q054`, `Q056`, `Q079`, `Q081`, `Q085`.
  - **Ties / Parity:** **8** ($8.08\%$) — Questions: `Q007`, `Q012`, `Q039`, `Q049`, `Q051`, `Q066`, `Q074`, `Q089`.

Both win/loss distributions match previously approved Phase 12-F/12-G results bit-for-bit.

---

## 8. Authoritative Set of Consolidated Statistics

The following consolidated values are certified as authoritative across the entire research benchmark:

```
========================================================================================
                      AUTHORITATIVE BENCHMARK STATISTICS TABLE
========================================================================================
1. DATASET CARDINALITY & COHORT SIZES:
   - Total Questions               : 100
   - Full Qwen Cohort              : N = 100 (100 successful generations, 0 empty)
   - Full FLAN-T5 Cohort           : N = 100 (99 successful generations, 1 empty on Q003)
   - Valid FLAN-T5 Scored Subset   : N = 99
   - Matched Evaluation Pairs      : N = 99 (Q003 excluded from both models)
   - Context-Grounded Questions    : N = 20 (Q066–Q085)
   - Non-Context Questions         : N = 80 (Q001–Q065, Q086–Q100)

2. FULL-COHORT CORRECTNESS METRICS:
   - Qwen-0.5B Mean Correctness    : 0.6512 (exact: 0.65117603)
   - Qwen-0.5B Pop Std (sigma)     : 0.2616 (exact: 0.26158894)
   - Qwen-0.5B Sample Std (s)      : 0.2629 (exact: 0.26290678)
   - FLAN-T5 Mean Correctness (N=99): 0.2863 (exact: 0.28628954)
   - FLAN-T5 Pop Std (sigma, N=99) : 0.2995 (exact: 0.29949481)
   - FLAN-T5 Sample Std (s, N=99)  : 0.3010 (exact: 0.30101897)

3. MATCHED-COHORT CORRECTNESS METRICS (N=99):
   - Qwen-0.5B Matched Mean        : 0.6477 (exact: 0.64765256)
   - Qwen-0.5B Matched Pop Std     : 0.2605 (exact: 0.26053500)
   - Qwen-0.5B Matched Sample Std  : 0.2619 (exact: 0.26186089)
   - FLAN-T5 Matched Mean          : 0.2863 (exact: 0.28628954)
   - FLAN-T5 Matched Pop Std       : 0.2995 (exact: 0.29949481)
   - FLAN-T5 Matched Sample Std    : 0.3010 (exact: 0.30101897)

4. PAIRED INFERENTIAL STATISTICS (N=99 pairs):
   - Mean Paired Difference (D_bar): +0.3614 (exact: +0.36136302)
   - Median Paired Difference      : +0.3402 (exact: +0.34024500)
   - Difference Sample Std (s_D)   : 0.3163 (exact: 0.31626554)
   - Difference Pop Std (sigma_D)  : 0.3147 (exact: 0.31466418)
   - Standard Error of Mean (SEM)  : 0.0318 (exact: 0.03178588)
   - Paired t-Statistic            : t = 11.368664 (rounds to 11.369)
   - Degrees of Freedom            : df = 98
   - Two-Tailed t-Test p-Value     : p = 1.337e-19 (rounds to 1.34e-19)
   - 95% Confidence Interval for mu: [+0.2983, +0.4244] (exact: [+0.298285, +0.424441])
   - Cohen's d_z (Sample std)      : d_z = 1.142594 (rounds to 1.14)
   - Wilcoxon Signed-Rank Stat (W) : W = 253.0 (min(W+, W-); W+ = 4598.0, W- = 253.0)
   - Wilcoxon Two-Sided p-Value    : p = 1.377e-14 (exact: 1.376797e-14, zero_method=wilcox)

5. HEAD-TO-HEAD WIN/LOSS DISTRIBUTION (N=99 pairs):
   - Strict Margin (delta > 0)     : Qwen 88 | FLAN-T5 10 | Ties 1 (Q012)
   - Practical Margin (|delta|>0.05): Qwen 82 | FLAN-T5 9  | Ties 8

6. CONTEXT-GROUNDED FAITHFULNESS & HALLUCINATION (N=20 context questions):
   - Macro Context Hallucination Rate: Qwen 0.4000 (sigma=0.4359) | FLAN-T5 0.4000 (sigma=0.4899)
   - Macro Faithfulness Ratio      : Qwen 0.6000 (sigma=0.4359) | FLAN-T5 0.6000 (sigma=0.4899)
   - Total Claims Extracted        : Qwen 28 claims (1.40/q)    | FLAN-T5 22 claims (1.10/q)
   - Supported Claims              : Qwen 18 (64.29%)           | FLAN-T5 13 (59.09%)
   - Contradicted Claims           : Qwen 1 (3.57%)             | FLAN-T5 0 (0.00%)
   - Unsupported Claims            : Qwen 9 (32.14%)            | FLAN-T5 9 (40.91%)
   - Micro Claim Hallucination Rate: Qwen 0.3571 (10/28)        | FLAN-T5 0.4091 (9/22)
========================================================================================
```

---

## 9. Recommendations & Documentation Action Plan

1. **Phase 13 Report Requires Targeted Correction:**
   - In `results/evaluation_reports/benchmark_100q_v1_reproducibility_report.md`, Section 7.2 (Core Metric Aggregates table):
     - Change `FLAN-T5 Full Correctness Mean ($n=99$)`: from `0.286341` to `0.286290`.
     - Change `FLAN-T5 Matched Correctness Mean ($n=99$)`: from `0.286341` to `0.286290`.
     - Add explicit rows for population standard deviation ($\sigma$, `ddof=0`) and sample standard deviation ($s$, `ddof=1`) for both models to eliminate future ambiguity.
2. **Do Not Modify Historical Phase 11 / Phase 12 Reports:**
   - `benchmark_100q_v1_research_analysis.md`, `benchmark_100q_v1_research_analysis.json`, and `benchmark_100q_v1_discrepancy_resolution.md` are completely accurate and require no modifications.
3. **Execution Restriction Compliance:**
   - Per explicit user instruction, `results/evaluation_reports/benchmark_100q_v1_reproducibility_report.md` has **NOT** been modified during this phase. Corrections will only be applied upon user review and approval of this reconciliation report.

---

## 10. Repository Integrity Verification

Post-reconciliation verification of repository invariants confirms:

- **Git HEAD:** `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8` (Unchanged).
- **Modified Tracked Files:** Exactly **19** (Identical to pre-audit baseline).
- **Git Diff SHA-256:** `f3963852de0d6e52adaea79c5e6c350c1290e9f5ef2adba5560bf782abbdfef3` (Exact match).
- **Untracked Files:** Exactly **0** (All reports reside under git-ignored `results/`).
- **New Deliverable:** Exactly one file created: `results/evaluation_reports/benchmark_100q_v1_phase13R_discrepancy_reconciliation.md`.
- **Benchmark Artifacts & Historical Files:** 100% frozen; zero modifications.
