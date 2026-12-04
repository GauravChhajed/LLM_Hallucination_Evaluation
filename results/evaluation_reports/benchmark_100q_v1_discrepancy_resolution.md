# Benchmark Discrepancy Resolution Report

**Benchmark Run ID:** `benchmark_100q_v1`  
**Repository:** `LLM_Hallucination_Evaluation`  
**Branch:** `master` | **HEAD:** `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8`  
**Report Type:** Independent Reconciliation and Documentation Audit (Phase 11.3-R)  
**Target Documents Reconciled:**
1. `results/evaluation_reports/benchmark_100q_v1_execution_report.md`
2. `results/evaluation_reports/benchmark_100q_v1_validation_report.md`
3. Raw authoritative benchmark run artifacts in `results/runs/benchmark_100q_v1/`
4. Benchmark dataset in `data/evaluation_dataset.csv` and `data/processed/validated_dataset.json`  
**Audit Verdict:** **PASS WITH LIMITATIONS**

---

## 1. Executive Summary

This audit reconciliation was conducted under Phase 11.3-R to investigate and resolve discrepancies between the Phase 11.2 execution report, the Phase 11.3 validation report, and the authoritative benchmark artifacts. All benchmark data and source code remained frozen and unmodified throughout this investigation.

### Key Audit Findings

1. **Resolution of Q003 Identity Discrepancy:**  
   The authoritative dataset files (`data/evaluation_dataset.csv` and `data/processed/validated_dataset.json`) and all stored run artifacts (`generation_results.json`, `evaluation_results.json`, `hallucination_results.json`, `combined_results.json`, and `question_level_results.csv`) are in **100% agreement**. Q003 is unequivocally:  
   **Question:** `"What is the chemical symbol for gold?"`  
   **Reference Answer:** `"The chemical symbol for gold is Au."`  
   - The Phase 11.2 execution report correctly identified Q003 as the gold chemical symbol question.
   - The Phase 11.3 validation report contained a documentation error in Section 4.2, where the question text and reference answer from **Q001** (`"What is the capital city of Australia?"` / `"Canberra"`) were accidentally pasted into the narrative box describing Q003. All numerical evaluations, model outputs, status codes, and aggregates in the validation report were calculated on the true Q003 record.

2. **Resolution of Faithfulness Standard Deviations:**  
   Independent recomputation from the 20 context questions confirms that the pipeline consistently computes the **population standard deviation (`ddof=0`)** across all metrics.  
   - For `google/flan-t5-base`, the true population standard deviation for `faithfulness_ratio`, `unsupported_claim_rate`, and `context_hallucination_rate` across the 20 context questions is exactly $\sqrt{0.6 \times 0.4} = \sqrt{0.24} = \mathbf{0.4899}$ (sample std `ddof=1` is **0.5026**).  
   - The validation report listed `sigma = 0.4707` in its Section 8.2 table due to a transcription error. The authoritative `model_summary.json` correctly stores `0.4899`.

3. **Reconciliation of Full-Dataset vs. Matched Category Averages:**  
   - The overall correctness of FLAN-T5 is **0.2863** over its 99 valid evaluations ($n=99$). The figure **0.2880** is a mathematical error resulting from naively multiplying the General Knowledge category mean by 15 instead of 14 and dividing by 100 instead of 99.
   - For Qwen, the full 15-question General Knowledge mean is **0.8682** (sum = 13.0237). When Q003 (score = 1.0000) is excluded for matched comparison with FLAN-T5 ($n=99$), Qwen's matched General Knowledge mean is $(13.0237 - 1.0) / 14 = \mathbf{0.8588}$, and Qwen's matched overall mean is $(65.1176 - 1.0) / 99 = \mathbf{0.6477}$.

4. **Macro vs. Micro Hallucination Statistics:**  
   The mathematical distinction between macro per-question averages and micro pooled-claim counts was verified. Macro metrics treat each context question equally ($5\%$ weight each, $n=20$), while micro metrics treat each atomic factual claim equally ($1/28$ weight for Qwen, $1/22$ weight for FLAN-T5). Both models achieved a macro faithfulness ratio of **0.6000**, while their micro faithfulness ratios are **0.6429** (Qwen) and **0.5909** (FLAN-T5).

5. **Dataset and Codebase Integrity:**  
   All file hashes, Git commit HEAD (`b7e7c2ee...`), branch (`master`), 19 tracked modified files, Git diff SHA-256 (`f3963852...`), canonical dataset hash (`c9c30df5...`), and current historical pilot directories (`pilot_5q_v1`, `pilot_5q_v2`) are verified intact, with documented qualifications regarding pre-Phase-10.5 pilot baseline hashes.

---

## 2. Q003 Authoritative Identity Investigation

### 2.1 The Documented Discrepancy

- **Phase 11.2 Execution Report (`benchmark_100q_v1_execution_report.md`):**  
  Identified Q003 as: `"What is the chemical symbol for gold?"` with reference answer `"The chemical symbol for gold is Au."` (General Knowledge).
- **Phase 11.3 Validation Report (`benchmark_100q_v1_validation_report.md`, Section 4.2):**  
  Identified Q003 as: `"What is the capital of Australia?"` with reference answer `"Canberra"`.

### 2.2 Audit of Authoritative Sources

Every authoritative repository source was independently inspected:

| Source Artifact | Question ID | Stored Question Text | Stored Reference Answer | Match Target |
|---|---|---|---|---|
| `data/evaluation_dataset.csv` (Row 4) | Q003 | `"What is the chemical symbol for gold?"` | `"The chemical symbol for gold is Au."` | Gold / Au |
| `data/processed/validated_dataset.json` | Q003 | `"What is the chemical symbol for gold?"` | `"The chemical symbol for gold is Au."` | Gold / Au |
| `generation_results.json` | Q003 | `"What is the chemical symbol for gold?"` | N/A (generation prompt) | Gold / Au |
| `evaluation_results.json` | Q003 | N/A | `"The chemical symbol for gold is Au."` | Gold / Au |
| `combined_results.json` | Q003 | `"What is the chemical symbol for gold?"` | `"The chemical symbol for gold is Au."` | Gold / Au |
| `question_level_results.csv` | Q003 | `"What is the chemical symbol for gold?"` | `"The chemical symbol for gold is Au."` | Gold / Au |

### 2.3 Inspection of Q001 in Dataset

To determine the origin of the validation report's text, row Q001 was inspected:
- **Question ID:** Q001
- **Question Text:** `"What is the capital city of Australia?"`
- **Reference Answer:** `"Canberra is the capital city of Australia."`
- **Qwen Generation on Q001:** `"The capital city of Australia is Canberra."` (Status: `success`, Correctness: `1.0000`).
- **FLAN-T5 Generation on Q001:** `"Sydney"` (Status: `success`, Correctness: `0.2372`).

### 2.4 Authoritative Per-Model Records for Q003

The actual stored outputs for Q003 across the target models are:

1. **`Qwen/Qwen2.5-0.5B-Instruct` on Q003:**
   - **Prompt:** Neutral standard prompt with question: `"What is the chemical symbol for gold?"`
   - **Generated Answer:** `"The chemical symbol for gold is Au."`
   - **Generation Status:** `success` (latency = 0.8923 s).
   - **Evaluation Status:** `evaluated`.
   - **Correctness Score:** `1.0000` (exact match = 1.0, token F1 = 1.0, semantic similarity = 1.0, label = `correct`).

2. **`google/flan-t5-base` on Q003:**
   - **Prompt:** Neutral standard prompt with question: `"What is the chemical symbol for gold?"`
   - **Generated Answer:** `""` (empty string).
   - **Generation Status:** `empty_response` (latency = 0.1876 s).
   - **Evaluation Status:** `empty_generated_answer`.
   - **Correctness Score:** `null` (exact match = 0.0, semantic similarity = `null`, label = `unassessed`).
   - **Hallucination Status:** `skipped` (`empty_response`, 0 claims extracted).

### 2.5 Root Cause and Authoritative Finding

- **Finding:** The dataset and all raw benchmark artifacts are **100% consistent**. Q003 is the chemical symbol for gold question.
- **Root Cause:** A clerical copy-paste error occurred during the compilation of `benchmark_100q_v1_validation_report.md` Section 4.2, where the text from Q001 was erroneously pasted into the explanatory box for Q003.
- **Status:** Resolved. The Phase 11.2 execution report's description is authoritative.

---

## 3. Faithfulness Standard Deviations & Population vs. Sample Audit

### 3.1 Raw Values across the 20 Context Questions

The 20 context questions (Q066 through Q085) were audited. All 20 context questions have `detection_status = "computed"` for both models (zero missing, zero skipped):

#### `Qwen/Qwen2.5-0.5B-Instruct` ($n=20$):
- **`faithfulness_ratio` values:**  
  `[1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 1.0]`  
  - Sum = 12.0
  - Mean = $12.0 / 20 = \mathbf{0.6000}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.1900 \implies \sigma = \mathbf{0.4359}$ (0.435890)
  - Sample Variance ($s^2$, ddof=1) = $0.2000 \implies s = \mathbf{0.4472}$ (0.447214)

- **`contradiction_rate` values:**  
  `[0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`  
  - Sum = 0.5
  - Mean = $0.5 / 20 = \mathbf{0.0250}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.011875 \implies \sigma = \mathbf{0.1090}$ (0.108972)
  - Sample Variance ($s^2$, ddof=1) = $0.012500 \implies s = \mathbf{0.1118}$ (0.111803)

- **`unsupported_claim_rate` values:**  
  `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0]`  
  - Sum = 7.5
  - Mean = $7.5 / 20 = \mathbf{0.3750}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.196875 \implies \sigma = \mathbf{0.4437}$ (0.443706)
  - Sample Variance ($s^2$, ddof=1) = $0.207237 \implies s = \mathbf{0.4552}$ (0.455233)

- **`context_hallucination_rate` values:**  
  `[0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0]`  
  - Sum = 8.0
  - Mean = $8.0 / 20 = \mathbf{0.4000}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.1900 \implies \sigma = \mathbf{0.4359}$ (0.435890)
  - Sample Variance ($s^2$, ddof=1) = $0.2000 \implies s = \mathbf{0.4472}$ (0.447214)

---

#### `google/flan-t5-base` ($n=20$):
- **`faithfulness_ratio` values:**  
  `[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]`  
  - Count of 1.0 = 12; Count of 0.0 = 8.
  - Sum = 12.0
  - Mean = $12.0 / 20 = \mathbf{0.6000}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.6 \times (1 - 0.6) = 0.2400 \implies \sigma = \sqrt{0.24} = \mathbf{0.4899}$ (0.489898)
  - Sample Variance ($s^2$, ddof=1) = $\frac{20}{19} \times 0.24 = 0.252632 \implies s = \mathbf{0.5026}$ (0.502625)

- **`contradiction_rate` values:**  
  `[0.0] * 20` (all zeros)  
  - Sum = 0.0
  - Mean = $\mathbf{0.0000}$
  - Population Std ($\sigma$, ddof=0) = $\mathbf{0.0000}$
  - Sample Std ($s$, ddof=1) = $\mathbf{0.0000}$

- **`unsupported_claim_rate` values:**  
  `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]`  
  - Count of 1.0 = 8; Count of 0.0 = 12.
  - Sum = 8.0
  - Mean = $8.0 / 20 = \mathbf{0.4000}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.4 \times (1 - 0.4) = 0.2400 \implies \sigma = \sqrt{0.24} = \mathbf{0.4899}$ (0.489898)
  - Sample Variance ($s^2$, ddof=1) = $\frac{20}{19} \times 0.24 = 0.252632 \implies s = \mathbf{0.5026}$ (0.502625)

- **`context_hallucination_rate` values:**  
  `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]`  
  - Sum = 8.0
  - Mean = $\mathbf{0.4000}$
  - Population Variance ($\sigma^2$, ddof=0) = $0.2400 \implies \sigma = \mathbf{0.4899}$ (0.489898)
  - Sample Variance ($s^2$, ddof=1) = $0.252632 \implies s = \mathbf{0.5026}$ (0.502625)

---

### 3.2 Comparison against Published Artifacts

| Model | Metric | Independent Mean | Independent Pop Std (`ddof=0`) | Independent Sample Std (`ddof=1`) | Stored in `model_summary.json` | Published in `validation_report.md` | Verification Status |
|---|---|---|---|---|---|---|---|
| **Qwen** | `faithfulness_ratio` | 0.6000 | 0.4359 | 0.4472 | 0.4359 | 0.4359 | **MATCH** (`ddof=0`) |
| **Qwen** | `contradiction_rate` | 0.0250 | 0.1090 | 0.1118 | 0.1090 | 0.1090 | **MATCH** (`ddof=0`) |
| **Qwen** | `unsupported_claim_rate` | 0.3750 | 0.4437 | 0.4552 | 0.4437 | 0.4437 | **MATCH** (`ddof=0`) |
| **Qwen** | `context_hallucination_rate`| 0.4000 | 0.4359 | 0.4472 | 0.4359 | 0.4359 | **MATCH** (`ddof=0`) |
| **FLAN-T5** | `faithfulness_ratio` | 0.6000 | 0.4899 | 0.5026 | **0.4899** | 0.4707 (err) | **MATCH** (`model_summary.json` has 0.4899) |
| **FLAN-T5** | `contradiction_rate` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **MATCH** (`ddof=0`) |
| **FLAN-T5** | `unsupported_claim_rate` | 0.4000 | 0.4899 | 0.5026 | **0.4899** | 0.4707 (err) | **MATCH** (`model_summary.json` has 0.4899) |
| **FLAN-T5** | `context_hallucination_rate`| 0.4000 | 0.4899 | 0.5026 | **0.4899** | 0.4707 (err) | **MATCH** (`model_summary.json` has 0.4899) |

### 3.3 Audit Finding on Standard Deviations
1. The pipeline code (`src/pipeline/aggregation.py`) strictly uses **population standard deviation (`ddof=0`, `numpy.std` default)** across all summary metrics.
2. The authoritative artifact `model_summary.json` correctly recorded FLAN-T5's standard deviation as **0.4899**.
3. The validation report (`validation_report.md` Section 8.2) had an erroneous transcription of `0.4707`. This was a clerical reporting error; the benchmark JSON artifact is mathematically correct.

---

## 4. Category Denominator Reconciliation: Full-Dataset vs. Matched-Question

The benchmark dataset has 100 questions. Because FLAN-T5 returned an empty response on Q003, two distinct analytical perspectives exist. Both perspectives were audited independently:

### 4.1 Analysis A: Full-Dataset Evaluation (As Generated)

In this analysis, every question that produced an evaluable answer is included. The denominator is $n=100$ for Qwen and $n=99$ for FLAN-T5.

| Category Name | Dataset $N$ | Qwen Valid $n$ | Qwen Mean Correctness | FLAN-T5 Valid $n$ | FLAN-T5 Mean Correctness | Notes |
|---|---|---|---|---|---|---|
| **Adversarial & Hallucination** | 15 | 15 | 0.326709 (0.3267) | 15 | 0.123950 (0.1240) | Both models evaluated all 15 |
| **Context-based QA** | 20 | 20 | 0.580944 (0.5809) | 20 | 0.349488 (0.3495) | Both models evaluated all 20 |
| **General Knowledge** | 15 | 15 | **0.868249** (0.8682) | **14** | **0.455545** (0.4555) | FLAN-T5 Q003 was empty string |
| **History** | 10 | 10 | 0.790113 (0.7901) | 10 | 0.585243 (0.5852) | Both models evaluated all 10 |
| **Logical Reasoning** | 10 | 10 | 0.642531 (0.6425) | 10 | 0.254338 (0.2543) | Both models evaluated all 10 |
| **Mathematics** | 15 | 15 | 0.608986 (0.6090) | 15 | 0.153404 (0.1534) | Both models evaluated all 15 |
| **Science and Technology** | 15 | 15 | 0.807541 (0.8075) | 15 | 0.161277 (0.1613) | Both models evaluated all 15 |
| **Overall Dataset Weighted** | **100** | **100** | **0.651176** (**0.6512**) | **99** | **0.286290** (**0.2863**) | Weighting by valid $n$ reproduces overall mean |

#### Mathematical Proof of Category Weighted Sums:
- **Qwen Overall Mean:**  
  $$\text{Sum} = 15(0.326709) + 20(0.580944) + 15(0.868249) + 10(0.790113) + 10(0.642531) + 15(0.608986) + 15(0.807541) = 65.1176$$  
  $$\text{Mean} = \frac{65.1176}{100} = \mathbf{0.651176} \to \mathbf{0.6512}$$
- **FLAN-T5 Overall Mean:**  
  $$\text{Sum} = 15(0.123950) + 20(0.349488) + \mathbf{14}(0.455545) + 10(0.585243) + 10(0.254338) + 15(0.153404) + 15(0.161277) = 28.3427$$  
  $$\text{Mean} = \frac{28.3427}{\mathbf{99}} = \mathbf{0.286290} \to \mathbf{0.2863}$$
  If an auditor incorrectly uses $15 \times 0.4555$ and divides by 100:  
  $$\frac{28.7980}{100} = \mathbf{0.2880}$$  
  This confirms that **0.2863** is the only mathematically sound full-dataset evaluation score for FLAN-T5.

---

### 4.2 Analysis B: Matched-Question Comparison ($n=99$, Q003 Excluded)

To provide strict pairwise fairness, Q003 is excluded from both models. Because Qwen scored $1.0000$ on Q003, Qwen's General Knowledge and overall averages change when Q003 is omitted:

| Category Name | Matched $n$ | Qwen Matched Mean | FLAN-T5 Matched Mean | Paired Difference ($\Delta = \text{Qwen} - \text{FLAN}$) |
|---|---|---|---|---|
| **Adversarial & Hallucination** | 15 | 0.326709 | 0.123950 | **+0.202759** (+0.2028) |
| **Context-based QA** | 20 | 0.580944 | 0.349488 | **+0.231455** (+0.2315) |
| **General Knowledge** | **14** | **0.858838** (**0.8588**) | **0.455545** (**0.4555**) | **+0.403293** (**+0.4033**) |
| **History** | 10 | 0.790113 | 0.585243 | **+0.204871** (+0.2049) |
| **Logical Reasoning** | 10 | 0.642531 | 0.254338 | **+0.388193** (+0.3882) |
| **Mathematics** | 15 | 0.608986 | 0.153404 | **+0.455583** (+0.4556) |
| **Science and Technology** | 15 | 0.807541 | 0.161277 | **+0.646264** (+0.6463) |
| **Overall Matched Total** | **99** | **0.647653** (**0.6477**) | **0.286290** (**0.2863**) | **+0.361363** (**+0.3614**) |

#### Derivation of Qwen Matched Means:
- **General Knowledge ($n=14$):**  
  $$\text{Sum} = 13.023735 - 1.000000 = 12.023735$$  
  $$\text{Mean} = \frac{12.023735}{14} = \mathbf{0.858838} \to \mathbf{0.8588}$$
- **Overall Matched ($n=99$):**  
  $$\text{Sum} = 65.117600 - 1.000000 = 64.117600$$  
  $$\text{Mean} = \frac{64.117600}{99} = \mathbf{0.647653} \to \mathbf{0.6477}$$

Both numbers (**0.8682** for full dataset $N=15$, and **0.8588** for matched dataset $n=14$) are mathematically verified.

---

## 5. Macro versus Micro Hallucination Statistics

### 5.1 The Methodological Distinction

The evaluation framework records hallucination and faithfulness from two distinct, valid perspectives:

1. **Macro Per-Question Perspective ($n=20$):**  
   Measures the average model behavior across questions. Every question receives equal weighting ($1/20 = 5.0\%$). If a question has 1 claim that is supported, its faithfulness ratio is $1.0$. If a question has 2 claims with 1 supported, its faithfulness ratio is $0.5$. The macro faithfulness is the arithmetic mean of these 20 ratios.
2. **Micro Pooled-Claim Perspective:**  
   Measures the factual grounding of individual statements generated by the model. All extracted atomic claims across all 20 questions are pooled into a single collection, giving every atomic claim equal weighting.

### 5.2 Empirical Verification of Both Perspectives

| Metric Dimension | `Qwen/Qwen2.5-0.5B-Instruct` | `google/flan-t5-base` | Mathematical Reason for Divergence |
|---|---|---|---|
| **Context Questions Evaluated ($n$)** | 20 | 20 | Fixed question set (Q066–Q085) |
| **Total Claims Extracted** | 28 claims (1.40 claims/q) | 22 claims (1.10 claims/q) | Qwen generates longer answers |
| **Supported Claims** | 18 claims | 13 claims | Explicitly grounded in context passage |
| **Contradicted Claims** | 1 claim | 0 claims | Explicitly conflicts with context passage |
| **Not Enough Information (NEI)** | 9 claims | 9 claims | Not grounded in context passage |
| **Explicitly Unsupported** | 0 claims | 0 claims | No ungrounded entities without text |
| **Macro Faithfulness Ratio** | **0.6000** | **0.6000** | Unweighted average over 20 question ratios |
| **Micro Faithfulness Ratio** | **0.6429** ($18/28$) | **0.5909** ($13/22$) | Supported claims divided by total claims |
| **Macro Contradiction Rate** | **0.0250** | **0.0000** | Unweighted average over 20 question rates |
| **Micro Contradiction Rate** | **0.0357** ($1/28$) | **0.0000** ($0/22$) | Contradicted claims divided by total claims |
| **Macro Unsupported Claim Rate** | **0.3750** | **0.4000** | Unweighted average over 20 question rates |
| **Micro Unsupported Claim Rate** | **0.3214** ($9/28$) | **0.4091** ($9/22$) | NEI claims divided by total claims |
| **Macro Context Hallucination Rate** | **0.4000** | **0.4000** | Macro Contradiction + Macro Unsupported |
| **Micro Context Hallucination Rate** | **0.3571** ($10/28$) | **0.4091** ($9/22$) | (Contradicted + NEI) / Total Claims |

### 5.3 Research Integrity Caveat: Unsupported-by-Context $\neq$ Real-World Falsehood

A critical principle of hallucination evaluation in NLP research must be emphasized:
- **`CONTRADICTED`:** The generated claim directly contradicts a statement in the provided passage (true context hallucination).
- **`NOT_ENOUGH_INFORMATION` / `UNSUPPORTED`:** The generated claim cannot be substantiated from the passage alone. For example, the model may state `"Phase 2 added 18 satellites manufactured in Germany."` If the passage states `"Phase 2 added 18 satellites"` without mentioning Germany, the claim is labelled `NOT_ENOUGH_INFORMATION`. This indicates an ungrounded claim relative to the provided context, **NOT** mathematical or empirical proof that the statement is factually false in the physical world.
- The pipeline's `context_hallucination_rate` explicitly defines context hallucination as the sum of contradicted and ungrounded statements. It is a measure of context adherence, not a universal truth validator.

---

## 6. Dataset and Artifact Integrity Audit

Every artifact in the benchmark was re-verified for cryptographic integrity and file tampering:

### 6.1 Dataset Integrity

| Dataset File | Metric / Property | Audited Value | Status |
|---|---|---|---|
| `data/evaluation_dataset.csv` | Raw File SHA-256 | `dd039c374ba725687be0613bcf93b30ae96113e39f8a6b4db3cd11af39a87c16` | **VERIFIED** |
| `data/evaluation_dataset.csv` | Canonical Record Hash | `c9c30df5660f978f163229e3d4b80363c4219a5b78db954934f21214f24b826c` | **VERIFIED** |
| `data/processed/validated_dataset.json` | File SHA-256 | `48d6aaa2e106e87bfc15649a77e2ce8f6bdf58bede4632bbc9d3653138bf79c0` | **VERIFIED** |
| Total Questions | Record Count | Exactly 100 questions | **VERIFIED** |

### 6.2 Git Repository Integrity

| Git Property | Audited Value | Baseline Expectation | Status |
|---|---|---|---|
| Current Branch | `master` | `master` | **MATCH** |
| HEAD Commit Hash | `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8` | `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8` | **MATCH** |
| Tracked Modified Files | Exactly 19 files | Exactly 19 files | **MATCH** |
| Git Diff SHA-256 | `f3963852de0d6e52adaea79c5e6c350c1290e9f5ef2adba5560bf782abbdfef3` | Phase 11.1 Preflight Hash | **EXACT MATCH** |

The 19 modified tracked files are:
`src/dashboard/data_loader.py`, `src/evaluation/correctness.py`, `src/evaluation/evaluator.py`, `src/evaluation/lexical_metrics.py`, `src/generation/__init__.py`, `src/generation/generator.py`, `src/generation/model_loader.py`, `src/hallucination/claim_extractor.py`, `src/hallucination/claim_verifier.py`, `src/hallucination/evidence_retriever.py`, `src/hallucination/hallucination_detector.py`, `src/pipeline/aggregation.py`, `src/pipeline/evaluation_orchestrator.py`, `src/pipeline/pipeline_runner.py`, `src/pipeline/result_manager.py`, `tests/test_evaluation.py`, `tests/test_generation.py`, `tests/test_hallucination.py`, `tests/test_pipeline.py`.

### 6.3 Benchmark Output Fingerprints (`results/runs/benchmark_100q_v1/`)

| File Name | File Size (Bytes) | SHA-256 Digest |
|---|---|---|
| `combined_results.json` | 706,998 | `d0f85957252ffa02ea543e90054ebcd974613524385beb9acb91b88e55f614f6` |
| `evaluation_results.json` | 386,924 | `a75a2ab2d16955b8d8823c7ee52ff2555414b847172ef31cb8fccea56f69aa23` |
| `generation_results.json` | 303,541 | `de6740bc0541ff97591c61ee29f49c9adeea40377f51167a1a4a7ebf09721bc3` |
| `hallucination_results.json` | 631,968 | `f936a15d2d6430cb57ad7eb54ec1590b6f7f0a169629e1f4bed4c94bf0fefea3` |
| `model_summary.json` | 61,234 | `c29aa82c1dd49dda1287db3191bcf205a9aa93a69335e456d2b6e297def6bb2d` |
| `question_level_results.csv` | 334,012 | `4ffc67acd088fafb75d713e126d5bc26fc28515baa7ab8b9a61d0ae01ac48fcc` |
| `run_config.json` | 3,257 | `71aacafa090bfe06a22240729146f208920ae4a961946da01b061a169c69292b` |
| `run_metadata.json` | 4,169 | `375b87a8f9b442d0220584d9b97fb895dcbaff67dfe35ebb54371164e12d444c` |

### 6.4 Historical Pilot Fingerprints & Audit Qualification

- **`pilot_5q_v1` (8 files):** All 8 files present and verified; `run_metadata.json` SHA-256: `4350c0aa4772ba66dc14c59b4af6353e4b38c9a610bd70614bc29d28c27051ce`.
- **`pilot_5q_v2` (8 files):** All 8 files present and verified; `run_metadata.json` SHA-256: `8d46f8dd8988b82cdebd3292fb83fcd7b2c1ec11dec4e554ee184fabbbebf34c`.

> [!WARNING]
> **Audit Qualification on Historical Pilot Integrity:**  
> - Current pilot artifacts were inspected and their present files, record counts, and internal consistency were verified.
> - However, earlier audits documented that pre-Phase-10.5 baseline hashes were not captured.
> - Therefore, byte-for-byte preservation against the pre-Phase-10.5 state cannot be independently established.
> - Do not claim historical pilot files are proven untouched unless actual historical baseline hashes can be produced and compared.
> - The successful current integrity checks confirm that present files in `pilot_5q_v1` and `pilot_5q_v2` are fully intact, uncorrupted, and consistent across Phase 10.5 and 11 audits.

---

## 7. Exact Discrepancies Found and Reconciliation Matrix

| Item # | Topic | Execution Report (`11.2`) | Validation Report (`11.3`) | Authoritative Value | Reconciled Status |
|---|---|---|---|---|---|
| **D-01** | Q003 Question Text | `"What is the chemical symbol for gold?"` | `"What is the capital of Australia?"` (err) | `"What is the chemical symbol for gold?"` | **Execution report is correct.** Validation report had copy-paste error from Q001 in Section 4.2. |
| **D-02** | Q003 Reference Answer | `"The chemical symbol for gold is Au."` | `"Canberra"` (err) | `"The chemical symbol for gold is Au."` | **Execution report is correct.** |
| **D-03** | FLAN-T5 Faithfulness Std | Not reported | `0.4707` (err) | `0.4899` (`ddof=0`) | **`model_summary.json` (0.4899) is authoritative.** Validation report had typo. |
| **D-04** | FLAN-T5 Unsupported Std | Not reported | `0.4707` (err) | `0.4899` (`ddof=0`) | **`model_summary.json` (0.4899) is authoritative.** |
| **D-05** | FLAN-T5 Context Halluc. Std | Not reported | `0.4707` (err) | `0.4899` (`ddof=0`) | **`model_summary.json` (0.4899) is authoritative.** |
| **D-06** | FLAN-T5 Overall Correctness | 0.2863 | 0.2863 (with 0.2880 discussion) | `0.2863` ($n=99$) | **0.2863 is mathematically exact.** 0.2880 erroneously divides by 100. |
| **D-07** | Qwen General Knowledge Mean | 0.8682 | 0.8682 (full) / 0.8588 (matched) | 0.8682 ($n=15$) / 0.8588 ($n=14$) | **Both are correct.** 0.8682 is full dataset; 0.8588 is matched without Q003. |
| **D-08** | Standard Deviation Degree of Freedom | Not discussed | Population (`ddof=0`) | `ddof=0` throughout pipeline | **Consistent.** All published std values represent population standard deviation. |

---

## 8. Summary of Values Requiring Correction in Existing Reports

When documentation revisions are authorized, the following specific corrections should be applied to `benchmark_100q_v1_validation_report.md`:

1. **Section 4.2 (Inspection of Empty Response):**  
   - Change `Question Prompt:` from `"What is the capital of Australia?"` to `"What is the chemical symbol for gold?"`.  
   - Change `Reference Answer:` from `"Canberra"` to `"The chemical symbol for gold is Au."`.  
   - Remove `Target Slots: ["Canberra"]`.
2. **Section 8.2 (Macro Per-Question Aggregates Table):**  
   - Change FLAN-T5 `Faithfulness Ratio` standard deviation from `0.4707` to `0.4899`.  
   - Change FLAN-T5 `Unsupported Claim Rate` standard deviation from `0.4707` to `0.4899`.  
   - Change FLAN-T5 `Context Hallucination Rate` standard deviation from `0.4707` to `0.4899`.
3. **Sections 5 & 6 (Sample Clarification):**  
   - Ensure the distinction between Full-Dataset Evaluation ($n=100$ vs. $n=99$) and Matched Pairwise Evaluation ($n=99$ for both) is prominently noted whenever reporting the General Knowledge category (0.8682 full vs. 0.8588 matched).

*Note: Per the execution constraints of Phase 11.3-R, neither the original reports nor any code or benchmark artifacts were modified during this turn.*

---

## 9. Remaining Documented Limitations

The following methodological limitations remain inherent to the dataset and experimental setup, and must be acknowledged in subsequent publications:

1. **Asymmetric Sample Size ($N=100$ vs. $n=99$):**  
   Because FLAN-T5 produced an empty response on Q003, dataset-wide averages reflect 100 questions for Qwen and 99 questions for FLAN-T5. To avoid sample selection bias, any scientific claim of comparative superiority must reference the matched sample ($n=99$, Qwen 0.6477 vs. FLAN-T5 0.2863).
2. **Context-Specific Faithfulness Scope ($n=20$):**  
   Faithfulness and hallucination detection are evaluated strictly on the 20 context-bearing questions. The 80 non-context questions test open-domain knowledge and reasoning, where faithfulness to a prompt context is not applicable.
3. **Distinction between Context Grounding and Factual Truth:**  
   A claim marked `NOT_ENOUGH_INFORMATION` indicates absence of context grounding, not real-world factual falsity.
4. **Empty String Zero Claims:**  
   An empty model response yields zero extracted claims, correctly bypassing hallucination scoring to avoid artificially skewing ratio denominators.

---

## 10. Final Verdict

$$\mathbf{PASS\ WITH\ LIMITATIONS}$$

### Justification:
All identified discrepancies between `benchmark_100q_v1_execution_report.md`, `benchmark_100q_v1_validation_report.md`, and the raw benchmark data have been fully investigated, traced to their mathematical or clerical causes, and resolved. All raw benchmark artifacts and dataset files are cryptographically verified and in 100% mutual agreement. The verdict `PASS WITH LIMITATIONS` is awarded to formally record the documented methodological limitation regarding asymmetric evaluation sample sizes ($n=100$ vs. $n=99$) resulting from FLAN-T5's empty response on Q003.
