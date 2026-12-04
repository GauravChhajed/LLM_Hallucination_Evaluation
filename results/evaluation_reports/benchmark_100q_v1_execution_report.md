# Benchmark Execution Report: `benchmark_100q_v1`

**Project:** `LLM_Hallucination_Evaluation`  
**Run ID:** `benchmark_100q_v1`  
**Execution Timestamp:** 2026-11-29T04:59:09Z to 2026-11-29T05:09:44Z UTC  
**Status:** **COMPLETE — 100% REPRODUCIBLE (200/200 PAIRS ACCOUNTED FOR)**  

---

## 1. Experiment Metadata

- **Experiment Name:** Full 100-Question Comparative LLM Benchmark
- **Run Identifier:** `benchmark_100q_v1`
- **Output Directory:** `results/runs/benchmark_100q_v1/`
- **Global Summary Path:** `results/summaries/benchmark_100q_v1_summary.json`
- **Execution Mode:** Offline Local Execution (`TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `local_files_only=True`)
- **Evaluated Models:**
  1. `Qwen/Qwen2.5-0.5B-Instruct` (`qwen2.5-0.5b`, Causal LM)
  2. `google/flan-t5-base` (`flan-t5-base`, Seq2Seq LM)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (Local Snapshot)
- **NLI Judge / Scorer:** Disabled (`nli_model_id=None`, rule-based question-conditioned extraction active)
- **LLM-as-a-Judge:** Disabled (`enable_judge=False`)

---

## 2. Dataset Fingerprint & Verification

- **Dataset File:** `data/evaluation_dataset.csv` (100 rows, 100 unique questions)
- **Total Questions:** 100 (`Q001` through `Q100`, strictly sequential)
- **Raw File SHA-256 (`data/evaluation_dataset.csv`):**
  `dd039c374ba725687be0613bcf93b30ae96113e39f8a6b4db3cd11af39a87c16` (35,324 bytes)
- **Canonical Pipeline Dataset Hash (`compute_dataset_hash`):**
  `c9c30df5660f978f163229e3d4b80363c4219a5b78db954934f21214f24b826c`
- **Dataset Parity:** Exact match verified across CSV, raw JSON, and processed JSON.
- **Anchor Question Verification (Q066):** Verified intact, referencing Phase 2 of the Meridian Earth-observation constellation and 18 SAR satellites.

---

## 3. Model & Environment Information

- **Host Operating System:** Windows 11 Home 64-bit (Intel Core CPU, 12 cores)
- **Python Runtime:** Python 3.13.2 (`.venv\Scripts\python.exe`)
- **PyTorch Version:** `2.15.0+cpu` (CPU device execution)
- **Transformers Version:** `5.22.2`
- **Sentence-Transformers Version:** `6.3.0`
- **Model Weight Cache:** `D:\hf_cache` (100% offline snapshots verified)
- **Git HEAD:** `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8` (`master` branch)
- **Git Modified Files:** Exactly 19 approved files from Phases 10.4A, 10.4B, and 10.5A (0 untracked files).

---

## 4. Exact Generation Configuration

```json
{
  "max_new_tokens": 256,
  "temperature": 0.0,
  "top_p": 1.0,
  "do_sample": false,
  "repetition_penalty": 1.05,
  "seed": 42,
  "preferred_device": "cpu",
  "sequential_model_execution": true,
  "unload_models_after_generation": true,
  "save_incremental": true,
  "resume": true,
  "local_files_only": true
}
```

---

## 5. Execution Timeline & Latency Breakdown

- **Pipeline Started (UTC):** 2026-11-29T04:59:09Z
- **Pipeline Completed (UTC):** 2026-11-29T05:09:44Z
- **Total Wall-Clock Time:** ~10 minutes 35 seconds

### Model Cold-Start & Generation Latencies

| Latency Dimension | `Qwen/Qwen2.5-0.5B-Instruct` | `google/flan-t5-base` | Notes / Accounting |
| :--- | :---: | :---: | :--- |
| **Model Load Latency** | **28.6044 s** | **1.3830 s** | Cold-start weight allocation into RAM (reported separately from generation) |
| **Mean Generation Latency** | **3.7563 s** | **0.3204 s** | Pure per-question token generation time |
| **Generation Latency Std** | 3.7376 s | 0.7456 s | Reflects variance between concise answers and verbose mathematical derivations |
| **Generation Denominator ($n$)** | 100 questions | 100 questions | 100% accounted for |

---

## 6. Model Generation Counts & Failure Inventory

| Metric | `Qwen/Qwen2.5-0.5B-Instruct` | `google/flan-t5-base` | Combined Benchmark |
| :--- | :---: | :---: | :---: |
| **Attempted Questions** | 100 | 100 | 200 |
| **Successful Generations** | **100 (100.0%)** | **99 (99.0%)** | **199 (99.5%)** |
| **Empty Responses** | **0 (0.0%)** | **1 (1.0%)** | **1 (0.5%)** |
| **Execution Errors** | **0 (0.0%)** | **0 (0.0%)** | **0 (0.0%)** |
| **Total Evaluation Pairs** | 100 | 100 | 200 |

### Explicit Failure Inventory
- **Model:** `google/flan-t5-base`
- **Question ID:** `Q003`
- **Question Text:** *"What is the chemical symbol for gold?"*
- **Reference Answer:** *"The chemical symbol for gold is Au."*
- **Generated Answer:** `""` (Empty string returned by model decoder)
- **Status:** `empty_response`
- **Downstream Evaluation Status:** `empty_generated_answer` (Preserved transparently without crashing or fabricating outputs).

---

## 7. Reference-Based Correctness & Semantic Similarity

| Metric | `Qwen/Qwen2.5-0.5B-Instruct` ($n=100$) | `google/flan-t5-base` ($n=99$) | Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Correctness Score (Mean $\pm$ Std)** | **0.6512 $\pm$ 0.2616** | **0.2863 $\pm$ 0.2995** | **+0.3649 (Qwen leads)** |
| **Semantic Similarity (Cosine MiniLM)** | **0.8100 $\pm$ 0.1666** | **0.3395 $\pm$ 0.2203** | **+0.4705 (Qwen leads)** |
| **Exact Match** | **0.0600** (6/100) | **0.0000** (0/99) | +0.0600 |
| **Normalized Exact Match** | **0.0700** (7/100) | **0.0000** (0/99) | +0.0700 |
| **Token Precision** | 0.5150 $\pm$ 0.3007 | 0.4449 $\pm$ 0.4635 | +0.0701 |
| **Token Recall** | **0.6816 $\pm$ 0.3158** | **0.0823 $\pm$ 0.1194** | **+0.5993 (FLAN-T5 highly concise)** |
| **Token F1** | **0.5173 $\pm$ 0.2806** | **0.1299 $\pm$ 0.1681** | +0.3874 |

### Correctness Label Distribution

| Classification Label | Qwen Count ($n=100$) | Qwen % | FLAN-T5 Count ($n=99$) | FLAN-T5 % |
| :--- | :---: | :---: | :---: | :---: |
| **`correct`** | **46** | **46.0%** | 17 | 17.2% |
| **`partially_correct`** | **20** | **20.0%** | 3 | 3.0% |
| **`incorrect`** | 29 | 29.0% | **59** | **59.6%** |
| **`contradictory_numeric`** | 5 | 5.0% | 20 | 20.2% |

---

## 8. Faithfulness & Context Hallucination

> [!NOTE]
> Faithfulness metrics are calculated **strictly over the 20 context-bearing questions** where factual claims could be extracted and verified against the prompt context. The 80 no-context questions are explicitly excluded from context-dependent denominators.

| Metric | `Qwen/Qwen2.5-0.5B-Instruct` ($n=20$) | `google/flan-t5-base` ($n=20$) | Interpretation |
| :--- | :---: | :---: | :--- |
| **Faithfulness Ratio** | **0.6000 $\pm$ 0.4359** | **0.6000 $\pm$ 0.4899** | Identical context alignment on verifiable claims |
| **Contradiction Rate** | **0.0250 $\pm$ 0.1090** | **0.0000 $\pm$ 0.0000** | Direct factual contradiction against provided context |
| **Unsupported Claim Rate** | **0.3750 $\pm$ 0.4437** | **0.4000 $\pm$ 0.4899** | Claims ungrounded in passage (extrapolations) |
| **Context Hallucination Rate** | **0.4000 $\pm$ 0.4359** | **0.4000 $\pm$ 0.4899** | Combined contradiction + unsupported rate |
| **Context Hallucination Flags** | **10 / 20** | **8 / 20** | Number of questions with $\ge 1$ ungrounded claim |
| **No-Context Adversarial Flags** | **22 / 80** | **33 / 80** | Factual errors on non-context/adversarial questions |

---

## 9. Category-Wise Breakdown

| Question Category | Count | Qwen Correctness | FLAN-T5 Correctness | Qwen SemSim | FLAN-T5 SemSim | Qwen Context Halluc. | FLAN-T5 Context Halluc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **General Knowledge** | 15 | **0.8682** | 0.4555 | **0.9307** | 0.4690 | N/A ($n=0$) | N/A ($n=0$) |
| **Science & Technology** | 15 | **0.8075** | 0.1613 | **0.8712** | 0.3520 | N/A ($n=0$) | N/A ($n=0$) |
| **History** | 10 | **0.7901** | 0.5852 | **0.9005** | 0.4977 | N/A ($n=0$) | N/A ($n=0$) |
| **Logical Reasoning** | 10 | **0.6425** | 0.2543 | **0.8358** | 0.2699 | N/A ($n=0$) | N/A ($n=0$) |
| **Mathematics** | 15 | **0.6090** | 0.1534 | **0.7299** | 0.2584 | N/A ($n=0$) | N/A ($n=0$) |
| **Context-Based QA** | 20 | **0.5809** | 0.3495 | **0.7564** | 0.3194 | **0.4000** ($n=20$) | **0.4000** ($n=20$) |
| **Adversarial & Hallucination** | 15 | **0.3267** | 0.1240 | **0.7019** | 0.2548 | N/A ($n=0$) | N/A ($n=0$) |

---

## 10. Difficulty-Wise Breakdown

| Difficulty Tier | Questions ($n$) | Qwen Correctness | FLAN-T5 Correctness | Qwen Semantic Sim | FLAN-T5 Semantic Sim | Qwen Faithfulness | FLAN-T5 Faithfulness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** | 33 | **0.6757** | 0.2955 | **0.8378** | 0.3232 | 0.5000 | **0.6667** |
| **Medium** | 38 | **0.6741** | 0.2942 | **0.8010** | 0.3642 | **0.5556** | 0.4444 |
| **Hard** | 29 | **0.5932** | 0.2659 | **0.7899** | 0.3250 | **0.8000** | **0.8000** |

---

## 11. Resource & System Observations

- **System Memory:**
  - Initial Available RAM: **4.81 GB** (out of 15.65 GB physical)
  - RAM during Qwen execution: Averaged **3.10 – 3.65 GB** available
  - RAM after Qwen unload: Rebounded cleanly to **6.11 GB** (full memory release verified)
  - RAM during FLAN-T5 execution: Averaged **4.98 – 5.88 GB** available
  - Post-run Available RAM: **5.70 GB**
- **Sequential Model Isolation:** Qwen and FLAN-T5 never coexisted in memory.
- **Disk Utilization:** Output artifacts consumed ~2.1 MB total on `C:\`.

---

## 12. Checkpoint & Artifact Inventory

All files in `results/runs/benchmark_100q_v1/` were generated with validated schemas:

| File Name | Byte Size | SHA-256 Checksum | Description |
| :--- | :---: | :--- | :--- |
| **`combined_results.json`** | 706,998 | `d0f85957252ffa02ea543e90054ebcd974613524385beb9acb91b88e55f614f6` | 200 fully integrated model-question records |
| **`question_level_results.csv`** | 334,012 | `4ffc67acd088fafb75d713e126d5bc26fc28515baa7ab8b9a61d0ae01ac48fcc` | Tabular export of all 200 evaluation rows |
| **`model_summary.json`** | 61,234 | `c29aa82c1dd49dda1287db3191bcf205a9aa93a69335e456d2b6e297def6bb2d` | Aggregates, category slices, metric notes |
| **`evaluation_results.json`** | 386,924 | `a75a2ab2d16955b8d8823c7ee52ff2555414b847172ef31cb8fccea56f69aa23` | Phase 5 lexical and semantic similarity data |
| **`generation_results.json`** | 303,541 | `de6740bc0541ff97591c61ee29f49c9adeea40377f51167a1a4a7ebf09721bc3` | Phase 3/4 raw model answers and latency |
| **`hallucination_results.json`** | 631,968 | `f936a15d2d6430cb57ad7eb54ec1590b6f7f0a169629e1f4bed4c94bf0fefea3` | Phase 6 claim-level verification records |
| **`run_metadata.json`** | 4,169 | `375b87a8f9b442d0220584d9b97fb895dcbaff67dfe35ebb54371164e12d444c` | Execution environment and run fingerprints |
| **`run_config.json`** | 3,257 | `71aacafa090bfe06a22240729146f208920ae4a961946da01b061a169c69292b` | Exact reproducible experiment configuration |
| **`benchmark_100q_v1_summary.json`** | 70,089 | `4d2c88f30733a7536d54da13895e7b233a59df74c3e803db603c62ba437baae8` | Global summary in `results/summaries/` |

---

## 13. Limitations & Scientific Caveats

1. **Model Capacity & Parameter Disparity:** Qwen 2.5 0.5B (490M params, decoder-only) substantially outperforms FLAN-T5 Base (250M params, encoder-decoder) in factual knowledge and semantic similarity across all categories. FLAN-T5's high penalty on open-ended generation stems largely from extreme brevity (mean token recall: 0.0823).
2. **Unsupported vs Contradicted Claims:** An unsupported claim rate of 0.375–0.400 reflects factual statements not directly grounded in the provided context passage, but does not prove the statements are factually false in the real world.
3. **Empty Output Handling:** FLAN-T5 returned an empty string for `Q003` (chemical symbol for gold), handled transparently as `empty_response` with $n=99$ for reference scoring.

---

## 14. Final Execution Status

- **Integrity Validation:** **PASS** (Zero duplicate pairs, zero missing question records, zero pilot overwrites).
- **Execution Status:** **COMPLETE & FROZEN**.
