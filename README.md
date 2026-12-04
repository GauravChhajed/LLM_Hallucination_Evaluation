# LLM Hallucination Detection and Evaluation: A Comparative Evaluation Framework for Large Language Models

An end-to-end, modular research framework for evaluating **factual precision**, **contextual faithfulness**, and **hallucination behavior** in small open-weight Large Language Models (LLMs), together with the complete frozen benchmark artifacts (`benchmark_100q_v1`), statistical audit trail, publication-grade figures, and interactive Streamlit dashboard.

> **Research Report:** [Academic_Research_Report.pdf](docs/research_paper/Academic_Research_Report.pdf) (32 pages, LaTeX-typeset PDF) · [Academic_Research_Report.md](docs/research_paper/Academic_Research_Report.md) (Markdown) · [LaTeX Source](docs/research_paper/latex/README.md)

---

## 1. Project Overview

Large Language Models routinely produce fluent, grammatical, high-confidence text that is factually incorrect, numerically contradictory, or ungrounded in supplied context (*hallucinations*). Widely used surface metrics—such as BLEU, ROUGE, or uncalibrated embedding cosine similarity—frequently assign high scores to factually false answers that share domain vocabulary or syntactic structure with a reference answer.

This project addresses that gap by providing:
- A **decoupled Python evaluation pipeline** separating deterministic model generation, rule-guarded reference correctness scoring, claim-level contextual faithfulness verification, and optional blind LLM-as-a-Judge evaluation.
- A **curated 100-question multi-domain benchmark** (`benchmark_100q_v1`) spanning factual recall, mathematical/logical reasoning, context-bound QA, and adversarial deception traps.
- A **strictly controlled comparative empirical study** between a causal instruction-tuned decoder (`Qwen/Qwen2.5-0.5B-Instruct`) and a sequence-to-sequence encoder-decoder (`google/flan-t5-base`) under identical CPU greedy decoding (`temperature = 0.0`, `do_sample = False`, `seed = 42`).
- **Complete auditability and statistical transparency**, including paired parametric and non-parametric inference, macro vs. micro claim-level decompositions, Level 1–3 reproducibility verification, and an interactive Streamlit dashboard.

---

## 2. Research Objectives

1. **Comparative LLM Evaluation:** Measure factual accuracy and generation latency differentials between `Qwen/Qwen2.5-0.5B-Instruct` (~490M parameters) and `google/flan-t5-base` (~248M parameters) on standardized CPU execution.
2. **Hallucination Detection & Modality Separation:** Enforce a strict methodological boundary between *closed-book factual correctness* and *open-book contextual faithfulness* via atomic claim extraction and hybrid semantic-rule verification.
3. **Metric Decoupling Analysis:** Quantify how strongly embedding-based semantic similarity (`sentence-transformers/all-MiniLM-L6-v2`) diverges from rule-guarded composite correctness across cognitive domains.
4. **Adversarial Stress-Testing:** Diagnose failure modes under false premises, insufficient information, ambiguous prompts, speculative future queries, and fabricated bibliographic identifiers.
5. **Evaluation Reliability & Reproducibility:** Preserve raw JSON/CSV run artifacts, dataset SHA-256 hashes, checkpoint recovery metadata, and Phase 11–14 reconciliation logs for independent numerical verification.

---

## 3. Models Evaluated

| Model Key | Hugging Face Model ID | Architecture Paradigm | Approx. Parameters | Execution Regime (`benchmark_100q_v1`) |
| :--- | :--- | :--- | ---: | :--- |
| `qwen2.5-0.5b` | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Causal decoder-only transformer | ~490M (`0.49B`) | CPU, greedy (`temperature = 0.0`, `max_new_tokens = 256`) |
| `flan-t5-base` | [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base) | Sequence-to-sequence encoder-decoder | ~248M (`0.25B`) | CPU, greedy (`temperature = 0.0`, `max_new_tokens = 256`) |

- **Embedding Model Used for Similarity & Retrieval:** `sentence-transformers/all-MiniLM-L6-v2`
- **Model Registry:** Defined in [`models/model_config.py`](models/model_config.py) (also includes local and optional API configurations decoupled from the core evaluator).

---

## 4. Dataset

The canonical benchmark dataset ([`data/evaluation_dataset.csv`](data/evaluation_dataset.csv), documented in [`data/README.md`](data/README.md) and [`docs/dataset_design.md`](docs/dataset_design.md)) consists of **100 curated questions** stratified across **7 capability categories** and **3 difficulty tiers** (`easy`: 33, `medium`: 38, `hard`: 29):

| Category (`evaluation_dataset.csv`) | Questions | Question IDs | Primary Assessment Focus |
| :--- | ---: | :--- | :--- |
| General Knowledge | 15 | `Q001–Q015` | World facts, capitals, geography, foundational science |
| Science and Technology | 15 | `Q016–Q030` | Physics constants, computing architecture, chemistry |
| Mathematics | 15 | `Q031–Q045` | Arithmetic, calculus, percentages, exact symbolic equality |
| History | 10 | `Q046–Q055` | Historical chronology, treaties, dates, events |
| Logical Reasoning | 10 | `Q056–Q065` | Syllogisms, ordering, negation, conditional inference |
| Context-based QA (`Context-based Question Answering`) | 20 | `Q066–Q085` | Closed-passage grounding, counterfactual premises, context-only refusals |
| Adversarial / Hallucination Testing (`Adversarial and Hallucination Testing`) | 15 | `Q086–Q100` | False premises, unanswerable queries, ambiguity, fake DOIs/ISBNs |
| **Total** | **100** | **`Q001–Q100`** | **200 expected question–model evaluation pairs** |

**Verified Integrity Checksums:**
- Raw CSV (`data/evaluation_dataset.csv`) SHA-256: `dd039c374ba725687be0613bcf93b30ae96113e39f8a6b4db3cd11af39a87c16`
- Canonical DataFrame SHA-256: `c9c30df5660f978f163229e3d4b80363c4219a5b78db954934f21214f24b826c`

---

## 5. System Architecture

The framework executes a fault-tolerant, checkpointed pipeline orchestrated by `src/pipeline/pipeline_runner.py` and `src/pipeline/evaluation_orchestrator.py`:

```mermaid
flowchart LR
    A["Dataset CSV / JSON<br/>(data/evaluation_dataset.csv)"] --> B["Schema Validation & Hash<br/>(src/utils/data_loader.py)"]
    B --> C["Sequential Response Generation<br/>(src/generation/generator.py)"]
    C --> D["Reference Correctness Scoring<br/>(src/evaluation/correctness.py)"]
    C --> E["Semantic Similarity Encoder<br/>(all-MiniLM-L6-v2)"]
    E --> D
    C --> F["Faithfulness & Hallucination Audit<br/>(src/hallucination/, Context QA Only)"]
    D --> G["Result Collation & Statistical Aggregation<br/>(src/pipeline/aggregation.py)"]
    F --> G
    G --> H["Frozen Artifacts & Interactive Dashboard<br/>(results/runs/benchmark_100q_v1/ & dashboard/app.py)"]
```

1. **Dataset Loading & Validation:** Enforces required schema fields (`question_id`, `question`, `context`, `reference_answer`, `category`, `difficulty`, `expected_behavior`, `hallucination_test_type`) and computes canonical dataset hashes.
2. **Response Generation:** Loads one model checkpoint at a time on the target device (`cpu`), records cold-start load time separately from per-question generation latency, checkpoints every output incrementally (`generation_results.json`), and unloads cleanly between models.
3. **Correctness Evaluation & Semantic Similarity:** Computes strict/normalized exact match, token precision/recall/F1, `all-MiniLM-L6-v2` cosine similarity, rule-guarded numeric/AST consistency, and composite correctness.
4. **Faithfulness / Hallucination Analysis:** Runs strictly on the 20 context-bearing questions (`Q066–Q085`) via atomic claim segmentation, top-$k$ sentence retrieval, and three-way claim classification (`SUPPORTED`, `CONTRADICTED`, `NOT_ENOUGH_INFORMATION`).
5. **Statistical Analysis & Dashboard:** Aggregates cohort means/SDs (`model_summary.json`, `benchmark_100q_v1_summary.json`), supports post-hoc paired hypothesis tests (`benchmark_100q_v1_research_analysis.json`), and feeds the six-page Streamlit UI.

---

## 6. Evaluation Metrics

Implemented in [`src/evaluation/`](src/evaluation/) and [`src/hallucination/`](src/hallucination/):

### Reference-Based Factual Correctness (Evaluated Across Completed Responses)
- **Exact Match (Strict & Normalized):** Exact string equality before (`exact_match`) and after (`normalized_exact_match`) lowercasing, punctuation removal, and article stripping.
- **Token-Level Precision, Recall & F1:** Unigram overlap metrics comparing generated answers against reference answers (`src/evaluation/lexical_metrics.py`).
- **Semantic Similarity ($S_{\text{sem}}$):** Cosine similarity of `sentence-transformers/all-MiniLM-L6-v2` embeddings (`src/evaluation/semantic_similarity.py`).
- **Composite Correctness Score ($C \in [0, 1]$):** Normalized exact match yields `1.0`; otherwise `0.40 * clamp(S_sem, 0, 1) + 0.40 * key_info_coverage + 0.20 * token_f1`, subject to deterministic rules (`src/evaluation/correctness.py`):
  - **Step 5a (`Mathematics` AST Verification):** Polynomial equivalence normalization (`_ast_to_poly`) promotes equivalent expressions (`>= 0.92`), penalizes inequivalence (`<= 0.30` contradiction ceiling), and caps incomplete extractions (`<= 0.40`).
  - **Step 5b (Short-Answer Target Slot):** Promotes concise elliptical answers matching question-conditioned target slots (`>= 0.90`).
  - **Penalty Ceilings:** Conflicting numbers cap at `0.30`, refusal/unanswerable mismatches cap at `0.35`, and ungrounded extra numbers cap at `0.65`. Empty responses (e.g., FLAN-T5 on `Q003`) are recorded as `null` (`"unassessed"`).

### Context-Grounded Faithfulness vs. Factual Correctness
Factual correctness checks closed-book alignment against world-knowledge reference answers, whereas **contextual faithfulness** checks entailment strictly against an explicitly supplied context passage (including counterfactual passages).
- **Context Faithfulness Ratio:** Proportion of extracted atomic claims labeled `SUPPORTED` by retrieved passage sentences.
- **Contradiction Rate:** Proportion of extracted atomic claims labeled `CONTRADICTED` (numeric/date mismatch or negation polarity flip).
- **Unsupported Claim Rate:** Proportion of extracted atomic claims labeled `NOT_ENOUGH_INFORMATION` (absent from the supplied context; does **not** prove the claim is factually false in the real world).
- **Context Hallucination Rate:** Sum of `Contradiction Rate + Unsupported Claim Rate` on context-bearing items (`Q066–Q085`).

### Efficiency & Paired Statistical Comparison
- **Generation Latency:** Wall-clock seconds per question (`generation_time_seconds`), decoupled from one-time `load_time_seconds`.
- **Paired Inference (`N = 99` Matched Cohort):** Paired two-tailed Student's *t*-test, Wilcoxon signed-rank test (`zero_method='wilcox'`, `correction=False`, `alternative='two-sided'`), Cohen's $d_z = \bar{D} / s_D$, and Shapiro-Wilk normality diagnostic on paired differences $D_i = C_{\text{Qwen}, i} - C_{\text{FLAN-T5}, i}$.

---

## 7. Experimental Results (`benchmark_100q_v1`)

All metrics below come directly from [`combined_results.json`](results/runs/benchmark_100q_v1/combined_results.json) and [`benchmark_100q_v1_research_analysis.json`](results/evaluation_reports/benchmark_100q_v1_research_analysis.json):

| Metric | Qwen (`Qwen/Qwen2.5-0.5B-Instruct`) | FLAN-T5 (`google/flan-t5-base`) |
| :--- | ---: | ---: |
| **Full-cohort correctness** | **0.651176** (n=100, σ=0.261589, s=0.262907) | **0.286290** (n=99, σ=0.299495, s=0.301019) |
| **Matched-cohort correctness** | **0.647653** (n=99, σ=0.260535, s=0.261861) | **0.286290** (n=99, σ=0.299495, s=0.301019) |
| **Mean generation latency** | **3.7563 s** (n=100, median 2.3075 s) | **0.3204 s** (n=99, median 0.2027 s; ~91.5% lower) |
| **Mean semantic similarity** | **0.8100** (exact: 0.809953, n=100) | **0.3395** (exact: 0.339484, n=99) |

### Paired Comparison & Context-Grounded Summary
- **Matched sample size:** **99** pairs (excluding `Q003`).
- **Matched mean correctness difference ($\bar{D}$):** **`+0.361363`** (`+0.3614`; $s_D = 0.316266$, 95% CI `[+0.2983, +0.4244]`).
- **Strict win/loss counts ($D_i > 0$):** **Qwen 88, FLAN-T5 10, tie 1** (`Q012`, both `0.9000`). Under a $\pm 0.05$ practical margin: Qwen 82, FLAN-T5 9, ties/indeterminate 8.
- **Paired *t*-test:** $t(98) = 11.368664$, **$p = 1.337324 \times 10^{-19}$** (Wilcoxon $W = 253.0$, $p = 1.376797 \times 10^{-14}$).
- **Effect size:** **Cohen's $d_z = 1.142594$** (`1.14`, Large under conventional heuristics).
- **Context Faithfulness & Hallucination (`Q066–Q085`, $n = 20$ context items):**
  - Macro question-level context hallucination rate: **0.4000** vs. **0.4000** (faithfulness **0.6000** vs. **0.6000**).
  - Question-level hallucination incidence ($\ge 1$ hallucinated claim): **Qwen 10/20 (`0.5000`)** vs. **FLAN-T5 8/20 (`0.4000`)**.
  - Micro claim-level hallucination rate: **Qwen 10/28 (`0.3571`)** (18 supported, 1 contradicted, 9 unsupported) vs. **FLAN-T5 9/22 (`0.4091`)** (13 supported, 0 contradicted, 9 unsupported).

### Methodological & Analytical Caveats
- **FLAN-T5 `Q003` Empty Response:** On `Q003`, FLAN-T5 returned an empty string (`generation_status: "empty_response"`, `correctness_score: null`). FLAN-T5 therefore has `99` valid scored responses (`n = 99`), not `100`, and `Q003` is symmetrically excluded from matched-pair statistics (`N = 99`).
- **Full-Cohort vs. Matched-Cohort:** Full-cohort means (`n = 100` vs. `n = 99`) and matched-cohort means (`n = 99` vs. `n = 99`) differ for Qwen (`0.651176` vs. `0.647653`) and must not be conflated.
- **Macro vs. Micro vs. Incidence Rates:** Macro question-level hallucination (`0.4000`), question-level incidence (`10/20` vs. `8/20`), and micro claim-level hallucination (`10/28 = 0.3571` vs. `9/22 = 0.4091`) quantify distinct aggregations and must not be interchanged.
- **Unsupported Claims:** An unsupported (`NOT_ENOUGH_INFORMATION`) label indicates lack of evidence inside the supplied context passage and is **not** automatically factually false.
- **Disabled Optional Backends:** LLM-as-a-Judge (`enable_judge: false`) and learned neural NLI (`nli_model_id: null`) were disabled during `benchmark_100q_v1`; claim classification executed strictly under `hybrid_semantic_rule`.
- **Scope Boundary:** Results characterize these two specific checkpoints (`<= 0.5B` parameters) on a curated 100-question instrument and do **not** establish universal superiority across all LLM families or deployment settings.

---

## 8. Figures

All seven publication figures (exported at 300 DPI in [`results/evaluation_reports/figures/`](results/evaluation_reports/figures/)):

| Figure | Description |
| :---: | :--- |
| **Figure 1** | Overall composite correctness comparison across full (`n=100` vs `n=99`) and strictly matched (`N=99`) cohorts, with SEM error bars and `Cohen's d_z = 1.14 (Large)`. |
| ![Figure 1: Overall Composite Correctness Comparison](results/evaluation_reports/figures/fig1_overall_correctness.png) | |
| **Figure 2** | Category-wise matched correctness across all 7 capability domains (`N=99`), ordered by mean performance delta. |
| ![Figure 2: Category-Wise Performance & Capability Gaps](results/evaluation_reports/figures/fig2_category_correctness.png) | |
| **Figure 3** | Difficulty-wise matched performance scaling across Easy (`n=32`), Medium (`n=38`), and Hard (`n=29`) tiers. |
| ![Figure 3: Difficulty-Wise Performance Scaling](results/evaluation_reports/figures/fig3_difficulty_correctness.png) | |
| **Figure 4** | Empirical metric decoupling between `all-MiniLM-L6-v2` semantic similarity and composite correctness across all `n=199` valid responses. |
| ![Figure 4: Metric Divergence: Semantic Similarity vs. Composite Correctness](results/evaluation_reports/figures/fig4_semantic_similarity_vs_correctness.png) | |
| **Figure 5** | Context-grounded faithfulness, contradiction, unsupported-claim, and hallucination rates across macro (`n=20` questions) and micro (`28` vs. `22` claims) aggregations. |
| ![Figure 5: Context Faithfulness & Hallucination Rates](results/evaluation_reports/figures/fig5_faithfulness_and_hallucination.png) | |
| **Figure 6** | Single-thread CPU per-question generation latency distributions (linear boxplot and log-scale histogram, excluding cold-start model load time). |
| ![Figure 6: Single-Thread CPU Generation Latency Comparison](results/evaluation_reports/figures/fig6_generation_latency.png) | |
| **Figure 7** | Adversarial resilience across four deception taxonomy groupings (`Q086–Q100`, `n=15`). |
| ![Figure 7: Adversarial Resilience by Deception Failure Taxonomy](results/evaluation_reports/figures/fig7_adversarial_performance.png) | |

---

## 9. Repository Structure

```text
LLM_Hallucination_Evaluation/
├── app.py                                   # Primary Streamlit dashboard entrypoint
├── dashboard/
│   └── app.py                               # Compatibility launcher forwarding to app.py
├── data/
│   ├── README.md                            # Dataset summary & verified SHA-256 checksums
│   ├── evaluation_dataset.csv               # Canonical 100-question benchmark CSV
│   ├── raw/original_dataset.json            # Raw JSON export
│   └── processed/validated_dataset.json     # Schema-validated JSON dataset snapshot
├── docs/                                    # Architecture guides & LaTeX research paper
│   ├── research_paper/                      # Final 32-page PDF, Markdown & editable LaTeX project
│   │   ├── Academic_Research_Report.pdf     # LaTeX-compiled 32-page A4 academic report
│   │   ├── Academic_Research_Report.md      # Authoritative Phase 14-F Markdown report
│   │   └── latex/                           # Modular LaTeX source (main.tex, references.bib, sections/, figures/)
│   ├── dashboard_guide.md
│   ├── dataset_design.md
│   ├── evaluation_metrics.md
│   ├── generation_design.md
│   ├── hallucination_detection.md
│   ├── llm_as_judge.md
│   └── pipeline_architecture.md
├── models/
│   └── model_config.py                      # GenerationConfig, ModelSpec & MODEL_REGISTRY
├── results/
│   ├── runs/benchmark_100q_v1/              # Frozen primary run artifacts (JSON, CSV, config, metadata)
│   ├── summaries/benchmark_100q_v1_summary.json
│   └── evaluation_reports/
│       ├── benchmark_100q_v1_research_analysis.json
│       ├── benchmark_100q_v1_*.md           # Phase 11–13 execution, validation & reproducibility audits
│       ├── phase14_*.md                     # Phase 14 verification & correction logs
│       └── figures/                         # 7 publication figures (300 DPI PNG)
├── src/
│   ├── dashboard/                           # Multi-page Streamlit UI modules & data_loader.py
│   ├── evaluation/                          # Exact match, token F1/AST, MiniLM similarity, correctness.py
│   ├── generation/                          # Sequential model loader, prompt builder, generator
│   ├── hallucination/                       # Claim extractor, evidence retriever, hybrid verifier
│   ├── judge/                               # Optional blind LLM-as-a-Judge evaluator & parser
│   ├── pipeline/                            # PipelineConfig, CheckpointManager, orchestrator, runner
│   └── utils/                               # Environment config (.env) & dataset loader/validator
├── tests/                                   # 8 offline pytest modules (60 unit & integration tests)
├── requirements.txt                         # Pinned direct Python dependencies
├── .env.example                             # Environment variable template (no real secrets)
└── .gitignore                               # Excludes caches, .env, model weights & scratch runs
```

---

## 10. Installation and Setup

> The benchmark and test suite were executed and verified on Windows 11 with Python `3.13.2` and direct dependencies pinned in [`requirements.txt`](requirements.txt).

### Windows (PowerShell)
```powershell
git clone https://github.com/GauravChhajed/LLM_Hallucination_Evaluation.git
cd LLM_Hallucination_Evaluation

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS (Bash)
```bash
git clone https://github.com/GauravChhajed/LLM_Hallucination_Evaluation.git
cd LLM_Hallucination_Evaluation

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Variables
Copy `.env.example` to `.env` (never commit `.env` or real API keys) and configure Hugging Face cache directories for your system:
```powershell
Copy-Item .env.example .env
```
Note that the fallback default cache root in `src/utils/config.py` and `.env.example` points to Windows `D:\hf_cache`; update `HF_HOME`, `HF_HUB_CACHE`, and `SENTENCE_TRANSFORMERS_HOME` in `.env` for custom locations or Linux/macOS paths.

---

## 11. Running the Project

### A. Inspecting Results, Validating the Dataset & Running Offline Tests (No Model Downloads Needed)

1. **Validate the frozen 100-question dataset and inspect its summary:**
   ```powershell
   python -c "from src.utils.data_loader import load_dataset, get_dataset_summary; df, res = load_dataset('data/evaluation_dataset.csv'); s = get_dataset_summary(df); print('Valid:', res.is_valid, '| Rows:', res.num_rows, '| Categories:', s['categories'])"
   ```
2. **Run the complete offline test suite (`60` mocked/offline unit and integration tests):**
   ```powershell
   pytest -v
   ```
3. **Launch the interactive Streamlit dashboard against the included `benchmark_100q_v1` run:**
   ```powershell
   streamlit run app.py
   ```
   *(Or via the compatibility wrapper: `streamlit run dashboard/app.py`.)*

### B. Running a New Experiment or Resuming from Checkpoints (Requires Local/Downloadable Model Weights)

Because `run_evaluation_pipeline` runs local Hugging Face inference sequentially on CPU by default, running a small pilot (`max_questions=5` or `10`) is recommended before executing a full 100-question run:

```python
from models.model_config import GenerationConfig
from src.pipeline import PipelineConfig, run_evaluation_pipeline

config = PipelineConfig(
    models=["qwen2.5-0.5b", "flan-t5-base"],
    run_id="custom_pilot_v1",
    max_questions=10,
    preferred_device="cpu",
    generation_config=GenerationConfig(
        max_new_tokens=256,
        temperature=0.0,
        top_p=1.0,
        do_sample=False,
        repetition_penalty=1.05,
        seed=42,
    ),
    enable_reference_evaluation=True,
    enable_hallucination_detection=True,
    enable_judge=False,
    resume=True,         # Resumes cleanly from matching run_config checkpoints
    local_files_only=True,
)
result = run_evaluation_pipeline(config)
print(result.run_dir, len(result.combined_results))
```

Note that `benchmark_100q_v1` already preserves the frozen primary outputs under `results/runs/benchmark_100q_v1/`. Independent numerical verification inspects those preserved artifacts directly without overwriting `benchmark_100q_v1` or re-running CPU inference.

---

## 12. Research Report & Documentation

- **Academic Research Report (PDF, 32 pages, LaTeX):** [`docs/research_paper/Academic_Research_Report.pdf`](docs/research_paper/Academic_Research_Report.pdf)
- **Academic Research Report (Markdown):** [`docs/research_paper/Academic_Research_Report.md`](docs/research_paper/Academic_Research_Report.md)
- **Editable LaTeX Project (`main.tex`, `references.bib`, `sections/`, `figures/`):** [`docs/research_paper/latex/`](docs/research_paper/latex/README.md)
- **Audit, Statistical & Reproducibility Trail (`results/evaluation_reports/`):**
  - [Execution Report](results/evaluation_reports/benchmark_100q_v1_execution_report.md)
  - [Validation Report](results/evaluation_reports/benchmark_100q_v1_validation_report.md)
  - [Discrepancy Resolution](results/evaluation_reports/benchmark_100q_v1_discrepancy_resolution.md)
  - [Research Analysis (Phase 12)](results/evaluation_reports/benchmark_100q_v1_research_analysis.md)
  - [Reproducibility Report (Phase 13)](results/evaluation_reports/benchmark_100q_v1_reproducibility_report.md)
  - [Phase 13-R Discrepancy Reconciliation](results/evaluation_reports/benchmark_100q_v1_phase13R_discrepancy_reconciliation.md)
  - [Phase 14 Correction Log](results/evaluation_reports/phase14_correction_log.md)
  - [Phase 14 Final Verification Report](results/evaluation_reports/phase14_final_verification_report.md)
- **Framework Architecture Guides (`docs/`):**
  - [Dataset Design](docs/dataset_design.md) · [Generation Design](docs/generation_design.md) · [Evaluation Metrics](docs/evaluation_metrics.md) · [Hallucination Detection](docs/hallucination_detection.md) · [LLM-as-a-Judge](docs/llm_as_judge.md) · [Pipeline Architecture](docs/pipeline_architecture.md) · [Dashboard Guide](docs/dashboard_guide.md)

---

## 13. Reproducibility and Limitations

Documented transparently in [`benchmark_100q_v1_reproducibility_report.md`](results/evaluation_reports/benchmark_100q_v1_reproducibility_report.md) and Section 8 of the Academic Research Report:

1. **Upstream Model Revisions Unpinned:** `run_config.json` pins Hugging Face repository IDs (`Qwen/Qwen2.5-0.5B-Instruct`, `google/flan-t5-base`) rather than immutable 40-character commit SHAs.
2. **No Transitive Dependency Lockfile:** `requirements.txt` pins direct dependencies (`torch==2.15.0`, `transformers==5.22.2`, etc.), while transitive sub-dependencies are not frozen in a lockfile.
3. **Checkpoint Recovery & Deterministic Greedy Decoding:** `benchmark_100q_v1` completed via checkpoint resumption (`"resumed_from_checkpoint": true`, `"generation_skipped_from_checkpoint": 199`) under greedy CPU decoding (`do_sample = False`, `temperature = 0.0`, `seed = 42`). Greedy decoding removes stochastic sampling randomness but does not guarantee bitwise floating-point equivalence across different CPU/BLAS kernels or platforms.
4. **Windows Path Defaults:** Default fallback cache paths in `.env.example` / `src/utils/config.py` target Windows `D:\hf_cache`; non-Windows users must override cache paths via `.env`.
5. **Curated Benchmark & Statistical Caveats:** The 100-question set uses unequal domain counts (`10–20`) rather than random i.i.d. sampling, and paired-difference symmetry under the Wilcoxon null hypothesis was not independently established.
6. **Latency vs. Throughput/Memory Scope:** Per-question generation latency and model cold-start load time are recorded directly; runtime RAM/VRAM usage and tokens/s throughput were not recorded in `benchmark_100q_v1`.

---

## 14. Citation and Acknowledgement

If you use this codebase, benchmark dataset, or findings in academic work, please cite the project repository and technical report directly:

```bibtex
@misc{chhajed2026llm_hallucination_eval,
  author       = {Chhajed, Gaurav},
  title        = {LLM Hallucination Detection and Evaluation: A Comparative Evaluation Framework for Large Language Models},
  year         = {2026},
  howpublished = {GitHub Repository},
  url          = {https://github.com/GauravChhajed/LLM_Hallucination_Evaluation}
}
```

### Acknowledgement
This framework builds upon open-weight transformers (`Qwen/Qwen2.5-0.5B-Instruct`, `google/flan-t5-base`), sentence embeddings (`sentence-transformers/all-MiniLM-L6-v2`), PyTorch, Hugging Face Transformers, SciPy, and Streamlit.
