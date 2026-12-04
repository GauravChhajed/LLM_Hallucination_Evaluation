# Phase 14-F — Final Academic Report Verification

**Project:** LLM Hallucination Detection and Evaluation Framework  
**Repository:** `LLM_Hallucination_Evaluation`  
**Branch:** `master`  
**Git HEAD:** `b7e7c2ee1229e315b3e03114ae5b4e9cf51660f8`  
**Authoritative Document:** [academic_research_report.md](file:///C:/Users/hp/OneDrive/Desktop/llm%20project/LLM_Hallucination_Evaluation/results/evaluation_reports/academic_research_report.md)  
**Correction Log:** [phase14_correction_log.md](file:///C:/Users/hp/OneDrive/Desktop/llm%20project/LLM_Hallucination_Evaluation/results/evaluation_reports/phase14_correction_log.md)  
**Final Review Date:** December 2026  

---

## 1. Executive Audit Summary

This document records the cumulative Phase 14 verification across Phases 14-D, 14-E, and 14-F for `academic_research_report.md` (originally initiated in Phase 14-D and finalized in Phase 14-F):
1. All 14 bibliography entries verified against primary publication records (Phase 14-D).
2. All 7 PNG figures visually and quantitatively verified against `combined_results.json` and `benchmark_100q_v1_research_analysis.json` (Phase 14-D).
3. Statistical assumptions, macro/micro/incidence metrics, latency/load terminology, output-token metrics, causal qualifications, and per-category strict win counts verified against source JSON records (Phases 14-D through 14-F).
4. Source-code implementation fidelity verified across `src/hallucination/*.py` and `src/evaluation/*.py` including Appendix B (Phases 14-D & 14-E).
5. Repository Git invariants, `.gitignore` rules, and temporary script inventory verified cleanly.

All frozen benchmark artifacts (`combined_results.json`, `run_summary.json`, dataset CSV, model outputs, Phase 11–13 reports) and all 19 tracked source/test modifications remained untouched.

---

## 2. Bibliography Verification Matrix (All 14 Entries)

All 14 references in Section 11 were individually verified against primary academic records and checked for 1:1 bijective linkage with in-text citations:

| # | Citation Key | Primary Verification Record | Deficiencies Found in Prior Draft | Resolution Applied in Phase 14-D | Status |
|---:|:---|:---|:---|:---|:---:|
| 1 | `Chung et al. (2022)` | `arXiv:2210.11416` (later *JMLR*, 25(70), 1–53, 2024) | Corrupted author name `Mostajabdaveh, M.`, wrong middle author placement (`Zhao, W.`, `Chi, E. X.`), omitted 22 coauthors | Corrected to `Dehghani, M.`, verified all 35 authors in exact order from `arXiv:2210.11416`, and noted 2024 *JMLR* publication | Verified & Fixed |
| 2 | `Cohen (1988)` | *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.), Lawrence Erlbaum | Missing ISBN | Verified title, edition, publisher, year; added `ISBN: 978-0805802832` | Verified |
| 3 | `Huang et al. (2023)` | `arXiv:2311.05232` (later *ACM TOIS*, 43(2), 2025, `10.1145/3703155`) | Combined 2023 year with erroneous `*ACM Computing Surveys*, 56(12), 1-42` | Selected Option A (`arXiv:2311.05232`, 2023) matching all `(Huang et al., 2023)` in-text citations and verified all 11 authors | Verified & Fixed |
| 4 | `Ji et al. (2023)` | *ACM Computing Surveys*, 55(12), Article 248, 1–38 (`10.1145/3571730`) | Sixth author listed erroneously as `Yan, Y.` instead of `Xu, Y.` (`Yan Xu`); missing Article ID & DOI | Corrected `Yan, Y.` to `Xu, Y.`; added `Article 248` and DOI `https://doi.org/10.1145/3571730` | Verified & Fixed |
| 5 | `Lin (2004)` | *ACL-04 Workshop: Text Summarization Branches Out*, pp. 74–81 (`W04-1013`) | Missing publisher & stable ACL Anthology URL | Added ACL publisher and `https://aclanthology.org/W04-1013` | Verified |
| 6 | `Min et al. (2023)` | *EMNLP 2023*, pp. 12076–12100 (`10.18653/v1/2023.emnlp-main.741`) | Missing publisher & DOI | Verified authors, title, pages; added ACL publisher & DOI | Verified |
| 7 | `Papineni et al. (2002)` | *ACL 2002*, pp. 311–318 (`10.3115/1073083.1073135`) | Missing publisher & DOI | Verified authors, title, pages; added ACL publisher & DOI | Verified |
| 8 | `Qwen Team (2024)` | *Qwen2.5 Technical Report*, `arXiv:2412.15115` | Combined blog post title (*"Qwen2.5: A party of foundation models"*) with technical report `arXiv:2412.15115` | Corrected title to `"Qwen2.5 technical report"` with `arXiv:2412.15115` and `https://arxiv.org/abs/2412.15115` | Verified & Fixed |
| 9 | `Raffel et al. (2020)` | *JMLR*, 21(140), 1–67 | Missing stable JMLR URL | Verified all 9 authors, vol 21(140), pp. 1–67; added `https://jmlr.org/papers/v21/20-074.html` | Verified |
| 10 | `Reimers & Gurevych (2019)` | *EMNLP-IJCNLP 2019*, pp. 3982–3992 (`10.18653/v1/D19-1410`) | Omitted `-IJCNLP` in conference name & DOI | Corrected conference name and added ACL publisher & DOI | Verified |
| 11 | `Student (1908)` | *Biometrika*, 6(1), 1–25 (`10.1093/biomet/6.1.1`) | Missing DOI | Verified title, vol 6(1), pp. 1–25; added DOI | Verified |
| 12 | `Vaswani et al. (2017)` | *NeurIPS 2017*, Vol. 30, pp. 5998–6008 | Missing page range | Verified all 8 authors, Vol. 30; added `pp. 5998–6008` | Verified |
| 13 | `Wilcoxon (1945)` | *Biometrics Bulletin*, 1(6), 80–83 (`10.2307/3001968`) | Missing DOI | Verified title, vol 1(6), pp. 80–83; added JSTOR DOI | Verified |
| 14 | `Zheng et al. (2023)` | *NeurIPS 2023*, Vol. 36, pp. 46595–46623 | Missing page numbers (`36.` only) | Verified all 13 authors, Vol. 36; added `pp. 46595–46623` | Verified |

Every bibliography entry is actively cited in the report body, and zero in-text citations lack a bibliography entry.

---

## 3. Figure-by-Figure Inspection Results (All 7 PNGs)

All seven PNG files in `results/evaluation_reports/figures/` were opened and visually inspected, with plotted numbers cross-checked against `combined_results.json` and `benchmark_100q_v1_research_analysis.json`:

| Figure File | Size (Bytes) | Visual Integrity | Denominators & Labels Checked | Quantitative Match vs. JSON | Actions Taken |
|:---|---:|:---:|:---|:---:|:---|
| `fig1_overall_correctness.png` | 172,631 | Clean (`2400 × 1650` px, 300 DPI) | Full (`Qwen n=100`, `FLAN n=99` excl. Q003) vs. Matched (`n=99` pairs); error bars = SEM (`s / sqrt(n)`) | Exact: `0.6512`, `0.2863`, `0.6477`, `+0.3614`, $p=1.34\times 10^{-19}$, $d_z=1.14$ `(Large)`, `88/10/1` | Fixed Appendix D caption; regenerated strictly to change `(Very Large)` -> `(Large)` |
| `fig2_category_correctness.png` | 211,406 | Clean | All 7 categories across `n=99` matched (`n=15,15,14,10,20,10,15`) | Exact category means & deltas (`+0.6463` to `+0.2028`); General Knowledge correctly `n=14` | Retained unchanged |
| `fig3_difficulty_correctness.png` | 165,629 | Clean | Easy `n=32`, Medium `n=38`, Hard `n=29` (sum = 99 matched) | Exact: Qwen `0.6656/0.6741/0.5932`, FLAN `0.2955/0.2942/0.2659`, $\Delta$ `+0.3701/+0.3799/+0.3274` | Retained unchanged |
| `fig4_semantic_similarity_vs_correctness.png` | 392,820 | Clean | Total `n=199` (`Qwen n=100`, `FLAN n=99`, excludes Q003) | Exact quadrant counts (`Q1: 21/2`, `Q2: 0/5`) and callouts (`Q013: Sim=0.877, Corr=0.300`; `Q048: Sim=0.333, Corr=0.900`) | Retained unchanged; fixed Appendix D caption removing non-existent "domain decoupling bars" |
| `fig5_faithfulness_and_hallucination.png` | Regenerated cleanly | Initially clipped `"Context Questio"` at right margin; now clean | Context-only subset (`n=20 qns`), Qwen `n=28 claims`, FLAN `n=22 claims`; 80 no-context questions excluded | Exact: Macro `0.60/0.03/0.38/0.40` (Qwen), `0.60/0.00/0.40/0.40` (FLAN); Micro `0.64/0.04/0.32/0.36` (Qwen), `0.59/0.00/0.41/0.41` (FLAN) | Regenerated strictly to prevent right-edge title clipping (`bbox_inches='tight'`) |
| `fig6_generation_latency.png` | Regenerated cleanly | Clean layout; outlier overlap resolved | `Qwen n=100`, `FLAN n=99 valid, excl. Q003` (`mean=0.3218 s`, rounds to `0.32 s`; `med=0.2029 s`, rounds to `0.20 s`; `max=7.65 s`) | Exact: Qwen `3.76/2.31/19.85 s`, FLAN `0.32/0.20/7.65 s`, `11.7x` | Regenerated strictly to correct erroneous `"per-token"` subtitle -> `"per-question"` and clarify `(n=99 valid, excl. Q003)` |
| `fig7_adversarial_performance.png` | 261,866 | Clean | 4 groupings covering `Q086–Q100` (`n=4, 3, 3, 5`; sum = 15) | Exact: `0.3500/0.2211`, `0.3293/0.1425`, `0.2542/0.0506`, `0.3500/0.0791` | Retained unchanged; rewrote Section 5.6 Table 5 to align directly with `Q086–Q100` |

---

## 4. Statistical and Methodological Audit Findings

1. **Wilcoxon & Shapiro-Wilk Distinction (Sections 3.6, 5.9, 8.4):**
   - Verified raw outputs: `N=99` matched pairs, 1 zero difference (`Q012`), `N_r=98` nonzero pairs, `W_+ = 4598.0`, `W_- = 253.0`, `W = 253.0`, two-sided `p = 1.376797e-14`, `zero_method='wilcox'`, `correction=False`, `alternative='two-sided'`.
   - Verified Shapiro-Wilk `W = 0.9799, p = 0.1344` and corrected the report so it never treats Shapiro-Wilk as a proof of normality or a test of Wilcoxon symmetry.
2. **Claim Volume vs. Supported Claims per Question (Sections 5.5, 6.3, 9.1):**
   - Verified directly from `combined_results.json` across the 20 context questions (`Q066–Q085`):
     - Qwen: `28` claims (`18` supported, `1` contradicted, `9` `NOT_ENOUGH_INFORMATION`) -> `1.40` total claims/q, `0.90` supported claims/q, `64.29%` supported proportion, `35.71%` micro hallucination rate, `0.4000` macro hallucination rate (`10/20` questions with hallucinations).
     - FLAN-T5: `22` claims (`13` supported, `0` contradicted, `9` `NOT_ENOUGH_INFORMATION`) -> `1.10` total claims/q, `0.65` supported claims/q, `59.09%` supported proportion, `40.91%` micro hallucination rate, `0.4000` macro hallucination rate (`8/20` questions with hallucinations).
3. **Metric Overestimation Investigation (Section 1.5 & Section 5.4):**
   - Checked all category-level `(semantic_similarity - correctness_score)` values in `combined_results.json`:
     - Qwen Overall (`n=100`): `0.809953 - 0.651176 = +0.158777` (`+0.1588`).
     - Qwen Adversarial (`n=15`): `0.701868 - 0.326709 = +0.375159` (`+0.3752`).
     - Qwen Logical Reasoning (`n=10`): `0.835846 - 0.642531 = +0.193315` (`+0.1933`).
     - Qwen Mathematics (`n=15`): `0.729909 - 0.608986 = +0.120923` (`+0.1209`).
     - Qwen Science & Technology (`n=15`): `0.871151 - 0.807541 = +0.063610` (`+0.0636`).
     - FLAN-T5 Science & Technology (`n=15`): `0.352001 - 0.161277 = +0.190724` (`+0.1907`).
   - Could not reconstruct any category-level Mathematics or Science & Technology mean decoupling of `0.44` from preserved artifacts (the only `~0.44–0.45` figures were `0.4524` across the 5 Qwen `has_numeric_contradiction` items, individual math items `Q033`/`Q043`, and context unsupported SD `0.4437`). Removed the `0.44` domain-level claim and replaced it with exact reconstructible domain values.

---

## 5. Source-Code Inspection for Claim Classification & Numeric Guards

Direct inspection of `src/hallucination/*.py`, `src/evaluation/*.py`, and `results/runs/benchmark_100q_v1/run_config.json` established:

1. **`claim_extractor.py`:** Uses deterministic regex sentence segmentation (`split_sentences` with abbreviation and decimal placeholders), heuristic clause-conjunction splitting (`_split_compound_sentence`, `_CLAUSE_VERB_PATTERN`), and pattern filtering (`_REFUSAL_PATTERNS`, `_CONVERSATIONAL_FILLER`). It does **not** use dependency parsing.
2. **`evidence_retriever.py`:** Segments supplied context into sentences (`split_sentences`) and scores claim-sentence pairs via `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2` cosine similarity) plus token Jaccard overlap (`_lexical_jaccard`), retaining top-$k$ (`k=2`) sentences passing `similarity_score >= 0.30` or `lexical_overlap >= 0.25`.
3. **`claim_verifier.py`:** Defines an optional `CrossEncoderNLIScorer`, but `run_config.json` and `run_metadata.json` confirm `nli_model_id: null`. Thus `ClaimVerifier` executed purely under `verifier_backend = "hybrid_semantic_rule"`, consisting of:
   - Deterministic numeric/date conflict guard (`_detect_numeric_conflict`: regex `extract_numeric_tokens` + `_has_incompatible_units` + key-term subject overlap `>= 0.40` or `>= 0.50` when question-conditioned).
   - Deterministic negation polarity flip guard (`_has_negation_flip`: negation tokens + key-term overlap `>= 0.45`).
   - Semantic + key-term support threshold (`best_sim >= 0.55`, `key_term_coverage >= 0.50`, `numbers_grounded`, `qualifier_grounded`).
   - `ClaimVerifier` does **not** invoke AST parsing.
4. **`correctness.py` & `lexical_metrics.py`:** Reference evaluation uses regex numeric extraction (`extract_numeric_tokens`) across general items, and invokes `ast.parse` (`_ast_to_poly` polynomial normalization in `lexical_metrics.py`) **exclusively** in Step 5a of `correctness.py` when `question_type == "Mathematics"` (non-refusal items).

---

## 6. Git-Ignore and Temporary-Script Inventory

### 6.1 Report, Log, and Figures Git Status

Executed `git check-ignore -v` inside repository root `LLM_Hallucination_Evaluation`:
- `results/evaluation_reports/academic_research_report.md` -> **Git-ignored** by `.gitignore:49:results/evaluation_reports/*`
- `results/evaluation_reports/phase14_correction_log.md` -> **Git-ignored** by `.gitignore:49:results/evaluation_reports/*`
- `results/evaluation_reports/phase14_final_verification_report.md` -> **Git-ignored** by `.gitignore:49:results/evaluation_reports/*`
- `results/evaluation_reports/figures/fig1_overall_correctness.png` through `fig7_adversarial_performance.png` -> All 7 **Git-ignored** by `.gitignore:49:results/evaluation_reports/*`
- Tracked files inside `results/evaluation_reports/`: only `results/evaluation_reports/.gitkeep`.

**Implications for Version Control & Submission:** Because `.gitignore` line 49 excludes `results/evaluation_reports/*` (preserving only `.gitkeep`), neither the Phase 11–14 evaluation reports nor the 7 visualization PNGs are tracked in Git commits or git diffs. For thesis/archival submission or external repository sharing, the `results/evaluation_reports/` directory must either be explicitly packaged alongside the Git archive or selectively force-added (`git add -f`) in a dedicated submission commit if approved later.

### 6.2 Temporary Helper Scripts Inventory

All 11 helper scripts listed from Phase 14-C (plus 4 new diagnostic/fix scripts created during Phase 14-D) reside strictly in the agent scratch directory outside the Git repository (`C:\Users\hp\.gemini\antigravity\brain\4c5da675-a25a-40e7-8b83-b4bb3fa999a6\scratch\`). Running `git check-ignore -v` on them returns `"is outside repository"`. Zero temporary scripts exist inside `LLM_Hallucination_Evaluation`.

| Script Filename | Exact Path (under `...\scratch\`) | Git Status | Purpose |
|:---|:---|:---|:---|
| `inspect_keywords.py` | `...\scratch\inspect_keywords.py` | Outside repo | Phase 14-C prose keyword audit |
| `inspect_references.py` | `...\scratch\inspect_references.py` | Outside repo | Phase 14-C bibliography inspection |
| `verify_citations.py` | `...\scratch\verify_citations.py` | Outside repo | Phase 14-C citation cross-check |
| `check_citations_regex.py` | `...\scratch\check_citations_regex.py` | Outside repo | Phase 14-C regex citation verification |
| `apply_phase14c_corrections.py` | `...\scratch\apply_phase14c_corrections.py` | Outside repo | Phase 14-C report text patcher |
| `test_replace.py` | `...\scratch\test_replace.py` | Outside repo | Phase 14-C string-match check |
| `check_targets.py` | `...\scratch\check_targets.py` | Outside repo | Phase 14-C target offset check |
| `check_level3.py` | `...\scratch\check_level3.py` | Outside repo | Phase 14-C box formatting check |
| `check_consequently.py` | `...\scratch\check_consequently.py` | Outside repo | Phase 14-C Section 7.2 target check |
| `verify_academic_report.py` | `...\scratch\verify_academic_report.py` | Outside repo | Phase 14-C report verification |
| `verify_all.py` | `...\scratch\verify_all.py` | Outside repo | Phase 14-C holistic check |
| `inspect_phase14d_data.py` | `...\scratch\inspect_phase14d_data.py` | Outside repo | Phase 14-D metric & claim verification |
| `check_figures_data.py` | `...\scratch\check_figures_data.py` | Outside repo | Phase 14-D Fig 4/6/7 audit |
| `check_appendix_a.py` | `...\scratch\check_appendix_a.py` | Outside repo | Phase 14-D dataset Q&A verification |
| `fix_fig5_fig6.py` | `...\scratch\fix_fig5_fig6.py` | Outside repo | Regenerated `fig5` (title clip) & `fig6` (`per-question`) |
| `apply_phase14d_corrections.py` | `...\scratch\apply_phase14d_corrections.py` | Outside repo | Phase 14-D report correction script |

---

## 7. Phase 14-E Final Consistency Verification

Phase 14-E audited and resolved the final consistency items across [academic_research_report.md](file:///C:/Users/hp/OneDrive/Desktop/llm%20project/LLM_Hallucination_Evaluation/results/evaluation_reports/academic_research_report.md) without touching any frozen data or code:

1. **Domain Comparison Correction (Section 9.2):** Corrected *"across six of seven domains"* to *"Qwen2.5-0.5B achieved a higher matched mean composite correctness score in all seven evaluated domains"* (noting 88 Qwen wins, 10 FLAN-T5 wins, 1 tie overall across 99 matched questions).
2. **Macro Rate vs. Question Incidence (Abstract, Sections 5.5 & 9.1):** Separated `Macro Question-Level Hallucination Rate` (`0.4000` vs. `0.4000`, mean of 20 question rates) from `Question-Level Incidence` (`10/20 = 0.5000` vs. `8/20 = 0.4000` questions with $\ge 1$ hallucinated claim), preserving micro claim rates (`10/28 = 0.3571` vs. `9/22 = 0.4091`).
3. **Latency vs. Throughput & Memory (Abstract, Sections 1.4, 1.5, 5.7, 6.5, 9.1, 9.2):** Removed all unmeasured `"throughput"` and `"memory advantage"` claims; standardized latency phrasing to *"approximately 11.7× lower mean per-question generation latency"* (`0.3204 s` vs. `3.7563 s`), explicitly separated model initialization/load times (`1.3285 s` vs. `28.6044 s`), and stated that runtime memory comparison remains outside the experiment's scope.
4. **Statistical Qualification (Sections 5.9 & 9.2):** Replaced `"not attributable to random sampling variability alone"` with qualified cohort-bound phrasing noting that the benchmark is curated rather than a random population sample and does not establish universal superiority or unrestricted generalization (`N=99`, $\bar{D}=+0.361363$, $t(98)=11.368664$, $p=1.337324\times 10^{-19}$, 95% CI `[+0.298285, +0.424441]`, $d_z=1.142594$, $W=253.0$, $p_W=1.376797\times 10^{-14}$).
5. **Science & Technology Individual Verification (Section 5.2):** Verified all 15 paired records (`Q016–Q030`) in `combined_results.json` and `benchmark_100q_v1_research_analysis.json`: Qwen won **15 / 15** strictly (`0` FLAN-T5 wins, `0` ties; Qwen mean `0.807541`, FLAN-T5 mean `0.161277`, matched delta `+0.646264`; individual deltas range from `+0.098082` on `Q027` to `+0.977597` on `Q016`). Retained the `all 15` statement with explicit audit counts.
6. **Output-Token Measurement Verification (Sections 5.7 & 6.4):** Inspected `generation_results.json`, `evaluation_results.json`, and `src/generation/generator.py`:
   - Preserved `generation_results.json["metadata"]["output_tokens"]` uses **heterogeneous model-native tokenizers** (including special tokens; even `Q003` FLAN-T5 `empty_response` recorded `4`): Qwen (`n=100` valid) mean = `43.94` BPE tokens (median `24.5`, range `4–256`); FLAN-T5 (`n=99` valid, excl. `Q003`) mean = `8.3232` SentencePiece tokens (median `4`, range `3–257`; `n=100` all = `8.28`). Ratio `43.94 / 8.3232 = 5.28×` across incompatible tokenizers, **not** `10×` and **not** `~60–180` vs. `~3–15`.
   - Preserved `evaluation_results.json["evaluation_metadata"]["lexical_counts"]["generated_tokens"]` applies a uniform regex word-tokenization method (`tokenize_text(..., remove_articles=True)` from `src/evaluation/lexical_metrics.py`): Qwen (`n=100` valid) mean = `25.48` lexical word-tokens; FLAN-T5 (`n=99` valid, excl. `Q003`) mean = `3.3333` (`n=100` all = `3.30`); ratio `25.48 / 3.3333 = 7.64×` (lexical word-tokens, not subword tokens).
   - **Resolution:** Removed `~60–180 tokens`, `~3–15 tokens`, and `10× fewer tokens` completely; documented exact preserved measurements and noted lack of a shared subword tokenizer across models.
7. **Appendix B Implementation Audit (`src/evaluation/correctness.py`):** Verified `ReferenceCorrectnessEvaluator.assess` (lines 252–458). Confirmed Appendix B previously included unused parameters (`generated_text`, `reference_text`) and omitted empty-input `None` handling (`Q003`), `semantic_similarity=None` fallback re-normalization, Step 5a `Mathematics` AST normalization (`_ast_to_poly` -> `0.92` floor / `0.40` cap), Step 5b short-answer target-slot promotion (`0.90`), extra-number `0.65` cap, and categorical labeling. Renamed Appendix B to **Simplified Composite Correctness Scoring Representation**, removed unused parameters from the simplified snippet, and documented all omitted software stages.
8. **Full-Document Consistency Check:** Audited all occurrences of `"six of seven"`, `"all 15"`, `"throughput"`, `"memory advantage"`, `"macro hallucination"`, `"10/20"`, `"8/20"`, `"random sampling variability"`, `"10× fewer tokens"`, `"complete composite correctness evaluation algorithm"`, and `"60--180"` across the entire report.
9. **Files Modified / Created:** Modified `results/evaluation_reports/academic_research_report.md`, `results/evaluation_reports/phase14_correction_log.md`, `results/evaluation_reports/phase14_final_verification_report.md` (and `fig5` / `fig6` in Phase 14-D only; zero figure modifications in Phase 14-E). No source files, datasets, or benchmark JSONs were modified.

---

## 8. Phase 14-F Final Cleanup and Acceptance Verification

Phase 14-F performed the final documentation-only cleanup across `academic_research_report.md`, `phase14_final_verification_report.md`, and `phase14_correction_log.md` without modifying any code, benchmark JSONs, datasets, or figures:

1. **Latency Terminology (Abstract, Sections 1.5, 5.7, 6.5, 9.1, 9.2, Appendix D):** Eliminated ambiguous `"11.7× lower"` / `"11.7× faster"` phrasing across the academic report; standardized to *"approximately 91.5% lower mean per-question generation latency than Qwen2.5-0.5B"* (`0.3204 s` vs. `3.7563 s`) and *"Qwen2.5-0.5B's mean per-question generation latency was approximately 11.72× that of FLAN-T5"* (`3.7563 / 0.3204 = 11.7238`), keeping initialization/load times (`28.6044 s` vs. `1.3285 s`) separate.
2. **Causal Qualifications (Sections 5.2, 5.7, 6.4, 9.2):** Replaced deterministic/causal attributions (span-corruption benefits, parameter-count/verbosity latency causality, short-fragment "zero contradictions" causality, and concise-answer hallucination minimization) with explicit non-causal hypotheses (`"is consistent with the hypothesis that"`, `"one possible explanation is"`, `"may be associated with"`, `"the present experiment does not isolate"`), explicitly noting that architecture, pretraining, model size, tokenization, and training procedures were not independently controlled.
3. **Table 4 Claim-Count vs. Proportion Labels (Section 5.5):** Separated absolute claim-count rows (`Total: 28 vs 22 (+6 claims)`, `Supported: 18 vs 13 (+5 claims)`, `Contradicted: 1 vs 0 (+1 claim)`, `Unsupported: 9 vs 9 (0 claims)`) from explicit proportion rows (`64.29% vs 59.09% (+5.20 pp)`, `3.57% vs 0.00% (+3.57 pp)`, `32.14% vs 40.91% (-8.77 pp)`), eliminating mixed count/percentage labeling under `Absolute Difference`.
4. **Seven-Category Strict Win Counts (Section 5.2 Table 2 & Section 5.8):** Recomputed all strict pairwise outcomes directly from the `99` matched records in `combined_results.json` (excluding `Q003`):
   - **Corrected Table 2 Errors:** Prior Table 2 misallocated strict wins/ties across 4 categories (`General Knowledge` `12/2/0` -> **`11/2/1`**; `Context-based QA` `16/3/1` -> **`17/3/0`**; `History` `9/1/0` -> **`6/4/0`**; `Adversarial & Hallucination` `12/3/0` -> **`15/0/0`**). `Science & Technology` (`15/0/0`), `Mathematics` (`15/0/0`), and `Logical Reasoning` (`9/1/0`) matched raw records.
   - **Verified Category Totals:** `15 + 15 + 11 + 9 + 17 + 6 + 15 = 88` Qwen wins; `0 + 0 + 2 + 1 + 3 + 4 + 0 = 10` FLAN-T5 wins (`Q004, Q008, Q048, Q049, Q053, Q054, Q056, Q079, Q081, Q085`); `1` tie (`Q012` in General Knowledge); total = `99` matched pairs. Also corrected `Q012` tie score in Section 5.8 from `0.7500` to actual **`0.9000`**.
5. **Verification Report Title Update (Phase 14-F):** Retitled this verification report from Phase 14-D to `# Phase 14-F — Final Academic Report Verification`, preserving all Phase 14-D and Phase 14-E audit history.
6. **Figure 1 Effect-Size Label & SEM Error-Bar Verification (Resolved):** Regenerated `fig1_overall_correctness.png` at 300 DPI (`2400 × 1650` px) replacing `"Cohen's d_z = 1.14 (Very Large)"` with `"Cohen's d_z = 1.14 (Large)"`. Also audited `generate_figures.py` lines 52–53 against `combined_results.json`: confirmed error bars represent Standard Error of the Mean ($\text{SEM} = s / \sqrt{n}$) and corrected matched Qwen SEM from `0.2638 / sqrt(99) = 0.026513` to authoritative `0.261861 / sqrt(99) = 0.026318` (`~0.02632`), alongside exact full-precision sample SDs (`0.262907 / sqrt(100) = 0.026291`, `0.301019 / sqrt(99) = 0.030254`). Visually inspected the regenerated PNG and verified SHA-256 hashes of `fig2`–`fig7` remained bit-identical.

---

## 9. Remaining Limitations

1. **Unpinned Upstream Model Revisions & Transitive Lockfile:** `run_config.json` does not pin 40-character Hugging Face Hub commit SHAs, and no compiled transitive dependency lockfile (`requirements.lock`) exists.
2. **Untested Wilcoxon Symmetry Assumption:** Symmetry of paired score differences ($N=99$) was not independently verified.
3. **Lack of Runtime Memory, Throughput, & Shared-Subword Token Measurements:** Preserved artifacts record per-question generation latency and model load time, plus heterogeneous native token counts (`output_tokens`) and regex lexical word counts (`generated_tokens`), but lack runtime RAM/VRAM metrics, throughput metrics, and shared subword token counts.
4. **Git-Ignored Deliverable Directory:** `results/evaluation_reports/*` (excluding `.gitkeep`) is git-ignored; submission packaging requires copying `results/evaluation_reports/` explicitly or tracking it separately upon human approval.

---

**Verification Outcome:** `PASS WITH LIMITATIONS — READY FOR FINAL HUMAN APPROVAL`
