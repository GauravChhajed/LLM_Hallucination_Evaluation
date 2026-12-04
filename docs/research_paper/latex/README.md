# LaTeX Source — Academic Research Report (`benchmark_100q_v1`)

This directory contains the modular LaTeX source for the Academic Research Report:

> **LLM Hallucination Detection and Evaluation: A Comparative Evaluation Framework for Large Language Models**

## Project Structure

```text
latex/
├── main.tex                  # Top-level LaTeX entry point (A4, natbib, booktabs, listings)
├── references.bib            # BibTeX bibliography database (14 cited references)
├── README.md                 # Compilation instructions
├── figures/                  # 7 publication figures (300 DPI PNG)
│   ├── fig1_overall_correctness.png
│   ├── fig2_category_correctness.png
│   ├── fig3_difficulty_correctness.png
│   ├── fig4_semantic_similarity_vs_correctness.png
│   ├── fig5_faithfulness_and_hallucination.png
│   ├── fig6_generation_latency.png
│   └── fig7_adversarial_performance.png
└── sections/                 # Modular section source files
    ├── abstract.tex
    ├── introduction.tex
    ├── background.tex
    ├── methodology.tex
    ├── experimental_setup.tex
    ├── results.tex
    ├── discussion.tex
    ├── reproducibility.tex
    ├── limitations.tex
    ├── conclusion.tex
    └── appendices.tex
```

## Compilation Instructions

Requires a standard TeX distribution (TeX Live, MiKTeX, or TinyTeX) with `pdflatex` and `bibtex`, and packages: `geometry`, `microtype`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `tabularx`, `array`, `float`, `xcolor`, `enumitem`, `listings`, `fancyhdr`, `natbib`, `caption`, and `hyperref`.

### Using `pdflatex` + `bibtex` (Standard 4-pass build)

From `docs/research_paper/latex/`:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### Using `latexmk`

```bash
latexmk -pdf -interaction=nonstopmode main.tex
```

### Overleaf

Zip or upload the `docs/research_paper/latex/` directory and set the compiler to **`pdfLaTeX`** with main document **`main.tex`**.

## Expected Output

- **Output PDF:** `main.pdf` (published at `../Academic_Research_Report.pdf`)
- **Pagination:** Formatted cleanly for A4 portrait (`32` pages) with embedded 300 DPI figures, aligned `booktabs`/`tabularx` tables, BibTeX author-year citations, mathematical equations, and code listings.
