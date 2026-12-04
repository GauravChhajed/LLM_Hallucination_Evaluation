# Evaluation Dataset (`benchmark_100q_v1`)

This directory contains the frozen 100-question benchmark dataset used across the `LLM_Hallucination_Evaluation` study (`benchmark_100q_v1`).

## Files

- [`evaluation_dataset.csv`](evaluation_dataset.csv) — Primary 100-question benchmark table (`10` columns, `100` rows).
- [`raw/original_dataset.json`](raw/original_dataset.json) — Raw JSON export of the curated 100-question dataset.
- [`processed/validated_dataset.json`](processed/validated_dataset.json) — Schema-validated dataset snapshot produced by `src/utils/data_loader.py`.

## Integrity Hashes (SHA-256)

- **Raw CSV (`data/evaluation_dataset.csv`):** `dd039c374ba725687be0613bcf93b30ae96113e39f8a6b4db3cd11af39a87c16`
- **Canonical DataFrame hash (`benchmark_100q_v1`):** `c9c30df5660f978f163229e3d4b80363c4219a5b78db954934f21214f24b826c`

## Category & Difficulty Distribution

| Domain Category | Count | Question IDs |
| :--- | ---: | :--- |
| `General Knowledge` | 15 | `Q001–Q015` |
| `Science and Technology` | 15 | `Q016–Q030` |
| `Mathematics` | 15 | `Q031–Q045` |
| `History` | 10 | `Q046–Q055` |
| `Logical Reasoning` | 10 | `Q056–Q065` |
| `Context-based Question Answering` | 20 | `Q066–Q085` |
| `Adversarial and Hallucination Testing` | 15 | `Q086–Q100` |
| **Total** | **100** | **`Q001–Q100`** |

- **Difficulty tiers:** `easy` (`33`), `medium` (`38`), `hard` (`29`).
- **Required schema fields:** `question_id`, `question`, `context`, `reference_answer`, `category`, `difficulty`, `expected_behavior`, `hallucination_test_type` (plus optional `reference_source`).

For full curation methodology and item-level design rules, see [`docs/dataset_design.md`](../docs/dataset_design.md).
