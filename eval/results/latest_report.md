# Multimodal Agentic RAG — Evaluation Report

Generated: `2026-12-25T13:01:30.783486+00:00`

## Aggregate Comparison (Side-by-Side)

| Metric | Naive Text-Only RAG | Multimodal Hybrid + CRAG | Delta |
| --- | ---: | ---: | ---: |
| **Recall@6 (Source + Modality)** | 67.5% | 100.0% | +32.5 pp |
| **Required Fact / Keyword Hit** | 50.0% | 100.0% | +50.0 pp |
| **Faithfulness (LLM Judge)** | 100.0% | 100.0% | +0.0 pp |
| **Answer Relevance (LLM Judge)** | 54.2% | 100.0% | +45.8 pp |
| **Avg Latency** | 3103.0 ms | 9377.2 ms | — |
| **CRAG Query Rewrites** | 0 | 0 | — |

## Per-Question Breakdown

| ID | Category | Naive Recall | Agentic Recall | Naive KW | Agentic KW | Naive Faith | Agentic Faith |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `text_1` | text_lookup | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `text_2` | text_lookup | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `bm25_1` | exact_keyword_bm25 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `bm25_2` | exact_keyword_bm25 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `table_1` | table_reading | 60.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| `table_2` | table_reading | 60.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| `chart_1` | chart_reading | 60.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| `chart_2` | chart_reading | 60.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| `diagram_1` | diagram_reasoning | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| `diagram_2` | diagram_reasoning | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% |
| `cross_modal_1` | cross_modal | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `policy_1` | crag_rewrite | 70.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Key Highlights

- **Table / Chart / Diagram QA (6 questions):** Naive text-only RAG scored **0.0%** required keyword hit on all 6 visual/table questions; **Multimodal Hybrid + CRAG** scored **100.0%** (+100.0 pp).
- **Overall Retrieval & Accuracy:** Recall@6 improved **67.5% → 100.0%** (+32.5 pp), keyword hit **50.0% → 100.0%** (+50.0 pp), and LLM-judged answer relevance **54.2% → 100.0%** (+45.8 pp) while maintaining **100.0%** faithfulness.
- **Provider Failover Resilience:** Groq returned HTTP `429` repeatedly mid-eval; automatic Groq → Gemini failover completed all **24/24** eval runs with **0 errors**.
- **Scope Note:** Measured on the 12-question golden benchmark (`eval/golden_dataset.json`) against the 3-file sample corpus (`q4_cloud_report.pdf`, `lensrag_architecture.png`, `retrieval_notes.md`). Reproduce via `python scripts/create_sample_docs.py && python eval/run_eval.py`.
