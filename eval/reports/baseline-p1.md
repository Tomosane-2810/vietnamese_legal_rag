# Evaluation Report: `baseline-p1`

- **Generator:** `ollama/qwen2.5:7b` | **Judge:** `gemini/gemini-3.5-flash-lite` | **Top-k:** `5`

| Metric | Value |
|---|---|
| Samples (answerable / unanswerable) | 54 / 6 |
| recall@1 | 0.6111 |
| recall@3 | 0.9167 |
| recall@5 | 0.9630 |
| mrr@5 | 0.7923 |
| ndcg@5 | 0.8340 |
| faithfulness | 0.9577 |
| answer_relevancy | 0.9698 |
| context_precision | 0.8731 |
| citation_in_context_rate | 0.9259 |
| unanswerable_refusal_rate | 1.0000 |
| retrieval_p50 / p95 (ms) | 159.0 / 592.9 |
| e2e_p50 / p95 (ms) | 12151.8 / 30761.8 |

## Breakdown by Category

| Category | N | Recall@5 | MRR@5 | Faithfulness |
|---|---|---|---|---|
| multi_clause | 8 | 0.8750 | 0.7917 | 1.0000 |
| factoid | 31 | 1.0000 | 0.7887 | 0.9355 |
| paraphrase | 15 | 0.9333 | 0.8000 | 0.9857 |
| unanswerable | 6 | N/A | N/A | N/A |
