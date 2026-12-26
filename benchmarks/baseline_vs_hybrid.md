# Baseline vs Hybrid+Re-rank — RAGAS

Golden set: 60 questions · LLM: openai

| Setup | n | answer_relevancy | context_recall | faithfulness | llm_context_precision_with_reference |
|---|---|---|---|---|---|
| Baseline (vector-only) | 60 | 0.7208 | 0.8125 | 0.6969 | 0.6235 |
| Hybrid + re-rank (this) | 60 | 0.7904 | 0.9056 | 0.7794 | 0.7631 |

## Latency (end-to-end, mean)

- Baseline: **4.98 s/question**
- Hybrid + re-rank: **5.80 s/question**

## Paired difference

| Metric | pairs | Hybrid - baseline | 95% CI |
|---|---|---|---|
| answer_relevancy | 60 | +0.0696 | -0.0141 to +0.1554 |
| context_recall | 60 | +0.0931 | +0.0139 to +0.1750 |
| faithfulness | 60 | +0.0825 | -0.0025 to +0.1703 |
| llm_context_precision_with_reference | 60 | +0.1396 | +0.0663 to +0.2116 |

> Auto-generated: `python -m src.eval.ragas_eval`