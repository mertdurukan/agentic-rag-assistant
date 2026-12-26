# Retrieval: source paper in the top 5 chunks

| Questions | n | Metric | Vector-only | Hybrid + re-rank | Difference (95% CI) |
|---|---|---|---|---|---|
| all | 60 | hit@5 | 0.950 | 0.983 | +0.033 (-0.033 to +0.100) |
| all | 60 | MRR@5 | 0.911 | 0.963 | +0.051 (-0.018 to +0.129) |
| named | 30 | hit@5 | 0.967 | 1.000 | +0.033 (+0.000 to +0.100) |
| named | 30 | MRR@5 | 0.950 | 1.000 | +0.050 (+0.000 to +0.133) |
| described | 30 | hit@5 | 0.933 | 0.967 | +0.033 (-0.067 to +0.133) |
| described | 30 | MRR@5 | 0.872 | 0.925 | +0.053 (-0.069 to +0.186) |

> Auto-generated: `python -m src.eval.retrieval_eval`
