"""Retrieval benchmark: does the source paper reach the top 5 chunks?

Needs no LLM and no API key, so anyone can reproduce it:
    VECTOR_BACKEND=memory python -m src.eval.retrieval_eval

The raw question goes to the retriever, without the agent's query analysis.
Writes benchmarks/retrieval.md and benchmarks/retrieval_per_question.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

from src.eval.eval_dataset import EVAL_SET
from src.eval.stats import paired_diff_ci
from src.ingestion.persist import load_chunks
from src.retrieval.bm25 import BM25Index
from src.retrieval.pipeline import Retriever
from src.retrieval.vector_store import VectorStore

OUT = Path("benchmarks")


def reciprocal_rank(paper_id: str, retrieved: list[str]) -> float:
    """1/rank of the first chunk from the source paper, 0 if it is absent."""
    return 1 / (retrieved.index(paper_id) + 1) if paper_id in retrieved else 0.0


def main() -> None:
    # Needs langgraph, which CI does not install.
    from src.config import BENCHMARK_CHUNKS_PATH

    retriever = Retriever(VectorStore(), BM25Index(load_chunks(BENCHMARK_CHUNKS_PATH)))
    rows = []
    for item in EVAL_SET:
        row = {"paper_id": item.paper_id, "style": item.style}
        for mode in ("baseline", "hybrid"):
            ids = [d.metadata["paper_id"] for d in retriever.retrieve(item.question, mode)]
            row[f"{mode}_rr"] = reciprocal_rank(item.paper_id, ids)
            row[f"{mode}_hit"] = float(item.paper_id in ids)
        rows.append(row)

    OUT.mkdir(exist_ok=True)
    with (OUT / "retrieval_per_question.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Retrieval: source paper in the top 5 chunks",
        "",
        "| Questions | n | Metric | Vector-only | Hybrid + re-rank | Difference (95% CI) |",
        "|---|---|---|---|---|---|",
    ]
    for style in ("all", "named", "described"):
        part = [r for r in rows if style in ("all", r["style"])]
        for key, label in (("hit", "hit@5"), ("rr", "MRR@5")):
            base = [r[f"baseline_{key}"] for r in part]
            hyb = [r[f"hybrid_{key}"] for r in part]
            mean, low, high, n = paired_diff_ci(base, hyb)
            lines.append(
                f"| {style} | {n} | {label} | {sum(base) / n:.3f} | {sum(hyb) / n:.3f} "
                f"| {mean:+.3f} ({low:+.3f} to {high:+.3f}) |"
            )
    lines += ["", "> Auto-generated: `python -m src.eval.retrieval_eval`", ""]
    (OUT / "retrieval.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
