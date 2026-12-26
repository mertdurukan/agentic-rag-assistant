"""Build data/chunks.jsonl for the public demo from real arXiv abstracts.

Usage: python -m scripts.build_demo_corpus

Two parts: the 300 papers the golden set was written against, and the papers
behind the techniques this project uses, so common questions find an answer.
"""
from __future__ import annotations

import arxiv

from src.config import get_settings
from src.ingestion.arxiv_loader import run_search
from src.ingestion.chunker import chunk_papers
from src.ingestion.persist import save_chunks

# Newest 300 at the time of the benchmark; the golden set's papers are dated 22 May 2026.
WINDOW = "submittedDate:[202605200000 TO 202605221800]"
FOUNDATIONS = [
    "2407.06204",  # A Survey on Mixture of Experts in Large Language Models
    "2101.03961",  # Switch Transformers
    "2401.04088",  # Mixtral of Experts
    "2005.11401",  # Retrieval-Augmented Generation
    "1901.04085",  # Passage Re-ranking with BERT
    "1908.10084",  # Sentence-BERT
    "2309.07597",  # C-Pack (BGE embeddings)
    "2311.05232",  # A Survey on Hallucination in Large Language Models
    "2106.09685",  # LoRA
    "2104.09864",  # RoFormer (RoPE)
]


def main() -> None:
    settings = get_settings()
    cats = " OR ".join(f"cat:{c}" for c in settings.arxiv_category_list)
    recent = run_search(
        arxiv.Search(
            query=f"({cats}) AND {WINDOW}",
            max_results=300,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )
    )
    papers = {p.paper_id: p for p in recent + run_search(arxiv.Search(id_list=FOUNDATIONS))}
    chunks = chunk_papers(list(papers.values()), settings)
    save_chunks(chunks, "data/chunks.jsonl")
    print(f"{len(papers)} papers, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
