"""Ingestion entrypoint: arXiv → chunk → pgvector + BM25 corpus.

Usage:      CHUNKS_PATH=data/arxiv_chunks.jsonl python -m scripts.ingest
Keep CHUNKS_PATH set for the app too: BM25 reads the same chunks as the vector store.
Idempotent: upserts on chunk_id; re-running does not create duplicates.
"""
from __future__ import annotations

import logging
from pathlib import Path

from src.config import BENCHMARK_CHUNKS_PATH, get_settings
from src.ingestion.arxiv_loader import fetch_papers, save_papers
from src.ingestion.chunker import chunk_papers
from src.ingestion.persist import save_chunks
from src.retrieval.vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PAPERS_PATH = "data/papers.jsonl"


def main() -> None:
    settings = get_settings()
    if Path(settings.chunks_path).resolve() == Path(BENCHMARK_CHUNKS_PATH).resolve():
        raise SystemExit(
            f"{BENCHMARK_CHUNKS_PATH} is the benchmark corpus and is not overwritten. "
            "Set CHUNKS_PATH, for example CHUNKS_PATH=data/arxiv_chunks.jsonl."
        )

    logger.info("1/4 Fetching papers from arXiv...")
    papers = fetch_papers(settings)
    save_papers(papers, PAPERS_PATH)

    logger.info("2/4 Chunking...")
    chunks = chunk_papers(papers, settings)
    save_chunks(chunks, settings.chunks_path)
    logger.info("Total %d chunks.", len(chunks))

    logger.info("3/4 Writing to pgvector (embedding)...")
    store = VectorStore(settings)
    store.add(chunks)

    logger.info("4/4 Done. BM25 corpus: %s", settings.chunks_path)


if __name__ == "__main__":
    main()
