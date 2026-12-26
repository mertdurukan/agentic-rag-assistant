"""Embed data/chunks.jsonl into the configured vector store.

Usage: python -m scripts.index_chunks
The Dockerfile runs this at build time, so the demo starts with a ready index.
"""
from __future__ import annotations

from src.assistant import DEFAULT_CHUNKS_PATH
from src.ingestion.persist import load_chunks
from src.retrieval.vector_store import VectorStore

if __name__ == "__main__":
    VectorStore().add(load_chunks(DEFAULT_CHUNKS_PATH))
