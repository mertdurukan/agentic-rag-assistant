"""Embed the corpus (CHUNKS_PATH, default data/chunks.jsonl) into the configured vector store.

Usage: python -m scripts.index_chunks
The Dockerfile runs this at build time, so the demo starts with a ready index.
"""
from __future__ import annotations

from src.config import get_settings
from src.ingestion.persist import load_chunks
from src.retrieval.vector_store import VectorStore

if __name__ == "__main__":
    VectorStore().add(load_chunks(get_settings().chunks_path))
