"""Vector search — pgvector (Postgres), or an in-memory index for the demo.

Why pgvector?
- Postgres is already present in most products; no separate vector DB
  infrastructure or operational burden.
- ACID, backups, and SQL filtering come built in. MVP→prod transitions are
  less surprising.
- An alternative like Qdrant may be better at very large scale; unnecessary
  complexity at this size.

Why a second backend? The public demo has a small fixed corpus. An index file
inside the image cannot expire the way a free hosted database did.

Embedding is managed by the LangChain store; we provide a thin wrapper so the
rest of the code stays decoupled from the library API.
"""
from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from src.config import Settings, get_settings
from src.llm.provider import get_embeddings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "arxiv_chunks"


class VectorStore:
    """Dense (semantic) search."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if self.settings.vector_backend == "memory":
            path = self.settings.vector_index_path
            self._store = (
                InMemoryVectorStore.load(path, get_embeddings())
                if Path(path).exists()
                else InMemoryVectorStore(get_embeddings())
            )
            return

        from langchain_postgres import PGVector

        self._store = PGVector(
            embeddings=get_embeddings(),
            collection_name=COLLECTION_NAME,
            connection=self.settings.database_url,
            use_jsonb=True,
        )

    def add(self, docs: list[Document]) -> None:
        """Embed and write chunks. Idempotent (upsert) via chunk_id."""
        ids = [d.metadata["chunk_id"] for d in docs]
        # Write in batches to limit memory on large corpora.
        batch = 256
        for i in range(0, len(docs), batch):
            self._store.add_documents(docs[i : i + batch], ids=ids[i : i + batch])
            logger.info("Vectors written: %d/%d", min(i + batch, len(docs)), len(docs))
        if self.settings.vector_backend == "memory":
            self._store.dump(self.settings.vector_index_path)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Return the top k similar chunks as (doc, similarity_score).

        Note: PGVector returns a distance (smaller=better), the in-memory store a
        similarity (larger=better). Both are sorted best first, and RRF relies on
        ranks, so only the order matters.
        """
        return self._store.similarity_search_with_score(query, k=k)
