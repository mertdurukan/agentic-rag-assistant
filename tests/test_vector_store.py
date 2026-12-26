"""In-memory vector backend: survives a restart, best match first."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.config import Settings
from src.retrieval import vector_store


def test_memory_backend_reloads_index_and_ranks_best_first(tmp_path, monkeypatch):
    monkeypatch.setattr(
        vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16)
    )
    settings = Settings(
        vector_backend="memory", vector_index_path=str(tmp_path / "index.json")
    )
    docs = [
        Document(page_content=text, metadata={"chunk_id": text})
        for text in ("alpha", "beta", "gamma")
    ]
    vector_store.VectorStore(settings).add(docs)

    hits = vector_store.VectorStore(settings).search("beta", k=2)

    assert [d.page_content for d, _ in hits][0] == "beta"
    assert len(hits) == 2
