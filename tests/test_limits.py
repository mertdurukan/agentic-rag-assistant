"""Public endpoint limits and the benchmark corpus guard."""
from __future__ import annotations

import sys
import types

import pytest

from src import ratelimit
from src.config import BENCHMARK_CHUNKS_PATH, Settings


def test_limiter_refuses_over_the_limit_and_recovers(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now[0])
    limiter = ratelimit.RateLimiter(per_minute=2)
    assert [limiter.allow() for _ in range(3)] == [True, True, False]
    now[0] = 60.0
    assert limiter.allow()


def test_ingest_never_overwrites_the_benchmark_corpus(monkeypatch):
    # CI installs neither arxiv nor the database driver.
    loader = types.ModuleType("src.ingestion.arxiv_loader")
    loader.fetch_papers = loader.save_papers = lambda *_: pytest.fail("ingest started")
    loader.Paper = object
    monkeypatch.setitem(sys.modules, "src.ingestion.arxiv_loader", loader)
    monkeypatch.delitem(sys.modules, "src.ingestion.chunker", raising=False)
    monkeypatch.delitem(sys.modules, "scripts.ingest", raising=False)
    from scripts import ingest

    monkeypatch.setattr(
        ingest, "get_settings", lambda: Settings(chunks_path=BENCHMARK_CHUNKS_PATH)
    )
    with pytest.raises(SystemExit, match="benchmark corpus"):
        ingest.main()
