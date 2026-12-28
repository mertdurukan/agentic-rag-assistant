---
title: Agentic RAG Assistant
emoji: "🔎"
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

<!--
HF Spaces (Docker SDK) reads this frontmatter. `app_port: 8000` aligns with the
Dockerfile default and does not break Railway's $PORT injection. Without
frontmatter, HF Spaces defaults to port 7860 and the "Live Demo" link breaks.
-->

# Agentic RAG Assistant for arXiv AI Research

> Production-grade RAG over arXiv AI/ML papers — LangGraph orchestration, hybrid
> retrieval (BM25 + vector) with cross-encoder re-ranking, RAGAS evaluation,
> Langfuse observability, model-agnostic LLM backend.

[Live Demo](https://huggingface.co/spaces/mertdurukan/agentic-rag-assistant) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Design decisions](DECISIONS.md) · [Deploy guide](DEPLOY.md)

![CI](https://github.com/mertdurukan/agentic-rag-assistant/actions/workflows/ci.yml/badge.svg)

> **Note:** The HF Space sleeps after inactivity to save compute. The first request takes ~30 seconds to wake the container; subsequent requests are immediate.

## What this is

An agentic RAG assistant that answers AI/ML questions with **grounded, cited
answers** over arXiv research papers. A user asks a question; the system retrieves
relevant papers with hybrid search and re-ranking, performs multi-step reasoning
through LangGraph, self-checks the response, and returns a grounded answer with
inline citations.

![Gradio UI — Q&A with citations and faithful badge](docs/screenshot_gradio.png)

<sub>Screenshot from the live system: a real question flows through hybrid retrieval
→ re-rank → grounded answer → `[2605.23872]` citation + ✅ faithful badge + source
links. To reproduce: `make ingest && make serve && python -m scripts.screenshot_ui`
(with uvicorn running on port 8000).</sub>

## Design choices  ([full rationale: DECISIONS.md](DECISIONS.md))
- **Hybrid search (BM25 + vector):** pure vector retrieval misses exact-term and abbreviation matches; combining lexical and semantic, then re-ranking, raises both recall and precision.
- **Cross-encoder re-ranking:** initial retrieval is broad and noisy; a cross-encoder scores query–document pairs jointly for tighter relevance.
- **RRF fusion:** rank-based instead of score-based, so heterogeneous scoring scales (BM25 vs. cosine similarity) combine cleanly.
- **LangGraph:** conditional routing and a self-check loop — not a linear chain.
- **RAGAS:** measured faithfulness, precision, and recall instead of vibes.
- **Model-agnostic backend:** Ollama / OpenAI / Anthropic swappable via config.

## Architecture
```mermaid
flowchart TD
    Q[User question] --> A[analyze_query<br/>decompose into sub-questions if needed]
    A --> R[retrieve]
    subgraph Retrieval
      R --> BM25[BM25 keyword]
      R --> VEC[pgvector dense]
      BM25 --> RRF[RRF fusion]
      VEC --> RRF
      RRF --> RR[cross-encoder re-rank]
    end
    RR --> G[generate<br/>grounding + citation + guardrail]
    G --> SC{self_check<br/>faithful?}
    SC -- no & retries left --> G
    SC -- yes / retries exhausted --> OUT[Grounded answer with citations]
    G -.trace.-> LF[(Langfuse)]
    R -.trace.-> LF
```

## Evaluation
60 questions over 60 randomly sampled papers, each answered with vector search only
(baseline) and with vector + BM25 + re-ranking (hybrid). Scores are RAGAS means; the
interval is a paired bootstrap over questions.

| Metric | Baseline | Hybrid + re-rank | Difference (95% CI) |
|---|---|---|---|
| context_precision | 0.624 | **0.763** | +0.140 (+0.066 to +0.212) |
| context_recall | 0.813 | **0.906** | +0.093 (+0.014 to +0.175) |
| faithfulness | 0.697 | 0.779 | +0.083 (-0.003 to +0.170) |
| answer_relevancy | 0.721 | 0.790 | +0.070 (-0.014 to +0.155) |
| latency per question | 4.98 s | 5.80 s | +0.82 s |

Hybrid retrieval improves the context the model sees: precision and recall both rise, and
their intervals exclude zero. For faithfulness and answer relevancy the intervals include
zero, so a gain there is not shown.

A second check needs no LLM: the source paper is in the top 5 chunks for 95.0% of questions
with vector search and 98.3% with hybrid (+3.3 points, -3.3 to +10.0), so that difference is
not conclusive.

**Limits:** the questions are synthetic, written from titles and abstracts. `gpt-4o-mini` both
writes and judges the answers. This is one run on one corpus (310 papers, 974 chunks).

Reports: [RAGAS](benchmarks/baseline_vs_hybrid.md) · [retrieval](benchmarks/retrieval.md) ·
per-question scores in [`benchmarks/`](benchmarks). Reproduce with
`python -m src.eval.ragas_eval --mode both` and `python -m src.eval.retrieval_eval`.

## Stack
Python 3.11 · LangGraph · LangChain · pgvector (Postgres) · sentence-transformers
(embedding + cross-encoder) · rank-bm25 · RAGAS · Langfuse · FastAPI · Gradio ·
Ollama / OpenAI / Anthropic (swappable)

## Run locally

> **Prerequisites:** Python 3.11+, Docker Desktop (for Postgres + pgvector), Ollama
> (for local LLM — optional; a hosted provider works too).

```bash
# 0) Environment
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env          # edit values (real keys go in .env, NOT the repo)

# 1) Vector DB (Postgres + pgvector)
make db                       # docker compose up -d
# Verify: docker compose ps    →  rag_pgvector should be "healthy"
# Verify: docker exec rag_pgvector psql -U rag -d ragdb -c "SELECT extname FROM pg_extension WHERE extname='vector';"

# 2) (Local LLM only) Ollama
ollama serve                  # in a separate terminal
ollama pull llama3.1

# 3) Index the benchmark corpus that ships with the repo
make ingest                   # python -m scripts.index_chunks
# Expected output: "Vectors written: N/N"

# 4) Smoke query — single-line sanity test (a refusal is correct if the ingested papers do not cover the question)
python -c "from src.assistant import Assistant; a = Assistant(); r = a.ask('How does LoRA reduce the number of trainable parameters?'); print(r.answer); print('SOURCES:', r.sources)"

# 5) Evaluate (produces real RAGAS numbers, writes benchmarks/baseline_vs_hybrid.md)
make eval                     # python -m src.eval.ragas_eval --mode both

# 6) (Optional) your own corpus: set CHUNKS_PATH=data/arxiv_chunks.jsonl and ARXIV_MAX_RESULTS in .env,
#    start from an empty database, then:
python -m scripts.ingest      # latest arXiv papers; never overwrites the benchmark corpus

# 7) API + UI
make serve                    # http://localhost:8000  (UI: /, API docs: /docs)
```

### Troubleshooting

- **`pg_isready` not healthy:** check `docker compose logs db`. Port 5432 may be
  held by another local Postgres instance.
- **`vector` extension not found:** create it manually with
  `docker exec -it rag_pgvector psql -U rag -d ragdb -c "CREATE EXTENSION IF NOT EXISTS vector;"`.
- **Ollama 404 / connection refused:** verify `OLLAMA_BASE_URL`; check
  `ollama list` to confirm the model is pulled.
- **RAGAS warns about NaN rows:** a failed judge call does not stop the run
  (`raise_exceptions=False`). The row is left out of the mean and the log says how
  many rows were valid.
- **Slow HuggingFace model downloads:** the first run pulls bge-small (~130 MB)
  and the cross-encoder (~80 MB). Use `HF_HOME` to redirect the cache.

## Production considerations
- **Secrets:** API keys never live in the repo; `.env` is git-ignored, `.env.example` documents the schema.
- **Error handling:** JSON parse fallback (for noisy local-model outputs); Langfuse is optional and degrades gracefully if unreachable.
- **Guardrails:** when context is insufficient, the model returns "I don't have enough grounded context" instead of hallucinating.
- **Observability:** every LangGraph step, latency, token, and cost is traced in Langfuse.
- **Cost:** local-first development; hosted models used only in the demo.
- **Idempotent ingestion:** upserts on `chunk_id`; re-running ingestion does not create duplicates.

## Tests
```bash
make test     # pytest (pure-logic unit tests, no external services required)
make lint     # ruff
```

## Repo layout
```
src/ingestion       arXiv fetching + chunking + persistence
src/retrieval       vector_store (pgvector) · bm25 · hybrid (RRF) · reranker · pipeline
src/agent           LangGraph: graph · nodes · prompts
src/eval            RAGAS harness + golden set
src/observability   Langfuse tracing
src/llm             model-agnostic provider
app/main.py         FastAPI + Gradio
benchmarks/         baseline vs hybrid (auto-generated)
DECISIONS.md        rationale for each architectural decision
```

## License

MIT — see [LICENSE](LICENSE).
