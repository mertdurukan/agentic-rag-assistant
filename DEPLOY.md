# Deploy to Hugging Face Spaces

This guide covers step-by-step instructions to deploy `agentic-rag-assistant` to
**Hugging Face Spaces (Docker SDK)**. Target public URL:
`https://huggingface.co/spaces/mertdurukan/agentic-rag-assistant`

## No database needed

The image carries its own corpus and vector index (`VECTOR_BACKEND=memory`), so the
demo has no database that can expire. The corpus is `data/chunks.jsonl`: 310 arXiv
papers, built by `python -m scripts.build_demo_corpus`. The Dockerfile embeds it at
build time and downloads the models.

For a large or changing corpus use pgvector instead: set `VECTOR_BACKEND=pgvector` and
`DATABASE_URL`, then run `make ingest`.

---

## 1) Choose an LLM provider (Ollama does not run on HF Spaces)

- **OpenAI**: `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL=gpt-4o-mini`
- **Anthropic**: `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`

## 2) Create the Space

New Space → SDK **Docker**, template **Blank**, hardware **CPU basic**, visibility
**Public**. The README frontmatter already sets `app_port: 8000`.

Settings → Variables and secrets:

- Secret: `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`
- Secret, optional: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`
- Variable: `LLM_PROVIDER`, and the model name

## 3) Push

```bash
git remote add hf https://huggingface.co/spaces/mertdurukan/agentic-rag-assistant
git push hf main
```

## 4) Verify

```bash
curl https://mertdurukan-agentic-rag-assistant.hf.space/health
curl -X POST -H 'content-type: application/json' \
  -d '{"question":"How does LoRA reduce the number of trainable parameters?"}' \
  https://mertdurukan-agentic-rag-assistant.hf.space/ask
```

`/health` only shows that the server is up. `/ask` runs the whole pipeline, so check both.

## Troubleshooting

- **503 from `/ask`**: the cause is in the Space's logs, usually a missing or exhausted LLM key.
- **Space asleep**: free Spaces sleep after 48 hours without visitors; the next visit wakes it.
