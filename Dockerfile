# Deploy hedefi: Hugging Face Spaces (Docker SDK) veya Railway.
# Demo veritabanı istemez: indeks ve modeller build sırasında imaja konur.
# pgvector için VECTOR_BACKEND=pgvector ve DATABASE_URL ver.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    VECTOR_BACKEND=memory

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .
RUN python -m scripts.index_chunks && \
    python -c "from src.retrieval.reranker import rerank; from langchain_core.documents import Document; rerank('q', [Document(page_content='d')], 1)" && \
    chmod -R a+rwX /app/.cache

EXPOSE 8000
# HF Spaces 7860 bekler; Railway $PORT enjekte eder. Varsayılan 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
