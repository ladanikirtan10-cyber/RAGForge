# The API for Vercel, see docs/VERCEL.md. Unlike backend.Dockerfile it keeps nothing on its disk
# and carries the models, because Vercel starts and stops servers as needed.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt constraints.txt ./
RUN pip install -c constraints.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch \
    && pip install -c constraints.txt -r requirements.txt

COPY rag_engine rag_engine
ENV HF_HOME=/models
RUN python -c "from rag_engine.embeddings import DEFAULT_MODEL, EmbeddingEngine; from rag_engine.reranking import DEFAULT_RERANKER, CrossEncoderScorer; EmbeddingEngine(DEFAULT_MODEL).embed_query('a'); CrossEncoderScorer(DEFAULT_RERANKER).score('a', ['b'])"

COPY evaluation evaluation
COPY backend backend
RUN python -m compileall -q rag_engine evaluation backend \
    && useradd --create-home --uid 10001 app
USER app

# Vercel limits requests to 4.5 MB and five minutes, and the free plan servers to 2 GB of memory.
ENV HF_HUB_OFFLINE=1 \
    RAGFORGE_STATELESS=true \
    RAGFORGE_STORAGE_DIR=/tmp/storage \
    RAGFORGE_MAX_FILE_MB=4 \
    RAGFORGE_MAX_EXPANDED_MB=100 \
    RAGFORGE_MAX_CHARACTERS=1000000 \
    RAGFORGE_LLM_PROVIDER=openai \
    RAGFORGE_LLM_BASE_URL=https://ai-gateway.vercel.sh/v1 \
    RAGFORGE_LLM_VERCEL_IDENTITY=true \
    RAGFORGE_LLM_MODEL=alibaba/qwen3-next-80b-a3b-instruct

# Neon provides DATABASE_URL_UNPOOLED; its pooled address does not accept our session settings.
# Vercel overwrites the forwarded address, so a client cannot choose its own.
CMD ["sh", "-c", "export RAGFORGE_DATABASE_URL=\"${RAGFORGE_DATABASE_URL:-$DATABASE_URL_UNPOOLED}\"; python -m backend.app.database.migrate && exec uvicorn backend.app.main:create_app --factory --host 0.0.0.0 --port \"${PORT:-80}\" --no-access-log --proxy-headers --forwarded-allow-ips='*'"]
