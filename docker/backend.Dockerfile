# The API with the RAG engine. Build from the repository root.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements.txt constraints.txt ./
# PyTorch for the CPU is far smaller. For a GPU, pass the index that pytorch.org names for your CUDA version.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install -c constraints.txt --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple torch \
    && pip install -c constraints.txt -r requirements.txt

COPY rag_engine rag_engine
COPY evaluation evaluation
COPY backend backend

# Volumes mounted here take over these owners, so that the app may write to them.
RUN useradd --create-home --uid 10001 app \
    && install -d -o app -g app /data /data/storage /data/models
USER app
ENV RAGFORGE_STORAGE_DIR=/data/storage HF_HOME=/data/models

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]

# One process only: the vector index lives in its memory. The forwarded address is trusted because
# only the web server can reach this port, and it overwrites whatever a client claims.
CMD ["sh", "-c", "python -m backend.app.database.migrate && exec uvicorn backend.app.main:create_app --factory --host 0.0.0.0 --port 8000 --no-access-log --proxy-headers --forwarded-allow-ips='*'"]
