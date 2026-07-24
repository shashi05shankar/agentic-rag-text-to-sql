# RAG_MULTI — combined image for the API and the Streamlit UI.
# Editable install keeps src/ + configs/ + knowledge/ under /app so PROJECT_ROOT
# (computed relative to the package) resolves to the app root at runtime.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install deps first (layer-cached) using just the metadata + sources needed to build.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install -e .

# App content (configs, policy corpus, scripts).
COPY configs ./configs
COPY knowledge ./knowledge
COPY scripts ./scripts

# Data (generated dataset, warehouse, vector index) lives on a mounted volume.
RUN mkdir -p /app/data
VOLUME ["/app/data"]

EXPOSE 8000 8501

# Default: run the API. The UI service overrides this command (see docker-compose.yml).
CMD ["uvicorn", "rag_multi.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
