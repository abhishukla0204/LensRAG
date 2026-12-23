# ==============================================================================
# Stage 1: Build the React + Vite frontend (produces static /frontend/dist)
# ==============================================================================
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Slim CPU-only Python runtime serving FastAPI + LangGraph + React UI
# Compatible with:
#   - Local Docker / docker-compose
#   - Hugging Face Spaces (Docker SDK, free 16 GB RAM CPU, port 7860)
#   - Render / Railway / Fly.io (override PORT env var)
#   - AWS App Runner / Lambda Web Adapter / EC2 free tier
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend \
    PORT=8000

WORKDIR /app

# Minimal OS libs for PyMuPDF / Pillow rendering on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install -r backend/requirements.txt

COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY eval/ ./eval/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

# Ensure non-root writable data directory (also works with HF Spaces uid 1000)
RUN useradd -m -u 1000 appuser && mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
