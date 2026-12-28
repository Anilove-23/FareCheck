# Multi-stage optimized production image for FareCheck FastAPI Server
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000 \
    ENVIRONMENT=production \
    MODEL_PATH=pipeline.pkl \
    AUDIT_ENGINE_PATH=audit_engine.pkl \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# Create non-root runtime user
RUN groupadd --gid 10001 farecheck \
    && useradd --uid 10001 --gid farecheck --shell /bin/false --create-home farecheck

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Copy application code, web UI, and read-only ML artifacts
COPY app ./app
COPY frontend ./frontend
COPY fare_audit.py ./fare_audit.py
COPY pipeline.pkl ./pipeline.pkl
COPY audit_engine.pkl ./audit_engine.pkl

RUN chown -R farecheck:farecheck /app

USER farecheck

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4)" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
