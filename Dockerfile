# syntax=docker/dockerfile:1.7

FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[qdrant,openrouter]"


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:/usr/local/bin:/usr/bin:/bin" \
    HOME=/tmp \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    API_LOG_LEVEL=warning \
    UVICORN_WORKERS=2 \
    FORWARDED_ALLOW_IPS="*" \
    SERVER_MAX_QUERY_LENGTH=1000 \
    QUIET_MODE=true

RUN mkdir -p /app && chown 10001:10001 /app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).read()"]

ENTRYPOINT exec /opt/venv/bin/uvicorn classifai.servers.qdrant_app:create_app --factory --host "${API_HOST}" --port "${API_PORT}" --workers "${UVICORN_WORKERS}" --proxy-headers --forwarded-allow-ips "${FORWARDED_ALLOW_IPS}" --log-level "${API_LOG_LEVEL}"
