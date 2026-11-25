# PHASETRACE web service
# Docker CLI is only used when PHASETRACE_EXECUTOR=docker (compose "sandbox" profile).
FROM docker:27-cli AS docker-cli

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PHASETRACE_PROJECT_ROOT=/app \
    PHASETRACE_DATA_DIR=/data \
    PORT=8000

WORKDIR /app

COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

RUN useradd --create-home --uid 10001 phasetrace \
    && mkdir -p /data \
    && chown phasetrace:phasetrace /data

COPY pyproject.toml ./
COPY src ./src
RUN pip install .

COPY configs ./configs
COPY benchmark ./benchmark
COPY frontend ./frontend
COPY docker ./docker

USER phasetrace
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)"

CMD ["sh", "-c", "phasetrace init && exec uvicorn phasetrace.api:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
