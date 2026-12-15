# syntax=docker/dockerfile:1.7
# Veritas API / MCP image. Build:  docker build -t veritas .
# Run:   docker run -p 8000:8000 -v veritas-data:/data --env-file .env veritas
# Other entrypoints:  docker run ... veritas ingest AAPL --years 2   |   ... veritas mcp

ARG PYTHON_VERSION=3.12

FROM ghcr.io/astral-sh/uv:0.13 AS uv

# ---- build: resolve the locked environment into /app/.venv ----------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Extras (comma-separated): serve = API + MCP, lancedb = vector backend, langfuse, all
ARG VERITAS_EXTRAS="serve,lancedb"
COPY pyproject.toml uv.lock README.md LICENSE ./
# hadolint ignore=SC2046
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project \
        $(printf -- '--extra %s ' $(echo "$VERITAS_EXTRAS" | tr ',' ' '))
COPY src ./src
# hadolint ignore=SC2046
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable \
        $(printf -- '--extra %s ' $(echo "$VERITAS_EXTRAS" | tr ',' ' '))

# ---- runtime: no compiler, no uv, non-root -------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
LABEL org.opencontainers.image.title="veritas" \
      org.opencontainers.image.description="Auditable agentic RAG over SEC filings" \
      org.opencontainers.image.licenses="MIT"
RUN useradd --create-home --uid 10001 veritas \
    && mkdir /data \
    && chown veritas:veritas /data
COPY --from=builder --chown=veritas:veritas /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    VERITAS_DATA_DIR=/data
USER veritas
WORKDIR /home/veritas
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
ENTRYPOINT ["veritas"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
