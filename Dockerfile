# EdgarProof API / MCP image. Build:  docker build -t edgarproof .
# Run:   docker run -p 8000:8000 -v edgarproof-data:/data --env-file .env edgarproof
# Other entrypoints:  docker run ... edgarproof ingest AAPL --years 2   |   ... edgarproof mcp

ARG PYTHON_VERSION=3.12

FROM ghcr.io/astral-sh/uv:0.13 AS uv

# ---- build: resolve the locked environment into /app/.venv ----------------------------
FROM public.ecr.aws/docker/library/python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Extras (comma-separated): serve = API + MCP, lancedb = vector backend, langfuse, all
ARG EDGARPROOF_EXTRAS="serve,lancedb"
COPY pyproject.toml uv.lock README.md LICENSE ./
# hadolint ignore=SC2046
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project \
        $(printf -- '--extra %s ' $(echo "$EDGARPROOF_EXTRAS" | tr ',' ' '))
COPY src ./src
# hadolint ignore=SC2046
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable \
        $(printf -- '--extra %s ' $(echo "$EDGARPROOF_EXTRAS" | tr ',' ' '))

# ---- runtime: no compiler, no uv, non-root -------------------------------------------
FROM public.ecr.aws/docker/library/python:${PYTHON_VERSION}-slim-bookworm AS runtime
LABEL org.opencontainers.image.title="edgarproof" \
      org.opencontainers.image.description="Auditable agentic RAG over SEC filings" \
      org.opencontainers.image.licenses="MIT"
RUN useradd --create-home --uid 10001 edgarproof \
    && mkdir /data \
    && chown edgarproof:edgarproof /data
COPY --from=builder --chown=edgarproof:edgarproof /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    EDGARPROOF_DATA_DIR=/data
USER 10001
WORKDIR /home/edgarproof
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
ENTRYPOINT ["edgarproof"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
