# syntax=docker/dockerfile:1
# The API server: `docker compose up` (see compose.yaml) runs it with MinIO.
#
# Base images are pinned by digest (Dependabot proposes bumps). The
# embedding model is downloaded at build time at the revision pinned in
# vectorstore/embedding.py, so the container never needs Hugging Face at
# runtime (HF_HUB_OFFLINE=1). ONNX Runtime's telemetry is off
# (ORT_DISABLE_TELEMETRY=1): it also printed a warning at every start.

FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv

FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HF_HOME=/app/hf
WORKDIR /src
# Dependencies first, from the lockfile, so code changes don't reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md ./
COPY api ./api
COPY vectorstore ./vectorstore
COPY s3_vectors_at_home ./s3_vectors_at_home
# --no-editable installs the project into the venv, so /src isn't needed after.
# --reinstall-package rebuilds it from the source just copied: otherwise uv
# reuses a wheel from the cache mount built from older source of the same
# version, and the image silently ships stale code.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --reinstall-package s3-vectors-at-home
# The default embedding model is built in; S3VAH_EXTRA_MODELS (space- or
# comma-separated names from vectorstore.embedding.MODELS, or rerankers from
# vectorstore.rerank.RERANKERS) adds others, for indexes created with them
# and searches re-ranked by them: the image runs offline, so it can't fetch them.
ARG S3VAH_EXTRA_MODELS=""
RUN /app/.venv/bin/python -c "import sys; from vectorstore.embedding import OnnxEmbedder; from vectorstore.rerank import RERANKERS, OnnxReranker; [(OnnxReranker if n in RERANKERS else OnnxEmbedder).from_hub(n) for n in ['all-MiniLM-L6-v2', *sys.argv[1].replace(',', ' ').split()]]" "$S3VAH_EXTRA_MODELS"

FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e
RUN useradd --system --uid 10001 --no-create-home app
COPY --from=build /app /app
ENV PATH=/app/.venv/bin:$PATH \
    HF_HOME=/app/hf \
    HF_HUB_OFFLINE=1 \
    ORT_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1
USER app
WORKDIR /app
EXPOSE 8000
# /status reads the default index, so this also checks MinIO is reachable.
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/status', timeout=4)"]
# More workers: set WEB_CONCURRENCY (read by uvicorn) and S3VAH_EMBED_THREADS
# to about cores / workers. Workers share their metrics through files in
# PROMETHEUS_MULTIPROC_DIR, which api.serve empties at every start (see
# docs/operations.md#metrics); it runs uvicorn with one log format throughout.
ENV PROMETHEUS_MULTIPROC_DIR=/tmp/s3vah-metrics
CMD ["python", "-m", "api.serve"]
