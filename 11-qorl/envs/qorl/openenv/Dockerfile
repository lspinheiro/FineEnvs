# syntax=docker/dockerfile:1
#
# Multi-target Dockerfile for QORL (build context: 11-qorl/envs/qorl):
#   docker build --target qorl-postgres -f openenv/Dockerfile -t qorl-postgres .
#   docker build --target qorl-openenv-server -f openenv/Dockerfile -t qorl-openenv-server .

ARG PG_IMAGE=postgres:16.8-bookworm@sha256:301bcb60b8a3ee4ab7e147932723e3abd1cef53516ce5210b39fd9fe5e3602ae
ARG PG_HINT_PLAN_TAG=REL16_1_6_1

# ---------------------------------------------------------------------------
# Target 1: Pinned PostgreSQL 16.8 + pg_hint_plan REL16_1_6_1
# ---------------------------------------------------------------------------
FROM ${PG_IMAGE} AS qorl-postgres

ARG PG_HINT_PLAN_TAG

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    postgresql-server-dev-16 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://github.com/ossc-db/pg_hint_plan/archive/refs/tags/${PG_HINT_PLAN_TAG}.tar.gz" \
        -o /tmp/pg_hint_plan.tar.gz \
    && tar -xzf /tmp/pg_hint_plan.tar.gz -C /tmp \
    && make -C "/tmp/pg_hint_plan-${PG_HINT_PLAN_TAG}" \
    && make -C "/tmp/pg_hint_plan-${PG_HINT_PLAN_TAG}" install \
    && rm -rf "/tmp/pg_hint_plan-${PG_HINT_PLAN_TAG}" /tmp/pg_hint_plan.tar.gz \
    && apt-get purge -y --auto-remove build-essential curl postgresql-server-dev-16 \
    && rm -rf /var/lib/apt/lists/*

COPY openenv/postgresql.conf /etc/postgresql/postgresql.conf
RUN chmod 644 /etc/postgresql/postgresql.conf

EXPOSE 5432

CMD ["postgres", "-c", "config_file=/etc/postgresql/postgresql.conf"]

# ---------------------------------------------------------------------------
# Target 2: OpenEnv FastAPI / MCP server (zero ML deps)
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS qorl-openenv-server

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV ENABLE_WEB_INTERFACE=false
ENV PYTHONPATH="/app"

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade "pip>=26.1" "setuptools>=84.1.0" "wheel>=0.46.3" uv \
    && rm -rf /usr/local/lib/python3.11/ensurepip/_bundled/*.whl

COPY openenv/ /tmp/qorl-openenv/
RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache /tmp/qorl-openenv "setuptools>=84.1.0" \
    && rm -rf /tmp/qorl-openenv \
    && find /app /usr -name 'setuptools-*.dist-info' ! -name 'setuptools-8[4-9]*' ! -name 'setuptools-9*' -exec rm -rf {} + 2>/dev/null || true

COPY core/ /app/core/
COPY openenv/server/ /app/server/
COPY openenv/client.py /app/client.py
COPY openenv/rollout.py /app/rollout.py
COPY openenv/openenv.yaml /app/openenv.yaml
COPY openenv/__init__.py /app/__init__.py

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8003

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8003"]
