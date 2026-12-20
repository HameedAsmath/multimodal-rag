# --- Build stage: has a compiler, because "annoy" (a NeMo Guardrails dependency) ships no wheel
FROM python:3.12-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# uv installs the exact versions from uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project


# --- Runtime stage: no compiler
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/models/fastembed

# Don't run as root
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models/fastembed && chown -R app:app /models

WORKDIR /app
COPY --from=build /app/.venv /app/.venv

USER app

# Bake the two local models into the image, so a restart never waits on a download:
# the Guardrails embedding model and the FlashRank reranker (its default cache is /tmp)
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')" \
    && python -c "from flashrank import Ranker; Ranker(model_name='ms-marco-MiniLM-L-12-v2')"

COPY --chown=app:app . .

EXPOSE 8000

# Caddy sits in front, so trust its X-Forwarded-* headers
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
