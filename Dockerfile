FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install locked runtime dependencies first for optimal layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application package, bundled operational dataset, and operational scripts
COPY src ./src
COPY dataset ./dataset
COPY scripts ./scripts

# Install ops-harness into the project virtualenv without re-resolving lockfile
RUN uv sync --frozen --no-dev

# Run as a dedicated non-root user with a writable home directory for caches
RUN groupadd --system app \
    && useradd --system --gid app --home-dir /home/app --create-home app \
    && chown -R app:app /app /home/app

USER app

EXPOSE 8000

CMD ["python", "-m", "ops_harness.api.main"]
