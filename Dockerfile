FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
COPY contracts ./contracts

RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim AS runtime

RUN groupadd --system appgroup && useradd --system --gid appgroup --home /app appuser

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/pyproject.toml /app/pyproject.toml
COPY --from=builder /app/src /app/src
COPY --from=builder /app/configs /app/configs
COPY --from=builder /app/contracts /app/contracts

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8080

USER appuser
EXPOSE 8080

CMD ["sh", "-c", "uvicorn citeright.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8080}"]
