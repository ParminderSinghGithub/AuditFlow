FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    PORT=8000

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals

RUN uv pip install --system --no-cache . && \
    playwright install --with-deps chromium

EXPOSE 8000

CMD ["sh", "-c", "uvicorn auditflow.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
