FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml ./
RUN uv sync --no-dev --extra etl --no-install-project

COPY api ./api
COPY hexroute_sdk ./hexroute_sdk
COPY routing ./routing
COPY ml_risk ./ml_risk
COPY ml_wrong_way ./ml_wrong_way
COPY data_pipeline ./data_pipeline

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
