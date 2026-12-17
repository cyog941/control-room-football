FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY analytics/vision/pyproject.toml analytics/vision/pyproject.toml
COPY analytics/vision/src analytics/vision/src
COPY apps/api apps/api
COPY apps/web apps/web

RUN uv sync \
    --frozen \
    --all-packages \
    --extra dashboard \
    --no-dev \
    --no-editable

ENV CONTROL_ROOM_REPOSITORY_ROOT=/app
ENV CONTROL_ROOM_ARTIFACTS_ROOT=/app/artifacts
ENV PYTHONPATH=/app/apps/api:/app/analytics/vision/src

EXPOSE 8000

CMD ["/app/.venv/bin/uvicorn", "control_room_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
