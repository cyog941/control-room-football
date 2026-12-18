#!/bin/sh
# Start the real Coach View with its bundled, synthetic replay.
set -eu
cd "$(dirname "$0")/.."
export CONTROL_ROOM_REPOSITORY_ROOT="$PWD"
export CONTROL_ROOM_ARTIFACTS_ROOT="$PWD/data/fixtures/showcase"
export PYTHONPATH="apps/api:analytics/vision/src"
exec uv run --frozen --all-packages --extra dashboard --no-dev \
  uvicorn control_room_api.main:app --host 127.0.0.1 --port 8000
