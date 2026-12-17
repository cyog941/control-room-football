#!/usr/bin/env bash
set -euo pipefail

image_name="${1:-control-room:smoke}"
container_name="control-room-smoke-$$"
health_file="$(mktemp)"

cleanup() {
  status=$?
  trap - EXIT
  if [[ $status -ne 0 ]]; then
    docker logs "$container_name" 2>/dev/null || true
  fi
  docker rm --force "$container_name" >/dev/null 2>&1 || true
  rm -f "$health_file"
  exit "$status"
}
trap cleanup EXIT

docker build --tag "$image_name" .
docker run \
  --detach \
  --name "$container_name" \
  --publish 127.0.0.1::8000 \
  "$image_name" >/dev/null

host_port="$(
  docker port "$container_name" 8000/tcp |
    awk -F: 'NR == 1 { print $NF }'
)"
if [[ -z "$host_port" ]]; then
  echo "Container port 8000 was not published." >&2
  exit 1
fi

health_url="http://127.0.0.1:${host_port}/api/health"
ready=false
for _ in {1..30}; do
  if curl --fail --silent --show-error "$health_url" > "$health_file"; then
    ready=true
    break
  fi
  sleep 1
done
if [[ "$ready" != "true" ]]; then
  echo "Control Room did not become ready within 30 seconds." >&2
  exit 1
fi

HEALTH_FILE="$health_file" python3 - <<'PY'
import json
import os
from pathlib import Path

payload = json.loads(Path(os.environ["HEALTH_FILE"]).read_text())
expected = {
    "status": "ready",
    "service": "control-room-api",
    "schema_version": "1.0",
}
if payload != expected:
    raise SystemExit(f"Unexpected health response: {payload!r}")
PY

curl --fail --silent --show-error \
  "http://127.0.0.1:${host_port}/" |
  grep --quiet "Control Room"

echo "Container build and runtime smoke test passed."
