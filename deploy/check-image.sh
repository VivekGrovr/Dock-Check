#!/usr/bin/env bash
set -euo pipefail
image=${1:?Supply an image tag}
docker build --tag "$image" .
container=$(docker run --detach --publish 127.0.0.1::8080 "$image")
cleanup() {
  if [[ $? != 0 ]]; then docker logs "$container"; fi
  docker rm --force "$container" >/dev/null
}
trap cleanup EXIT
address=$(docker port "$container" 8080/tcp)
# Docker can expose the port before Gunicorn has loaded the model.
for attempt in {1..30}; do
  if curl -fs --max-time 3 "http://$address/health" >/dev/null; then
    bash deploy/smoke.sh "http://$address"
    exit 0
  fi
  [[ "$(docker inspect --format '{{.State.Running}}' "$container")" == true ]] || exit 1
  sleep 2
done
echo "Container did not become ready" >&2
exit 1
