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
bash deploy/smoke.sh "http://$address"
