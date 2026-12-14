#!/usr/bin/env bash
set -euo pipefail
url=${1:?Supply the base URL}
get() {
  curl -fsS --max-time 20 --retry 6 --retry-delay 3 --retry-connrefused "$url$1"
}
get /health | jq -e '.status == "ok" and .model_loaded == true and .horizon_minutes == 24'
get '/api/stations/7002/prediction?replay=1' |
  jq -e '.mode == "replay" and .station_id == "7002" and .horizon_minutes == 24
    and .forecast.source == "model" and (.recommended.station_id | length > 0)'
get '/?replay=1&station=7002' >/dev/null
