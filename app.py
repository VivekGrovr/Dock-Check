"""Flask service: live station status and dock-shortage forecasts for riders."""

import json
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from flask import Flask, abort, jsonify, render_template, request

import arrival
from features import add_neighbor_features
from gbfs import fetch_feeds, parse_feeds
from predict import load_artifact, load_artifacts, predict_risk, select_artifact

MAX_FEED_AGE = pd.Timedelta(minutes=5)
MAX_STATION_AGE = pd.Timedelta(minutes=30)
CACHE_TTL = pd.Timedelta(seconds=60)
HISTORY_KEEP = pd.Timedelta(minutes=40)
TREND_MIN, TREND_TARGET, TREND_MAX = (pd.Timedelta(minutes=m) for m in (6, 12, 18))
SEARCH_RADIUS_M = 1000
REFRESH_SECONDS = 12 * 60
REPLAY_PATH = Path(__file__).parent / "fixtures" / "replay.parquet"


class DataUnavailable(Exception):
    pass


def utc_now():
    return pd.Timestamp.now(tz="UTC")


def add_trend(frame, prior):
    if prior is None:
        frame["dock_trend"] = 0.0
        return frame
    previous = prior.set_index("station_id")["num_docks_available"]
    frame["dock_trend"] = (frame["num_docks_available"] - frame["station_id"].map(previous)).fillna(0).astype(float)
    return frame


class LiveData:
    """Keeps recent feed snapshots so the trend feature can use the one from ~12 minutes ago."""

    def __init__(self, fetch):
        self.fetch = fetch
        self.history = []          # list of (feed_time, frame), oldest first
        self.fetched_at = None
        self.lock = threading.Lock()

    def refresh(self, now):
        # One fetch per cache window, even when it fails, so an outage doesn't stall every request.
        with self.lock:
            if self.fetched_at is not None and now - self.fetched_at <= CACHE_TTL:
                return
            self.fetched_at = now
            try:
                frame, feed_time = parse_feeds(*self.fetch())
            except Exception:              # network, HTTP or schema problems all mean "no fresh data"
                return
            if not self.history or self.history[-1][0] < feed_time:
                self.history.append((feed_time, frame))
            self.history = [(t, f) for t, f in self.history if feed_time - t <= HISTORY_KEEP]

    def current(self, now):
        self.refresh(now)
        if not self.history:
            raise DataUnavailable("no live data could be fetched")
        feed_time, frame = self.history[-1]
        if now - feed_time > MAX_FEED_AGE:
            raise DataUnavailable("live feed is stale")
        older = [(abs(feed_time - t - TREND_TARGET), f) for t, f in self.history[:-1]
                 if TREND_MIN <= feed_time - t <= TREND_MAX]
        prior = min(older, key=lambda pair: pair[0])[1] if older else None
        return add_trend(frame.copy(), prior), feed_time, prior is None


def load_replay(path=REPLAY_PATH):
    replay = pd.read_parquet(path)
    times = sorted(replay["observed_at"].unique())
    prior = replay[replay["observed_at"] == times[0]]
    frame = replay[replay["observed_at"] == times[-1]].drop(columns=["observed_at"]).copy()
    frame["name"] = frame["name"].str.strip()
    return add_trend(frame.reset_index(drop=True), prior), pd.Timestamp(times[-1]), False


def score_stations(frame, observed_at, artifact):
    closed = ~(frame["is_installed"] & frame["is_returning"]) | (frame["capacity"] <= 0)
    stale = frame["last_reported"].isna() | ((observed_at - frame["last_reported"]) > MAX_STATION_AGE)
    full = frame["num_docks_available"] <= 0
    frame["status"] = np.select([closed, stale, full], ["closed", "stale", "full"], "open")
    frame["risk"] = None
    frame["availability_probability"] = np.nan
    frame["availability_percent"] = np.nan

    if artifact is None:
        return frame

    # Neighbourhood features come from the whole snapshot, exactly as in training.
    frame = add_neighbor_features(frame.assign(observed_at=observed_at), "observed_at")
    is_open = frame["status"] == "open"
    if is_open.any():
        rows = frame[is_open]
        result = predict_risk(artifact, rows)
        frame.loc[is_open, "risk"] = np.where(result["alert"].to_numpy(), "high", "low")
        frame.loc[is_open, "availability_probability"] = result["availability_probability"].to_numpy()
        frame.loc[is_open, "availability_percent"] = (100 * result["availability_probability"]).round().to_numpy()
    return frame


def distance_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def directions_url(lat, lon):
    return f"https://www.google.com/maps/dir/?api=1&destination={lat:.6f},{lon:.6f}&travelmode=bicycling"


def option(row):
    return {
        "station_id": row["station_id"], "name": row["name"], "empty_docks": int(row["num_docks_available"]),
        "distance_m": int(round(row["distance_m"])), "directions_url": directions_url(row["lat"], row["lon"]),
    }


def alternatives(scored, selected):
    candidates = scored[
        (scored["station_id"] != selected["station_id"])
        & (scored["status"] == "open")
    ].copy()
    candidates["distance_m"] = distance_m(selected["lat"], selected["lon"], candidates["lat"], candidates["lon"])
    nearby = candidates[candidates["distance_m"] <= SEARCH_RADIUS_M].sort_values("distance_m")
    low_risk = nearby[nearby["risk"] == "low"]
    options = [option(row) for _, row in low_risk.head(5).iterrows()]
    fallback = []
    if not options:
        higher_risk = nearby[nearby["risk"] == "high"]
        fallback = [option(row) for _, row in higher_risk.head(5).iterrows()]
    return (options[0] if options else None), options[1:], fallback


def station_report(scored, station_id, observed_at, warming_up, mode, artifact):
    match = scored[scored["station_id"] == station_id]
    if match.empty:
        return None
    row = match.iloc[0]
    needs_alternative = row["status"] != "open" or row["risk"] == "high"
    recommended, others, fallback = (
        alternatives(scored, row) if needs_alternative else (None, [], [])
    )
    forecast = None
    if row["status"] == "open":
        availability = float(row["availability_probability"])
        if availability >= 0.80:
            availability_label = "likely"
        elif availability >= 0.50:
            availability_label = "uncertain"
        else:
            availability_label = "unlikely"
        percent = round(availability * 100)
        display = {0: "Under 1%", 100: "Over 99%"}.get(percent, f"{percent}%")
        forecast = {
            "risk": row["risk"], "source": "rule" if artifact["threshold"] is None else "model",
            "availability_probability": availability,
            "availability_percent": percent,
            "availability_display": display,
            "availability_label": availability_label,
            "probability_calibrated": bool(
              artifact.get("probability_calibrated", False)
              if isinstance(artifact, dict)
              else getattr(artifact, "probability_calibrated", False)
              ),
        }
    return {
        "station_id": station_id, "name": row["name"], "mode": mode,
        "observed_at": observed_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "observed_local": observed_at.tz_convert("America/Toronto").strftime("%b %-d, %-I:%M %p"),
        "empty_docks": int(row["num_docks_available"]), "capacity": int(row["capacity"]),
        "horizon_minutes": int(artifact["horizon_minutes"]), "status": row["status"],
        "forecast": forecast, "dock_trend": float(row["dock_trend"]), "warming_up": bool(warming_up),
        "recommended": recommended, "other_options": others,
        "fallback_options": fallback,
        "directions_url": directions_url(row["lat"], row["lon"]),
    }


def create_app(fetch=fetch_feeds, clock=utc_now, artifact=None):
    app = Flask(__name__)
    if artifact is None:
        models = load_artifacts()
        replay_model = load_artifact()  # The original St. George case study.
    else:
        models = artifact if isinstance(artifact, dict) and 24 in artifact else {24: artifact}
        replay_model = models[24]
    app.config["GOOGLE_ROUTES_API_KEY"] = os.getenv("GOOGLE_ROUTES_API_KEY", "")
    live = LiveData(fetch)

    def selected_model():
        if request.args.get("replay") == "1" and "horizon" not in request.args:
            return replay_model
        raw = request.args.get("horizon", "24")
        try:
            horizon = int(raw)
            model = select_artifact(models, horizon)
        except (ValueError, TypeError):
            abort(400, description="horizon must be 12, 24 or 36 minutes")
        return model

    def snapshot():
        model = selected_model()
        if request.args.get("replay") == "1":
            frame, observed_at, warming_up = load_replay()
            return score_stations(frame, observed_at, model), observed_at, warming_up, "replay", model
        frame, observed_at, warming_up = live.current(clock())
        return score_stations(frame, observed_at, model), observed_at, warming_up, "live", model

    @app.errorhandler(DataUnavailable)
    def unavailable(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Current station data is unavailable", "detail": str(error)}), 503
        return render_template("unavailable.html"), 503

    @app.get("/health")
    def health():
        status = {"status": "ok", "model_loaded": True, "horizon_minutes": 24}
        if len(models) > 1:
            status["supported_horizons"] = sorted(models)
        return jsonify(status)

    @app.get("/api/stations/<station_id>/prediction")
    def prediction(station_id):
        scored, observed_at, warming_up, mode, model = snapshot()
        report = station_report(scored, station_id, observed_at, warming_up, mode, model)
        if report is None:
            return jsonify({"error": f"Unknown station {station_id}"}), 404
        if mode == "replay" and "horizon" not in request.args:
            report["replay_model"] = "original"
        return jsonify(report)

    @app.post("/api/stations/<station_id>/arrival")
    def arrival_prediction(station_id):
        """Use one live snapshot for the destination and all alternatives."""
        body = request.get_json(silent=True)
        if (request.args.get("replay") == "1" or not isinstance(body, dict)
                or set(body) not in ({"minutes"}, {"origin"})):
            return jsonify(error="Choose a ride time or your location."), 400
        minutes = body.get("minutes")
        if "minutes" in body and (type(minutes) is not int or not 1 <= minutes <= 240):
            return jsonify(error="Enter a ride time from 1 to 240 minutes."), 400
        if "origin" in body:
            if not arrival.valid_origin(body["origin"]):
                return jsonify(error="Outside Toronto. Enter a ride time instead."), 400
            key = app.config["GOOGLE_ROUTES_API_KEY"]
            if not key:
                return jsonify(error="Google routing is unavailable. Enter a ride time."), 503

        frame, observed_at, warming_up = live.current(clock())
        destination = frame[frame["station_id"] == station_id]
        if destination.empty:
            return jsonify(error="Unknown station"), 404
        if "origin" in body:
            try:
                minutes = arrival.cycling_minutes(body["origin"], destination.iloc[0], key)
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
                return jsonify(error="No cycling time from Google Maps. Enter ride minutes."), 502

        now = clock()
        age = (now - observed_at).total_seconds() / 60
        target = arrival.target_horizon(minutes, age)
        # Keep the regular report as an explicitly labelled reference if unmatched.
        model = models.get(target, models[24])
        scored = score_stations(frame, observed_at, model)
        report = station_report(scored, station_id, observed_at, warming_up, "live", model)
        eta = now + pd.Timedelta(minutes=minutes)
        forecast_time = observed_at + pd.Timedelta(minutes=report["horizon_minutes"])
        report["arrival"] = {
            "minutes": minutes,
            "eta": eta.isoformat(),
            "forecast_time": forecast_time.isoformat(),
            "target_minutes": target,
            "matched": target in models,
            "available_minutes": sorted(models),
        }
        response = jsonify(report)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/stations")
    def station_list():
        if request.args.get("current") == "1" and request.args.get("replay") != "1":
            frame, observed_at, _ = live.current(clock())
            mode, model = "live", None
            scored = score_stations(frame, observed_at, model)
        else:
            scored, observed_at, _, mode, model = snapshot()
        capacity = scored["capacity"].where(scored["capacity"] > 0)
        # Share of docks already taken by bikes: 0 = plenty of room, 1 = full.
        fullness = ((capacity - scored["num_docks_available"]) / capacity).clip(0, 1)
        stations = [
            {
                "station_id": row.station_id, "name": row.name, "lat": float(row.lat), "lon": float(row.lon),
                "empty_docks": int(row.num_docks_available), "capacity": int(row.capacity),
                "fullness": None if pd.isna(full) else float(full),
                "status": row.status, "risk": row.risk,
                "directions_url": directions_url(row.lat, row.lon),
                "availability_probability": None if pd.isna(row.availability_probability) else float(row.availability_probability),
                "availability_percent": None if pd.isna(row.availability_percent) else int(row.availability_percent),
            }
            for row, full in zip(scored.itertuples(index=False), fullness)
        ]
        return jsonify({
            "mode": mode, "observed_at": observed_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "observed_local": observed_at.tz_convert("America/Toronto").strftime("%b %-d, %-I:%M %p"),
            "horizon_minutes": int(model["horizon_minutes"]) if model is not None else None,
            "stations": stations,
        })

    @app.get("/")
    @app.get("/map")
    def home():
        replay = request.args.get("replay") == "1"
        # Display-only observations. load_replay() scores only the earlier pair.
        records = None
        if replay:
            records = json.loads(REPLAY_PATH.with_name("replay-counts.json").read_text())
        return render_template("home.html", replay=replay, replay_records=records,
                               google_routes=bool(app.config["GOOGLE_ROUTES_API_KEY"]),
                               refresh_seconds=REFRESH_SECONDS)

    @app.get("/ride-info")
    def ride_info():
        return render_template("ride_info.html")

    @app.get("/station/<station_id>")
    def station_page(station_id):
        scored, observed_at, warming_up, mode, model = snapshot()
        report = station_report(scored, station_id, observed_at, warming_up, mode, model)
        if report is None:
            abort(404)
        original = mode == "replay" and "horizon" not in request.args
        return render_template("station.html", r=report, original=original,
                               refresh_seconds=REFRESH_SECONDS)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8080)
