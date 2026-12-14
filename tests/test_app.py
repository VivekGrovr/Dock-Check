import json
import re


import numpy as np
import pandas as pd
import pytest

import app as service
from app import create_app
from gbfs import parse_feeds

NOW = pd.Timestamp("2026-12-02 17:00", tz="UTC")


def iso(ts):
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def station(station_id, lat, lon, docks, bikes=5, capacity=None, installed=True, returning=True, reported=None):
    capacity = capacity if capacity is not None else docks + bikes
    status = {
        "station_id": station_id, "num_vehicles_available": bikes, "num_vehicles_disabled": 0,
        "num_docks_available": docks, "num_docks_disabled": 0,
        "last_reported": iso(reported if reported is not None else NOW - pd.Timedelta(minutes=1)),
        "is_installed": installed, "is_renting": True, "is_returning": returning,
    }
    info = {"station_id": station_id, "name": [{"text": f"Station {station_id}", "language": "en"}],
            "lat": lat, "lon": lon, "capacity": capacity}
    return status, info


def feeds(stations, feed_time=NOW):
    status = {"last_updated": iso(feed_time), "version": "3.0", "data": {"stations": [s for s, _ in stations]}}
    info = {"last_updated": iso(feed_time), "version": "3.0", "data": {"stations": [i for _, i in stations]}}
    return status, info


class FakeArtifact:
    """Alerts when a station has 3 or fewer docks, so tests control risk directly."""
    def __init__(self):
        self.pipeline = self
        self.threshold = 0.5
        self.horizon_minutes = 24

    def predict_proba(self, features):
        p = (features["num_docks_available"] <= 3).astype(float).to_numpy()
        return pd.DataFrame({"no": 1 - p, "yes": p}).to_numpy()

    def __getitem__(self, key):
        return getattr(self, key)


DOWNTOWN = [
    station("A", 43.6500, -79.3800, docks=10),                       # selected, low risk
    station("FULL", 43.6501, -79.3801, docks=0),                     # closest, full
    station("CLOSED", 43.6502, -79.3802, docks=8, returning=False),  # next, closed
    station("RISKY", 43.6503, -79.3803, docks=2),                    # next, high risk
    station("GOOD", 43.6540, -79.3800, docks=9),                     # ~450 m away, qualifies
    station("FAR", 43.6900, -79.3800, docks=9),                      # ~4.4 km, outside 1 km
]


def make_client(feed_sequence, clock_times=None):
    calls = iter(feed_sequence)
    times = iter(clock_times or [NOW] * 20)
    app = create_app(fetch=lambda: next(calls), clock=lambda: next(times), artifact=FakeArtifact())
    app.config["TESTING"] = True
    return app.test_client()


def test_parse_feeds_maps_v3_fields_to_training_columns():
    frame, feed_time = parse_feeds(*feeds([station("A", 43.65, -79.38, docks=4, bikes=11)]))
    row = frame.iloc[0]
    assert feed_time == NOW
    assert (row["num_docks_available"], row["num_bikes_available"], row["capacity"]) == (4, 11, 15)
    assert row["name"] == "Station A"


def test_open_station_returns_low_risk_forecast():
    body = make_client([feeds(DOWNTOWN)]).get("/api/stations/A/prediction").get_json()
    assert body["status"] == "open"
    assert body["empty_docks"] == 10
    assert body["horizon_minutes"] == 24
    assert body["forecast"]["risk"] == "low"
    assert body["forecast"]["availability_display"] == "Over 99%"
    assert body["observed_at"] == "2026-12-02T17:00:00Z"


def test_full_station_recommends_closest_qualifying_alternative():
    body = make_client([feeds(DOWNTOWN)]).get("/api/stations/FULL/prediction").get_json()
    assert body["status"] == "full"
    assert body["forecast"] is None
    assert body["recommended"]["station_id"] == "A"      # closest open, low-risk station


def test_recommendation_skips_full_closed_and_risky_neighbours():
    stations = [s for s in DOWNTOWN if s[0]["station_id"] != "A"]
    body = make_client([feeds(stations)]).get("/api/stations/RISKY/prediction").get_json()
    assert body["forecast"]["risk"] == "high"
    assert body["recommended"]["station_id"] == "GOOD"
    assert "FAR" not in [s["station_id"] for s in body["other_options"]]


def test_closed_station_is_marked_and_gets_no_forecast():
    body = make_client([feeds(DOWNTOWN)]).get("/api/stations/CLOSED/prediction").get_json()
    assert body["status"] == "closed"
    assert body["forecast"] is None


def test_no_qualifying_alternative_is_reported_clearly():
    lonely = [station("FULL", 43.65, -79.38, docks=0), station("FAR", 43.69, -79.38, docks=9)]
    body = make_client([feeds(lonely)]).get("/api/stations/FULL/prediction").get_json()
    assert body["recommended"] is None


def test_unknown_station_is_404():
    assert make_client([feeds(DOWNTOWN)]).get("/api/stations/NOPE/prediction").status_code == 404


def test_stale_feed_is_503():
    old = feeds(DOWNTOWN, feed_time=NOW - pd.Timedelta(minutes=6))
    assert make_client([old]).get("/api/stations/A/prediction").status_code == 503


def test_feed_error_is_503():
    def broken():
        raise OSError("network down")
    app = create_app(fetch=broken, clock=lambda: NOW, artifact=FakeArtifact())
    assert app.test_client().get("/api/stations/A/prediction").status_code == 503


def test_stale_station_report_suppresses_forecast():
    stations = [station("A", 43.65, -79.38, docks=10, reported=NOW - pd.Timedelta(minutes=40))]
    body = make_client([feeds(stations)]).get("/api/stations/A/prediction").get_json()
    assert body["status"] == "stale"
    assert body["forecast"] is None


def test_trend_uses_snapshot_from_about_12_minutes_earlier():
    earlier = NOW - pd.Timedelta(minutes=12)
    first = feeds([station("A", 43.65, -79.38, docks=10, reported=earlier)], feed_time=earlier)
    second = feeds([station("A", 43.65, -79.38, docks=4)], feed_time=NOW)
    client = make_client([first, second], clock_times=[earlier, NOW])
    first_body = client.get("/api/stations/A/prediction").get_json()
    second_body = client.get("/api/stations/A/prediction").get_json()
    assert first_body["warming_up"] is True
    assert second_body["warming_up"] is False
    assert second_body["dock_trend"] == -6


def test_refresh_picks_up_changed_feed():
    later = NOW + pd.Timedelta(minutes=2)
    first = feeds([station("A", 43.65, -79.38, docks=10)])
    second = feeds([station("A", 43.65, -79.38, docks=1, reported=later)], feed_time=later)
    client = make_client([first, second], clock_times=[NOW, later])
    assert client.get("/api/stations/A/prediction").get_json()["empty_docks"] == 10
    assert client.get("/api/stations/A/prediction").get_json()["empty_docks"] == 1


def test_health_reports_model_loaded():
    body = make_client([feeds(DOWNTOWN)]).get("/health").get_json()
    assert body == {"status": "ok", "model_loaded": True, "horizon_minutes": 24}


def test_station_page_shows_directions_link_and_replay_is_labelled():
    client = make_client([feeds(DOWNTOWN)])
    page = client.get("/station/FULL").get_data(as_text=True)
    assert "Full now" in page
    assert "google.com/maps/dir" in page
    replay = client.get("/station/7000?replay=1").get_data(as_text=True)
    assert "Historical replay" in replay


def test_duplicate_station_in_feed_does_not_break_later_requests():
    earlier = NOW - pd.Timedelta(minutes=12)
    dup = station("A", 43.65, -79.38, docks=10, reported=earlier)
    first = feeds([dup, dup], feed_time=earlier)
    second = feeds([station("A", 43.65, -79.38, docks=4), station("A", 43.65, -79.38, docks=4)])
    client = make_client([first, second], clock_times=[earlier, NOW])
    assert client.get("/api/stations/A/prediction").status_code == 200
    response = client.get("/api/stations/A/prediction")
    assert response.status_code == 200
    assert response.get_json()["dock_trend"] == -6


def test_failed_fetch_is_not_retried_within_cache_window():
    calls = []
    def broken():
        calls.append(1)
        raise OSError("network down")
    client = create_app(fetch=broken, clock=lambda: NOW, artifact=FakeArtifact()).test_client()
    assert client.get("/api/stations/A/prediction").status_code == 503
    assert client.get("/api/stations/A/prediction").status_code == 503
    assert len(calls) == 1


def test_missing_last_reported_counts_as_stale():
    status, info = station("A", 43.65, -79.38, docks=10)
    status["last_reported"] = None
    body = make_client([feeds([(status, info)])]).get("/api/stations/A/prediction").get_json()
    assert body["status"] == "stale"
    assert body["forecast"] is None


def test_higher_risk_return_station_keeps_directions_when_no_low_risk_option():
    stations = [
        station('FULL', 43.65, -79.38, docks=0),
        station('RISKY', 43.6503, -79.3803, docks=2),
        station('CLOSED', 43.6501, -79.3801, docks=2, returning=False),
        station('STALE', 43.6502, -79.3802, docks=2,
                reported=NOW - pd.Timedelta(minutes=40)),
        station('FAR', 43.69, -79.38, docks=2),
    ]
    client = make_client([feeds(stations)])
    body = client.get('/api/stations/FULL/prediction').get_json()
    assert body['recommended'] is None
    assert [item['station_id'] for item in body['fallback_options']] == ['RISKY']
    assert body['fallback_options'][0]['directions_url'] == (
        'https://www.google.com/maps/dir/?api=1&destination='
        '43.650300,-79.380300&travelmode=bicycling'
    )
    page = client.get('/station/FULL').get_data(as_text=True)
    assert 'Higher-risk options' in page
    assert '43.650300,-79.380300' in page


def test_low_risk_recommendation_does_not_mix_in_higher_risk_fallbacks():
    client = make_client([feeds(DOWNTOWN)])
    body = client.get('/api/stations/FULL/prediction').get_json()
    assert body['recommended']['station_id'] == 'A'
    assert body['fallback_options'] == []


def test_station_list_api_gives_fullness_and_risk_for_map():
    body = make_client([feeds(DOWNTOWN)]).get("/api/stations").get_json()
    assert body["mode"] == "live"
    assert body["observed_at"] == "2026-12-02T17:00:00Z"
    by_id = {s["station_id"]: s for s in body["stations"]}
    assert set(by_id) == {"A", "FULL", "CLOSED", "RISKY", "GOOD", "FAR"}
    assert by_id["FULL"]["fullness"] == 1.0 and by_id["FULL"]["status"] == "full"
    assert by_id["A"]["fullness"] == 5 / 15 and by_id["A"]["risk"] == "low"
    assert by_id["RISKY"]["risk"] == "high"
    assert by_id["CLOSED"]["risk"] is None
    assert {"lat", "lon", "name", "empty_docks", "capacity"} <= set(by_id["A"])


def test_station_list_api_works_in_replay_and_when_live_is_down():
    def broken():
        raise OSError("network down")
    client = create_app(fetch=broken, clock=lambda: NOW, artifact=FakeArtifact()).test_client()
    assert client.get("/api/stations").status_code == 503
    replay = client.get("/api/stations?replay=1").get_json()
    assert replay["mode"] == "replay" and len(replay["stations"]) > 1000


def test_home_is_full_screen_heat_map_with_search():
    client = make_client([feeds(DOWNTOWN)])
    for path in ("/", "/map"):
        response = client.get(path)
        page = response.get_data(as_text=True)
        assert response.status_code == 200
        assert "leaflet-heat.js" in page and "/api/stations" in page
        assert 'id="search"' in page
        assert "Historical replay" not in page
    assert "Historical replay" in client.get("/?replay=1").get_data(as_text=True)


def test_home_page_does_not_need_live_data_to_load():
    def broken():
        raise OSError("network down")
    client = create_app(fetch=broken, clock=lambda: NOW, artifact=FakeArtifact()).test_client()
    assert client.get("/").status_code == 200


def test_app_computes_neighbourhood_features_from_the_whole_snapshot():
    seen = {}

    class Recording(FakeArtifact):
        def predict_proba(self, features):
            seen["features"] = features
            return super().predict_proba(features)

    app = create_app(fetch=lambda: feeds(DOWNTOWN), clock=lambda: NOW, artifact=Recording())
    app.test_client().get("/api/stations/A/prediction")
    row = seen["features"].set_index("station_id").loc["A"]
    assert row["nearby_full"] == 1          # FULL is ~15 m away; it is not scored but still counts as a neighbour
    assert 0 < row["nearby_fullness"] < 1


def test_how_it_works_links_to_the_interactive_replay_only():
    client = make_client([])
    live = client.get("/").get_data(as_text=True)
    assert "How it works" in live and "/?replay=1&amp;station=7002" in live
    assert 'id="replay-player"' not in live
    for path in ("/?replay=1", "/?replay=1&station=7002", "/map?replay=1"):
        page = client.get(path).get_data(as_text=True)
        assert 'id="replay-player"' in page
        assert 'id="replay-seek"' in page
        assert 'id="replay-notice"' in page
        assert 'id="replay-records"' in page


def test_replay_observations_are_display_only(monkeypatch):
    client = make_client([])
    seen = []
    score = service.score_stations

    def record(frame, observed_at, artifact):
        seen.append((observed_at, frame.set_index("station_id").loc["7002", "num_docks_available"]))
        return score(frame, observed_at, artifact)

    monkeypatch.setattr(service, "score_stations", record)
    html = client.get("/?replay=1&station=7002").get_data(as_text=True)
    records = re.search(r'<script id="replay-records" type="application/json">(.*?)</script>', html)
    assert records
    data = json.loads(records.group(1))
    assert [row["time"] for row in data] == ["2:01 PM", "2:13 PM", "2:26 PM", "2:38 PM"]
    assert [row["counts"]["7002"] for row in data] == [6, 3, 0, 0]
    assert [row["counts"]["7419"] for row in data] == [24, 23, 24, 23]
    assert data[-1]["seconds"] - data[1]["seconds"] == 25 * 60
    assert not seen
    report = client.get("/api/stations/7002/prediction?replay=1").get_json()
    assert report["empty_docks"] == 3
    assert report["forecast"]["risk"] == "high"
    assert report["recommended"]["station_id"] == "7419"
    assert seen == [(pd.Timestamp("2026-10-27T18:13:17Z"), 3)]


@pytest.mark.parametrize("ride,age,expected", [
    (1, 0, 12), (17, 0, 12), (18, 0, 24), (16, 3, 24), (24, 0, 24),
    (29, 0, 24), (30, 0, 36), (36, 0, 36), (37, 0, None),
])
def test_nearest_arrival_horizon(ride, age, expected):
    assert service.arrival.target_horizon(ride, age) == expected


def test_missing_model_returns_explicit_reference():
    client = make_client([feeds(DOWNTOWN)])
    for minutes, target in [(11, 12), (34, 36), (42, None)]:
        response = client.post("/api/stations/A/arrival", json={"minutes": minutes})
        report = response.get_json()
        assert response.headers["Cache-Control"] == "no-store"
        assert report["arrival"]["target_minutes"] == target
        assert not report["arrival"]["matched"]
        assert report["arrival"]["available_minutes"] == [24]
        assert report["horizon_minutes"] == 24


def test_arrival_uses_selected_model_for_neighbours():
    short = FakeArtifact()
    short.horizon_minutes = 12
    short.threshold = 0  # All open stations trigger a warning for this test.
    long = FakeArtifact()
    long.horizon_minutes = 36
    models = {12: short, 24: FakeArtifact(), 36: long}
    client = create_app(fetch=lambda: feeds(DOWNTOWN), clock=lambda: NOW,
                        artifact=models).test_client()
    for ride, horizon in [(10, 12), (23, 24), (32, 36)]:
        response = client.post("/api/stations/A/arrival", json={"minutes": ride})
        report = response.get_json()
        assert report["arrival"]["matched"]
        assert report["horizon_minutes"] == horizon
        assert report["forecast"]["risk"] == ("high" if horizon == 12 else "low")
        assert bool(report["fallback_options"]) == (horizon == 12)
        assert report["recommended"] is None
        assert pd.Timestamp(report["arrival"]["eta"]) == NOW + pd.Timedelta(minutes=ride)


def test_google_cycling_time_uses_server_station(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"routes": [{"duration": "1201s"}]}

    def route(url, **kwargs):
        assert url == "https://routes.googleapis.com/directions/v2:computeRoutes"
        assert kwargs["headers"]["X-Goog-Api-Key"] == "test-only"
        assert kwargs["headers"]["X-Goog-FieldMask"] == "routes.duration"
        assert kwargs["json"]["travelMode"] == "BICYCLE"
        assert kwargs["json"]["destination"]["location"]["latLng"] == {
            "latitude": 43.65, "longitude": -79.38,
        }
        return Response()

    monkeypatch.setattr(service.requests, "post", route)
    client = make_client([feeds(DOWNTOWN)])
    client.application.config["GOOGLE_ROUTES_API_KEY"] = "test-only"
    origin = {"lat": 43.66777, "lon": -79.41234}
    response = client.post("/api/stations/A/arrival", json={"origin": origin})
    report = response.get_json()
    assert report["arrival"]["minutes"] == 21
    assert report["arrival"]["matched"]
    assert report["horizon_minutes"] == 24
    assert "43.66777" not in response.get_data(as_text=True)
    assert "test-only" not in client.get("/").get_data(as_text=True)


def test_no_google_key_or_route(monkeypatch):
    client = make_client([feeds(DOWNTOWN)])
    origin = {"origin": {"lat": 43.66, "lon": -79.4}}
    url = "/api/stations/A/arrival"
    client.application.config["GOOGLE_ROUTES_API_KEY"] = ""
    assert client.post(url, json=origin).status_code == 503
    client.application.config["GOOGLE_ROUTES_API_KEY"] = "test-only"

    def timeout(*args, **kwargs):
        raise service.requests.Timeout()

    monkeypatch.setattr(service.requests, "post", timeout)
    assert client.post(url, json=origin).status_code == 502
    assert client.post(url, json={"minutes": 24}).status_code == 200


@pytest.mark.parametrize("body", [
    {}, {"minutes": 0}, {"minutes": 241}, {"minutes": True}, {"minutes": 1.5},
    {"origin": {"lat": 0, "lon": 0}}, {"origin": [], "minutes": 1},
])
def test_invalid_arrival_request(body):
    assert make_client([]).post("/api/stations/A/arrival", json=body).status_code == 400


def test_ride_planner_is_live_only():
    client = make_client([feeds(DOWNTOWN)])
    assert b'id="ride-form"' in client.get("/").data
    assert b'id="ride-form"' not in client.get("/?replay=1").data
    assert client.get("/ride-info").status_code == 200
    assert client.post("/api/stations/A/arrival?replay=1", json={"minutes": 12}).status_code == 400
    assert client.post("/api/stations/unknown/arrival", json={"minutes": 12}).status_code == 404
    report = client.post("/api/stations/FULL/arrival", json={"minutes": 24}).get_json()
    assert report["forecast"] is None
    assert report["recommended"]["station_id"] == "A"

def test_arrival_horizon_selects_matching_model_and_returns_open_dock_percentage():
    artifacts = {}
    for horizon, risk in ((12, 0.10), (24, 0.60), (36, 0.90)):
        class HorizonArtifact(FakeArtifact):
            def __init__(self, horizon=horizon, risk=risk):
                super().__init__()
                self.horizon_minutes = horizon
                self.risk = risk

            def predict_proba(self, features):
                p = np.full(len(features), self.risk)
                return np.column_stack([1 - p, p])

        artifacts[horizon] = HorizonArtifact()

    app = create_app(fetch=lambda: feeds(DOWNTOWN), clock=lambda: NOW, artifact=artifacts)
    app.config["TESTING"] = True
    client = app.test_client()

    expected = {12: 90, 24: 40, 36: 10}
    for horizon, percent in expected.items():
        body = client.get(f"/api/stations/A/prediction?horizon={horizon}").get_json()
        assert body["horizon_minutes"] == horizon
        assert body["forecast"]["availability_percent"] == percent
        assert body["forecast"]["availability_probability"] == pytest.approx(percent / 100)


def test_invalid_arrival_horizon_is_rejected():
    app = create_app(fetch=lambda: feeds(DOWNTOWN), clock=lambda: NOW, artifact=FakeArtifact())
    app.config["TESTING"] = True
    assert app.test_client().get("/api/stations/A/prediction?horizon=30").status_code == 400


def test_packaged_models_match_live_ride_times_and_original_replay():
    """Verify the shipped models, including their separate replay behaviour."""
    client = create_app(fetch=lambda: feeds(DOWNTOWN), clock=lambda: NOW).test_client()
    assert client.get("/health").get_json()["supported_horizons"] == [12, 24, 36]
    for minutes, horizon in [(10, 12), (21, 24), (32, 36)]:
        result = client.post("/api/stations/A/arrival", json={"minutes": minutes}).get_json()
        direct = client.get(f"/api/stations/A/prediction?horizon={horizon}").get_json()
        assert result["horizon_minutes"] == horizon
        assert result["arrival"]["matched"]
        assert result["forecast"]["probability_calibrated"]
        assert result["forecast"] == direct["forecast"]

    replay = "/api/stations/7002/prediction?replay=1"
    original = client.get(replay).get_json()
    assert original["replay_model"] == "original"
    assert original["forecast"]["risk"] == "high"
    assert original["recommended"]["station_id"] == "7419"
    current = client.get(replay + "&horizon=24").get_json()
    assert current["forecast"]["availability_percent"] == 91
    assert current["forecast"]["risk"] == "low"


def test_live_map_waits_for_ride_time_and_scores_only_one_model(monkeypatch):
    calls = []
    predict = service.predict_risk

    def record(model, frame):
        calls.append(model["horizon_minutes"])
        return predict(model, frame)

    monkeypatch.setattr(service, "predict_risk", record)
    client = create_app(fetch=lambda: feeds(DOWNTOWN), clock=lambda: NOW).test_client()
    stations = client.get("/api/stations?current=1").get_json()["stations"]
    assert calls == []
    assert all(s["risk"] is None for s in stations)
    assert stations[0]["directions_url"].startswith("https://www.google.com/maps/dir/")
    for ride, expected in [(9, 12), (22, 24), (32, 36)]:
        calls.clear()
        report = client.post("/api/stations/A/arrival", json={"minutes": ride}).get_json()
        assert calls == [expected]
        assert report["arrival"]["matched"]
        assert "outlooks" not in report
