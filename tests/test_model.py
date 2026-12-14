import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, add_neighbor_features, build_features
from train import build_boosted_pipeline, build_pipeline, choose_model, choose_threshold
from predict import predict_risk, select_artifact


def context_columns(n):
    return {"station_id": [f"S{i % 7}" for i in range(n)], "lat": [43.65] * n, "lon": [-79.38] * n,
            "nearby_fullness": [0.5] * n, "nearby_full": [1.0] * n}


def test_toronto_hour_follows_daylight_saving():
    rows = pd.DataFrame({
        "observed_at": pd.to_datetime(["2026-10-15 16:00", "2026-12-02 17:00"], utc=True),
        "num_docks_available": [5, 5], "num_bikes_available": [10, 10],
        "capacity": [15, 15], "dock_trend": [0.0, 0.0], **context_columns(2),
    })
    features = build_features(rows)
    assert list(features["hour"]) == ["12", "12"]          # EDT (UTC-4) then EST (UTC-5)
    assert list(features["weekday"]) == ["3", "2"]         # Thursday, Wednesday


def test_historical_and_live_rows_give_identical_features():
    historical = pd.DataFrame({
        "committed_at_utc": pd.to_datetime(["2026-10-15 16:00"], utc=True),
        "num_docks_available": [4], "num_bikes_available": [11], "capacity": [15], "dock_trend": [-2.0], **context_columns(1),
    }).rename(columns={"committed_at_utc": "observed_at"})
    live = pd.DataFrame({
        "observed_at": [pd.Timestamp(1792080000, unit="s", tz="UTC")],
        "num_docks_available": [4], "num_bikes_available": [11], "capacity": [15], "dock_trend": [-2.0], **context_columns(1),
    })
    pd.testing.assert_frame_equal(build_features(historical), build_features(live))
    assert list(build_features(live).columns) == FEATURE_COLUMNS
    assert build_features(live)["dock_share"].iloc[0] == 4 / 15


def test_choose_threshold_maximizes_recall_with_precision_floor():
    y = np.array([1, 1, 0, 1, 0, 0])
    prob = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    # threshold 0.6 -> precision 3/4, recall 1.0; threshold 0.8 -> precision 1.0, recall 2/3
    assert choose_threshold(y, prob, min_precision=0.75) == 0.6
    assert choose_threshold(y, prob, min_precision=0.9) == 0.8
    assert choose_threshold(y, prob, min_precision=1.01) is None


def test_pipeline_trains_and_predicts_probabilities():
    rng = np.random.default_rng(0)
    n = 400
    docks = rng.integers(1, 20, n)
    rows = pd.DataFrame({
        "observed_at": pd.Timestamp("2026-10-10", tz="UTC") + pd.to_timedelta(rng.integers(0, 10_000, n), unit="min"),
        "num_docks_available": docks, "num_bikes_available": 20 - docks,
        "capacity": 20, "dock_trend": rng.normal(0, 2, n), **context_columns(n),
    })
    y = (docks <= 3).astype(int)
    pipeline = build_pipeline().fit(build_features(rows), y)
    artifact = {"pipeline": pipeline, "threshold": 0.5, "horizon_minutes": 24}
    result = predict_risk(artifact, rows.iloc[:3])
    assert result["probability"].between(0, 1).all()
    assert set(result["alert"].unique()) <= {True, False}


def test_neighbor_features_use_only_nearby_stations_at_the_same_time():
    t0, t1 = pd.Timestamp("2026-10-05 12:00", tz="UTC"), pd.Timestamp("2026-10-05 12:12", tz="UTC")
    frame = pd.DataFrame({
        "station_id": ["A", "B", "C", "A", "B", "C"],
        "observed_at": [t0, t0, t0, t1, t1, t1],
        "lat": [43.6500, 43.6509, 43.7000] * 2,       # A-B about 100 m apart, C about 5.5 km away
        "lon": [-79.3800, -79.3800, -79.3800] * 2,
        "num_docks_available": [5, 0, 3, 5, 8, 3],
        "capacity": [10, 10, 10, 10, 10, 10],
    })
    out = add_neighbor_features(frame, "observed_at").set_index(["station_id", "observed_at"])
    assert out.loc[("A", t0), "nearby_fullness"] == 1.0 and out.loc[("A", t0), "nearby_full"] == 1
    assert out.loc[("A", t1), "nearby_fullness"] == 0.2 and out.loc[("A", t1), "nearby_full"] == 0
    assert out.loc[("B", t0), "nearby_fullness"] == 0.5
    assert np.isnan(out.loc[("C", t0), "nearby_fullness"]) and out.loc[("C", t0), "nearby_full"] == 0


def test_boosted_pipeline_learns_and_handles_unseen_stations():
    rng = np.random.default_rng(1)
    n = 3000
    docks = rng.integers(1, 20, n)
    rows = pd.DataFrame({
        "observed_at": pd.Timestamp("2026-10-10", tz="UTC") + pd.to_timedelta(rng.integers(0, 10_000, n), unit="min"),
        "num_docks_available": docks, "num_bikes_available": 20 - docks,
        "capacity": 20, "dock_trend": rng.normal(0, 2, n), **context_columns(n),
    })
    y = (docks <= 3).astype(int)
    pipeline = build_boosted_pipeline().fit(build_features(rows), y)
    unseen = rows.iloc[:2].assign(station_id="NEW")
    probability = pipeline.predict_proba(build_features(unseen))[:, 1]
    assert ((probability >= 0) & (probability <= 1)).all()
    assert pipeline.predict_proba(build_features(rows))[:, 1][y == 1].mean() > 0.5


def test_choose_model_prefers_recall_then_average_precision():
    results = {
        "logistic": {"recall": 0.80, "average_precision": 0.14},
        "boosted": {"recall": 0.86, "average_precision": 0.12},
    }
    assert choose_model(results) == "boosted"
    results["boosted"]["recall"] = 0.80
    assert choose_model(results) == "logistic"
    assert choose_model({"logistic": None, "boosted": None}) is None


def test_predict_risk_returns_complementary_open_dock_probability():
    rng = np.random.default_rng(12)
    n = 120
    docks = rng.integers(1, 20, n)
    rows = pd.DataFrame({
        "observed_at": pd.Timestamp("2026-10-10", tz="UTC") + pd.to_timedelta(rng.integers(0, 1000, n), unit="min"),
        "num_docks_available": docks, "num_bikes_available": 20 - docks,
        "capacity": 20, "dock_trend": rng.normal(0, 2, n), **context_columns(n),
    })
    y = (docks <= 3).astype(int)
    pipeline = build_pipeline().fit(build_features(rows), y)
    artifact = {"pipeline": pipeline, "threshold": 0.5, "horizon_minutes": 12}
    result = predict_risk(artifact, rows.iloc[:10])
    assert np.allclose(result["availability_probability"], 1 - result["probability"])
    assert result["availability_probability"].between(0, 1).all()


def test_select_artifact_uses_requested_horizon_and_rejects_unknown():
    artifacts = {12: {"horizon_minutes": 12}, 24: {"horizon_minutes": 24}, 36: {"horizon_minutes": 36}}
    assert select_artifact(artifacts, 12)["horizon_minutes"] == 12
    assert select_artifact(artifacts, 24)["horizon_minutes"] == 24
    assert select_artifact(artifacts, 36)["horizon_minutes"] == 36
    import pytest
    with pytest.raises(ValueError):
        select_artifact(artifacts, 30)
