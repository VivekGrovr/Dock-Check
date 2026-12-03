import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, build_features
from train import build_pipeline, choose_threshold
from predict import predict_risk


def test_toronto_hour_follows_daylight_saving():
    rows = pd.DataFrame({
        "observed_at": pd.to_datetime(["2026-10-15 16:00", "2026-12-02 17:00"], utc=True),
        "num_docks_available": [5, 5], "num_bikes_available": [10, 10],
        "capacity": [15, 15], "dock_trend": [0.0, 0.0],
    })
    features = build_features(rows)
    assert list(features["hour"]) == ["12", "12"]          # EDT (UTC-4) then EST (UTC-5)
    assert list(features["weekday"]) == ["3", "2"]         # Thursday, Wednesday


def test_historical_and_live_rows_give_identical_features():
    historical = pd.DataFrame({
        "committed_at_utc": pd.to_datetime(["2026-10-15 16:00"], utc=True),
        "num_docks_available": [4], "num_bikes_available": [11], "capacity": [15], "dock_trend": [-2.0],
    }).rename(columns={"committed_at_utc": "observed_at"})
    live = pd.DataFrame({
        "observed_at": [pd.Timestamp(1792080000, unit="s", tz="UTC")],
        "num_docks_available": [4], "num_bikes_available": [11], "capacity": [15], "dock_trend": [-2.0],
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
        "capacity": 20, "dock_trend": rng.normal(0, 2, n),
    })
    y = (docks <= 3).astype(int)
    pipeline = build_pipeline().fit(build_features(rows), y)
    artifact = {"pipeline": pipeline, "threshold": 0.5, "horizon_minutes": 24}
    result = predict_risk(artifact, rows.iloc[:3])
    assert result["probability"].between(0, 1).all()
    assert set(result["alert"].unique()) <= {True, False}
