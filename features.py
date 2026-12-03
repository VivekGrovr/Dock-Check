"""Feature calculations shared by training and live serving."""

from zoneinfo import ZoneInfo

import pandas as pd

TORONTO = ZoneInfo("America/Toronto")
NUMERIC_COLUMNS = ["num_docks_available", "num_bikes_available", "capacity", "dock_share", "dock_trend"]
CATEGORY_COLUMNS = ["hour", "weekday"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORY_COLUMNS


def build_features(rows):
    """rows needs observed_at (UTC), num_docks_available, num_bikes_available, capacity, dock_trend."""
    local_time = pd.to_datetime(rows["observed_at"], utc=True).dt.tz_convert(TORONTO)
    features = pd.DataFrame({
        "num_docks_available": rows["num_docks_available"].astype(float),
        "num_bikes_available": rows["num_bikes_available"].astype(float),
        "capacity": rows["capacity"].astype(float),
        "dock_share": rows["num_docks_available"].astype(float) / rows["capacity"].astype(float),
        "dock_trend": rows["dock_trend"].astype(float),
        "hour": local_time.dt.hour.astype(str),
        "weekday": local_time.dt.day_of_week.astype(str),
    })
    return features.reset_index(drop=True)[FEATURE_COLUMNS]
