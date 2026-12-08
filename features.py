"""Feature calculations shared by training and live serving."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import BallTree

TORONTO = ZoneInfo("America/Toronto")
EARTH_RADIUS_M = 6_371_000
NEIGHBOR_RADIUS_M = 500

NUMERIC_COLUMNS = ["num_docks_available", "num_bikes_available", "capacity", "dock_share", "dock_trend"]
CATEGORY_COLUMNS = ["hour", "weekday"]
CONTEXT_COLUMNS = ["lat", "lon", "nearby_fullness", "nearby_full", "hour_num", "weekday_num"]
STATION_COLUMNS = ["station_id"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORY_COLUMNS + CONTEXT_COLUMNS + STATION_COLUMNS


def add_neighbor_features(frame, time_column):
    """Add how packed the other stations within 500 m are at the same moment.

    nearby_fullness: mean share of docks taken at those stations (NaN if none nearby).
    nearby_full: how many of them have no empty docks.
    """
    frame = frame.copy()
    coords = frame.groupby("station_id")[["lat", "lon"]].first().dropna()
    if coords.empty:
        frame["nearby_fullness"], frame["nearby_full"] = np.nan, 0.0
        return frame
    stations = coords.index.to_numpy()
    tree = BallTree(np.radians(coords[["lat", "lon"]].to_numpy()), metric="haversine")
    neighbours = tree.query_radius(np.radians(coords[["lat", "lon"]].to_numpy()), r=NEIGHBOR_RADIUS_M / EARTH_RADIUS_M)
    rows = np.repeat(np.arange(len(stations)), [len(n) for n in neighbours])
    cols = np.concatenate(neighbours)
    keep = rows != cols
    adjacency = sparse.csr_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(len(stations),) * 2)

    usable = frame[frame["station_id"].isin(stations) & (frame["capacity"] > 0)]
    fullness = ((usable["capacity"] - usable["num_docks_available"]) / usable["capacity"]).clip(0, 1)
    grid = pd.DataFrame({"t": usable[time_column], "s": usable["station_id"], "f": fullness}) \
        .pivot_table(index="t", columns="s", values="f", aggfunc="last").reindex(columns=stations)
    values = grid.to_numpy(dtype=float)
    present = ~np.isnan(values)
    filled = np.nan_to_num(values)
    count = (adjacency @ present.T.astype(float)).T
    total = (adjacency @ filled.T).T
    full = (adjacency @ ((filled >= 1) & present).T.astype(float)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / count, np.nan)

    lookup = pd.DataFrame({
        time_column: np.repeat(grid.index.to_numpy(), len(stations)),
        "station_id": np.tile(stations, len(grid.index)),
        "nearby_fullness": mean.ravel(),
        "nearby_full": full.ravel(),
    })
    frame = frame.drop(columns=["nearby_fullness", "nearby_full"], errors="ignore")
    out = frame.merge(lookup, on=[time_column, "station_id"], how="left")
    out["nearby_full"] = out["nearby_full"].fillna(0.0)
    return out


def build_features(rows):
    """rows need observed_at (UTC), station_id, lat, lon, num_docks_available, num_bikes_available,
    capacity, dock_trend, nearby_fullness and nearby_full."""
    local_time = pd.to_datetime(rows["observed_at"], utc=True).dt.tz_convert(TORONTO)
    features = pd.DataFrame({
        "num_docks_available": rows["num_docks_available"].astype(float),
        "num_bikes_available": rows["num_bikes_available"].astype(float),
        "capacity": rows["capacity"].astype(float),
        "dock_share": rows["num_docks_available"].astype(float) / rows["capacity"].astype(float),
        "dock_trend": rows["dock_trend"].astype(float),
        "hour": local_time.dt.hour.astype(str),
        "weekday": local_time.dt.day_of_week.astype(str),
        "lat": rows["lat"].astype(float),
        "lon": rows["lon"].astype(float),
        "nearby_fullness": rows["nearby_fullness"].astype(float),
        "nearby_full": rows["nearby_full"].astype(float),
        "hour_num": local_time.dt.hour.astype(float),
        "weekday_num": local_time.dt.day_of_week.astype(float),
        "station_id": rows["station_id"].astype(str),
    })
    return features.reset_index(drop=True)[FEATURE_COLUMNS]
