"""Turn raw Toronto station snapshots into labeled (now -> ~24 min later) pairs."""

import sys
from pathlib import Path

import pandas as pd

from features import add_neighbor_features

HORIZON_MINUTES = 24
HORIZONS_MINUTES = (12, 24, 36)
WINDOW_MINUTES = 3
TREND_MIN_MINUTES = 6
TREND_MAX_MINUTES = 18

ARCHIVE_URL = "https://storage.googleapis.com/bike-sharing-history/toronto/bike-share-toronto/2026/Oct.parquet"
RAW_PATH = Path("data/toronto_2026_oct.parquet")
PAIRS_PATH = Path("data/pairs.parquet")

COLUMNS = [
    "station_id", "committed_at_utc", "num_docks_available", "num_bikes_available",
    "capacity", "is_installed", "is_returning",
]


def load_snapshots(path=RAW_PATH):
    if not Path(path).exists():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pd.read_parquet(ARCHIVE_URL).to_parquet(path)
    df = pd.read_parquet(path).rename(columns={"latitude": "lat", "longitude": "lon"})
    return df[COLUMNS + [c for c in ["lat", "lon", "name"] if c in df.columns]]


def clean_snapshots(df):
    df = df.dropna(subset=COLUMNS).copy()
    df["committed_at_utc"] = pd.to_datetime(df["committed_at_utc"], utc=True)
    df = df.drop_duplicates(subset=["station_id", "committed_at_utc"], keep="last")
    return df.sort_values(["station_id", "committed_at_utc"]).reset_index(drop=True)


def add_dock_trend(df):
    previous_time = df.groupby("station_id")["committed_at_utc"].shift(1)
    previous_docks = df.groupby("station_id")["num_docks_available"].shift(1)
    gap = (df["committed_at_utc"] - previous_time).dt.total_seconds() / 60
    usable = gap.between(TREND_MIN_MINUTES, TREND_MAX_MINUTES)
    df["dock_trend"] = (df["num_docks_available"] - previous_docks).where(usable, 0).astype(float)
    return df


def assign_split(timestamp):
    day = timestamp.day
    if day <= 18:
        return "train"
    if day <= 24:
        return "validation"
    return "test"


def build_pairs(df, horizon_minutes=HORIZON_MINUTES):
    df = add_dock_trend(clean_snapshots(df))
    # Neighbourhood features use every station in the snapshot, including full and closed ones.
    df = add_neighbor_features(df, "committed_at_utc")

    start = df[
        df["is_installed"].astype(bool)
        & df["is_returning"].astype(bool)
        & (df["capacity"] > 0)
        & (df["num_docks_available"] > 0)
        & (df["num_bikes_available"] >= 0)
    ].copy()
    start["target_time"] = start["committed_at_utc"] + pd.Timedelta(minutes=horizon_minutes)

    future = df[["station_id", "committed_at_utc", "num_docks_available", "capacity",
                 "is_installed", "is_returning"]].rename(columns={
        "committed_at_utc": "future_time",
        "num_docks_available": "future_docks",
        "capacity": "future_capacity",
        "is_installed": "future_installed",
        "is_returning": "future_returning",
    })

    # merge_asof "nearest" keeps the earlier row on an exact tie.
    pairs = pd.merge_asof(
        start.sort_values("target_time"),
        future.sort_values("future_time"),
        left_on="target_time",
        right_on="future_time",
        by="station_id",
        direction="nearest",
        tolerance=pd.Timedelta(minutes=WINDOW_MINUTES),
    )

    valid_future = (
        pairs["future_time"].notna()
        & (pairs["future_docks"] >= 0)
        & (pairs["future_capacity"] > 0)
        & pairs["future_installed"].astype("boolean").fillna(False).astype(bool)
        & pairs["future_returning"].astype("boolean").fillna(False).astype(bool)
    )
    pairs = pairs[valid_future].copy()
    pairs["label"] = (pairs["future_docks"] == 0).astype(int)

    pairs["split"] = pairs["committed_at_utc"].map(assign_split)
    future_split = pairs["future_time"].map(assign_split)
    pairs = pairs[pairs["split"] == future_split]
    return pairs.sort_values(["station_id", "committed_at_utc"]).reset_index(drop=True)


def main():
    raw = load_snapshots()
    print("raw rows:", len(raw), "| stations:", raw["station_id"].nunique(),
          "| snapshots:", raw["committed_at_utc"].nunique())
    for horizon in HORIZONS_MINUTES:
        pairs = build_pairs(raw, horizon_minutes=horizon)
        path = PAIRS_PATH.with_name(f"pairs_{horizon}.parquet")
        pairs.to_parquet(path)
        summary = pairs.groupby("split")["label"].agg(rows="size", positives="sum", rate="mean")
        print(f"\\n{horizon}-minute horizon")
        print(summary)
        print("total pairs:", len(pairs), "| positives:", int(pairs["label"].sum()),
              f"| rate: {pairs['label'].mean():.4f}")


if __name__ == "__main__":
    sys.exit(main())
