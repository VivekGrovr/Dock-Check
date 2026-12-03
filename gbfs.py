"""Fetch Bike Share Toronto's live GBFS v3 feeds and map them to the training columns."""

import pandas as pd
import requests

BASE_URL = "https://toronto.publicbikesystem.net/customer/gbfs/v3.0"
STATUS_URL = f"{BASE_URL}/station_status"
INFO_URL = f"{BASE_URL}/station_information"
TIMEOUT_SECONDS = 5


def fetch_feeds():
    status = requests.get(STATUS_URL, timeout=TIMEOUT_SECONDS)
    info = requests.get(INFO_URL, timeout=TIMEOUT_SECONDS)
    status.raise_for_status()
    info.raise_for_status()
    return status.json(), info.json()


def to_utc(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    if isinstance(value, (int, float)):
        return pd.Timestamp(value, unit="s", tz="UTC")
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def english_text(value):
    if isinstance(value, list):
        texts = {item.get("language"): item.get("text") for item in value}
        return texts.get("en") or next(iter(texts.values()), "")
    return value or ""


def parse_feeds(status_json, info_json):
    """Return (stations frame, feed time). v3 vehicle counts map to the archive's bikes field."""
    status = pd.DataFrame(status_json["data"]["stations"])
    info = pd.DataFrame(info_json["data"]["stations"])
    bikes_column = "num_vehicles_available" if "num_vehicles_available" in status else "num_bikes_available"

    status = pd.DataFrame({
        "station_id": status["station_id"].astype(str),
        "num_docks_available": pd.to_numeric(status["num_docks_available"], errors="coerce"),
        "num_bikes_available": pd.to_numeric(status[bikes_column], errors="coerce"),
        "is_installed": status["is_installed"].astype(bool),
        "is_returning": status["is_returning"].astype(bool),
        "last_reported": pd.to_datetime(status["last_reported"].map(to_utc), utc=True),
    })
    info = pd.DataFrame({
        "station_id": info["station_id"].astype(str),
        "name": info["name"].map(english_text).str.strip(),
        "lat": pd.to_numeric(info["lat"], errors="coerce"),
        "lon": pd.to_numeric(info["lon"], errors="coerce"),
        "capacity": pd.to_numeric(info["capacity"], errors="coerce"),
    })
    status = status.drop_duplicates("station_id", keep="last")
    info = info.drop_duplicates("station_id", keep="last")
    frame = status.merge(info, on="station_id", how="inner")
    frame = frame.dropna(subset=["num_docks_available", "num_bikes_available", "capacity", "lat", "lon"])
    feed_time = min(to_utc(status_json["last_updated"]), to_utc(info_json["last_updated"]))
    return frame.reset_index(drop=True), feed_time
