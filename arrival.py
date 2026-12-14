"""Choose an existing dock model for a cyclist's arrival time."""

import math

import requests

from predict import SUPPORTED_HORIZONS

ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"


def target_horizon(minutes, feed_age_minutes):
    """Pick the closest forecast to arrival, breaking ties toward later times."""
    if minutes > max(SUPPORTED_HORIZONS):
        return None
    lead = minutes + max(0, feed_age_minutes)
    return min(SUPPORTED_HORIZONS, key=lambda h: (abs(h - lead), -h))


def valid_origin(origin):
    """Limit cycling requests to the greater Toronto area."""
    if not isinstance(origin, dict):
        return False
    lat, lon = origin.get("lat"), origin.get("lon")
    return (type(lat) in (int, float) and type(lon) in (int, float)
            and 43.3 <= lat <= 44.1 and -80.1 <= lon <= -78.7)


def cycling_minutes(origin, station, key):
    """Request only the cycling duration. Never persist the rider's location."""
    def waypoint(lat, lon):
        return {"location": {"latLng": {"latitude": lat, "longitude": lon}}}

    response = requests.post(
        ROUTES_URL,
        headers={"X-Goog-Api-Key": key, "X-Goog-FieldMask": "routes.duration"},
        json={
            "origin": waypoint(origin["lat"], origin["lon"]),
            "destination": waypoint(float(station["lat"]), float(station["lon"])),
            "travelMode": "BICYCLE",
        },
        timeout=(3, 6),
        allow_redirects=False,
    )
    response.raise_for_status()
    duration = response.json()["routes"][0]["duration"]
    if not isinstance(duration, str) or not duration.endswith("s"):
        raise ValueError("Missing cycling time")
    seconds = float(duration[:-1])
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid cycling time")
    return max(1, math.ceil(seconds / 60))
