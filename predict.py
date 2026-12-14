"""Load the trained artifact and score station observations."""

import sys
from pathlib import Path

import joblib
import pandas as pd

from features import build_features

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "dock_risk.joblib"
SUPPORTED_HORIZONS = (12, 24, 36)
ARTIFACT_DIR = Path(__file__).parent / "artifacts"
RULE_MAX_DOCKS = 2


def load_artifact(path=ARTIFACT_PATH):
    return joblib.load(path)


def load_artifacts():
    """Load the three arrival-time-specific model artifacts."""
    paths = {h: ARTIFACT_DIR / f"dock_risk_{h}.joblib" for h in SUPPORTED_HORIZONS}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing horizon model artifacts: " + ", ".join(missing) +
                                ". Run prepare_data.py and train.py.")
    models = {h: joblib.load(path) for h, path in paths.items()}
    for horizon, model in models.items():
        if model["horizon_minutes"] != horizon:
            raise ValueError(f"Wrong forecast horizon in {paths[horizon].name}")
    return models


def select_artifact(artifacts, horizon_minutes):
    horizon = int(horizon_minutes)
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(f"Unsupported horizon {horizon}; choose one of {SUPPORTED_HORIZONS}.")
    if isinstance(artifacts, dict) and horizon in artifacts:
        return artifacts[horizon]
    if isinstance(artifacts, dict) and "horizon_minutes" not in artifacts:
        raise ValueError("Missing model for this forecast horizon.")
    if int(artifacts["horizon_minutes"]) != horizon:
        raise ValueError("Model horizon does not match the request.")
    return artifacts


def predict_risk(artifact, rows):
    probability = artifact["pipeline"].predict_proba(build_features(rows))[:, 1]

    calibrator = (
        artifact.get("calibrator")
        if isinstance(artifact, dict)
        else getattr(artifact, "calibrator", None)
    )

    if calibrator is not None:
        probability = calibrator.predict(probability)

    if artifact["threshold"] is None:
        alert = rows["num_docks_available"].to_numpy() <= RULE_MAX_DOCKS
    else:
        alert = probability >= artifact["threshold"]

    return pd.DataFrame({
        "probability": probability,
        "availability_probability": 1.0 - probability,
        "alert": alert.astype(bool),
    })


def main():
    artifact = load_artifacts()[24]
    sample = pd.DataFrame({
        "observed_at": [pd.Timestamp.now(tz="UTC")],
        "num_docks_available": [3], "num_bikes_available": [16], "capacity": [19], "dock_trend": [-4.0],
        "station_id": ["7002"], "lat": [43.6673], "lon": [-79.3994], "nearby_fullness": [0.7], "nearby_full": [1.0],
    })
    result = predict_risk(artifact, sample).iloc[0]
    print(f"Model: {artifact.get('model_name', 'logistic')}")
    print("Sample station: 3 empty docks, lost 4 docks since last poll, neighbours 70% full")
    print(f"Estimated chance of an open dock in {artifact['horizon_minutes']} min: "
          f"{result['availability_probability']:.1%} | shortage alert: {result['alert']}")


if __name__ == "__main__":
    sys.exit(main())
