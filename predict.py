"""Load the trained artifact and score station observations."""

import sys
from pathlib import Path

import joblib
import pandas as pd

from features import build_features

ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "dock_risk.joblib"
RULE_MAX_DOCKS = 2


def load_artifact(path=ARTIFACT_PATH):
    return joblib.load(path)


def predict_risk(artifact, rows):
    probability = artifact["pipeline"].predict_proba(build_features(rows))[:, 1]
    if artifact["threshold"] is None:
        alert = rows["num_docks_available"].to_numpy() <= RULE_MAX_DOCKS
    else:
        alert = probability >= artifact["threshold"]
    return pd.DataFrame({"probability": probability, "alert": alert.astype(bool)})


def main():
    artifact = load_artifact()
    sample = pd.DataFrame({
        "observed_at": [pd.Timestamp.now(tz="UTC")],
        "num_docks_available": [3], "num_bikes_available": [16], "capacity": [19], "dock_trend": [-4.0],
    })
    result = predict_risk(artifact, sample).iloc[0]
    print(f"Sample station: 3 empty docks, lost 4 docks since last poll")
    print(f"Shortage risk in {artifact['horizon_minutes']} min: {result['probability']:.1%} | alert: {result['alert']}")


if __name__ == "__main__":
    sys.exit(main())
