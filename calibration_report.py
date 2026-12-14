
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import brier_score_loss
from features import build_features

OUTPUT_DIR = Path("artifacts/calibration_charts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for horizon in (12, 24, 36):
    print(f"\nChecking {horizon}-minute horizon...")

    pairs = pd.read_parquet(f"data/pairs_{horizon}.parquet")
    test = pairs[pairs["split"] == "test"].copy()
    test = test.rename(columns={"committed_at_utc": "observed_at"})

    X_test = build_features(test)
    y_test = test["label"].to_numpy()

    artifact = joblib.load(f"artifacts/dock_risk_{horizon}.joblib")

    raw_probability = artifact["pipeline"].predict_proba(X_test)[:, 1]
    probabilities = artifact["calibrator"].predict(raw_probability)

    bins = pd.qcut(
        probabilities,
        q=10,
        duplicates="drop"
    )

    report = pd.DataFrame({
        "predicted": probabilities,
        "actual": y_test,
        "bin": bins
    })

    calibration = report.groupby("bin", observed=True).agg(
        predicted_mean=("predicted", "mean"),
        actual_mean=("actual", "mean"),
        observations=("actual", "size")
    )

    brier = brier_score_loss(y_test, probabilities)

    print(f"Actual shortage rate: {y_test.mean():.4%}")
    print(f"Mean predicted risk: {probabilities.mean():.4%}")
    print(f"Brier score: {brier:.6f}")
    print("\nCalibration table:")
    print(calibration.to_string())

    max_axis = max(
        calibration["predicted_mean"].max(),
        calibration["actual_mean"].max()
    ) * 1.15

    plt.figure(figsize=(8, 6))
    plt.plot(
        [0, max_axis],
        [0, max_axis],
        linestyle="--",
        label="Perfect calibration"
    )
    
    plt.plot(
        calibration["predicted_mean"],
        calibration["actual_mean"],
        marker="o",
        label="Model"
    )

    plt.xlabel("Mean predicted shortage probability")
    plt.ylabel("Observed shortage frequency")
    plt.title(f"{horizon}-Minute Model Calibration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_file = OUTPUT_DIR / f"calibration_{horizon}min.png"
    plt.savefig(output_file, dpi=200)
    plt.close()

    print(f"Chart saved: {output_file}")

print("\nAll three calibration charts generated successfully.")
