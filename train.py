"""Train the dock-shortage model, benchmark it against the two-dock rule, and save it."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORY_COLUMNS, NUMERIC_COLUMNS, build_features
from predict import ARTIFACT_PATH, RULE_MAX_DOCKS
from prepare_data import HORIZON_MINUTES, PAIRS_PATH

METRICS_PATH = Path("artifacts/metrics.json")


def build_pipeline():
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ("time", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
    ])
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def choose_threshold(y_true, probability, min_precision):
    """Highest-recall threshold whose precision is at least min_precision, or None."""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        return None
    candidates = np.where(ok)[0]
    best = candidates[np.argmax(recall[:-1][candidates])]
    return float(thresholds[best])


def alert_metrics(y_true, alert):
    tn, fp, fn, tp = confusion_matrix(y_true, alert, labels=[0, 1]).ravel()
    n = len(y_true)
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn), "true_negatives": int(tn),
        "false_alerts_per_100": 100 * fp / n,
        "missed_shortages_per_100": 100 * fn / n,
    }


def load_split(pairs, split):
    part = pairs[pairs["split"] == split].rename(columns={"committed_at_utc": "observed_at"})
    return build_features(part), part["label"].to_numpy(), part


def main():
    pairs = pd.read_parquet(PAIRS_PATH)
    X_train, y_train, _ = load_split(pairs, "train")
    X_val, y_val, val_rows = load_split(pairs, "validation")
    X_test, y_test, test_rows = load_split(pairs, "test")
    print("train/validation/test rows:", len(y_train), len(y_val), len(y_test))

    pipeline = build_pipeline().fit(X_train, y_train)

    val_rule = val_rows["num_docks_available"].to_numpy() <= RULE_MAX_DOCKS
    rule_val_precision = alert_metrics(y_val, val_rule)["precision"]
    val_probability = pipeline.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_probability, rule_val_precision)
    print(f"rule precision on validation: {rule_val_precision:.3f} | chosen threshold: {threshold}")

    # Test period is scored once, after every choice above was made on validation.
    test_probability = pipeline.predict_proba(X_test)[:, 1]
    test_rule = test_rows["num_docks_available"].to_numpy() <= RULE_MAX_DOCKS
    metrics = {
        "horizon_minutes": HORIZON_MINUTES,
        "test_rows": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "test_base_rate": float(y_test.mean()),
        "rule": alert_metrics(y_test, test_rule),
        "model_average_precision": float(average_precision_score(y_test, test_probability)),
        "dock_count_average_precision": float(average_precision_score(y_test, -test_rows["num_docks_available"])),
        "threshold": threshold,
    }
    if threshold is not None:
        metrics["model"] = alert_metrics(y_test, test_probability >= threshold)

    Path(ARTIFACT_PATH).parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "horizon_minutes": HORIZON_MINUTES}, ARTIFACT_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    sys.exit(main())
