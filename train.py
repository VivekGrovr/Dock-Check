"""Train candidate models, compare them with the two-dock rule, and save the one that wins on validation."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from features import CATEGORY_COLUMNS, CONTEXT_COLUMNS, NUMERIC_COLUMNS, STATION_COLUMNS, build_features
from predict import ARTIFACT_PATH, RULE_MAX_DOCKS
from prepare_data import HORIZONS_MINUTES, PAIRS_PATH

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
METRICS_PATH = ARTIFACT_DIR / "multi_horizon_metrics.json"
MIN_PRECISION_TARGET = 0.20


def build_pipeline():
    """Baseline: logistic regression on the station's own counts plus time of day."""
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ("time", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
    ])
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def build_boosted_pipeline():
    """Gradient-boosted trees with neighbourhood, location and a learned per-station tendency to fill.

    TargetEncoder cross-fits during training, so a station's encoding never uses its own label row.
    """
    preprocess = ColumnTransformer([
        ("station", TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=0), STATION_COLUMNS),
        ("numbers", "passthrough", NUMERIC_COLUMNS + CONTEXT_COLUMNS),
    ])
    model = HistGradientBoostingClassifier(
        class_weight="balanced", learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200,
        max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


CANDIDATES = {"logistic": build_pipeline, "boosted": build_boosted_pipeline}


def choose_threshold(y_true, probability, min_precision):
    """Highest-recall threshold whose precision is at least min_precision, or None."""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    ok = precision[:-1] >= min_precision
    if not ok.any():
        return None
    candidates = np.where(ok)[0]
    best = candidates[np.argmax(recall[:-1][candidates])]
    return float(thresholds[best])


def choose_model(validation_results):
    """Pick the model that catches the most shortages on validation; average precision breaks ties."""
    usable = {name: r for name, r in validation_results.items() if r is not None}
    if not usable:
        return None
    return max(usable, key=lambda name: (round(usable[name]["recall"], 4), usable[name]["average_precision"]))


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


def train_horizon(horizon):
    pairs_path = PAIRS_PATH.with_name(f"pairs_{horizon}.parquet")
    if not pairs_path.exists():
        raise FileNotFoundError(f"{pairs_path} not found. Run prepare_data.py first.")

    pairs = pd.read_parquet(pairs_path)
    X_train, y_train, _ = load_split(pairs, "train")
    X_val, y_val, val_rows = load_split(pairs, "validation")
    X_test, y_test, test_rows = load_split(pairs, "test")
    print(f"\\n=== {horizon}-minute horizon ===")
    print("train/validation/test rows:", len(y_train), len(y_val), len(y_test))

    # Use the first half of validation to calibrate probabilities and the later half
    # to choose the alert threshold. The final test week remains untouched.
    val_days = pd.to_datetime(val_rows["observed_at"], utc=True).dt.day
    calibration_mask = val_days <= 21
    threshold_mask = val_days >= 22
    if not calibration_mask.any() or not threshold_mask.any():
        raise ValueError("Validation data must cover both calibration (days 19-21) and threshold selection (days 22-24).")
    val_rule = val_rows.loc[threshold_mask, "num_docks_available"].to_numpy() <= RULE_MAX_DOCKS
    rule_val_precision = alert_metrics(y_val[threshold_mask], val_rule)["precision"]

    fitted, calibrators, thresholds, validation = {}, {}, {}, {}
    for name, build in CANDIDATES.items():
        pipeline = build().fit(X_train, y_train)
        raw_val_probability = pipeline.predict_proba(X_val)[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(
            raw_val_probability[calibration_mask], y_val[calibration_mask]
        )
        calibrated_val_probability = calibrator.predict(raw_val_probability)
        target_precision = max(rule_val_precision, MIN_PRECISION_TARGET)
        threshold = choose_threshold(
            y_val[threshold_mask], calibrated_val_probability[threshold_mask], target_precision
        )
        if threshold is None and target_precision > rule_val_precision:
            threshold = choose_threshold(
                y_val[threshold_mask], calibrated_val_probability[threshold_mask], rule_val_precision
            )
        fitted[name], calibrators[name], thresholds[name] = pipeline, calibrator, threshold
        validation[name] = None if threshold is None else {
            **alert_metrics(y_val[threshold_mask], calibrated_val_probability[threshold_mask] >= threshold),
            "average_precision": float(average_precision_score(y_val[threshold_mask], calibrated_val_probability[threshold_mask])),
            "brier_score": float(brier_score_loss(y_val[threshold_mask], calibrated_val_probability[threshold_mask])),
            "requested_precision_floor": float(target_precision),
        }
        print(name, "validation:", {k: round(v, 4) for k, v in (validation[name] or {}).items()
                                    if k in ("precision", "recall", "average_precision", "brier_score")})

    chosen = choose_model(validation)
    print("chosen on validation:", chosen)

    test_rule = test_rows["num_docks_available"].to_numpy() <= RULE_MAX_DOCKS
    metrics = {
        "horizon_minutes": horizon,
        "test_rows": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "test_base_rate": float(y_test.mean()),
        "chosen_model": chosen,
        "rule": alert_metrics(y_test, test_rule),
        "dock_count_average_precision": float(average_precision_score(y_test, -test_rows["num_docks_available"])),
        "models": {},
        "validation": validation,
    }
    for name, pipeline in fitted.items():
        raw_probability = pipeline.predict_proba(X_test)[:, 1]
        probability = calibrators[name].predict(raw_probability)
        entry = {
            "threshold": thresholds[name],
            "average_precision": float(average_precision_score(y_test, probability)),
            "brier_score": float(brier_score_loss(y_test, probability)),
            "probability_calibrated": True,
            "calibration_method": "isotonic; fitted on validation days 19-21",
        }
        if thresholds[name] is not None:
            entry.update(alert_metrics(y_test, probability >= thresholds[name]))
        metrics["models"][name] = entry

    artifact_path = ARTIFACT_DIR / f"dock_risk_{horizon}.joblib"
    selected_name = chosen or "logistic"
    artifact = {
        "pipeline": fitted[selected_name],
        "calibrator": calibrators[selected_name],
        "threshold": thresholds[selected_name] if chosen else None,
        "model_name": chosen or "rule",
        "horizon_minutes": horizon,
        "probability_calibrated": True,
    }
    joblib.dump(artifact, artifact_path)
    print(json.dumps({"chosen_model": chosen, "rule": metrics["rule"], "models": metrics["models"]}, indent=2))
    return metrics


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    all_metrics = {}
    for horizon in HORIZONS_MINUTES:
        all_metrics[str(horizon)] = train_horizon(horizon)
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2))
    print(f"\\nSaved multi-horizon metrics to {METRICS_PATH}")



if __name__ == "__main__":
    sys.exit(main())
