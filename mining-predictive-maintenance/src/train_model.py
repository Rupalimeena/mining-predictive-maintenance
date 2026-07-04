"""
Predictive Maintenance Model Training
----------------------------------------
Trains a classifier to predict whether an equipment unit will fail
within the next 14 days, using rolling sensor features.

Uses a time-aware train/test split (by date, not random) since this
mimics how the model would actually be deployed: train on the past,
predict on the future.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    confusion_matrix
)
import joblib
import json

FEATURE_COLS = [
    "vibration_mm_s", "temperature_c", "oil_pressure_psi",
    "run_hours_since_maint", "load_cycles",
    "vibration_roll_mean_3d", "temperature_roll_mean_3d", "pressure_roll_mean_3d",
    "vibration_roll_mean_7d", "temperature_roll_mean_7d", "pressure_roll_mean_7d",
    "vibration_roll_mean_14d", "temperature_roll_mean_14d", "pressure_roll_mean_14d",
    "vibration_delta_7d", "temperature_delta_7d", "pressure_delta_7d",
    "equip_Conveyor", "equip_Crusher", "equip_Dragline", "equip_Haul Truck",
]

TARGET_COL = "fail_within_14d"


def time_based_split(df, split_date="2024-10-01"):
    train = df[df["date"] < split_date]
    test = df[df["date"] >= split_date]
    return train, test


def train_and_evaluate(feature_csv_path):
    df = pd.read_csv(feature_csv_path, parse_dates=["date"])

    train_df, test_df = time_based_split(df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred).tolist()

    feature_importance = dict(sorted(
        zip(FEATURE_COLS, model.feature_importances_),
        key=lambda x: -x[1]
    ))

    metrics = {
        "roc_auc": round(auc, 4),
        "precision_class1": round(report["1"]["precision"], 4),
        "recall_class1": round(report["1"]["recall"], 4),
        "f1_class1": round(report["1"]["f1-score"], 4),
        "confusion_matrix": cm,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "feature_importance": {k: round(v, 4) for k, v in feature_importance.items()},
    }

    print(json.dumps(metrics, indent=2))

    joblib.dump(model, "/home/claude/mining-predictive-maintenance/models/rf_model.joblib")
    with open("/home/claude/mining-predictive-maintenance/models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return model, metrics


if __name__ == "__main__":
    train_and_evaluate("/home/claude/mining-predictive-maintenance/data/fleet_features.csv")
