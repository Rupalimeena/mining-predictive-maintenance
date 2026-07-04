"""
Feature Engineering for Predictive Maintenance
------------------------------------------------
Transforms raw daily sensor readings into features that capture
DEGRADATION TRENDS rather than just point-in-time values, since
early failure signals show up as rate-of-change, not absolute level.
"""

import pandas as pd
import numpy as np


def add_rolling_features(df, windows=(3, 7, 14)):
    df = df.sort_values(["unit_id", "date"]).copy()
    grouped = df.groupby("unit_id")

    for w in windows:
        df[f"vibration_roll_mean_{w}d"] = grouped["vibration_mm_s"].transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
        df[f"temperature_roll_mean_{w}d"] = grouped["temperature_c"].transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
        df[f"pressure_roll_mean_{w}d"] = grouped["oil_pressure_psi"].transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )

    # Rate of change (slope proxies) over last 7 days
    df["vibration_delta_7d"] = grouped["vibration_mm_s"].transform(
        lambda s: s - s.shift(7)
    )
    df["temperature_delta_7d"] = grouped["temperature_c"].transform(
        lambda s: s - s.shift(7)
    )
    df["pressure_delta_7d"] = grouped["oil_pressure_psi"].transform(
        lambda s: s - s.shift(7)
    )

    # Fill early-window NaNs (from shift/rolling at series start) with 0
    delta_cols = ["vibration_delta_7d", "temperature_delta_7d", "pressure_delta_7d"]
    df[delta_cols] = df[delta_cols].fillna(0)

    return df


def build_feature_table(raw_csv_path, out_csv_path):
    df = pd.read_csv(raw_csv_path, parse_dates=["date"])
    df = add_rolling_features(df)

    # one-hot encode equipment type for modeling
    df = pd.get_dummies(df, columns=["equipment_type"], prefix="equip")

    df.to_csv(out_csv_path, index=False)
    return df


if __name__ == "__main__":
    df = build_feature_table(
        "/home/claude/mining-predictive-maintenance/data/fleet_sensor_data.csv",
        "/home/claude/mining-predictive-maintenance/data/fleet_features.csv",
    )
    print(f"Feature table shape: {df.shape}")
    print("Columns:", list(df.columns))
