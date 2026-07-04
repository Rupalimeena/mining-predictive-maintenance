"""
Synthetic Data Generator: Mining Equipment Predictive Maintenance
-------------------------------------------------------------------
Simulates daily sensor + operational readings for a fleet of mining
equipment (haul trucks, crushers, draglines, conveyors), including
realistic degradation trends leading up to failure events.

This is synthetic data built to mimic real-world equipment telemetry
patterns described in mining reliability engineering literature
(bearing wear -> vibration increase, hydraulic wear -> pressure drop,
electrical/thermal stress -> temperature rise).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
N_UNITS = 30
START_DATE = datetime(2024, 1, 1)
N_DAYS = 365
EQUIPMENT_TYPES = ["Haul Truck", "Crusher", "Dragline", "Conveyor"]
FAILURE_MODES = ["Bearing Failure", "Hydraulic Failure", "Engine Overheat", "Electrical Fault"]

# Base operating characteristics per equipment type
EQUIP_PROFILES = {
    "Haul Truck":  {"base_vibration": 3.5, "base_temp": 78, "base_pressure": 145, "mtbf_days": 120},
    "Crusher":     {"base_vibration": 5.0, "base_temp": 85, "base_pressure": 160, "mtbf_days": 90},
    "Dragline":    {"base_vibration": 4.2, "base_temp": 80, "base_pressure": 150, "mtbf_days": 150},
    "Conveyor":    {"base_vibration": 2.8, "base_temp": 65, "base_pressure": 120, "mtbf_days": 100},
}


def generate_unit_timeseries(unit_id, equip_type, n_days=N_DAYS):
    """Generate a daily time series for one equipment unit, including
    one or more failure events with pre-failure degradation ramps."""
    profile = EQUIP_PROFILES[equip_type]
    dates = [START_DATE + timedelta(days=i) for i in range(n_days)]

    vibration = np.full(n_days, profile["base_vibration"], dtype=float)
    temperature = np.full(n_days, profile["base_temp"], dtype=float)
    pressure = np.full(n_days, profile["base_pressure"], dtype=float)
    run_hours_since_maint = np.zeros(n_days)
    load_cycles = np.random.poisson(35, n_days).astype(float)

    # add daily noise
    vibration += np.random.normal(0, 0.15, n_days)
    temperature += np.random.normal(0, 1.2, n_days)
    pressure += np.random.normal(0, 2.0, n_days)

    failure_flag = np.zeros(n_days, dtype=int)
    failure_type = [None] * n_days
    days_to_failure = np.full(n_days, np.nan)

    # simulate maintenance/failure cycles across the year
    mtbf = profile["mtbf_days"]
    cycle_start = 0
    rng = np.random.default_rng(hash((unit_id, equip_type)) % (2**32))

    while cycle_start < n_days:
        remaining = n_days - cycle_start
        cycle_len = int(rng.normal(mtbf, mtbf * 0.2))
        cycle_len = max(20, cycle_len)
        cycle_len = min(cycle_len, remaining)
        cycle_end = cycle_start + cycle_len

        # run_hours ramps up within this maintenance cycle
        run_hours_since_maint[cycle_start:cycle_end] = np.arange(cycle_len) * 18  # ~18 op-hours/day

        # Does this cycle end in a failure (vs. preventive maintenance)?
        will_fail = rng.random() < 0.65  # 65% of cycles end in unplanned failure

        if will_fail and cycle_end < n_days:
            ramp_len = min(21, cycle_len)  # 3-week pre-failure degradation window
            ramp_start = cycle_end - ramp_len
            severity = np.linspace(0, 1, ramp_len) ** 1.5

            vibration[ramp_start:cycle_end] += severity * rng.uniform(3.5, 6.0)
            temperature[ramp_start:cycle_end] += severity * rng.uniform(12, 22)
            pressure[ramp_start:cycle_end] -= severity * rng.uniform(15, 30)

            days_to_failure[ramp_start:cycle_end] = np.arange(ramp_len, 0, -1)

            failure_flag[cycle_end - 1] = 1
            f_type = rng.choice(FAILURE_MODES)
            failure_type[cycle_end - 1] = f_type

        cycle_start = cycle_end

    df = pd.DataFrame({
        "unit_id": unit_id,
        "equipment_type": equip_type,
        "date": dates,
        "vibration_mm_s": np.round(vibration, 2),
        "temperature_c": np.round(temperature, 1),
        "oil_pressure_psi": np.round(pressure, 1),
        "run_hours_since_maint": run_hours_since_maint,
        "load_cycles": load_cycles,
        "days_to_failure": days_to_failure,
        "failure_event": failure_flag,
        "failure_type": failure_type,
    })
    return df


def build_fleet_dataset():
    all_dfs = []
    unit_id_counter = 1
    for equip_type in EQUIPMENT_TYPES:
        n_of_type = N_UNITS // len(EQUIPMENT_TYPES)
        for _ in range(n_of_type):
            unit_id = f"{equip_type[:2].upper()}-{unit_id_counter:03d}"
            df = generate_unit_timeseries(unit_id, equip_type)
            all_dfs.append(df)
            unit_id_counter += 1

    fleet_df = pd.concat(all_dfs, ignore_index=True)

    # Create the "will fail in next 14 days" label used for classification
    fleet_df["fail_within_14d"] = (
        (fleet_df["days_to_failure"] <= 14) & (fleet_df["days_to_failure"].notna())
    ).astype(int)

    return fleet_df


if __name__ == "__main__":
    fleet_df = build_fleet_dataset()
    out_path = "/home/claude/mining-predictive-maintenance/data/fleet_sensor_data.csv"
    fleet_df.to_csv(out_path, index=False)
    print(f"Generated {len(fleet_df):,} rows across {fleet_df['unit_id'].nunique()} units")
    print(f"Failure events: {fleet_df['failure_event'].sum()}")
    print(f"Positive labels (fail_within_14d=1): {fleet_df['fail_within_14d'].sum()}")
    print(f"Saved to {out_path}")
    print("\nSample:")
    print(fleet_df.head())
