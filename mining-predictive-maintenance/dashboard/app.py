"""
Mining Fleet Predictive Maintenance Dashboard
------------------------------------------------
Streamlit dashboard for monitoring equipment health and failure risk
across a mining fleet (haul trucks, crushers, draglines, conveyors).
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import json
import os

st.set_page_config(
    page_title="Mining Fleet Predictive Maintenance",
    page_icon="⛏️",
    layout="wide",
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------
# DATA LOADING
# ----------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE, "data", "fleet_features.csv"), parse_dates=["date"])
    return df

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(BASE, "models", "rf_model.joblib"))
    with open(os.path.join(BASE, "models", "metrics.json")) as f:
        metrics = json.load(f)
    return model, metrics

df = load_data()
model, metrics = load_model()

FEATURE_COLS = [
    "vibration_mm_s", "temperature_c", "oil_pressure_psi",
    "run_hours_since_maint", "load_cycles",
    "vibration_roll_mean_3d", "temperature_roll_mean_3d", "pressure_roll_mean_3d",
    "vibration_roll_mean_7d", "temperature_roll_mean_7d", "pressure_roll_mean_7d",
    "vibration_roll_mean_14d", "temperature_roll_mean_14d", "pressure_roll_mean_14d",
    "vibration_delta_7d", "temperature_delta_7d", "pressure_delta_7d",
    "equip_Conveyor", "equip_Crusher", "equip_Dragline", "equip_Haul Truck",
]

# get equipment type back from one-hot for display
def get_equip_type(row):
    for t in ["Conveyor", "Crusher", "Dragline", "Haul Truck"]:
        if row.get(f"equip_{t}", 0) == 1:
            return t
    return "Unknown"

df["equipment_type_display"] = df.apply(get_equip_type, axis=1)

# ----------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------
st.sidebar.title("⛏️ Fleet Maintenance")
page = st.sidebar.radio("Navigate", ["Fleet Overview", "Unit Drill-Down", "Model Performance"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "Predictive maintenance analytics for a simulated mining equipment "
    "fleet (haul trucks, crushers, draglines, conveyors). Model predicts "
    "probability of failure within the next 14 days from sensor trends."
)

# latest snapshot per unit
latest = df.sort_values("date").groupby("unit_id").tail(1).copy()
latest["risk_proba"] = model.predict_proba(latest[FEATURE_COLS])[:, 1]

def risk_bucket(p):
    if p >= 0.5:
        return "🔴 High"
    elif p >= 0.2:
        return "🟡 Medium"
    else:
        return "🟢 Low"

latest["risk_level"] = latest["risk_proba"].apply(risk_bucket)

# ----------------------------------------------------------------
# PAGE 1: FLEET OVERVIEW
# ----------------------------------------------------------------
if page == "Fleet Overview":
    st.title("Fleet Health Overview")
    st.caption(f"Snapshot as of {latest['date'].max().date()}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Units", len(latest))
    c2.metric("High Risk", (latest["risk_level"] == "🔴 High").sum())
    c3.metric("Medium Risk", (latest["risk_level"] == "🟡 Medium").sum())
    c4.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")

    st.markdown("### Maintenance Priority Ranking")
    display_cols = ["unit_id", "equipment_type_display", "risk_level", "risk_proba",
                     "vibration_mm_s", "temperature_c", "oil_pressure_psi", "run_hours_since_maint"]
    ranked = latest.sort_values("risk_proba", ascending=False)[display_cols].reset_index(drop=True)
    ranked["risk_proba"] = (ranked["risk_proba"] * 100).round(1).astype(str) + "%"
    ranked.columns = ["Unit", "Type", "Risk", "Failure Prob (14d)", "Vibration (mm/s)",
                      "Temp (°C)", "Oil Pressure (psi)", "Hours Since Maint"]
    st.dataframe(ranked, use_container_width=True, hide_index=True)

    st.markdown("### Risk Distribution by Equipment Type")
    fig = px.box(latest, x="equipment_type_display", y="risk_proba", color="equipment_type_display",
                 labels={"equipment_type_display": "Equipment Type", "risk_proba": "Failure Probability (14d)"},
                 points="all")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    est_downtime_hours_saved = (latest["risk_level"] == "🔴 High").sum() * 48
    st.info(
        f"💡 **Estimated impact:** Proactively servicing the "
        f"{(latest['risk_level'] == '🔴 High').sum()} high-risk units flagged today "
        f"could avoid roughly {est_downtime_hours_saved} hours of unplanned downtime "
        f"(assuming ~48 hrs average unplanned repair time per failure)."
    )

# ----------------------------------------------------------------
# PAGE 2: UNIT DRILL-DOWN
# ----------------------------------------------------------------
elif page == "Unit Drill-Down":
    st.title("Equipment Unit Drill-Down")

    unit_id = st.selectbox("Select Unit", sorted(df["unit_id"].unique()))
    unit_df = df[df["unit_id"] == unit_id].sort_values("date")

    current_risk = latest[latest["unit_id"] == unit_id]["risk_proba"].values[0]
    current_level = latest[latest["unit_id"] == unit_id]["risk_level"].values[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Failure Risk (14d)", f"{current_risk*100:.1f}%")
    c2.metric("Risk Level", current_level)
    c3.metric("Equipment Type", unit_df["equipment_type_display"].iloc[0])

    st.markdown("### Sensor Trends")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=unit_df["date"], y=unit_df["vibration_mm_s"],
                              name="Vibration (mm/s)", line=dict(color="crimson")))
    fig.update_layout(yaxis_title="Vibration (mm/s)", height=280, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=unit_df["date"], y=unit_df["temperature_c"],
                                   name="Temperature (°C)", line=dict(color="darkorange")))
        fig2.update_layout(yaxis_title="Temperature (°C)", height=250, margin=dict(t=20))
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=unit_df["date"], y=unit_df["oil_pressure_psi"],
                                   name="Oil Pressure (psi)", line=dict(color="steelblue")))
        fig3.update_layout(yaxis_title="Oil Pressure (psi)", height=250, margin=dict(t=20))
        st.plotly_chart(fig3, use_container_width=True)

    failures = unit_df[unit_df["failure_event"] == 1]
    if len(failures) > 0:
        st.markdown("### Historical Failure Events")
        st.dataframe(failures[["date", "failure_type"]].reset_index(drop=True), hide_index=True)
    else:
        st.success("No historical failures recorded for this unit in the dataset window.")

# ----------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# ----------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", metrics["roc_auc"])
    c2.metric("Precision", metrics["precision_class1"])
    c3.metric("Recall", metrics["recall_class1"])
    c4.metric("F1 Score", metrics["f1_class1"])

    st.markdown("### Confusion Matrix (Test Set: Oct–Dec 2024)")
    cm = np.array(metrics["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                     labels=dict(x="Predicted", y="Actual"),
                     x=["No Failure", "Failure ≤14d"], y=["No Failure", "Failure ≤14d"])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Feature Importance")
    fi = pd.DataFrame(metrics["feature_importance"].items(), columns=["Feature", "Importance"])
    fi = fi.sort_values("Importance", ascending=True).tail(12)
    fig2 = px.bar(fi, x="Importance", y="Feature", orientation="h")
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    ### Methodology Notes
    - **Model:** Random Forest Classifier (300 trees, max depth 8, class-balanced)
    - **Split strategy:** Time-based (train on Jan–Sep, test on Oct–Dec) to simulate real
      deployment rather than random shuffling, which would leak future information into training.
    - **Target:** Predict whether a unit will fail within the next 14 days.
    - **Caveat:** This dataset is synthetically generated with clean underlying degradation
      curves, so performance here (AUC ~0.99) is optimistic relative to real sensor data,
      which is noisier and has more ambiguous failure precursors. On real fleet data,
      expect meaningfully lower but still valuable performance (literature on similar
      industrial predictive maintenance problems typically reports AUC in the 0.75–0.90 range).
    """)
