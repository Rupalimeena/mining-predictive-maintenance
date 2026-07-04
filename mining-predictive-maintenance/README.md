# ⛏️ Mining Fleet Predictive Maintenance Analytics

A predictive maintenance analytics platform for mining equipment fleets (haul trucks, crushers, draglines, conveyors), built to demonstrate how sensor telemetry can be used to predict equipment failures before they happen — reducing unplanned downtime, a major cost driver in mining operations.

## 🎯 Problem Statement

Unplanned equipment failures are one of the largest sources of lost production in mining operations. A single unplanned haul truck or crusher failure can cost tens of thousands of dollars in downtime and repair costs. This project builds an end-to-end pipeline that:

1. Models realistic sensor degradation patterns leading up to failure
2. Engineers features that capture *trend*, not just point-in-time sensor readings
3. Trains a classifier to predict failure risk within a 14-day horizon
4. Surfaces results through an interactive fleet-health dashboard

## 🏗️ Architecture

```
mining-predictive-maintenance/
├── src/
│   ├── generate_data.py    # Synthetic sensor data generator
│   ├── features.py         # Rolling window + rate-of-change feature engineering
│   └── train_model.py      # Random Forest classifier, time-based train/test split
├── dashboard/
│   └── app.py               # Streamlit dashboard (Fleet Overview, Unit Drill-Down, Model Performance)
├── data/                    # Generated datasets (included for instant demo)
├── models/                  # Trained model + metrics (included for instant demo)
├── docs/                    # Supporting charts/screenshots
└── requirements.txt
```

## 📊 Data

Since real fleet telemetry is proprietary, this project uses a **synthetic but domain-realistic** dataset: 30 equipment units (haul trucks, crushers, draglines, conveyors) over 365 days of daily sensor readings — vibration, temperature, oil pressure, run-hours since maintenance, and load cycles — with engineered degradation ramps (bearing wear → rising vibration, thermal stress → rising temperature, hydraulic wear → falling oil pressure) in the weeks before each failure event.

This mirrors degradation signatures documented in industrial reliability engineering literature, so the modeling approach transfers directly to real IoT/SCADA sensor data.

## 🤖 Model

- **Algorithm:** Random Forest Classifier (class-balanced, 300 trees)
- **Target:** Probability of failure within the next 14 days
- **Validation:** Time-based split (train Jan–Sep, test Oct–Dec) — avoids the common mistake of randomly shuffling time-series data, which leaks future information into training
- **Top features:** 7-day rate-of-change in vibration and temperature dominate — confirming the model learns *trend*, matching real-world reliability engineering intuition, not just absolute sensor thresholds

**Results on synthetic test data:** ROC-AUC 0.999, Precision 94.8%, Recall 99.1%

> **Honest caveat:** These numbers are high because the synthetic data has clean underlying degradation curves. Real sensor data is noisier with more ambiguous precursors — comparable published industrial predictive maintenance studies typically report AUC in the 0.75–0.90 range. I'm flagging this because understanding synthetic-vs-real performance gaps matters more than the number itself.

## 📈 Dashboard

Three views built in Streamlit:
1. **Fleet Overview** — risk-ranked maintenance priority list, high/medium/low risk counts, estimated downtime-avoidance impact
2. **Unit Drill-Down** — individual sensor trend charts and failure history per unit
3. **Model Performance** — confusion matrix, feature importance, methodology notes

## 🚀 Setup & Run

```bash
git clone <your-repo-url>
cd mining-predictive-maintenance
pip install -r requirements.txt

# Dashboard works immediately using the included pre-generated data/model:
streamlit run dashboard/app.py

# To regenerate everything from scratch instead:
python src/generate_data.py
python src/features.py
python src/train_model.py
```

## 🔮 Future Extensions

- Remaining Useful Life (RUL) regression instead of binary classification
- Integration with real SCADA/IoT sensor feeds
- Cost-based optimization of maintenance scheduling (balancing preventive maintenance cost vs. failure risk)
- Multi-class failure-mode prediction (bearing vs. hydraulic vs. electrical) for more targeted maintenance dispatch

## 🛠️ Tech Stack

Python · Pandas · scikit-learn · Streamlit · Plotly

---

*Built as a portfolio project demonstrating applied data science for mining/industrial operations, combining domain knowledge in mining engineering with machine learning and full-stack analytics dashboard development.*
