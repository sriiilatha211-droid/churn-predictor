"""Streamlit dashboard.  Run:  streamlit run app.py   (after python -m src.train)"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.pipeline import add_features, find_data_file, load_clean

st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")

OUT, MODELS = Path("outputs"), Path("models")
if not (MODELS / "churn_model.joblib").exists():
    st.error("Model not found. Run `python -m src.train` first.")
    st.stop()


@st.cache_data
def load_data():
    raw = load_clean(find_data_file())
    scored = pd.read_csv(OUT / "scored_customers.csv")
    return raw, scored


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "churn_model.joblib")


raw, scored = load_data()
model = load_model()
metrics = json.loads((OUT / "metrics.json").read_text())
impact = json.loads((OUT / "business_impact.json").read_text())

st.title("📉 Customer Churn Dashboard")
st.caption("Who is likely to leave, why, and what a retention campaign could be worth.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Why customers leave", "High-risk customers", "Predict a customer"]
)

# ---------------- Overview ----------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(raw):,}")
    c2.metric("Churn rate", f"{raw['Churn'].mean():.1%}")
    c3.metric("Avg monthly bill", f"${raw['MonthlyCharges'].mean():,.2f}")
    c4.metric("Model ROC-AUC", f"{metrics['test_roc_auc']:.3f}")

    st.subheader("Churn rate by segment")
    seg = st.selectbox(
        "Segment by",
        ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling", "SeniorCitizen", "Dependents"],
    )
    st.bar_chart(raw.groupby(seg)["Churn"].mean().sort_values(ascending=False))

    st.subheader("Churn rate by tenure")
    tb = add_features(raw.drop(columns=["customerID", "Churn"]))["tenure_bucket"]
    st.bar_chart(raw.groupby(tb)["Churn"].mean())

# ---------------- Drivers ----------------
with tab2:
    st.subheader("Top churn drivers")
    left, right = st.columns([3, 2])
    left.image(str(OUT / "feature_importance.png"))
    right.dataframe(
        pd.read_csv(OUT / "feature_importance.csv").head(10), hide_index=True, use_container_width=True
    )
    st.info(
        "Importance = how much the model's ROC-AUC drops when a feature is shuffled. "
        "It shows what the model relies on, not proof of cause."
    )
    a, b = st.columns(2)
    a.image(str(OUT / "roc_curve.png"), caption="ROC curve (test set)")
    b.image(str(OUT / "confusion_matrix.png"), caption="Confusion matrix (test set)")

# ---------------- High-risk list ----------------
with tab3:
    st.subheader("Customers most likely to churn")
    thr = st.slider("Risk threshold", 0.1, 0.95, float(metrics["threshold"]), 0.05)
    contracts = st.multiselect(
        "Contract type", scored["Contract"].unique().tolist(), default=scored["Contract"].unique().tolist()
    )
    view = scored[(scored["churn_prob"] >= thr) & (scored["Contract"].isin(contracts))]
    m1, m2 = st.columns(2)
    m1.metric("Customers flagged", f"{len(view):,}")
    m2.metric("Expected annual revenue at risk", f"${view['annual_revenue_at_risk'].sum():,.0f}")
    st.dataframe(
        view[["customerID", "churn_prob", "Contract", "tenure", "MonthlyCharges",
              "InternetService", "PaymentMethod", "annual_revenue_at_risk"]]
        .sort_values("churn_prob", ascending=False)
        .round(2),
        hide_index=True, use_container_width=True,
    )
    st.download_button("Download list (CSV)", view.to_csv(index=False), "high_risk_customers.csv")

    st.subheader("Estimated campaign impact (held-out test customers)")
    i1, i2, i3 = st.columns(3)
    i1.metric("Revenue of churners caught", f"${impact['annual_revenue_of_caught_churners']:,.0f}")
    i2.metric("Revenue saved", f"${impact['estimated_revenue_saved']:,.0f}")
    i3.metric("Net benefit after discounts", f"${impact['estimated_net_benefit']:,.0f}")
    a = impact["assumptions"]
    st.caption(
        f"Assumes {a['save_rate']:.0%} of contacted churners are saved and the offer costs "
        f"{a['offer_discount']:.0%} of their bill. Edit these in src/train.py."
    )

# ---------------- Single prediction ----------------
with tab4:
    st.subheader("Score a single customer")
    cols = [c for c in raw.columns if c not in ("customerID", "Churn")]
    values, grid = {}, st.columns(3)
    for i, col in enumerate(cols):
        box = grid[i % 3]
        if col == "SeniorCitizen":
            values[col] = box.selectbox(col, [0, 1])
        elif pd.api.types.is_numeric_dtype(raw[col]):
            values[col] = box.number_input(
                col, float(raw[col].min()), float(raw[col].max()), float(raw[col].median())
            )
        else:
            values[col] = box.selectbox(col, sorted(raw[col].unique()))
    if st.button("Predict churn risk", type="primary"):
        row = add_features(pd.DataFrame([values]))
        p = float(model.predict_proba(row)[0, 1])
        st.metric("Churn probability", f"{p:.1%}")
        if p >= metrics["threshold"]:
            st.error("High risk: consider a retention offer (e.g. discounted annual contract).")
        else:
            st.success("Lower risk.")
