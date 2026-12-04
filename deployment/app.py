"""Bitcoin next-day direction predictor — Streamlit app.

Run locally:   streamlit run app.py
"""
import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(HERE / "model.joblib")
    scaler = joblib.load(HERE / "scaler.joblib")
    info = json.loads((HERE / "model_info.json").read_text())
    return model, scaler, info


def build_features(day, open_, high, low, close):
    """Same feature engineering as the notebook."""
    return pd.DataFrame(
        [[open_ - close, low - high, int(pd.Timestamp(day).month % 3 == 0)]],
        columns=["open-close", "low-high", "is_quarter_end"],
    )


model, scaler, info = load_artifacts()

st.set_page_config(page_title="Bitcoin Direction Predictor", page_icon="📈")
st.title("📈 Bitcoin Next-Day Direction Predictor")
st.caption(f"Model: **{info['model_name']}** · Predicts whether tomorrow's close will be higher than today's.")

with st.form("inputs"):
    day = st.date_input("Date", value=date.today())
    c1, c2 = st.columns(2)
    open_ = c1.number_input("Open (USD)", min_value=0.0, value=40552.13, step=100.0, format="%.2f")
    high = c2.number_input("High (USD)", min_value=0.0, value=40929.15, step=100.0, format="%.2f")
    low = c1.number_input("Low (USD)", min_value=0.0, value=39637.62, step=100.0, format="%.2f")
    close = c2.number_input("Close (USD)", min_value=0.0, value=40030.98, step=100.0, format="%.2f")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    if not (low <= min(open_, close) and high >= max(open_, close)):
        st.error("Check the prices: Low must be ≤ Open/Close and High must be ≥ Open/Close.")
    else:
        X = scaler.transform(build_features(day, open_, high, low, close).values)
        p_up = float(model.predict_proba(X)[0, 1])
        if p_up >= 0.5:
            st.success(f"### ⬆️ UP  \nProbability next close is higher: **{p_up:.1%}**")
        else:
            st.warning(f"### ⬇️ DOWN / FLAT  \nProbability next close is higher: **{p_up:.1%}**")
        st.progress(p_up)

with st.expander("Model test metrics"):
    st.table(pd.Series(info["test_metrics"], name="Validation set").to_frame())

st.info(
    "⚠️ Test ROC-AUC is about 0.53, so this model is barely better than a coin flip. "
    "It's for learning and demonstration only, not financial advice."
)
