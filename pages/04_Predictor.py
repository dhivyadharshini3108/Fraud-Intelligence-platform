"""
Page 4 — Live Transaction Fraud Predictor
"""

import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

from src.styles import apply_custom_css, PLOTLY_LAYOUT, C_ACCENT, C_PURPLE, C_RED, C_GREEN, C_GOLD, C_SURFACE, C_BORDER, C_TEXT, C_MUTED
from src.pipeline import predict_transaction, load_artifacts

# Apply central styling
apply_custom_css()

@st.cache_resource
def get_model_artifacts():
    return load_artifacts()



st.title("Fraud Predictor")
st.write("Predict whether a transaction is legitimate or fraudulent based on its features.")

try:
    artifacts = get_model_artifacts()
except FileNotFoundError:
    st.warning("Model artifacts not found. Please run the ML pipeline on the Overview page first.")
    st.stop()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# ── Input section
st.subheader("Transaction Features")

FRAUD_SAMPLE = {"V1": -0.4784, "V2": 0.1421, "V3": -0.0468, "V4": 0.6833, "V5": 0.0678, "V6": -0.4048, "V7": -0.2064, "V8": 0.1843, "V9": -0.7629, "V10": -0.2283, "V11": 0.6609, "V12": -0.3875, "V13": -0.5332, "V14": -0.5022, "V15": 0.4051, "V16": -0.0606, "V17": -0.2072, "V18": 0.3056, "V19": 0.1348, "V20": -0.0339, "V21": 0.0989, "V22": -0.0751, "V23": -0.4814, "V24": 0.6788, "V25": -0.0115, "V26": 0.4090, "V27": 0.0758, "V28": -0.4471, "Amount": 1534.53}
LEGIT_SAMPLE = {"V1": -0.2606, "V2": -0.4696, "V3": 2.4962, "V4": -0.0837, "V5": 0.1296, "V6": 0.7328, "V7": 0.5190, "V8": -0.1300, "V9": 0.7271, "V10": 0.6377, "V11": -0.9870, "V12": 0.2934, "V13": -0.9413, "V14": 0.5490, "V15": 1.8048, "V16": 0.2155, "V17": 0.5123, "V18": 0.3336, "V19": 0.1242, "V20": 0.0912, "V21": -0.1105, "V22": 0.2176, "V23": -0.1347, "V24": 0.1659, "V25": 0.1262, "V26": -0.4348, "V27": -0.0812, "V28": -0.1510, "Amount": 17982.10}

col_btn1, col_btn2, col_btn3, _ = st.columns([1,1,1,4])
if col_btn1.button("Load Fraud Sample"): st.session_state.tx = FRAUD_SAMPLE; st.rerun()
if col_btn2.button("Load Legit Sample"): st.session_state.tx = LEGIT_SAMPLE; st.rerun()
if col_btn3.button("Reset"): st.session_state.tx = {f"V{i}": 0.0 for i in range(1,29)}; st.session_state.tx["Amount"] = 0.0; st.rerun()

if "tx" not in st.session_state:
    st.session_state.tx = {f"V{i}": 0.0 for i in range(1,29)}
    st.session_state.tx["Amount"] = 0.0

current_vals = {}
for i in range(0, 29, 7):
    cols = st.columns(min(7, 29-i))
    fields = (([f"V{j}" for j in range(1,29)] + ["Amount"])[i:i+7])
    for col, field in zip(cols, fields):
        current_vals[field] = col.number_input(field, value=float(st.session_state.tx.get(field, 0.0)), format="%.4f")

st.markdown("<br/>", unsafe_allow_html=True)
if st.button("PREDICT", use_container_width=True):
    try:
        res = predict_transaction(current_vals, artifacts)

        # Result box
        if res["is_fraud"]:
            st.error(f"FRAUD DETECTED (Risk Level: {res['risk_level']})")
        else:
            st.success(f"LEGITIMATE TRANSACTION (Risk Level: {res['risk_level']})")

        st.subheader("Model Probabilities")
        g1, g2, g3 = st.columns(3)
        g1.metric("Logistic Regression", f"{res['lr_prob']*100:.2f}%")
        g2.metric("Decision Tree", f"{res['dt_prob']*100:.2f}%")
        g3.metric("Ensemble (Final)", f"{res['ensemble_prob']*100:.2f}%")

        st.info("""
        **Risk Threshold Guide**
        * **Low Risk (<40%)**: Transaction passes review automatically.
        * **Medium Risk (40-70%)**: May trigger additional verification.
        * **High Risk (>70%)**: Strong indicators of fraud. Flag for review.
        """)



    except Exception as e:
        st.error(f"Prediction error: {e}")
