"""
Financial Fraud Detection Project
Streamlit Dashboard — Main Entry Point
"""

import streamlit as st
import json
from pathlib import Path
from src.styles import apply_custom_css, C_ACCENT, C_PURPLE, C_GREEN, C_GOLD

st.set_page_config(
    page_title="Fraud Detection Project",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Apply central styling
apply_custom_css()

# ── Paths
BASE_DIR    = Path(__file__).resolve().parent
MODEL_DIR   = BASE_DIR / "models"
RESULT_FILE = MODEL_DIR / "pipeline_results.json"

def load_results():
    if RESULT_FILE.exists():
        try:
            with open(RESULT_FILE) as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            st.error(f"Error loading pipeline results. The JSON file may be corrupted: {e}")
            return None
    return None



# ── Main Landing Logic
results = load_results()

if results:
    eda  = results["eda"]
    mods = results["models"]
    lr   = mods["lr"]
    dt   = mods["dt"]

    st.title("Project Overview")
    st.write("Summary of the latest machine learning pipeline execution.")

    # Summary Metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("TOTAL TRANSACTIONS", f"{int(eda['shape'][0]):,}")
    k2.metric("FRAUD PERCENTAGE", f"{eda['fraud_pct']}%")
    k3.metric("BEST ROC-AUC", f"{max(lr['roc_auc'], dt['roc_auc']):.4f}")
    k4.metric("BEST RECALL", f"{max(lr['recall'], dt['recall']):.4f}")

    st.subheader("Model Performance Snapshot")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("LOGISTIC REGRESSION ROC-AUC", f"{lr['roc_auc']:.4f}")
    with col2:
        st.metric("DECISION TREE (CART) ROC-AUC", f"{dt['roc_auc']:.4f}")


else:
    # Default Welcome Screen
    st.title("Credit Card Fraud Detection")
    st.subheader("Analysis Project")
    st.write("Based on the Kaggle 2023 Credit Card Fraud Dataset")
    
    st.write("Contains: Data Loading, Exploratory Data Analysis, Feature Engineering, Machine Learning Models")

    st.info("To begin, please go to the **Overview** page and upload the CSV dataset.")
