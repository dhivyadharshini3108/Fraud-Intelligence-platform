"""
Page 1 — Overview & Pipeline Runner
"""

import sys
import json
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

from src.pipeline import run_pipeline, validate_dataset
from src.styles import apply_custom_css, PLOTLY_LAYOUT, C_ACCENT, C_PURPLE, C_RED, C_GREEN, C_GOLD, C_SURFACE, C_BORDER, C_TEXT, C_MUTED

MODEL_DIR   = BASE_DIR / "models"
RESULT_FILE = MODEL_DIR / "pipeline_results.json"

# ── Apply central styling
apply_custom_css()

# ── helpers
def load_results():
    if RESULT_FILE.exists():
        with open(RESULT_FILE) as f:
            return json.load(f)
    return None

def fmt_num(n):
    return f"{int(n):,}"


# ══════════════════════════════════════════════
st.title("Overview Dashboard")
st.write("Credit Card Fraud Detection - Pipeline Status")

# ── Data Detection
DATA_FILE = BASE_DIR / "data" / "creditcard_2023.csv"
local_data_exists = DATA_FILE.exists()

# ── Upload & run
with st.expander("DATASET & PIPELINE CONTROL", expanded=not RESULT_FILE.exists()):
    if local_data_exists:
        st.success("LOCAL DATASET DETECTED: data/creditcard_2023.csv")
    else:
        st.info("Upload **creditcard.csv** to initialize the ML pipeline.")

    uploaded = st.file_uploader("Upload creditcard.csv", type=["csv"], label_visibility="collapsed")

    if uploaded:
        # Validate schema before saving
        with st.spinner("Validating dataset..."):
            try:
                test_df = pd.read_csv(uploaded, nrows=1500)
                ok, err = validate_dataset(test_df)
                if not ok:
                    st.error(f"Validation Failed: {err}")
                    st.stop()
            except Exception as e:
                st.error(f"Read error: {e}")
                st.stop()
                
        # File is valid, save it
        DATA_FILE.parent.mkdir(exist_ok=True)
        uploaded.seek(0)
        with open(DATA_FILE, "wb") as f:
            f.write(uploaded.read())
        st.success("File saved successfully.")
        st.rerun()

    if local_data_exists:
        if st.button("RUN / REFRESH ML PIPELINE", use_container_width=True):
            progress_bar = st.progress(0, text="Initializing...")
            status_area  = st.empty()
            steps = [
                (15, "Step 1/5 — Data Wrangling..."),
                (30, "Step 2/5 — Computing statistics..."),
                (50, "Step 3/5 — Feature Engineering..."),
                (75, "Step 4/5 — Training Models..."),
                (95, "Step 5/5 — Evaluating..."),
            ]
            try:
                with st.spinner(""):
                    for pct, msg in steps:
                        progress_bar.progress(pct, text=msg)
                        status_area.markdown(f"<div style='color:#444444; font-size:0.9rem;'>{msg}</div>", unsafe_allow_html=True)
                        time.sleep(0.3)
                    results = run_pipeline(str(DATA_FILE))
                    progress_bar.progress(100, text="Complete!")
                    st.success("Pipeline completed and dashboard updated.")
                    st.rerun()
            except Exception as e:
                st.error(f"Pipeline error: {e}")

# ── Load results
results = load_results()

if results is None:
    st.error("No results found. Please upload the dataset and run the pipeline.")
    st.stop()

eda  = results["eda"]
mods = results["models"]
# Use only existing models
lr   = mods.get("lr")
dt   = mods.get("dt")

# ══════════════════════════════════════════════
# ── KPI ROW
st.subheader("Key Metrics")
r1_c1, r1_c2, r1_c3 = st.columns(3)
r1_c1.metric("TOTAL TRANSACTIONS", fmt_num(eda["shape"][0]))
r1_c2.metric("FRAUD CASES",        fmt_num(eda["fraud_count"]), f"{eda['fraud_pct']}% prevalence")
r1_c3.metric("FEATURES",           eda["shape"][1])

if lr and dt:
    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("LR  ROC-AUC",       f"{lr['roc_auc']:.4f}")
    r2_c2.metric("DT  ROC-AUC",       f"{dt['roc_auc']:.4f}")
    r2_c3.metric("LR  RECALL",        f"{lr['recall']:.4f}")

st.markdown("<br/>", unsafe_allow_html=True)

# ── Evaluation Plots
if lr and dt:
    st.subheader("Model Evaluation")
    col_cm, col_roc = st.columns([1, 1])

    with col_cm:
        st.markdown("**Confusion Matrices**")
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Logistic Regression", "Decision Tree"])
        for i, (model, col_accent) in enumerate([(lr, C_ACCENT), (dt, C_PURPLE)], 1):
            cm = model["conf_matrix"]
            tn, fp, fn, tp = int(cm["tn"]), int(cm["fp"]), int(cm["fn"]), int(cm["tp"])
            z  = [[tn, fp], [fn, tp]]
            txt = [[f"{tn:,}", f"{fp:,}"], [f"{fn:,}", f"{tp:,}"]]
            
            fig.add_trace(go.Heatmap(
                z=z, text=txt,
                texttemplate="%{text}", colorscale=[[0,"#ffffff"],[1,col_accent]],
                showscale=False, xgap=3, ygap=3, x=["Legit","Fraud"], y=["Legit","Fraud"]
            ), row=1, col=i)
        fig.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col_roc:
        st.markdown("**ROC Curves**")
        fig2 = go.Figure()
        for model, colour, name in [(lr, C_ACCENT, "Logistic Reg."), (dt, C_PURPLE, "Decision Tree")]:
            roc = model["roc_curve"]
            fig2.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"{name} (AUC={model['roc_auc']})",
                                      line=dict(color=colour, width=2)))
        fig2.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(color=C_MUTED, dash="dot"), name="Random"))
        fig2.update_layout(**PLOTLY_LAYOUT, height=300, xaxis_title="FPR", yaxis_title="TPR")
        st.plotly_chart(fig2, use_container_width=True)

# ── Feature Importance
if "feature_importances" in mods:
    st.subheader("Feature Importance")
    col_fi, col_tbl = st.columns([1.1, 0.9])
    with col_fi:
        fi = mods["feature_importances"]
        fig3 = go.Figure(go.Bar(x=fi["values"][:12][::-1], y=fi["features"][:12][::-1], orientation="h",
                                marker=dict(color=C_ACCENT)))
        fig3.update_layout(**PLOTLY_LAYOUT, height=380)
        st.plotly_chart(fig3, use_container_width=True)

    with col_tbl:
        st.markdown("Metrics Comparison")
        m_data = {"Metric": ["Accuracy","Precision","Recall","F1-Score","ROC-AUC"],
                  "LR": [lr["accuracy"], lr["precision"], lr["recall"], lr["f1"], lr["roc_auc"]],
                  "DT": [dt["accuracy"], dt["precision"], dt["recall"], dt["f1"], dt["roc_auc"]]}
        st.dataframe(pd.DataFrame(m_data), hide_index=True, use_container_width=True)

if lr and dt:
    st.subheader("Performance Snapshot")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("LR ROC-AUC", f"{lr['roc_auc']*100:.2f}%")
    g2.metric("LR RECALL", f"{lr['recall']*100:.2f}%")
    g3.metric("DT ROC-AUC", f"{dt['roc_auc']*100:.2f}%")
    g4.metric("DT PRECISION", f"{dt['precision']*100:.2f}%")
