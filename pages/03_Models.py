"""
Page 3 — Model Analysis
"""

import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

from src.styles import apply_custom_css, PLOTLY_LAYOUT, C_ACCENT, C_PURPLE, C_RED, C_GREEN, C_GOLD, C_SURFACE, C_BORDER, C_TEXT, C_MUTED

RESULT_FILE = BASE_DIR / "models" / "pipeline_results.json"

# ── Apply central styling
apply_custom_css()

st.title("Model Analysis")

if not RESULT_FILE.exists():
    st.warning("Please run the pipeline first on the Overview page.")
    st.stop()

with open(RESULT_FILE) as f:
    results = json.load(f)
mods = results["models"]
lr   = mods.get("lr")
dt   = mods.get("dt")

if not lr or not dt:
    st.error("Model results not found. Please re-run the pipeline.")
    st.stop()

tab_lr, tab_dt, tab_compare = st.tabs(["LOGISTIC REGRESSION", "DECISION TREE", "COMPARISON"])

with tab_lr:
    st.subheader("Logistic Regression Report")
    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("ACCURACY", lr["accuracy"])
    m2.metric("PRECISION", lr["precision"])
    m3.metric("RECALL", lr["recall"])
    m4.metric("F1-SCORE", lr["f1"])
    m5.metric("ROC-AUC", lr["roc_auc"])

    col_pr, col_coef = st.columns(2)
    with col_pr:
        st.markdown("**Precision-Recall Curve**")
        pr = lr["pr_curve"]
        fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], line=dict(color=C_ACCENT, width=2)))
        fig.update_layout(**PLOTLY_LAYOUT, height=300, xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig, use_container_width=True)
    with col_coef:
        st.markdown("**Top Coefficients**")
        coef = mods.get("lr_coefficients", {"features": [], "values": []})
        fig2 = go.Figure(go.Bar(x=coef["values"][:10][::-1], y=coef["features"][:10][::-1], orientation="h", marker_color=C_ACCENT))
        fig2.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig2, use_container_width=True)

with tab_dt:
    st.subheader("Decision Tree Report")
    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("ACCURACY", dt["accuracy"])
    m2.metric("PRECISION", dt["precision"])
    m3.metric("RECALL", dt["recall"])
    m4.metric("F1-SCORE", dt["f1"])
    m5.metric("ROC-AUC", dt["roc_auc"])

    col_pr2, col_fi = st.columns(2)
    with col_pr2:
        st.markdown("**Precision-Recall Curve**")
        pr2 = dt["pr_curve"]
        fig3 = go.Figure(go.Scatter(x=pr2["recall"], y=pr2["precision"], line=dict(color=C_PURPLE, width=2)))
        fig3.update_layout(**PLOTLY_LAYOUT, height=300, xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig3, use_container_width=True)
    with col_fi:
        st.markdown("**Feature Importances**")
        fi = mods.get("feature_importances", {"features": [], "values": []})
        fig4 = go.Figure(go.Bar(x=fi["values"][:10][::-1], y=fi["features"][:10][::-1], orientation="h", marker_color=C_PURPLE))
        fig4.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig4, use_container_width=True)

with tab_compare:
    st.subheader("Model Comparison")
    categories = ["Accuracy","Precision","Recall","F1","ROC-AUC"]
    lr_vals = [lr["accuracy"],lr["precision"],lr["recall"],lr["f1"],lr["roc_auc"]]
    dt_vals = [dt["accuracy"],dt["precision"],dt["recall"],dt["f1"],dt["roc_auc"]]
    
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(r=lr_vals, theta=categories, fill="toself", name="LR", line_color=C_ACCENT))
    fig_radar.add_trace(go.Scatterpolar(r=dt_vals, theta=categories, fill="toself", name="DT", line_color=C_PURPLE))
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), 
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff")
    st.plotly_chart(fig_radar, use_container_width=True)
