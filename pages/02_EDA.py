"""
Page 2 — Exploratory Data Analysis
"""

import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

from src.styles import apply_custom_css, PLOTLY_LAYOUT, C_ACCENT, C_PURPLE, C_RED, C_GREEN, C_GOLD, C_SURFACE, C_BORDER, C_TEXT, C_MUTED

RESULT_FILE = BASE_DIR / "models" / "pipeline_results.json"

# ── Apply central styling
apply_custom_css()

st.title("Exploratory Data Analysis")

if not RESULT_FILE.exists():
    st.warning("Please run the pipeline on the Overview page first.")
    st.stop()

with open(RESULT_FILE) as f:
    results = json.load(f)
eda = results["eda"]

# ── Class Balance
st.subheader("Class Distribution")
col_pie, col_stats = st.columns([0.6, 0.4])

with col_pie:
    fig_pie = go.Figure(go.Pie(
        labels=["Legit", "Fraud"], values=[eda["legit_count"], eda["fraud_count"]],
        hole=0.6, marker=dict(colors=[C_GREEN, C_RED], line=dict(color="#ffffff", width=2)),
        textinfo="label+percent", pull=[0, 0.05]
    ))
    fig_pie.add_annotation(text=f"<b>{eda['fraud_pct']}%</b><br>Fraud", x=0.5, y=0.5, showarrow=False,
                           font=dict(size=20, color=C_RED))
    fig_pie.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig_pie, use_container_width=True)

with col_stats:
    st.metric("TOTAL RECORDS", f"{eda['shape'][0]:,}")
    st.metric("LEGITIMATE", f"{eda['legit_count']:,}")
    st.metric("FRAUDULENT", f"{eda['fraud_count']:,}")

# ── Amount Distribution
st.subheader("Transaction Amounts")
h = eda["amount_hist"]
centres = [(h["edges"][i]+h["edges"][i+1])/2 for i in range(len(h["values"]))]
fig_hist = go.Figure(go.Bar(x=centres, y=h["values"], marker=dict(color=C_PURPLE)))
fig_hist.update_layout(**PLOTLY_LAYOUT, height=300, xaxis_title="Amount ($)", yaxis_title="Count")
st.plotly_chart(fig_hist, use_container_width=True)

# ── Correlation
st.subheader("Feature Correlations")
tc = eda["top_correlations"]
fig_corr = go.Figure(go.Bar(x=tc["features"], y=tc["values"],
                             marker=dict(color=[C_RED if v < 0 else C_ACCENT for v in tc["values"]])))
fig_corr.update_layout(**PLOTLY_LAYOUT, height=300, yaxis_title="Correlation Coefficient")
st.plotly_chart(fig_corr, use_container_width=True)

# ── Data Summary
st.subheader("Descriptive Statistics")
desc = eda.get("describe", {})
if desc:
    df_desc = pd.DataFrame(desc).T
    stat_rows = ["mean", "std", "min", "50%", "max"]
    available_stats = [s for s in stat_rows if s in df_desc.columns]
    if available_stats:
        df_desc = df_desc[available_stats]
    st.dataframe(df_desc.head(20), use_container_width=True)
