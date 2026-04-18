import streamlit as st

# ── Color Palette (Streamlit defaults)
C_ACCENT   = "#0056b3"
C_PURPLE   = "#6f42c1"
C_RED      = "#dc3545"
C_GOLD     = "#e0a800"
C_GREEN    = "#1e7e34"
C_TEXT     = "#111111"
C_MUTED    = "#444444"
C_SURFACE  = "#f5f5f5"
C_BORDER   = "#cccccc"

# Analytics specifics
C_APPROVED   = "#28a745"
C_SUSPICIOUS = "#ffc107"
C_REJECTED   = "#dc3545"
C_HIGH_RISK  = "#007bff"

def apply_custom_css():
    # Remove all complex CSS. Let Streamlit defaults work naturally.
    pass

# Plotly overrides (Basic)
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=40, b=10)
)
