"""
🏠 House Price Intelligence – main Streamlit entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

# ── Ensure project root is on path ─────────────────────────────────────────
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Logging configuration ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Page configuration (must be first Streamlit call) ──────────────────────
st.set_page_config(
    page_title="House Price Intelligence",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/Anbalagan121",
        "Report a bug": "https://github.com/Anbalagan121",
        "About": "# House Price Intelligence\nBuilt by Anbalagan K · AI Engineer",
    },
)

# ── Minimal global CSS ──────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        border-right: 1px solid rgba(79,139,249,0.2);
    }

    /* Remove default padding from main block */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Radio button label styling */
    div[data-testid="stRadio"] label {
        font-size: 0.9rem;
    }

    /* Metric styling */
    div[data-testid="metric-container"] {
        background: #1E293B;
        border-radius: 10px;
        padding: 14px 18px;
        border: 1px solid rgba(79,139,249,0.15);
    }

    /* Dataframe styling */
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
    }

    /* Expander header */
    details > summary {
        font-weight: 600;
    }

    /* Tab styling */
    button[data-baseweb="tab"] {
        font-size: 0.88rem;
        font-weight: 600;
    }

    /* Success/info/warning boxes */
    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Plotly chart containers */
    div[data-testid="stPlotlyChart"] {
        border-radius: 10px;
        overflow: hidden;
    }

    /* Divider line */
    hr {
        border-color: rgba(148,163,184,0.15);
        margin: 20px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Imports (after path setup) ─────────────────────────────────────────────
from config.settings import APP_SUBTITLE, APP_TITLE, APP_VERSION, PAGES
from services.model_service import get_trained_pipeline
from utils.data_utils import load_data

# ── Load data and model (cached) ───────────────────────────────────────────
df = load_data()
pipeline, metrics, X_test, y_test, y_pred = get_trained_pipeline(df)

# ── Sidebar navigation ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f"""
        <div style="text-align:center;padding:16px 0 24px;">
            <div style="font-size:2.5rem;">🏠</div>
            <div style="font-size:1.05rem;font-weight:800;
                background:linear-gradient(90deg,#4F8BF9,#A084E8);
                -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                {APP_TITLE.replace("🏠 ","")}
            </div>
            <div style="font-size:0.75rem;color:#94A3B8;margin-top:2px;">
                {APP_SUBTITLE} · v{APP_VERSION}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "Navigation",
        PAGES,
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Quick model metrics in sidebar
    st.markdown(
        f"""
        <div style="font-size:0.78rem;color:#94A3B8;">
            <div style="font-weight:600;color:#E2E8F0;margin-bottom:8px;">📊 Model Snapshot</div>
            <div>R² Score &nbsp;&nbsp;<strong style="color:#21C55D;">{metrics['R2']:.4f}</strong></div>
            <div>RMSE &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong style="color:#4F8BF9;">${metrics['RMSE']:,.0f}</strong></div>
            <div>MAE &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong style="color:#A084E8;">${metrics['MAE']:,.0f}</strong></div>
            <div style="margin-top:8px;">Dataset &nbsp;&nbsp;<strong style="color:#E2E8F0;">{len(df):,} rows</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption("Built by **Anbalagan K** · AI Engineer")
    st.caption("[🐙 GitHub](https://github.com/Anbalagan121)")

# ── Page routing ───────────────────────────────────────────────────────────
from pages import (
    about,
    batch_prediction,
    dataset_explorer,
    eda_dashboard,
    feature_importance,
    home,
    model_performance,
    prediction,
)

if selected_page == PAGES[0]:       # 🏠 Home
    home.render()

elif selected_page == PAGES[1]:     # 💰 Price Prediction
    prediction.render(pipeline, metrics)

elif selected_page == PAGES[2]:     # 📂 Batch Prediction
    batch_prediction.render(pipeline, df)

elif selected_page == PAGES[3]:     # 📊 Dataset Explorer
    dataset_explorer.render(df)

elif selected_page == PAGES[4]:     # 📈 EDA Dashboard
    eda_dashboard.render(df)

elif selected_page == PAGES[5]:     # 📉 Model Performance
    model_performance.render(pipeline, metrics, X_test, y_test, y_pred, df)

elif selected_page == PAGES[6]:     # 🧠 Feature Importance
    feature_importance.render(pipeline)

elif selected_page == PAGES[7]:     # 📋 About
    about.render()
