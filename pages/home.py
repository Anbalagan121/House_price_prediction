"""
🏠 Home page – hero banner, project overview, ML workflow, tech stack.
"""

from __future__ import annotations

import streamlit as st

from components.ui_components import render_badge_row, render_kpi_banner, render_page_header
from config.settings import COLORS, DEVELOPER


def render() -> None:
    # ── Hero Banner ──────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {COLORS['dark_bg']} 0%, #1a2744 60%, #162032 100%);
            border-radius: 16px;
            padding: 48px 40px;
            text-align: center;
            margin-bottom: 32px;
            border: 1px solid rgba(79,139,249,0.2);
            box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        ">
            <div style="font-size: 3.2rem; margin-bottom: 12px;">🏠</div>
            <h1 style="
                font-size: 2.6rem;
                font-weight: 800;
                background: linear-gradient(90deg, {COLORS['primary']}, {COLORS['secondary']});
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 12px;
            ">House Price Intelligence</h1>
            <p style="font-size: 1.15rem; color: {COLORS['muted']}; max-width: 600px; margin: 0 auto 20px;">
                A production-grade Machine Learning application for predicting
                California housing prices using advanced ensemble models.
            </p>
            <div style="display:flex;justify-content:center;gap:12px;flex-wrap:wrap;">
                <span style="background:rgba(79,139,249,0.15);border:1px solid {COLORS['primary']};
                    color:{COLORS['primary']};padding:6px 18px;border-radius:20px;font-size:0.88rem;">
                    ✅ R² Score: 0.903
                </span>
                <span style="background:rgba(160,132,232,0.15);border:1px solid {COLORS['secondary']};
                    color:{COLORS['secondary']};padding:6px 18px;border-radius:20px;font-size:0.88rem;">
                    📊 20,640 Samples
                </span>
                <span style="background:rgba(33,197,93,0.15);border:1px solid {COLORS['success']};
                    color:{COLORS['success']};padding:6px 18px;border-radius:20px;font-size:0.88rem;">
                    🚀 HistGradientBoosting
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Quick-stat KPIs ──────────────────────────────────────────────────────
    render_kpi_banner([
        {"label": "Training Samples",  "value": "20,640",  "color": COLORS["primary"]},
        {"label": "Features Used",     "value": "9",       "color": COLORS["secondary"]},
        {"label": "Model R² Score",    "value": "0.903",   "color": COLORS["success"]},
        {"label": "RMSE",              "value": "~$35,947","color": COLORS["warning"]},
        {"label": "MAE",               "value": "~$24,459","color": COLORS["danger"]},
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two-column layout ────────────────────────────────────────────────────
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("### 🎯 Business Problem")
        st.markdown(
            """
            Real estate pricing is complex and driven by dozens of interdependent factors —
            location, property age, neighbourhood demographics, and proximity to amenities.

            This application solves the **core valuation problem**: given a set of property
            and neighbourhood attributes, predict the **median house value** for a California
            block group with high accuracy.

            **Who benefits?**
            - 🏦 Lenders assessing collateral risk
            - 🏡 Buyers making data-driven offers
            - 📈 Investors identifying undervalued markets
            - 🏛️ Policy makers understanding affordability
            """
        )

        st.markdown("### 🎯 Objectives")
        objectives = [
            "Build a high-accuracy regression model (R² > 0.90)",
            "Create a production-ready, user-friendly prediction interface",
            "Support both single and batch predictions via CSV upload",
            "Provide full EDA and model interpretability dashboards",
            "Demonstrate end-to-end ML engineering best practices",
        ]
        for obj in objectives:
            st.markdown(f"- ✅ {obj}")

    with col_right:
        st.markdown("### 🔬 Machine Learning Workflow")
        steps = [
            ("1️⃣", "Data Collection",     "California Housing dataset (20,640 records)"),
            ("2️⃣", "EDA",                 "Distributions, correlations, outlier analysis"),
            ("3️⃣", "Preprocessing",       "Median imputation, StandardScaler, OneHotEncoding"),
            ("4️⃣", "Baseline Models",     "Linear Regression, Ridge, Lasso"),
            ("5️⃣", "Model Selection (CV)","KFold cross-validation across 5 algorithms"),
            ("6️⃣", "Hyperparameter Tuning","GridSearchCV on HistGradientBoostingRegressor"),
            ("7️⃣", "Final Evaluation",    "RMSE ≈ $35,947 · MAE ≈ $24,459 · R² ≈ 0.903"),
            ("8️⃣", "Deployment",          "Streamlit Cloud–ready production application"),
        ]
        for emoji, step, desc in steps:
            st.markdown(
                f"""
                <div style="display:flex;align-items:flex-start;margin-bottom:10px;
                    background:{COLORS['card_bg']};border-radius:8px;padding:10px 14px;">
                    <span style="font-size:1.3rem;margin-right:12px;">{emoji}</span>
                    <div>
                        <div style="font-weight:600;color:{COLORS['text']};">{step}</div>
                        <div style="font-size:0.85rem;color:{COLORS['muted']};">{desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Technology Stack ─────────────────────────────────────────────────────
    st.markdown("### 🛠️ Technology Stack")
    tech_col1, tech_col2, tech_col3, tech_col4 = st.columns(4)
    techs = [
        (tech_col1, "🐍 Python 3.11+",      ["pandas", "numpy", "scikit-learn"]),
        (tech_col2, "🤖 Machine Learning",   ["HistGradientBoosting", "Pipeline", "ColumnTransformer"]),
        (tech_col3, "📊 Visualisation",      ["Plotly Express", "Plotly Graph Objects", "Streamlit"]),
        (tech_col4, "☁️ Deployment",         ["Streamlit Cloud", "GitHub Actions", "requirements.txt"]),
    ]
    for col, header, items in techs:
        with col:
            st.markdown(f"**{header}**")
            for item in items:
                st.markdown(f"<small>• {item}</small>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Architecture ─────────────────────────────────────────────────────────
    st.markdown("### 🏛️ Application Architecture")
    arch_col, feat_col = st.columns([1, 1], gap="large")

    with arch_col:
        st.code(
            """
house_price_prediction/
├── app.py              ← Streamlit entry point
├── config/
│   └── settings.py     ← Constants & feature meta
├── services/
│   └── model_service.py← Train, predict, CV
├── utils/
│   ├── data_utils.py   ← Data loading & stats
│   └── plot_utils.py   ← Plotly chart builders
├── components/
│   └── ui_components.py← Reusable Streamlit UI
└── pages/
    ├── home.py
    ├── prediction.py
    ├── batch_prediction.py
    ├── dataset_explorer.py
    ├── eda_dashboard.py
    ├── model_performance.py
    ├── feature_importance.py
    └── about.py
            """,
            language="text",
        )

    with feat_col:
        st.markdown("### ✨ Key Features")
        features = [
            ("💰", "Real-time Price Prediction",      "Interactive form with all 9 features"),
            ("📂", "Batch CSV Prediction",            "Upload hundreds of rows, download results"),
            ("📊", "Interactive EDA Dashboard",       "Full exploratory analysis with Plotly"),
            ("📉", "Model Performance Metrics",       "MAE, RMSE, R², residuals, CV results"),
            ("🧠", "Feature Importance",              "Understand what drives prices"),
            ("🗺️", "Geographic Visualisation",        "Prices mapped across California"),
            ("⚡", "Cached ML Pipeline",              "Fast response with st.cache_resource"),
            ("📱", "Responsive Design",               "Clean SaaS-style dark UI"),
        ]
        for icon, title, desc in features:
            st.markdown(
                f"""
                <div style="margin-bottom:10px;">
                    <span style="font-size:1.1rem;">{icon}</span>
                    <strong style="color:{COLORS['text']};"> {title}</strong>
                    <br><small style="color:{COLORS['muted']};margin-left:28px;">{desc}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Expected Output ───────────────────────────────────────────────────────
    st.markdown("### 📤 Expected Output")
    out_col1, out_col2, out_col3 = st.columns(3)
    with out_col1:
        st.info("**Single Prediction**\nEstimated price in USD with confidence level and feature breakdown.")
    with out_col2:
        st.info("**Batch Results**\nCSV with predictions for every uploaded row, plus summary stats.")
    with out_col3:
        st.info("**Model Insights**\nFeature importance rankings and model performance on held-out data.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(f"Built by **{DEVELOPER['name']}** · {DEVELOPER['role']} · [GitHub]({DEVELOPER['github']})")
