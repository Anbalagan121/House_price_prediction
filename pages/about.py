"""
📋 About page – developer profile, skills, tech stack, future plans.
"""

from __future__ import annotations

import streamlit as st

from components.ui_components import render_badge_row, render_page_header
from config.settings import COLORS, DEVELOPER


def render() -> None:
    render_page_header(
        "About",
        "About the developer and this project.",
        "📋",
    )

    col_left, col_right = st.columns([1, 2], gap="large")

    # ── Developer Card ────────────────────────────────────────────────────
    with col_left:
        st.markdown(
            f"""
            <div style="
                background:{COLORS['card_bg']};
                border-radius:16px;
                padding:32px 24px;
                text-align:center;
                border:1px solid rgba(79,139,249,0.25);
            ">
                <div style="font-size:4rem;margin-bottom:12px;">👨‍💻</div>
                <h3 style="color:{COLORS['text']};margin:0 0 4px;">{DEVELOPER['name']}</h3>
                <div style="
                    background:linear-gradient(90deg,{COLORS['primary']},{COLORS['secondary']});
                    -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;
                    font-weight:600;
                    font-size:1rem;
                    margin-bottom:16px;
                ">{DEVELOPER['role']}</div>
                <p style="color:{COLORS['muted']};font-size:0.88rem;line-height:1.6;">
                    {DEVELOPER['bio']}
                </p>
                <a href="{DEVELOPER['github']}" target="_blank" style="
                    display:inline-block;
                    margin-top:16px;
                    background:rgba(79,139,249,0.15);
                    border:1px solid {COLORS['primary']};
                    color:{COLORS['primary']};
                    padding:8px 20px;
                    border-radius:20px;
                    text-decoration:none;
                    font-size:0.88rem;
                    font-weight:600;
                ">🐙 GitHub Profile</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── About content ─────────────────────────────────────────────────────
    with col_right:
        st.markdown("### 🎯 Skills & Expertise")
        render_badge_row([
            "Python", "Machine Learning", "Deep Learning", "NLP",
            "Computer Vision", "Data Engineering", "MLOps",
            "Streamlit", "FastAPI", "SQL", "Pandas", "NumPy",
        ])

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("### 🛠️ Technologies Used in This Project")
        tech_items = [
            ("🐍", "Python 3.11+",                    "Core programming language"),
            ("📊", "scikit-learn",                    "ML pipeline, preprocessing, HistGBR model"),
            ("🌊", "Streamlit",                       "Web application framework"),
            ("📈", "Plotly / Plotly Express",         "Interactive data visualisation"),
            ("🐼", "Pandas / NumPy",                  "Data manipulation and computation"),
            ("☁️", "Streamlit Cloud",                 "Free production deployment"),
            ("🐙", "GitHub",                          "Version control and CI"),
        ]

        for icon, tech, desc in tech_items:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;
                    background:{COLORS['card_bg']};border-radius:8px;
                    padding:10px 16px;margin-bottom:8px;">
                    <span style="font-size:1.3rem;margin-right:12px;">{icon}</span>
                    <div>
                        <strong style="color:{COLORS['text']};">{tech}</strong>
                        <span style="color:{COLORS['muted']};font-size:0.85rem;"> — {desc}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Project Description ───────────────────────────────────────────────
    st.markdown("### 📝 Project Description")
    st.markdown(
        """
        This application transforms a **Jupyter Notebook ML experiment** into a
        **production-ready AI web application** following software engineering best practices.

        The project demonstrates the complete ML engineering lifecycle:

        - **Research** → EDA, feature engineering, model selection in the notebook
        - **Engineering** → Modular Python code with clean architecture
        - **Productionisation** → Streamlit app with caching, error handling, type hints
        - **Deployment** → Ready for Streamlit Cloud / Docker deployment

        The underlying dataset is the famous **California Housing dataset** from the 1990 US Census,
        widely used as a benchmark for regression models.
        """
    )

    # ── Future Improvements ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🚀 Future Improvements")

    future_items = [
        ("🤖", "SHAP explanations",         "Add SHAP (SHapley Additive exPlanations) for individual prediction explainability"),
        ("🗺️", "Interactive map predictions","Click on a California map to set coordinates for prediction"),
        ("📡", "REST API backend",           "Expose predictions via FastAPI with OpenAPI docs"),
        ("🔄", "Model retraining pipeline",  "Automated retraining when new data arrives with MLflow tracking"),
        ("📱", "Mobile-responsive theme",    "Optimised mobile UI for on-the-go access"),
        ("🏘️", "Zillow API integration",     "Cross-validate predictions against real Zillow listings"),
        ("📊", "LightGBM / XGBoost",        "Compare against additional boosting algorithms"),
        ("🐳", "Docker containerisation",    "Package app in Docker for reproducible cloud deployment"),
    ]

    fi_col1, fi_col2 = st.columns(2)
    for i, (icon, title, desc) in enumerate(future_items):
        col = fi_col1 if i % 2 == 0 else fi_col2
        with col:
            st.markdown(
                f"""
                <div style="background:{COLORS['card_bg']};border-radius:8px;
                    padding:12px 16px;margin-bottom:10px;
                    border-left:3px solid {COLORS['secondary']};">
                    <div style="font-size:0.95rem;font-weight:600;color:{COLORS['text']};">
                        {icon} {title}
                    </div>
                    <div style="font-size:0.82rem;color:{COLORS['muted']};margin-top:4px;">
                        {desc}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Contact ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📬 Contact")

    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        st.markdown(
            f"""
            <div style="background:{COLORS['card_bg']};border-radius:8px;padding:20px;text-align:center;">
                <div style="font-size:2rem;">🐙</div>
                <div style="font-weight:600;color:{COLORS['text']};margin:8px 0 4px;">GitHub</div>
                <a href="{DEVELOPER['github']}" target="_blank"
                    style="color:{COLORS['primary']};font-size:0.88rem;text-decoration:none;">
                    github.com/Anbalagan121
                </a>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cc2:
        st.markdown(
            f"""
            <div style="background:{COLORS['card_bg']};border-radius:8px;padding:20px;text-align:center;">
                <div style="font-size:2rem;">💼</div>
                <div style="font-weight:600;color:{COLORS['text']};margin:8px 0 4px;">Role</div>
                <div style="color:{COLORS['muted']};font-size:0.88rem;">{DEVELOPER['role']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cc3:
        st.markdown(
            f"""
            <div style="background:{COLORS['card_bg']};border-radius:8px;padding:20px;text-align:center;">
                <div style="font-size:2rem;">🤝</div>
                <div style="font-weight:600;color:{COLORS['text']};margin:8px 0 4px;">Open to</div>
                <div style="color:{COLORS['muted']};font-size:0.88rem;">
                    AI/ML collaborations<br>& opportunities
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(
        f"© 2024 {DEVELOPER['name']} · House Price Intelligence v1.0.0 · "
        "Built with ❤️ using Streamlit & scikit-learn"
    )
