"""
💰 Price Prediction page – interactive single-house prediction form.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui_components import render_page_header
from config.settings import COLORS, FEATURE_META
from services.model_service import estimate_confidence, get_feature_importance, predict_single
from utils.data_utils import format_currency


def render(pipeline, metrics: dict) -> None:
    render_page_header(
        "House Price Prediction",
        "Fill in the property details below to get an instant AI-powered valuation.",
        "💰",
    )

    r2 = metrics.get("R2", 0.9)
    confidence_pct, confidence_label = estimate_confidence(r2)

    # ── Instructions expander ─────────────────────────────────────────────
    with st.expander("ℹ️ How to use this form", expanded=False):
        st.markdown(
            """
            1. Adjust the sliders and dropdowns to match the property details.
            2. Click **Predict House Price** when ready.
            3. The model uses the exact same pipeline as the research notebook.

            **Tip:** *Longitude* and *Latitude* define where in California the property is located.
            *Median Income* is in **tens of thousands USD** (e.g. 5.0 = $50,000/year).
            """
        )

    # ── Input form ────────────────────────────────────────────────────────
    with st.form("prediction_form"):
        st.markdown("### 📋 Property Details")

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("**📍 Location**")
            longitude = st.slider(
                FEATURE_META["longitude"]["label"],
                min_value=float(FEATURE_META["longitude"]["min"]),
                max_value=float(FEATURE_META["longitude"]["max"]),
                value=float(FEATURE_META["longitude"]["default"]),
                step=float(FEATURE_META["longitude"]["step"]),
                help=FEATURE_META["longitude"]["help"],
            )
            latitude = st.slider(
                FEATURE_META["latitude"]["label"],
                min_value=float(FEATURE_META["latitude"]["min"]),
                max_value=float(FEATURE_META["latitude"]["max"]),
                value=float(FEATURE_META["latitude"]["default"]),
                step=float(FEATURE_META["latitude"]["step"]),
                help=FEATURE_META["latitude"]["help"],
            )
            ocean_proximity = st.selectbox(
                FEATURE_META["ocean_proximity"]["label"],
                options=FEATURE_META["ocean_proximity"]["options"],
                index=0,
                help=FEATURE_META["ocean_proximity"]["help"],
            )
            housing_median_age = st.slider(
                FEATURE_META["housing_median_age"]["label"],
                min_value=int(FEATURE_META["housing_median_age"]["min"]),
                max_value=int(FEATURE_META["housing_median_age"]["max"]),
                value=int(FEATURE_META["housing_median_age"]["default"]),
                step=1,
                help=FEATURE_META["housing_median_age"]["help"],
            )

        with col2:
            st.markdown("**🏘️ Block Group Statistics**")
            median_income = st.slider(
                FEATURE_META["median_income"]["label"],
                min_value=float(FEATURE_META["median_income"]["min"]),
                max_value=float(FEATURE_META["median_income"]["max"]),
                value=float(FEATURE_META["median_income"]["default"]),
                step=0.05,
                help=FEATURE_META["median_income"]["help"],
            )
            total_rooms = st.number_input(
                FEATURE_META["total_rooms"]["label"],
                min_value=int(FEATURE_META["total_rooms"]["min"]),
                max_value=int(FEATURE_META["total_rooms"]["max"]),
                value=int(FEATURE_META["total_rooms"]["default"]),
                step=10,
                help=FEATURE_META["total_rooms"]["help"],
            )
            total_bedrooms = st.number_input(
                FEATURE_META["total_bedrooms"]["label"],
                min_value=int(FEATURE_META["total_bedrooms"]["min"]),
                max_value=int(FEATURE_META["total_bedrooms"]["max"]),
                value=int(FEATURE_META["total_bedrooms"]["default"]),
                step=5,
                help=FEATURE_META["total_bedrooms"]["help"],
            )
            population = st.number_input(
                FEATURE_META["population"]["label"],
                min_value=int(FEATURE_META["population"]["min"]),
                max_value=int(FEATURE_META["population"]["max"]),
                value=int(FEATURE_META["population"]["default"]),
                step=10,
                help=FEATURE_META["population"]["help"],
            )
            households = st.number_input(
                FEATURE_META["households"]["label"],
                min_value=int(FEATURE_META["households"]["min"]),
                max_value=int(FEATURE_META["households"]["max"]),
                value=int(FEATURE_META["households"]["default"]),
                step=5,
                help=FEATURE_META["households"]["help"],
            )

        submitted = st.form_submit_button(
            "🔮 Predict House Price",
            use_container_width=True,
            type="primary",
        )

    # ── Prediction result ─────────────────────────────────────────────────
    if submitted:
        input_dict = {
            "longitude":          longitude,
            "latitude":           latitude,
            "housing_median_age": housing_median_age,
            "total_rooms":        float(total_rooms),
            "total_bedrooms":     float(total_bedrooms),
            "population":         float(population),
            "households":         float(households),
            "median_income":      median_income,
            "ocean_proximity":    ocean_proximity,
        }

        with st.spinner("🤖 Analysing property data…"):
            try:
                price = predict_single(pipeline, input_dict)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                return

        # Success toast
        st.toast(f"Prediction ready! {format_currency(price)}", icon="🏠")

        # ── Big price display ─────────────────────────────────────────
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, {COLORS['dark_bg']}, #1a2a44);
                border: 2px solid {COLORS['primary']};
                border-radius: 16px;
                padding: 36px;
                text-align: center;
                margin: 24px 0;
                box-shadow: 0 0 24px rgba(79,139,249,0.25);
            ">
                <div style="color:{COLORS['muted']};font-size:0.95rem;margin-bottom:8px;">
                    🏠 Estimated Median House Value
                </div>
                <div style="
                    font-size: 3rem;
                    font-weight: 900;
                    background: linear-gradient(90deg, {COLORS['primary']}, {COLORS['secondary']});
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    margin-bottom: 12px;
                ">
                    {format_currency(price)}
                </div>
                <div style="color:{COLORS['success']};font-size:0.95rem;">
                    ✅ Prediction Confidence: <strong>{confidence_label}</strong>
                    &nbsp;({confidence_pct:.1f}% based on R² = {r2:.3f})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Metric row ────────────────────────────────────────────────
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Predicted Price", format_currency(price))
        m_col2.metric("Model R²", f"{r2:.3f}")
        m_col3.metric("MAE (avg error)", format_currency(metrics.get("MAE", 0)))
        m_col4.metric("RMSE", format_currency(metrics.get("RMSE", 0)))

        # ── Input summary ─────────────────────────────────────────────
        with st.expander("📋 Input Summary", expanded=True):
            summary_df = pd.DataFrame(
                [(k.replace("_", " ").title(), v) for k, v in input_dict.items()],
                columns=["Feature", "Value"],
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # ── Key factors (feature importance) ─────────────────────────
        with st.expander("🧠 Key Factors Influencing This Prediction", expanded=False):
            try:
                importance_df = get_feature_importance(pipeline)
                top5 = importance_df.head(5)
                st.markdown("**Top 5 features driving the model's prediction:**")
                for _, row in top5.iterrows():
                    pct = row["importance"] / importance_df["importance"].sum() * 100
                    feature_name = row["feature"].replace("_", " ").title()
                    st.markdown(
                        f"""
                        <div style="display:flex;align-items:center;margin-bottom:8px;">
                            <div style="width:180px;font-size:0.88rem;color:{COLORS['text']};">{feature_name}</div>
                            <div style="flex:1;background:{COLORS['card_bg']};
                                border-radius:4px;height:14px;overflow:hidden;margin:0 12px;">
                                <div style="width:{pct:.1f}%;height:100%;
                                    background:linear-gradient(90deg,{COLORS['primary']},{COLORS['secondary']});
                                    border-radius:4px;"></div>
                            </div>
                            <div style="font-size:0.85rem;color:{COLORS['muted']};width:50px;text-align:right;">
                                {pct:.1f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception:
                st.info("Feature importance unavailable for this model configuration.")

        # ── Helpful context ────────────────────────────────────────────
        st.info(
            f"ℹ️ **Model accuracy context:** The model has a mean absolute error of "
            f"{format_currency(metrics.get('MAE', 24459))} on held-out test data. "
            f"Actual prices may vary by approximately this amount."
        )
