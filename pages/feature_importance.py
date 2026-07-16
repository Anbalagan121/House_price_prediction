"""
🧠 Feature Importance page – what drives California house prices.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui_components import render_kpi_banner, render_page_header
from config.settings import COLORS
from services.model_service import get_feature_importance
from utils.plot_utils import plot_feature_importance


def render(pipeline) -> None:
    render_page_header(
        "Feature Importance",
        "Understand which features drive California house price predictions.",
        "🧠",
    )

    # ── Load importance ────────────────────────────────────────────────────
    try:
        importance_df = get_feature_importance(pipeline)
    except Exception as e:
        st.error(f"❌ Could not extract feature importances: {e}")
        return

    total_features = len(importance_df)
    top_feature = importance_df.iloc[0]
    top_3 = importance_df.head(3)["feature"].tolist()

    # ── KPI Banner ─────────────────────────────────────────────────────────
    render_kpi_banner([
        {"label": "Total Features",  "value": str(total_features),                 "color": COLORS["primary"]},
        {"label": "Top Feature",     "value": top_feature["feature"].replace("_"," ").title(), "color": COLORS["success"]},
        {"label": "Top Importance",  "value": f"{top_feature['importance']:.4f}",  "color": COLORS["secondary"]},
        {"label": "Top 3 Cover",     "value": f"{importance_df.head(3)['importance'].sum()*100:.1f}%", "color": COLORS["warning"]},
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📊 Importance Chart", "📋 Importance Table", "💡 Insights"])

    # ── Tab 1: Chart ──────────────────────────────────────────────────────
    with tab1:
        top_n = st.slider("Number of features to display", 5, total_features, min(15, total_features))
        st.plotly_chart(plot_feature_importance(importance_df, top_n=top_n), use_container_width=True)

    # ── Tab 2: Table ──────────────────────────────────────────────────────
    with tab2:
        display_df = importance_df.copy()
        display_df["importance_pct"] = (display_df["importance"] / display_df["importance"].sum() * 100).round(2)
        display_df["cumulative_pct"] = display_df["importance_pct"].cumsum().round(2)
        display_df["feature"] = display_df["feature"].str.replace("_", " ").str.title()
        display_df.columns = ["Feature", "Importance Score", "Importance %", "Cumulative %"]
        display_df.insert(0, "Rank", range(1, len(display_df) + 1))

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Importance Score": st.column_config.ProgressColumn(
                    "Importance Score",
                    min_value=0,
                    max_value=float(display_df["Importance Score"].max()),
                ),
            },
        )

        # Download importance table
        csv = importance_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Importance Table",
            data=csv,
            file_name="feature_importance.csv",
            mime="text/csv",
        )

    # ── Tab 3: Insights ───────────────────────────────────────────────────
    with tab3:
        st.markdown("### 💡 Feature Importance Insights")

        insights = [
            (
                "📍 Location dominates",
                "median_income",
                f"**`{top_3[0].replace('_',' ').title()}`** is typically the strongest predictor. "
                "Wealthier neighbourhoods command consistently higher house prices — "
                "a well-documented socioeconomic pattern in California real estate.",
            ),
            (
                "🌊 Ocean proximity matters",
                "ocean_proximity",
                "Properties within **<1H OCEAN** and **NEAR OCEAN** categories command significant "
                "premiums. The `ocean_proximity` one-hot features capture this geographic premium.",
            ),
            (
                "📐 Density signals price",
                "households",
                "Block group density metrics (`total_rooms`, `households`, `population`) "
                "are correlated: high-density urban areas often have different price dynamics "
                "than sparse rural areas.",
            ),
            (
                "🏚️ Age is nuanced",
                "housing_median_age",
                "Older neighbourhoods near city centres can be more expensive than newer suburban "
                "developments — housing age alone is not a simple negative signal.",
            ),
        ]

        for icon_title, feature, explanation in insights:
            # Highlight if it's in the top 3
            is_top = any(feature in f for f in top_3)
            border_color = COLORS["success"] if is_top else COLORS["primary"]
            st.markdown(
                f"""
                <div style="
                    background:{COLORS['card_bg']};
                    border-left:4px solid {border_color};
                    border-radius:8px;
                    padding:16px 20px;
                    margin-bottom:14px;
                ">
                    <div style="font-size:1rem;font-weight:700;color:{COLORS['text']};margin-bottom:6px;">
                        {icon_title} {"✨ Top Feature" if is_top else ""}
                    </div>
                    <div style="font-size:0.9rem;color:{COLORS['muted']};line-height:1.6;">
                        {explanation}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.info(
            "ℹ️ Feature importances are computed from the **HistGradientBoostingRegressor** "
            "using its built-in `feature_importances_` attribute, which measures the total "
            "reduction in the loss function contributed by each feature across all trees."
        )
