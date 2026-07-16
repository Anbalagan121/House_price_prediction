"""
📈 EDA Dashboard – distributions, correlations, scatter, box plots, geo map.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui_components import render_page_header
from config.settings import COLORS, TARGET_COL
from utils.plot_utils import (
    plot_boxplot,
    plot_correlation_heatmap,
    plot_distribution,
    plot_geo_scatter,
    plot_ocean_price,
    plot_price_distribution,
    plot_scatter,
)


def render(df: pd.DataFrame) -> None:
    render_page_header(
        "EDA Dashboard",
        "Interactive Exploratory Data Analysis — understand your data before modelling.",
        "📈",
    )

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    feature_cols = [c for c in numeric_cols if c != TARGET_COL]

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Distributions",
        "🔥 Correlation",
        "🔵 Scatter Plots",
        "📦 Box Plots",
        "💰 Price Analysis",
        "🗺️ Geo Map",
    ])

    # ── Tab 1: Distributions ──────────────────────────────────────────────
    with tab1:
        st.markdown("#### Feature Distributions")
        st.markdown(
            "Select any numeric column to see its histogram distribution. "
            "The rug plot at the top shows individual data point densities."
        )

        col_select = st.selectbox(
            "Choose a feature", feature_cols, key="dist_col"
        )
        st.plotly_chart(plot_distribution(df, col_select), use_container_width=True)

        st.markdown("#### All Distributions – Overview")
        n_cols = 2
        chunks = [feature_cols[i:i+n_cols] for i in range(0, len(feature_cols), n_cols)]
        for chunk in chunks:
            cols = st.columns(n_cols, gap="medium")
            for col_widget, feat in zip(cols, chunk):
                with col_widget:
                    st.plotly_chart(
                        plot_distribution(df, feat),
                        use_container_width=True,
                        key=f"dist_{feat}",
                    )

    # ── Tab 2: Correlation Heatmap ────────────────────────────────────────
    with tab2:
        st.markdown("#### Correlation Heatmap")
        st.markdown(
            "Values close to **+1** indicate strong positive correlation, "
            "and close to **-1** indicate strong negative correlation."
        )
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)

        # Highest correlations with target
        corr = df[numeric_cols].corr()[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False)
        st.markdown(f"#### Correlation with `{TARGET_COL}`")
        corr_df = corr.reset_index()
        corr_df.columns = ["Feature", "Pearson Correlation"]
        corr_df["Strength"] = corr_df["Pearson Correlation"].apply(
            lambda x: "🟢 Strong" if abs(x) > 0.5 else ("🟡 Moderate" if abs(x) > 0.3 else "🔴 Weak")
        )
        st.dataframe(corr_df, use_container_width=True, hide_index=True)

    # ── Tab 3: Scatter Plots ──────────────────────────────────────────────
    with tab3:
        st.markdown("#### Scatter Plot Explorer")
        sc1, sc2, sc3 = st.columns([1, 1, 1])
        with sc1:
            x_axis = st.selectbox("X-axis", feature_cols, index=feature_cols.index("median_income") if "median_income" in feature_cols else 0, key="scatter_x")
        with sc2:
            y_axis = st.selectbox("Y-axis", [TARGET_COL] + feature_cols, index=0, key="scatter_y")
        with sc3:
            color_col = st.selectbox("Colour by", ["None"] + numeric_cols, index=0, key="scatter_color")

        color = None if color_col == "None" else color_col
        st.plotly_chart(
            plot_scatter(df, x_axis, y_axis, color=color),
            use_container_width=True,
        )

        st.info(
            "💡 **Key insight:** `median_income` has the strongest positive correlation "
            "with `median_house_value` among all features."
        )

        # Pre-built insightful scatter plots
        st.markdown("#### Pre-built Insights")
        pc1, pc2 = st.columns(2)
        with pc1:
            st.plotly_chart(plot_scatter(df, "median_income", TARGET_COL, color=TARGET_COL), use_container_width=True)
        with pc2:
            st.plotly_chart(plot_scatter(df, "housing_median_age", TARGET_COL, color="households"), use_container_width=True)

    # ── Tab 4: Box Plots ──────────────────────────────────────────────────
    with tab4:
        st.markdown("#### Box Plot Explorer")
        bp1, bp2 = st.columns(2)
        with bp1:
            box_y = st.selectbox("Numeric variable (Y)", numeric_cols, index=numeric_cols.index(TARGET_COL) if TARGET_COL in numeric_cols else 0, key="box_y")
        with bp2:
            box_x = st.selectbox("Group by (categorical)", ["None", "ocean_proximity"], key="box_x")

        x_val = None if box_x == "None" else box_x
        st.plotly_chart(plot_boxplot(df, box_y, x_val), use_container_width=True)

        # Price by ocean proximity
        st.markdown("#### House Price by Ocean Proximity")
        st.plotly_chart(plot_boxplot(df, TARGET_COL, "ocean_proximity"), use_container_width=True)

    # ── Tab 5: Price Analysis ─────────────────────────────────────────────
    with tab5:
        st.markdown("#### House Price Distribution")
        st.plotly_chart(plot_price_distribution(df), use_container_width=True)

        st.markdown("#### Average Price by Ocean Proximity")
        st.plotly_chart(plot_ocean_price(df), use_container_width=True)

        # Price percentiles
        pc_data = df[TARGET_COL].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
        pc_df = pd.DataFrame({
            "Percentile": ["10th", "25th", "50th (Median)", "75th", "90th", "95th", "99th"],
            "House Value ($)": [f"${v:,.0f}" for v in pc_data.values],
        })
        st.markdown("#### Price Percentiles")
        st.dataframe(pc_df, use_container_width=True, hide_index=True)

    # ── Tab 6: Geographic Map ─────────────────────────────────────────────
    with tab6:
        st.markdown("#### California House Price Map")
        st.markdown(
            "Each point represents a block group. Colour and size indicate "
            "**median house value** (brighter = higher price)."
        )

        sample_size = st.slider(
            "Number of points to display",
            min_value=1000,
            max_value=10000,
            value=5000,
            step=500,
            key="geo_sample",
        )

        try:
            st.plotly_chart(
                plot_geo_scatter(df, sample_n=sample_size),
                use_container_width=True,
            )
        except Exception:
            # Fallback: plain latitude/longitude scatter if mapbox fails
            st.plotly_chart(
                plot_scatter(df, "longitude", "latitude", color=TARGET_COL, sample_n=sample_size),
                use_container_width=True,
            )
