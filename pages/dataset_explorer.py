"""
📊 Dataset Explorer page – preview, schema, missing values, distributions.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui_components import render_kpi_banner, render_page_header
from config.settings import COLORS, TARGET_COL
from utils.data_utils import get_dataset_stats
from utils.plot_utils import plot_distribution, plot_ocean_price


def render(df: pd.DataFrame) -> None:
    render_page_header(
        "Dataset Explorer",
        "Explore the California Housing dataset used to train the model.",
        "📊",
    )

    stats = get_dataset_stats(df)

    # ── High-level KPIs ───────────────────────────────────────────────────
    render_kpi_banner([
        {"label": "Total Records",    "value": f"{stats['n_rows']:,}",         "color": COLORS["primary"]},
        {"label": "Total Features",   "value": str(stats['n_cols']),           "color": COLORS["secondary"]},
        {"label": "Missing Values",   "value": str(int(stats['missing'].sum())),"color": COLORS["warning"]},
        {"label": "Duplicate Rows",   "value": str(stats['duplicates']),       "color": COLORS["danger"]},
        {"label": "Numeric Columns",  "value": str(len(stats['numeric_cols'])), "color": COLORS["success"]},
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["👀 Preview", "📋 Schema", "❓ Missing Values", "📈 Statistics", "📊 Charts"]
    )

    # ── Tab 1: Preview ────────────────────────────────────────────────────
    with tab1:
        st.markdown("#### Dataset Preview")
        n_rows = st.slider("Rows to display", 5, 100, 20, key="preview_rows")
        st.dataframe(df.head(n_rows), use_container_width=True)

        with st.expander("🔢 Dataset Shape & Info"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", f"{stats['n_rows']:,}")
            c2.metric("Columns", str(stats['n_cols']))
            c3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    # ── Tab 2: Schema ─────────────────────────────────────────────────────
    with tab2:
        st.markdown("#### Column Schema")
        schema_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Count": df.notnull().sum().values,
            "Null Count": df.isnull().sum().values,
            "Null %": (df.isnull().sum() / len(df) * 100).round(2).values,
            "Unique Values": df.nunique().values,
            "Role": [
                "🎯 Target" if col == TARGET_COL
                else ("🔢 Numeric Feature" if col in stats["numeric_cols"] else "🏷️ Categorical Feature")
                for col in df.columns
            ],
        })
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

        st.markdown("#### Categorical Columns – Value Counts")
        for col, vc in stats["cat_value_counts"].items():
            with st.expander(f"📌 `{col}` ({len(vc)} unique values)"):
                vc_df = vc.reset_index()
                vc_df.columns = [col, "Count"]
                vc_df["Percentage"] = (vc_df["Count"] / vc_df["Count"].sum() * 100).round(2)
                st.dataframe(vc_df, use_container_width=True, hide_index=True)

    # ── Tab 3: Missing Values ─────────────────────────────────────────────
    with tab3:
        st.markdown("#### Missing Value Analysis")
        miss_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Count": stats["missing"].values,
            "Missing %": stats["missing_pct"].values,
            "Status": [
                "🔴 Has Nulls" if v > 0 else "🟢 Complete"
                for v in stats["missing"].values
            ],
        }).sort_values("Missing Count", ascending=False)

        st.dataframe(miss_df, use_container_width=True, hide_index=True)

        total_missing = int(stats["missing"].sum())
        if total_missing == 0:
            st.success("✅ No missing values in this dataset!")
        else:
            st.warning(
                f"⚠️ {total_missing:,} missing values detected. "
                "The pipeline handles these via **median imputation** for numeric columns."
            )

    # ── Tab 4: Statistical Summary ────────────────────────────────────────
    with tab4:
        st.markdown("#### Descriptive Statistics (Numeric Columns)")
        st.dataframe(
            stats["describe_num"].style.format("{:.3f}"),
            use_container_width=True,
        )

        st.markdown("#### Quantile Breakdown")
        quantiles = df.select_dtypes(include="number").quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        st.dataframe(quantiles.style.format("{:.3f}"), use_container_width=True)

    # ── Tab 5: Charts ─────────────────────────────────────────────────────
    with tab5:
        st.markdown("#### Feature Distribution")
        numeric_cols = [c for c in stats["numeric_cols"] if c != TARGET_COL]
        col_choice = st.selectbox("Select a column to visualise", numeric_cols)
        st.plotly_chart(plot_distribution(df, col_choice), use_container_width=True)

        st.markdown("#### Average Price by Ocean Proximity")
        st.plotly_chart(plot_ocean_price(df), use_container_width=True)
