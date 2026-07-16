"""
📂 Batch Prediction page – upload CSV, bulk-predict, download results.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

from components.ui_components import (
    render_kpi_banner,
    render_page_header,
    render_warning_box,
)
from config.settings import ALL_FEATURES, COLORS
from services.model_service import predict_batch
from utils.data_utils import format_currency, sample_batch_csv, validate_batch_upload


def render(pipeline, df_full: pd.DataFrame) -> None:
    render_page_header(
        "Batch Prediction",
        "Upload a CSV file to predict house prices for multiple properties at once.",
        "📂",
    )

    # ── Instructions ──────────────────────────────────────────────────────
    with st.expander("📖 How to use Batch Prediction", expanded=False):
        st.markdown(
            f"""
            **Required CSV columns:**
            ```
            {", ".join(ALL_FEATURES)}
            ```

            - `ocean_proximity` must be one of: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`
            - Missing numeric values will be automatically imputed (median strategy)
            - Download the **sample template** below to get started quickly
            """
        )

    # ── Sample template download ───────────────────────────────────────────
    sample_df = sample_batch_csv(df_full, n=10)
    csv_template = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Sample Template (10 rows)",
        data=csv_template,
        file_name="batch_template.csv",
        mime="text/csv",
    )

    st.markdown("---")

    # ── File uploader ─────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        help="The CSV must contain all 9 feature columns listed above.",
    )

    if uploaded_file is None:
        st.markdown(
            f"""
            <div style="
                background:{COLORS['card_bg']};
                border:2px dashed rgba(79,139,249,0.4);
                border-radius:12px;
                padding:40px;
                text-align:center;
                color:{COLORS['muted']};
                margin-top:16px;
            ">
                <div style="font-size:2.5rem;margin-bottom:8px;">📂</div>
                <div style="font-size:1rem;">Drag & drop or click above to upload your CSV</div>
                <div style="font-size:0.85rem;margin-top:4px;">
                    Download the sample template above for the correct format
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ── Load and validate ─────────────────────────────────────────────────
    try:
        upload_df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Could not read CSV: {e}")
        return

    is_valid, error_msg = validate_batch_upload(upload_df)
    if not is_valid:
        render_warning_box(f"Invalid file: {error_msg}")
        return

    st.success(f"✅ File loaded successfully — **{len(upload_df):,} rows** detected.")

    # ── Preview ───────────────────────────────────────────────────────────
    with st.expander("👀 Preview uploaded data", expanded=True):
        st.dataframe(upload_df[ALL_FEATURES].head(10), use_container_width=True)

    # ── Run predictions ───────────────────────────────────────────────────
    with st.spinner("🤖 Running predictions on all rows…"):
        try:
            preds = predict_batch(pipeline, upload_df)
        except Exception as e:
            st.error(f"❌ Batch prediction failed: {e}")
            return

    result_df = upload_df[ALL_FEATURES].copy()
    result_df["predicted_price"] = preds
    result_df["predicted_price_formatted"] = result_df["predicted_price"].apply(format_currency)

    # ── Summary KPIs ──────────────────────────────────────────────────────
    st.markdown("### 📊 Prediction Summary")
    render_kpi_banner([
        {"label": "Properties Analysed", "value": f"{len(result_df):,}",          "color": COLORS["primary"]},
        {"label": "Average Price",        "value": format_currency(np.mean(preds)), "color": COLORS["secondary"]},
        {"label": "Highest Prediction",   "value": format_currency(np.max(preds)),  "color": COLORS["success"]},
        {"label": "Lowest Prediction",    "value": format_currency(np.min(preds)),  "color": COLORS["warning"]},
        {"label": "Std Deviation",        "value": format_currency(np.std(preds)),  "color": COLORS["danger"]},
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Statistics table ──────────────────────────────────────────────────
    with st.expander("📈 Detailed Statistics", expanded=False):
        stats = pd.Series(preds).describe()
        stats_df = pd.DataFrame({
            "Statistic": ["Count", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max"],
            "Value": [
                f"{stats['count']:.0f}",
                format_currency(stats["mean"]),
                format_currency(stats["std"]),
                format_currency(stats["min"]),
                format_currency(stats["25%"]),
                format_currency(stats["50%"]),
                format_currency(stats["75%"]),
                format_currency(stats["max"]),
            ],
        })
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

    # ── Price distribution chart ───────────────────────────────────────────
    import plotly.express as px
    fig = px.histogram(
        x=preds,
        nbins=40,
        title="Distribution of Predicted Prices",
        labels={"x": "Predicted Price ($)"},
        color_discrete_sequence=[COLORS["primary"]],
        opacity=0.85,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"]),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Full results table ─────────────────────────────────────────────────
    st.markdown("### 📋 All Predictions")
    display_df = result_df.copy()
    display_df.insert(0, "Row #", range(1, len(display_df) + 1))
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            "predicted_price": st.column_config.NumberColumn(
                "Predicted Price ($)", format="$%,.0f"
            ),
            "predicted_price_formatted": "Formatted Price",
        },
    )

    # ── Download results ───────────────────────────────────────────────────
    output_csv = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Predictions as CSV",
        data=output_csv,
        file_name="house_price_predictions.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )
