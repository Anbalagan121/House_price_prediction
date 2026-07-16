"""
📉 Model Performance page – metrics, residuals, actual vs predicted, CV scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.ui_components import render_kpi_banner, render_page_header
from config.settings import COLORS
from services.model_service import get_cv_scores
from utils.data_utils import format_currency
from utils.plot_utils import plot_actual_vs_predicted, plot_cv_scores, plot_residuals


def render(pipeline, metrics: dict, X_test, y_test, y_pred, df_full) -> None:
    render_page_header(
        "Model Performance",
        "Evaluation metrics and diagnostics for the trained HistGradientBoosting model.",
        "📉",
    )

    mae  = metrics.get("MAE", 0)
    mse  = metrics.get("MSE", 0)
    rmse = metrics.get("RMSE", 0)
    r2   = metrics.get("R2", 0)

    # ── KPI Banner ─────────────────────────────────────────────────────────
    render_kpi_banner([
        {"label": "R² Score",   "value": f"{r2:.4f}",              "color": COLORS["success"]},
        {"label": "RMSE",       "value": format_currency(rmse),    "color": COLORS["primary"]},
        {"label": "MAE",        "value": format_currency(mae),     "color": COLORS["secondary"]},
        {"label": "MSE",        "value": f"{mse:,.0f}",            "color": COLORS["warning"]},
        {"label": "Test Rows",  "value": f"{len(y_test):,}",       "color": COLORS["muted"]},
    ])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Interpretation guide ───────────────────────────────────────────────
    with st.expander("📖 How to interpret these metrics", expanded=False):
        st.markdown(
            f"""
            | Metric | Value | Interpretation |
            |--------|-------|----------------|
            | **R² Score** | {r2:.4f} | Model explains **{r2*100:.1f}%** of the variance in house prices |
            | **RMSE** | {format_currency(rmse)} | On average, predictions deviate by **{format_currency(rmse)}** |
            | **MAE** | {format_currency(mae)} | Median absolute deviation is **{format_currency(mae)}** |
            | **MSE** | {mse:,.0f} | Mean squared error (larger penalties for big misses) |

            An **R² of {r2:.3f}** is considered **excellent** for housing price prediction.
            """
        )

    # ── Chart tabs ─────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 Actual vs Predicted",
        "🔵 Residuals",
        "🔄 Cross-Validation",
        "📋 Detailed Metrics",
    ])

    y_true_arr = np.asarray(y_test)
    y_pred_arr = np.asarray(y_pred)

    # ── Tab 1: Actual vs Predicted ─────────────────────────────────────────
    with tab1:
        st.markdown(
            "Points closer to the **green dashed diagonal** indicate more accurate predictions."
        )
        st.plotly_chart(
            plot_actual_vs_predicted(y_true_arr, y_pred_arr),
            use_container_width=True,
        )

    # ── Tab 2: Residuals ──────────────────────────────────────────────────
    with tab2:
        st.markdown(
            "Residuals should be **randomly scattered around zero** — any pattern "
            "indicates systematic bias in the model."
        )
        st.plotly_chart(
            plot_residuals(y_true_arr, y_pred_arr),
            use_container_width=True,
        )

        # Residual statistics
        residuals = y_true_arr - y_pred_arr
        res_col1, res_col2, res_col3, res_col4 = st.columns(4)
        res_col1.metric("Mean Residual",   format_currency(float(np.mean(residuals))))
        res_col2.metric("Std Residual",    format_currency(float(np.std(residuals))))
        res_col3.metric("Max Residual",    format_currency(float(np.max(residuals))))
        res_col4.metric("Min Residual",    format_currency(float(np.min(residuals))))

    # ── Tab 3: Cross-Validation ───────────────────────────────────────────
    with tab3:
        st.markdown("#### 5-Fold Cross-Validation RMSE")
        st.markdown(
            "Cross-validation measures how well the model generalises. "
            "Lower and more consistent RMSE across folds is better."
        )

        with st.spinner("Computing cross-validation scores (may take ~30 seconds)…"):
            try:
                cv_scores = get_cv_scores(
                    df_full[["longitude","latitude","housing_median_age",
                             "total_rooms","total_bedrooms","population",
                             "households","median_income","ocean_proximity",
                             "median_house_value"]]
                )

                st.plotly_chart(plot_cv_scores(cv_scores), use_container_width=True)

                cv_col1, cv_col2, cv_col3 = st.columns(3)
                cv_col1.metric("Mean CV RMSE",  format_currency(float(np.mean(cv_scores))))
                cv_col2.metric("Std CV RMSE",   format_currency(float(np.std(cv_scores))))
                cv_col3.metric("Best Fold RMSE",format_currency(float(np.min(cv_scores))))

                cv_df = pd.DataFrame({
                    "Fold": [f"Fold {i+1}" for i in range(len(cv_scores))],
                    "RMSE ($)": [f"{s:,.0f}" for s in cv_scores],
                })
                st.dataframe(cv_df, use_container_width=True, hide_index=True)

            except Exception as e:
                st.warning(f"⚠️ Cross-validation could not be computed: {e}")

    # ── Tab 4: Detailed Metrics ───────────────────────────────────────────
    with tab4:
        st.markdown("#### Complete Evaluation Report")

        # Error distribution table
        thresholds = [5_000, 10_000, 25_000, 50_000, 100_000]
        abs_errors = np.abs(y_true_arr - y_pred_arr)
        rows = []
        for t in thresholds:
            pct = float(np.mean(abs_errors <= t) * 100)
            rows.append({"Error Threshold": format_currency(t), "% Predictions Within": f"{pct:.1f}%"})

        st.markdown("**Prediction accuracy by error band:**")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Model details
        st.markdown("#### Model Configuration")
        st.json({
            "algorithm": "HistGradientBoostingRegressor",
            "l2_regularization": 0.1,
            "max_leaf_nodes": 63,
            "preprocessing": {
                "numeric": "SimpleImputer(median) → StandardScaler",
                "categorical": "SimpleImputer(most_frequent) → OneHotEncoder",
            },
            "train_test_split": "80% / 20%",
            "random_state": 42,
        })
