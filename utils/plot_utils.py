"""
Reusable Plotly chart builders for the Streamlit pages.
All functions return plotly Figure objects ready for st.plotly_chart().
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import COLORS, TARGET_COL

# ─── Common layout ────────────────────────────────────────────────────────────
_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=COLORS["text"], family="Inter, sans-serif"),
    margin=dict(l=40, r=20, t=50, b=40),
)


def _apply_layout(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(title=title, **_LAYOUT)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.2)")
    return fig


# ─── Distribution / histogram ─────────────────────────────────────────────────

def plot_distribution(df: pd.DataFrame, col: str) -> go.Figure:
    """Histogram with marginal rug for a single numeric column."""
    fig = px.histogram(
        df,
        x=col,
        nbins=50,
        marginal="rug",
        color_discrete_sequence=[COLORS["primary"]],
        opacity=0.85,
        title=f"Distribution of {col}",
    )
    fig.update_traces(marker_line_width=0.3, marker_line_color="white")
    return _apply_layout(fig)


# ─── Correlation heatmap ──────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Plotly correlation heatmap for all numeric columns."""
    num_df = df.select_dtypes(include="number")
    corr = num_df.corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Correlation Heatmap",
    )
    fig.update_traces(textfont_size=10)
    return _apply_layout(fig)


# ─── Scatter plot ─────────────────────────────────────────────────────────────

def plot_scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    sample_n: int = 5000,
) -> go.Figure:
    """Scatter plot with optional color dimension and auto-sampling for perf."""
    data = df.sample(min(sample_n, len(df)), random_state=42)
    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        opacity=0.5,
        title=f"{y} vs {x}",
        color_continuous_scale="Viridis",
    )
    return _apply_layout(fig)


# ─── Box plot ─────────────────────────────────────────────────────────────────

def plot_boxplot(df: pd.DataFrame, y: str, x: str | None = None) -> go.Figure:
    """Box plot; optionally grouped by a categorical column."""
    fig = px.box(
        df,
        y=y,
        x=x,
        color=x,
        color_discrete_sequence=px.colors.qualitative.Plotly,
        title=f"Box Plot: {y}" + (f" by {x}" if x else ""),
    )
    return _apply_layout(fig)


# ─── Price distribution ───────────────────────────────────────────────────────

def plot_price_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram + KDE of the target variable."""
    fig = px.histogram(
        df,
        x=TARGET_COL,
        nbins=80,
        histnorm="probability density",
        marginal="violin",
        color_discrete_sequence=[COLORS["secondary"]],
        title="House Price Distribution",
        labels={TARGET_COL: "Median House Value ($)"},
    )
    return _apply_layout(fig)


# ─── Geographic heat map ──────────────────────────────────────────────────────

def plot_geo_scatter(df: pd.DataFrame, sample_n: int = 5000) -> go.Figure:
    """Scatter map of house prices across California."""
    data = df.sample(min(sample_n, len(df)), random_state=42)
    fig = px.scatter_mapbox(
        data,
        lat="latitude",
        lon="longitude",
        color=TARGET_COL,
        size=TARGET_COL,
        color_continuous_scale="Viridis",
        size_max=12,
        zoom=5,
        mapbox_style="carto-darkmatter",
        title="Geographic Distribution of House Prices",
        labels={TARGET_COL: "Median House Value ($)"},
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=50, b=0))
    return fig


# ─── Residuals ────────────────────────────────────────────────────────────────

def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Residual scatter: predicted vs residual."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            marker=dict(color=COLORS["primary"], opacity=0.4, size=4),
            name="Residuals",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["danger"])
    fig.update_layout(
        title="Residuals vs Predicted",
        xaxis_title="Predicted Value ($)",
        yaxis_title="Residual ($)",
        **_LAYOUT,
    )
    return fig


# ─── Actual vs Predicted ──────────────────────────────────────────────────────

def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Actual vs Predicted scatter with perfect-prediction diagonal."""
    mn = min(float(np.min(y_true)), float(np.min(y_pred)))
    mx = max(float(np.max(y_true)), float(np.max(y_pred)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            marker=dict(color=COLORS["secondary"], opacity=0.4, size=4),
            name="Predictions",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[mn, mx],
            y=[mn, mx],
            mode="lines",
            line=dict(color=COLORS["success"], dash="dash", width=2),
            name="Perfect Prediction",
        )
    )
    fig.update_layout(
        title="Actual vs Predicted House Prices",
        xaxis_title="Actual Value ($)",
        yaxis_title="Predicted Value ($)",
        **_LAYOUT,
    )
    return fig


# ─── Feature importance ───────────────────────────────────────────────────────

def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """Horizontal bar chart of top-N feature importances."""
    data = importance_df.head(top_n).sort_values("importance")
    fig = go.Figure(
        go.Bar(
            x=data["importance"],
            y=data["feature"],
            orientation="h",
            marker=dict(
                color=data["importance"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Importance"),
            ),
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Feature Importances",
        xaxis_title="Importance Score",
        yaxis_title="",
        height=max(400, top_n * 28),
        **_LAYOUT,
    )
    return fig


# ─── Cross-validation bar chart ───────────────────────────────────────────────

def plot_cv_scores(cv_scores: np.ndarray) -> go.Figure:
    """Bar chart of per-fold RMSE scores with mean line."""
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=folds,
            y=cv_scores,
            marker_color=COLORS["primary"],
            name="RMSE per Fold",
        )
    )
    fig.add_hline(
        y=float(np.mean(cv_scores)),
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text=f"Mean: ${np.mean(cv_scores):,.0f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"{len(cv_scores)}-Fold Cross-Validation RMSE",
        yaxis_title="RMSE ($)",
        **_LAYOUT,
    )
    return fig


# ─── Ocean proximity price comparison ────────────────────────────────────────

def plot_ocean_price(df: pd.DataFrame) -> go.Figure:
    """Mean house price by ocean proximity as a bar chart."""
    grouped = (
        df.groupby("ocean_proximity")[TARGET_COL]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig = px.bar(
        grouped,
        x="ocean_proximity",
        y=TARGET_COL,
        color="ocean_proximity",
        color_discrete_sequence=px.colors.qualitative.Plotly,
        title="Average House Price by Ocean Proximity",
        labels={TARGET_COL: "Avg Median House Value ($)", "ocean_proximity": "Ocean Proximity"},
    )
    return _apply_layout(fig)
