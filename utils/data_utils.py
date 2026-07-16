"""
Data utilities: loading, validation, and basic stats helpers.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from config.settings import ALL_FEATURES, DATA_PATH, TARGET_COL

logger = logging.getLogger(__name__)


@st.cache_data(show_spinner="📂 Loading dataset…")
def load_data() -> pd.DataFrame:
    """Load the housing CSV and return a clean DataFrame."""
    try:
        df = pd.read_csv(DATA_PATH)
        logger.info("Dataset loaded: %s rows, %s cols", *df.shape)
        return df
    except FileNotFoundError:
        logger.error("Dataset not found at %s", DATA_PATH)
        st.error(
            f"❌ Dataset not found at **{DATA_PATH}**. "
            "Ensure `housing.csv` is in the project root."
        )
        st.stop()


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics for the Dataset Explorer page."""
    num_df = df.select_dtypes(include="number")
    cat_df = df.select_dtypes(include="object")

    return {
        "shape": df.shape,
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "missing": df.isnull().sum(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": df.dtypes,
        "numeric_cols": num_df.columns.tolist(),
        "cat_cols": cat_df.columns.tolist(),
        "describe_num": num_df.describe().T,
        "cat_value_counts": {
            col: df[col].value_counts() for col in cat_df.columns
        },
    }


def validate_batch_upload(uploaded_df: pd.DataFrame) -> tuple[bool, str]:
    """
    Check that an uploaded DataFrame contains all required feature columns.
    Returns (is_valid, error_message).
    """
    missing_cols = [c for c in ALL_FEATURES if c not in uploaded_df.columns]
    if missing_cols:
        return False, f"Missing columns: {', '.join(missing_cols)}"
    if len(uploaded_df) == 0:
        return False, "Uploaded file is empty."
    return True, ""


def format_currency(value: float) -> str:
    """Format a float as USD currency string."""
    return f"${value:,.0f}"


def sample_batch_csv(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return a sample of the dataset without the target column (for batch demo)."""
    return df[ALL_FEATURES].sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)
