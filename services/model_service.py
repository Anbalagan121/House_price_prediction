"""
Model service: train the pipeline exactly as in the notebook,
cache it, and expose predict / metrics helpers.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import (
    ALL_FEATURES,
    BEST_PARAMS,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
)

logger = logging.getLogger(__name__)


# ─── Build the exact pipeline from the notebook ───────────────────────────────

def _build_pipeline() -> Pipeline:
    """Recreate the winning pipeline from the notebook exactly."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = HistGradientBoostingRegressor(
        l2_regularization=BEST_PARAMS["l2_regularization"],
        max_leaf_nodes=BEST_PARAMS["max_leaf_nodes"],
        random_state=RANDOM_STATE,
    )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


# ─── Cached training ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🔧 Training model on full dataset…")
def get_trained_pipeline(df: pd.DataFrame):  # type: ignore[return]
    """
    Train the pipeline on the full dataset (minus a 20 % hold-out for metrics)
    and return (pipeline, metrics_dict, X_test, y_test).
    Cached so training only happens once per session.
    """
    try:
        X = df[ALL_FEATURES]
        y = df[TARGET_COL]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )

        pipeline = _build_pipeline()
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, y_pred)

        metrics = {
            "MAE":  mae,
            "MSE":  mse,
            "RMSE": rmse,
            "R2":   r2,
        }

        logger.info("Model trained. RMSE=%.2f  R²=%.4f", rmse, r2)
        return pipeline, metrics, X_test, y_test, y_pred

    except Exception as exc:
        logger.exception("Model training failed: %s", exc)
        raise


# ─── Cross-validation (separate cache so it doesn't block main load) ──────────

@st.cache_data(show_spinner="📊 Running cross-validation…")
def get_cv_scores(_df: pd.DataFrame):
    """Return cross-validation RMSE scores (5-fold)."""
    try:
        X = _df[ALL_FEATURES]
        y = _df[TARGET_COL]

        pipeline = _build_pipeline()
        kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(
            pipeline, X, y,
            cv=kf,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        return -scores  # convert to positive RMSE
    except Exception as exc:
        logger.exception("CV failed: %s", exc)
        raise


# ─── Predict ──────────────────────────────────────────────────────────────────

def predict_single(pipeline: Pipeline, input_dict: dict[str, Any]) -> float:
    """Predict house price for a single input dict."""
    df = pd.DataFrame([input_dict])
    df = df[ALL_FEATURES]
    prediction = pipeline.predict(df)[0]
    return float(prediction)


def predict_batch(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predict house prices for a DataFrame of inputs."""
    X = df[ALL_FEATURES]
    return pipeline.predict(X)


# ─── Feature importance ───────────────────────────────────────────────────────

def get_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """
    Extract feature importances from the HistGradientBoostingRegressor.
    Returns a DataFrame with columns [feature, importance].
    """
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]

    importances = model.feature_importances_

    # Build feature names after transformation
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = list(
        ohe.get_feature_names_out(CATEGORICAL_FEATURES)
    )
    feature_names = NUMERICAL_FEATURES + cat_feature_names

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return importance_df


# ─── Confidence helper ────────────────────────────────────────────────────────

def estimate_confidence(r2: float) -> tuple[float, str]:
    """
    Map R² → a human-readable confidence label and percentage.
    Pure heuristic for display purposes.
    """
    confidence_pct = min(100.0, r2 * 100)
    if confidence_pct >= 90:
        label = "High"
    elif confidence_pct >= 75:
        label = "Medium"
    else:
        label = "Low"
    return confidence_pct, label
