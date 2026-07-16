"""
Application-wide settings and constants.
"""

# ─── Dataset ──────────────────────────────────────────────────────────────────
DATA_PATH = "housing.csv"
TARGET_COL = "median_house_value"
RANDOM_STATE = 42

# ─── Feature definitions ──────────────────────────────────────────────────────
NUMERICAL_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

CATEGORICAL_FEATURES = ["ocean_proximity"]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

OCEAN_PROXIMITY_CATEGORIES = [
    "<1H OCEAN",
    "INLAND",
    "NEAR OCEAN",
    "NEAR BAY",
    "ISLAND",
]

# ─── Feature metadata for the prediction form ─────────────────────────────────
FEATURE_META = {
    "longitude": {
        "label": "Longitude",
        "min": -124.35,
        "max": -114.31,
        "default": -119.57,
        "step": 0.01,
        "help": "Geographic coordinate (west is negative). California ranges roughly -124 to -114.",
    },
    "latitude": {
        "label": "Latitude",
        "min": 32.54,
        "max": 41.95,
        "default": 35.63,
        "step": 0.01,
        "help": "Geographic coordinate. California ranges roughly 32 to 42.",
    },
    "housing_median_age": {
        "label": "Housing Median Age (years)",
        "min": 1,
        "max": 52,
        "default": 29,
        "step": 1,
        "help": "Median age of houses in the block group.",
    },
    "total_rooms": {
        "label": "Total Rooms",
        "min": 2,
        "max": 39320,
        "default": 2635,
        "step": 1,
        "help": "Total number of rooms in the block group.",
    },
    "total_bedrooms": {
        "label": "Total Bedrooms",
        "min": 1,
        "max": 6445,
        "default": 538,
        "step": 1,
        "help": "Total number of bedrooms. Can be left empty (will be imputed).",
    },
    "population": {
        "label": "Population",
        "min": 3,
        "max": 35682,
        "default": 1425,
        "step": 1,
        "help": "Total population of the block group.",
    },
    "households": {
        "label": "Households",
        "min": 1,
        "max": 6082,
        "default": 500,
        "step": 1,
        "help": "Number of households in the block group.",
    },
    "median_income": {
        "label": "Median Income (tens of thousands USD)",
        "min": 0.5,
        "max": 15.0,
        "default": 3.87,
        "step": 0.01,
        "help": "Median household income in $10,000s. E.g. 5.0 = $50,000.",
    },
    "ocean_proximity": {
        "label": "Ocean Proximity",
        "options": ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"],
        "default": "<1H OCEAN",
        "help": "Distance category to the ocean.",
    },
}

# ─── Model hyperparameters (best from notebook GridSearch) ────────────────────
BEST_PARAMS = {
    "l2_regularization": 0.1,
    "max_leaf_nodes": 63,
}

# ─── App metadata ─────────────────────────────────────────────────────────────
APP_TITLE = "🏠 House Price Intelligence"
APP_SUBTITLE = "California Housing Price Prediction"
APP_VERSION = "1.0.0"

DEVELOPER = {
    "name": "Anbalagan K",
    "role": "AI Engineer",
    "github": "https://github.com/Anbalagan121",
    "bio": (
        "Passionate AI Engineer specialising in machine learning, deep learning, "
        "and production-grade AI applications. Building intelligent systems that "
        "solve real-world problems through data-driven insights."
    ),
}

# ─── Navigation pages ─────────────────────────────────────────────────────────
PAGES = [
    "🏠 Home",
    "💰 Price Prediction",
    "📂 Batch Prediction",
    "📊 Dataset Explorer",
    "📈 EDA Dashboard",
    "📉 Model Performance",
    "🧠 Feature Importance",
    "📋 About",
]

# ─── Color palette ────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#4F8BF9",
    "secondary": "#A084E8",
    "success": "#21C55D",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "dark_bg": "#0F172A",
    "card_bg": "#1E293B",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
}

# ─── Cross-validation settings ────────────────────────────────────────────────
CV_FOLDS = 5
CV_SCORING = "neg_root_mean_squared_error"
