# 🏠 House Price Intelligence

> **A production-ready Machine Learning web application for California housing price prediction.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange.svg)](https://scikit-learn.org)
[![Plotly](https://img.shields.io/badge/Plotly-5.18-blueviolet.svg)](https://plotly.com)

---

## 📖 Overview

House Price Intelligence transforms a Jupyter Notebook ML experiment into a production-grade
Streamlit web application. It predicts **California median house values** using a tuned
`HistGradientBoostingRegressor` pipeline with **R² = 0.903**.

**Developer:** Anbalagan K — AI Engineer  
**GitHub:** [https://github.com/Anbalagan121](https://github.com/Anbalagan121)

---

## 🎯 Features

| Feature | Description |
|---------|-------------|
| 💰 **Single Prediction** | Interactive form for real-time house price prediction |
| 📂 **Batch Prediction** | Upload CSV, predict all rows, download results |
| 📊 **Dataset Explorer** | Preview, schema, missing values, statistics |
| 📈 **EDA Dashboard** | Distributions, correlation heatmap, scatter, box plots, geo map |
| 📉 **Model Performance** | MAE, RMSE, R², residuals, actual vs predicted, cross-validation |
| 🧠 **Feature Importance** | Ranked importance chart and insight cards |
| 🏠 **Home** | Project overview, ML workflow, architecture diagram |
| 📋 **About** | Developer profile, tech stack, future roadmap |

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Anbalagan121/House_price_prediction.git
cd House_price_prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🧠 Model Details

| Property | Value |
|----------|-------|
| **Algorithm** | HistGradientBoostingRegressor |
| **Preprocessing** | Median Imputer + StandardScaler (numeric), Most-frequent Imputer + OneHotEncoder (categorical) |
| **Hyperparameters** | l2_regularization=0.1, max_leaf_nodes=63 |
| **R² Score** | **0.9034** |
| **RMSE** | **~$35,947** |
| **MAE** | **~$24,459** |
| **Training Data** | 80% of 20,640 California Housing records |

---

## 📁 Project Structure

```
house_price_prediction/
├── app.py                    ← Streamlit entry point
├── requirements.txt
├── runtime.txt
├── README.md
├── .gitignore
├── housing.csv               ← Dataset (California Housing)
│
├── config/
│   └── settings.py           ← App constants, feature metadata
│
├── services/
│   └── model_service.py      ← Train/load pipeline, predict, CV
│
├── utils/
│   ├── data_utils.py         ← Data loading, stats, validation
│   └── plot_utils.py         ← Plotly chart builders
│
├── components/
│   └── ui_components.py      ← Reusable Streamlit UI blocks
│
└── pages/
    ├── home.py
    ├── prediction.py
    ├── batch_prediction.py
    ├── dataset_explorer.py
    ├── eda_dashboard.py
    ├── model_performance.py
    ├── feature_importance.py
    └── about.py
```

---

## ☁️ Deploying to Streamlit Cloud

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repository
4. Set **Main file path**: `app.py`
5. Click **Deploy** — done!

---

## 📊 Dataset

The app uses the **California Housing Dataset** from the 1990 US Census:

| Column | Type | Description |
|--------|------|-------------|
| `longitude` | float | Geographic longitude |
| `latitude` | float | Geographic latitude |
| `housing_median_age` | float | Median age of houses in block group |
| `total_rooms` | float | Total rooms in block group |
| `total_bedrooms` | float | Total bedrooms (207 missing → median imputed) |
| `population` | float | Population of block group |
| `households` | float | Number of households |
| `median_income` | float | Median income ($10k units) |
| `ocean_proximity` | string | Distance category to ocean |
| `median_house_value` | float | **TARGET**: Median house value in USD |

---

## 🔮 Future Improvements

- SHAP value explanations for individual predictions
- FastAPI REST endpoint for programmatic access
- MLflow experiment tracking
- Docker containerisation
- Interactive map-based coordinate selection

---

## 📜 License

MIT License — free to use, modify, and distribute.

---

*Built with ❤️ by Anbalagan K | AI Engineer*
