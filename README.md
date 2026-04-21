# 🌾 FarmCast — Market Demand Forecasting for Farmers

> Predict agricultural produce demand at nearby mandis using 5 ML algorithms.

---

## 📊 Dataset Download Links

| Dataset | Source | Link |
|---------|--------|------|
| **APMC Commodity Prices** (Recommended) | Kaggle | https://www.kaggle.com/datasets/nehaprabhavalkar/av-agricultural-commodities-prices |
| Agricultural Raw Material Prices | Kaggle | https://www.kaggle.com/datasets/kianwee/agricultural-raw-material-prices-1990-2020 |
| Daily Mandi Prices (Govt.) | data.gov.in | https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi-price |

After downloading, save your CSV as: `data/agricultural_prices.csv`

**If you don't download a dataset**, the training script auto-generates realistic synthetic data.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Place Kaggle CSV at data/agricultural_prices.csv

# 3. Train all 5 ML models
python train_models.py

# 4. Launch the dashboard
python app.py
# → Open http://localhost:5000
```

---

## 🤖 5 Algorithms Trained

| Algorithm | Key Hyperparameters | Notes |
|-----------|--------------------|----|
| **Random Forest** | n_estimators=200, max_depth=15 | Best overall performance |
| **Gradient Boosting** | n_estimators=200, lr=0.05 | Highest accuracy |
| **Decision Tree** | max_depth=12 | Most interpretable |
| **Ridge Regression** | alpha=1.0 | Fast baseline |
| **Support Vector Regression** | kernel=rbf, C=100 | Robust to outliers |

All models saved as `.pkl` files in `models/` using **joblib**.

---

## 📁 Project Structure

```
farm_forecast/
├── train_models.py       ← ML training pipeline (run first)
├── app.py                ← Flask application
├── requirements.txt
├── data/
│   └── agricultural_prices.csv   ← your Kaggle dataset
├── models/
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   ├── decision_tree.pkl
│   ├── ridge_regression.pkl
│   ├── support_vector_regression.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── feature_cols.pkl
│   └── metrics.json
├── templates/
│   ├── base.html
│   ├── index.html        ← Home
│   ├── dashboard.html    ← Model performance dashboard
│   ├── predict.html      ← Prediction form
│   ├── compare.html      ← Algorithm comparison
│   ├── insights.html     ← Market insights
│   └── about.html        ← About & setup guide
└── static/
    └── images/           ← Auto-generated plots
```

---

## 🌐 Dashboard Pages

| Page | URL | Description |
|------|-----|-------------|
| Home | `/` | Overview, stats ticker, features |
| Dashboard | `/dashboard` | All metrics, charts, comparison |
| Predict | `/predict` | Real-time demand forecast |
| Compare | `/compare` | Radar & bubble charts |
| Insights | `/insights` | Seasonal heatmap, trends |
| About | `/about` | Setup, datasets, pipeline |

---

## 📈 Features

- ✅ 5 ML algorithms with cross-validation
- ✅ joblib model persistence
- ✅ Feature engineering (label encoding, cyclical months, price spread)
- ✅ StandardScaler for distance-based models
- ✅ Auto-generates synthetic data if no CSV provided
- ✅ Beautiful dark-themed multi-page Flask dashboard
- ✅ Interactive Chart.js visualizations
- ✅ Seasonal demand heatmap
- ✅ Monthly trend explorer
- ✅ JSON API endpoint for AJAX predictions
- ✅ Responsive design

---

## 📐 Model Input Features

| Feature | Type | Description |
|---------|------|-------------|
| commodity | Categorical | Crop name (Tomato, Onion, etc.) |
| market | Categorical | Mandi location |
| season | Categorical | Kharif / Rabi / Zaid |
| state | Categorical | State in India |
| month | Numeric | 1–12 (encoded cyclically) |
| year | Numeric | 2015–2024 |
| rainfall_mm | Numeric | Monthly rainfall |
| temperature_c | Numeric | Average temperature |
| humidity_pct | Numeric | Relative humidity |
| fuel_price | Numeric | Diesel price ₹/L |

**Target variable:** `arrivals_tonnes` — market arrivals in metric tonnes

---

*Built with ❤️ for Indian farmers*
