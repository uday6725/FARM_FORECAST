"""
=============================================================
 Market Demand Forecasting for Farmers
 ML Training Pipeline — 5 Algorithms
=============================================================
 Dataset: Agricultural Price & Arrivals Dataset (Kaggle)
 Download: https://www.kaggle.com/datasets/kianwee/agricultural-raw-material-prices-1990-2020
 OR (primary recommended):
 https://www.kaggle.com/datasets/nehaprabhavalkar/av-agricultural-commodities-prices

 Additional dataset (APMC/Mandi data):
 https://www.kaggle.com/datasets/srinuti/residential-property-prices-in-india
 https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi-price

 For best results use:
 https://www.kaggle.com/datasets/nehaprabhavalkar/av-agricultural-commodities-prices
=============================================================
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, mean_absolute_percentage_error)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
DATA_PATH   = "data/agricultural_prices.csv"   # replace with your downloaded CSV
MODELS_DIR  = "models"
PLOTS_DIR   = "static/images"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,  exist_ok=True)

# ─────────────────────────────────────────────
#  1. LOAD / GENERATE DATA
# ─────────────────────────────────────────────
def load_or_generate_data():
    """Load real dataset or generate a realistic synthetic one for demo."""
    if os.path.exists(DATA_PATH):
        print(f"[INFO] Loading real dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        return preprocess_real_data(df)

    print("[INFO] Generating synthetic dataset (place real CSV at data/agricultural_prices.csv)")
    return generate_synthetic_data()


def generate_synthetic_data():
    """Generate realistic synthetic agricultural market demand data."""
    np.random.seed(42)
    n = 5000

    commodities = ['Tomato','Onion','Potato','Wheat','Rice',
                   'Sugarcane','Maize','Soybean','Cotton','Mustard']
    markets     = ['Mumbai','Delhi','Pune','Nashik','Jaipur',
                   'Kolkata','Chennai','Bengaluru','Hyderabad','Ahmedabad']
    seasons     = ['Kharif','Rabi','Zaid']
    states      = ['Maharashtra','Rajasthan','UP','MP','Punjab',
                   'Haryana','Gujarat','Karnataka','Tamil Nadu','WB']

    records = []
    for _ in range(n):
        commodity  = np.random.choice(commodities)
        market     = np.random.choice(markets)
        season     = np.random.choice(seasons)
        state      = np.random.choice(states)
        month      = np.random.randint(1, 13)
        year       = np.random.randint(2015, 2024)
        rainfall   = np.random.uniform(20, 300)
        temp       = np.random.uniform(15, 42)
        humidity   = np.random.uniform(30, 95)
        fuel_price = np.random.uniform(70, 110)

        # Demand influenced by season, rainfall, temperature
        base_demand = np.random.uniform(500, 5000)
        seasonal_factor = 1.3 if month in [10,11,12,1,2] else 0.85
        rain_factor = 1 + (rainfall - 100) / 1000
        demand = base_demand * seasonal_factor * rain_factor + np.random.normal(0, 100)
        demand = max(100, demand)

        # Price correlated inversely with demand
        base_price = np.random.uniform(10, 150)
        price = base_price * (1 - demand / 20000) + np.random.normal(0, 5)
        price = max(5, price)

        records.append({
            'commodity': commodity, 'market': market, 'season': season,
            'state': state, 'month': month, 'year': year,
            'rainfall_mm': round(rainfall, 2), 'temperature_c': round(temp, 2),
            'humidity_pct': round(humidity, 2), 'fuel_price': round(fuel_price, 2),
            'min_price': round(price * 0.85, 2), 'max_price': round(price * 1.15, 2),
            'modal_price': round(price, 2),
            'arrivals_tonnes': round(demand, 2)   # TARGET
        })

    df = pd.DataFrame(records)
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"[INFO] Synthetic dataset saved → {DATA_PATH}  ({n} rows)")
    return df


def preprocess_real_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for Kaggle APMC-style datasets."""
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    df = df.dropna(subset=['arrivals_tonnes'] if 'arrivals_tonnes' in df.columns else [df.columns[-1]])
    df = df.fillna(df.median(numeric_only=True))
    return df


# ─────────────────────────────────────────────
#  2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame):
    df = df.copy()

    # Encode categoricals
    label_encoders = {}
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Cyclical month encoding
    if 'month' in df.columns:
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Price spread feature
    if 'min_price' in df.columns and 'max_price' in df.columns:
        df['price_spread'] = df['max_price'] - df['min_price']

    return df, label_encoders


# ─────────────────────────────────────────────
#  3. TRAIN 5 ALGORITHMS
# ─────────────────────────────────────────────
ALGORITHMS = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=5,
        random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=6,
        subsample=0.8, random_state=42),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=12, min_samples_split=10, random_state=42),
    "Ridge Regression": Ridge(alpha=1.0),
    "Support Vector Regression": SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1),
}


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100

    cv = cross_val_score(model, X_train, y_train, cv=5,
                         scoring='r2', n_jobs=-1)

    metrics = {
        "name": name, "mae": round(mae, 3), "rmse": round(rmse, 3),
        "r2": round(r2, 4), "mape": round(mape, 2),
        "cv_mean": round(cv.mean(), 4), "cv_std": round(cv.std(), 4)
    }

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"  MAE : {mae:.3f}   RMSE: {rmse:.3f}")
    print(f"  R²  : {r2:.4f}   MAPE: {mape:.2f}%")
    print(f"  CV  : {cv.mean():.4f} ± {cv.std():.4f}")

    return model, metrics, y_pred


def plot_results(results, y_test_dict, y_pred_dict):
    """Generate comparison plots saved to static/images/."""
    # 1. Metrics bar chart
    names  = [r['name'] for r in results]
    r2s    = [r['r2']   for r in results]
    maes   = [r['mae']  for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#2ecc71','#3498db','#e74c3c','#f39c12','#9b59b6']

    axes[0].bar(names, r2s, color=colors)
    axes[0].set_title('R² Score Comparison', fontsize=14)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel('R²')
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=20, ha='right')

    axes[1].bar(names, maes, color=colors)
    axes[1].set_title('MAE Comparison', fontsize=14)
    axes[1].set_ylabel('MAE (Tonnes)')
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=20, ha='right')

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/model_comparison.png", dpi=150)
    plt.close()

    # 2. Actual vs Predicted for best model
    best = max(results, key=lambda x: x['r2'])
    bname = best['name']
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test_dict[bname], y_pred_dict[bname],
               alpha=0.4, color='#3498db', edgecolors='none', s=20)
    mn = min(y_test_dict[bname].min(), y_pred_dict[bname].min())
    mx = max(y_test_dict[bname].max(), y_pred_dict[bname].max())
    ax.plot([mn, mx], [mn, mx], 'r--', lw=2)
    ax.set_xlabel('Actual Arrivals (Tonnes)')
    ax.set_ylabel('Predicted Arrivals (Tonnes)')
    ax.set_title(f'Actual vs Predicted — {bname}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/actual_vs_predicted.png", dpi=150)
    plt.close()

    print(f"\n[INFO] Plots saved → {PLOTS_DIR}/")


# ─────────────────────────────────────────────
#  4. MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*55)
    print("  MARKET DEMAND FORECASTING — ML TRAINING PIPELINE")
    print("="*55)

    # Load data
    df = load_or_generate_data()
    print(f"\n[DATA] Shape: {df.shape}")
    print(df.head(3))

    # Feature engineering
    df_enc, label_encoders = feature_engineering(df)

    # Target & features
    target = 'arrivals_tonnes'
    drop_cols = [target, 'min_price', 'max_price', 'modal_price']
    feature_cols = [c for c in df_enc.columns if c not in drop_cols]

    X = df_enc[feature_cols].values
    y = df_enc[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Scale for SVR & Ridge
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Train all models
    all_results   = []
    trained_models = {}
    y_test_dict   = {}
    y_pred_dict   = {}

    for name, model in ALGORITHMS.items():
        use_scaled = name in ["Support Vector Regression", "Ridge Regression"]
        Xtr = X_train_sc if use_scaled else X_train
        Xte = X_test_sc  if use_scaled else X_test

        trained, metrics, y_pred = evaluate_model(
            name, model, Xtr, Xte, y_train, y_test)

        all_results.append(metrics)
        trained_models[name]  = trained
        y_test_dict[name]     = y_test
        y_pred_dict[name]     = y_pred

    # Best model
    best = max(all_results, key=lambda x: x['r2'])
    print(f"\n🏆  Best Model: {best['name']}  (R² = {best['r2']})")

    # ── Save artifacts ──
    for name, model in trained_models.items():
        fname = name.lower().replace(' ', '_')
        joblib.dump(model, f"{MODELS_DIR}/{fname}.pkl")

    joblib.dump(scaler,          f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(label_encoders,  f"{MODELS_DIR}/label_encoders.pkl")
    joblib.dump(feature_cols,    f"{MODELS_DIR}/feature_cols.pkl")

    with open(f"{MODELS_DIR}/metrics.json", "w") as f:
        json.dump({"results": all_results, "best_model": best['name'],
                   "feature_cols": feature_cols,
                   "commodities": df['commodity'].unique().tolist()
                       if 'commodity' in df.columns else [],
                   "markets": df['market'].unique().tolist()
                       if 'market' in df.columns else []}, f, indent=2)

    print(f"\n[SAVED] Models → {MODELS_DIR}/")
    print("[SAVED] metrics.json with all performance data")

    # Plots
    plot_results(all_results, y_test_dict, y_pred_dict)

    print("\n✅  Training complete! Run `python app.py` to launch dashboard.\n")


if __name__ == "__main__":
    main()
