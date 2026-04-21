"""
Flask Application — Market Demand Forecasting Dashboard
Run: python app.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, redirect, url_for
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = "farm_forecast_secret_2024"

# ── Load artifacts ──────────────────────────────────────────
MODELS_DIR = "models"
DATA_PATH  = "data/agricultural_prices.csv"

_cache = {}

def load_artifacts():
    if _cache:
        return _cache

    for name in ["random_forest","gradient_boosting","decision_tree",
                 "ridge_regression","support_vector_regression"]:
        path = f"{MODELS_DIR}/{name}.pkl"
        if os.path.exists(path):
            _cache[name] = joblib.load(path)

    for artifact in ["scaler","label_encoders","feature_cols"]:
        path = f"{MODELS_DIR}/{artifact}.pkl"
        if os.path.exists(path):
            _cache[artifact] = joblib.load(path)

    metrics_path = f"{MODELS_DIR}/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            _cache["metrics"] = json.load(f)

    return _cache


# ── Helper ──────────────────────────────────────────────────
MODEL_DISPLAY = {
    "random_forest":          "Random Forest",
    "gradient_boosting":      "Gradient Boosting",
    "decision_tree":          "Decision Tree",
    "ridge_regression":       "Ridge Regression",
    "support_vector_regression": "Support Vector Regression",
}

COMMODITIES = ['Tomato','Onion','Potato','Wheat','Rice',
               'Sugarcane','Maize','Soybean','Cotton','Mustard']
MARKETS     = ['Mumbai','Delhi','Pune','Nashik','Jaipur',
               'Kolkata','Chennai','Bengaluru','Hyderabad','Ahmedabad']
SEASONS     = ['Kharif','Rabi','Zaid']
STATES      = ['Maharashtra','Rajasthan','UP','MP','Punjab',
               'Haryana','Gujarat','Karnataka','Tamil Nadu','WB']
MONTHS      = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']


def make_prediction(form_data, model_key):
    """Build feature vector and run prediction."""
    arts = load_artifacts()
    model = arts.get(model_key)
    if model is None:
        return None, "Model not found. Please train first."

    le   = arts.get("label_encoders", {})
    sc   = arts.get("scaler")
    feat = arts.get("feature_cols", [])

    # Build a dict matching training features
    row = {
        'commodity':     form_data.get('commodity', 'Tomato'),
        'market':        form_data.get('market', 'Mumbai'),
        'season':        form_data.get('season', 'Kharif'),
        'state':         form_data.get('state', 'Maharashtra'),
        'month':         int(form_data.get('month', 6)),
        'year':          int(form_data.get('year', 2024)),
        'rainfall_mm':   float(form_data.get('rainfall', 80)),
        'temperature_c': float(form_data.get('temperature', 28)),
        'humidity_pct':  float(form_data.get('humidity', 65)),
        'fuel_price':    float(form_data.get('fuel_price', 95)),
    }

    # Encode cats
    for col, encoder in le.items():
        if col in row:
            val = row[col]
            if val in encoder.classes_:
                row[col] = encoder.transform([val])[0]
            else:
                row[col] = 0

    # Cyclical
    m = row['month']
    row['month_sin'] = np.sin(2 * np.pi * m / 12)
    row['month_cos'] = np.cos(2 * np.pi * m / 12)
    row['price_spread'] = 0   # unknown at prediction time

    # Align to training features
    X = np.array([row.get(f, 0) for f in feat]).reshape(1, -1)

    # Scale if needed
    needs_scale = model_key in ["ridge_regression","support_vector_regression"]
    if needs_scale and sc:
        X = sc.transform(X)

    pred = model.predict(X)[0]
    return round(float(pred), 2), None


# ── ROUTES ──────────────────────────────────────────────────

@app.route("/")
def index():
    arts = load_artifacts()
    metrics = arts.get("metrics", {})
    trained = len([k for k in arts if k.endswith(".pkl") or k in MODEL_DISPLAY]) > 0
    return render_template("index.html",
                           metrics=metrics,
                           trained=trained,
                           model_display=MODEL_DISPLAY)


@app.route("/dashboard")
def dashboard():
    arts = load_artifacts()
    metrics = arts.get("metrics", {}).get("results", [])
    best    = arts.get("metrics", {}).get("best_model", "N/A")
    return render_template("dashboard.html",
                           metrics=metrics,
                           best_model=best,
                           model_display=MODEL_DISPLAY)


@app.route("/predict", methods=["GET","POST"])
def predict():
    arts = load_artifacts()
    result = None
    error  = None
    form_data = {}

    available_models = {k: v for k, v in MODEL_DISPLAY.items()
                        if k in arts}

    if request.method == "POST":
        form_data  = request.form.to_dict()
        model_key  = form_data.get("model", "random_forest")
        pred, err  = make_prediction(form_data, model_key)
        if err:
            error = err
        else:
            result = pred
            # Interpret demand level
            if pred < 500:
                level = ("Low", "danger")
            elif pred < 2000:
                level = ("Moderate", "warning")
            elif pred < 4000:
                level = ("High", "success")
            else:
                level = ("Very High", "info")
            result = {"value": pred, "level": level[0], "color": level[1]}

    return render_template("predict.html",
                           commodities=COMMODITIES,
                           markets=MARKETS,
                           seasons=SEASONS,
                           states=STATES,
                           months=enumerate(MONTHS, 1),
                           available_models=available_models,
                           result=result,
                           error=error,
                           form_data=form_data)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint for AJAX predictions."""
    data = request.get_json()
    model_key = data.get("model", "random_forest")
    pred, err = make_prediction(data, model_key)
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"prediction": pred})


@app.route("/compare")
def compare():
    arts = load_artifacts()
    metrics = arts.get("metrics", {}).get("results", [])
    return render_template("compare.html",
                           metrics=metrics,
                           model_display=MODEL_DISPLAY)


@app.route("/insights")
def insights():
    arts = load_artifacts()
    metrics = arts.get("metrics", {})
    # Load dataset stats
    stats = {}
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        stats = {
            "rows": len(df),
            "cols": len(df.columns),
            "commodities": df['commodity'].nunique() if 'commodity' in df.columns else 0,
            "markets": df['market'].nunique() if 'market' in df.columns else 0,
        }
    return render_template("insights.html",
                           metrics=metrics,
                           stats=stats,
                           commodities=COMMODITIES,
                           markets=MARKETS)


@app.route("/api/forecast_trend")
def forecast_trend():
    """Return monthly demand trend for a commodity."""
    commodity = request.args.get("commodity", "Tomato")
    arts = load_artifacts()
    model = arts.get("random_forest")

    if not model:
        # Return dummy data
        months = list(range(1, 13))
        values = [800 + 200*np.sin(m/2) + np.random.normal(0,50) for m in months]
        return jsonify({"months": months, "values": [round(v,1) for v in values]})

    le   = arts.get("label_encoders", {})
    sc   = arts.get("scaler")
    feat = arts.get("feature_cols", [])

    preds = []
    for m in range(1, 13):
        row = {
            'commodity': commodity, 'market': 'Mumbai',
            'season': 'Kharif', 'state': 'Maharashtra',
            'month': m, 'year': 2024,
            'rainfall_mm': 80, 'temperature_c': 28,
            'humidity_pct': 65, 'fuel_price': 95,
            'month_sin': np.sin(2*np.pi*m/12),
            'month_cos': np.cos(2*np.pi*m/12),
            'price_spread': 0,
        }
        for col, encoder in le.items():
            if col in row and row[col] in encoder.classes_:
                row[col] = encoder.transform([row[col]])[0]
        X = np.array([row.get(f,0) for f in feat]).reshape(1,-1)
        preds.append(round(float(model.predict(X)[0]), 1))

    return jsonify({"months": list(range(1,13)), "values": preds,
                    "commodity": commodity})


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    print("\n🌾  Farm Forecast Dashboard starting...")
    print("    Visit → http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
