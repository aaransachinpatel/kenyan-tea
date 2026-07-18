import os
import pickle
import json
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request

# Configure matplotlib backend to be thread-safe in Flask before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import base64
from io import BytesIO

app = Flask(__name__)

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'final_tea_model.pkl')
model = None

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("XGBoost Model loaded successfully.")
except FileNotFoundError:
    print("Model file not found. Using mock predictions.")
except Exception as e:
    print(f"Error loading model: {e}. Using mock predictions.")

# Load feature columns
FEATURE_COLS_PATH = os.path.join(os.path.dirname(__file__), 'feature_columns.json')
feature_cols = None
try:
    with open(FEATURE_COLS_PATH, 'r') as f:
        feature_cols = json.load(f)
    print("Feature columns loaded successfully:", feature_cols)
except FileNotFoundError:
    print("Feature columns configuration not found. Will use default feature list.")
except Exception as e:
    print(f"Error loading feature columns list: {e}")

# Load historical data for lag and feature lookups
DATA_PATH = os.path.join(os.path.dirname(__file__), 'kenya_tea_auction_synthetic.csv')
df_historical = None
try:
    df_historical = pd.read_csv(DATA_PATH)
    df_historical['sale_date'] = pd.to_datetime(df_historical['sale_date'])
    df_historical = df_historical.sort_values('sale_date').reset_index(drop=True)
    print("Historical dataset loaded successfully.")
except Exception as e:
    print(f"Error loading historical dataset: {e}")


def build_features(tea_type, usd_kes, rainfall_mm):
    """
    Build the feature vector expected by the model.
    Lookup lag features from df_historical for the given tea_type.
    """
    global df_historical, feature_cols
    
    # Defaults in case historical data is unavailable
    prev_usd_kes = usd_kes
    price_lag_1 = 2.22 if tea_type == 'CTC' else 3.26
    price_lag_4 = 2.22 if tea_type == 'CTC' else 3.26
    price_roll_mean_4 = 2.22 if tea_type == 'CTC' else 3.26
    price_roll_mean_12 = 2.22 if tea_type == 'CTC' else 3.26
    price_volatility_8 = 0.08
    unsold_share = 0.11
    reserve_price_removed_flag = 0
    
    if df_historical is not None:
        type_df = df_historical[df_historical['tea_type'] == tea_type]
        if not type_df.empty:
            latest_row = type_df.iloc[-1]
            price_lag_1 = latest_row['price_lag_1']
            price_lag_4 = latest_row['price_lag_4']
            price_roll_mean_4 = latest_row['price_roll_mean_4']
            price_roll_mean_12 = latest_row['price_roll_mean_12']
            price_volatility_8 = latest_row['price_volatility_8']
            unsold_share = latest_row['unsold_share']
            reserve_price_removed_flag = latest_row['reserve_price_removed_flag']
            prev_usd_kes = latest_row['usd_kes']
            
    # Calculate fx_return
    fx_return = (usd_kes - prev_usd_kes) / (prev_usd_kes + 1e-9)
    
    # One-hot encode tea_type
    tea_type_CTC = 1 if tea_type == 'CTC' else 0
    tea_type_Orthodox = 1 if tea_type == 'Orthodox' else 0
    
    # Cyclical seasonality features based on the current calendar month
    current_month = datetime.now().month
    month_sin = np.sin(2 * np.pi * current_month / 12.0)
    month_cos = np.cos(2 * np.pi * current_month / 12.0)
    
    # Build dictionary of features
    features_dict = {
        'tea_type_CTC': tea_type_CTC,
        'tea_type_Orthodox': tea_type_Orthodox,
        'usd_kes': usd_kes,
        'fx_return': fx_return,
        'rainfall_mm': rainfall_mm,
        'price_lag_1': price_lag_1,
        'price_lag_4': price_lag_4,
        'price_roll_mean_4': price_roll_mean_4,
        'price_roll_mean_12': price_roll_mean_12,
        'price_volatility_8': price_volatility_8,
        'unsold_share': unsold_share,
        'reserve_price_removed_flag': reserve_price_removed_flag,
        'month_sin': month_sin,
        'month_cos': month_cos
    }
    
    # Order features strictly matching the feature_columns.json order (or fallback order)
    if feature_cols is None:
        feature_cols = [
            'tea_type_CTC', 'tea_type_Orthodox', 'usd_kes', 'fx_return', 'rainfall_mm',
            'price_lag_1', 'price_lag_4', 'price_roll_mean_4', 'price_roll_mean_12',
            'price_volatility_8', 'unsold_share', 'reserve_price_removed_flag',
            'month_sin', 'month_cos'
        ]
        
    features_df = pd.DataFrame([features_dict], columns=feature_cols)
    return features_df, unsold_share


def mock_predict(tea_type, usd_kes, rainfall_mm):
    """Deterministic mock prediction when model is unavailable."""
    base = 2.22 if tea_type == 'CTC' else 3.26
    fx_effect = (usd_kes - 105) * 0.005
    # higher rainfall lowers price slightly due to higher yields
    rain_effect = (100 - rainfall_mm) * 0.001
    price = round(base + fx_effect + rain_effect, 4)
    price = max(1.0, min(6.0, price))
    
    # Mock unsold share
    mock_unsold = 0.11 + (usd_kes - 105) * 0.001 + (rainfall_mm - 100) * 0.0002
    mock_unsold = max(0.01, min(0.30, mock_unsold))
    return price, mock_unsold


def get_market_signal(price, tea_type):
    global df_historical
    
    # Fallback to historical averages from prior setup if data is missing
    baseline = 2.22 if tea_type == 'CTC' else 3.26
    
    if df_historical is not None:
        type_df = df_historical[df_historical['tea_type'] == tea_type]
        if not type_df.empty:
            # Trailing 52-week average
            trailing_52w = type_df.tail(52)
            baseline = float(trailing_52w['avg_hammer_price_usd_kg'].mean())
            
    if price > baseline * 1.05:
        return "Bullish"
    elif price < baseline * 0.95:
        return "Bearish"
    return "Neutral"


def get_risk_level(unsold_share):
    if unsold_share < 0.08:
        return "Low"
    elif unsold_share <= 0.13:
        return "Medium"
    return "High"


def get_insight(signal, risk, tea_type, rainfall_mm):
    insights = {
        ("Bullish", "Low"):    f"Strong buying conditions for {tea_type} tea. Low unsold share indicates high buyer interest, while pricing is strongly bullish.",
        ("Bullish", "Medium"): f"Positive price momentum for {tea_type} tea. Unsold share is moderate; monitor future auction volumes closely.",
        ("Bullish", "High"):   f"Prices are trending upward, but the high unsold share indicates growing buyer resistance. Monitor supply changes.",
        ("Neutral", "Low"):    f"Stable market conditions for {tea_type} tea with low unsold share. Predictable demand allows for reliable forward planning.",
        ("Neutral", "Medium"): f"Mixed auction signals. Stable prices combined with a moderate unsold share suggest balanced supply and demand dynamics.",
        ("Neutral", "High"):   f"Stable prices but high unsold share indicates potential market cooling. Buyers are showing hesitation.",
        ("Bearish", "Low"):    f"Prices are soft for {tea_type} tea, but a low unsold share suggests steady demand exists at these lower price points.",
        ("Bearish", "Medium"): f"Downward price pressure combined with a moderate unsold share. Higher rainfall ({rainfall_mm:.1f} mm) may be boosting supply.",
        ("Bearish", "High"):   f"High market risk. Weak prices and a high unsold share indicate a supply surplus and weak buyer demand.",
    }
    return insights.get((signal, risk), f"Auction conditions for {tea_type} tea require close monitoring of exchange rates and rainfall trends.")


def create_plot(tea_type, predicted_price, df_hist):
    if df_hist is None or df_hist.empty:
        # Fallback to dummy data if historical data is not loaded
        past_prices = [2.1, 2.2, 2.3, 2.2] if tea_type == 'CTC' else [3.1, 3.2, 3.3, 3.2]
        past_dates = ['W1', 'W2', 'W3', 'W4']
    else:
        # Get last 10 historical records for this tea type
        hist_data = df_hist[df_hist['tea_type'] == tea_type].tail(10)
        past_prices = hist_data['avg_hammer_price_usd_kg'].tolist()
        past_dates = hist_data['sale_date'].dt.strftime('%m-%d').tolist()
    
    plt.figure(figsize=(6, 3.5))
    
    # Plot historical line
    plt.plot(past_dates, past_prices, marker='o', label='Historical Price', color='#3d6b4f', linewidth=2)
    
    # Add predicted point
    pred_label = 'Forecast'
    plt.scatter(pred_label, predicted_price, color='#c8832a', s=100, zorder=5, label='Predicted Price')
    plt.plot([past_dates[-1], pred_label], [past_prices[-1], predicted_price], color='#c8832a', linestyle='--', linewidth=2)
    
    # Customize labels and style
    plt.title(f"{tea_type} Auction Price Trend & Forecast", fontsize=11, fontweight='bold', pad=10, color='#3b2a1a')
    plt.ylabel("Price (USD / kg)", fontsize=9, color='#3b2a1a')
    plt.xlabel("Auction Date (Month-Day)", fontsize=9, color='#3b2a1a')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, facecolor='#ffffff', edgecolor='none')
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=150)
    buf.seek(0)
    plt.close()
    
    return base64.b64encode(buf.getvalue()).decode('utf-8')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    errors = {}

    # --- Validate inputs ---
    tea_type = request.form.get('tea_type', '')
    if tea_type not in ['CTC', 'Orthodox']:
        errors['tea_type'] = "Please select a valid tea type (CTC or Orthodox)."

    try:
        usd_kes = float(request.form['usd_kes'])
        if not (80 <= usd_kes <= 200):
            errors['usd_kes'] = "USD/KES rate must be between 80 and 200."
    except (ValueError, KeyError):
        errors['usd_kes'] = "Please enter a valid exchange rate."
        usd_kes = None

    try:
        rainfall_mm = float(request.form['rainfall_mm'])
        if not (0 <= rainfall_mm <= 1000):
            errors['rainfall_mm'] = "Rainfall must be between 0 and 1000 mm."
    except (ValueError, KeyError):
        errors['rainfall_mm'] = "Please enter a valid rainfall value."
        rainfall_mm = None

    if errors:
        return render_template('index.html',
                               errors=errors,
                               form_data=request.form)

    # --- Predict ---
    try:
        if model is not None:
            features_df, unsold_share = build_features(tea_type, usd_kes, rainfall_mm)
            predicted_price = float(model.predict(features_df)[0])
        else:
            predicted_price, unsold_share = mock_predict(tea_type, usd_kes, rainfall_mm)
    except Exception as e:
        predicted_price, unsold_share = mock_predict(tea_type, usd_kes, rainfall_mm)
        print(f"Prediction error: {e}")

    signal = get_market_signal(predicted_price, tea_type)
    risk = get_risk_level(unsold_share)
    insight = get_insight(signal, risk, tea_type, rainfall_mm)
    graph = create_plot(tea_type, predicted_price, df_historical)

    result = {
        'predicted_price': f"{predicted_price:.4f}",
        'unsold_share_pct': f"{unsold_share * 100:.2f}",
        'signal': signal,
        'risk': risk,
        'insight': insight,
        'usd_kes': usd_kes,
        'rainfall_mm': rainfall_mm,
        'tea_type': tea_type
    }

    return render_template('index.html',
                           graph=graph,
                           result=result,
                           form_data=request.form)


if __name__ == '__main__':
    app.run(debug=True)
