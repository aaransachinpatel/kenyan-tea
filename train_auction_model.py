import os
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Explicitly import XGBRegressor
from xgboost import XGBRegressor

# 1. Custom MAPE function
def compute_mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9)))

def df_to_markdown_simple(df):
    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |\n"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |\n"
    rows = ""
    for idx, row in df.iterrows():
        rows += "| " + " | ".join(str(val) for val in row) + " |\n"
    return header + separator + rows

def main():
    print("Starting Kenyan Tea Price Model Retraining...")
    
    # 2. Load the dataset
    csv_path = 'kenya_tea_auction_synthetic.csv'
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset with {len(df)} rows.")
    
    # 3. Convert sale_date to datetime and sort
    df['sale_date'] = pd.to_datetime(df['sale_date'])
    df = df.sort_values('sale_date').reset_index(drop=True)
    
    # 4. Explicit one-hot encoding for tea_type
    df['tea_type_CTC'] = (df['tea_type'] == 'CTC').astype(int)
    df['tea_type_Orthodox'] = (df['tea_type'] == 'Orthodox').astype(int)
    
    # 5. Add Cyclical Month Seasonality Features
    df['month'] = df['sale_date'].dt.month
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12.0)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12.0)
    
    # 6. Define features and target
    features = [
        'tea_type_CTC', 'tea_type_Orthodox', 'usd_kes', 'fx_return', 'rainfall_mm',
        'price_lag_1', 'price_lag_4', 'price_roll_mean_4', 'price_roll_mean_12',
        'price_volatility_8', 'unsold_share', 'reserve_price_removed_flag',
        'month_sin', 'month_cos'
    ]
    target = 'avg_hammer_price_usd_kg'
    
    # Verify features are in dataset
    for col in features:
        if col not in df.columns:
            raise KeyError(f"Feature column '{col}' not found in the dataset.")
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in the dataset.")
        
    # 7. Time-based Split: last 6 months (sale_date >= '2026-01-01') is test set
    cutoff_date = '2026-01-01'
    train_df = df[df['sale_date'] < cutoff_date]
    test_df = df[df['sale_date'] >= cutoff_date]
    
    print(f"Time-based split at {cutoff_date}:")
    print(f"   - Train set: {len(train_df)} rows ({train_df['sale_date'].min().strftime('%Y-%m-%d')} to {train_df['sale_date'].max().strftime('%Y-%m-%d')})")
    print(f"   - Test set:  {len(test_df)} rows ({test_df['sale_date'].min().strftime('%Y-%m-%d')} to {test_df['sale_date'].max().strftime('%Y-%m-%d')})")
    
    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]
    
    # 8. Train Baseline Model (Linear Regression)
    print("\nTraining Baseline Linear Regression model...")
    baseline_model = LinearRegression()
    baseline_model.fit(X_train, y_train)
    
    # 9. Train XGBoost Model with optimal hyperparameters
    print("Training XGBoost Regressor model...")
    xgb_model = XGBRegressor(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=200,
        reg_lambda=0.0,
        subsample=0.5,
        colsample_bytree=0.7,
        random_state=42
    )
    xgb_model.fit(X_train, y_train)
    
    # 10. Evaluate Models
    baseline_preds = baseline_model.predict(X_test)
    xgb_preds = xgb_model.predict(X_test)
    
    # Metrics
    mae_base = mean_absolute_error(y_test, baseline_preds)
    rmse_base = np.sqrt(mean_squared_error(y_test, baseline_preds))
    mape_base = compute_mape(y_test, baseline_preds)
    
    mae_xgb = mean_absolute_error(y_test, xgb_preds)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, xgb_preds))
    mape_xgb = compute_mape(y_test, xgb_preds)
    
    # Improvements
    mae_imp = (mae_base - mae_xgb) / (mae_base + 1e-9) * 100
    rmse_imp = (rmse_base - rmse_xgb) / (rmse_base + 1e-9) * 100
    mape_imp = (mape_base - mape_xgb) / (mape_base + 1e-9) * 100
    
    # 11. Print Comparison Table
    metrics_data = {
        "Metric": ["MAE (USD/kg)", "RMSE (USD/kg)", "MAPE"],
        "Baseline (Linear Regression)": [f"{mae_base:.5f}", f"{rmse_base:.5f}", f"{mape_base*100:.3f}%"],
        "XGBoost Model": [f"{mae_xgb:.5f}", f"{rmse_xgb:.5f}", f"{mape_xgb*100:.3f}%"],
        "Improvement (%)": [f"{mae_imp:+.2f}%", f"{rmse_imp:+.2f}%", f"{mape_imp:+.2f}%"]
    }
    comparison_df = pd.DataFrame(metrics_data)
    
    print("\n======================= MODEL METRICS COMPARISON =======================")
    print(comparison_df.to_string(index=False))
    print("========================================================================\n")
    
    # Save comparison to markdown file
    comparison_md_path = 'metrics_comparison.md'
    with open(comparison_md_path, 'w', encoding='utf-8') as f:
        f.write("# Model Performance Comparison\n\n")
        f.write("Evaluation on the holdout test set (last 6 months of weekly data: Jan 2026 - Jun 2026):\n\n")
        f.write(df_to_markdown_simple(comparison_df) + "\n")
    print(f"Performance comparison table saved to: {comparison_md_path}")
    
    # 12. Save the trained XGBoost model as a .pkl file
    model_output_path = 'final_tea_model.pkl'
    with open(model_output_path, 'wb') as f:
        pickle.dump(xgb_model, f)
    print(f"Trained XGBoost model successfully saved to: {model_output_path}")
    
    # 13. Save the exact list and order of feature columns to feature_columns.json
    feature_cols_path = 'feature_columns.json'
    with open(feature_cols_path, 'w', encoding='utf-8') as f:
        json.dump(features, f, indent=4)
    print(f"Feature columns order successfully saved to: {feature_cols_path}")

if __name__ == '__main__':
    main()
