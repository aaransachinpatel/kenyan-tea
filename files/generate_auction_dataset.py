"""
Kenyan Tea Auction - Realistic Synthetic Dataset Generator
============================================================

WHY THIS EXISTS
----------------
Real sale-level auction data (Tea Board of Kenya / EATTA) is not publicly
scraped yet in this project. Instead of training on 3 crude inputs
(USD/KES, rainfall bucket, month), this script builds a REALISTIC SYNTHETIC
auction-level dataset so the model can be upgraded to predict actual
auction hammer prices, segmented by tea type, with volume/unsold-share
context — matching the structure real Tea Board / EATTA reports use.

This is NOT random noise. Every distribution below is anchored to real,
published figures so the synthetic data behaves like the real market:

  - 2023 avg auction price ~ $2.24/kg
  - 2024 avg auction price ~ $2.19/kg
  - 2025 avg auction price ~ $2.15/kg (slow overall decline)
  - 2025 monthly range: ~$1.91/kg (May, low) to ~$2.27/kg (Nov, high)
  - Orthodox tea trades at a premium over CTC (~$3.1-3.4/kg vs ~$2.0-2.2/kg)
  - Reserve-price removal in 2025 improved absorption (lower unsold share)

IMPORTANT: When you use this, be upfront in your report/README that this
is a documented synthetic dataset built on real published statistics —
not scraped real transactions. That's exactly what the upgrade report
recommends you disclose as a stated limitation.

USAGE
-----
python generate_auction_dataset.py
-> writes kenya_tea_auction_synthetic.csv

You can optionally merge your REAL existing USD_KES_monthly.csv and
Kenya_rainfall.csv here (see merge section below) so the synthetic
auction prices correlate with your real FX/rainfall series instead of
also-synthetic ones.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
START_DATE = datetime(2019, 1, 7)   # first Monday, ~7 years of weekly sales
END_DATE   = datetime(2026, 6, 29)
SEED = 42
rng = np.random.default_rng(SEED)

TEA_TYPES = ["CTC", "Orthodox"]
GRADES_BY_TYPE = {
    "CTC": ["BP1", "PF1", "Dust", "PD"],
    "Orthodox": ["OP", "FBOP", "Orthodox Dust"],
}

# Annual base price anchors (USD/kg) - CTC market average
ANNUAL_BASE = {
    2019: 2.30, 2020: 2.28, 2021: 2.26, 2022: 2.25,
    2023: 2.24, 2024: 2.19, 2025: 2.15, 2026: 2.13,
}

ORTHODOX_PREMIUM = 1.05   # Orthodox trades ~ $1.05/kg above CTC base

# Seasonality multiplier by month (peak Nov, trough May) - derived from
# the 2025 monthly spread reported (May low $1.91 vs Nov high $2.27
# against an annual mean of $2.15 -> roughly -11% / +6% swing)
MONTH_SEASONALITY = {
    1: 1.00, 2: 0.99, 3: 0.97, 4: 0.94, 5: 0.89, 6: 0.93,
    7: 0.98, 8: 1.02, 9: 1.04, 10: 1.05, 11: 1.06, 12: 1.02,
}

RESERVE_PRICE_REMOVAL_DATE = datetime(2025, 1, 1)  # policy flag boundary


def weekly_sale_dates(start, end):
    dates = []
    d = start
    while d <= end:
        dates.append(d)
        d += timedelta(days=7)
    return dates


def synth_fx_series(dates):
    """Synthetic USD/KES with realistic gradual depreciation + noise.
    Replace this with your REAL USD_KES_monthly.csv by merging on month
    if you have it (see merge_real_fx() below)."""
    fx = []
    base = 102.0  # approx USD/KES back in 2019
    trend_per_week = 0.045  # gradual KES depreciation over the years
    val = base
    for _ in dates:
        val += trend_per_week + rng.normal(0, 0.6)
        val = max(val, 90)
        fx.append(val)
    return np.array(fx)


def synth_rainfall_series(dates):
    """Synthetic rainfall (mm/week) with seasonality for Kenyan tea belts
    (long rains ~Mar-May, short rains ~Oct-Dec)."""
    rainfall = []
    for d in dates:
        m = d.month
        if m in (3, 4, 5):
            mean = 140
        elif m in (10, 11, 12):
            mean = 100
        else:
            mean = 55
        rainfall.append(max(0, rng.normal(mean, mean * 0.25)))
    return np.array(rainfall)


def merge_real_fx(df, fx_csv_path, date_col="date", fx_col="USD_KES"):
    """OPTIONAL: overwrite synthetic FX with your real USD_KES_monthly.csv.
    Expects the CSV to have a date-like column and an FX value column.
    Call this manually after loading your real file if you have it."""
    real = pd.read_csv(fx_csv_path, parse_dates=[date_col])
    real["month"] = real[date_col].dt.to_period("M")
    df["month"] = df["sale_date"].dt.to_period("M")
    df = df.merge(real[["month", fx_col]], on="month", how="left")
    df["usd_kes"] = df[fx_col].fillna(df["usd_kes"])
    return df.drop(columns=["month", fx_col])


def main():
    dates = weekly_sale_dates(START_DATE, END_DATE)
    n_weeks = len(dates)

    fx = synth_fx_series(dates)
    rainfall = synth_rainfall_series(dates)

    # FX return (week-over-week % change) - macro volatility signal
    fx_return = np.zeros(n_weeks)
    fx_return[1:] = (fx[1:] - fx[:-1]) / fx[:-1]

    rows = []
    sale_number = 0
    # AR(1)-style mean-reverting shock per tea_type so price paths look real
    price_shock = {t: 0.0 for t in TEA_TYPES}

    for i, d in enumerate(dates):
        sale_number += 1
        year = d.year
        month = d.month
        base_year_price = ANNUAL_BASE.get(year, 2.13)
        season = MONTH_SEASONALITY[month]

        for tea_type in TEA_TYPES:
            # mean-reverting shock: correlated week to week, not white noise
            price_shock[tea_type] = 0.7 * price_shock[tea_type] + rng.normal(0, 0.05)

            type_premium = ORTHODOX_PREMIUM if tea_type == "Orthodox" else 0.0
            fx_effect = 0.15 * fx_return[i] * 100   # weaker KES -> mild price lift
            rain_effect = -0.002 * (rainfall[i] - 90)  # heavy rain -> supply/price friction

            base_price = (base_year_price + type_premium) * season
            avg_hammer_price = max(0.5, base_price + price_shock[tea_type] + fx_effect + rain_effect)
            highest_hammer_price = avg_hammer_price * rng.uniform(1.05, 1.20)

            grade = rng.choice(GRADES_BY_TYPE[tea_type])

            offered_kg = rng.normal(450_000, 60_000)
            offered_kg = max(offered_kg, 50_000)

            # unsold share improves (drops) after reserve price removal
            base_unsold = 0.12 if d < RESERVE_PRICE_REMOVAL_DATE else 0.07
            unsold_share = np.clip(rng.normal(base_unsold, 0.03), 0.0, 0.5)
            sold_kg = offered_kg * (1 - unsold_share)

            rows.append({
                "sale_date": d,
                "sale_number": sale_number,
                "tea_type": tea_type,
                "grade": grade,
                "avg_hammer_price_usd_kg": round(avg_hammer_price, 3),
                "highest_hammer_price_usd_kg": round(highest_hammer_price, 3),
                "offered_kg": int(offered_kg),
                "sold_kg": int(sold_kg),
                "unsold_share": round(unsold_share, 4),
                "usd_kes": round(fx[i], 3),
                "fx_return": round(fx_return[i], 5),
                "rainfall_mm": round(rainfall[i], 1),
                "reserve_price_removed_flag": int(d >= RESERVE_PRICE_REMOVAL_DATE),
            })

    df = pd.DataFrame(rows).sort_values(["sale_date", "tea_type"]).reset_index(drop=True)

    # --- Feature engineering (lag / rolling / volatility) per tea_type ---
    df = df.sort_values(["tea_type", "sale_date"])
    g = df.groupby("tea_type")["avg_hammer_price_usd_kg"]
    df["price_lag_1"] = g.shift(1)
    df["price_lag_4"] = g.shift(4)
    df["price_roll_mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    df["price_roll_mean_12"] = g.transform(lambda s: s.shift(1).rolling(12).mean())
    df["price_volatility_8"] = g.transform(lambda s: s.shift(1).rolling(8).std())
    df["price_change_pct"] = g.transform(lambda s: s.pct_change())

    df = df.sort_values(["sale_date", "tea_type"]).reset_index(drop=True)
    df = df.dropna().reset_index(drop=True)  # drop initial rows without enough history

    out_path = "kenya_tea_auction_synthetic.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df.head(10).to_string())
    print("\nPer-year, per-tea-type average price check:")
    print(df.groupby([df.sale_date.dt.year, "tea_type"])["avg_hammer_price_usd_kg"].mean().round(3))


if __name__ == "__main__":
    main()
