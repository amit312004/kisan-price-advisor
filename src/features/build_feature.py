"""Feature engineering for Kisan Price Advisor.

Rule: every feature for date t uses only information known on or before t.
Targets use future prices and must never be used as features.
"""
import pandas as pd

HORIZONS = (7, 14, 28)

FEATURES = [
    "modal_price", "lag_1", "lag_7", "lag_14", "lag_28", "lag_365",
    "roll_mean_7", "roll_std_7", "roll_mean_30", "roll_std_30",
    "mom_7", "mom_28", "price_vs_30d", "days_since_trade",
    "seasonal_change_7", "seasonal_change_14", "seasonal_change_28",
    "rain_7d", "rain_30d", "rain_90d", "tmax_7d", "tmin_7d",
    "month", "day_of_week", "week_of_year", "is_holiday", "days_to_diwali",
    "msp", "price_to_msp", "crop_code", "market_code",
]


def _one_series(g, horizons=HORIZONS):
    """Features and targets for one crop at one mandi (a full daily calendar)."""
    g = g.sort_values("date").copy()
    price = g["modal_price"]
    filled = price.ffill(limit=7)      # carry the last known price over short gaps
    past = filled.shift(1)             # yesterday and earlier only

    last_trade = g["date"].where(price.notna()).ffill()
    g["days_since_trade"] = (g["date"] - last_trade).dt.days

    for lag in (1, 7, 14, 28, 365):
        g[f"lag_{lag}"] = filled.shift(lag)
    for w in (7, 30):
        g[f"roll_mean_{w}"] = past.rolling(w, min_periods=3).mean()
        g[f"roll_std_{w}"] = past.rolling(w, min_periods=3).std()

    g["mom_7"] = filled / filled.shift(7) - 1
    g["mom_28"] = filled / filled.shift(28) - 1
    g["price_vs_30d"] = filled / g["roll_mean_30"] - 1

    for h in horizons:
        # What happened over the same h days last year (already known today)
        g[f"seasonal_change_{h}"] = filled.shift(365 - h) / filled.shift(365) - 1
        # TARGET: price on the first trading day at or after t+h (within 3 days)
        future = price.bfill(limit=3).shift(-h)
        g[f"target_{h}"] = future / price - 1
    return g


def build_features(table, horizons=HORIZONS):
    """Build features and targets for every crop and mandi."""
    parts = [_one_series(g, horizons) for _, g in table.groupby(["commodity", "market"])]
    out = pd.concat(parts, ignore_index=True)
    if "msp" in out.columns:
        out["price_to_msp"] = out["modal_price"] / out["msp"]
    out["is_holiday"] = out["is_holiday"].astype(int)
    out["crop_code"] = out["commodity"].astype("category").cat.codes
    out["market_code"] = out["market"].astype("category").cat.codes
    return out