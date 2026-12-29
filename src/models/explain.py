"""Plain-language explanations of model predictions using SHAP."""
import pandas as pd
import shap

FRIENDLY = {
    "modal_price": "today's price level",
    "lag_1": "yesterday's price",
    "lag_7": "the price a week ago",
    "lag_14": "the price two weeks ago",
    "lag_28": "the price four weeks ago",
    "lag_365": "the price a year ago",
    "roll_mean_7": "the average price over the last week",
    "roll_std_7": "price swings over the last week",
    "roll_mean_30": "the average price over the last month",
    "roll_std_30": "price swings over the last month",
    "mom_7": "the price change over the last week",
    "mom_28": "the price change over the last month",
    "price_vs_30d": "today's price compared with the monthly average",
    "days_since_trade": "days since the mandi last traded",
    "seasonal_change_7": "how prices moved at this time last year (1 week)",
    "seasonal_change_14": "how prices moved at this time last year (2 weeks)",
    "seasonal_change_28": "how prices moved at this time last year (4 weeks)",
    "rain_7d": "rainfall in the last week",
    "rain_30d": "rainfall in the last month",
    "rain_90d": "rainfall in the last three months",
    "tmax_7d": "daytime temperature last week",
    "tmin_7d": "night temperature last week",
    "month": "the month of the year",
    "day_of_week": "the day of the week",
    "week_of_year": "the week of the year",
    "is_holiday": "a public holiday",
    "days_to_diwali": "days until Diwali",
    "msp": "the MSP level",
    "price_to_msp": "today's price compared with MSP",
    "crop_code": "the crop",
    "market_code": "the mandi",
}


def shap_values(model, X, shrink=1.0):
    """SHAP values for a LightGBM model, scaled by the model's shrink factor."""
    raw = shap.TreeExplainer(model)(X)
    return shap.Explanation(values=raw.values * shrink,
                            base_values=raw.base_values * shrink,
                            data=raw.data,
                            feature_names=list(X.columns))


def top_reasons(sv_row, k=3):
    """The k factors that moved this forecast most, in plain words."""
    s = pd.Series(sv_row.values, index=sv_row.feature_names)
    top = s.reindex(s.abs().sort_values(ascending=False).index)[:k]
    return [f"{FRIENDLY.get(f, f)} pushed the forecast {'up' if v > 0 else 'down'} "
            f"by {abs(100 * v):.1f} points" for f, v in top.items()]