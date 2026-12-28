"""Walk-forward validation, metrics and baselines for Kisan Price Advisor."""
import numpy as np
import pandas as pd

TEST_YEARS = (2022, 2023, 2024, 2025)


def yearly_folds(df, h, test_years=TEST_YEARS):
    """Train on everything before the test year, test on that year.

    A gap of h days is left before the test year, because training targets
    near the end look h days ahead and would otherwise peek into the test year.
    """
    for year in test_years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")
        train = df[df["date"] < start - pd.Timedelta(days=h)]
        test = df[(df["date"] >= start) & (df["date"] < end)]
        yield year, train, test


def metrics(actual, pred):
    """Errors in percentage points, plus how often the direction is right."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "mae_pp": 100 * np.mean(np.abs(pred - actual)),
        "rmse_pp": 100 * np.sqrt(np.mean((pred - actual) ** 2)),
        "dir_acc_pct": 100 * np.mean((pred > 0) == (actual > 0)),
        "n": len(actual),
    }


# ---------- Baselines: simple rules the ML model must beat ----------

def no_change(df, h):
    """The price in h days will be the same as today."""
    return np.zeros(len(df))


def seasonal_naive(df, h):
    """The price will change the same way it did over these days last year."""
    return df[f"seasonal_change_{h}"].fillna(0).to_numpy()


def mean_reversion(df, h):
    """The price will move back to its 30-day average."""
    return (df["roll_mean_30"] / df["modal_price"] - 1).fillna(0).to_numpy()


BASELINES = {
    "no_change": no_change,
    "seasonal_naive": seasonal_naive,
    "mean_reversion": mean_reversion,
}