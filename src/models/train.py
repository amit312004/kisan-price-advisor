"""Model definitions for Kisan Price Advisor."""
import numpy as np
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

LGBM_PARAMS = dict(
    objective="regression_l1",   # optimises absolute error, robust to price spikes
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)


def make_model(name):
    """Return a fresh, untrained model."""
    if name == "ridge":
        # Ridge cannot handle missing values, so fill them and scale the features first
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    if name == "lightgbm":
        return lgb.LGBMRegressor(**LGBM_PARAMS)   # LightGBM handles missing values itself
    raise ValueError(f"Unknown model: {name}")


def clip_target(y, low=0.01, high=0.99):
    """Limit extreme training targets so a few freak spikes don't dominate training."""
    lo, hi = np.nanquantile(y, [low, high])
    return np.clip(y, lo, hi)

import pandas as pd

LGBM_SMALL = dict(
    objective="regression_l1",
    n_estimators=2000,          # an upper limit; early stopping picks the real number
    learning_rate=0.02,
    num_leaves=15,              # simpler trees than before (31)
    min_child_samples=200,      # each leaf needs more data (was 50)
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=5.0,             # extra penalty on complex trees
    random_state=42,
    verbose=-1,
)


def fit_tuned(train, features, target, h, val_days=365):
    """Fit LightGBM with early stopping and a shrinkage factor, using only training data.

    The last `val_days` of the training data act as a validation year.
    Returns (final_model, shrink_factor, number_of_trees).
    """
    cut = train["date"].max() - pd.Timedelta(days=val_days)
    tr = train[train["date"] < cut - pd.Timedelta(days=h)]   # gap, as in yearly_folds
    va = train[train["date"] >= cut]

    m = lgb.LGBMRegressor(**LGBM_SMALL)
    m.fit(tr[features], clip_target(tr[target]),
          eval_set=[(va[features], va[target])], eval_metric="l1",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    n_trees = m.best_iteration_ or LGBM_SMALL["n_estimators"]

    pv = m.predict(va[features])
    alphas = np.linspace(0, 1, 11)
    errors = [np.mean(np.abs(a * pv - va[target])) for a in alphas]
    alpha = float(alphas[int(np.argmin(errors))])

    final = lgb.LGBMRegressor(**{**LGBM_SMALL, "n_estimators": n_trees})
    final.fit(train[features], clip_target(train[target]))
    return final, alpha, n_trees