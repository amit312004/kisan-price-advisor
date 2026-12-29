"""Sell-or-hold decision layer and backtest for Kisan Price Advisor."""
import numpy as np
import pandas as pd

# Daily costs as a fraction of today's price (storage) and of the stored quantity (spoilage).
# THESE ARE PLACEHOLDER ASSUMPTIONS. Replace them with values from published sources
# (e.g. government or NABARD studies on storage costs and post-harvest losses) and cite them.
COSTS = {
    "Onion":               {"storage": 0.0005, "spoilage": 0.0015},
    "Potato":              {"storage": 0.0010, "spoilage": 0.0003},
    "Wheat":               {"storage": 0.0003, "spoilage": 0.0001},
    "Paddy(Dhan)(Common)": {"storage": 0.0003, "spoilage": 0.0001},
}

# Main harvest months, when farmers have fresh produce to sell
HARVEST_MONTHS = {
    "Onion": [3, 4, 5],
    "Potato": [2, 3],
    "Wheat": [4, 5],
    "Paddy(Dhan)(Common)": [10, 11, 12],
}


def hold_return(change, h, storage, spoilage):
    """Net return from holding h days instead of selling today.

    Spoilage reduces the quantity sold later; storage cost is charged on today's value.
    """
    return (1 + change) * (1 - spoilage * h) - 1 - storage * h


def backtest(preds, h, margin=0.02, cost_scale=1.0, harvest_only=False):
    """Compare four strategies on out-of-sample predictions for one horizon."""
    d = preds[preds["horizon"] == h].copy()
    if harvest_only:
        months = d["date"].dt.month
        d = d[[m in HARVEST_MONTHS[c] for c, m in zip(d["commodity"], months)]]

    storage = d["commodity"].map(lambda c: COSTS[c]["storage"]) * cost_scale
    spoilage = d["commodity"].map(lambda c: COSTS[c]["spoilage"]) * cost_scale

    d["actual_hold"] = hold_return(d["actual"], h, storage, spoilage)
    d["pred_hold"] = hold_return(d["pred"], h, storage, spoilage)
    d["advice"] = np.where(d["pred_hold"] > margin, "HOLD", "SELL NOW")

    d["sell_now"] = 0.0
    d["always_hold"] = d["actual_hold"]
    d["model_advice"] = np.where(d["advice"] == "HOLD", d["actual_hold"], 0.0)
    d["perfect_foresight"] = d["actual_hold"].clip(lower=0)
    return d


STRATEGIES = ["sell_now", "always_hold", "model_advice", "perfect_foresight"]


def summarise(d):
    """Average result per decision, overall and per crop."""
    def one(g):
        hold = g[g["advice"] == "HOLD"]
        out = {f"{s}_gain_%": 100 * g[s].mean() for s in STRATEGIES}
        out["model_rs_per_quintal"] = (g["model_advice"] * g["modal_price"]).mean()
        out["hold_advised_%"] = 100 * (g["advice"] == "HOLD").mean()
        out["hold_won_%"] = 100 * (hold["actual_hold"] > 0).mean() if len(hold) else np.nan
        out["worst_5pct_hold_%"] = 100 * hold["actual_hold"].quantile(0.05) if len(hold) else np.nan
        out["share_of_perfect_%"] = 100 * g["model_advice"].mean() / g["perfect_foresight"].mean()
        out["decisions"] = len(g)
        return pd.Series(out)

    per_crop = d.groupby("commodity").apply(one)
    per_crop.loc["All crops"] = one(d)
    return per_crop.round(2)