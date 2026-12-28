"""Baselines and the gradient-boosting model.

Baselines are deliberately simple and use only information available at the
forecast origin (t - 24h):
- persistence ("naive"): demand at the same hour yesterday, y[t-24]
- seasonal naive: demand at the same hour last week, y[t-168]

The gradient-boosting candidates come in two target formulations, and the
validation set decides between them:
- "direct": predict demand y[t] itself
- "delta": predict the change y[t] - y[t-24], then add yesterday's value
  back. Anchoring on persistence helps tree models, which cannot extrapolate
  a seasonal level shift (e.g. summer peak into winter) from raw levels.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

_SHALLOW = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                min_samples_leaf=20, l2_regularization=0.1)
_DEFAULT = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.1)

# name -> (params, target_mode); winner chosen on validation MAE only.
CANDIDATES = {
    "hgb_direct_shallow": (_SHALLOW, "direct"),
    "hgb_direct_default": (_DEFAULT, "direct"),
    "hgb_delta_shallow": (_SHALLOW, "delta"),
    "hgb_delta_default": (_DEFAULT, "delta"),
}


def baseline_predictions(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "persistence_lag24h": df["lag_24h"],
        "seasonal_naive_lag168h": df["lag_168h"],
    }


def make_model(name: str, seed: int = 42, smoke: bool = False):
    params = dict(CANDIDATES[name][0])
    if smoke:
        params["max_iter"] = 20
    return HistGradientBoostingRegressor(random_state=seed, **params)


def fit_candidate(name: str, frame: pd.DataFrame, feature_cols, smoke=False):
    model = make_model(name, smoke=smoke)
    mode = CANDIDATES[name][1]
    target = frame["demand"] - frame["lag_24h"] if mode == "delta" \
        else frame["demand"]
    model.fit(frame[feature_cols], target)
    return model


def predict_candidate(name: str, model, frame: pd.DataFrame,
                      feature_cols) -> pd.Series:
    raw = model.predict(frame[feature_cols])
    if CANDIDATES[name][1] == "delta":
        raw = raw + frame["lag_24h"].to_numpy()
    return pd.Series(raw, index=frame.index)
