"""Load the Tetouan city power data and build horizon-safe features.

Forecast task: predict total city demand at hour ``t`` with a 24-hour
(day-ahead) horizon. Every feature must therefore be knowable at ``t - 24``:

- demand lags start at 24 hours (never 1 hour -- that would leak the future
  relative to the forecast origin),
- rolling statistics are computed on the series shifted by 24 hours,
- weather is lagged by 24 hours, because the weather at hour ``t`` is not
  known a day ahead (a real deployment would use a weather *forecast*),
- calendar features describe hour ``t`` itself, which is known in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ZONE_COLUMNS = [
    "Zone 1 Power Consumption",
    "Zone 2  Power Consumption",
    "Zone 3  Power Consumption",
]
WEATHER_COLUMNS = {
    "Temperature": "temperature",
    "Humidity": "humidity",
    "Wind Speed": "wind_speed",
    "general diffuse flows": "general_diffuse",
    "diffuse flows": "diffuse",
}
HORIZON_HOURS = 24
LAGS = [24, 48, 72, 96, 168, 336]


def load_hourly(csv_path: str) -> pd.DataFrame:
    """Read the 10-minute CSV and aggregate to hourly mean demand."""
    raw = pd.read_csv(csv_path)
    raw["timestamp"] = pd.to_datetime(raw["DateTime"])
    raw = raw.sort_values("timestamp")
    if raw["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in source data")
    raw["demand"] = raw[ZONE_COLUMNS].sum(axis=1)
    rename = {**WEATHER_COLUMNS}
    hourly = (
        raw.set_index("timestamp")
        .rename(columns=rename)
        .resample("h")
        .mean(numeric_only=True)
    )
    keep = ["demand", *WEATHER_COLUMNS.values()]
    hourly = hourly[keep].dropna()
    return hourly


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Return a supervised frame: one row per target hour ``t``."""
    df = pd.DataFrame(index=hourly.index)
    y = hourly["demand"]
    df["demand"] = y
    for lag in LAGS:
        df[f"lag_{lag}h"] = y.shift(lag)
    shifted = y.shift(HORIZON_HOURS)  # everything below ends at t-24
    df["rolling_mean_24h"] = shifted.rolling(24).mean()
    df["rolling_mean_168h"] = shifted.rolling(168).mean()
    df["rolling_std_24h"] = shifted.rolling(24).std()
    df["diff_day"] = df["lag_24h"] - df["lag_48h"]
    df["diff_week"] = df["lag_24h"] - df["lag_168h"]
    for col in WEATHER_COLUMNS.values():
        df[f"{col}_lag24h"] = hourly[col].shift(HORIZON_HOURS)
    df["temperature_rolling_mean_24h"] = (
        hourly["temperature"].shift(HORIZON_HOURS).rolling(24).mean()
    )
    idx = df.index
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    return df.dropna()


def temporal_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    """Split strictly by time: earliest rows train, latest rows test."""
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = df.iloc[:n_train]
    val = df.iloc[n_train : n_train + n_val]
    test = df.iloc[n_train + n_val :]
    assert train.index.max() < val.index.min() < test.index.min()
    assert val.index.max() < test.index.min()
    return train, val, test
