"""Metrics and figures."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_pct": float(np.mean(np.abs(err / y_true)) * 100),
        "bias": float(np.mean(err)),
    }


def plot_forecast_vs_actual(test: pd.DataFrame, preds: dict, path: str,
                            days: int = 14) -> None:
    window = test.iloc[-days * 24 :]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(window.index, window["demand"] / 1000, label="Actual",
            color="#1f4e79", lw=1.6)
    for name, series in preds.items():
        ax.plot(window.index, series.loc[window.index] / 1000,
                label=name, lw=1.1, alpha=0.85)
    ax.set_ylabel("Demand (thousands of reported units)")
    ax.set_title(f"Day-ahead (24h) forecast vs actual — last {days} days of test set")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_residuals(test: pd.DataFrame, pred: pd.Series, path: str) -> None:
    resid = (pred - test["demand"]) / 1000
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8),
                             gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(test.index, resid, lw=0.7, color="#1f4e79")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylabel("Residual (thousands)")
    axes[0].set_title("Gradient-boosting residuals over the test period")
    axes[0].grid(alpha=0.25)
    axes[1].hist(resid, bins=40, color="#5b8db8", edgecolor="white")
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Residual (thousands)")
    axes[1].set_title("Residual distribution")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def plot_baseline_comparison(metrics: dict, path: str) -> None:
    """metrics: {model_name: {'mae':..., 'rmse':...}} on the test set."""
    names = list(metrics)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(x - 0.2, [metrics[n]["mae"] / 1000 for n in names], 0.4,
           label="MAE", color="#1f4e79")
    ax.bar(x + 0.2, [metrics[n]["rmse"] / 1000 for n in names], 0.4,
           label="RMSE", color="#c47f42")
    for i, n in enumerate(names):
        ax.text(i - 0.2, metrics[n]["mae"] / 1000 + 0.08,
                f"{metrics[n]['mae'] / 1000:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, metrics[n]["rmse"] / 1000 + 0.08,
                f"{metrics[n]['rmse'] / 1000:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("Error (thousands of reported units)")
    ax.set_title("Test-set error: baselines vs gradient boosting (24h horizon)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
