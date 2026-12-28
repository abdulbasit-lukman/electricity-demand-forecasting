"""Train and evaluate day-ahead electricity demand forecasts.

Usage:
    python train.py           # full run: metrics.json + figures
    python train.py --smoke   # tiny run that only verifies the pipeline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from src.data import HORIZON_HOURS, build_features, load_hourly, temporal_split
from src.evaluate import (plot_baseline_comparison, plot_forecast_vs_actual,
                          plot_residuals, regression_metrics)
from src.models import (CANDIDATES, baseline_predictions, fit_candidate,
                        predict_candidate)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "Tetuan City power consumption.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--smoke", action="store_true",
                        help="few boosting iterations; writes metrics_smoke.json")
    args = parser.parse_args()

    hourly = load_hourly(args.data)
    frame = build_features(hourly)
    train, val, test = temporal_split(frame)
    feature_cols = [c for c in frame.columns if c != "demand"]
    print(f"hourly rows={len(hourly)} supervised rows={len(frame)} "
          f"train={len(train)} val={len(val)} test={len(test)}")

    # Model selection on validation MAE only; the test set is touched once.
    val_scores = {}
    for name in CANDIDATES:
        model = fit_candidate(name, train, feature_cols, smoke=args.smoke)
        pred = predict_candidate(name, model, val, feature_cols)
        val_scores[name] = regression_metrics(val["demand"], pred)
        print(f"val {name}: MAE={val_scores[name]['mae']:.1f} "
              f"MAPE={val_scores[name]['mape_pct']:.2f}%")
    best_name = min(val_scores, key=lambda n: val_scores[n]["mae"])

    # Refit the winner on train+validation, then evaluate on the test set.
    train_val = pd.concat([train, val])
    final = fit_candidate(best_name, train_val, feature_cols, smoke=args.smoke)
    test_pred = predict_candidate(best_name, final, test, feature_cols)

    results = {
        "task": f"Forecast total hourly city demand {HORIZON_HOURS}h ahead "
                "(day-ahead); features use only information available at t-24h",
        "dataset": {
            "name": "Power Consumption of Tetouan City (UCI ML Repository, id 849)",
            "doi": "10.24432/C5B034",
            "licence": "CC BY 4.0",
            "raw_rows_10min": int(len(hourly) * 6),
            "hourly_rows": int(len(hourly)),
            "period": [str(hourly.index.min()), str(hourly.index.max())],
            "target": "sum of Zone 1+2+3 power consumption, hourly mean",
            "units_note": "UCI page does not state units; values are on a "
                          "kW scale for a city of this size and are reported "
                          "here as 'reported units'",
            "demand_mean": float(hourly["demand"].mean()),
            "demand_min": float(hourly["demand"].min()),
            "demand_max": float(hourly["demand"].max()),
        },
        "splits_temporal": {
            name: {"rows": int(len(part)),
                   "start": str(part.index.min()), "end": str(part.index.max())}
            for name, part in [("train", train), ("validation", val),
                               ("test", test)]
        },
        "features": feature_cols,
        "validation_candidate_scores": val_scores,
        "selected_model": best_name,
        "selected_params": CANDIDATES[best_name][0],
        "selected_target_mode": CANDIDATES[best_name][1],
        "validation_metrics_refit_model_note":
            "validation metrics below are for baselines only; candidate "
            "scores above come from models trained on the train split only",
        "test_metrics": {},
        "validation_baseline_metrics": {},
    }
    for name, series in baseline_predictions(val).items():
        results["validation_baseline_metrics"][name] = regression_metrics(
            val["demand"], series)
    test_preds = dict(baseline_predictions(test))
    test_preds["gradient_boosting"] = test_pred
    for name, series in test_preds.items():
        results["test_metrics"][name] = regression_metrics(test["demand"], series)
        m = results["test_metrics"][name]
        print(f"test {name}: MAE={m['mae']:.1f} RMSE={m['rmse']:.1f} "
              f"MAPE={m['mape_pct']:.2f}% bias={m['bias']:.1f}")

    # Permutation importance on validation (model trained on train only,
    # so validation is still unseen for this measurement).
    # For delta models the probe predicts the change from lag_24h, so its
    # permutation importance is measured against that same delta target.
    probe = fit_candidate(best_name, train, feature_cols, smoke=args.smoke)
    probe_target = (val["demand"] - val["lag_24h"]
                    if CANDIDATES[best_name][1] == "delta" else val["demand"])
    perm = permutation_importance(probe, val[feature_cols], probe_target,
                                  n_repeats=5, random_state=42,
                                  scoring="neg_mean_absolute_error")
    results["permutation_importance_val_mae_increase"] = {
        col: float(imp) for col, imp in sorted(
            zip(feature_cols, perm.importances_mean),
            key=lambda kv: -kv[1])
    }

    out_name = "metrics_smoke.json" if args.smoke else "metrics.json"
    (ROOT / "results" / out_name).write_text(json.dumps(results, indent=2))
    print(f"wrote results/{out_name}")

    if not args.smoke:
        plot_forecast_vs_actual(
            test,
            {"Gradient boosting": test_pred,
             "Persistence (lag 24h)": test_preds["persistence_lag24h"],
             "Seasonal naive (lag 168h)": test_preds["seasonal_naive_lag168h"]},
            str(ROOT / "figures" / "forecast_vs_actual.svg"))
        plot_residuals(test, test_pred,
                       str(ROOT / "figures" / "residuals.svg"))
        plot_baseline_comparison(results["test_metrics"],
                                 str(ROOT / "figures" / "baseline_comparison.svg"))
        print("wrote figures/*.svg")


if __name__ == "__main__":
    main()
