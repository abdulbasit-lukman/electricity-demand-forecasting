# Electricity Demand Forecasting (Day-Ahead)

**Question:** How accurately can I forecast a city's total electricity demand
**24 hours ahead** — the horizon a distribution operator actually plans
against — using only information available a day in advance, and how much
does a machine-learning model improve on the obvious baselines?

I built this with Nigeria in mind, where demand forecasting matters for
planning generation and distribution. I could not find publicly accessible
hourly Nigerian demand data in a usable form, so I used the closest
accessible African equivalent: a full year of 10-minute power-consumption
records for **Tetouan, Morocco** (see Dataset). The method transfers; the
fitted model does not automatically — that distinction is spelled out under
Limitations.

## Headline results (held-out test period)

Temporal split, no shuffling: train 15 Jan–16 Sep 2017 (5,880 hours),
validation 17 Sep–8 Nov 2017 (1,260 hours), test 8 Nov–30 Dec 2017
(1,260 hours). The model and its formulation were chosen on validation MAE;
the test set was evaluated once, after refitting on train + validation.

| Model (24h horizon) | Test MAE | Test RMSE | Test MAPE | Test bias |
|---|---|---|---|---|
| Persistence — same hour yesterday (naive) | 2,107 | 3,248 | 3.37% | +21 |
| Seasonal naive — same hour last week | 2,045 | 2,916 | 3.21% | −58 |
| **Gradient boosting (lag features)** | **1,501** | **2,109** | **2.37%** | **+407** |

Mean hourly demand over the year is about 71,223 reported units, so the
gradient-boosting MAE is roughly 2.1% of mean demand. It cuts MAE by about
27% versus the stronger (seasonal-naive) baseline. The positive bias means
it systematically **over-forecasts** in the late-autumn/winter test period —
the seasonal level is falling and the model, trained mostly on higher-demand
months, does not fully follow it down. Full numbers, including validation
scores for every candidate, are in [`results/metrics.json`](results/metrics.json).

![Forecast vs actual](figures/forecast_vs_actual.svg)
![Baseline comparison](figures/baseline_comparison.svg)
![Residuals](figures/residuals.svg)

## Dataset

**Power Consumption of Tetouan City**, UCI Machine Learning Repository
(id 849), donated by Abdulwahed Salam and Abdelaziz El Hibaoui
(Abdelmalek Essaadi University). Three distribution networks (zones) of
Tetouan, in northern Morocco, recorded every 10 minutes through 2017,
with temperature, humidity, wind speed and diffuse-flow weather variables.

- Landing page: https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city
- Direct download used here: https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip
- Citation: Salam, A. & El Hibaoui, A. (2018). *Power Consumption of
  Tetouan City* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5B034
- **Licence: CC BY 4.0.** Raw data are still not redistributed in this repo
  (`data/` is gitignored); download them from the link above.

Verified on download: 52,416 rows, 1 Jan 2017 00:00 to 30 Dec 2017 23:50,
no missing values, no duplicate timestamps, regular 10-minute spacing.
I aggregate to **hourly mean total demand** (Zone 1 + Zone 2 + Zone 3),
giving 8,736 hourly rows (mean ≈ 71,223, range ≈ 37,408–133,130).
The UCI page does not state units; the magnitudes are on a kW scale for a
city of this size, so I report errors in "reported units" rather than
asserting kW.

## Method

1. **Horizon first.** The target is demand at hour *t*, forecast at *t − 24h*.
   Every feature must be knowable at the forecast origin, so:
   - demand lags start at 24h (24, 48, 72, 96, 168, 336h) — a 1-hour lag
     would leak information from after the forecast origin;
   - rolling means/std are computed on the series shifted by 24h;
   - weather is lagged 24h, because the weather at hour *t* is not known a
     day ahead (a real deployment would plug in a weather *forecast*);
   - calendar features (hour, day-of-week, day-of-year, weekend) describe
     hour *t* itself, which is known in advance.
2. **Temporal split (70/15/15 by time, never shuffled).** Random splits leak
   the future into training and flatter every model; here validation and
   test are strictly later than training, as in real deployment.
3. **Baselines.** Persistence (yesterday, same hour) and seasonal naive
   (last week, same hour). Any ML model that cannot beat these is not
   earning its complexity — and on this data they are already strong
   (MAPE ≈ 3.2–3.4% on test).
4. **Model.** `HistGradientBoostingRegressor` (scikit-learn) on 24 lag,
   rolling, weather-lag and calendar features. I compared four candidates
   on validation MAE: two sizes × two target formulations — predicting
   demand directly vs predicting the **change from yesterday's same hour**
   ("delta", then adding yesterday's value back). The delta formulation won
   on validation (MAE 1,349 vs 1,423 for the best direct model); anchoring
   on persistence helps tree models, which cannot extrapolate a seasonal
   level shift from raw levels. The winner was refit on train + validation
   before the single test evaluation.
5. **Metrics.** MAE (typical absolute error, in demand units), RMSE
   (penalises large misses, which matter for grid planning), MAPE
   (scale-free percentage), and bias (systematic over/under-forecasting).
   Permutation importance on validation is recorded in `metrics.json`:
   day-of-week and hour calendar features and the day/week demand
   differences matter most; lagged weather adds little at this horizon.

## Limitations

- **Not Nigerian data.** Tetouan's climate, calendar, appliance mix and
  network differ from any Nigerian city. More importantly, where supply is
  constrained, *recorded consumption is not latent demand* — a model
  trained on served load learns the rationing pattern too. Applying this
  approach in Nigeria needs local feeder/substation data and care about
  what the meter actually measures.
- **One year, winter test set.** Training covers the summer peak
  (July mean ≈ 88,174 vs December ≈ 63,751), but the test period is only
  late autumn/winter. Performance at the summer peak — when errors cost
  most — is untested. A second year would allow a full-year backtest.
- **No holiday/Ramadan features.** Ramadan (late May–June 2017) and public
  holidays shift daily patterns; the calendar features only capture
  hour/weekday/annual seasonality.
- **Weather is lagged, not forecast.** Using yesterday's weather is honest
  for a day-ahead horizon but weaker than a real weather forecast input.
- **Point forecasts only.** Grid planning needs uncertainty (prediction
  intervals / quantiles), which this project does not yet produce.
- **Units unstated** by the source (see Dataset), timestamps are naive
  local time as recorded, and the three zones are summed — zone-level
  forecasting could behave differently.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && cd data
curl -L -o tetouan.zip "https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip"
unzip tetouan.zip && cd ..
.venv/bin/python train.py --smoke   # few boosting iterations, verifies the pipeline
.venv/bin/python train.py           # full run: results/metrics.json + figures/
```

The full run is CPU-only and takes a few minutes on a shared VM
(single-threaded is fastest under contention:
`OMP_NUM_THREADS=1 .venv/bin/python train.py`).

## Key takeaways

- In time-series work the **evaluation design is the project**: horizon,
  feature availability at the forecast origin, and a strictly temporal
  split decide whether the numbers mean anything.
- Strong baselines are the honest yardstick — persistence and seasonal
  naive already reach ~3.2% MAPE here, so the ML claim is the *improvement*
  (~27% lower MAE), not the raw error.
- Predicting the change from yesterday beat predicting the level, because
  demand levels shift seasonally and trees do not extrapolate.
- Bias is a first-class metric: a model can win on MAE while systematically
  over-forecasting into winter, which is exactly what an operator needs to
  know before trusting it.

Design notes: [`NOTES.md`](NOTES.md).
