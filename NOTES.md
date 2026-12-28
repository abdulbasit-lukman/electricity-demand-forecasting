# Design notes

## The one-sentence version
I forecast a Moroccan city's total electricity demand 24 hours ahead with
gradient boosting on lag features, evaluated on a strictly later test
period against persistence and seasonal-naive baselines — and it beats them
by about 27% on MAE while still over-forecasting into winter, which I
report rather than hide.

## Why the horizon drives every design choice
"Forecast demand" is meaningless until you say *how far ahead* and *what is
known when the forecast is made*. Day-ahead (24h) is the operationally
useful horizon for planning generation and distribution. It also forbids
the most common leakage in notebook forecasting: using lag-1 demand or
same-hour weather to "predict" the current hour. In my features the
shortest demand lag is 24h, rolling statistics end at t−24h, and weather
is yesterday's weather. Calendar features are the exception — tomorrow's
hour and weekday are known today.

## Why a temporal split, and what it costs
Shuffling hourly rows would put near-duplicates of test hours in training
(demand is strongly autocorrelated) and inflate every score. Splitting by
time — train to mid-September, validate to early November, test to
30 December — mimics deployment. The cost is seasonal asymmetry: the test
set is late autumn/winter only, so the summer peak is never tested, and
the model carries a +407 bias (systematic over-forecast) as demand falls.
That bias is a finding, not a blemish to tune away on the test set.

## Why predict the delta from yesterday
Tree ensembles predict within the range of levels they saw in training;
they do not extrapolate a trend. Demand level shifts a lot across the year
(July mean ≈ 88k, December ≈ 64k), so predicting the raw level fights the
seasonal shift. Predicting y[t] − y[t−24] and adding yesterday back anchors
the forecast on persistence and lets the trees learn the *correction*
(weekday effects, recent momentum, weather). I did not assume this was
better: direct and delta formulations were both candidates, and validation
MAE chose delta (1,349 vs 1,423 for the best direct model).

## Why these baselines and metrics
- Persistence (same hour yesterday) and seasonal naive (same hour last
  week) are what an operator gets for free. Beating them is the minimum
  bar for ML; here they already achieve ~3.2–3.4% test MAPE.
- MAE is the typical miss in demand units; RMSE punishes the large misses
  that stress a grid; MAPE makes the error scale-free; bias exposes
  systematic over/under-forecasting that MAE alone hides.
- Permutation importance (on validation) says day-of-week, hour, and the
  day/week demand differences carry the signal; lagged weather adds little
  at a 24h horizon. Correlated lag features share credit, so I read the
  ranking qualitatively, not as exact attribution.

## Why Tetouan, and the Nigeria caveat
I wanted Nigerian data. Publicly accessible, hourly, city-level Nigerian
demand series are not available in a usable form, so I used an accessible
African city dataset with a clear licence (UCI, CC BY 4.0) and documented
the substitution. The pipeline — horizon-safe lags, temporal split,
baselines, delta formulation — is what transfers to Nigerian feeder data.
The fitted model does not: climate, calendar (including Ramadan timing),
appliance mix and network structure differ, and where supply is rationed,
recorded consumption understates latent demand, so a model can learn the
load-shedding pattern instead of true demand.

## Limitations to state before anyone asks
1. One city, one year (2017); test period is winter only — summer-peak
   performance is unproven.
2. No holiday/Ramadan features; no weather forecast input (lagged weather
   only); point forecasts with no uncertainty intervals.
3. Source does not state units; I report "reported units" (kW-scale
   magnitudes) rather than asserting kW.
4. Zones are summed to a city total; zone-level dynamics are averaged away.

## Likely questions and short answers
- "Why is MAPE only ~2.4% — is that realistic?" — For day-ahead city-level
  demand with strong daily/weekly patterns, yes; even the free baselines
  get ~3.2%. The claim is the improvement over baselines on a later test
  period, not the absolute number.
- "Why not an LSTM/Transformer?" — With one year of hourly data and strong
  lag structure, gradient boosting on engineered lags is competitive,
  fast on CPU, and easier to keep leakage-free. Sequence models are future
  work if more years of data are available.
- "What would make this deployable in Nigeria?" — Local feeder/substation
  series (ideally multiple years), holiday calendar, weather forecasts as
  inputs, quantile forecasts for planning margins, and a backtest across
  a full year including peak season — plus explicit handling of
  supply-constrained (served vs latent) demand.
