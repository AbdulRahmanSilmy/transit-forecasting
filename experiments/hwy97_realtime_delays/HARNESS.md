# Evaluation harness spec

What the code that scores the real-time study must do. It is a **specification**: nothing here is built yet. Building it is the study's first ticket (RT0), once the owner approves the [charter](RESEARCH.md). The charter says what is measured and why; this file says how.

Once the owner has approved the built harness, these files are **protected**, and agents must not edit them without asking:

- `forecasting/forecasting/realtime_forecast_eval.py`: data preparation, live view, splits, the lean, ATSE, scoring and checks
- `forecasting/forecasting/realtime_forecast_display.py`: standard run figures
- `experiments/hwy97_realtime_delays/evaluate.py`: command line
- `experiments/hwy97_realtime_delays/config.json`: dates, thresholds and seeds

Candidate models go in `forecasting/forecasting/realtime_models.py`, which agents change freely (register new names in `make_realtime_model`).

**From the recurring study, imported and never edited:** `prepare_origin_visits` and the chaining functions in `delay_forecast_eval.py`, `traversal_models.py` and `dwell_models.py`. If one of them doesn't fit, write this study's own version.

## Command line

```
conda run -n transit_env python experiments/hwy97_realtime_delays/evaluate.py --model <name> --split dev --hypothesis RT1 --log-id RT-E002
```

`--split test` is refused without `--i-have-owner-approval`, and refused with it until the last test day has been archived. Loading any locked day another way, including through `--split dev` or a changed date, raises an error.

## Pipeline

1. **Load** trip updates and vehicle positions for route `97-KEL`, direction 0, for each window in `config.json`. Load windows one at a time to limit memory. Drop any journey whose service day is outside the window's `first_day` and `last_day`.
2. **Measure what happened:** arrivals and departures with `vehicle_stop_times`, `position_arrival_times` and `combine_arrival_times`, and exclusions as listed in the charter. Save an audit of every excluded visit and the reason.
3. **List the predictions to score:** each included visit at every whole minute from the bus's actual departure to its arrival, at most 60 min before it. Under 6 min, only visits with a vehicle-based arrival. Predictions before departure go in a separate table.
4. **Build the live view** at each minute (below).
5. **For each fold:** fit the recurring model, then the live model on errors from recurring forecasts that left out one week at a time, then each method's lean. All use only data that was final before the cutoff, which is the start of the day before the fold.
6. **Predict** with every method on the same rows, apply the lean, and keep both versions.
7. **Check** the charter's rules, then score. If a check fails, the run stops and prints no scores.

## Live view

Models never receive the raw feeds. The harness gives them what was published by each minute $t$, selected by `feed_timestamp`:

| Table | One row per | Contents |
|---|---|---|
| Bus | journey and $t$ | last stop seen passed, its observed arrival and departure delay, time since, latest position and its age |
| Recent traversals | segment, $t$ and earlier bus | travel time, its difference from the recurring forecast, when it finished, and its age at $t$ |
| Transit BC | visit and $t$ | its latest estimate |
| Schedule | visit | scheduled times from the feed's first publication for the journey |

The recent-traversals table can be emptied or swapped for another day's, which the charter's earlier-bus comparison and wrong-day check need. Models must still give a forecast when it is empty.

An earlier bus's traversal appears only once the position that shows its arrival has been published. Feed quirks that affect live progress are in [gtfs-rt-data.md](../../docs/gtfs-rt-data.md#known-quirks), such as jumping stop sequences and stop-12 departures.

## Model interface

```python
class RealtimeModel(Protocol):
    def fit(self, training: TrainingData) -> "RealtimeModel":
        """Learn from live views, out-of-sample recurring errors and true arrivals, all before the cutoff."""
    def predict(self, requests: pd.DataFrame, live: LiveView) -> np.ndarray:
        """Predicted arrival time for each (visit, t) request, in seconds after t."""
```

A model that produces a range also implements `predict_quantiles(requests, live, levels)`. Its point forecast is then its 25% quantile.

## The lean

The same function for every method, Transit BC included:

1. Take the method's predictions on training days. For a model that learns, these must be out-of-sample, as in step 5.
2. Group them by the minutes ahead **the forecast shows** at $t$, because the actual time isn't known yet: 0–3, 3–6, 6–10, 10–15, 15–20, 20–30, 30–40 and 40 or more.
3. In each group, find the shift that minimises ATSE. This is the 25% quantile of actual minus predicted arrival, weighted by one over the tolerance.
4. Apply it, interpolating linearly between the middles of the groups (50 min for the last) so that forecasts don't jump at the edges.
5. Move any result earlier than $t$ to $t$.

`exploration/issue-86/lean_transit_bc.py` has a working version, used for the charter's numbers.

## Scores

- **ATSE** as in [atse-metric.md](../../docs/atse-metric.md): tolerance $1.2\sqrt{h + 0.5}$ min, early buses counted 3 times, plain average.
- **Paired differences** against R0, P, R1 and the current best, leaned and not leaned, with a 95% interval from resampling service days (2,000 draws, seed 42).
- **The other measures** the charter lists, overall and by fold, time ahead, stop and period, and for weeks 1–6 and 7–9.
- **Very large errors:** the size of the error, early or late, is over `large_error_tolerances` times the tolerance at the actual time ahead. The 3× weight for early buses isn't used here.

## Checks

| Check | Passes when |
|---|---|
| Publication times | No row in the live view at $t$ was published after $t$ |
| Changed future | After altering every row published after $t$, forecasts at 200 sampled times are identical |
| Cutoffs | No training row became final after the fold's cutoff |
| Identical rows | Every method has a forecast for every scored row; the rest are counted |
| Locked days | No loaded journey has a service day in a locked window |
| Wrong day | With earlier buses taken from another day of the same type, the model doesn't beat itself with no earlier buses by 1% or more. Skipped for models that don't use them |
| Transit BC reproduced (RT0 only) | ATSE as published on weeks 1–6 is within 0.005 of 0.663, and any difference is explained |

## Run tracking

MLflow, in the existing local store and the experiment `hwy97_realtime_delays`, as in the [recurring study](../hwy97_recurring_delays/HARNESS.md#run-tracking-mlflow): git hash, dirty flag, split, model, hypothesis and log ID as tags; `config.json` as params; scores and check results as metrics. Artifacts are `predictions.parquet`, `metrics.json`, `audit.csv`, the fitted leans and the figures. Each run prints a row for [LOG.md](LOG.md).

**Figures:** ATSE by time ahead for every method, ATSE by day, bias by stop, and a few single trips showing each forecast minute by minute against the actual arrival.

## Unit tests

`forecasting/tests/unit/test_realtime_forecast_eval.py` covers at least:

- ATSE matches the worked examples in `atse-metric.md`: 10 min ahead, 2 min late scores 0.51 and 2 min early scores 1.54;
- 10 min ahead, an error of 5.9 min either way is very large and one of 5.7 min isn't;
- the lean recovers a known shift, uses the time shown rather than the actual time, and never gives a time before $t$;
- a report published one second after $t$ changes nothing at $t$;
- an earlier bus still on a segment isn't offered as a finished traversal;
- recurring errors used for training come from weeks the model didn't see;
- R1 equals P until the departure is published;
- UBCO has no scored row under 6 min;
- locked days are refused through every option.
