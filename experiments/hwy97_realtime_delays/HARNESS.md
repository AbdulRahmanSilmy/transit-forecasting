# Evaluation harness

How the code that scores the real-time study works. It was built in RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)) and is waiting for the owner's approval. The [charter](RESEARCH.md) says what is measured and why; this file says how.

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

- `--model transit_bc` only reproduces Transit BC's reference score. It scores nothing of ours and saves nothing.
- `--model restarted` scores the three baselines, which every other run includes too.
- `--best <name>` adds the best model so far to the comparison.
- `--jobs` sets how many folds run at once (3 by default).

Data and MLflow are read from and written to the main checkout's `data/`, so runs from a worktree share them (`--data-dir` changes that).

`--split test` is refused without `--i-have-owner-approval`, and refused with it until the last test day has been archived. Loading any locked day another way, including through `--split dev` or a changed date, raises an error.

## Pipeline

1. **Load** trip updates and vehicle positions for route `97-KEL`, direction 0, for each window in `config.json`. Load windows one at a time to limit memory. Drop any journey whose service day is outside the window's `first_day` and `last_day`.
2. **Measure what happened:** arrivals and departures with `vehicle_stop_times`, `position_arrival_times` and `combine_arrival_times`, and exclusions as listed in the charter. Save an audit of every excluded visit and the reason.
   - **Stale final reports don't exclude a visit here**, unlike in the recurring study, if vehicles measured its arrival.
   - **A journey whose feed schedule is whole hours off its timetable is left out.** The feed published seven journeys this way on 2026-11-02, after the previous day's outage. Transit BC's estimates for them average 3.5 in ATSE, so leaving them out flatters Transit BC slightly.
3. **List the predictions to score:** each included visit at every whole minute from the bus's actual departure to its arrival, at most 60 min before it. Under 6 min, only visits with a vehicle-based arrival. Predictions before departure go in a separate table.
4. **Build the live view** at each minute (below).
5. **For each fold:** fit the recurring model, then the live model on errors from recurring forecasts that left out one week at a time, then each method's lean. All use only data that was final before the cutoff, which is the start of the day before the fold.
6. **Predict** with every method on the same rows, apply the lean, and keep both versions.
7. **Check** the charter's rules, then score. If a check fails, the run stops and prints no scores.

## Live view

Models never receive the raw feeds. The harness gives them what was published by each minute $t$, selected by `feed_timestamp`:

| Table | One row per | Contents |
|---|---|---|
| Bus (`live.buses`) | journey and $t$ | last stop it was seen to leave and when, the stop it is standing at and when it arrived, both delays, latest position, speed and position age |
| Recent traversals (`live.recent_traversals()`) | segment ahead, $t$ and earlier bus that service day | travel time, its recurring forecast, and its age at $t$ |
| Own traversals (`live.own_traversals()`) | segment the bus has finished, and $t$ | the same, for the bus itself |
| Transit BC (`live.transit_bc()`) | visit and $t$ | its latest estimate and the estimate's age |
| Schedule (`live.scheduled_arrival`, `live.scheduled_departure`) | journey and stop | scheduled times from the feed's first publication for the journey |

The recent-traversals table can be emptied or swapped for another day's, which the charter's earlier-bus comparison and wrong-day check need. Models must still give a forecast when it is empty.

`live.chain(traversal)` turns travel times into arrivals with the recurring study's chain and holding rule. Models can pass their own travel time for each segment. It applies three rules:

- **Restart:** it starts from the last departure or arrival the bus was seen to make. Before its departure shows, it gives the recurring forecast made before the trip.
- **Overdue bus:** if a bus should have reached its next stop by $t$ but hasn't, it is forecast to arrive now, and the stops after that move back with it.
- **Passed stops:** a stop the bus was already seen to reach is forecast as now.

Event times here come only from positions published by $t$. They can differ slightly from the true arrivals, which also use later positions.

An earlier bus's traversal appears only once the position that shows its arrival has been published. Feed quirks that affect live progress are in [gtfs-rt-data.md](../../docs/gtfs-rt-data.md#known-quirks), such as jumping stop sequences and stop-12 departures.

## Model interface

```python
class RealtimeModel(Protocol):
    learns: bool              # refit without each training week to learn its lean
    uses_earlier_buses: bool  # run the wrong-day check
    def fit(self, training: TrainingData) -> "RealtimeModel":
        """Learn from live views, out-of-sample recurring errors and true arrivals, all before the cutoff."""
    def predict(self, requests: pd.DataFrame, live: LiveView) -> np.ndarray:
        """Predicted arrival time for each (visit, t) request, in seconds after t."""
```

`training` holds one `TrainingWeek` per calendar week, each with its requests, live view and true arrivals. The recurring forecast in a week's live view was fitted without that week.

A model that produces a range also implements `predict_quantiles(requests, live, levels)`. Its point forecast is then its 25% quantile.

## The lean

The same function for every method, Transit BC included:

1. Take the method's predictions on training days. For a model that learns, these must be out-of-sample, as in step 5.
2. Group them by the minutes ahead **the forecast shows** at $t$, because the actual time isn't known yet: 0–3, 3–6, 6–10, 10–15, 15–20, 20–30, 30–40 and 40 or more.
3. In each group, find the shift that minimises ATSE. This is the 25% quantile of actual minus predicted arrival, weighted by one over the tolerance.
4. Apply it, interpolating linearly between the middles of the groups (50 min for the last) so that forecasts don't jump at the edges.
5. Move any result earlier than $t$ to $t$.

Holidays are left out of the days it learns from. A group with no training predictions takes its value from its neighbours.

## Scores

- **ATSE** as in [atse-metric.md](../../docs/atse-metric.md): tolerance $1.2\sqrt{h + 0.5}$ min, early buses counted 3 times, plain average.
- **Paired differences** against R0, P, R1 and the current best, leaned and not leaned, with a 95% interval from resampling service days (2,000 draws, seed 42).
- **The other measures** the charter lists, overall and by fold, time ahead, stop and period, and for weeks 1–6 and 7–9.
- **Very large errors:** the size of the error, early or late, is over `large_error_tolerances` times the tolerance at the actual time ahead. The 3× weight for early buses isn't used here.

## Errors by part

The charter's chain means an arrival error builds up stop by stop, so the harness splits it. For one bus and minute:

error at stop $k$ = error at stop $k-1$ + holding error at stop $k-1$ + travel error from $k-1$ to $k$

| Part | Measured on | Reported for |
|---|---|---|
| Departure | predictions made before the bus left its first stop | the first stop |
| Holding | scored predictions where the bus hasn't yet left the stop | each stop after the first, except the last |
| Travel | scored predictions | each stop reached |

- Each has a mean absolute error and a bias (positive when the bus took longer, or left later, than forecast), by stop and overall. They use forecasts without the lean, on rows where every method has the part. **They never decide anything.**
- **Actual times come from vehicle positions.** Rows where the departure wasn't measured are left out.
- **Transit BC** publishes departure estimates too, so its errors split the same way.
- **Once the bus is seen to leave a stop,** later forecasts start from that, so only travel is left. P never looks at the bus and keeps its forecast.
- **Parts can cancel.** A bus forecast to arrive early is also forecast to wait, so a holding error can undo an earlier one. A part can get worse while arrivals improve, so read the bias along with the size.
- **A model takes part** by having `predict_parts(requests, live)`, which returns `ForecastParts`. Models built on the chain return `live.chain_parts(...)`. A model that forecasts arrivals directly can leave it out, and is then missing from these tables only.
- **They don't add up in a few rows:** where a forecast was moved up to the present, and in 37 of Transit BC's 1,023,414 (RT-E003), where the feed said the bus had passed a stop it hadn't reached.
- **First stops:** some trips start partway along the route. The tables list their departures too; the figure shows only the usual first stop.
- The changed-future check covers the forecasts, not these parts.

## Checks

| Check | Passes when |
|---|---|
| Publication times | No row in the live view at $t$ was published after $t$ |
| Changed future | After altering every row published after $t$ and rebuilding everything from the raw rows, forecasts at 200 sampled times are the same to 0.01 s |
| Cutoffs | No training row became final after the fold's cutoff |
| Identical rows | At least 99% of rows have a forecast from every method. Only those are scored, and the rest are counted |
| Locked days | No loaded journey has a service day in a locked window |
| Wrong day | With earlier buses taken from another day of the same type, the model doesn't beat itself with no earlier buses by 1% or more. The other day is the next one of the same type in the fold. Skipped for models that don't use them |
| Transit BC reproduced (every development run) | ATSE as published on weeks 1–6 is within 0.005 of 0.663. It comes out at 0.661, because the 0.663 included the seven hour-off journeys above and had no trips that start after midnight |

## Run tracking

MLflow, in the existing local store and the experiment `hwy97_realtime_delays`, as in the [recurring study](../hwy97_recurring_delays/HARNESS.md#run-tracking-mlflow): git hash, dirty flag, split, model, hypothesis and log ID as tags; `config.json` as params; scores and check results as metrics. Artifacts are `predictions.parquet`, `metrics.json`, `audit.csv`, the fitted leans and the figures. Each run prints a row for [LOG.md](LOG.md).

**Figures:** ATSE by time ahead for every method, ATSE by day, bias by stop, errors by part and stop, and a few single trips showing each forecast minute by minute against the actual arrival.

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
- locked days are refused through every option;
- a model that reads the future fails the changed-future check, and nothing is scored;
- the forecast without live data equals the recurring study's own chain, and each stop is held by its own rule;
- a wrong travel time shows only on its own segment, and the parts add up from stop to stop.
