# Recurring study: results so far

How the recurring-pattern forecast for Route 97 compares with BC Transit's own
estimates, and how it was scored. The study's definitions and success criterion
are in its [charter](../experiments/hwy97_recurring_delays/RESEARCH.md), and
every run is in its [log](../experiments/hwy97_recurring_delays/LOG.md). For the
models behind the forecast, see [how the delay models fit together](delay-models.md).

## Results

On Route 97 (Highway 97, Kelowna), **a model trained on data ending 1–8
days before each trip (median 4 days) has a lower average error than BC
Transit's arrival estimates made an hour or more before arrival.** At 30
minutes the two are close on average, and BC Transit's live estimate is
better for buses running well behind schedule.

![Mean absolute error of arrival delay: BC Transit's estimate at each horizon vs the proposed model](images/mae_by_forecast_horizon.png)

| Forecast of each stop's arrival delay | Mean absolute error |
|---|---|
| BC Transit's earliest estimate (about 150 min before arrival) | 163 s |
| BC Transit, 60 min before arrival | 154 s |
| BC Transit, 30 min before arrival | 127 s |
| **Proposed model, trained on data ending 1–8 days before the trip** | **121 s** |
| BC Transit, 10 min before arrival | 81 s |

- **25% lower error than BC Transit's earliest estimate** (163 → 121 s;
  95% confidence interval for the difference −47 to −36 s). It's better in
  all 6 evaluation weeks and on 69% of individual stop visits.
- **Better than a strong calendar baseline** (median travel time by segment,
  weekday and hour) in all 6 weeks, so the gain comes from the learned
  patterns, not just from averaging history.
- **Close at 30 minutes, and behind on large delays:** at 30 minutes
  before arrival the averages are 127 s (BC Transit) and 121 s (proposed).
  The proposed model has lower error on the 78% of visits that are early or
  up to 5 minutes late. On the 14% more than 5 minutes late, BC Transit's
  30-minute estimate is better (252 vs 266 s at 5–10 minutes late, 386 vs
  635 s beyond 10), because it sees where the bus actually is. By 10 minutes
  before arrival, BC Transit's estimate (81 s) is better overall.

**What this shows:** the proposed model captures the recurring part of
delay well. On ordinary trips (the 78% of visits that are early or up to 5
minutes late) it is more accurate than BC Transit's estimate made 30
minutes before arrival, while using no information from the day of the
trip. What it can't see is delay specific to that day, such as a slow
bus, an incident or unusual traffic, which shows up in the late tail where
BC Transit's live estimate does better. With the recurring patterns in
place, the next step is to adjust that prior toward real-time traffic
conditions (see [how the models fit together](delay-models.md)).

These are development-period results: 29,292 stop visits in the direction
toward downtown Kelowna and UBC Okanagan, scored in six rolling weekly folds
from 2026-09-28 to 2026-11-08. A two-week test period (2026-11-11 to 2026-11-24) is locked and
will be scored once, for the final model only. The figures are drawn by
[readme_figures.py](../experiments/hwy97_recurring_delays/readme_figures.py) from the
run's saved predictions.

<details>
<summary>Forecast vs actual delay, visit by visit, at each horizon</summary>

![Predicted vs actual arrival delay: BC Transit at each horizon and the proposed model](images/predicted_vs_actual_by_horizon.png)

The black line is the median actual delay for each 1-minute bin of
predicted delay; a well-calibrated forecast follows the dotted y = x line.
BC Transit's estimate is 0 s (on time) for almost every visit two hours out,
and an hour out its non-zero estimates overshoot. The proposed model's
median line stays close to y = x where it makes predictions, but it rarely
predicts more than 10 minutes of delay, so it misses the largest delays
that BC Transit's 30- and 10-minute estimates catch.

</details>

## How it was evaluated

- **No look-ahead:** training uses only data published before each fold's
  cutoff, with a one-day gap before the evaluation week. The evaluation
  harness asserts this on every run.
- **Fair comparison:** every method is scored on exactly the same stop
  visits. Confidence intervals resample whole service days, because visits
  on the same day are correlated.
- **Controls:** a model trained on shuffled targets must do no better than
  a plain median, so the scores can't come from leakage or the chaining
  alone.
- **A record of everything:** each experiment states its hypothesis and
  predicted effect before it runs. Every run is logged with its commit and
  MLflow run, negative results included, in the
  [experiment log](../experiments/hwy97_recurring_delays/LOG.md).
- **Data checks found real defects:** a stale timezone database, outdated
  final reports that would have been scored as truth, untracked journeys
  reported as exactly on time, and overnight trips dropped by an ingestion
  parsing bug. Each was traced,
  fixed and documented in the
  [data reference](gtfs-rt-data.md).
- **Human-owned evaluation:** experiments are run by an AI coding agent in
  a [research loop](agent-research-loop.md). The evaluation harness,
  success criteria and locked test period are owner-controlled, and the
  agent can't change them.
