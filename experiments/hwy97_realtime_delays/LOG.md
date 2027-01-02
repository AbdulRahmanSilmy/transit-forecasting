# Experiment log: Hwy 97 real-time delays (live adjustment)

Append-only. One entry per scored run, including failed and negative results. Each entry must be reproducible from its git hash, and cites its **MLflow run ID** (local store `data/mlflow/`, experiment `hwy97_realtime_delays`; see [HARNESS.md](HARNESS.md)). MLflow holds the numbers, figures and predictions. This log holds the reasoning.

Entries are numbered `RT-E001`, `RT-E002` and so on. Scores are on **development weeks only** unless the entry is marked `LOCKED TEST` (owner-approved, once). ATSE is [the deciding measure](../../docs/atse-metric.md); lower is better. All forecasts are leaned as the [charter](RESEARCH.md#comparing-with-transit-bc-fairly) describes unless marked otherwise.

Exploration from before the charter is in [exploration/](exploration/) and in issues [#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66) to [#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70). It scored no forecast of ours, so it has no entries here.

## Summary table

| ID | Date | Git | Hypothesis (issue) | Change | ATSE (R0 leaned) | Δ vs R0 [95% CI] | Δ vs R1 [95% CI] | Δ vs current best | Verdict |
|---|---|---|---|---|---|---|---|---|---|

## Entries

### RT-E001: the three baselines (INVALID: wrong holding rule)

- Hypothesis: RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)). This run sets the scores every later model is compared with.
- Gain estimate: not applicable; these are the reference forecasts.
- Owner's guess: not asked.
- Prediction before running (Transit BC's own score was already known: 0.549 leaned, 0.649 as published, all nine weeks):
  - **R1 beats Transit BC by about 10%** leaned (5 to 18%). Both know where the bus is, and the recurring study's travel times are better than the schedule's.
  - **P is far worse than Transit BC**, by 50% or more. It doesn't know when the bus left, and that costs most in the last minutes, where the tolerance is smallest.
  - R1's advantage over Transit BC is largest from 20 min ahead and smallest under 6 min.
- Git: [a2f9dcb](https://github.com/AbdulRahmanSilmy/transit-forecasting/commit/a2f9dcb) (clean)   MLflow run: [83cc8b478eb5449e9f455968ca88f98b](http://127.0.0.1:5000/#/experiments/2/runs/83cc8b478eb5449e9f455968ca88f98b)
- Results: R0 0.549, P 0.730, R1 0.511 (R1 vs R0 −6.9% [−9.6, −4.0]). **Only R0 is valid.**
- **What went wrong:** the harness applied each stop's holding rule at the next stop, so P and R1 were wrong from stop 3 on. All the harness's own checks passed. Separate code caught it: P differed from the recurring study's saved E018 forecasts by 22 s on a typical visit and up to 287 s, and only 78 of 517 hand-built R1 values matched. The unit test missed it because its synthetic route has too few trips for stops to get rules of their own.
- Verdict: **invalid, don't cite.** Fixed, with a unit test that fails on the old code. Scored again as RT-E002.

### RT-E002: the three baselines, holding rule fixed

- Hypothesis: RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)).
- Gain estimate: not applicable; these are the reference forecasts.
- Owner's guess: not asked.
- Checked before scoring: on folds 1 and 6, P equals E018 on all 9,816 shared visits, and R1 equals the hand-built value on all 356 predictions that could be rebuilt.
- Prediction before running (made after seeing RT-E001):
  - R0 doesn't change (0.549 leaned, 0.649 as published).
  - **R1 improves to 8 to 14% better than R0** leaned. The bug made buses arrive too early after the stops where they wait.
  - P improves a little but stays at least 20% worse than R0.
  - R1 is still worse than R0 under 3 min ahead, where holding matters little.
- Git: [2cc8e37](https://github.com/AbdulRahmanSilmy/transit-forecasting/commit/2cc8e37) (clean)   MLflow run: [15d9d5c06be043ed998d4830b05b1c7d](http://127.0.0.1:5000/#/experiments/2/runs/15d9d5c06be043ed998d4830b05b1c7d)
- Results (1,160,235 predictions, 59 days, leaned): R0 0.549, P 0.710, **R1 0.489**. R1 vs R0 **−11.0% [−13.8, −8.1]**; P vs R0 +29.4% [+24.5, +34.7]. As published or as forecast, without the lean: R0 0.649, P 0.773, R1 0.603; R1 vs R0 −7.1% [−10.7, −3.2].
- Full results and interpretation are under RT-E003, which scores the same forecasts again with their errors split by stop.

### RT-E003: the baselines again, with errors split into departure, holding and travel

- Hypothesis: RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)). The owner asked for this split on 2027-01-01, to help diagnose models. It never decides.
- Gain estimate: not applicable.
- Owner's guess: not asked.
- Prediction before running:
  - Every score equals RT-E002's.
  - Travel to stop 6 (`140049`) is the largest travel error for every method, because it is the longest segment.
  - R1's travel errors are smaller than Transit BC's at most stops.
  - At stop 12 every method expects early buses to wait longer than they do, so the holding bias there is negative (#69).
- Correction to the prediction: stop 6 is `102853`, not `140049`. The stop number is what was meant.
- **First attempt not saved:** at [8c73f97](https://github.com/AbdulRahmanSilmy/transit-forecasting/commit/8c73f97) every check passed and the scores printed, but drawing the new figure failed because some trips start partway along the route. Only the figure changed before the rerun.
