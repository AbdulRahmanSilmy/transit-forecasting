# Experiment log: Hwy 97 real-time delays (live adjustment)

Append-only. One entry per scored run, including failed and negative results. Each entry must be reproducible from its git hash, and cites its **MLflow run ID** (local store `data/mlflow/`, experiment `hwy97_realtime_delays`; see [HARNESS.md](HARNESS.md)). MLflow holds the numbers, figures and predictions. This log holds the reasoning.

Entries are numbered `RT-E001`, `RT-E002` and so on. Scores are on **development weeks only** unless the entry is marked `LOCKED TEST` (owner-approved, once). ATSE is [the deciding measure](../../docs/atse-metric.md); lower is better. All forecasts are leaned as the [charter](RESEARCH.md#comparing-with-transit-bc-fairly) describes unless marked otherwise.

Exploration from before the charter is in [exploration/](exploration/) and in issues [#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66) to [#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70). It scored no forecast of ours, so it has no entries here.

## Summary table

| ID | Date | Git | Hypothesis (issue) | Change | ATSE (R0 leaned) | Δ vs R0 [95% CI] | Δ vs R1 [95% CI] | Δ vs current best | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| RT-E001 | 2027-01-01 | a2f9dcb | RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)) | Baselines, wrong holding rule | invalid (0.549) | invalid | — | — | **Invalid:** bug in the harness |
| RT-E002 | 2027-01-01 | 2cc8e37 | RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)) | Baselines, rule fixed: R1 | 0.489 (0.549) | −11.0% [−13.8, −8.1] | — | — | Same scores as RT-E003 |
| RT-E003 | 2027-01-01 | f9dba75 | RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)) | Baselines with errors split by stop: R1 | 0.489 (0.549) | −11.0% [−13.8, −8.1] | — | — | **Baseline to beat**, once the owner approves the harness |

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
- Git: [f9dba75](https://github.com/AbdulRahmanSilmy/transit-forecasting/commit/f9dba75) (clean)   MLflow run: [aeb9bb3f360e489793b05b32d17fd072](http://127.0.0.1:5000/#/experiments/2/runs/aeb9bb3f360e489793b05b32d17fd072)
- Results (1,160,235 predictions on 59 days; every score equals RT-E002's):

  | | R0 (Transit BC) | P (no live data) | R1 (restarted) | R1 vs R0 |
  |---|---|---|---|---|
  | **ATSE, leaned (decides)** | 0.549 | 0.710 | **0.489** | **−11.0% [−13.8, −8.1]** |
  | ATSE, not leaned | 0.649 | 0.773 | 0.603 | −7.1% [−10.7, −3.2] |
  | Mean absolute error, not leaned | 112 s | 139 s | 99 s | |
  | Very large errors, leaned | 1.45% | 5.54% | 1.39% | |
  | Weeks 1–6, leaned | 0.562 | 0.725 | 0.491 | −12.5% ± 3.3 |
  | Weeks 7–9, leaned | 0.525 | 0.681 | 0.484 | −7.8% ± 4.8 |
  | Under 3 min ahead, leaned | 0.445 | 1.104 | 0.494 | +11.0% ± 2.8 |
  | After a big slowdown, leaned | 1.307 | 1.390 | 1.044 | |
  | Holidays (2 days, never decide), leaned | 0.501 | 1.671 | 0.832 | |

  The ± figures are 95% intervals from separate code.

  ![ATSE by time ahead](figures/RT-E003/atse_by_minutes_ahead.png)

- **Where the error comes from** (not leaned; average size, with bias in brackets, positive when later than forecast):

  | | R0 | P | R1 |
  |---|---|---|---|
  | First departure, before the bus leaves | 80 s (+78) | 85 s (+84) | 85 s (+84) |
  | Holding, per stop | 20.5 s (+6) | 19.6 s (+5) | 18.6 s (+5) |
  | Travel, per segment | 40.8 s (−3) | 33.2 s (+3) | 32.7 s (+2) |

  - **Most of R1's gain is in travel time:** 20% smaller errors per segment, and smaller at every stop except the second.
  - **Stop 6 (`102853`) is the hardest:** R1 is off by 71 s on the travel to it and 51 s on the wait there.
  - **The second stop (`140071`):** our travel time is 37 s too slow. Most of that is probably because it is learned from the feed's first departure, about 27 s earlier than the real one. Ticket RT8 ([#97](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/97)).

  ![Errors by part and stop](figures/RT-E003/error_parts_by_stop.png)

- Sanity checks: all of the harness's passed. Transit BC reproduced at 0.661 (reference 0.663 ± 0.005). The reference had seven journeys with schedules an hour off, now left out, and lacked trips starting after midnight. All 738,812 predictions in both score the same.
- Separate code ([recompute.py](exploration/issue-88/recompute.py)): the same scores and changes; P equals E018 on all 29,770 shared visits; R0 and R1 rebuilt one at a time are the same on 600 of 600 and 517 of 517 (the other 83 need a segment or a holding rule that E018's saved files or the check's own fit lack). The parts add up from stop to stop, except in 37 of R0's 1,023,414 rows, where the feed said the bus had passed a stop it hadn't reached.
- Predictions vs result:
  - Held: R1 is 8 to 14% better; P is at least 20% worse than R0; R1 is worse under 3 min; scores equal RT-E002's; travel to stop 6 is the largest travel error; R1's travel errors are smaller at most stops; the holding bias at stop 12 is negative (R1 −14 s, R0 −7 s).
  - Wrong, from RT-E001: P was expected to be at least 50% worse than R0. It is 29% worse.
- **Strongest reasons to doubt it:**
  - **Sundays and holidays.** R1 beats Transit BC on 50 of 59 days, but on only 2 of 7 Sundays, and it loses badly on both holidays. Weekends together are −4.1% ± 6.7.
  - **December is weaker** than weeks 1–6, and the locked test follows December.
  - **The lean helps R1 more than R0.** Without it the gain is 7%.
- Verdict: **baseline set.** R1 is what later models must beat. It says nothing yet about earlier buses.
- Next: RT1 once the owner has approved the harness.
