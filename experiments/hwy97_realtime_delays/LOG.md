# Experiment log: Hwy 97 real-time delays (live adjustment)

Append-only. One entry per scored run, including failed and negative results. Each entry must be reproducible from its git hash, and cites its **MLflow run ID** (local store `data/mlflow/`, experiment `hwy97_realtime_delays`; see [HARNESS.md](HARNESS.md)). MLflow holds the numbers, figures and predictions. This log holds the reasoning.

Entries are numbered `RT-E001`, `RT-E002` and so on. Scores are on **development weeks only** unless the entry is marked `LOCKED TEST` (owner-approved, once). ATSE is [the deciding measure](../../docs/atse-metric.md); lower is better. All forecasts are leaned as the [charter](RESEARCH.md#comparing-with-transit-bc-fairly) describes unless marked otherwise.

Exploration from before the charter is in [exploration/](exploration/) and in issues [#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66) to [#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70). It scored no forecast of ours, so it has no entries here.

## Summary table

| ID | Date | Git | Hypothesis (issue) | Change | ATSE (R0 leaned) | Δ vs R0 [95% CI] | Δ vs R1 [95% CI] | Δ vs current best | Verdict |
|---|---|---|---|---|---|---|---|---|---|

## Entries

### RT-E001: the three baselines

- Hypothesis: RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)). This run sets the scores every later model is compared with.
- Gain estimate: not applicable; these are the reference forecasts.
- Owner's guess: not asked.
- Prediction before running (Transit BC's own score was already known: 0.549 leaned, 0.649 as published, all nine weeks):
  - **R1 beats Transit BC by about 10%** leaned (5 to 18%). Both know where the bus is, and the recurring study's travel times are better than the schedule's.
  - **P is far worse than Transit BC**, by 50% or more. It doesn't know when the bus left, and that costs most in the last minutes, where the tolerance is smallest.
  - R1's advantage over Transit BC is largest from 20 min ahead and smallest under 6 min.
