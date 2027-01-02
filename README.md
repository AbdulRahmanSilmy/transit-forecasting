# Transit Forecasting

Bus delay forecasting for BC Transit in Kelowna, built end to end: a
Raspberry Pi that records BC Transit's live GTFS-Realtime feed, a cloud
archive of that history, and a forecasting model evaluated against BC
Transit's own published arrival estimates.

## Results so far

**Using only patterns that repeat from week to week, the model's average error is
121 s. BC Transit's earliest estimate, about 150 min before arrival, has 163 s.**

![Mean absolute error of arrival delay: BC Transit's estimate at each horizon vs the proposed model](docs/images/mae_by_forecast_horizon.png)

- **Better an hour or more ahead:** BC Transit's estimate has an average error of
  154 s at 60 min before arrival.
- **Close at 30 minutes:** 127 s for BC Transit. Its live estimate is better for
  buses running more than 5 min late.
- **Behind at 10 minutes:** 81 s for BC Transit, which can see where the bus is.
  Using live data is the next step.

These are development results on Route 97, from 2026-09-28 to 2026-11-08. The
final two-week test is locked and hasn't been run.
**[Full results and how they were scored](docs/recurring-study-results.md)**

## How the models fit together

Four models feed one chain, which works out the delay one stop at a time.

![Four models feed a chain that predicts the delay at each stop ahead](docs/images/model_map.svg)

Each study learns different parts of the diagram:

| Study | Learns | How | Status |
|---|---|---|---|
| **Recurring** ([charter](experiments/hwy97_recurring_delays/RESEARCH.md)) | Recurring travel time and holding time | From past trips: the usual travel time on each road segment by time of day and weekday, and which stops hold early buses | Built; final test to come |
| **Real-time** ([charter](experiments/hwy97_realtime_delays/RESEARCH.md)) | Real-time travel time | Will adjust the usual travel time using earlier buses that day, and start from the bus's live delay | Preparation done, no model yet |
| **Departure** ([#84](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/84), charter not written yet) | First-stop departure delay | Will predict how late a bus leaves before it has left, from signals such as its previous trip | Planned |

**[What each study tried and found](docs/delay-models.md)**

## Scope: one route first, general design

The forecasting covers Route 97 (Highway 97) toward downtown Kelowna and UBC
Okanagan. One route keeps the checks and error analysis small enough to do
carefully. The design is general: ingestion records every Kelowna route, route and
direction are settings, and the models learn from whichever route they're given.
Other routes come after real-time forecasts work well here, and haven't been
tried yet.

## Find your way around

| Directory | Contents |
|---|---|
| [data_ingestion/](data_ingestion/README.md) | Records the live feed on a Raspberry Pi and archives it to the cloud every night |
| [forecasting/](forecasting/README.md) | Python package: data loading, models and scoring |
| [experiments/](experiments) | Research studies, with their charters and logs |
| [notebooks/](notebooks/README.md) | Exploratory analysis |
| [docs/](docs/README.md) | All other documentation |

| If you want to… | Read |
|---|---|
| See how data gets from the feed to a forecast | [Architecture](docs/architecture.md) |
| Set up, run the tests or view experiment results | [Development guide](docs/development.md) |
| Know what a column means or why a number looks wrong | [Data reference](docs/gtfs-rt-data.md) |
| Load historical data | [Historical backtest data](docs/backtest-data.md) |
| Deploy to or fix the Pi | [Operations runbook](docs/operations.md) |
| See how an AI agent runs the studies, and what it can't change | [Research loop](docs/agent-research-loop.md) |

## Quick start

With conda, from the repository root:

```bash
conda create -n transit_env python=3.11
conda activate transit_env
pip install -r requirements.txt
cd forecasting && python -m pytest tests/unit -q
```

The [development guide](docs/development.md) covers the rest, including MLflow,
pre-commit hooks and contributing.
