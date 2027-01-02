# Transit Forecasting

Bus delay forecasting for BC Transit in Kelowna, built end to end: a
Raspberry Pi that records BC Transit's live GTFS-Realtime feed, a cloud
archive of that history, and a forecasting model evaluated against BC
Transit's own published arrival estimates.

## Scope: one route first, general design

The forecasting work currently covers **one route in one direction**: Route
97 (Highway 97), toward downtown Kelowna and UBC Okanagan. This is a
deliberate narrowing of the problem. A single route keeps the data checks,
error analysis and evaluation small enough to do carefully, to find out
what actually predicts delay before scaling up.

The solution is built to generalize:

- **Ingestion** records every route and direction in Kelowna, not just
  Route 97.
- **Route and direction are settings**, not code: the study reads
  `route_id` and `direction_id` from its
  [config](experiments/hwy97_recurring_delays/config.json), and the `forecasting`
  functions take them as parameters.
- **The models learn from the data of whatever route they're given:**
  travel time for each stop-to-stop segment, and which stops hold buses to
  the schedule. Nothing in them is specific to Highway 97.

It has not yet been run on other routes. The plan is to first forecast
**real-time** delays well on Route 97. The recurring-pattern forecast below
will form the prior, which is then adjusted toward real-time traffic
congestion conditions as the bus travels. Once that works well, the approach
extends to the other routes.

## Results

On Route 97 (Highway 97, Kelowna), **a model trained on data ending 1–8
days before each trip (median 4 days) has a lower average error than BC
Transit's arrival estimates made an hour or more before arrival.** At 30
minutes the two are close on average, and BC Transit's live estimate is
better for buses running well behind schedule.

![Mean absolute error of arrival delay: BC Transit's estimate at each horizon vs the proposed model](docs/images/mae_by_forecast_horizon.png)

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
conditions (see [Scope](#scope-one-route-first-general-design)).

These are development-period results: 29,292 stop visits in the direction
toward downtown Kelowna and UBC Okanagan, scored in six rolling weekly folds
from 2026-09-28 to 2026-11-08. A two-week test period (2026-11-11 to 2026-11-24) is locked and
will be scored once, for the final model only. The figures are drawn by
[readme_figures.py](experiments/hwy97_recurring_delays/readme_figures.py) from the
run's saved predictions.

<details>
<summary>Forecast vs actual delay, visit by visit, at each horizon</summary>

![Predicted vs actual arrival delay: BC Transit at each horizon and the proposed model](docs/images/predicted_vs_actual_by_horizon.png)

The black line is the median actual delay for each 1-minute bin of
predicted delay; a well-calibrated forecast follows the dotted y = x line.
BC Transit's estimate is 0 s (on time) for almost every visit two hours out,
and an hour out its non-zero estimates overshoot. The proposed model's
median line stays close to y = x where it makes predictions, but it rarely
predicts more than 10 minutes of delay, so it misses the largest delays
that BC Transit's 30- and 10-minute estimates catch.

</details>

### How the model works

Delay builds up stop by stop. A bus's delay at stop $k$ is its delay at the
previous stop, plus how much longer than scheduled the bus took to get
there:

$$d_k = d_{k-1} + T_k + W_k - S_k$$

where $T_k$ is the travel time from the previous stop, $W_k$ the time spent
waiting at the previous stop, and $S_k$ the scheduled time for both. The
model learns the two parts that recur from day to day and chains them along
the route:

1. **Travel time per road segment, by time of day and day of week:** a
   robust harmonic regression for each segment, plus a shrunk correction for
   sharp hourly peaks such as the afternoon rush.
2. **Holding at timepoints:** buses that run early wait for the schedule
   at some stops. The model learns from the data which stops hold (4 of
   the route's 12 intermediate stops) and how late buses recover there, without being told the timetable's
   timepoints. Adding this cut error by 10 s.

### How it was evaluated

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
  [experiment log](experiments/hwy97_recurring_delays/LOG.md).
- **Data checks found real defects:** a stale timezone database, outdated
  final reports that would have been scored as truth, untracked journeys
  reported as exactly on time, and overnight trips dropped by an ingestion
  parsing bug. Each was traced,
  fixed and documented in the
  [data reference](docs/gtfs-rt-data.md).
- **Human-owned evaluation:** experiments are run by an AI coding agent in
  a [research loop](docs/agent-research-loop.md). The evaluation harness,
  success criteria and locked test period are owner-controlled, and the
  agent can't change them.

### What's built

| Piece | What it does |
|---|---|
| [Ingestion service](data_ingestion/README.md) | Polls the feed every 5 s on a Raspberry Pi, stores it in MySQL and exports each day to Parquet on Cloudflare R2 (58 tests, including Docker integration tests) |
| [`forecasting` package](forecasting/README.md) | Data loading, traversal and dwell models, and the evaluation harness (656 unit tests) |
| [Study](experiments/hwy97_recurring_delays/RESEARCH.md) | Research charter, frozen definitions, experiment log and the evaluation CLI, tracked in MLflow |

The full study, including its definitions and success criterion, is in
[experiments/hwy97_recurring_delays/RESEARCH.md](experiments/hwy97_recurring_delays/RESEARCH.md).

## Architecture

```mermaid
flowchart LR
    feed["BC Transit<br/>GTFS-Realtime"] --> ing["Ingestion<br/>(Pi)"] --> mysql[("MySQL<br/>recent days")]
    mysql --> r2[("R2 Parquet<br/>full history")]
    r2 --> fc["forecasting<br/>package"]
    fc --> nb["notebooks"]
    fc --> exp["experiments"] --> mlflow[("MLflow")]
```

See [docs/architecture.md](docs/architecture.md) for the full picture.

## Repository layout

| Directory | Contents |
|-----------|----------|
| [data_ingestion/](data_ingestion) | GTFS-Realtime ingestion service, MySQL storage and the nightly R2 archive ([README](data_ingestion/README.md)) |
| [forecasting/](forecasting) | `forecasting` package: data loading, congestion and delay analyses, models and the study harness ([README](forecasting/README.md)) |
| [notebooks/](notebooks) | Analysis notebooks ([notebook guide](notebooks/README.md)) |
| [experiments/](experiments) | Research studies: charter, log and evaluation harness |
| [docs/](docs) | Architecture, data reference, operations and analysis docs ([index](docs/README.md)) |
| `data/` | Local snapshots, generated outputs and the MLflow store (ignored by Git) |

## Documentation

| If you want to… | Read |
|---|---|
| Understand how the pieces fit | [Architecture](docs/architecture.md) |
| Know what a column means or why a number looks wrong | [GTFS-Realtime data reference](docs/gtfs-rt-data.md) |
| Load historical data into a notebook | [Historical backtest data](docs/backtest-data.md) |
| Deploy to or fix the Pi | [Operations runbook](docs/operations.md) |
| Pick a notebook to read | [Notebook guide](notebooks/README.md) |
| See how research studies are run | [Agent research loop](docs/agent-research-loop.md) |
| Browse every doc | [Docs index](docs/README.md) |

## Development setup

### Python environment

Use your preferred environment manager. With conda:

```bash
conda create -n transit_env python=3.11
conda activate transit_env
pip install -r requirements.txt                   # both packages (editable), Jupyter, pre-commit
pip install -e "./forecasting[tracking]"          # MLflow, for study runs
```

Run both commands from the repository root.

Keep the environment's `tzdata` current. British Columbia has been on UTC−7
all year since 2026-03-08, and an older timezone database converts local times
wrongly from 2026-11-01 onwards
([issue #13](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/13)).

### Tests

Each package has its own tests. Run them from the package directory, because
running from the repository root fails on imports:

```bash
cd forecasting      # or data_ingestion
conda run -n transit_env python -m pytest tests/unit -q
```

The MySQL integration tests run in Docker; see the
[data_ingestion README](data_ingestion/README.md#tests).

### Pre-commit hooks

```bash
pre-commit install
```

The hooks run black, isort, ruff and basic whitespace and YAML checks.

### Issue worktrees in VS Code

Open `transit-forecasting.code-workspace` (*File* → *Open Workspace from File…*) instead of the
folder to see the worktree of every open issue as its own workspace folder. Create the file once
from the main checkout (it is ignored by Git):

```bash
python3 .vscode/sync_worktrees.py
```

The **Sync issue worktrees** task in [.vscode/tasks.json](.vscode/tasks.json) then checks every
30 seconds while the window is open. It adds worktrees named `.claude/worktrees/issue-<number>...`
and drops them once the issue is closed. It never deletes a worktree: do that with
`git worktree remove`. It needs the GitHub CLI (`gh`), logged in.

### Contributing

- Commit messages start with a type prefix (`Add:`, `Fix:`, `Refactor:`,
  `Test:`, `Docs:`, `Chore:`, `Revert:`); see [AGENTS.md](AGENTS.md).
- Work items are GitHub issues. Use the issue templates: experiment, decision,
  or ops and bug.
- Research study rules (frozen harness, locked test period, logging every
  run) are in [AGENTS.md](AGENTS.md#research-loop).

## Viewing experiment results (MLflow)

Research harness runs (for example
[experiments/hwy97_recurring_delays/evaluate.py](experiments/hwy97_recurring_delays/evaluate.py)) log
metrics, parameters and figures to a local MLflow store in `data/mlflow/`
(SQLite `mlflow.db` plus `artifacts/`, ignored by Git). Start the MLflow UI
from the repository root:

```bash
conda run --no-capture-output -n transit_env mlflow ui \
  --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

Then open http://127.0.0.1:5000 and pick the study's experiment (such as
`hwy97_recurring_delays`). Add `--port <port>` if 5000 is already in use. Stop the server
with `Ctrl+C`.

In VS Code, the **MLflow UI** task in [.vscode/tasks.json](.vscode/tasks.json)
runs this automatically when the folder opens. Allow it once via
*Tasks: Manage Automatic Tasks* → *Allow Automatic Tasks*. It assumes the
`transit_env` environment lives at `~/miniconda3/envs/transit_env` and skips
starting if port 5000 is already taken. Run it manually with
*Tasks: Run Task* → *MLflow UI*, and stop it by closing its terminal.

The store only exists after at least one harness run. Each study's `LOG.md`
cites the MLflow run ID for every logged result, and its `HARNESS.md` lists
what each run records.

## Data ingestion

The ingestion service, its configuration, the R2 archive and MySQL retention
are documented in the [data_ingestion README](data_ingestion/README.md).
Running it on the Pi is covered in the
[operations runbook](docs/operations.md).
