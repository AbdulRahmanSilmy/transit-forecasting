# Development guide

Setting up the environment, running the tests and viewing experiment results.
To run the ingestion service, see its [README](../data_ingestion/README.md) and
the [operations runbook](operations.md).

## Python environment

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

## Tests

Each package has its own tests. Run them from the package directory, because
running from the repository root fails on imports:

```bash
cd forecasting      # or data_ingestion
conda run -n transit_env python -m pytest tests/unit -q
```

The MySQL integration tests run in Docker; see the
[data_ingestion README](../data_ingestion/README.md#tests).

## Pre-commit hooks

```bash
pre-commit install
```

The hooks run black, isort, ruff and basic whitespace and YAML checks.

## Issue worktrees in VS Code

Open `transit-forecasting.code-workspace` (*File* → *Open Workspace from File…*) instead of the
folder to see the worktree of every open issue as its own workspace folder. Create the file once
from the main checkout (it is ignored by Git):

```bash
python3 .vscode/sync_worktrees.py
```

The **Sync issue worktrees** task in [.vscode/tasks.json](../.vscode/tasks.json) then checks every
30 seconds while the window is open. It adds worktrees named `.claude/worktrees/issue-<number>...`
and drops them once the issue is closed. It never deletes a worktree: do that with
`git worktree remove`. It needs the GitHub CLI (`gh`), logged in.

## Contributing

- Commit messages start with a type prefix (`Add:`, `Fix:`, `Refactor:`,
  `Test:`, `Docs:`, `Chore:`, `Revert:`); see [AGENTS.md](../AGENTS.md).
- Work items are GitHub issues. Use the issue templates: experiment, decision,
  or ops and bug.
- Research study rules (frozen harness, locked test period, logging every
  run) are in [AGENTS.md](../AGENTS.md#research-loop).

## Viewing experiment results (MLflow)

Research harness runs (for example
[experiments/hwy97_recurring_delays/evaluate.py](../experiments/hwy97_recurring_delays/evaluate.py)) log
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

In VS Code, the **MLflow UI** task in [.vscode/tasks.json](../.vscode/tasks.json)
runs this automatically when the folder opens. Allow it once via
*Tasks: Manage Automatic Tasks* → *Allow Automatic Tasks*. It assumes the
`transit_env` environment lives at `~/miniconda3/envs/transit_env` and skips
starting if port 5000 is already taken. Run it manually with
*Tasks: Run Task* → *MLflow UI*, and stop it by closing its terminal.

The store only exists after at least one harness run. Each study's `LOG.md`
cites the MLflow run ID for every logged result, and its `HARNESS.md` lists
what each run records.
