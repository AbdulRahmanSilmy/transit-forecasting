"""Run the Hwy 97 real-time study's harness for one model.

Protected file once the owner approves it: see HARNESS.md in this folder.

Examples
--------
Reproduce Transit BC's reference score; nothing of ours is scored::

    conda run -n transit_env python experiments/hwy97_realtime_delays/evaluate.py \
        --model transit_bc

Score the baselines, or a registered model against them::

    ... evaluate.py --model restarted --hypothesis RT0 --log-id RT-E001
    ... evaluate.py --model <name> --best <name> --hypothesis RT2 --log-id RT-E003
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import pandas as pd

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "forecasting"))

from forecasting import get_backtest_dataset  # noqa: E402
from forecasting.experiment_tracking import flatten_params, tracking_uri  # noqa: E402
from forecasting.realtime_forecast_display import make_run_figures  # noqa: E402
from forecasting.realtime_forecast_eval import (  # noqa: E402
    RECURRING,
    RESTARTED,
    TRANSIT_BC,
    RawWindow,
    RealtimeConfig,
    StudyRun,
    check_test_access,
    run_folds,
)
from forecasting.realtime_models import make_realtime_model  # noqa: E402

BASELINES = {RECURRING: "recurring", RESTARTED: "restarted"}
# Transit BC's published ATSE on weeks 1-6, from issue #70.
REFERENCE_ATSE, REFERENCE_MARGIN = 0.663, 0.005


def _git(*args: str) -> str:
    """Return stripped git output from the repository root."""
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def default_data_dir() -> Path:
    """Return the main checkout's ``data/``, which every worktree shares."""
    common = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    return common.parent / "data"


def load_windows(
    config: RealtimeConfig, split: str, data_dir: Path
) -> tuple[list[RawWindow], dict[str, str]]:
    """Load each window of the split and return its rows and file checksums."""
    windows, _ = config.split(split)
    raw, checksums = [], {}
    for window in windows:
        dataset = get_backtest_dataset(
            data_dir,
            source="r2",
            dataset_id=window.dataset_id,
            env_file=REPO_ROOT / ".env",
            archive_start=window.archive_start,
            archive_end=window.archive_end,
            route_id=config.route_id,
            direction_id=config.direction_id,
        )
        metadata = json.loads((dataset.directory / "metadata.json").read_text())
        for table in ("trip_updates.pkl", "vehicle_updates.pkl"):
            checksums[f"{window.dataset_id}/{table}"] = metadata["files"][table]
        stops = pd.read_csv(
            dataset.static_data_dir / "stops.txt", dtype={"stop_id": str}
        )
        raw.append(
            RawWindow(window, dataset.trip_updates, dataset.vehicle_updates, stops)
        )
    return raw, checksums


def reference_check(run: StudyRun) -> tuple[bool, float]:
    """Return whether Transit BC's published score is reproduced, and the score."""
    table = run.metrics["by_group"]
    row = table.loc[
        table["kind"].eq("weeks")
        & table["group"].eq("weeks 1-6")
        & table["version"].eq("raw")
        & table["method"].eq(TRANSIT_BC)
    ]
    score = float(row["atse"].iloc[0])
    return abs(score - REFERENCE_ATSE) <= REFERENCE_MARGIN, score


def scalar_metrics(run: StudyRun) -> dict[str, float]:
    """Flatten a run's scores to MLflow metrics."""
    flat = {
        name: float(run.metrics[name])
        for name in ("rows", "days", "holiday_rows", "incomplete_rows")
    }
    for record in run.metrics["summary"].to_dict("records"):
        version, method = record.pop("version"), record.pop("method")
        flat |= {f"{k}/{version}/{method}": v for k, v in record.items()}
    for record in run.metrics["paired"].to_dict("records"):
        key = f"{record['version']}/{record['method']}_vs_{record['reference']}"
        for name in ("delta", "low", "high", "change"):
            flat[f"paired_{name}/{key}"] = record[name]
    for table in ("by_ahead", "by_fold", "by_group", "by_stop"):
        for record in run.metrics[table].to_dict("records"):
            key = f"{record['group']}/{record['version']}/{record['method']}"
            flat[f"{table}_atse/{key}"] = record["atse"]
            flat[f"{table}_mae_s/{key}"] = record["mae_s"]
    for record in run.metrics["parts"].to_dict("records"):
        key = f"{record['part']}/{record['stop_id']}/{record['method']}"
        flat[f"parts_mae_s/{key}"] = record["mae_s"]
        flat[f"parts_bias_s/{key}"] = record["bias_s"]
    return {k.replace("'", ""): float(v) for k, v in flat.items() if pd.notna(v)}


def save_run(
    run: StudyRun, folder: Path, provenance: dict, figures: dict, static: bool
) -> None:
    """Write predictions, tables, checks and figures to a folder."""
    folder.mkdir(parents=True)
    run.after.to_parquet(folder / "predictions.parquet", index=False)
    run.before.to_parquet(folder / "predictions_before_departure.parquet", index=False)
    run.audit.to_csv(folder / "audit.csv", index=False)
    run.leans.to_csv(folder / "leans.csv", index=False)
    run.checks.to_csv(folder / "checks.csv", index=False)
    (folder / "config.json").write_text(json.dumps(provenance, indent=2, default=str))
    metrics = {
        name: value.to_dict("records") if isinstance(value, pd.DataFrame) else value
        for name, value in run.metrics.items()
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (folder / "figures").mkdir()
    for name, figure in figures.items():
        figure.write_html(folder / "figures" / f"{name}.html", include_plotlyjs="cdn")
        if static:
            figure.write_image(folder / "figures" / f"{name}.png", scale=2)


def log_to_mlflow(
    run: StudyRun, folder: Path, mlflow_dir: Path, name: str, params: dict, tags: dict
) -> str:
    """Log one finished run to the study's local MLflow experiment."""
    import mlflow

    mlflow_dir.mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(mlflow_dir))
    study = params["config"]["study"]
    found = client.get_experiment_by_name(study)
    if found is None:
        root = (mlflow_dir / "artifacts" / study).resolve().as_uri()
        experiment = client.create_experiment(study, artifact_location=root)
    else:
        experiment = found.experiment_id
    run_id = client.create_run(experiment, run_name=name, tags=tags).info.run_id
    try:
        for key, value in flatten_params(params).items():
            client.log_param(run_id, key, value)
        stamp = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
        values = [
            mlflow.entities.Metric(key, value, stamp, 0)
            for key, value in scalar_metrics(run).items()
        ]
        values += [
            mlflow.entities.Metric(
                f"check/{row.check}".replace(" ", "_"), float(row.passed), stamp, 0
            )
            for row in run.checks.itertuples()
        ]
        for start in range(0, len(values), 900):
            client.log_batch(run_id, metrics=values[start : start + 900])
        client.log_artifacts(run_id, str(folder))
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def report(run: StudyRun) -> None:
    """Print the scores a LOG entry needs."""
    metrics = run.metrics
    print(
        f"\nScored {metrics['rows']:,} predictions on {metrics['days']} days; "
        f"{metrics['holiday_rows']:,} on holidays scored separately; "
        f"{metrics['incomplete_rows']:,} without every forecast"
    )
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\nScores\n", metrics["summary"].round(3).to_string(index=False))
        paired = metrics["paired"].copy()
        if len(paired):  # empty when Transit BC is scored alone
            for column in ("change", "change_low", "change_high"):
                paired[column] = (100 * paired[column]).round(2)
            print("\nPaired (change in %)\n", paired.round(4).to_string(index=False))
        for name in ("by_ahead", "by_fold", "by_group"):
            table = metrics[name]
            index = ["kind", "group"] if "kind" in table else ["group"]
            wide = table.pivot_table(
                index=index, columns=["version", "method"], values="atse", sort=False
            )
            print(f"\nATSE {name}\n", wide.round(3).to_string())
        if len(metrics["parts"]):
            wide = metrics["parts"].pivot_table(
                index=["part", "stop_id", "rows"],
                columns="method",
                values=["mae_s", "bias_s"],
            )
            print("\nErrors by part and stop, not leaned\n", wide.round(1).to_string())
        for name in ("holidays", "before_departure", "controls", "ranges"):
            if len(metrics[name]):
                print(f"\n{name}\n", metrics[name].round(3).to_string(index=False))


def log_row(run: StudyRun, args: argparse.Namespace, git_hash: str, run_id: str) -> str:
    """Return the run's summary row for LOG.md; the verdict is left open."""
    summary = run.metrics["summary"]
    lean = summary.loc[summary["version"].eq("lean")].set_index("method")["atse"]
    paired = run.metrics["paired"]
    own = RESTARTED if args.model in BASELINES.values() else args.model

    def against(reference: str) -> str:
        row = paired.loc[
            paired["version"].eq("lean")
            & paired["method"].eq(own)
            & paired["reference"].eq(reference)
        ]
        if row.empty:
            return "—"
        row = row.iloc[0]
        return (
            f"{100 * row['change']:+.1f}% [{100 * row['change_low']:+.1f}, "
            f"{100 * row['change_high']:+.1f}]"
        )

    today = datetime.now(timezone.utc).astimezone().date()
    best = against(args.best) if args.best else "—"
    return (
        f"| {args.log_id or 'RT-E???'} | {today} | {git_hash} | {args.hypothesis} "
        f"| {args.model} ({run_id}) | {lean[own]:.3f} ({lean[TRANSIT_BC]:.3f}) "
        f"| {against(TRANSIT_BC)} | {against(RESTARTED)} | {best} | ? |"
    )


def main(argv: list[str] | None = None) -> int:
    """Run the harness and return 0, or 1 if a check failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        required=True,
        help="'transit_bc' (only reproduce its reference score), 'recurring' or "
        "'restarted' (the baselines), or a registered model.",
    )
    parser.add_argument("--best", help="The best model so far, if it isn't R1.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--i-have-owner-approval", action="store_true")
    parser.add_argument("--hypothesis", default="", help="Backlog ID, e.g. RT1.")
    parser.add_argument("--log-id", default="", help="LOG.md entry, e.g. RT-E002.")
    parser.add_argument("--data-dir", type=Path, help="Default: the main checkout's.")
    parser.add_argument("--jobs", type=int, default=3, help="Folds to run at once.")
    parser.add_argument("--no-write", action="store_true", help="Don't log to MLflow.")
    args = parser.parse_args(argv)

    config = RealtimeConfig.from_json(STUDY_DIR / "config.json")
    if args.split == "test":
        check_test_access(config, approved=args.i_have_owner_approval)
    models = {}
    if args.model != "transit_bc":
        wanted = [*BASELINES.values(), args.best, args.model]
        names = {model: name for name, model in BASELINES.items()}
        models = {
            names.get(model, model): partial(make_realtime_model, model)
            for model in dict.fromkeys(wanted)
            if model
        }
        for make in models.values():
            make()  # an unknown name should fail before the data loads
    git_hash = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain"))
    data_dir = args.data_dir or default_data_dir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        raw, checksums = load_windows(config, args.split, data_dir)
        run = run_folds(
            config,
            raw,
            models,
            split=args.split,
            approved=args.i_have_owner_approval,
            jobs=args.jobs,
        )
    stops = raw[-1].trip_updates.groupby("stop_id")["stop_sequence"].median()
    print(f"{args.model} on {args.split}, git {git_hash}{' (DIRTY)' if dirty else ''}")
    print("\nChecks\n", run.checks.to_string(index=False))
    if not run.checks["passed"].all():
        print("\nA check failed, so nothing was scored.")
        return 1
    passed, score = reference_check(run) if args.split == "dev" else (True, None)
    if score is not None:
        print(
            f"\nTransit BC as published, weeks 1-6: {score:.4f} "
            f"(reference {REFERENCE_ATSE} ± {REFERENCE_MARGIN}): "
            f"{'reproduced' if passed else 'NOT REPRODUCED'}"
        )
        if not passed:
            print("Nothing else is scored until the difference is explained.")
            return 1
    report(run)
    if args.no_write or args.model == "transit_bc":
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}_{args.model}_{args.split}"
    figures = make_run_figures(
        run.after, run.metrics, stops.sort_values().index.astype(str).tolist()
    )
    provenance = {
        "args": vars(args),
        "config": config.to_dict(),
        "git_hash": git_hash,
        "git_dirty": dirty,
        "input_sha256": checksums,
    }
    tags = {
        "git_hash": git_hash,
        "git_dirty": str(dirty),
        "split": args.split,
        "model": args.model,
        "best": args.best or "",
        "hypothesis": args.hypothesis,
        "log_id": args.log_id,
        "locked_test": str(args.split == "test"),
    }
    params = {"model": args.model, "split": args.split, "config": config.to_dict()}
    mlflow_dir = data_dir / "mlflow"
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=mlflow_dir) as staging:
        folder = Path(staging) / name
        save_run(run, folder, provenance, figures, static=True)
        run_id = log_to_mlflow(run, folder, mlflow_dir, name, params, tags)
    print(f"\nMLflow run: {run_id}  (experiment {config.study!r})")
    if dirty:
        print("WARNING: uncommitted changes; commit before logging this run.")
    print("\nLOG.md row:\n" + log_row(run, args, git_hash, run_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
