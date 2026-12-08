"""Draw the two results figures in the repository README.

Both compare BC Transit's published arrival-delay estimate, taken at several
horizons before each actual arrival, with the study's proposed model, on
the scored development rows of one evaluation run:

- ``docs/images/mae_by_forecast_horizon.png``: mean absolute error by horizon.
- ``docs/images/predicted_vs_actual_by_horizon.png``: predicted vs actual
  delay, visit by visit, for each horizon and the forecast.

The proposed model's predictions come from the run's ``predictions.csv.gz``
in MLflow. Each fold's model is trained on data ending at its cutoff
(``embargo_days`` before the fold, at the service-day start), so the labels
state how many days separate that cutoff from the scored trips. BC
Transit's estimate at horizon ``h`` is its latest report for the same visit
published at or before ``actual arrival - h`` (0 s, the timetable, if none
exists yet). Scored rows follow the harness: every method has a finite
prediction and holidays are excluded. Only development folds are read; the
locked test period is never loaded.

Usage::

    cd experiments/hwy97_recurring_delays
    conda run -n transit_env python readme_figures.py            # E018
    conda run -n transit_env python readme_figures.py --check    # numbers only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "forecasting"))

from forecasting import get_backtest_dataset  # noqa: E402

STUDY_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_ID = "3dc3f1210cfd4c98a2a2e5a84e697027"  # E018
FORECAST_COLUMN = "pred_harmonic_residual_hour_centred"
EARLIEST = "earliest"
HORIZONS = (EARLIEST, 120, 90, 60, 30, 10)
SCATTER_HORIZONS = (EARLIEST, 120, 60, 30, 10)
BCT_COLOUR = "#f37431"
FORECAST_COLOUR = "#2680e0"


def scored_rows(predictions: pd.DataFrame, holidays: list[str]) -> pd.DataFrame:
    """Return the rows the harness scores: all methods finite, no holidays.

    Parameters
    ----------
    predictions : pandas.DataFrame
        A run's ``predictions.csv.gz``.
    holidays : list[str]
        ISO dates from the study config.

    Returns
    -------
    pandas.DataFrame
        Scored rows, with ``actual_arrival`` (UTC) added.
    """
    methods = [c for c in predictions if c.startswith("pred_")]
    finite = np.isfinite(predictions[methods]).all(axis=1)
    holiday = predictions["service_day"].isin(set(holidays))
    rows = predictions.loc[finite & ~holiday].copy()
    rows["actual_arrival"] = pd.to_datetime(
        rows["scheduled_arrival"], utc=True
    ) + pd.to_timedelta(rows["truth_delay_seconds"], unit="s")
    return rows.reset_index(drop=True)


def bct_estimates(rows: pd.DataFrame, trip_updates: pd.DataFrame) -> pd.DataFrame:
    """Add BC Transit's estimate at each horizon before the actual arrival.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of :func:`scored_rows`.
    trip_updates : pandas.DataFrame
        Raw trip updates for the same route, direction and window.

    Returns
    -------
    pandas.DataFrame
        ``rows`` with ``bct_<h>`` (seconds) and ``bct_<h>_missing`` for each
        numeric horizon, and ``bct_earliest`` (the harness's B0).
    """
    updates = trip_updates[
        [
            "trip_id",
            "trip_start_timestamp",
            "stop_sequence",
            "feed_timestamp",
            "arrival_delay",
        ]
    ].dropna(subset=["trip_start_timestamp", "arrival_delay"])
    updates = updates.assign(
        trip_instance_key=updates["trip_id"].astype("string")
        + "|"
        + updates["trip_start_timestamp"].astype("string").str.strip(),
        feed_timestamp=pd.to_datetime(updates["feed_timestamp"], utc=True),
        stop_sequence=updates["stop_sequence"].astype("int64"),
    )[["trip_instance_key", "stop_sequence", "feed_timestamp", "arrival_delay"]]
    updates = updates.sort_values("feed_timestamp", kind="stable")
    out = rows.copy()
    out["stop_sequence"] = out["stop_sequence"].astype("int64")
    out["trip_instance_key"] = out["trip_instance_key"].astype("string")
    out["bct_earliest"] = out["pred_B0_transit_bc"]
    for horizon in HORIZONS[1:]:
        query = out[["trip_instance_key", "stop_sequence", "actual_arrival"]].assign(
            query_time=out["actual_arrival"] - pd.Timedelta(minutes=horizon),
            row=np.arange(len(out)),
        )
        joined = pd.merge_asof(
            query.sort_values("query_time", kind="stable"),
            updates,
            left_on="query_time",
            right_on="feed_timestamp",
            by=["trip_instance_key", "stop_sequence"],
            direction="backward",
        ).sort_values("row")
        estimate = joined["arrival_delay"].to_numpy(dtype=float)
        out[f"bct_{horizon}_missing"] = np.isnan(estimate)
        out[f"bct_{horizon}"] = np.nan_to_num(estimate, nan=0.0)
    return out


def days_after_cutoff(rows: pd.DataFrame, config: dict) -> pd.Series:
    """Return the days between each row's fold training cutoff and its arrival.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of :func:`scored_rows`, with ``fold`` and ``scheduled_arrival``.
    config : dict
        Study config (``fold_starts``, ``embargo_days``,
        ``service_day_start_hour``, ``timezone``).

    Returns
    -------
    pandas.Series
        Days from the cutoff (same rule as the harness's ``fold_cutoff``) to
        the scheduled arrival.
    """
    cutoffs = {}
    for number, start in enumerate(config["fold_starts"], 1):
        local = (
            pd.Timestamp(start)
            - pd.Timedelta(days=config["embargo_days"])
            + pd.Timedelta(hours=config["service_day_start_hour"])
        )
        cutoffs[f"dev{number}"] = local.tz_localize(config["timezone"]).tz_convert(
            "UTC"
        )
    cutoff = rows["fold"].map(cutoffs)
    arrival = pd.to_datetime(rows["scheduled_arrival"], utc=True)
    return (arrival - cutoff).dt.total_seconds() / 86_400


def lead_label(days: pd.Series) -> str:
    """Return a ``"1–8 days"`` range that contains every value of ``days``."""
    return f"{int(np.floor(days.min()))}–{int(np.ceil(days.max()))} days"


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return MAE, bias and share of 0 s estimates for each series.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`bct_estimates`.

    Returns
    -------
    pandas.DataFrame
        One row per horizon plus ``forecast``.
    """
    truth = frame["truth_delay_seconds"]
    records = []
    for name in [*(f"bct_{h}" for h in HORIZONS), FORECAST_COLUMN]:
        error = frame[name] - truth
        records.append(
            {
                "series": "forecast" if name == FORECAST_COLUMN else name,
                "mae_s": error.abs().mean(),
                "bias_s": error.mean(),
                "share_at_0": frame[name].eq(0).mean(),
                "missing": int(frame.get(f"{name}_missing", pd.Series(0)).sum()),
            }
        )
    return pd.DataFrame(records).set_index("series")


def _horizon_label(horizon, *, short: bool = False) -> str:
    if horizon == EARLIEST:
        return (
            "BC Transit, earliest estimate (~150 min)"
            if short
            else "BC Transit, earliest estimate (~150 min before)"
        )
    return f"BC Transit, {horizon} min before arrival"


def mae_figure(stats: pd.DataFrame, n_rows: int, period: str, lead: str) -> go.Figure:
    """Draw the MAE-by-horizon bar chart.

    Parameters
    ----------
    stats : pandas.DataFrame
        Output of :func:`summary`.
    n_rows : int
        Number of scored stop visits.
    period : str
        Date range shown in the subtitle.
    lead : str
        Days from training cutoff to trip, e.g. ``"1–8 days"``.

    Returns
    -------
    plotly.graph_objects.Figure
        Horizontal bars, BC Transit at each horizon and the proposed model.
    """
    labels = [_horizon_label(h) for h in HORIZONS] + [
        f"Proposed model, data ending {lead} before the trip"
    ]
    values = [stats.loc[f"bct_{h}", "mae_s"] for h in HORIZONS]
    values.append(stats.loc["forecast", "mae_s"])
    colours = [BCT_COLOUR] * len(HORIZONS) + [FORECAST_COLOUR]
    forecast_mae = values[-1]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": colours, "cornerradius": 4},
            text=[f"{v:.0f} s" for v in values],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
        )
    )
    for name, colour in (
        ("BC Transit's published estimate", BCT_COLOUR),
        ("Proposed model (recurring patterns)", FORECAST_COLOUR),
    ):
        figure.add_trace(
            go.Bar(x=[None], y=[None], name=name, marker={"color": colour})
        )
    figure.add_vline(x=forecast_mae, line={"color": FORECAST_COLOUR, "dash": "dot"})
    figure.update_layout(
        title={
            "text": (
                "Arrival-delay error: BC Transit's estimate at each horizon vs "
                "the proposed model<br><sup>Mean absolute "
                "error of arrival delay, seconds (lower is better). Route 97, "
                f"{n_rows:,} stop visits, {period} (development folds).<br>The "
                f"proposed model is trained on data ending {lead} before each "
                "trip.</sup>"
            ),
            "x": 0.01,
            "font": {"size": 21},
        },
        template="plotly_white",
        width=1180,
        height=540,
        bargap=0.45,
        barmode="overlay",
        margin={"l": 20, "r": 40, "t": 135, "b": 90},
        xaxis={"title": "Mean absolute error (s)", "range": [0, 180], "dtick": 20},
        yaxis={"autorange": "reversed"},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.18},
        font={"size": 14},
    )
    return figure


def scatter_figure(
    frame: pd.DataFrame, stats: pd.DataFrame, n_rows: int, period: str, lead: str
) -> go.Figure:
    """Draw predicted vs actual delay for each horizon and the forecast.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`bct_estimates`.
    stats : pandas.DataFrame
        Output of :func:`summary`.
    n_rows : int
        Number of scored stop visits.
    period : str
        Date range shown in the subtitle.
    lead : str
        Days from training cutoff to trip, e.g. ``"1–8 days"``.

    Returns
    -------
    plotly.graph_objects.Figure
        A 2 x 3 grid of scatter panels with binned medians and y = x.
    """
    panels = [(f"bct_{h}", _horizon_label(h, short=True), h) for h in SCATTER_HORIZONS]
    panels.append(
        (FORECAST_COLUMN, f"Proposed model (E018), data ending {lead} before", None)
    )
    titles = []
    for column, label, horizon in panels:
        row = stats.loc["forecast" if column == FORECAST_COLUMN else column]
        detail = f"MAE {row.mae_s:.1f} s · bias {row.bias_s:.1f} s"
        if horizon not in (None, EARLIEST):
            detail += f" · {row.share_at_0:.0%} at 0"
        titles.append(f"<b>{label}</b><br>{detail}")
    figure = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=titles,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.04,
        vertical_spacing=0.12,
    )
    truth_min = frame["truth_delay_seconds"] / 60
    lo, hi = -5, 25
    x_hi = 15
    clipped = pd.Series(False, index=frame.index)
    for index, (column, _, _) in enumerate(panels):
        row, col = divmod(index, 3)
        predicted_min = frame[column] / 60
        clipped |= ~predicted_min.between(lo, x_hi) | ~truth_min.between(lo, hi)
        first = index == 0
        figure.add_trace(
            go.Scattergl(
                x=predicted_min,
                y=truth_min,
                mode="markers",
                marker={"size": 3, "color": FORECAST_COLOUR, "opacity": 0.12},
                name="stop visit",
                showlegend=first,
            ),
            row=row + 1,
            col=col + 1,
        )
        bins = predicted_min.round()
        medians = truth_min.groupby(bins).median()
        counts = truth_min.groupby(bins).size()
        medians = medians[(counts >= 20) & medians.index.to_series().between(lo, x_hi)]
        figure.add_trace(
            go.Scatter(
                x=medians.index,
                y=medians.to_numpy(),
                mode="lines+markers",
                line={"color": "#1f2430", "width": 2},
                marker={"size": 6, "color": "#1f2430"},
                name="median actual per 1-min bin of predicted",
                showlegend=first,
            ),
            row=row + 1,
            col=col + 1,
        )
        figure.add_trace(
            go.Scatter(
                x=[lo, x_hi],
                y=[lo, x_hi],
                mode="lines",
                line={"color": "grey", "dash": "dot", "width": 1},
                name="perfect forecast (y = x)",
                showlegend=first,
            ),
            row=row + 1,
            col=col + 1,
        )
    missing_120 = int(frame["bct_120_missing"].sum())
    figure.update_xaxes(range=[lo, x_hi], zeroline=True, zerolinecolor="#c8c8c8")
    figure.update_yaxes(range=[lo, hi], zeroline=True, zerolinecolor="#c8c8c8")
    for col in (1, 2, 3):
        figure.update_xaxes(title_text="predicted delay (min)", row=2, col=col)
    for row in (1, 2):
        figure.update_yaxes(title_text="actual delay (min)", row=row, col=1)
    figure.update_annotations(font={"size": 12})
    figure.update_layout(
        title={
            "text": (
                "Predicted vs actual arrival delay as the arrival gets closer: "
                "BC Transit by horizon vs the proposed model<br><sup>"
                f"Dev folds ({period}), {n_rows:,} stop visits on the same rows "
                "in every panel, holidays excluded.<br>Horizon = minutes before "
                "the actual arrival; BC Transit's latest estimate at that time "
                f"({missing_120:,} visits at 120 min had none yet: counted as "
                "0 s, the timetable).<br>The proposed model uses only the timetable "
                "and recurring patterns (its anchor, BC Transit's earliest "
                f"estimate, is always 0 s). Axes clipped ({int(clipped.sum()):,} "
                "visits outside in some panel).</sup>"
            ),
            "x": 0.01,
            "font": {"size": 17},
        },
        template="plotly_white",
        width=1500,
        height=1150,
        margin={"t": 210, "b": 90},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.07},
    )
    return figure


def main(argv: list[str] | None = None) -> None:
    """Recompute the README figures from a run's predictions.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "images")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Data root holding backtests/ and mlflow/ (default: <repo>/data).",
    )
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument(
        "--check", action="store_true", help="Print the numbers; write no figures."
    )
    args = parser.parse_args(argv)
    config = json.loads((STUDY_DIR / "config.json").read_text())
    artifacts = (
        args.data_dir / "mlflow/artifacts" / config["study"] / args.run_id / "artifacts"
    )
    rows = scored_rows(
        pd.read_csv(artifacts / "predictions.csv.gz"), config["holidays"]
    )
    dataset = get_backtest_dataset(
        args.data_dir,
        source="r2",
        dataset_id=config["dev_dataset_id"],
        env_file=args.env_file,
        archive_start=config["dev_archive_start"],
        archive_end=config["dev_archive_end"],
        route_id=config["route_id"],
        direction_id=config["direction_id"],
    )
    frame = bct_estimates(rows, dataset.trip_updates)
    stats = summary(frame)
    lead_days = days_after_cutoff(frame, config)
    lead = lead_label(lead_days)
    print(f"{len(frame):,} scored stop visits")
    print(
        "days from training cutoff to trip: "
        f"min {lead_days.min():.1f}, median {lead_days.median():.1f}, "
        f"max {lead_days.max():.1f} ({lead})"
    )
    print(stats.round(3).to_string())
    if args.check:
        return
    first = pd.Timestamp(frame["service_day"].min()).strftime("%b %-d")
    last = pd.Timestamp(frame["service_day"].max()).strftime("%b %-d %Y")
    period_short = f"{first} – {last}"
    period_iso = f"{frame['service_day'].min()} to {frame['service_day'].max()}"
    args.out.mkdir(parents=True, exist_ok=True)
    mae_figure(stats, len(frame), period_short, lead).write_image(
        args.out / "mae_by_forecast_horizon.png", scale=2
    )
    scatter_figure(frame, stats, len(frame), period_iso, lead).write_image(
        args.out / "predicted_vs_actual_by_horizon.png", scale=1
    )
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
