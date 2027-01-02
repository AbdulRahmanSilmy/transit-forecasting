"""Standard figures for runs of the ``hwy97_realtime_delays`` harness.

Each figure compares the leaned forecasts, which decide, unless it says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .realtime_forecast_eval import RECURRING, RESTARTED, TRANSIT_BC

INK, MUTED, GRID = "#191919", "#666666", "#e4e3dc"
# A method keeps its colour whichever others are drawn.
BASELINES = {
    TRANSIT_BC: ("Transit BC (R0)", "#eb6834", "solid"),
    RECURRING: ("Recurring, no live data (P)", "#8a8981", "dot"),
    RESTARTED: ("Restarted from the bus (R1)", "#2a78d6", "solid"),
}
MODEL_COLORS = ("#1baf7a", "#eda100")
TRIP_QUANTILES = ((0.5, "a typical trip"), (0.9, "a bad trip"), (0.99, "a rare trip"))


def _look(names: Sequence[str]) -> dict[str, tuple[str, str, str]]:
    """Return the label, colour and dash of each method."""
    others = [name for name in names if name not in BASELINES]
    if len(others) > len(MODEL_COLORS):
        raise ValueError("Draw at most two models besides the baselines.")
    extra = {name: (name, color, "solid") for name, color in zip(others, MODEL_COLORS)}
    return {name: (BASELINES | extra)[name] for name in names}


def _style(figure: go.Figure, title: str, subtitle: str, height: int) -> go.Figure:
    """Apply the shared look."""
    figure.update_layout(
        title=dict(
            text=f"{title}<br><span style='font-size:13px;color:{MUTED}'>"
            f"{subtitle}</span>",
            x=0.02,
            xanchor="left",
        ),
        template="simple_white",
        font=dict(family="Arial", size=14, color=INK),
        margin=dict(l=80, r=40, t=100, b=110),
        legend=dict(orientation="h", y=-0.2, yanchor="top", x=0.5, xanchor="center"),
        height=height,
        width=1000,
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor=GRID, showgrid=True, zerolinecolor="#c3c2b7")
    return figure


def _lines(table: pd.DataFrame, value: str, names: Sequence[str]) -> go.Figure:
    """Draw one line per method from a leaned ``by_*`` table."""
    figure = go.Figure()
    for name, (label, color, dash) in _look(names).items():
        part = table.loc[table["method"].eq(name) & table["version"].eq("lean")]
        figure.add_scatter(
            x=part["group"],
            y=part[value],
            name=label,
            mode="lines+markers",
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=8, color=color),
            customdata=part[["mae_s", "rows"]],
            hovertemplate="%{x}: %{y:.3f}<br>average error %{customdata[0]:.0f} s"
            "<br>%{customdata[1]:,} predictions",
        )
    return figure


def _break_at_gaps(table: pd.DataFrame, max_days: int = 7) -> pd.DataFrame:
    """Add an empty day after any longer gap, so lines aren't drawn across it."""
    table = table.assign(group=pd.to_datetime(table["group"]))
    days = pd.Series(np.sort(table["group"].unique()))
    before_gap = days[days.diff().shift(-1).gt(pd.Timedelta(days=max_days))]
    blank = table.loc[table["group"].isin(before_gap), ["group", "method", "version"]]
    blank = blank.assign(group=blank["group"] + pd.Timedelta(days=1))
    return pd.concat([table, blank]).sort_values("group", kind="stable")


def make_run_figures(
    after: pd.DataFrame, metrics: Mapping[str, Any], stop_order: Sequence[str]
) -> dict[str, go.Figure]:
    """Build the standard figures of a run.

    Parameters
    ----------
    after : pandas.DataFrame
        Predictions after departure.
    metrics : mapping
        Output of :func:`~forecasting.realtime_forecast_eval.score_predictions`.
    stop_order : sequence of str
        Stop IDs in the order buses serve them.

    Returns
    -------
    dict of str to plotly.graph_objects.Figure
        ``atse_by_minutes_ahead``, ``atse_by_day``, ``bias_by_stop``,
        ``single_trips`` and ``error_parts_by_stop``.
    """
    names = metrics["coverage"]["method"].tolist()
    sample = f"{metrics['rows']:,} predictions on {metrics['days']} days"
    ahead = _lines(metrics["by_ahead"], "atse", names)
    ahead.update_xaxes(title="Minutes until the bus actually arrived")
    ahead.update_yaxes(title="ATSE (lower is better)", rangemode="tozero")
    daily = _lines(_break_at_gaps(metrics["by_day"]), "atse", names)
    daily.update_xaxes(title="Service day")
    daily.update_yaxes(title="ATSE (lower is better)", rangemode="tozero")

    stops = go.Figure()
    table = metrics["by_stop"]
    table = table.loc[table["version"].eq("lean")]
    for name, (label, color, _) in _look(names).items():
        part = table.loc[table["method"].eq(name)].set_index("group")
        part = part.reindex([stop for stop in stop_order if stop in part.index])
        stops.add_scatter(
            x=part["median_late_s"],
            y=part.index,
            name=label,
            mode="markers",
            marker=dict(size=10, color=color),
            hovertemplate="%{y}: %{x:.0f} s",
        )
    stops.add_vline(x=0, line=dict(color="#c3c2b7", width=1))
    stops.update_xaxes(title="Median seconds the bus came later than predicted")
    stops.update_yaxes(title="Stop", type="category", autorange="reversed")
    return {
        "atse_by_minutes_ahead": _style(ahead, "ATSE by time ahead", sample, 560),
        "atse_by_day": _style(daily, "ATSE by service day", sample, 560),
        "bias_by_stop": _style(
            stops,
            "Bias by stop",
            f"{sample}. The lean moves every forecast earlier, so later is normal",
            620,
        ),
        "single_trips": _single_trips(after, names, stop_order),
    } | (
        {"error_parts_by_stop": _error_parts(metrics["parts"], names, stop_order)}
        if len(metrics["parts"])
        else {}
    )


def _error_parts(
    parts: pd.DataFrame, names: Sequence[str], stop_order: Sequence[str]
) -> go.Figure:
    """Show departure, holding and travel errors stop by stop.

    Some trips start partway along the route. Only the usual first stop's
    departure is drawn; the run's tables have the others.
    """
    departure = parts["part"].eq("departure")
    starts = parts.loc[departure & parts["stop_id"].ne("all")]
    start = starts.loc[starts["rows"].idxmax(), "stop_id"] if len(starts) else None
    parts = parts.loc[~departure | parts["stop_id"].eq(start)]
    order = ([] if start in stop_order else [start]) + list(stop_order)
    figure = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.08,
        horizontal_spacing=0.04,
        subplot_titles=["Leaving each stop", "Travel to each stop", "", ""],
    )
    leaving = parts["part"].isin(["departure", "holding"])
    for column, chosen in enumerate((leaving, parts["part"].eq("travel")), start=1):
        table = parts.loc[chosen & parts["stop_id"].ne("all")]
        for name, (label, color, _) in _look(names).items():
            part = table.loc[table["method"].eq(name)].set_index("stop_id")
            part = part.reindex([stop for stop in order if stop in part.index])
            if part.empty:
                continue
            for row, value in enumerate(("mae_s", "bias_s"), start=1):
                figure.add_scatter(
                    x=[
                        f"{stop} (start)" if stop == start else stop
                        for stop in part.index
                    ],
                    y=part[value],
                    name=label,
                    legendgroup=name,
                    showlegend=column == 1 and row == 1,
                    mode="markers",
                    marker=dict(size=9, color=color),
                    customdata=part["rows"],
                    hovertemplate="%{x}: %{y:.0f} s<br>%{customdata:,} predictions",
                    row=row,
                    col=column,
                )
        figure.add_hline(y=0, line=dict(color="#c3c2b7", width=1), row=2, col=column)
    figure.update_xaxes(type="category", tickangle=-45)
    figure.update_yaxes(rangemode="tozero", row=1)
    figure.update_yaxes(title="Average error, s", row=1, col=1)
    figure.update_yaxes(title="Later than forecast, s", row=2, col=1)
    figure = _style(
        figure,
        "Where the error comes from, stop by stop",
        "Not leaned. The first stop is its departure, from predictions made before it",
        760,
    )
    return figure


def _single_trips(
    after: pd.DataFrame, names: Sequence[str], stop_order: Sequence[str]
) -> go.Figure:
    """Follow the predictions for one late stop on three trips.

    Trips are picked by Transit BC's average error, so the choice doesn't depend
    on any forecast of ours.
    """
    counts = after.groupby("stop_id")["visit"].nunique()
    late_stops = [stop for stop in stop_order if stop in counts.index][-4:]
    stop = counts.reindex(late_stops).idxmax()
    rows = after.loc[after["stop_id"].eq(stop)]
    error = (rows["actual"] - rows[f"raw_{TRANSIT_BC}"]).abs().groupby(rows["visit"])
    ranked = error.mean().sort_values(kind="stable")
    figure = make_subplots(
        rows=1,
        cols=len(TRIP_QUANTILES),
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=[text.capitalize() for _, text in TRIP_QUANTILES],
    )
    for column, (quantile, _) in enumerate(TRIP_QUANTILES, start=1):
        visit = ranked.index[int(np.floor(quantile * (len(ranked) - 1)))]
        trip = rows.loc[rows["visit"].eq(visit)].sort_values("time")
        for name, (label, color, dash) in _look(names).items():
            figure.add_scatter(
                x=trip["actual"] / 60,
                y=(trip[f"raw_{name}"] - trip["actual"]) / 60,
                name=label,
                mode="lines",
                line=dict(color=color, width=2, dash=dash),
                showlegend=column == 1,
                hovertemplate="%{x:.0f} min before arrival: %{y:+.1f} min",
                row=1,
                col=column,
            )
        figure.add_hline(y=0, line=dict(color=INK, width=1), row=1, col=column)
    figure.update_xaxes(autorange="reversed", title="Minutes until arrival")
    figure.update_yaxes(title="Predicted minus actual arrival, min", row=1, col=1)
    return _style(
        figure,
        f"Predictions for stop {stop} on three trips",
        "Not leaned. The black line is the actual arrival. Trips are the 50th, 90th "
        "and 99th percentile of Transit BC's average error",
        560,
    )
