"""Figures for issue #66, logged to MLflow one per call.

    PYTHONPATH=forecasting conda run -n transit_env python figures.py \\
        --cache CACHE --artifacts E018 --session SESSION --figure timing|days

Run ``analyse.py`` first: it writes ``excess.parquet`` to ``CACHE``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from analyse import WINDOW, load_events, load_visits, mark_incident_trips
from plotly.subplots import make_subplots

from forecasting.exploration_tracking import ExplorationSession

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TIMING = {
    "RIDE-102885": "Sun 27 Sep, lane blocked at Abbott St",
    "RIDE-103169": "Sun 4 Oct, stalled vehicle on the bridge",
    "RIDE-103342": "Wed 7 Oct, vehicle incident at Banks Rd",
    "RIDE-104337": "Mon 26 Oct, signals out at Pandosy St",
}


def style(figure: go.Figure, title: str, subtitle: str) -> go.Figure:
    """Apply the shared look: finding as title, sample as subtitle."""
    figure.update_layout(
        title=dict(
            text=f"{title}<br><span style='font-size:14px;color:{MUTED}'>"
            f"{subtitle}</span>",
            x=0.02,
            xanchor="left",
        ),
        template="simple_white",
        font=dict(family="Arial", size=14, color=INK),
        margin=dict(l=80, r=40, t=130, b=70),
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, showgrid=True, zeroline=False)
    return figure


def timing_figure(cache: Path) -> go.Figure:
    """Plot each bus's extra time on the incident's link around the report."""
    events = load_events().set_index("id")
    excess = pd.read_parquet(cache / "excess.parquet")
    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=list(TIMING.values()),
        shared_yaxes=True,
        vertical_spacing=0.17,
        horizontal_spacing=0.05,
    )
    for place, name in enumerate(TIMING):
        row, col = place // 2 + 1, place % 2 + 1
        event = events.loc[name]
        near = excess[
            excess["stop_sequence"].eq(event["link"])
            & excess["finish"].ge(event["created"] - 1.5 * WINDOW)
            & excess["enter"].le(event["last_update"] + WINDOW)
        ]
        minutes = (near["enter"] - event["created"]).dt.total_seconds() / 60
        open_for = (event["last_update"] - event["created"]).total_seconds() / 60
        figure.add_trace(
            go.Scatter(
                x=minutes,
                y=near["over_usual_s"] / 60,
                mode="markers",
                marker=dict(
                    size=10,
                    color=[ORANGE if m < 0 else BLUE for m in minutes],
                    line=dict(color="white", width=1),
                ),
                showlegend=False,
            ),
            row=row,
            col=col,
        )
        # Plotly skips shapes on a subplot that has no trace yet.
        figure.add_vrect(
            x0=0,
            x1=open_for,
            fillcolor="#eeeeee",
            line_width=0,
            layer="below",
            opacity=1,
            row=row,
            col=col,
        )
        figure.add_vline(
            x=0,
            line=dict(color=INK, width=2),
            opacity=1,
            layer="below",
            row=row,
            col=col,
        )
    for color, name in (
        (ORANGE, "Bus entered the link before the report"),
        (BLUE, "Entered after the report"),
    ):
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=name,
                marker=dict(size=10, color=color),
            )
        )
    figure.update_xaxes(title="Minutes from DriveBC report to bus entering link", row=2)
    figure.update_yaxes(title="Minutes over usual", col=1)
    figure.update_layout(
        width=1150,
        height=760,
        legend=dict(orientation="h", y=-0.13, yanchor="top", x=0.5, xanchor="center"),
    )
    return style(
        figure,
        "In two of four incidents, buses were already slow before DriveBC reported it",
        "One dot per Route 97 bus toward UBCO, on the link with the incident. "
        "Black line: report created. Grey: report open.",
    )


def day_figure(artifacts: Path) -> go.Figure:
    """Plot each day's total forecast error, split by incident trips."""
    visits = mark_incident_trips(load_visits(artifacts), load_events())
    visits["group"] = visits["incident"].ne("")
    hours = (
        visits.pivot_table(
            index="service_day",
            columns="group",
            values="error_from_departure",
            aggfunc="sum",
            fill_value=0,
        )
        / 3600
    )
    figure = go.Figure()
    for hit, name, color in (
        (False, "Other trips", BLUE),
        (True, "Trips within 60 min of an incident", ORANGE),
    ):
        figure.add_trace(
            go.Bar(
                x=hours.index,
                y=hours[hit],
                name=name,
                marker=dict(color=color, line=dict(color="white", width=1)),
            )
        )
    figure.update_layout(
        barmode="stack",
        bargap=0.2,
        width=1150,
        height=520,
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"),
    )
    figure.update_yaxes(title="Total absolute error, hours")
    figure.update_xaxes(tickformat="%-d %b", showgrid=False)
    return style(
        figure,
        "Trips near an incident hold 6% of forecast error, most of it on 26 October",
        "Recurring forecast (E018) started from the actual departure; "
        f"{len(visits):,} visits, 28 Sep to 8 Nov 2026, holidays excluded",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--figure", choices=("timing", "days"), required=True)
    args = parser.parse_args()
    session = ExplorationSession.load(args.session)
    if args.figure == "timing":
        made, name = timing_figure(args.cache), "timing_v4"
        asks = "Did buses slow down before or after DriveBC reported the incident?"
    else:
        made, name = day_figure(args.artifacts), "error_by_day"
        asks = "How much of the forecast's error is on trips near an incident?"
    print(session.log_figure(made, name, question=asks))
