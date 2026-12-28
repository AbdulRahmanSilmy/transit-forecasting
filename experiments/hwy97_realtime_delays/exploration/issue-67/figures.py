"""Exploratory figures for issue #67, one question each, logged to MLflow.

Reads the frames and tables written by ``arrival_truth.py`` and logs one figure
per call, so each can be looked at before the next is made::

    PYTHONPATH=forecasting conda run -n transit_env python \\
        experiments/hwy97_realtime_delays/exploration/issue-67/figures.py \\
        --cache CACHE --stops STOPS --out OUT --session SESSION --figure age
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from arrival_truth import AGE_LABELS, BUCKETS, JOURNEY, score_rows, seconds
from plotly.subplots import make_subplots

from forecasting.exploration_tracking import ExplorationSession

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
WINDOW = "Route 97 direction 0, 11 Sep to 10 Nov 2026"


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
        margin=dict(l=80, r=40, t=110, b=70),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"),
    )
    figure.update_shapes(opacity=1, selector=dict(type="line"))
    figure.update_xaxes(gridcolor=GRID, showgrid=True, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, showgrid=True, zeroline=False)
    return figure


def fresh_visits(out: Path) -> pd.DataFrame:
    """Load the visits the recurring study would score."""
    visits = pd.read_parquet(out / "visits.parquet")
    return visits[visits["score_exclusion_reason"].eq("included")]


def intervals(groups: pd.api.typing.DataFrameGroupBy, color: str) -> go.Scatter:
    """Draw the median with 5th to 95th percentile bars per group."""
    middle = groups.median()
    return go.Scatter(
        x=middle,
        y=middle.index.astype(str),
        mode="markers+text",
        text=[f"{value:+.0f} s" for value in middle],
        textposition="top center",
        marker=dict(size=11, color=color),
        error_x=dict(
            type="data",
            symmetric=False,
            array=groups.quantile(0.95) - middle,
            arrayminus=middle - groups.quantile(0.05),
            color=color,
            thickness=2,
        ),
        showlegend=False,
    )


def age(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot when the final report was published relative to its arrival."""
    minutes = fresh_visits(paths.out)["age_min"]
    before = minutes.ge(0).mean()
    figure = go.Figure(
        go.Histogram(
            x=-minutes.clip(-3, 5),
            xbins=dict(start=-5, end=3.25, size=0.25),
            marker_color=BLUE,
        )
    )
    figure.add_vline(x=0, line_color=INK, line_dash="dash", line_width=1.5)
    figure.update_xaxes(title="Minutes from the reported arrival to its publication")
    figure.update_yaxes(title="Stop visits")
    style(
        figure,
        f"{before:.0%} of final reports were published before the arrival they give",
        f"{WINDOW}; n = {len(minutes):,} visits the recurring study scores. "
        "Left of the line: still a prediction. Clipped to -5 and +3 min.",
    )
    return figure, "Is the final report an observation or a last prediction?"


def difference_by_age(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot final report minus vehicle arrival by report age."""
    visits = pd.read_parquet(paths.out / "visits.parquet")
    keep = visits["score_exclusion_reason"].isin(["included", "stale_final_report"])
    visits = visits[keep & visits["difference_s"].notna()]
    counts = visits["age_group"].value_counts()
    names = [f"{name} (n = {counts[name]:,})" for name in AGE_LABELS[:4]]
    recent = visits[visits["age_group"].isin(AGE_LABELS[:4])]
    label = recent["age_group"].astype(str).map(dict(zip(AGE_LABELS[:4], names)))
    label = pd.Categorical(label, categories=names, ordered=True)
    groups = recent["difference_s"].groupby(label, observed=True)
    figure = go.Figure(intervals(groups, BLUE))
    figure.add_vline(x=0, line_color=INK, line_dash="dash", line_width=1.5)
    figure.update_xaxes(title="Final report minus vehicle arrival (s): median, 5-95%")
    figure.update_yaxes(title="Report age (min)", autorange="reversed")
    older = visits["age_min"].ge(5)
    style(
        figure,
        "Up to 5 min old, the report's age hardly changes its error",
        f"{WINDOW}; visits with a vehicle arrival. Not shown: {older.sum()} reports "
        "over 5 min old, none within 60 s of the vehicle.",
    )
    return figure, "Does the final report get worse with age?"


def difference_by_stop(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot final report minus vehicle arrival by stop."""
    visits = fresh_visits(paths.out)
    visits = visits[visits["difference_s"].notna()]
    order = visits.groupby("stop_name")["stop_sequence"].median().sort_values().index
    label = pd.Categorical(visits["stop_name"], categories=order, ordered=True)
    figure = go.Figure(
        intervals(visits["difference_s"].groupby(label, observed=True), BLUE)
    )
    figure.add_vline(x=0, line_color=INK, line_dash="dash", line_width=1.5)
    figure.update_xaxes(title="Final report minus vehicle arrival (s): median, 5-95%")
    figure.update_yaxes(autorange="reversed")
    style(
        figure,
        "Reports run about 6 s late at most stops and 20 s early at Queensway",
        f"{WINDOW}; n = {len(visits):,}. UBCO, the last stop, has no vehicle arrival.",
    )
    figure.update_layout(margin=dict(l=300))
    return figure, "Is the difference the same at every stop?"


def queensway(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot how far the bus was from the stop at the reported arrival."""
    visits = fresh_visits(paths.out)
    visits = visits[visits["arrival_time"].notna() & visits["age_min"].lt(0)]
    stops = pd.read_csv(paths.stops, dtype={"stop_id": str}).set_index("stop_id")
    pings = pd.read_parquet(
        paths.cache / "vehicle_updates.parquet",
        columns=[*JOURNEY, "timestamp", "position_latitude", "position_longitude"],
    ).dropna(subset=["trip_start_timestamp"])
    pings["trip_id"] = pings["trip_id"].astype(str)
    found = visits.merge(
        pings,
        left_on=[*JOURNEY, "final_arrival_time"],
        right_on=[*JOURNEY, "timestamp"],
    )
    north = found["position_latitude"] - found["stop_id"].map(stops["stop_lat"])
    east = found["position_longitude"] - found["stop_id"].map(stops["stop_lon"])
    metres = 111195 * np.hypot(north, east * np.cos(np.radians(49.88)))
    at_exchange = found["stop_name"].str.startswith("Queensway")
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    for row, (mask, color, name) in enumerate(
        ((~at_exchange, BLUE, "Other stops"), (at_exchange, ORANGE, "Queensway")), 1
    ):
        figure.add_histogram(
            x=metres[mask].clip(upper=250),
            xbins=dict(size=10),
            marker_color=color,
            name=f"{name} (n = {mask.sum():,}, median {metres[mask].median():.0f} m)",
            row=row,
            col=1,
        )
        figure.update_yaxes(title="Visits", row=row, col=1)
    figure.update_xaxes(title="Distance from the stop (m), clipped at 250", row=2)
    style(
        figure,
        "At Queensway the feed records arrival when the bus enters the exchange",
        "Bus position at the reported arrival time, where the report was published "
        "after it<br>and equals a ping's time.",
    )
    figure.update_layout(margin=dict(t=130))
    return figure, "Why are Queensway reports 20 s early?"


def score_change(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot the change in Transit BC's MAE by time to arrival."""
    figure, ticks = go.Figure(), []
    names = (
        ("vehicle", "main", "Midpoint of the two pings", ORANGE),
        ("position", "position_estimate", "Placed by distance and speed", BLUE),
        ("", "bracket_end", "First ping at the stop", AQUA),
    )
    for shift, (option, short, name, color) in enumerate(names):
        table = pd.read_csv(paths.out / f"{short}.csv", index_col=0).loc[BUCKETS]
        if option:
            later = pd.read_csv(paths.out / f"long_{option}.csv", index_col=0).iloc[:3]
            table = pd.concat([table, later])
        scale = 100 / table["mae_a"]
        change = table["mae_change"] * scale
        figure.add_scatter(
            x=np.arange(len(table)) + (shift - 1) * 0.18,
            y=change,
            mode="markers",
            marker=dict(size=11, color=color),
            error_y=dict(
                type="data",
                symmetric=False,
                array=table["mae_high"] * scale - change,
                arrayminus=change - table["mae_low"] * scale,
                thickness=2,
            ),
            name=name,
        )
        if option == "vehicle":
            ticks = list(table.index)
    figure.add_hline(y=0, line_color=INK, line_width=1.5)
    for level in (5, -5):
        figure.add_hline(y=level, line_color=MUTED, line_dash="dot", line_width=1.5)
    figure.update_xaxes(
        title="Minutes from the forecast to the arrival",
        tickvals=list(range(len(ticks))),
        ticktext=ticks,
        showgrid=False,
    )
    figure.update_yaxes(title="Change in Transit BC's MAE (%)")
    style(
        figure,
        "The definition only matters in the last 3 minutes, where MAE rises 10-15%",
        f"{WINDOW}; 36,132 visits with both arrivals. Vehicle-based minus final "
        "report;<br>95% intervals resample service days. Dotted: the 5% set "
        "beforehand as large enough to matter.",
    )
    figure.update_layout(margin=dict(t=130), legend=dict(y=0.98, yanchor="top", x=0.98))
    return figure, "At which times to arrival does the definition change MAE?"


def error_shape(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot Transit BC's errors at 0-3 min under both definitions."""
    samples = pd.read_parquet(paths.out / "samples.parquet")
    samples = samples[samples["usable"]]
    figure = go.Figure()
    zero = {}
    for truth, name, color in (
        ("position", "Vehicle-based arrival", ORANGE),
        ("report", "Final report", BLUE),
    ):
        scored = score_rows(samples, truth)
        error = scored.loc[scored["bucket"].eq(0), "error"]
        zero[truth] = error.eq(0).mean()
        counts, edges = np.histogram(error, bins=np.arange(-121, 122, 2))
        figure.add_scatter(
            x=(edges[:-1] + edges[1:]) / 2,
            y=100 * counts / len(error),
            mode="lines",
            line=dict(color=color, width=2),
            name=name,
        )
    figure.add_vrect(x0=-90, x1=30, fillcolor="#f2f2f2", line_width=0, layer="below")
    figure.update_xaxes(title="Predicted minus actual arrival (s); shaded: accurate")
    figure.update_yaxes(title="Share of forecasts per 2 s (%)")
    style(
        figure,
        f"Against the final report, {zero['report']:.0%} of 0-3 min forecasts "
        "score a perfect zero",
        f"{WINDOW}; Transit BC's estimate every 30 s, 0-3 min before arrival, on "
        "visits with both arrivals.",
    )
    return figure, "Is Transit BC scored against its own estimate close to arrival?"


def accuracy_range(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot benchmark accuracy as the arrival moves between its two pings."""
    names = (
        ("bracket_start", "Last ping before the stop"),
        ("main", "Midpoint of the two pings"),
        ("position_estimate", "Placed by distance and speed"),
        ("bracket_end", "First ping at the stop"),
    )
    figure = go.Figure()
    for bucket, color in ((BUCKETS[0], ORANGE), ("mean", BLUE)):
        tables = [
            pd.read_csv(paths.out / f"{short}.csv", index_col=0) for short, _ in names
        ]
        values = [100 * table.loc[bucket, "accuracy_b"] for table in tables]
        values.append(100 * tables[0].loc[bucket, "accuracy_a"])
        figure.add_scatter(
            x=values,
            y=[*(name for _, name in names), "Final report (current)"],
            mode="markers+text",
            text=[f"{value:.1f}" for value in values],
            textposition="top center",
            marker=dict(size=12, color=color),
            name="0-3 min" if bucket != "mean" else "Mean of the four buckets",
        )
    figure.update_xaxes(title="ETA Accuracy Benchmark score (% accurate)")
    figure.update_yaxes(autorange="reversed")
    style(
        figure,
        "Benchmark accuracy at 0-3 min swings 14 points within one ping gap",
        f"{WINDOW}; same 36,132 visits and estimates; pings are about 16 s apart.",
    )
    figure.update_layout(margin=dict(l=240))
    return figure, "How exact must the arrival time be for the benchmark?"


def disagreements(paths: argparse.Namespace) -> tuple[go.Figure, str]:
    """Plot the bus's distance to the stop where the definitions disagree most."""
    visits = fresh_visits(paths.out)
    stops = pd.read_csv(paths.stops, dtype={"stop_id": str}).set_index("stop_id")
    visits = visits[visits["arrival_position"].notna()]
    worst = visits.reindex(
        visits["difference_s"].abs().sort_values(ascending=False).index
    )
    worst = worst.drop_duplicates(JOURNEY).head(4)
    pings = pd.read_parquet(
        paths.cache / "vehicle_updates.parquet",
        columns=[*JOURNEY, "timestamp", "position_latitude", "position_longitude"],
    )
    pings["trip_id"] = pings["trip_id"].astype(str)
    titles = [
        f"{row.stop_name}, {row.trip_start_timestamp:%d %b %H:%M} trip"
        for row in worst.itertuples()
    ]
    figure = make_subplots(rows=2, cols=2, subplot_titles=titles, vertical_spacing=0.2)
    for place, row in enumerate(worst.itertuples()):
        cell = dict(row=place // 2 + 1, col=place % 2 + 1)
        trip = pings[
            pings["trip_id"].eq(row.trip_id)
            & pings["trip_start_timestamp"].eq(row.trip_start_timestamp)
        ].sort_values("timestamp")
        minutes = seconds(trip["timestamp"] - row.arrival_time) / 60
        north = trip["position_latitude"] - stops.loc[row.stop_id, "stop_lat"]
        east = trip["position_longitude"] - stops.loc[row.stop_id, "stop_lon"]
        metres = 111195 * np.hypot(north, east * np.cos(np.radians(49.88)))
        reported = row.difference_s / 60
        near = minutes.between(min(-4, reported - 2), max(4, reported + 2))
        figure.add_scatter(
            x=minutes[near],
            y=metres[near] / 1000,
            mode="lines+markers",
            line=dict(color=BLUE, width=2),
            marker=dict(size=5),
            name="Bus, distance from the stop",
            showlegend=place == 0,
            **cell,
        )
        figure.add_vline(x=reported, line_color=ORANGE, line_width=2, **cell)
    figure.add_scatter(
        x=[None],
        y=[None],
        mode="lines",
        line=dict(color=ORANGE, width=2),
        name="Final report's arrival",
    )
    figure.update_xaxes(title="Minutes from the vehicle-based arrival")
    figure.update_yaxes(title="km", rangemode="tozero")
    style(
        figure,
        "Where the two disagree most, the bus was there minutes before the report says",
        "The four trips with the largest disagreements among scored visits.",
    )
    figure.update_layout(margin=dict(t=150), legend=dict(y=1.08))
    return figure, "Which source is wrong in the largest disagreements?"


FIGURES = {
    "age": age,
    "difference_by_age": difference_by_age,
    "difference_by_stop": difference_by_stop,
    "queensway": queensway,
    "score_change": score_change,
    "error_shape": error_shape,
    "accuracy_range": accuracy_range,
    "disagreements": disagreements,
}


def main() -> None:
    """Make and log one figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stops", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--figure", choices=FIGURES, required=True)
    parser.add_argument("--suffix", default="", help="e.g. _v2 for a corrected figure")
    args = parser.parse_args()
    figure, question = FIGURES[args.figure](args)
    session = ExplorationSession.load(args.session)
    print(session.log_figure(figure, args.figure + args.suffix, question))


if __name__ == "__main__":
    main()
