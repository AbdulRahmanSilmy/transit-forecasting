"""Figures for issue #70, drawn from the tables of the two scoring scripts.

Logs one figure per call to an open ``ExplorationSession``. Uses the shared look
of the #67 figures, so it runs on the same path as ``shift_estimates.py``::

    ... shift_figures.py --out OUT --session SESSION --figure best_shift
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from arrival_truth import BUCKET_EDGES, BUCKETS, EARLY_LIMIT, LATE_LIMIT, SEED
from figures import BLUE, INK, MUTED, ORANGE, WINDOW, style
from plotly.subplots import make_subplots
from shift_estimates import errors

from forecasting.exploration_tracking import ExplorationSession


def best_shift(out: Path) -> tuple[go.Figure, str]:
    """Plot both measures against one shift applied to every estimate."""
    curve = pd.read_csv(out / "curves.csv", dtype={"bucket": str})
    curve = curve[curve["bucket"].eq("overall") & curve["shift"].between(-150, 90)]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)
    panels = (
        ("mae", BLUE, "Average error (MAE), s", "idxmin", "{:.0f} s"),
        ("accuracy", ORANGE, "Benchmark score, %", "idxmax", "{:.0f}%"),
    )
    for row, (measure, color, label, pick, form) in enumerate(panels, start=1):
        figure.add_scatter(
            x=curve["shift"],
            y=curve[measure],
            mode="lines",
            line=dict(color=color, width=2),
            row=row,
            col=1,
        )
        best = getattr(curve[measure], pick)()
        for index in curve.index[curve["shift"].isin([0, -45])]:
            is_best = index == best
            text = form.format(curve.loc[index, measure])
            figure.add_scatter(
                x=[curve.loc[index, "shift"]],
                y=[curve.loc[index, measure]],
                mode="markers+text",
                marker=dict(
                    size=11,
                    color=color if is_best else "white",
                    line=dict(color=color, width=2),
                ),
                text=[f"<b>best: {text}</b>" if is_best else text],
                textposition="bottom center" if measure == "mae" else "top center",
                textfont=dict(color=INK),
                cliponaxis=False,
                row=row,
                col=1,
            )
        figure.update_yaxes(title_text=label, row=row, col=1)
    style(
        figure,
        "The benchmark is best 45 s earlier; average error is best with no shift",
        f"{WINDOW}. Transit BC's estimates 0-15 min before arrival, "
        "mean of the four time buckets",
    )
    figure.update_yaxes(range=[40, 170], row=1, col=1)
    figure.update_yaxes(range=[30, 100], row=2, col=1)
    figure.update_xaxes(tickvals=list(range(-150, 91, 30)))
    figure.update_xaxes(
        title_text="Shift applied to every estimate, s (negative: predict earlier)",
        row=2,
        col=1,
    )
    figure.update_layout(width=950, height=720, showlegend=False)
    return figure, "How far apart are the best shifts under the two measures?"


def stale(out: Path) -> tuple[go.Figure, str]:
    """Plot benchmark score against MAE for current and out-of-date estimates."""
    table = pd.read_csv(out / "stale.csv")
    figure = go.Figure()
    for version, color, place in (
        ("as published", BLUE, "bottom left"),
        ("leaned early", ORANGE, "middle right"),
    ):
        chosen = table[table["version"].eq(version)]
        names = [
            "  current  " if age == 0 else f"  {age} min old  "
            for age in chosen["minutes_old"]
        ]
        figure.add_scatter(
            x=chosen["mae"],
            y=chosen["accuracy"],
            mode="lines+markers+text",
            name=version.capitalize(),
            line=dict(color=color, width=2),
            marker=dict(size=11, color=color),
            text=names,
            textposition=place,
            textfont=dict(color=INK),
        )
    now = table.loc[table["minutes_old"].eq(0) & table["version"].eq("as published")]
    figure.add_hline(
        y=now["accuracy"].iloc[0], line=dict(color=MUTED, width=1, dash="dot")
    )
    style(
        figure,
        "On the benchmark, leaning early can hide a worse forecast",
        f"{WINDOW}. Dotted line: Transit BC's current estimate as published",
    )
    figure.update_xaxes(title_text="Average error (MAE), s", range=[56, 100])
    figure.update_yaxes(title_text="Benchmark score, %", range=[68, 90])
    figure.update_layout(width=950, height=600)
    return figure, "Can the benchmark prefer a forecast known to be worse?"


def windows(out: Path) -> tuple[go.Figure, str]:
    """Scatter bus earliness and lateness over the benchmark's accuracy windows.

    The dots are a random sample, the same in both panels. The median, the 10th
    to 90th percentile lines and the shares use every estimate.
    """
    lean, points, low, high = 45, 5000, -6, 9
    frame = errors(pd.read_parquet(out / "samples.parquet"))
    frame["ahead"] = frame["lead"] / 60
    chosen = frame.sample(points, random_state=SEED)
    step = (frame["ahead"] * 2).astype(int) / 2 + 0.25  # half-minute bins
    titles = ("As published", f"Every prediction moved {lean} s earlier")
    scores = {0: [], lean: []}
    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=titles,
    )
    for col, shift in enumerate((0, lean), start=1):
        for bucket, name in enumerate(BUCKETS):
            start, end = BUCKET_EDGES[bucket] / 60, BUCKET_EDGES[bucket + 1] / 60
            bottom, top = -EARLY_LIMIT[bucket] / 60, LATE_LIMIT[bucket] / 60
            figure.add_shape(
                type="rect",
                x0=start,
                x1=end,
                y0=bottom,
                y1=top,
                fillcolor="#a9ecd2",
                opacity=1,
                line=dict(color="#1fce91", width=1.5),
                layer="below",
                row=1,
                col=col,
            )
            late = shift - frame.loc[frame["bucket"].eq(bucket), "error"]
            inside = late.between(-EARLY_LIMIT[bucket], LATE_LIMIT[bucket]).mean()
            scores[shift].append(inside)
            figure.add_annotation(
                x=(start + end) / 2,
                y=high - 0.9,
                text=f"{name} min<br><b>{inside:.0%}</b>",
                showarrow=False,
                font=dict(color=INK, size=13),
                row=1,
                col=col,
            )
        late = shift - chosen["error"]
        limits = chosen["bucket"].to_numpy()
        hit = (late >= -EARLY_LIMIT[limits]) & (late <= LATE_LIMIT[limits])
        for mask, color, label in (
            (hit, BLUE, "Accurate"),
            (~hit, ORANGE, "Inaccurate"),
        ):
            figure.add_scatter(
                x=chosen.loc[mask, "ahead"],
                y=late[mask] / 60,
                mode="markers",
                name=label,
                showlegend=col == 1,
                marker=dict(size=4, color=color, opacity=0.4),
                row=1,
                col=col,
            )
        spread = ((shift - frame["error"]) / 60).groupby(step)
        for quantile, dash, label in (
            (0.5, "solid", "Median"),
            (0.1, "dot", "10th and 90th percentile"),
            (0.9, "dot", None),
        ):
            line = spread.quantile(quantile)
            figure.add_scatter(
                x=line.index,
                y=line,
                mode="lines",
                name=label,
                showlegend=col == 1 and label is not None,
                line=dict(color=INK, width=2.5 if quantile == 0.5 else 1.5, dash=dash),
                row=1,
                col=col,
            )
        figure.add_hline(y=0, line=dict(color=MUTED, width=1), row=1, col=col)
    for title, parts in zip(figure.layout.annotations[:2], scores.values()):
        title.update(text=f"<b>{title.text}</b>: {np.mean(parts):.0%} accurate", y=1.01)
    hidden = [
        1 - ((shift - frame["error"]) / 60).between(low, high).mean()
        for shift in (0, lean)
    ]
    style(
        figure,
        "Predictions don't run late overall; leaning early moves them off centre",
        f"{WINDOW}. {points:,} of {len(frame):,} estimates drawn; lines and "
        f"percentages use all. Up to {max(hidden):.1%} fall outside the axis",
    )
    figure.update_yaxes(range=[low, high], dtick=1, showgrid=False)
    figure.update_yaxes(title_text="Bus arrived later than predicted, min", col=1)
    figure.update_xaxes(
        range=[15, 0],
        tickvals=[0, 3, 6, 10, 15],
        showgrid=False,
        title_text="Minutes until the bus actually arrived",
    )
    figure.update_layout(
        margin=dict(t=120, b=100),
        legend=dict(y=-0.17, yanchor="top", x=0.5, xanchor="center"),
    )
    figure.update_layout(legend_itemsizing="constant")
    return figure, "Is the benchmark's early lean correcting predictions that run late?"


FIGURES = {"best_shift": best_shift, "stale": stale, "windows": windows}


def main() -> None:
    """Draw one figure and log it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--figure", choices=FIGURES, required=True)
    parser.add_argument("--name", help="log under this name, e.g. for a redrawn plot")
    args = parser.parse_args()
    figure, question = FIGURES[args.figure](args.out)
    session = ExplorationSession.load(args.session)
    print(session.log_figure(figure, args.name or args.figure, question=question))


if __name__ == "__main__":
    main()
