"""Figures for issue #70, drawn from the tables of the two scoring scripts.

Logs one figure per call to an open ``ExplorationSession``. Uses the shared look
of the #67 figures, so it runs on the same path as ``shift_estimates.py``::

    ... shift_figures.py --out OUT --session SESSION --figure best_shift
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from figures import BLUE, INK, MUTED, ORANGE, WINDOW, style
from plotly.subplots import make_subplots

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


FIGURES = {"best_shift": best_shift, "stale": stale}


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
