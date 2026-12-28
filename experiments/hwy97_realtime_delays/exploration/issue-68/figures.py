"""Draw one issue #68 figure from the cached tables and log it to the exploration run.

``python figures.py --cache <folder> --session <folder> --figure <name>``. The
first call also needs ``--tracking-dir`` to start the MLflow exploration run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from forecasting.exploration_tracking import STATE_FILE, ExplorationSession

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
WINDOW = "Route 97 direction 0, 2026-09-12 to 2026-11-09, Nov 1 excluded"


def style(fig: go.Figure, title: str, subtitle: str) -> go.Figure:
    """Apply the shared look: finding as title, sample as subtitle, quiet grid."""
    fig.update_layout(
        title={
            "text": f"<b>{title}</b><br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>",
            "x": 0.01,
            "y": 0.96,
            "yanchor": "top",
        },
        font={"family": "Arial", "size": 14, "color": INK},
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"l": 75, "r": 40, "t": 135, "b": 65},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0},
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, linecolor="#bbbbbb", ticks="outside"
    )
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#999999")
    return fig


def linked(cache: Path) -> pd.DataFrame:
    """Departures with a measured time whose bus also ran the previous Route 97 trip."""
    rows = pd.read_parquet(cache / "departures.parquet")
    keep = rows["departure_status"].eq("ok") & rows["same_vehicle"]
    return rows[keep & rows["terminal_arrival"].notna()].copy()


def delay_by_layover(cache: Path) -> tuple[go.Figure, str]:
    """Departure delay against the layover the bus had left when it arrived."""
    rows = linked(cache)
    left = rows["layover_left_s"] / 60
    delay = rows["departure_delay_s"] / 60
    fig = go.Figure()
    fig.add_scattergl(
        x=left,
        y=delay,
        mode="markers",
        name="One departure",
        marker={"size": 5, "color": BLUE, "opacity": 0.22},
    )
    edges = [-9, -4, -2, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25]
    bins = pd.cut(left, edges)
    table = pd.DataFrame({"x": left, "y": delay}).groupby(bins, observed=True)
    table = table.agg(x=("x", "median"), y=("y", "median"))
    fig.add_scatter(
        x=table["x"],
        y=table["y"],
        mode="lines+markers",
        name="Median",
        line={"color": ORANGE, "width": 2.5},
        marker={"size": 9},
    )
    x = np.array([-9, 0])
    fig.add_scatter(
        x=x,
        y=-x,
        mode="lines",
        name="Leaves the moment it arrives",
        line={"color": MUTED, "width": 1.5, "dash": "dash"},
    )
    outside = int((~left.between(-9, 25) | ~delay.between(-2, 16)).sum())
    fig.update_xaxes(
        title="Minutes between arriving at the first stop and the scheduled departure",
        range=[-9, 25],
        dtick=3,
    )
    fig.update_yaxes(title="Departure delay (min)", range=[-2, 16], dtick=2)
    return (
        style(
            fig,
            "A bus leaves late when it arrives with less than about 2 minutes to spare",
            f"{len(rows):,} departures that follow a Route 97 trip by the same bus. {WINDOW}. {outside} outside the axes.",
        ),
        "Does the departure delay depend on how much layover the bus had left on arrival?",
    )


def late_shares(cache: Path) -> tuple[go.Figure, str]:
    """Where late departures come from, by layover left on arrival."""
    rows = linked(cache)
    groups = pd.cut(
        rows["layover_left_s"] / 60,
        [-np.inf, 2, 5, np.inf],
        right=False,
        labels=["Under 2 min left", "2 to 5 min left", "5 min or more left"],
    )
    subsets = {
        "All departures": rows.index == rows.index,
        "Over 2 min late": rows["departure_delay_s"] > 120,
        "Over 5 min late": rows["departure_delay_s"] > 300,
    }
    fig = go.Figure()
    for label, color in zip(groups.cat.categories, (ORANGE, AQUA, BLUE)):
        share = [100 * groups[mask].eq(label).mean() for mask in subsets.values()]
        fig.add_bar(
            y=[
                f"{name}<br>(n = {int(np.sum(mask)):,})"
                for name, mask in subsets.items()
            ],
            x=share,
            name=label,
            orientation="h",
            width=0.42,
            marker={"color": color, "line": {"color": "white", "width": 2}},
            text=[f"{s:.0f}%" if s >= 4 else "" for s in share],
            textposition="inside",
            insidetextanchor="middle",
            textangle=0,
            textfont={"color": INK if color != BLUE else "white"},
        )
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Share of departures (%)", range=[0, 100])
    return (
        style(
            fig,
            "About half of the very late departures follow a bus that arrived too late",
            f"Departures grouped by the layover left when the bus arrived from its previous trip. {WINDOW}.",
        ),
        "How many late departures follow a bus that arrived without enough layover?",
    )


def estimate_over_time(cache: Path) -> tuple[go.Figure, str]:
    """What Transit BC and the rule predicted as departure approached, late arrivals only."""
    table = pd.read_parquet(cache / "forecasts.parquet")
    table = table[table["layover_left_s"] < 120]
    n = table["row"].nunique()
    fig = go.Figure()
    for method, name, color in (
        ("transit_bc", "Transit BC's estimate", BLUE),
        ("rule", "Previous-trip rule", ORANGE),
    ):
        mean = table.groupby("lead")[method].mean() / 60
        fig.add_scatter(
            x=mean.index,
            y=mean,
            name=name,
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={"size": 8},
        )
    actual = table.groupby("row")["truth"].first().mean() / 60
    fig.add_hline(y=actual, line={"color": MUTED, "width": 1.5, "dash": "dash"})
    fig.add_annotation(
        x=90,
        xanchor="left",
        y=actual,
        yanchor="bottom",
        text=f"Actual average, {actual:.1f} min",
        showarrow=False,
    )
    fig.update_xaxes(
        title="Minutes before the scheduled departure", range=[92, -2], dtick=15
    )
    fig.update_yaxes(title="Average predicted departure delay (min)", range=[0, 5])
    return (
        style(
            fig,
            "Transit BC's estimate reflects a late previous trip only partly, and late",
            f"{n} departures whose bus arrived with under 2 min of layover left, 2026-09-28 to 2026-11-09, Nov 1 excluded.",
        ),
        "Does Transit BC's estimate already show the late previous trip, and how early?",
    )


def score_comparison(cache: Path) -> tuple[go.Figure, str]:
    """MAE by lead for all departures and for very late ones."""
    table = pd.read_parquet(cache / "forecasts.parquet")
    methods = (
        ("transit_bc", "Transit BC", BLUE),
        ("constant", "Constant typical delay", ORANGE),
        ("rule", "Previous-trip rule", AQUA),
    )
    leads = [60, 30, 15, 5]
    masks = (table["truth"].notna(), table["truth"] > 300)
    counts = [int((m & table["lead"].eq(5)).sum()) for m in masks]
    fig = make_subplots(
        cols=2,
        horizontal_spacing=0.1,
        subplot_titles=[
            f"All departures (n = {counts[0]:,})",
            f"Over 5 min late (n = {counts[1]})",
        ],
    )
    for col, mask in enumerate(masks, start=1):
        for method, name, color in methods:
            error = (table[method] - table["truth"]).abs()[mask]
            mae = error.groupby(table["lead"]).mean().reindex(leads)
            fig.add_bar(
                x=[str(v) for v in leads],
                y=mae,
                name=name,
                marker_color=color,
                showlegend=col == 1,
                text=[f"{v:.0f}" for v in mae],
                textposition="outside",
                cliponaxis=False,
                row=1,
                col=col,
            )
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(title="Minutes before the scheduled departure")
    fig.update_yaxes(title="Mean absolute error (s)", col=1)
    fig = style(
        fig,
        "The rule helps very late departures; overall it adds little to a constant",
        "Weekly folds, 2026-09-28 to 2026-11-09, Nov 1 excluded; parameters learned on earlier days. Panels use different scales.",
    )
    return (
        fig.update_layout(legend_y=1.08),
        "Does the rule beat Transit BC and a constant, overall and for late departures?",
    )


FIGURES = {
    "delay_by_layover": delay_by_layover,
    "late_shares": late_shares,
    "estimate_over_time": estimate_over_time,
    "score_comparison": score_comparison,
}


def main() -> None:
    """Draw and log the requested figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--figure", choices=FIGURES, required=True)
    parser.add_argument("--name", help="log under another name, e.g. a second version")
    parser.add_argument("--tracking-dir", type=Path)
    args = parser.parse_args()
    if (args.session / STATE_FILE).exists():
        session = ExplorationSession.load(args.session)
    else:
        session = ExplorationSession.start(
            args.session,
            tracking_dir=args.tracking_dir,
            experiment="hwy97_realtime_delays",
            log_id="issue-68",
            hypothesis="issue-68",
            purpose="Does a bus's previous trip predict a late departure from its first stop, and does Transit BC's estimate already show it?",
        )
    fig, question = FIGURES[args.figure](args.cache)
    print(session.log_figure(fig, args.name or args.figure, question))


if __name__ == "__main__":
    main()
