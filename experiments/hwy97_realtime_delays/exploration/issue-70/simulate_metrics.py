"""Issue #70: compare the ETA Accuracy Benchmark with ATSE on simulated cases.

Starts from Transit BC's real errors after departure and changes one thing at a
time, so it is known what got better or worse. The changed errors are simulated;
no forecast of ours is built or scored.

Errors are minutes the bus came after the prediction. Run ``atse.py`` first with
the same ``--out``, on the same path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from arrival_truth import BUCKET_EDGES, EARLY_LIMIT, LATE_LIMIT, SEED
from atse import atse
from figures import BLUE, INK, ORANGE, style
from plotly.subplots import make_subplots

EDGES = np.array(BUCKET_EDGES) / 60
EARLY, LATE = EARLY_LIMIT / 60, LATE_LIMIT / 60
LAST = EDGES[-1]


def accurate(late: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    """Return whether each prediction under 15 min is inside its window."""
    bucket = np.digitize(ahead, EDGES) - 1
    return (late >= -EARLY[bucket]) & (late <= LATE[bucket])


def benchmark(late: np.ndarray, ahead: np.ndarray) -> float:
    """Return the benchmark score, %: the mean accuracy of the four buckets."""
    near = ahead < LAST
    hit = accurate(late[near], ahead[near])
    bucket = np.digitize(ahead[near], EDGES) - 1
    return 100 * np.mean([hit[bucket == b].mean() for b in range(4)])


def simulate(late: np.ndarray, ahead: np.ndarray) -> pd.DataFrame:
    """Score every case at every strength, over all points up to 60 min."""
    near = ahead < LAST
    inside = np.zeros(len(late), dtype=bool)
    inside[near] = accurate(late[near], ahead[near])
    missed = near & ~inside
    order = np.random.default_rng(SEED).permutation(len(late)) / len(late)
    cases = {
        "All errors shrink": [
            (100 * k, late * (1 - k)) for k in (0, 0.1, 0.2, 0.3, 0.4, 0.5)
        ],
        "Only errors inside<br>the windows shrink": [
            (100 * k, np.where(inside, late * (1 - k), late))
            for k in (0, 0.2, 0.4, 0.6, 0.8, 1)
        ],
        "Misses get bigger": [
            (100 * k, np.where(missed, late * (1 + k), late))
            for k in (0, 0.5, 1, 1.5, 2)
        ],
        "Errors past 15 min grow": [
            (100 * k, np.where(near, late, late * (1 + k)))
            for k in (0, 0.25, 0.5, 0.75, 1)
        ],
        "A few buses come<br>30 min late": [
            (100 * k, np.where(order < k, 30.0, late))
            for k in (0, 0.005, 0.01, 0.015, 0.02)
        ],
    }
    rows = [
        (name, strength, benchmark(x, ahead), atse(x, ahead).mean())
        for name, steps in cases.items()
        for strength, x in steps
    ]
    return pd.DataFrame(rows, columns=["case", "strength", "benchmark", "atse"])


def hand_made() -> pd.DataFrame:
    """Score invented forecasts and single predictions at the window edges."""
    ahead = np.tile(np.arange(0.05, LAST, 0.1), 20)
    bucket = np.digitize(ahead, EDGES) - 1
    turn = np.repeat(np.arange(20), len(ahead) // 20)
    nearly = np.where(turn < 3, -1.1 * EARLY[bucket], 0.0)
    rows = {
        "always 90% of the way to the late limit": (0.9 * LATE[bucket], ahead),
        "85% exact, 15% just past the early limit": (nearly, ahead),
    }
    table = {
        name: (benchmark(late, at), atse(late, at).mean())
        for name, (late, at) in rows.items()
    }
    for minutes, seconds in ((3, 5), (2, 55)):
        at, late = np.array([minutes + seconds / 60]), np.array([-0.75])
        table[f"one bus 45 s early, {minutes}:{seconds:02d} ahead"] = (
            100 * accurate(late, at)[0],
            atse(late, at)[0],
        )
    return pd.DataFrame(table, index=["benchmark", "atse"]).T


def timing(samples: pd.DataFrame) -> pd.DataFrame:
    """Score 0-3 min under each way of placing the arrival between two pings.

    The last row scores estimates that are 1 min old. It gives a known loss of
    quality to compare the spread of the other rows with.
    """
    old = samples.groupby("visit")["predicted"].shift(2)
    samples = samples.assign(old=old)
    keep = samples["usable"] & samples["position"].notna() & samples["departed"]
    samples = samples[keep & old.notna()]
    rows = {}
    for name, truth, column in (
        ("distance and speed (chosen)", "position", "predicted"),
        ("midpoint of the pings", "vehicle", "predicted"),
        ("first ping at the stop", "bracket_end", "predicted"),
        ("final report", "report", "predicted"),
        ("chosen, estimate 1 min old", "position", "old"),
    ):
        ahead = ((samples[truth] - samples["time"]) / 60).to_numpy()
        late = ((samples[truth] - samples[column]) / 60).to_numpy()
        near = (ahead >= 0) & (ahead < 3)
        rows[name] = {
            "benchmark": 100 * accurate(late[near], ahead[near]).mean(),
            "atse": atse(late[near], ahead[near]).mean(),
        }
    return pd.DataFrame(rows).T


def draw(table: pd.DataFrame) -> go.Figure:
    """Plot the benchmark above ATSE, one column per case."""
    names = list(dict.fromkeys(table["case"]))
    figure = make_subplots(
        rows=2,
        cols=len(names),
        shared_yaxes=True,
        shared_xaxes=True,
        horizontal_spacing=0.025,
        vertical_spacing=0.1,
        column_titles=[f"<b>{name}</b>" for name in names],
    )
    for col, name in enumerate(names, start=1):
        part = table[table["case"].eq(name)]
        for row, (measure, color, form) in enumerate(
            (("benchmark", BLUE, "{:.0f}%"), ("atse", ORANGE, "{:.2f}")), start=1
        ):
            ends = [form.format(value) for value in part[measure].iloc[[0, -1]]]
            figure.add_scatter(
                x=part["strength"],
                y=part[measure],
                mode="lines+markers+text",
                line=dict(color=color, width=2.5),
                marker=dict(size=8, color=color),
                text=[ends[0], *[""] * (len(part) - 2), ends[1]],
                textposition="top center",
                textfont=dict(color=INK, size=13),
                cliponaxis=False,
                row=row,
                col=col,
            )
        most = part["strength"].max()
        figure.update_xaxes(
            range=[-0.14 * most, 1.14 * most],
            tickvals=[0, most],
            ticktext=["now", f"{most:g}%"],
            col=col,
        )
    style(
        figure,
        "The benchmark misses three of these five changes; ATSE sees them all",
        "Simulated changes to Transit BC's real errors, Route 97 direction 0, "
        "11 Sep to 10 Nov 2026, after departure",
    )
    figure.update_annotations(font_size=13)
    figure.update_yaxes(title_text="Benchmark, %<br>(higher is better)", row=1, col=1)
    figure.update_yaxes(title_text="ATSE<br>(lower is better)", row=2, col=1)
    figure.update_yaxes(range=[60, 100], row=1)
    figure.update_yaxes(range=[0, 1.3], row=2)
    figure.update_layout(showlegend=False, margin=dict(l=90, t=150))
    return figure


def main() -> None:
    """Run the cases on the tables saved in ``--out`` and draw them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    points = pd.read_parquet(args.out / "long.parquet")
    points = points[points["departed"]]
    table = simulate(points["late"].to_numpy(), points["h"].to_numpy())
    print(len(points), "points\n", table.round(3).to_string())
    print(hand_made().round(3).to_string())
    print(timing(pd.read_parquet(args.out / "samples.parquet")).round(3).to_string())
    draw(table).write_image(args.figure, width=1250, height=680, scale=2)


if __name__ == "__main__":
    main()
