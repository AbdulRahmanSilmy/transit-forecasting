"""Issue #70: define ATSE, fit its tolerance and check it out to 60 min.

Asymmetric Tolerance-Scaled Error (ATSE) is the average prediction error as a
share of the tolerance at that time ahead, with a bus that comes earlier than
predicted counted three times. ``docs/atse-metric.md`` explains it. It replaces
the ETA Accuracy Benchmark's four pass-or-fail windows with one smooth curve.

Run ``shift_estimates.py`` first with the same ``--out``, on the same path. This
saves ``long.parquet``, one row per Transit BC estimate every 60 s, for
``simulate_metrics.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from arrival_truth import BUCKET_EDGES, EARLY_LIMIT, LATE_LIMIT, SEED, sample_estimates
from figures import BLUE, INK, MUTED, ORANGE, WINDOW, style
from plotly.subplots import make_subplots
from scipy.optimize import least_squares
from shift_estimates import FALLBACK_FROM_SECONDS, add_departed

SCALE, OFFSET, EARLY_WEIGHT = 1.2, 0.5, 3.0
HORIZON, STEP_SECONDS, OLD_MINUTES = 60, 60, 2
SHIFTS = np.arange(-180, 61, 15)
HORIZON_EDGES = [0, 3, 6, 10, 15, 20, 30, 40, 50, 60]
CURVES = {
    "square root": lambda ahead, a, b: a * np.sqrt(ahead + np.abs(b)),
    "straight line": lambda ahead, a, b: a * ahead + b,
}


def tolerance(ahead: np.ndarray) -> np.ndarray:
    """Return how late a bus may come, in minutes, this many minutes ahead."""
    return SCALE * np.sqrt(ahead + OFFSET)


def atse(late: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    """Return the scaled error of each prediction; their mean is the ATSE.

    Parameters
    ----------
    late : numpy.ndarray
        Actual minus predicted arrival, in minutes. Negative when the bus came
        earlier than predicted.
    ahead : numpy.ndarray
        Actual arrival minus the time the prediction was in force, in minutes.
    """
    return np.where(late >= 0, late, -EARLY_WEIGHT * late) / tolerance(ahead)


def fit_curves() -> pd.DataFrame:
    """Fit each curve, and one late-to-early ratio, to the benchmark's windows.

    The early limits are about a third of the late ones, so a plain fit would
    mostly follow the late limits. Two fits avoid that: one in minutes with early
    gaps counted three times, and one on logarithms. The constants of ATSE are
    the first one, rounded.
    """
    ahead = np.arange(0.05, BUCKET_EDGES[-1] / 60, 0.1)
    bucket = np.digitize(ahead * 60, BUCKET_EDGES) - 1
    late, early = LATE_LIMIT[bucket] / 60, EARLY_LIMIT[bucket] / 60

    def gaps(values: np.ndarray, curve, logs: bool) -> np.ndarray:
        fitted = np.maximum(curve(ahead, *values[:2]), 1e-6)
        if logs:
            return np.log(np.r_[fitted / late, fitted / values[2] / early])
        return np.r_[fitted - late, EARLY_WEIGHT * (fitted / values[2] - early)]

    rows = {}
    for name, curve in CURVES.items():
        for unit in ("minutes", "logs"):
            best = least_squares(gaps, [1.0, 1.0, 3.0], args=(curve, unit == "logs"))
            a, b, ratio = best.x
            rows[(name, unit)] = {
                "a": a,
                "b": b,
                "ratio": ratio,
                "late_rms_min": np.sqrt(np.mean((curve(ahead, a, b) - late) ** 2)),
                **{f"late_at_{at}": curve(at, a, b) for at in (15, 30, 60)},
            }
    return pd.DataFrame(rows).T


def long_samples(cache: Path, out: Path) -> pd.DataFrame:
    """Return Transit BC's errors up to 60 min ahead, current and 2 min old."""
    visits = pd.read_parquet(out / "visits.parquet")
    fresh = visits[visits["score_exclusion_reason"].eq("included")]
    reach = (HORIZON + OLD_MINUTES) * 60
    samples = sample_estimates(fresh, cache, STEP_SECONDS, reach)
    add_departed(samples, visits)
    by_visit = samples.groupby("visit")["predicted"]
    samples["old"] = by_visit.shift(OLD_MINUTES * 60 // STEP_SECONDS)
    lead = samples["option_c"] - samples["time"]
    keep = lead.ge(0) & lead.lt(HORIZON * 60) & samples["old"].notna()
    keep &= samples["position"].notna() | lead.ge(FALLBACK_FROM_SECONDS)
    chosen = samples[keep]
    result = chosen[["visit", "service_day", "stop_id", "departed"]].copy()
    result["h"] = lead[keep] / 60
    result["late"] = (chosen["option_c"] - chosen["predicted"]) / 60
    result["late_old"] = (chosen["option_c"] - chosen["old"]) / 60
    return result


def by_horizon(points: pd.DataFrame) -> pd.DataFrame:
    """Tabulate errors, ATSE and weight by time ahead."""
    score = pd.Series(atse(points["late"], points["h"]), index=points.index)
    groups = pd.cut(points["h"], HORIZON_EDGES, right=False)
    late = points["late"].groupby(groups, observed=True)
    parts = score.groupby(groups, observed=True)
    return pd.DataFrame(
        {
            "share_of_points_pct": 100 * late.size() / len(points),
            "share_of_atse_pct": 100 * parts.sum() / score.sum(),
            "mae_s": 60 * points["late"].abs().groupby(groups, observed=True).mean(),
            "median_late_s": 60 * late.median(),
            "atse": parts.mean(),
        }
    )


def best_shift(points: pd.DataFrame) -> pd.DataFrame:
    """Score current and 2-min-old estimates, as published and best shifted."""
    rows = {}
    for name, column in (("current", "late"), ("2 min old", "late_old")):
        scores = [
            atse(points[column] - shift / 60, points["h"]).mean() for shift in SHIFTS
        ]
        rows[name] = {
            "as_published": atse(points[column], points["h"]).mean(),
            "best_shift_s": SHIFTS[int(np.argmin(scores))],
            "at_best_shift": min(scores),
        }
    return pd.DataFrame(rows).T


def draw(points: pd.DataFrame, fits: pd.DataFrame) -> go.Figure:
    """Plot the tolerance over the windows, and the score by time ahead."""
    figure = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.09,
        subplot_titles=[
            "<b>Tolerance against real errors</b>",
            "<b>Average score by time ahead</b>",
        ],
    )
    dots = points.sample(6000, random_state=SEED)
    figure.add_scatter(
        x=dots["h"],
        y=dots["late"],
        mode="markers",
        marker=dict(size=3.5, color="#9a9a9a", opacity=0.45),
        name="Transit BC estimate",
        row=1,
        col=1,
    )
    for start, end, early, late in zip(
        BUCKET_EDGES[:-1], BUCKET_EDGES[1:], EARLY_LIMIT, LATE_LIMIT
    ):
        figure.add_shape(
            type="rect",
            x0=start / 60,
            x1=end / 60,
            y0=-early / 60,
            y1=late / 60,
            fillcolor="#a9ecd2",
            opacity=1,
            line=dict(color="#1fce91", width=1.5),
            layer="below",
            row=1,
            col=1,
        )
    middle = points.groupby((points["h"] // 2) * 2 + 1)["late"]
    for quantile in (0.1, 0.9):
        line = middle.quantile(quantile)
        figure.add_scatter(
            x=line.index,
            y=line,
            mode="lines",
            line=dict(color=INK, width=1.5, dash="dot"),
            name="Middle 80% of errors",
            showlegend=quantile == 0.1,
            row=1,
            col=1,
        )
    ahead = np.linspace(0, HORIZON, 241)
    slope, start = fits.loc[("straight line", "minutes"), ["a", "b"]]
    for name, color, dash, curve in (
        ("ATSE tolerance", BLUE, "solid", tolerance),
        ("Straight line", ORANGE, "dash", lambda at: start + slope * at),
    ):
        look = dict(mode="lines", line=dict(color=color, width=2.5, dash=dash))
        figure.add_scatter(x=ahead, y=curve(ahead), name=name, **look, row=1, col=1)
        figure.add_scatter(
            x=ahead,
            y=-curve(ahead) / EARLY_WEIGHT,
            showlegend=False,
            **look,
            row=1,
            col=1,
        )
        score = atse(points["late"], points["h"]) * tolerance(points["h"])
        score = (score / curve(points["h"])).groupby((points["h"] // 5) * 5 + 2.5)
        figure.add_scatter(
            x=score.mean().index,
            y=score.mean(),
            mode="lines+markers",
            line=look["line"],
            marker=dict(size=8, color=color),
            showlegend=False,
            row=1,
            col=2,
        )
    figure.add_hline(y=0, line=dict(color=MUTED, width=1), row=1, col=1)
    style(
        figure,
        "ATSE's tolerance fits the benchmark and real errors out to 60 min",
        f"{WINDOW}, after departure. Green boxes: the benchmark's windows. "
        f"{len(dots):,} estimates drawn",
    )
    figure.update_xaxes(
        range=[HORIZON, 0],
        title_text="Minutes until the bus actually arrived",
        showgrid=False,
    )
    figure.update_yaxes(
        range=[-8, 18],
        title_text="Bus arrived later than predicted, min",
        showgrid=False,
        row=1,
        col=1,
    )
    figure.update_yaxes(
        range=[0, 1], title_text="Average score (lower is better)", row=1, col=2
    )
    figure.update_layout(
        margin=dict(t=120, b=100),
        legend=dict(y=-0.17, yanchor="top", x=0.5, xanchor="center"),
    )
    return figure


def main() -> None:
    """Fit the tolerance, score Transit BC's estimates and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    fits = fit_curves()
    print(fits.round(3).to_string())
    points = long_samples(args.cache, args.out)
    points.to_parquet(args.out / "long.parquet")
    after = points[points["departed"]]
    print(f"\n{len(points)} points, {len(after)} after departure")
    print(f"Transit BC ATSE {atse(after['late'], after['h']).mean():.4f}")
    print(f"before departure too {atse(points['late'], points['h']).mean():.4f}")
    print(by_horizon(after).round(3).to_string())
    print(best_shift(after).round(4).to_string())
    draw(after, fits).write_image(args.figure, width=1150, height=640, scale=2)


if __name__ == "__main__":
    main()
