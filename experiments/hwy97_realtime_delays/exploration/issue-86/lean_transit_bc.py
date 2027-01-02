"""Issue #86: evidence for the real-time charter, from Transit BC's estimates only.

Answers three questions the charter has to settle:

1. How much of ATSE can be won just by predicting earlier? A lean is learned on
   earlier days and applied to the next week, as the charter proposes.
2. How finely can 14, 24, 37, 39 or 60 service days separate two forecasts?
3. How common are very large errors, and how much of ATSE do they hold?

``long.parquet`` is the output of ``../issue-70/atse.py``: one row per Transit BC
estimate every 60 s, up to 60 min ahead, 2026-09-11 to 2026-11-10. Neither the
locked tests nor any forecast of ours is read. Run from the repository root::

    conda run -n transit_env python \
        experiments/hwy97_realtime_delays/exploration/issue-86/lean_transit_bc.py \
        --long LONG_PARQUET
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCALE, OFFSET, EARLY_WEIGHT = 1.2, 0.5, 3.0
FOLDS = pd.to_datetime(
    ["2026-09-28", "2026-10-05", "2026-10-12", "2026-10-19", "2026-10-26", "2026-11-02"]
)
HOLIDAYS = pd.to_datetime(["2026-09-30", "2026-10-12"])
AHEAD_EDGES = np.array([0, 3, 6, 10, 15, 20, 30, 40, 60])
REPS, SEED = 4000, 42


def tolerance(ahead: np.ndarray) -> np.ndarray:
    """Return ATSE's tolerance in minutes."""
    return SCALE * np.sqrt(ahead + OFFSET)


def atse(late: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    """Return each prediction's ATSE score; ``late`` is actual minus predicted."""
    return np.where(late >= 0, late, -EARLY_WEIGHT * late) / tolerance(ahead)


def best_lean(late: np.ndarray, ahead: np.ndarray) -> float:
    """Return the shift, in minutes, that minimises ATSE.

    ATSE is a weighted pinball loss, so the best shift is the 25% quantile of
    ``late`` with weights ``1 / tolerance``. Negative means predict earlier.
    """
    order = np.argsort(late)
    weight = np.cumsum(1 / tolerance(ahead[order]))
    share = 1 / (1 + EARLY_WEIGHT)
    return float(late[order][np.searchsorted(weight, share * weight[-1])])


def bins(predicted_ahead: np.ndarray) -> np.ndarray:
    """Return the bin of the minutes ahead the forecast itself shows."""
    return np.digitize(predicted_ahead, AHEAD_EDGES[1:-1])


def lean_by_ahead(train: pd.DataFrame) -> np.ndarray:
    """Learn one lean per bin of predicted minutes ahead."""
    label = bins(train["shown"].to_numpy())
    late, ahead = train["late"].to_numpy(), train["h"].to_numpy()
    return np.array(
        [
            best_lean(late[label == b], ahead[label == b])
            for b in range(len(AHEAD_EDGES) - 1)
        ]
    )


def apply_lean(rows: pd.DataFrame, lean: np.ndarray) -> np.ndarray:
    """Return ``late`` after the lean, never predicting before the present."""
    middle = (AHEAD_EDGES[:-1] + AHEAD_EDGES[1:]) / 2
    shift = np.interp(rows["shown"], middle, lean)
    return np.minimum(rows["late"] - shift, rows["h"]).to_numpy()


def score_folds(points: pd.DataFrame) -> pd.DataFrame:
    """Score every lean on each fold, learned from days at least 1 day earlier."""
    scored = []
    for start in FOLDS:
        ordinary = ~points["service_day"].isin(HOLIDAYS)
        train = points[
            (points["service_day"] < start - pd.Timedelta(days=1)) & ordinary
        ]
        week = points["service_day"].between(start, start + pd.Timedelta(days=6))
        test = points[week & ordinary].copy()
        one = best_lean(train["late"].to_numpy(), train["h"].to_numpy())
        lean = lean_by_ahead(train)
        print(
            start.date(),
            "one lean",
            round(60 * one),
            "s; by minutes ahead",
            (60 * lean).round().astype(int).tolist(),
        )
        test["fold"] = start.date()
        test["late_one"] = np.minimum(test["late"] - one, test["h"])
        test["late_leaned"] = apply_lean(test, lean)
        stop_lean = train.groupby("stop_id")[["late", "h"]].apply(
            lambda g: best_lean(g["late"].to_numpy(), g["h"].to_numpy()) - one
        )
        moved = test["late_leaned"] - test["stop_id"].map(stop_lean).fillna(0)
        test["late_stop"] = np.minimum(moved, test["h"])
        old = test.assign(late=test["late_old"], shown=test["h"] - test["late_old"])
        test["late_old_leaned"] = apply_lean(old, lean)
        scored.append(test)
    return pd.concat(scored, ignore_index=True)


def precision(scored: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """Return the 95% interval of a paired difference for several test lengths."""
    columns = [f"score_{first}", f"score_{second}"]
    daily = scored.groupby("service_day")[columns].sum()
    count = scored.groupby("service_day").size().to_numpy()
    difference = (daily[columns[0]] - daily[columns[1]]).to_numpy()
    reference = scored[columns[1]].mean()
    rng = np.random.default_rng(SEED)
    rows = {}
    for days in (14, 24, 37, 39, 60):
        draw = rng.integers(0, len(daily), (REPS, days))
        change = difference[draw].sum(axis=1) / count[draw].sum(axis=1)
        low, high = np.quantile(change, [0.025, 0.975])
        rows[days] = {
            "change_pct": 100 * (difference.sum() / count.sum()) / reference,
            "half_width_pct": 50 * (high - low) / reference,
        }
    return pd.DataFrame(rows).T.rename_axis("service days")


def large_errors(points: pd.DataFrame) -> pd.DataFrame:
    """Tabulate possible definitions of a very large error."""
    score = atse(points["late"], points["h"])
    size = points["late"].abs()
    rules = {f"over {m} min": size > m for m in (5, 10, 15, 20)}
    limit = tolerance(points["h"])  # the same either way, unlike ATSE
    rules |= {f"over {k} x tolerance": size > k * limit for k in (1.5, 2, 2.5, 3)}
    rows = {}
    for name, hit in rules.items():
        near = points["h"] < 10
        rows[name] = {
            "share_pct": 100 * hit.mean(),
            "share_under_10_min_pct": 100 * hit[near].mean(),
            "share_from_10_min_pct": 100 * hit[~near].mean(),
            "share_of_atse_pct": 100 * score[hit].sum() / score.sum(),
            "bus_late_pct": 100 * (points["late"][hit] > 0).mean(),
            "visits": points["visit"][hit].nunique(),
            "days": points["service_day"][hit].nunique(),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """Print every table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", type=Path, required=True)
    args = parser.parse_args()
    points = pd.read_parquet(args.long)
    points = points[points["departed"]].copy()
    if points["service_day"].max() > pd.Timestamp("2026-11-10"):
        raise RuntimeError("The input reaches into a locked test.")
    points["shown"] = points["h"] - points["late"]  # minutes ahead, as shown
    print(
        f"{len(points)} estimates, ATSE {atse(points['late'], points['h']).mean():.4f}"
    )

    scored = score_folds(points)
    names = ["published", "one", "leaned", "stop", "old", "old_leaned"]
    for name in names:
        late = scored["late" if name == "published" else f"late_{name}"]
        scored[f"score_{name}"] = atse(late, scored["h"])
        scored[f"abs_{name}"] = 60 * late.abs()
    print(
        f"\nsix folds: {len(scored)} estimates, {scored['visit'].nunique()} visits, "
        f"{scored['service_day'].nunique()} days"
    )
    table = pd.DataFrame(
        {
            "atse": [scored[f"score_{n}"].mean() for n in names],
            "mae_s": [scored[f"abs_{n}"].mean() for n in names],
        },
        index=names,
    )
    table["vs_published_pct"] = 100 * (table["atse"] / table["atse"].iloc[0] - 1)
    print(table.round(4).to_string())
    print(
        scored.groupby("fold")[[f"score_{n}" for n in names]]
        .mean()
        .round(3)
        .to_string()
    )
    for pair in (("leaned", "published"), ("leaned", "old_leaned"), ("stop", "leaned")):
        print(f"\n{pair[0]} minus {pair[1]}")
        print(precision(scored, *pair).round(2).to_string())
    print("\nvery large errors, as published, all days")
    print(large_errors(points).round(2).to_string())
    ordered = points.sort_values(["visit", "h"], ascending=[True, False])
    steps = ordered.groupby("visit")[["late", "h"]].diff()
    jump = 60 * steps["late"][(steps["h"] + 1).abs() < 1e-3].abs()
    print(
        f"\njumpiness: {jump.mean():.1f} s per minute, over 60 s: {(jump > 60).mean():.1%}"
    )


if __name__ == "__main__":
    main()
