"""Issue #86: repeat the lean and precision numbers with separate code.

Finds each lean by trying every shift on a 5 s grid instead of solving for a
quantile, scores with its own ATSE, and gets intervals from a t-style standard
error over service days instead of a bootstrap. Same input as
``lean_transit_bc.py``; shares no code with it.
"""

import sys

import numpy as np
import pandas as pd

rows = pd.read_parquet(sys.argv[1]).query("departed")
day = (rows.service_day - pd.Timestamp("2026-09-28")).dt.days.to_numpy()
late, h = 60 * rows.late.to_numpy(), 60 * rows.h.to_numpy()  # seconds
scale = 72 * np.sqrt(h / 60 + 0.5)
shown = h - late
holiday = np.isin(day, [2, 14])  # 30 September and 12 October
cuts = np.array([180, 360, 600, 900, 1200, 1800, 2400])
group = (shown[:, None] >= cuts).sum(axis=1)
centres = np.array([90, 270, 480, 750, 1050, 1500, 2100, 3000])
grid = np.arange(-600, 181, 5)


def score(error, width):
    """Score errors in seconds; negative errors count three times."""
    return (np.maximum(error, 0) + 3 * np.maximum(-error, 0)) / width


published, leaned, days = [], [], []
rng = np.random.default_rng(0)
for week in range(6):
    train = np.flatnonzero((day < 7 * week - 1) & ~holiday)
    found = []
    for g in range(8):
        pick = train[group[train] == g]
        pick = rng.choice(pick, min(len(pick), 30000), replace=False)
        found.append(
            grid[np.argmin([score(late[pick] - s, scale[pick]).mean() for s in grid])]
        )
    test = np.flatnonzero((day >= 7 * week) & (day < 7 * week + 7) & ~holiday)
    shift = np.interp(shown[test], centres, found)
    moved = np.minimum(late[test] - shift, h[test])
    published.append(score(late[test], scale[test]))
    leaned.append(score(moved, scale[test]))
    days.append(day[test])
a, b, d = map(np.concatenate, (published, leaned, days))
print(
    f"published {a.mean():.4f}  leaned {b.mean():.4f}  change {100 * (b.mean() / a.mean() - 1):.1f}%"
)
daily = pd.DataFrame({"d": d, "x": b - a}).groupby("d").x.agg(["sum", "size"])
residual = daily["sum"] - (b - a).mean() * daily["size"]
for n in (37, 60):
    error = residual.std(ddof=1) / daily["size"].mean() / np.sqrt(n)
    print(f"{n} days: half-width {100 * 1.96 * error / a.mean():.2f}% of published")
for name, limit in (("10 min", 600), ("1.5 x tolerance", 1.5 * scale)):
    whole = np.abs(late) > limit
    near, far = h < 600, h >= 3000
    print(
        f"over {name}: {100 * whole.mean():.2f}%, share of ATSE "
        f"{100 * score(late, scale)[whole].sum() / score(late, scale).sum():.1f}%, "
        f"under 10 min ahead {100 * whole[near].mean():.2f}%, "
        f"from 50 min {100 * whole[far].mean():.1f}%"
    )
