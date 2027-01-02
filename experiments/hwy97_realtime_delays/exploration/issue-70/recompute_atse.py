"""Issue #70: recompute the ATSE numbers without the original scoring code.

Shares only the visits with their arrival and departure times. Estimates are
read with ``merge_asof``, and the metric and the benchmark's limits are typed in
again from ``docs/atse-metric.md``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

LIMITS = [(0, 3, 0.5, 1.5), (3, 6, 1, 2.5), (6, 10, 1, 3.5), (10, 15, 1.5, 4.5)]
TRIP = ["trip_id", "trip_start_timestamp"]


def score(late: pd.Series, ahead: pd.Series) -> float:
    """Return the ATSE of errors in minutes."""
    cost = late.clip(lower=0) + 3 * (-late).clip(lower=0)
    return (cost / (1.2 * (ahead + 0.5) ** 0.5)).mean()


def main() -> None:
    """Print every ATSE number quoted in the write-up."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ratios = [late / early for _, _, early, late in LIMITS]
    print("late / early:", ratios, "mean", sum(ratios) / 4)
    for start, end, early, late in LIMITS:
        allowed = 1.2 * math.sqrt((start + end) / 2 + 0.5)
        print(f"{start}-{end}: {allowed:.1f} / {allowed / 3:.1f} for {late} / {early}")

    visits = pd.read_parquet(args.out / "visits.parquet")
    first = visits[visits["is_first_stop"]]
    left = first["departure_time"].fillna(first["final_departure_time"])
    visits = visits.merge(first[TRIP].assign(left=left), on=TRIP, how="left")
    visits = visits[visits["score_exclusion_reason"].eq("included")]
    visits = visits[visits["option_c"].notna()].reset_index(drop=True)
    visits["visit"] = visits.index
    key = [*TRIP, "stop_sequence"]
    feed = pd.read_parquet(
        args.cache / "trip_updates.parquet",
        columns=["id", "feed_timestamp", "arrival_time", *key],
    ).merge(visits[[*key, "visit"]], on=key)
    feed = feed.sort_values(["feed_timestamp", "id"])
    feed = feed[["feed_timestamp", "visit", "arrival_time"]]

    base = visits[["visit", "option_c", "left"]].assign(
        vehicle=visits["arrival_position"].notna(),
        last=visits["option_c"].dt.floor("60s"),
    )
    steps = pd.DataFrame({"step": range(61)})
    grid = base.merge(steps, how="cross")
    grid["shown"] = grid["last"] - pd.to_timedelta(grid["step"], unit="min")
    grid = grid[grid["shown"] >= grid["left"]]
    grid["ahead"] = (grid["option_c"] - grid["shown"]).dt.total_seconds() / 60
    grid = grid[grid["ahead"].lt(60) & (grid["vehicle"] | grid["ahead"].ge(6))]
    for old in (0, 2):
        read = (grid["shown"] - pd.Timedelta(minutes=old)).rename("read")
        left_side = grid[["visit"]].assign(
            read=read.astype(feed["feed_timestamp"].dtype), row=grid.index
        )
        found = pd.merge_asof(
            left_side.sort_values("read"),
            feed,
            left_on="read",
            right_on="feed_timestamp",
            by="visit",
        ).set_index("row")["arrival_time"]
        grid[f"late{old}"] = (grid["option_c"] - found).dt.total_seconds() / 60
    grid = grid.dropna(subset=["late0", "late2"])
    late, ahead = grid["late0"], grid["ahead"]
    print(f"{len(grid)} points, ATSE {score(late, ahead):.3f}")
    bands = pd.cut(ahead, range(0, 61, 5), right=False)
    print(
        {
            str(k): round(score(late[i], ahead[i]), 2)
            for k, i in bands.groupby(bands, observed=True).groups.items()
        }
    )
    for old in (0, 2):
        tried = {
            s: score(grid[f"late{old}"] - s / 60, ahead) for s in range(-180, 61, 15)
        }
        best = min(tried, key=tried.get)
        print(
            f"{old} min old: {tried[0]:.3f} as published, {tried[best]:.3f} at {best} s"
        )

    near, inside, shares = ahead.lt(15), pd.Series(False, index=grid.index), []
    for start, end, early, limit in LIMITS:
        here = ahead.ge(start) & ahead.lt(end)
        hit = late[here].between(-early - 1e-9, limit + 1e-9)
        inside[here] = hit
        shares.append(hit.mean())
    print(f"benchmark {100 * sum(shares) / 4:.1f}%")
    missed = near & ~inside
    cases = {
        "all errors halve": late / 2,
        "errors inside the windows vanish": late.mask(inside, 0),
        "misses 3 times as big": late.mask(missed, 3 * late),
        "errors past 15 min double": late.where(near, 2 * late),
    }
    for name, changed in cases.items():
        print(f"{name}: {score(changed, ahead):.3f}")
    for share in (0.01, 0.02):  # exact expected value instead of a random draw
        bad = score(pd.Series(30.0, index=late.index), ahead)
        print(
            f"{share:.0%} come 30 min late: {(1 - share) * score(late, ahead) + share * bad:.3f}"
        )


if __name__ == "__main__":
    main()
