"""Issue #70: recompute the headline numbers without the original scoring code.

Shares only the list of scored visits and their arrival times. The estimates in
force are read with ``merge_asof`` instead of a search on a combined key, the
thresholds are typed in again, and the best MAE shift is checked against its
closed form, minus the median error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

WINDOWS = {  # minutes from, to: bus early by up to, late by up to (seconds)
    (0, 3): (30, 90),
    (3, 6): (60, 150),
    (6, 10): (60, 210),
    (10, 15): (90, 270),
}


def main() -> None:
    """Print each bucket's best shifts and the cost of tuning for the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    key = ["trip_id", "trip_start_timestamp", "stop_sequence"]
    visits = pd.read_parquet(args.out / "visits.parquet")
    visits = visits[visits["score_exclusion_reason"].eq("included")]
    visits = visits[visits["option_c"].notna()].reset_index(drop=True)
    visits["visit"] = visits.index
    from_vehicle = visits["arrival_position"].notna()

    feed = pd.read_parquet(
        args.cache / "trip_updates.parquet",
        columns=["id", "feed_timestamp", "arrival_time", *key],
    )
    feed = feed.merge(visits[[*key, "visit"]], on=key)
    feed = feed.sort_values(["feed_timestamp", "id"])

    last = visits["option_c"].dt.floor("30s")
    grid = pd.concat(
        [
            pd.DataFrame(
                {
                    "visit": visits["visit"],
                    "shown": last - pd.Timedelta(seconds=30 * step),
                    "arrival": visits["option_c"],
                    "vehicle": from_vehicle,
                }
            )
            for step in range(31)
        ]
    ).sort_values("shown", ignore_index=True)
    dtype = feed["feed_timestamp"].dtype
    grid["shown"] = grid["shown"].astype(dtype)
    feed = feed[["feed_timestamp", "visit", "arrival_time"]]
    ahead = (grid["arrival"] - grid["shown"]).dt.total_seconds() / 60
    late_by_age = {}
    for minutes_old in (0, 2):
        read = grid.assign(
            read=(grid["shown"] - pd.Timedelta(minutes=minutes_old)).astype(dtype)
        )
        found = pd.merge_asof(
            read, feed, left_on="read", right_on="feed_timestamp", by="visit"
        )
        # merge_asof keeps the order of the left table.
        predicted = found["arrival_time"].to_numpy()
        late_by_age[minutes_old] = (grid["arrival"] - predicted).dt.total_seconds()

    def pick(late: pd.Series, start: int, end: int) -> pd.Series:
        """Return one bucket's lateness against the estimate."""
        chosen = ahead.ge(start) & ahead.lt(end) & (grid["vehicle"] | (start >= 6))
        return late[chosen].dropna()

    for minutes_old, shift in ((0, 0), (0, -45), (2, 0), (2, -45)):
        errors, hits = [], []
        for (start, end), (early, late) in WINDOWS.items():
            moved = pick(late_by_age[minutes_old], start, end) - shift
            errors.append(moved.abs().mean())
            hits.append(100 * moved.between(-early, late).mean())
        print(
            f"{minutes_old} min old, shift {shift} s: "
            f"MAE {sum(errors) / 4:.1f} s, accuracy {sum(hits) / 4:.1f}%"
        )

    shifts = range(-300, 301, 15)
    mae, accuracy = {}, {}
    for (start, end), (early, late) in WINDOWS.items():
        values = pick(late_by_age[0], start, end)
        name = f"{start}-{end}"
        mae[name] = {s: (values - s).abs().mean() for s in shifts}
        accuracy[name] = {
            s: 100 * (values - s).between(-early, late).mean() for s in shifts
        }
        print(f"{name}: n={len(values)}, minus median error={values.median():.1f} s")
    mae, accuracy = pd.DataFrame(mae), pd.DataFrame(accuracy)
    mae["overall"], accuracy["overall"] = mae.mean(axis=1), accuracy.mean(axis=1)
    rows = {}
    for name in mae:
        low, high = mae[name].idxmin(), accuracy[name].idxmax()
        rows[name] = {
            "best_shift_mae": low,
            "best_shift_benchmark": high,
            "mae_now": mae.loc[0, name],
            "accuracy_now": accuracy.loc[0, name],
            "mae_lost_pct": 100 * (mae.loc[high, name] / mae.loc[low, name] - 1),
            "points_lost": accuracy.loc[high, name] - accuracy.loc[low, name],
        }
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()
