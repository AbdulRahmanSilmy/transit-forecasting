"""Issue #88: check the harness's first run with separate code.

Four checks, none of which imports the real-time harness:

1. The forecast without live data (P) against the recurring study's saved E018
   forecasts, on every visit both scored in weeks 1-6.
2. Transit BC's estimate, the restarted forecast (R1) and the true arrival for a
   random sample of predictions, worked out one at a time from the raw rows.
   Segment times come from E018's saved forecasts.
3. Every headline ATSE and paired change, from the saved predictions, with a
   standard error over days instead of a bootstrap.
4. The parts of each error add up, and travel times measured from vehicles agree
   with the feed's.

Run from the repository root::

    PYTHONPATH=forecasting conda run -n transit_env python \
        experiments/hwy97_realtime_delays/exploration/issue-88/recompute.py \
        --run RUN_ARTIFACTS --e018 E018_ARTIFACTS --snapshot SNAPSHOT
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.delay_forecast_eval import prepare_origin_visits
from forecasting.dwell_models import StopHoldDwell

EPOCH = pd.Timestamp("2026-01-01")
MODEL = "harmonic_residual_hour_centred"
KEY = ["trip_instance_key", "stop_sequence"]
HOLIDAYS = ["2026-09-30", "2026-10-12"]


def clock(values: pd.Series) -> pd.Series:
    """Return UTC times as seconds since the start of 2026."""
    if values.dt.tz is not None:
        values = values.dt.tz_localize(None)
    return (values - EPOCH).dt.total_seconds()


def check_recurring(rows: pd.DataFrame, e018: Path) -> None:
    """Compare P's arrival times with E018's."""
    saved = pd.read_csv(
        e018 / "predictions.csv.gz",
        usecols=[*KEY, "scheduled_arrival", f"pred_{MODEL}"],
        parse_dates=["scheduled_arrival"],
    )
    saved["theirs"] = clock(saved["scheduled_arrival"]) + saved[f"pred_{MODEL}"]
    # Early in a trip P isn't held to the present, so its first row shows it whole.
    ours = rows.loc[rows["raw_P"].gt(0)].drop_duplicates(KEY)
    ours = ours.assign(ours=ours["time"] + ours["raw_P"])
    both = ours.merge(saved, on=KEY)
    gap = (both["ours"] - both["theirs"]).abs()
    print(f"P against E018: {len(both):,} visits, largest gap {gap.max():.4f} s")


def score(predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Return ATSE scores from seconds."""
    late = (actual - predicted) / 60
    return np.maximum(late, -3 * late) / (1.2 * np.sqrt(actual / 60 + 0.5))


def check_scores(rows: pd.DataFrame) -> None:
    """Recompute the headline scores and paired changes."""
    rows = rows.loc[~rows["service_day"].isin(pd.to_datetime(HOLIDAYS))]
    print(f"\n{len(rows):,} predictions on {rows['service_day'].nunique()} days")
    for version in ("lean", "raw"):
        marks = {
            name: score(rows[f"{version}_{name}"].to_numpy(), rows["actual"].to_numpy())
            for name in ("R0", "P", "R1")
        }
        print(version, {name: round(mark.mean(), 4) for name, mark in marks.items()})
        for name, other in (("R1", "R0"), ("R1", "P"), ("P", "R0")):
            gap = marks[name] - marks[other]
            mean, base = gap.mean(), marks[other].mean()
            days = pd.DataFrame({"d": rows["service_day"].to_numpy(), "gap": gap})
            days = days.groupby("d")["gap"].agg(["sum", "size"])
            left = days["sum"] - mean * days["size"]
            error = np.sqrt((left**2).sum()) / days["size"].sum()
            print(
                f"  {name} vs {other}: {100 * mean / base:+.2f}% "
                f"± {196 * error / base:.2f}"
            )


def check_parts(rows: pd.DataFrame, e018: Path) -> None:
    """Check the parts of each error against the whole, and travel against E018."""
    rows = rows.sort_values(["trip_instance_key", "time", "stop_sequence"])
    together = rows["visit"].diff().eq(1) & rows["time"].diff().eq(0)
    print("\nError growth from one stop to the next, minus holding and travel")
    for name in ("R0", "P", "R1"):
        late = rows["actual"] - rows[f"raw_{name}"]
        parts = rows[f"hold_{name}"].fillna(0) + rows[f"travel_{name}"]
        # A forecast moved up to the present isn't the sum of its parts.
        free = rows[f"raw_{name}"].gt(0) & rows[f"raw_{name}"].shift().gt(0)
        gap = (late.diff() - parts)[together & (free | (name == "R0"))].dropna().abs()
        print(
            f"  {name}: {len(gap):,} rows, {(gap > 0.01).sum()} not the same, "
            f"largest gap {gap.max():.4f} s"
        )
    saved = pd.read_csv(
        e018 / "traversals.csv.gz",
        usecols=[*KEY, "actual_traversal_s", f"trav_{MODEL}"],
    )
    both = rows.loc[rows["travel_P"].notna()].drop_duplicates(KEY).merge(saved, on=KEY)
    measured = both["travel_P"] + both[f"trav_{MODEL}"]
    gap = (measured - both["actual_traversal_s"]).dropna()
    print(
        f"Travel times from vehicles against the feed's: {len(gap):,} visits, "
        f"median gap {gap.median():+.1f} s, median size {gap.abs().median():.1f} s"
    )


def last_before(frame: pd.DataFrame, time: float) -> pd.DataFrame:
    """Return the rows published at or before a time."""
    return frame.loc[clock(frame["feed_timestamp"]) <= time]


def restarted(
    pings: pd.DataFrame,
    stops: pd.DataFrame,
    travel: dict,
    rule: pd.DataFrame,
    time: float,
    target: int,
) -> float:
    """Work out R1 by hand for one bus, minute and stop, in seconds after it."""
    seen = last_before(pings, time).sort_values(["feed_timestamp", "timestamp"])
    newest = seen["timestamp"].cummax()
    seen = seen.loc[seen["timestamp"].gt(newest.shift(1)) | newest.shift(1).isna()]
    when = clock(seen["timestamp"]).to_numpy()
    heading = seen["current_stop_sequence"].to_numpy()
    standing = seen["current_status"].eq(1).to_numpy()
    now = heading[-1] if len(heading) else 1
    first = int(stops.index.min())
    if now <= first:
        stop, leave, moving = first, stops.loc[first, "anchor"], False
    else:
        behind = np.flatnonzero(heading < now)
        entered = behind[-1] + 1 if len(behind) else 0
        leave = (when[entered - 1] + when[entered]) / 2 if entered else when[0]
        stop, moving = int(now) - 1, True
        # Standing at the stop it was heading to: wait there, then carry on.
        at_stop = np.flatnonzero((heading == now) & standing)
        at_stop = at_stop[at_stop >= entered]
        if len(at_stop):
            i = at_stop[0]
            reached = (when[i - 1] + when[i]) / 2 if i else when[0]
            if target <= now:
                return 0.0
            stop = int(now)
            leave = max(reached + hold(stops, rule, stop, reached), time)
    if moving and target <= stop:
        return 0.0
    arrive = np.nan
    while stop < target:
        arrive = leave + travel.get(stop + 1, np.nan)
        arrive = max(arrive, time) if moving else arrive
        stop += 1
        leave = arrive + hold(stops, rule, stop, arrive)
    return max(arrive - time, 0.0)


def hold(stops: pd.DataFrame, rule: pd.DataFrame, stop: int, arrive: float) -> float:
    """Return the holding time at a stop for an arrival time."""
    row = stops.loc[stop]
    planned = row["scheduled_departure"] - row["scheduled_arrival"]
    settings = rule.loc[row["stop_id"]]
    wait = max(settings["c"], settings["h"] - (arrive - row["scheduled_arrival"]))
    return max(wait + planned, 0.0)


def check_by_hand(rows: pd.DataFrame, e018: Path, snapshot: Path, count: int) -> None:
    """Rebuild a random sample of predictions from the raw rows."""
    from forecasting.trip_start_recovery import (
        fill_missing_trip_starts,
        fill_missing_vehicle_trip_starts,
    )

    updates = fill_missing_trip_starts(pd.read_pickle(snapshot / "trip_updates.pkl"))
    pings = fill_missing_vehicle_trip_starts(
        pd.read_pickle(snapshot / "vehicle_updates.pkl"), updates
    )
    prepared = prepare_origin_visits(updates, route_id="97-KEL", direction_id=0)
    visits = prepared.visits.copy()
    visits["stop_id"] = visits["stop_id"].astype(str)
    visits["anchor"] = clock(visits["anchor_time"])
    for name in ("scheduled_arrival", "scheduled_departure"):
        visits[name] = clock(visits[name])
    travel = pd.read_csv(
        e018 / "traversals.csv.gz", usecols=[*KEY, f"trav_{MODEL}"]
    ).set_index(KEY)[f"trav_{MODEL}"]
    for frame in (updates, pings):
        frame["key"] = (
            frame["trip_id"].astype(str)
            + "|"
            + frame["trip_start_timestamp"].astype(str)
        )
    chosen = rows.loc[rows["weeks"].eq("weeks 1-6")].sample(count, random_state=1)
    updates = updates.loc[updates["key"].isin(chosen["trip_instance_key"])]
    pings = pings.loc[pings["key"].isin(chosen["trip_instance_key"])]
    links, gaps = prepared.links, {"R0": [], "R1": []}
    rules = {}
    for row in chosen.itertuples():
        if row.fold not in rules:
            first = pd.Timestamp(
                rows.loc[rows["fold"].eq(row.fold), "service_day"].min()
            )
            start = (first - pd.Timedelta(days=1)).replace(hour=3)
            start = start.tz_localize("America/Vancouver").tz_convert("UTC")
            usable = links["train_exclusion_reason"].eq("included")
            usable &= links["available_at"].lt(start)
            rules[row.fold] = StopHoldDwell().fit(links.loc[usable]).params_
        own = updates.loc[updates["key"].eq(row.trip_instance_key)]
        own = own.loc[own["stop_sequence"].eq(row.stop_sequence)]
        shown = last_before(own, row.time).sort_values(["feed_timestamp", "id"])
        estimate = clock(shown["arrival_time"]).iloc[-1] - row.time
        gaps["R0"].append(abs(estimate - row.raw_R0))
        stops = visits.loc[visits["trip_instance_key"].eq(row.trip_instance_key)]
        try:
            by_hand = restarted(
                pings.loc[pings["key"].eq(row.trip_instance_key)],
                stops.set_index("stop_sequence"),
                travel.loc[row.trip_instance_key].to_dict(),
                rules[row.fold],
                row.time,
                row.stop_sequence,
            )
        except KeyError:  # a segment E018 didn't save, or an unlisted stop
            by_hand = np.nan
        gaps["R1"].append(abs(by_hand - row.raw_R1))
    print(f"\n{count} predictions by hand")
    for name, values in gaps.items():
        values = np.array(values)
        known = np.isfinite(values)
        print(
            f"  {name}: {known.sum()} checked, {(values[known] < 0.01).sum()} the same, "
            f"largest gap {values[known].max():.3f} s"
        )


def main() -> None:
    """Run the three checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--e018", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--count", type=int, default=600)
    args = parser.parse_args()
    rows = pd.read_parquet(args.run / "predictions.parquet")
    late = rows["service_day"].ge("2026-11-26")
    rows["weeks"] = np.where(late, "weeks 7-9", "weeks 1-6")
    check_recurring(rows, args.e018)
    check_scores(rows)
    check_parts(rows, args.e018)
    check_by_hand(rows, args.e018, args.snapshot, args.count)


if __name__ == "__main__":
    main()
