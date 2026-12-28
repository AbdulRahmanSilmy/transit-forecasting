"""Issue #68: one row per Route 97 direction-0 departure, linked to the bus's previous trip.

``--cache`` holds ``trip_updates.parquet`` and ``vehicle_updates.parquet`` (Route
97, both directions, feed times 2026-09-11 22:14:35 to 2026-11-10 22:14:17 UTC),
``plan.parquet`` (planned trips per service date with ``block_id`` order, from the
archived static GTFS; see ``fetch_data.py``) and ``stops.parquet``. Writes
``departures.parquet`` and ``first_stop_estimates.parquet`` there.

The locked test starts on service day 2026-11-11 and is not in the cache.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.trip_start_recovery import (
    fill_missing_trip_starts,
    fill_missing_vehicle_trip_starts,
)
from forecasting.vehicle_stop_times import METRES_PER_DEGREE, vehicle_stop_times

FIRST_DAY, LAST_DAY = pd.Timestamp("2026-09-12"), pd.Timestamp("2026-11-09")
OUTAGE = pd.Timestamp("2026-11-01")
UTC_OFFSET = pd.Timedelta(hours=7)  # British Columbia is UTC-7 for the whole window
NEAR_M = 150.0  # a bus this close to the terminal stop has arrived there


def planned_trips(cache: Path, observed: set) -> pd.DataFrame:
    """Planned Route 97 trips with their UTC start and the block's previous trip.

    The archive missed at least one timetable between 2026-09-10 and 2026-10-22,
    so on weekdays in between the feed's trip IDs are not in the version it gives
    (one departure also moved from 16:25 to 16:40). Each such date uses whichever
    of that version and the 2026-10-22/23 one matches more observed trip starts.
    """
    plan = pd.read_parquet(cache / "plan.parquet")
    plan = plan[plan["route_id"].str.startswith("97")]
    days = []
    for day, live in plan.groupby("service_date"):
        if not FIRST_DAY <= day <= LAST_DAY or day == OUTAGE:
            continue
        options = [live]
        if day < pd.Timestamp("2026-10-22") and len(live) > 100:  # a weekday service
            later = pd.Timestamp("2026-10-23" if day.dayofweek == 4 else "2026-10-22")
            options.append(plan[plan["service_date"].eq(later)])
        timed = []
        for option in options:
            option = option.assign(service_date=day)
            for name in ("start_s", "end_s", "prev_start_s", "prev_end_s"):
                moment = day + pd.to_timedelta(option[name], unit="s") + UTC_OFFSET
                option[name.removesuffix("_s") + "_utc"] = moment.astype(
                    "datetime64[us]"
                )
            option["direction"] = option["direction_id"].astype(int)
            timed.append(option)
        score = [
            sum(pair in observed for pair in zip(o["direction"], o["start_utc"]))
            for o in timed
        ]
        days.append(timed[int(np.argmax(score))].assign(version=int(np.argmax(score))))
    return pd.concat(days, ignore_index=True)


def add_start(rows: pd.DataFrame) -> pd.DataFrame:
    """Add ``direction`` and the UTC trip start; drop rows without a start."""
    start = pd.to_datetime(rows["trip_start_timestamp"]) + UTC_OFFSET
    rows = rows.assign(
        direction=rows["trip_direction_id"].astype(int),
        start_utc=start.astype("datetime64[us]"),
    )
    return rows.dropna(subset=["start_utc"])


def load_updates(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both feeds and recover the lost post-midnight trip starts (#36)."""
    updates = pd.read_parquet(cache / "trip_updates.parquet")
    pings = pd.read_parquet(cache / "vehicle_updates.parquet")
    lost = updates.loc[updates["trip_start_timestamp"].isna(), "trip_id"].unique()
    subset = updates["trip_id"].isin(lost)
    filled = fill_missing_trip_starts(updates[subset])
    updates.loc[subset, "trip_start_timestamp"] = filled["trip_start_timestamp"]
    pings = fill_missing_vehicle_trip_starts(pings, updates[subset])
    return add_start(updates), add_start(pings)


def distance_m(latitude, longitude, stop: pd.Series) -> np.ndarray:
    """Straight-line distance to a stop in metres."""
    lat, lon = float(stop["stop_lat"]), float(stop["stop_lon"])
    return METRES_PER_DEGREE * np.hypot(
        latitude - lat, (longitude - lon) * np.cos(np.radians(lat))
    )


def main() -> None:
    """Build and save the tables, printing coverage at each step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    cache = parser.parse_args().cache
    stops = pd.read_parquet(cache / "stops.parquet").set_index("stop_id")
    updates, pings = load_updates(cache)
    journey = ["direction", "start_utc"]
    real = updates[journey].drop_duplicates()
    plan = planned_trips(cache, set(real.itertuples(index=False, name=None)))
    pings = pings.sort_values("timestamp", kind="stable")
    # Two-stop positioning trips have pings but no trip updates; they stay in the
    # bus tracks and out of the journeys.
    served = pings[pings["trip_id"].isin(updates["trip_id"].unique())]

    vehicles = served.groupby(journey).agg(
        vehicle=("vehicle_id", lambda v: v.mode().iloc[0]),
        n_vehicles=("vehicle_id", "nunique"),
        first_ping=("timestamp", "min"),
        last_ping=("timestamp", "max"),
    )
    out = plan[plan["direction_id"].eq("0")].reset_index(drop=True)
    out["prev_direction"] = np.where(
        out["prev_route_id"].str.startswith("97", na=False),
        out["prev_direction_id"].astype(float),
        np.nan,
    )
    out = out.join(vehicles, on=journey)
    out = out.join(
        vehicles.add_prefix("prev_"), on=["prev_direction", "prev_start_utc"]
    )

    outbound = served[served["direction"].eq(0)]
    times = vehicle_stop_times(outbound, journey_columns=journey)
    first = times[times["stop_sequence"].eq(1)].set_index(journey)
    names = [
        "departure_time",
        "departure_status",
        "departure_before",
        "departure_after",
    ]
    out = out.join(first[names], on=journey)
    out["departure_delay_s"] = (
        out["departure_time"] - out["start_utc"]
    ).dt.total_seconds()

    # Terminal arrival: the previous trip's bus first within NEAR_M of the stop where
    # this trip starts, whichever trip its ping is assigned to.
    tracks = {v: g for v, g in pings.groupby("vehicle_id")}
    arrivals = []
    for row in out.itertuples():
        track = tracks.get(row.prev_vehicle)
        if track is None or pd.isna(row.prev_first_ping):
            arrivals.append((pd.NaT, np.nan))
            continue
        halfway = row.prev_start_utc + (row.prev_end_utc - row.prev_start_utc) / 2
        window = track[
            track["timestamp"].between(
                max(halfway, row.prev_first_ping),
                row.prev_end_utc + pd.Timedelta(hours=2),
            )
        ]
        away = distance_m(
            window["position_latitude"].to_numpy(),
            window["position_longitude"].to_numpy(),
            stops.loc[row.first_stop],
        )
        at = np.flatnonzero(away <= NEAR_M)
        if not len(at) or at[0] == 0:
            arrivals.append((pd.NaT, np.nan))
            continue
        moments = window["timestamp"].to_numpy()
        gap = (moments[at[0]] - moments[at[0] - 1]) / np.timedelta64(1, "s")
        arrivals.append((moments[at[0]], gap))
    out["terminal_arrival"] = pd.to_datetime([a for a, _ in arrivals])
    out["terminal_gap_s"] = [g for _, g in arrivals]
    seconds = lambda late, early: (late - early).dt.total_seconds()  # noqa: E731
    out["prev_delay_s"] = seconds(out["terminal_arrival"], out["prev_end_utc"])
    out["layover_left_s"] = seconds(out["start_utc"], out["terminal_arrival"])
    out["planned_layover_s"] = seconds(out["start_utc"], out["prev_end_utc"])
    out["same_vehicle"] = (
        out["vehicle"].eq(out["prev_vehicle"]) & out["vehicle"].notna()
    )

    # The feed's final word on the previous trip's arrival, to check the above.
    final = updates[
        updates["trip_direction_id"].eq(1) & updates["stop_sequence"].eq(14)
    ]
    final = final.sort_values(["feed_timestamp", "id"])
    final = final.drop_duplicates(journey, keep="last").set_index(journey)
    final = final[["arrival_time", "arrival_delay", "feed_timestamp"]]
    out = out.join(
        final.add_prefix("prev_report_"), on=["prev_direction", "prev_start_utc"]
    )

    first_stop = updates[
        updates["trip_direction_id"].eq(0) & updates["stop_sequence"].eq(1)
    ]
    first_stop.to_parquet(cache / "first_stop_estimates.parquet")
    final = first_stop.sort_values(["feed_timestamp", "id"])
    final = final.drop_duplicates(journey, keep="last").set_index(journey)
    final = final[["departure_time", "departure_delay", "feed_timestamp"]]
    out = out.join(final.add_prefix("report_"), on=journey)
    out.to_parquet(cache / "departures.parquet")
    print(
        f"planned departures {len(out):,}, with pings {out['vehicle'].notna().sum():,}"
    )
    print(out["departure_status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
