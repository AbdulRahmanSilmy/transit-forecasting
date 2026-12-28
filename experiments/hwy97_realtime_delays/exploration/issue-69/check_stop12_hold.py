"""Do buses that arrive early at a timepoint really wait for the schedule?

The feed reports an on-time (0 s) departure for early buses at stops 3, 6, 10
and 12. This compares that with the first vehicle position that heads for the
next stop, a rough departure time that doesn't come from trip updates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    """Print reported and position-based departure delays of early arrivals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts", type=Path, required=True, help="E018 artifacts folder"
    )
    parser.add_argument(
        "--vehicles",
        type=Path,
        required=True,
        help="Route 97 direction-0 vehicle updates (Parquet, before 2026-11-11)",
    )
    args = parser.parse_args()
    key = ["trip_instance_key", "stop_sequence"]
    links = pd.read_csv(
        args.artifacts / "traversals.csv.gz",
        parse_dates=["calendar_departure"],
        usecols=[*key, "calendar_departure", "actual_traversal_s"],
    )
    visits = pd.read_csv(
        args.artifacts / "predictions.csv.gz",
        parse_dates=["calendar_arrival"],
        usecols=[*key, "calendar_arrival", "truth_delay_seconds"],
    )
    step = links.merge(visits, on=key)
    left = step["calendar_arrival"] + pd.to_timedelta(
        step["truth_delay_seconds"] - step["actual_traversal_s"], unit="s"
    )
    step["reported"] = (left - step["calendar_departure"]).dt.total_seconds()
    step["stop"] = step["stop_sequence"] - 1
    arrival = visits.assign(
        stop=visits["stop_sequence"], arrival_delay=visits["truth_delay_seconds"]
    )
    step = step.merge(
        arrival[["trip_instance_key", "stop", "arrival_delay"]],
        on=["trip_instance_key", "stop"],
    )

    pings = pd.read_parquet(
        args.vehicles,
        columns=[
            "trip_id",
            "trip_start_timestamp",
            "timestamp",
            "current_stop_sequence",
        ],
    )
    assert pings["timestamp"].max() < pd.Timestamp("2026-11-11")
    pings["trip_instance_key"] = (
        pings["trip_id"].astype(str) + "|" + pings["trip_start_timestamp"].astype(str)
    )
    first = (
        pings.groupby(["trip_instance_key", "current_stop_sequence"])["timestamp"]
        .min()
        .rename("heading_on")
        .reset_index()
    )
    first["stop"] = first["current_stop_sequence"] - 1
    step = step.merge(
        first[["trip_instance_key", "stop", "heading_on"]],
        on=["trip_instance_key", "stop"],
    )
    step["position_based"] = (
        step["heading_on"].dt.tz_localize("UTC") - step["calendar_departure"]
    ).dt.total_seconds()
    early = step.loc[
        step["stop"].isin([3, 6, 10, 12])
        & step["arrival_delay"].lt(-30)
        & step["position_based"].abs().lt(3600)
    ]
    table = early.groupby("stop").agg(
        n=("reported", "size"),
        arrival_median=("arrival_delay", "median"),
        reported_median=("reported", "median"),
        position_median=("position_based", "median"),
        position_left_over_30s_early=("position_based", lambda s: np.mean(s < -30)),
    )
    late = step.loc[
        step["stop"].isin([3, 6, 10, 12])
        & step["arrival_delay"].gt(120)
        & step["position_based"].abs().lt(3600)
    ]
    table["late_buses_position_minus_reported"] = (
        (late["position_based"] - late["reported"]).groupby(late["stop"]).median()
    )
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
