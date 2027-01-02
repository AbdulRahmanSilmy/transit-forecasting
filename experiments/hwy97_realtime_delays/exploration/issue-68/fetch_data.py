"""Issue #68: cache Route 97 realtime rows and planned trip chains for the other scripts.

Reads the R2 archive with the credentials in ``.env``. The realtime window is the
recurring study's development window, which ends before its locked test starts
on 2026-11-11. Run from the repository root; the scripts here run in this order::

    export PYTHONPATH=forecasting
    python fetch_data.py --cache CACHE
    python build_departures.py --cache CACHE
    python compare_rules.py --cache CACHE
    python report_scores.py --cache CACHE
    python figures.py --cache CACHE --session SESSION --figure NAME
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forecasting.r2_archive import archive_uri, connect_r2_archive
from forecasting.static_gtfs_archive import (
    download_archived_static_gtfs,
    get_archived_service_dates,
)

START, END = "2026-09-11 22:14:35", "2026-11-10 22:14:17"
SERVICE_DAYS = ("2026-09-11", "2026-11-10")
COLUMNS = {
    "trip_updates": "id, feed_timestamp, trip_id, trip_start_timestamp, trip_direction_id, "
    "trip_schedule_relationship, stop_sequence, stop_id, schedule_relationship, "
    "arrival_delay, departure_delay, arrival_time, departure_time",
    "vehicle_updates": "id, feed_timestamp, vehicle_id, trip_id, trip_start_timestamp, "
    "trip_direction_id, trip_schedule_relationship, timestamp, position_latitude, "
    "position_longitude, position_speed, current_stop_sequence, stop_id, current_status",
}


def fetch_realtime(cache: Path) -> None:
    """Save both directions of Route 97 from the archive as Parquet."""
    con, bucket = connect_r2_archive(".env")
    con.execute("SET memory_limit = '4GB'")
    days = pd.date_range(START[:10], END[:10])
    for table, columns in COLUMNS.items():
        files = ", ".join(f"'{archive_uri(bucket, table, day.date())}'" for day in days)
        con.execute(
            f"COPY (SELECT {columns} FROM read_parquet([{files}], hive_partitioning = false) "
            f"WHERE trip_route_id = '97-KEL' AND feed_timestamp BETWEEN '{START}' AND '{END}' "
            f"ORDER BY id DESC) TO '{cache / table}.parquet' (FORMAT parquet)"
        )
    con.close()


def seconds(clock: pd.Series) -> pd.Series:
    """GTFS ``HH:MM:SS`` (hours may pass 24) as seconds."""
    return clock.str.split(":", expand=True).astype(int).mul([3600, 60, 1]).sum(axis=1)


def fetch_plan(cache: Path) -> None:
    """Save every planned trip per service date with the previous trip in its block."""
    static = cache / "static_gtfs"
    dates = get_archived_service_dates(*SERVICE_DAYS, static, env_file=".env")
    dates["service_date"] = pd.to_datetime(dates["service_date"])
    trips, stops = [], []
    for digest in dates["content_hash"].unique():
        folder = download_archived_static_gtfs(digest, static, env_file=".env")
        times = pd.read_csv(folder / "stop_times.txt", dtype=str)
        times["stop_sequence"] = times["stop_sequence"].astype(int)
        times = times.sort_values(["trip_id", "stop_sequence"]).groupby("trip_id")
        first, last = times.first(), times.last()
        ends = pd.DataFrame(
            {
                "first_stop": first["stop_id"],
                "start_s": seconds(first["departure_time"]),
                "last_stop": last["stop_id"],
                "end_s": seconds(last["arrival_time"]),
            }
        )
        version = pd.read_csv(folder / "trips.txt", dtype=str)
        version = version.merge(ends, left_on="trip_id", right_index=True)
        trips.append(version.assign(content_hash=digest))
        stops.append(pd.read_csv(folder / "stops.txt", dtype=str))
    names = ["content_hash", "trip_id", "service_id", "route_id", "direction_id"]
    names += ["block_id", "first_stop", "start_s", "last_stop", "end_s"]
    plan = dates.merge(pd.concat(trips)[names], on=["content_hash", "service_id"])
    plan = plan.sort_values(["service_date", "block_id", "start_s"])
    previous = plan.groupby(["service_date", "block_id"])
    for name in (
        "trip_id",
        "route_id",
        "direction_id",
        "start_s",
        "end_s",
        "last_stop",
    ):
        plan[f"prev_{name}"] = previous[name].shift()
    plan.to_parquet(cache / "plan.parquet")
    located = pd.concat(stops)[["stop_id", "stop_name", "stop_lat", "stop_lon"]]
    located.drop_duplicates("stop_id", keep="last").to_parquet(cache / "stops.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    folder = parser.parse_args().cache
    folder.mkdir(parents=True, exist_ok=True)
    fetch_realtime(folder)
    fetch_plan(folder)
