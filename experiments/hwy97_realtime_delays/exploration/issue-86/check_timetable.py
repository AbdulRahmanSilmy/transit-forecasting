"""Issue #86: does Route 97's timetable in the proposed locked test match November's?

Compares the scheduled times at every stop, direction 0, of each proposed day
with the same weekday in the week of 2026-11-16. Reads archived static
timetables only, no bus data. Run from the repository root::

    PYTHONPATH=forecasting conda run -n transit_env python \
        experiments/hwy97_realtime_delays/exploration/issue-86/check_timetable.py
"""

import tempfile
from pathlib import Path

import pandas as pd

from forecasting.static_gtfs_archive import get_static_gtfs_as_of

VERSIONS = {  # when the version was live (UTC): the service days to read from it
    "2026-11-10 00:55": pd.date_range("2026-11-16", "2026-11-22"),
    "2026-11-19 06:40": pd.date_range("2026-11-26", "2026-12-06"),
    "2026-12-08 12:00": pd.date_range("2026-12-07", "2027-01-02"),
    "2027-01-01 12:00": pd.date_range("2027-01-03", "2027-02-07"),
}


def trips_by_day(as_of: str, days: pd.DatetimeIndex) -> dict[pd.Timestamp, set]:
    """Return each day's direction-0 trips as tuples of (stop, arrival, departure)."""
    with tempfile.TemporaryDirectory() as cache:
        folder, _ = get_static_gtfs_as_of(
            pd.Timestamp(as_of, tz="UTC"), cache, env_file=".env"
        )
        read = {
            name: pd.read_csv(Path(folder) / f"{name}.txt", dtype=str)
            for name in ("calendar_dates", "trips", "stop_times")
        }
    trips = read["trips"].query("route_id == '97-KEL' and direction_id == '0'")
    times = read["stop_times"].merge(trips[["trip_id"]])
    times["order"] = times["stop_sequence"].astype(int)
    columns = ["stop_id", "arrival_time", "departure_time"]
    pattern = {
        trip: tuple(rows[columns].itertuples(index=False, name=None))
        for trip, rows in times.sort_values("order").groupby("trip_id")
    }
    runs = read["calendar_dates"].query("exception_type == '1'")
    result = {}
    for day in days:
        services = runs.loc[runs["date"] == day.strftime("%Y%m%d"), "service_id"]
        chosen = trips.loc[trips["service_id"].isin(services), "trip_id"]
        result[day] = {pattern[trip] for trip in chosen}
    return result


def main() -> None:
    """Print the days whose trips differ from the same weekday in November."""
    days = {}
    for as_of, wanted in VERSIONS.items():
        days |= trips_by_day(as_of, wanted)
    reference = {day.dayofweek: trips for day, trips in list(days.items())[:7]}
    same = []
    for day, trips in days.items():
        expected = reference[day.dayofweek]
        if trips == expected:
            same.append(day)
        else:
            print(
                f"{day:%Y-%m-%d %a}: {len(trips)} trips, {len(trips & expected)} "
                f"of {len(expected)} the same"
            )
    for name, first, last in (
        ("development", "2026-11-26", "2026-12-19"),
        ("training before the test", "2027-01-04", "2027-01-10"),
        ("locked test", "2027-01-11", "2027-02-07"),
    ):
        span = pd.date_range(first, last)
        print(
            f"{name}: {sum(day in same for day in span)} of {len(span)} days identical"
        )


if __name__ == "__main__":
    main()
