"""Issue #68: score simple first-stop departure forecasts made before departure.

Methods, at 60, 30, 15 and 5 min before the scheduled departure:

- ``transit_bc``: Transit BC's latest published first-stop delay at that time.
- ``on_time``: 0 s.
- ``constant``: ``c``, the median departure delay on earlier service days.
- ``rule``: the later of ``c`` and arrival + ``m`` - scheduled departure.
- ``rule_from_schedule``: the same with 0 s in place of ``c`` (the ticket's wording).
- ``rule_known_arrival``: ``rule`` given the arrival that later happened. This is a
  ceiling, not a forecast.

The arrival is the one the previous trip's bus has made by then. If it has not
arrived, it is the planned arrival plus the trip's current delay, and not before now.
``m`` minimises ``rule_known_arrival``'s absolute error on earlier service days.
Scored weeks are the recurring study's development weeks, with no locked-test days.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from build_departures import load_updates

from forecasting.vehicle_stop_times import vehicle_stop_times

FOLDS = pd.to_datetime(
    [
        "2026-09-28",
        "2026-10-05",
        "2026-10-12",
        "2026-10-19",
        "2026-10-26",
        "2026-11-02",
        "2026-11-10",
    ]
)
CURVE = [90, 75, 60, 50, 40, 30, 25, 20, 15, 10, 5, 2, 0]
LAG = pd.Timedelta(seconds=10)  # a position is published 3 to 8 s after it is measured
JOURNEY = ["direction", "start_utc"]


def previous_trip_progress(cache: Path) -> pd.DataFrame:
    """When each direction-1 bus was seen leaving each stop, and its delay there."""
    updates, pings = load_updates(cache)
    updates = updates[updates["direction"].eq(1)]
    pings = pings[
        pings["direction"].eq(1) & pings["trip_id"].isin(updates["trip_id"].unique())
    ]
    schedule = updates.sort_values(["feed_timestamp", "id"]).drop_duplicates(
        [*JOURNEY, "stop_sequence"], keep="first"
    )
    for event in ("arrival", "departure"):
        delay = pd.to_timedelta(schedule[f"{event}_delay"], unit="s")
        schedule[f"scheduled_{event}"] = schedule[f"{event}_time"] - delay
    schedule = schedule.set_index([*JOURNEY, "stop_sequence"])
    times = vehicle_stop_times(pings, journey_columns=JOURNEY)
    # Direction-1 pings often step back a stop near stop 12 (25% of trips), and some
    # gaps are long. The bus has still been seen past the stop, so keep both.
    times = times[
        times["departure_status"].isin(["ok", "contradicted", "gap_too_long"])
    ]
    times = times.join(
        schedule[["scheduled_arrival", "scheduled_departure"]],
        on=[*JOURNEY, "stop_sequence"],
    )
    following = schedule["scheduled_arrival"].rename("next_arrival").reset_index()
    following["stop_sequence"] -= 1
    times = times.merge(following, on=[*JOURNEY, "stop_sequence"], how="left")
    times["delay"] = (
        times["departure_after"] - times["scheduled_departure"]
    ).dt.total_seconds()
    times["seen"] = times["departure_after"] + LAG
    return times.dropna(subset=["delay"])[
        ["start_utc", "seen", "delay", "next_arrival"]
    ]


def latest(
    rows: pd.DataFrame, table: pd.DataFrame, on: str, left_by: str
) -> pd.DataFrame:
    """Latest ``table`` row at or before each row's ``now`` for the same trip start."""
    left = rows[["row", "now", left_by]].dropna().sort_values("now")
    left["now"] = left["now"].astype("datetime64[us]")
    right = table.assign(**{on: table[on].astype("datetime64[us]")}).sort_values(on)
    found = pd.merge_asof(
        left, right, left_on="now", right_on=on, left_by=left_by, right_by="start_utc"
    )
    return found.set_index("row").reindex(rows["row"])


def predict(
    rows: pd.DataFrame, arrival_slack: pd.Series, base, turnaround
) -> np.ndarray:
    """The later of ``base`` and arrival + turnaround, as a delay in seconds."""
    ready = (turnaround - arrival_slack).to_numpy(float)
    return np.fmax(np.broadcast_to(base, len(rows)).astype(float), ready)


def fit(train: pd.DataFrame) -> tuple[float, float]:
    """Learn the typical delay and the turnaround time in seconds."""
    typical = float(train["departure_delay_s"].median())
    grid = np.arange(0, 481, 10)
    error = [
        np.abs(
            predict(train, train["layover_left_s"], typical, m)
            - train["departure_delay_s"]
        ).mean()
        for m in grid
    ]
    return typical, float(grid[int(np.argmin(error))])


def main() -> None:
    """Build and save every forecast; ``report_scores.py`` summarises them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    cache = parser.parse_args().cache
    departures = pd.read_parquet(cache / "departures.parquet")
    departures["truth"] = departures["departure_delay_s"].where(
        departures["departure_status"].eq("ok")
    )
    measured = departures[departures["truth"].notna()].reset_index(drop=True)
    progress = previous_trip_progress(cache)
    estimates = pd.read_parquet(cache / "first_stop_estimates.parquet")
    estimates = estimates[["start_utc", "feed_timestamp", "id", "departure_delay"]]
    estimates = estimates.sort_values(["feed_timestamp", "id"])
    estimates = estimates.drop_duplicates(["start_utc", "feed_timestamp"], keep="last")

    parts = []
    for start, end in zip(FOLDS[:-1], FOLDS[1:]):
        c, m = fit(measured[measured["service_date"] < start])
        parts.append(
            measured[
                measured["service_date"].between(start, end, inclusive="left")
            ].assign(fold=start, c=c, m=m)
        )
        print(
            f"{start:%Y-%m-%d}: trained on {(measured['service_date'] < start).sum()}, c = {c:.0f} s, m = {m:.0f} s"
        )
    scored = pd.concat(parts, ignore_index=True)
    scored["row"] = scored.index
    tables = []
    for lead in CURVE:
        rows = scored.assign(
            lead=lead, now=scored["start_utc"] - pd.Timedelta(minutes=lead)
        )
        feed = latest(rows, estimates, "feed_timestamp", "start_utc")
        bus = latest(rows, progress, "seen", "prev_start_utc")
        rows["transit_bc"] = feed["departure_delay"].fillna(0).to_numpy(float)
        late = pd.Series(bus["delay"].to_numpy(float)).fillna(0)
        overdue = (
            rows["now"] - pd.Series(bus["next_arrival"].to_numpy())
        ).dt.total_seconds()
        expected = rows["prev_end_utc"] + pd.to_timedelta(
            np.fmax(late, overdue), unit="s"
        )
        expected = expected.where(
            expected.isna() | (expected > rows["now"]), rows["now"]
        )
        arrived = rows["terminal_arrival"] + LAG <= rows["now"]
        no_link = rows[
            "prev_vehicle"
        ].isna()  # no trackable Route 97 trip before this one
        arrival = rows["terminal_arrival"].where(arrived, expected).mask(no_link)
        rows["state"] = np.select(
            [no_link, arrived, bus["delay"].notna().to_numpy()],
            ["no link", "arrived", "running"],
            "not started",
        )
        slack = (rows["start_utc"] - arrival).dt.total_seconds()
        rows["on_time"] = 0.0
        rows["constant"] = rows["c"]
        rows["rule"] = predict(rows, slack, rows["c"], rows["m"])
        rows["rule_from_schedule"] = predict(rows, slack, 0.0, rows["m"])
        rows["rule_known_arrival"] = predict(
            rows, rows["layover_left_s"], rows["c"], rows["m"]
        )
        tables.append(rows)
    pd.concat(tables, ignore_index=True).to_parquet(cache / "forecasts.parquet")


if __name__ == "__main__":
    main()
