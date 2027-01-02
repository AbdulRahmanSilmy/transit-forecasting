"""How much do DriveBC incidents matter to Route 97 direction-0 forecasts? (#66)

Prints four tables: each incident's effect and timing, service during the
2026-09-22 bridge closure, the most incidents could explain of the recurring
forecast's error, and how many large slowdowns have an incident nearby::

    conda run -n transit_env python analyse.py --cache CACHE --artifacts E018

``CACHE`` holds the output of ``prepare.py``; ``E018`` is the recurring study's
E018 artifacts folder (saved forecasts for 2026-09-28 to 11-08).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "harmonic_residual_hour_centred"
HOLIDAYS = pd.to_datetime(["2026-09-30", "2026-10-12"])
KEY = ["trip_instance_key", "stop_sequence"]
WINDOW = pd.Timedelta(minutes=60)
SLOWED_S = 180
# Link (named by its downstream stop) holding each incident, from its location.
INCIDENT_LINK = {
    "RIDE-102500": 8,
    "RIDE-102620": 6,
    "RIDE-102885": 6,
    "RIDE-102902": 6,
    "RIDE-103169": 6,
    "RIDE-103342": 11,
    "RIDE-104027": 11,
    "RIDE-104337": 6,
}
LINK_METRES = {6: (9772, 14595), 8: (15424, 16506), 11: (19022, 20500)}


def load_events() -> pd.DataFrame:
    """Read the saved incidents with local report times."""
    events = pd.read_csv(Path(__file__).with_name("drivebc_incidents.csv"))
    for column in ("created", "last_update"):
        events[column] = (
            pd.to_datetime(events[column], utc=True)
            .dt.tz_convert("America/Vancouver")
            .dt.tz_localize(None)
        )
    events["link"] = events["id"].map(INCIDENT_LINK)
    return events


def usual_by_time(
    values: np.ndarray, when: pd.DatetimeIndex, half_width_h: float
) -> np.ndarray:
    """Median of other days' values near the same time of day and day type."""
    hour = np.asarray(when.hour + when.minute / 60)
    day = np.asarray(when.normalize())
    off = np.asarray(when.dayofweek >= 5) | np.isin(day, HOLIDAYS)
    values = values.reshape(len(values), -1)
    result = np.full(values.shape, np.nan)
    for row in range(len(values)):
        near = (
            (np.abs(hour - hour[row]) <= half_width_h)
            & (off == off[row])
            & (day != day[row])
        )
        if near.sum() >= 5:
            result[row] = np.nanmedian(values[near], axis=0)
    return result


def add_excess(links: pd.DataFrame, artifacts: Path) -> pd.DataFrame:
    """Add seconds over the usual time and over the recurring forecast."""
    links = links.reset_index(drop=True)
    for _, group in links.groupby("stop_sequence"):
        links.loc[group.index, "usual_s"] = usual_by_time(
            group["traversal_seconds"].to_numpy(float),
            pd.DatetimeIndex(group["enter"]),
            0.75,
        )[:, 0]
    saved = pd.read_csv(
        artifacts / "traversals.csv.gz", usecols=[*KEY, f"trav_{MODEL}"]
    ).rename(columns={f"trav_{MODEL}": "forecast_s"})
    links = links.merge(saved, on=KEY, how="left")
    links["over_usual_s"] = links["traversal_seconds"] - links["usual_s"]
    links["over_forecast_s"] = links["traversal_seconds"] - links["forecast_s"]
    return links


def fell_behind(positions: pd.DataFrame, link: int) -> pd.DataFrame:
    """Time each bus was first 2 and 3 min behind the usual time to its position.

    The clock starts at the last ping within 60 m after the upstream stop, so
    this uses only what was known at that moment.
    """
    low, high = LINK_METRES[link][0] + 60, LINK_METRES[link][1]
    grid = np.arange(low, high, 100)
    near = positions[positions["metres"].between(low - 250, high + 100)]
    near = near.sort_values(["key", "time"])
    buses = []
    for key, bus in near.groupby("key"):
        metres = bus["metres"].cummax().to_numpy()
        clock = bus["time"].to_numpy("datetime64[ms]").astype("int64") / 1000
        if len(metres) < 4 or metres[0] > low + 100 or metres[-1] < high - 300:
            continue
        begin = max(np.searchsorted(metres, low, side="right") - 1, 0)
        reach = np.searchsorted(metres, grid)
        reached = reach < len(metres)
        elapsed = np.where(
            reached, clock[np.minimum(reach, len(clock) - 1)] - clock[begin], np.nan
        )
        buses.append((key, clock[begin], metres[begin:], clock[begin:], elapsed))
    when = pd.to_datetime([bus[1] for bus in buses], unit="s")
    usual = usual_by_time(np.array([bus[4] for bus in buses]), when, 1.0)
    rows = []
    for (key, begin, metres, clock, _), typical in zip(buses, usual, strict=True):
        inside = metres < high - 100
        late = clock[inside] - begin - np.interp(metres[inside], grid, typical)
        row = {"key": key, "enter": pd.to_datetime(begin, unit="s")}
        for minutes in (2, 3):
            hit = np.flatnonzero(late >= 60 * minutes)
            row[f"behind_{minutes}"] = (
                pd.to_datetime(clock[inside][hit[0]], unit="s") if len(hit) else pd.NaT
            )
        rows.append(row)
    return pd.DataFrame(rows)


def incident_cases(
    events: pd.DataFrame, links: pd.DataFrame, positions: pd.DataFrame
) -> pd.DataFrame:
    """One row per incident: buses slowed, worst excess, and who saw it first."""
    behind = {link: fell_behind(positions, link) for link in LINK_METRES}
    rows = []
    for event in events.itertuples():
        near = links[
            links["stop_sequence"].eq(event.link)
            & links["finish"].ge(event.created - WINDOW)
            & links["enter"].le(event.last_update + WINDOW)
        ]
        slowed = near[near["over_usual_s"].ge(SLOWED_S)].sort_values("enter")
        row = {
            "id": event.id,
            "created": event.created,
            "minutes_open": (event.last_update - event.created).total_seconds() / 60,
            "direction": event.direction,
            "buses": len(near),
            "slowed": len(slowed),
            "worst_over_usual_min": near["over_usual_s"].max() / 60,
            "worst_over_forecast_min": near["over_forecast_s"].max() / 60,
        }
        passes = behind[event.link]
        for minutes in (2, 3):
            seen = passes.loc[
                passes["key"].isin(slowed["trip_instance_key"])
                & passes[f"behind_{minutes}"].ge(event.created - WINDOW),
                f"behind_{minutes}",
            ].min()
            row[f"bus_minus_drivebc_min_{minutes}"] = (
                seen - event.created
            ).total_seconds() / 60
        rows.append(row)
    return pd.DataFrame(rows)


def load_visits(artifacts: Path) -> pd.DataFrame:
    """Read the saved forecasts' scored visits, without holidays."""
    visits = pd.read_csv(
        artifacts / "predictions.csv.gz", parse_dates=["calendar_arrival"]
    )
    assert visits["service_day"].max() <= "2026-11-08"
    visits["service_day"] = pd.to_datetime(visits["service_day"])
    visits = visits[~visits["service_day"].isin(HOLIDAYS)].reset_index(drop=True)
    truth = visits["truth_delay_seconds"]
    visits["arrive"] = visits["calendar_arrival"].dt.tz_convert(
        "America/Vancouver"
    ).dt.tz_localize(None) + pd.to_timedelta(truth, unit="s")
    visits["error"] = (truth - visits[f"pred_{MODEL}"]).abs()
    visits["error_from_departure"] = (truth - visits[f"anchor_free_pred_{MODEL}"]).abs()
    return visits


def mark_incident_trips(
    visits: pd.DataFrame, events: pd.DataFrame, pad: pd.Timedelta = WINDOW
) -> pd.DataFrame:
    """Flag trips on the road within ``pad`` of an incident, anywhere on route."""
    visits = visits.assign(incident="", after_report=False)
    span = visits.groupby("trip_instance_key")["arrive"].agg(["min", "max"])
    for event in events[events["created"].ge("2026-09-28")].itertuples():
        trips = span.index[
            span["max"].ge(event.created - pad)
            & span["min"].le(event.last_update + pad)
        ]
        hit = visits["trip_instance_key"].isin(trips)
        visits.loc[hit, "incident"] = event.id
        visits.loc[hit & visits["arrive"].ge(event.created), "after_report"] = True
    return visits


def error_share(visits: pd.DataFrame, column: str, skip_day: str | None = None) -> dict:
    """Share of all absolute error on incident trips, and the part above typical.

    Typical is the mean error of other trips at the same stop. The interval
    resamples service days.
    """
    if skip_day:
        visits = visits[visits["service_day"].ne(pd.Timestamp(skip_day))]
    hit = visits["incident"].ne("")
    typical = visits[~hit].groupby("stop_sequence")[column].mean()
    above = (visits[column] - visits["stop_sequence"].map(typical)).where(hit, 0)
    parts = pd.DataFrame(
        {
            "day": visits["service_day"],
            "all": visits[column],
            "on": visits[column].where(hit, 0),
            "above": above,
            "above_after_report": above.where(visits["after_report"], 0),
        }
    )
    days = parts.groupby("day").sum().to_numpy()
    draws = np.random.default_rng(42).multinomial(
        len(days), np.full(len(days), 1 / len(days)), size=2000
    )
    share = 100 * (draws @ days)[:, 2] / (draws @ days)[:, 0]
    total = days.sum(0)
    return {
        "visits_%": 100 * hit.mean(),
        "all_error_on_these_trips_%": 100 * total[1] / total[0],
        "above_typical_%": 100 * total[2] / total[0],
        "ci_low": np.percentile(share, 2.5),
        "ci_high": np.percentile(share, 97.5),
        "above_typical_after_report_%": 100 * total[3] / total[0],
    }


def large_slowdowns(links: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Count traversals far over forecast, and those near any incident."""
    scored = links[
        links["over_forecast_s"].notna() & ~links["service_day"].isin(HOLIDAYS)
    ]
    near = pd.Series(False, index=scored.index)
    for event in events.itertuples():
        near |= scored["finish"].ge(event.created - WINDOW) & scored["enter"].le(
            event.last_update + WINDOW
        )
    rows = []
    for minutes in (3, 5, 10):
        big = scored["over_forecast_s"].ge(60 * minutes)
        rows.append(
            {
                "over_forecast_min": minutes,
                "traversals": big.sum(),
                "days": scored.loc[big, "service_day"].nunique(),
                "near_incident": (big & near).sum(),
            }
        )
    return pd.DataFrame(rows)


def morning_service(service: pd.DataFrame) -> pd.DataFrame:
    """Trips due out 05:40-09:20 that served every stop, per weekday."""
    start = service["trip_instance_key"].str[-8:-3]
    day = service["service_day"]
    rows = service[
        start.between("05:40", "09:20")
        & day.dt.dayofweek.lt(5)
        & ~day.isin(HOLIDAYS)
        & day.between("2026-09-14", "2026-10-02")
    ].assign(start=start)
    rows["served"] = (
        ~rows["untracked_journey"].fillna(False).astype(bool)
        & ~rows["final_schedule_relationship"].isin([1, 2])
        & ~rows["final_trip_schedule_relationship"].isin([3, 7])
    )
    stops = (
        rows[rows["served"]]
        .groupby(["service_day", "start"])["stop_sequence"]
        .nunique()
    )
    return pd.DataFrame(
        {
            "starts": rows.groupby("service_day")["start"].nunique(),
            "all_stops_served": stops.ge(13).groupby("service_day").sum(),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    incidents = load_events()
    excess = add_excess(pd.read_parquet(args.cache / "links.parquet"), args.artifacts)
    excess.to_parquet(args.cache / "excess.parquet")
    pings = pd.read_parquet(args.cache / "positions.parquet")
    print(incident_cases(incidents, excess, pings).round(1).to_string(), "\n")
    print(morning_service(pd.read_parquet(args.cache / "service.parquet")), "\n")
    scored_visits = load_visits(args.artifacts)
    marked = mark_incident_trips(scored_visits, incidents)
    print("MAE", marked[["error", "error_from_departure"]].mean().round(1).to_dict())
    print(
        marked[marked["incident"].ne("")]
        .groupby("incident")["error"]
        .agg(["size", "mean"])
    )
    table = {
        "from first estimate": error_share(marked, "error"),
        "from departure": error_share(marked, "error_from_departure"),
        "from departure, no Oct 26": error_share(
            marked, "error_from_departure", "2026-10-26"
        ),
    }
    for minutes in (30, 90):
        wider = mark_incident_trips(
            scored_visits, incidents, pd.Timedelta(minutes=minutes)
        )
        table[f"from departure, {minutes} min window"] = error_share(
            wider, "error_from_departure"
        )
    print(pd.DataFrame(table).T.round(2).to_string(), "\n")
    print(large_slowdowns(excess, incidents).to_string())
