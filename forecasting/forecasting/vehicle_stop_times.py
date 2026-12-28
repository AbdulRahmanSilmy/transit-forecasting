"""Measure when buses reached and left each stop from vehicle positions.

The realtime feed reports a vehicle position about every 15 s with the stop it
is heading to (``current_stop_sequence``) and whether it is stopped there. A
stop event therefore happened between two consecutive pings: the last one
before the event and the first one after it. :func:`vehicle_stop_times` finds
those two pings for every arrival and departure and takes their midpoint.
:func:`position_arrival_times` places the arrival between them from the bus's
distance and speed instead, and :func:`combine_arrival_times` falls back to the
feed's final report where vehicles give no arrival.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .road_segment_congestion import _require_columns

STOPPED_AT = 1
OK = "ok"
NOT_REACHED = "not_reached"
NO_PING_BEFORE = "no_ping_before"
CONTRADICTED = "contradicted"
VEHICLE_CHANGED = "vehicle_changed"
SEQUENCE_JUMP = "sequence_jump"
GAP_TOO_LONG = "gap_too_long"
METRES_PER_DEGREE = 111_195.0


def _bracket_events(
    pings: pd.DataFrame,
    progress: np.ndarray,
    targets: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Find the pings either side of the first time progress reaches a stop.

    Parameters
    ----------
    pings : pandas.DataFrame
        Pings sorted by journey code and time, with ``journey``, ``time``,
        ``vehicle`` and ``sequence``.
    progress : numpy.ndarray
        Highest stop sequence at which the event had happened, per ping.
    targets : pandas.DataFrame
        ``journey`` and ``stop_sequence`` of each event to locate.

    Returns
    -------
    dict of str to numpy.ndarray
        ``before`` and ``after`` ping times (NaT where missing) and the
        ``reached``, ``has_before``, ``same_vehicle``, ``contradicted`` and
        ``jumped`` flags.
    """
    journey = pings["journey"].to_numpy()
    times = pings["time"].to_numpy()
    vehicle = pings["vehicle"].to_numpy()
    sequence = pings["sequence"].to_numpy()
    furthest = pd.Series(progress).groupby(journey).cummax().to_numpy()
    # Lowest stop sequence from each ping to the end of the journey.
    lowest_later = pd.Series(sequence[::-1]).groupby(journey[::-1]).cummin().to_numpy()
    lowest_later = lowest_later[::-1]
    # A combined key is ascending across journeys, so one search finds every event.
    width = int(furthest.max()) + 2
    wanted = targets["stop_sequence"].to_numpy()
    after = np.searchsorted(
        journey * width + furthest,
        targets["journey"].to_numpy() * width + wanted,
        side="left",
    )
    inside = np.minimum(after, len(pings) - 1)
    reached = (after < len(pings)) & (journey[inside] == targets["journey"].to_numpy())
    previous = np.maximum(inside - 1, 0)
    has_before = reached & (after > 0) & (journey[previous] == journey[inside])
    # A bus already past the stop must not come back to it; one stopped there may
    # still inch forward.
    past = sequence[inside] > wanted
    missing = np.datetime64("NaT")
    return {
        "before": np.where(has_before, times[previous], missing),
        "after": np.where(reached, times[inside], missing),
        "reached": reached,
        "has_before": has_before,
        "same_vehicle": vehicle[previous] == vehicle[inside],
        "contradicted": reached & (lowest_later[inside] < wanted + past),
        "jumped": (sequence[previous] < wanted) | (sequence[inside] > wanted + 1),
    }


def vehicle_stop_times(
    vehicle_updates: pd.DataFrame,
    *,
    journey_columns: Sequence[str] = ("trip_id", "trip_start_timestamp"),
    time_column: str = "timestamp",
    max_gap_seconds: float = 60.0,
) -> pd.DataFrame:
    """Measure arrival and departure times at each stop from vehicle positions.

    A bus has arrived at stop *k* at its first ping that is stopped at *k* or
    already heading past it, and has departed at its first ping heading past
    *k*. Each event lies between that ping and the one before it, and its time
    is the midpoint of the two. The result is at most half the gap from the
    true event, plus any lag in the feed's own stop status.

    An event keeps its two pings but gets no time when they are too far apart,
    come from different vehicles, when the journey has no earlier ping, when
    the stop sequence jumps over a stop between them (the bus is then often
    kilometres away), or when a later ping shows the bus had not yet reached
    (or left) the stop.

    Parameters
    ----------
    vehicle_updates : pandas.DataFrame
        Vehicle positions with ``journey_columns``, ``time_column``,
        ``vehicle_id``, ``stop_id``, ``current_stop_sequence`` and
        ``current_status`` (1 is stopped at the stop). Any row order. Rows
        missing a journey column, the time or the stop sequence are ignored.
    journey_columns : sequence of str, default ("trip_id", "trip_start_timestamp")
        Columns that identify one dated journey.
    time_column : str, default "timestamp"
        Ping time: ``timestamp`` is when the position was measured, and
        ``feed_timestamp`` when it was published.
    max_gap_seconds : float, default 60.0
        Largest time between the two pings for an event to be measured.

    Returns
    -------
    pandas.DataFrame
        One row per journey and ``stop_sequence``, from the journey's first
        pinged sequence to its last, with:

        - ``stop_id``: as reported by pings at that sequence; missing if the
          bus passed the stop between two pings.
        - ``stopped``: whether any ping was stopped at the stop.
        - ``<event>_before`` and ``<event>_after``: the two ping times, for
          ``arrival`` and ``departure``.
        - ``<event>_gap_seconds``: time between them.
        - ``<event>_status``: ``"ok"``, or why the event has no time:
          ``"not_reached"``, ``"no_ping_before"``, ``"contradicted"``,
          ``"vehicle_changed"``, ``"sequence_jump"`` or ``"gap_too_long"``.
        - ``<event>_time``: midpoint of the two pings, NaT unless ``"ok"``.

    Raises
    ------
    ValueError
        If a required column is missing or ``max_gap_seconds`` is not positive.
    """
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive.")
    keys = list(journey_columns)
    needed = [
        *keys,
        time_column,
        "vehicle_id",
        "stop_id",
        "current_stop_sequence",
        "current_status",
    ]
    _require_columns(vehicle_updates, needed, "vehicle_updates")
    required = [*keys, time_column, "current_stop_sequence"]
    source = vehicle_updates.loc[
        vehicle_updates[required].notna().all(axis=1), list(dict.fromkeys(needed))
    ]
    codes = source.groupby(keys, sort=True).ngroup()
    journeys = source[keys].assign(journey=codes).drop_duplicates("journey")
    journeys = journeys.set_index("journey").sort_index()
    pings = pd.DataFrame(
        {
            "journey": codes.to_numpy(),
            "time": source[time_column].to_numpy(),
            "vehicle": pd.factorize(source["vehicle_id"])[0],
            "sequence": source["current_stop_sequence"].to_numpy(dtype="int64"),
            "stopped": source["current_status"].eq(STOPPED_AT).to_numpy(dtype=bool),
            "stop_id": source["stop_id"].to_numpy(),
        }
    )
    # Naive UTC times keep the array operations below in one datetime dtype.
    pings["time"] = pd.to_datetime(pings["time"], utc=True).dt.tz_localize(None)
    aware = getattr(source[time_column].dt, "tz", None) is not None
    pings = pings.sort_values(["journey", "time"], kind="stable", ignore_index=True)

    spans = pings.groupby("journey")["sequence"].agg(["min", "max"])
    lengths = (spans["max"] - spans["min"] + 1).to_numpy()
    offsets = np.arange(lengths.sum()) - np.repeat(
        np.cumsum(lengths) - lengths, lengths
    )
    result = pd.DataFrame(
        {
            "journey": np.repeat(spans.index.to_numpy(), lengths),
            "stop_sequence": np.repeat(spans["min"].to_numpy(), lengths) + offsets,
        }
    )
    at_stop = pings.groupby(["journey", "sequence"]).agg(
        stop_id=("stop_id", "last"), stopped=("stopped", "any")
    )
    result = result.join(at_stop, on=["journey", "stop_sequence"])
    result["stopped"] = result["stopped"].eq(True)

    sequence = pings["sequence"].to_numpy()
    if len(pings):
        progress = {
            "arrival": sequence - np.where(pings["stopped"], 0, 1),
            "departure": sequence - 1,
        }
        for event, reached in progress.items():
            found = _bracket_events(pings, reached, result)
            before, after = pd.Series(found["before"]), pd.Series(found["after"])
            gap = (after - before).dt.total_seconds()
            status = np.select(
                [
                    ~found["reached"],
                    ~found["has_before"],
                    found["contradicted"],
                    ~found["same_vehicle"],
                    found["jumped"],
                    gap.gt(max_gap_seconds).to_numpy(),
                ],
                [
                    NOT_REACHED,
                    NO_PING_BEFORE,
                    CONTRADICTED,
                    VEHICLE_CHANGED,
                    SEQUENCE_JUMP,
                    GAP_TOO_LONG,
                ],
                default=OK,
            )
            midpoint = (before + (after - before) / 2).where(status == OK)
            for name, times in (
                ("before", before),
                ("after", after),
                ("time", midpoint),
            ):
                result[f"{event}_{name}"] = (
                    times.dt.tz_localize("UTC") if aware else times
                )
            result[f"{event}_gap_seconds"] = gap
            result[f"{event}_status"] = status

    for position, key in enumerate(keys):
        result.insert(position, key, journeys[key].to_numpy()[result["journey"]])
    columns = [*keys, "stop_sequence", "stop_id", "stopped"]
    for event in ("arrival", "departure"):
        columns += [
            f"{event}_{name}"
            for name in ("time", "before", "after", "gap_seconds", "status")
        ]
    return result.reindex(columns=columns)


def position_arrival_times(
    stop_times: pd.DataFrame,
    vehicle_updates: pd.DataFrame,
    stops: pd.DataFrame,
    *,
    journey_columns: Sequence[str] = ("trip_id", "trip_start_timestamp"),
    braking: float = 1.0,
    max_distance_m: float = 300.0,
) -> pd.Series:
    """Place each arrival between its two pings from the bus's distance and speed.

    The midpoint of the pings is early for a bus that stops, because it is
    usually still about 100 m away at the first of them. Here a bus that stops
    keeps its last speed and then brakes to the stop, and one that passes is
    interpolated by distance. The result always stays between the two pings. A
    bus at 3 m/s or less at the first ping is queueing, so its speed says
    little and the midpoint is kept.

    Distances are straight lines, which is accurate enough over the last few
    hundred metres.

    Parameters
    ----------
    stop_times : pandas.DataFrame
        Result of :func:`vehicle_stop_times` with ``time_column="timestamp"``.
    vehicle_updates : pandas.DataFrame
        The pings it was made from, with ``timestamp``, ``position_latitude``,
        ``position_longitude`` (degrees) and ``position_speed`` (m/s).
    stops : pandas.DataFrame
        Static GTFS stops with ``stop_id``, ``stop_lat`` and ``stop_lon``.
    journey_columns : sequence of str, default ("trip_id", "trip_start_timestamp")
        Columns that identify one dated journey.
    braking : float, default 1.0
        Assumed braking rate in m/s².
    max_distance_m : float, default 300.0
        An arrival whose two pings are both further than this from the stop
        gets no time.

    Returns
    -------
    pandas.Series
        Arrival times aligned with ``stop_times``. NaT where ``arrival_time``
        is missing, a position or stop is unknown, or no ping is near the stop.

    Raises
    ------
    ValueError
        If a required column is missing or ``braking`` is not positive.
    """
    if braking <= 0:
        raise ValueError("braking must be positive.")
    keys = [*journey_columns, "timestamp"]
    position = ["position_latitude", "position_longitude", "position_speed"]
    _require_columns(vehicle_updates, (*keys, *position), "vehicle_updates")
    _require_columns(stops, ("stop_id", "stop_lat", "stop_lon"), "stops")
    pings = vehicle_updates[[*keys, *position]].drop_duplicates(keys)
    located = stops.drop_duplicates("stop_id").set_index("stop_id")
    latitude = stop_times["stop_id"].map(located["stop_lat"]).to_numpy(float)
    longitude = stop_times["stop_id"].map(located["stop_lon"]).to_numpy(float)
    distance, speed = {}, {}
    for side in ("before", "after"):
        wanted = stop_times[list(journey_columns)].assign(
            timestamp=stop_times[f"arrival_{side}"].to_numpy()
        )
        found = wanted.merge(pings, on=keys, how="left")
        north = found["position_latitude"].to_numpy(float) - latitude
        east = found["position_longitude"].to_numpy(float) - longitude
        distance[side] = METRES_PER_DEGREE * np.hypot(
            north, east * np.cos(np.radians(latitude))
        )
        speed[side] = found["position_speed"].to_numpy(float)
    gap = stop_times["arrival_gap_seconds"].to_numpy(float)
    approach = np.maximum(speed["before"], 0.1)
    remaining = np.maximum(distance["before"] - distance["after"], 0.0)
    braking_distance = approach**2 / (2 * braking)
    stopping = np.where(
        remaining > braking_distance,
        (remaining - braking_distance) / approach + approach / braking,
        2 * remaining / approach,
    )
    total = np.maximum(distance["before"] + distance["after"], 0.1)
    stopped = stop_times["stopped"].to_numpy(bool)
    offset = np.where(stopped, stopping, gap * distance["before"] / total)
    offset = np.where(stopped & (speed["before"] <= 3), gap / 2, offset)
    offset = pd.Series(np.clip(offset, 0, gap), index=stop_times.index)
    near = np.minimum(distance["before"], distance["after"]) <= max_distance_m
    times = stop_times["arrival_before"] + pd.to_timedelta(offset.round(3), unit="s")
    return times.where(stop_times["arrival_time"].notna() & near)


def combine_arrival_times(
    vehicle_time: pd.Series,
    report_time: pd.Series,
    report_published: pd.Series,
    *,
    max_report_age_minutes: float = 5.0,
) -> pd.DataFrame:
    """Use the vehicle-based arrival, or a fresh final report where there is none.

    Parameters
    ----------
    vehicle_time : pandas.Series
        Arrival measured from vehicle positions; NaT where not available.
    report_time : pandas.Series
        Arrival in the visit's final trip update, on the same index.
    report_published : pandas.Series
        When that final trip update was published, on the same index.
    max_report_age_minutes : float, default 5.0
        A report published longer than this before the arrival it gives is an
        old prediction and is not used.

    Returns
    -------
    pandas.DataFrame
        ``time`` (NaT where neither source is usable) and ``source``:
        ``"vehicle"``, ``"report"`` or ``"none"``.
    """
    age = report_time - report_published
    fresh = report_time.notna() & age.le(pd.Timedelta(minutes=max_report_age_minutes))
    measured = vehicle_time.notna()
    source = np.select([measured, fresh], ["vehicle", "report"], default="none")
    return pd.DataFrame(
        {
            "time": vehicle_time.where(measured, report_time.where(fresh)),
            "source": source,
        },
        index=vehicle_time.index,
    )
