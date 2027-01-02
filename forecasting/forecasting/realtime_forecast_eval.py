"""Real-time arrival forecasting harness: every forecast scored minute by minute.

This module is the verifier for ``experiments/hwy97_realtime_delays``; see that
study's ``RESEARCH.md`` for what is measured and why, and ``HARNESS.md`` for the
rules this code follows. It measures when each bus really arrived, rebuilds what
the feed had published by each whole minute, hands only that to the models, and
scores every method on identical predictions.

Times are seconds since 2026-01-01 00:00 UTC unless a name says otherwise.
Predictions and actual arrivals are seconds after the minute ``t`` at which the
prediction is made, so an actual arrival is also the time ahead.
"""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from .delay_forecast_eval import prepare_origin_visits
from .dwell_models import DWELL_REQUEST_COLUMNS, DwellModel, make_dwell_model
from .traversal_models import make_traversal_model
from .vehicle_stop_times import (
    STOPPED_AT,
    combine_arrival_times,
    position_arrival_times,
    vehicle_stop_times,
)

EPOCH = pd.Timestamp("2026-01-01")
JOURNEY_COLUMNS = ["trip_id", "trip_start_timestamp"]
REQUEST_COLUMNS = ("segment_key", "from_stop_id", "to_stop_id", "scheduled_departure")
TRANSIT_BC, RECURRING, RESTARTED = "R0", "P", "R1"
BENCHMARK_EDGES = (0, 180, 360, 600, 900)
BENCHMARK_EARLY = np.array([30.0, 60.0, 60.0, 90.0])
BENCHMARK_LATE = np.array([90.0, 150.0, 210.0, 270.0])
RANGE_LEVELS = (0.1, 0.25, 0.75, 0.9)
SLOWDOWN_BUSES = 3
FUTURE_SAMPLES = 200
FUTURE_TOLERANCE_SECONDS = 0.01
MIN_COMPLETE_SHARE = 0.99
# One number per (group, second) pair, so one sorted search covers every group.
KEY_WIDTH = 10**9
# Arrival reasons the recurring study gives that depend on its own truth rule.
REPORT_RULES = (
    "included",
    "stale_final_report",
    "missing_final_arrival",
    "unfinished_arrival",
    "nonpositive_lead",
)


# --------------------------------------------------------------------- config
@dataclass(frozen=True)
class DataWindow:
    """One archive load and the service days kept from it.

    Attributes
    ----------
    dataset_id : str
        Snapshot name.
    archive_start, archive_end : str
        Inclusive UTC bounds of the load.
    first_day, last_day : datetime.date
        Inclusive service days kept. Everything else is dropped.
    """

    dataset_id: str
    archive_start: str
    archive_end: str
    first_day: date
    last_day: date


@dataclass(frozen=True)
class DayRange:
    """An inclusive range of service days, optionally owned by a study."""

    first_day: date
    last_day: date
    study: str = ""

    def contains(self, days: pd.Series) -> pd.Series:
        """Return whether each naive midnight timestamp is in the range."""
        return days.between(pd.Timestamp(self.first_day), pd.Timestamp(self.last_day))


@dataclass(frozen=True)
class RealtimeConfig:
    """Study definitions read from ``config.json``; names match its keys."""

    study: str
    route_id: str
    direction_id: int
    timezone: str
    service_day_start_hour: int
    calendar_clock: str
    recurring_model: str
    recurring_dwell: str
    dev_windows: tuple[DataWindow, ...]
    folds: tuple[DayRange, ...]
    embargo_days: int
    test_window: DataWindow
    test_folds: tuple[DayRange, ...]
    min_usable_test_days: int
    locked_days: tuple[DayRange, ...]
    holidays: tuple[date, ...]
    sample_seconds: int
    max_minutes_ahead: int
    report_fallback_from_minutes: float
    max_report_age_minutes: float
    atse: Mapping[str, float]
    lean_edges_minutes: tuple[float, ...]
    report_edges_minutes: tuple[float, ...]
    large_error_tolerances: float
    big_slowdown_minutes: float
    min_improvement_vs_transit_bc: float
    min_improvement_vs_restarted: float
    min_improvement_to_keep: float
    bootstrap_reps: int
    seed: int

    def __post_init__(self) -> None:
        """Refuse a configuration whose development data reaches a locked day."""
        for window in self.dev_windows:
            start, end = pd.Timestamp(window.archive_start), pd.Timestamp(
                window.archive_end
            )
            for locked in self.locked_days:
                first, _ = self.service_day_bounds(locked.first_day)
                _, last = self.service_day_bounds(locked.last_day)
                if start < last and end > first:
                    raise ValueError(
                        f"Development window {window.dataset_id} reaches locked days "
                        f"{locked.first_day} to {locked.last_day} ({locked.study})."
                    )
        for name, folds, windows in (
            ("Development", self.folds, self.dev_windows),
            ("Test", self.test_folds, (self.test_window,)),
        ):
            for fold in folds:
                if not any(
                    window.first_day <= fold.first_day <= fold.last_day
                    and fold.last_day <= window.last_day
                    for window in windows
                ):
                    raise ValueError(f"{name} fold {fold} lies outside its windows.")
        own = [item for item in self.locked_days if item.study == self.study]
        if not any(
            item.first_day <= self.test_window.first_day
            and item.last_day >= self.test_window.last_day
            for item in own
        ):
            raise ValueError("The study's test window must be locked.")

    @classmethod
    def from_json(cls, path: str | Path) -> RealtimeConfig:
        """Read ``config.json``; dates are ISO strings and no key may be missing."""
        raw = json.loads(Path(path).read_text())

        def days(item: Mapping[str, Any]) -> dict[str, Any]:
            return dict(item) | {
                key: date.fromisoformat(item[key]) for key in ("first_day", "last_day")
            }

        raw["dev_windows"] = tuple(DataWindow(**days(w)) for w in raw["dev_windows"])
        raw["test_window"] = DataWindow(**days(raw["test_window"]))
        for key in ("folds", "test_folds", "locked_days"):
            raw[key] = tuple(DayRange(**days(item)) for item in raw[key])
        raw["holidays"] = tuple(date.fromisoformat(day) for day in raw["holidays"])
        for key in ("lean_edges_minutes", "report_edges_minutes"):
            raw[key] = tuple(raw[key])
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready copy with dates as ISO strings."""
        return json.loads(json.dumps(asdict(self), default=str))

    def service_day_bounds(self, day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return a service day's start and end as naive UTC times."""
        start = pd.Timestamp(day) + pd.Timedelta(hours=self.service_day_start_hour)
        return tuple(
            (start + pd.Timedelta(days=extra))
            .tz_localize(self.timezone)
            .tz_convert("UTC")
            .tz_localize(None)
            for extra in (0, 1)
        )

    def cutoff(self, fold: DayRange) -> pd.Timestamp:
        """Return the training cutoff: the start of the day before the fold."""
        day = fold.first_day - timedelta(days=self.embargo_days)
        return self.service_day_bounds(day)[0]

    def split(self, name: str) -> tuple[tuple[DataWindow, ...], tuple[DayRange, ...]]:
        """Return the windows to load and the folds to score for a split."""
        if name == "dev":
            return self.dev_windows, self.folds
        if name == "test":
            return (*self.dev_windows, self.test_window), self.test_folds
        raise ValueError(f"Unknown split {name!r}.")


def check_test_access(
    config: RealtimeConfig, *, approved: bool, now: pd.Timestamp | None = None
) -> None:
    """Refuse the locked test without approval or before its last day is archived.

    Parameters
    ----------
    config : RealtimeConfig
        Study definitions.
    approved : bool
        Whether the owner approved opening the test.
    now : pandas.Timestamp or None, optional
        Current time as naive UTC; injectable for tests.

    Raises
    ------
    PermissionError
        Without approval, or before the test window's load ends.
    """
    if not approved:
        raise PermissionError("The locked test needs the owner's explicit approval.")
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else now
    # The archive gains each UTC day the following night.
    ready = pd.Timestamp(config.test_window.archive_end).normalize()
    ready += pd.Timedelta(days=1)
    if now < ready:
        raise PermissionError(f"The locked test isn't archived until {ready} UTC.")


# ----------------------------------------------------------------- live record
def clock_seconds(times: pd.Series) -> np.ndarray:
    """Return naive or UTC-aware UTC times as float seconds since ``EPOCH``."""
    if getattr(times.dt, "tz", None) is not None:
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return (times - EPOCH).dt.total_seconds().to_numpy(float)


def bus_progress(
    journey: np.ndarray,
    published: np.ndarray,
    measured: np.ndarray,
    sequence: np.ndarray,
    stopped: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay each bus's positions and record what was known after each one.

    Uses nothing published later than the position being replayed, unlike
    :func:`~forecasting.vehicle_stop_times.vehicle_stop_times`, whose checks look
    at the rest of the journey. If the stop sequence steps back, so does the
    record. An event lies midway between the two positions around it.

    Parameters
    ----------
    journey, published, measured, sequence : numpy.ndarray
        Journey code, publication and measurement time, and the stop sequence
        the bus is at or heading to. Sorted by journey, then publication.
    stopped : numpy.ndarray of bool
        Whether the bus is reported stopped at that stop.

    Returns
    -------
    progress : pandas.DataFrame
        One row per position, aligned with the input: ``heading`` (stop
        sequence), ``left_previous`` (when it left the stop before; NaN if
        never seen there) and ``reached`` (when it stopped at the stop it is
        at; NaN until then).
    traversals : pandas.DataFrame
        One row per finished segment: ``journey``, ``sequence`` (the stop
        reached), ``left``, ``reached`` and ``published``, the time the finish
        first showed in the feed.
    """
    n = len(journey)
    left_previous, reached = np.full(n, np.nan), np.full(n, np.nan)
    finished: list[tuple[int, int, float, float, float]] = []
    stack: list[list[float]] = []  # [sequence, left previous stop, reached]
    last_journey, last_measured = None, np.nan
    rows = zip(
        journey.tolist(),
        published.tolist(),
        measured.tolist(),
        sequence.tolist(),
        stopped.tolist(),
    )
    for i, (code, shown, when, heading, is_stopped) in enumerate(rows):
        if code != last_journey:
            stack, last_journey, last_measured = [], code, np.nan
        middle = (last_measured + when) / 2
        left = np.nan
        while stack and stack[-1][0] > heading:
            left = stack.pop()[1]
        if not stack:
            stack.append([heading, np.nan, np.nan])
        elif stack[-1][0] < heading:
            previous = stack[-1]
            left = middle if np.isnan(left) else left
            if previous[0] == heading - 1 and np.isnan(previous[2]):
                # It passed the previous stop without being seen stopped there.
                previous[2] = left
                if not np.isnan(previous[1]):
                    finished.append((code, heading - 1, previous[1], left, shown))
            stack.append([heading, left, np.nan])
        top = stack[-1]
        if is_stopped and np.isnan(top[2]):
            top[2] = when if np.isnan(middle) else middle
            if not np.isnan(top[1]):
                finished.append((code, heading, top[1], top[2], shown))
        left_previous[i], reached[i] = top[1], top[2]
        last_measured = when
    progress = pd.DataFrame(
        {"heading": sequence, "left_previous": left_previous, "reached": reached}
    )
    traversals = pd.DataFrame(
        finished, columns=["journey", "sequence", "left", "reached", "published"]
    ).astype({"journey": "int64", "sequence": "int64"})
    return progress, traversals


@dataclass
class Prepared:
    """One or more windows of data, ready to ask for live views and truth.

    Attributes
    ----------
    visits : pandas.DataFrame
        One row per stop visit, indexed 0..n-1 and ordered by ``journey`` and
        ``position``. Schedule fields come from the journey's first publication.
        ``arrival``, ``departure`` (the journey's, from its first stop) and
        ``truth_known`` are outcomes: models never see them for the days they
        forecast.
    links : pandas.DataFrame
        The recurring study's segment links with ``visit``, the stop reached.
    estimates : pandas.DataFrame
        Transit BC's arrival estimates: ``visit``, ``published``, ``arrival``,
        sorted by both.
    positions : pandas.DataFrame
        Bus positions with what :func:`bus_progress` knew after each, sorted by
        ``journey`` and ``published``.
    traversals : pandas.DataFrame
        Segments buses were seen to finish, with the ``visit`` they reached.
    audit : pandas.DataFrame
        Visits by reason for being left out of scoring.
    """

    visits: pd.DataFrame
    links: pd.DataFrame
    estimates: pd.DataFrame
    positions: pd.DataFrame
    traversals: pd.DataFrame
    audit: pd.DataFrame
    _grid: np.ndarray | None = field(default=None, repr=False)

    @property
    def grid(self) -> np.ndarray:
        """Visit index by journey and position; -1 past the journey's end."""
        if self._grid is None:
            journey = self.visits["journey"].to_numpy()
            position = self.visits["position"].to_numpy()
            self._grid = np.full((journey.max() + 1, position.max() + 1), -1)
            self._grid[journey, position] = np.arange(len(self.visits))
        return self._grid


def prepare_window(
    trip_updates: pd.DataFrame,
    vehicle_updates: pd.DataFrame,
    stops: pd.DataFrame,
    config: RealtimeConfig,
    window: DataWindow,
) -> Prepared:
    """Turn one raw window into visits, truth and the record of what was published.

    Parameters
    ----------
    trip_updates, vehicle_updates : pandas.DataFrame
        Raw archive rows with naive UTC times.
    stops : pandas.DataFrame
        Static GTFS stops (``stop_id``, ``stop_lat``, ``stop_lon``).
    config : RealtimeConfig
        Study definitions.
    window : DataWindow
        The service days to keep.

    Returns
    -------
    Prepared
        New frames; the inputs are not modified.
    """
    origin = prepare_origin_visits(
        trip_updates,
        route_id=config.route_id,
        direction_id=config.direction_id,
        timezone=config.timezone,
        service_day_start_hour=config.service_day_start_hour,
        calendar_clock=config.calendar_clock,
    )
    days = DayRange(window.first_day, window.last_day)
    source = origin.visits.loc[days.contains(origin.visits["service_day"])]
    source = source.reset_index(drop=True)
    if source.empty:
        raise ValueError(f"No journeys in {window.first_day} to {window.last_day}.")
    visits = pd.DataFrame(
        {
            "trip_instance_key": source["trip_instance_key"].astype(str),
            "journey": source.groupby("trip_instance_key", sort=False).ngroup(),
            "position": source.groupby("trip_instance_key", sort=False).cumcount(),
            "stop_sequence": source["stop_sequence"].astype("int64"),
            "stop_id": source["stop_id"].astype(str),
            "service_day": source["service_day"],
            "calendar_arrival": source["calendar_arrival"],
            "scheduled_arrival": clock_seconds(source["scheduled_arrival"]),
            "scheduled_departure": clock_seconds(source["scheduled_departure"]),
            "anchor": clock_seconds(source["anchor_time"]),
            "origin": clock_seconds(source["origin_time"]),
        }
    )
    keys = source["trip_instance_key"].str.split("|", n=1, expand=True)
    identity = pd.DataFrame(
        {
            "trip_id": keys[0].astype(str),
            "trip_start_timestamp": pd.to_datetime(keys[1]).astype("datetime64[us]"),
        }
    )
    journeys = identity.assign(journey=visits["journey"]).drop_duplicates("journey")

    pings = vehicle_updates.dropna(subset=["trip_start_timestamp"]).copy()
    pings["trip_id"] = pings["trip_id"].astype(str)
    pings["trip_start_timestamp"] = pings["trip_start_timestamp"].astype(
        "datetime64[us]"
    )
    pings = pings.merge(journeys, on=JOURNEY_COLUMNS, how="inner")
    _add_truth(visits, source, identity, pings, stops, config)
    data_end = clock_seconds(pd.Series([origin.data_end]))[0]
    visits["reason"] = _reasons(visits, source, data_end)

    row_of = pd.Series(
        np.arange(len(visits)),
        index=pd.MultiIndex.from_frame(visits[["trip_instance_key", "stop_sequence"]]),
    )
    links = origin.links.loc[days.contains(origin.links["service_day"])]
    links = links.reset_index(drop=True)
    found = pd.MultiIndex.from_arrays(
        [links["trip_instance_key"].astype(str), links["stop_sequence"]]
    )
    links["visit"] = row_of.reindex(found).to_numpy()
    links["available_at"] = clock_seconds(links["available_at"])

    positions, traversals = _replay(pings, visits, row_of)
    audit = visits.groupby(["service_day", "reason"]).size().rename("visits")
    return Prepared(
        visits=visits,
        links=links,
        estimates=_estimates(trip_updates, journeys, visits),
        positions=positions,
        traversals=traversals,
        audit=audit.reset_index(),
    )


def _add_truth(
    visits: pd.DataFrame,
    source: pd.DataFrame,
    identity: pd.DataFrame,
    pings: pd.DataFrame,
    stops: pd.DataFrame,
    config: RealtimeConfig,
) -> None:
    """Add when each bus reached the stop and left its first stop (#67, #70)."""
    naive = {
        name: source[f"final_{name}"].dt.tz_localize(None).astype("datetime64[us]")
        for name in ("arrival_time", "departure_time", "feed_timestamp")
    }
    columns = [*JOURNEY_COLUMNS, "stop_sequence"]
    wanted = identity.assign(stop_sequence=visits["stop_sequence"])
    measured = wanted.merge(
        vehicle_stop_times(pings).drop(columns="stop_id"), on=columns, how="left"
    )
    measured["stop_id"] = visits["stop_id"].to_numpy()
    measured["stopped"] = measured["stopped"].eq(True)
    by_position = position_arrival_times(measured, pings, stops)
    truth = combine_arrival_times(
        by_position,
        naive["arrival_time"],
        naive["feed_timestamp"],
        max_report_age_minutes=config.max_report_age_minutes,
    )
    visits["arrival"] = clock_seconds(truth["time"])
    visits["arrival_source"] = truth["source"].to_numpy()
    first = visits["position"].eq(0)
    left = measured["departure_time"].fillna(naive["departure_time"])[first]
    left = pd.Series(clock_seconds(left), index=visits.loc[first, "journey"])
    visits["departure"] = visits["journey"].map(left)
    # Departures from later stops only come from vehicles: the feed's own can
    # be the schedule instead of what happened (#69).
    visits["left"] = clock_seconds(measured["departure_time"])
    visits.loc[first, "left"] = visits.loc[first, "departure"]
    # The position that shows an arrival is published within a minute of it.
    shown = clock_seconds(measured["arrival_after"]) + 60
    visits["truth_known"] = np.fmax(shown, clock_seconds(naive["feed_timestamp"]))


def _reasons(visits: pd.DataFrame, source: pd.DataFrame, data_end: float) -> pd.Series:
    """Return why each visit is left out of scoring, or ``included``.

    Starts from the recurring study's reasons. Those that only say its final
    report is unusable give way to this study's true arrival. A journey whose
    feed schedule is whole hours away from its timetable is left out too: the
    feed published its stops an hour off after the 2026-11-01 outage.
    """
    reason = source["score_exclusion_reason"].astype(object).copy()
    reason[reason.eq("anchor_stop")] = "first_stop"
    open_rows = reason.isin(REPORT_RULES)
    usable = visits["arrival"].notna() & visits["arrival"].le(data_end)
    reason[open_rows] = "included"
    reason[open_rows & visits["departure"].isna()] = "no_departure"
    reason[open_rows & ~usable] = "no_true_arrival"
    hours_off = source["timetable_offset_minutes"].fillna(0).ne(0)
    reason[open_rows & hours_off] = "schedule_hours_off"
    return reason.astype(str)


def _estimates(
    trip_updates: pd.DataFrame, journeys: pd.DataFrame, visits: pd.DataFrame
) -> pd.DataFrame:
    """List Transit BC's published estimates by visit and time."""
    columns = [*JOURNEY_COLUMNS, "stop_sequence", "feed_timestamp"]
    columns += ["arrival_time", "departure_time"]
    frame = trip_updates[columns + (["id"] if "id" in trip_updates else [])]
    frame = frame.dropna(subset=["trip_start_timestamp"])
    frame = frame.assign(
        trip_id=frame["trip_id"].astype(str),
        trip_start_timestamp=frame["trip_start_timestamp"].astype("datetime64[us]"),
    ).merge(journeys, on=JOURNEY_COLUMNS, how="inner")
    frame = frame.merge(
        visits[["journey", "stop_sequence"]].assign(visit=np.arange(len(visits))),
        on=["journey", "stop_sequence"],
        how="inner",
    )
    frame["published"] = clock_seconds(frame["feed_timestamp"])
    frame["arrival"] = clock_seconds(frame["arrival_time"])
    frame["departure"] = clock_seconds(frame["departure_time"])
    order = ["visit", "published"] + (["id"] if "id" in frame else [])
    frame = frame.sort_values(order, kind="stable", ignore_index=True)
    return frame[["visit", "published", "arrival", "departure"]]


def _replay(
    pings: pd.DataFrame, visits: pd.DataFrame, row_of: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Order positions by publication, drop late repeats and replay them."""
    frame = pd.DataFrame(
        {
            "journey": pings["journey"].to_numpy(),
            "published": clock_seconds(pings["feed_timestamp"]),
            "measured": clock_seconds(pings["timestamp"]),
            "sequence": pings["current_stop_sequence"].to_numpy("int64"),
            "stopped": pings["current_status"].eq(STOPPED_AT).to_numpy(bool),
            "latitude": pings["position_latitude"].to_numpy(float),
            "longitude": pings["position_longitude"].to_numpy(float),
            "speed": pings["position_speed"].to_numpy(float),
        }
    )
    frame = frame.sort_values(
        ["journey", "published", "measured"], kind="stable", ignore_index=True
    )
    newest = frame.groupby("journey")["measured"].cummax()
    earlier = newest.groupby(frame["journey"]).shift(1)
    frame = frame.loc[~frame["measured"].le(earlier)].reset_index(drop=True)
    progress, traversals = bus_progress(
        *(
            frame[name].to_numpy()
            for name in ("journey", "published", "measured", "sequence", "stopped")
        )
    )
    frame = pd.concat([frame.drop(columns=["sequence", "stopped"]), progress], axis=1)
    first = visits.loc[visits["position"].eq(0)].set_index("journey")
    keys = first["trip_instance_key"]
    index = pd.MultiIndex.from_arrays(
        [traversals["journey"].map(keys), traversals["sequence"]]
    )
    traversals["visit"] = row_of.reindex(index).to_numpy()
    traversals = traversals.dropna(subset=["visit"]).astype({"visit": "int64"})
    return frame, traversals.reset_index(drop=True)


def combine_windows(parts: Sequence[Prepared]) -> Prepared:
    """Join prepared windows, renumbering journeys and visits.

    Raises
    ------
    ValueError
        If a journey appears in two windows.
    """
    moved, journeys, rows = [], 0, 0
    for part in parts:
        visits = part.visits.assign(journey=part.visits["journey"] + journeys)
        moved.append(
            Prepared(
                visits=visits,
                links=part.links.assign(visit=part.links["visit"] + rows),
                estimates=part.estimates.assign(visit=part.estimates["visit"] + rows),
                positions=part.positions.assign(
                    journey=part.positions["journey"] + journeys
                ),
                traversals=part.traversals.assign(
                    journey=part.traversals["journey"] + journeys,
                    visit=part.traversals["visit"] + rows,
                ),
                audit=part.audit,
            )
        )
        journeys, rows = visits["journey"].max() + 1, rows + len(visits)
    names = ("visits", "links", "estimates", "positions", "traversals", "audit")
    joined = Prepared(
        **{
            name: pd.concat([getattr(part, name) for part in moved], ignore_index=True)
            for name in names
        }
    )
    firsts = joined.visits.loc[joined.visits["position"].eq(0), "trip_instance_key"]
    if firsts.duplicated().any():
        raise ValueError("A journey appears in more than one window.")
    return joined


def check_locked_days(prepared: Prepared, config: RealtimeConfig, split: str) -> None:
    """Raise if any journey runs on a day this split may not use."""
    for locked in config.locked_days:
        if split == "test" and locked.study == config.study:
            continue
        if locked.contains(prepared.visits["service_day"]).any():
            raise PermissionError(
                f"Loaded journeys on locked days {locked.first_day} to "
                f"{locked.last_day} ({locked.study})."
            )


def scored_requests(
    prepared: Prepared, config: RealtimeConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """List the predictions to score: each visit at each whole minute.

    Parameters
    ----------
    prepared : Prepared
        Prepared data.
    config : RealtimeConfig
        Study definitions.

    Returns
    -------
    after, before : pandas.DataFrame
        ``visit``, ``journey``, ``position``, ``stop_id``, ``time``, ``actual``
        (seconds from ``time`` to the arrival), ``service_day`` and
        ``truth_known``. ``after``
        holds minutes from the bus's departure on, which decide. ``before``
        holds earlier ones, which are only reported.
    """
    step = config.sample_seconds
    visits = prepared.visits.loc[prepared.visits["reason"].eq("included")]
    arrival = visits["arrival"].to_numpy()
    earliest = np.maximum(
        arrival - 60 * config.max_minutes_ahead, visits["origin"].to_numpy()
    )
    first = np.ceil(earliest / step).astype("int64")
    last = np.floor(arrival / step).astype("int64")
    counts = np.maximum(last - first + 1, 0)
    row = np.repeat(np.arange(len(visits)), counts)
    offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    time = (np.repeat(first, counts) + offset) * step
    columns = ["journey", "position", "stop_id", "service_day", "truth_known"]
    frame = visits[columns].iloc[row]
    frame = frame.reset_index(drop=True)
    frame.insert(0, "visit", visits.index.to_numpy()[row])
    frame["time"] = time
    frame["actual"] = arrival[row] - time
    close = frame["actual"].lt(60 * config.report_fallback_from_minutes)
    by_report = visits["arrival_source"].ne("vehicle").to_numpy()[row]
    departed = frame["time"].ge(visits["departure"].to_numpy()[row])
    keep = ~(close & by_report)
    return (
        frame.loc[keep & departed].reset_index(drop=True),
        frame.loc[keep & ~departed].reset_index(drop=True),
    )


# ------------------------------------------------------------------ live view
@dataclass(frozen=True)
class ForecastParts:
    """What a method forecasts at the stop before each request.

    This is enough to split its error into leaving that stop and the travel
    after it. Times are seconds after the request's minute.

    Attributes
    ----------
    arrive_before, leave_before : numpy.ndarray
        Forecast arrival at and departure from the stop before the requested
        one; NaN if there is none.
    arrive : numpy.ndarray
        Forecast arrival at the requested stop, before it is moved up to the
        present.
    saw_arrival, saw_departure : numpy.ndarray
        Whether the method starts from the bus's observed arrival at, or
        departure from, the stop before. It then forecasts neither.
    """

    arrive_before: np.ndarray
    leave_before: np.ndarray
    arrive: np.ndarray
    saw_arrival: np.ndarray
    saw_departure: np.ndarray


@dataclass(frozen=True)
class RecurringForecast:
    """The recurring study's forecast, fitted before some cutoff.

    Attributes
    ----------
    traversal : numpy.ndarray
        Forecast seconds on the segment into each visit, indexed by visit; NaN
        at first stops and broken links.
    link_rows : numpy.ndarray
        Row of ``requests`` for the segment into each visit; -1 if none.
    requests : pandas.DataFrame
        Link fields the holding rule needs.
    dwell : DwellModel
        Fitted holding rule.
    """

    traversal: np.ndarray
    link_rows: np.ndarray
    requests: pd.DataFrame
    dwell: DwellModel


def fit_recurring(
    prepared: Prepared, training: pd.DataFrame, config: RealtimeConfig
) -> RecurringForecast:
    """Fit the recurring travel times and holding rule, and forecast every link."""
    model = make_traversal_model(config.recurring_model, config.timezone).fit(training)
    dwell = make_dwell_model(config.recurring_dwell).fit(training)
    usable = prepared.links.loc[prepared.links["link_ok"]].reset_index(drop=True)
    traversal = np.full(len(prepared.visits), np.nan)
    link_rows = np.full(len(prepared.visits), -1)
    rows = usable["visit"].to_numpy("int64")
    traversal[rows] = model.predict(usable[list(REQUEST_COLUMNS)])
    link_rows[rows] = np.arange(len(usable))
    return RecurringForecast(
        traversal, link_rows, usable[list(DWELL_REQUEST_COLUMNS)], dwell
    )


class LiveView:
    """What the feed had published by each minute, for a set of buses.

    This is all a model sees. A *state* is one bus at one minute. Matrices have
    one row per state and one column per stop position along the journey.

    Parameters
    ----------
    prepared : Prepared
        Source data; kept private because it includes outcomes.
    states : pandas.DataFrame
        ``journey`` and ``time`` of each state.
    recurring : RecurringForecast
        Recurring forecast fitted without these days.
    other_day : dict or None, optional
        For the wrong-day check: the service day whose buses stand in for each
        day's earlier buses. None uses the day itself.
    earlier_buses : bool, default True
        False hides every earlier bus.

    Attributes
    ----------
    buses : pandas.DataFrame
        One row per state: ``time``, ``service_day``, ``left_position`` (last
        stop the bus was seen to leave; -1 before its departure shows),
        ``left_time``, ``left_delay``, ``at_position`` (stop it is stopped at;
        -1 if none), ``reached_time``, ``reached_delay``, ``latitude``,
        ``longitude``, ``speed`` and ``position_age``. Times are seconds since
        ``EPOCH``, delays and ages are seconds.
    scheduled_arrival, scheduled_departure : numpy.ndarray
        Timetable by state and position, from the journey's first publication.
    recurring_traversal : numpy.ndarray
        Recurring forecast of the segment into each position.
    """

    def __init__(
        self,
        prepared: Prepared,
        states: pd.DataFrame,
        recurring: RecurringForecast,
        *,
        other_day: Mapping[pd.Timestamp, pd.Timestamp] | None = None,
        earlier_buses: bool = True,
    ) -> None:
        self._prepared, self._recurring = prepared, recurring
        self._states = states[["journey", "time"]].reset_index(drop=True)
        self._other_day, self._earlier_buses = other_day, earlier_buses
        self._visits = prepared.grid[self._states["journey"].to_numpy()]
        self._exists = self._visits >= 0
        self.scheduled_arrival = self._by_visit(
            prepared.visits["scheduled_arrival"].to_numpy()
        )
        self.scheduled_departure = self._by_visit(
            prepared.visits["scheduled_departure"].to_numpy()
        )
        self.recurring_traversal = self._by_visit(recurring.traversal)
        self._sequence = self._by_visit(
            prepared.visits["stop_sequence"].to_numpy(float)
        )
        self.buses = self._latest_positions()

    def __len__(self) -> int:
        """Return the number of states."""
        return len(self._states)

    def _by_visit(self, values: np.ndarray) -> np.ndarray:
        """Spread a per-visit array to states and positions, NaN past the end."""
        return np.where(self._exists, values[self._visits], np.nan)

    def _latest_positions(self) -> pd.DataFrame:
        """Find each bus's newest published position and what it showed."""
        source = self._prepared.positions
        time = self._states["time"].to_numpy(float)
        row, known = latest_row(
            source["journey"].to_numpy(),
            source["published"].to_numpy(),
            self._states["journey"].to_numpy(),
            time,
        )
        if (source["published"].to_numpy()[row[known]] > time[known]).any():
            raise AssertionError("A position published after t reached the live view.")
        seen = {
            name: np.where(known, source[name].to_numpy(float)[row], np.nan)
            for name in (
                "measured",
                "heading",
                "left_previous",
                "reached",
                "latitude",
                "longitude",
                "speed",
            )
        }
        rows = np.arange(len(time))
        behind = self._exists & (self._sequence < seen["heading"][:, None])
        left = behind.sum(axis=1) - 1
        # A bus first seen on the way left its last stop before that position.
        left_time = np.where(
            np.isnan(seen["left_previous"]), seen["measured"], seen["left_previous"]
        )
        left_time = np.where(left >= 0, left_time, np.nan)
        at = np.minimum(left + 1, self._visits.shape[1] - 1)
        matches = known & (self._sequence[rows, at] == seen["heading"])
        at = np.where(matches & np.isfinite(seen["reached"]), at, -1)
        reached = np.where(at >= 0, seen["reached"], np.nan)
        days = self._prepared.visits["service_day"].to_numpy()[self._visits[:, 0]]
        return pd.DataFrame(
            {
                "time": time,
                "service_day": days,
                "left_position": left,
                "left_time": left_time,
                "left_delay": left_time
                - np.where(left >= 0, self.scheduled_departure[rows, left], np.nan),
                "at_position": at,
                "reached_time": reached,
                "reached_delay": reached
                - np.where(at >= 0, self.scheduled_arrival[rows, at], np.nan),
                "latitude": seen["latitude"],
                "longitude": seen["longitude"],
                "speed": seen["speed"],
                "position_age": time - seen["measured"],
            }
        )

    def chain(
        self, traversal: np.ndarray | None = None, *, restart: bool = True
    ) -> np.ndarray:
        """Predict arrivals by adding travel and holding times along the journey.

        Uses the recurring study's chain and holding rule. A prediction is never
        earlier than the present, and a bus that should have reached its next
        stop already but hasn't pushes the stops after it back too.

        Parameters
        ----------
        traversal : numpy.ndarray or None, optional
            Seconds on the segment into each position, by state. None uses the
            recurring forecast.
        restart : bool, default True
            Start from what the bus was last seen doing. False gives the
            recurring forecast as made before the trip, which is also used for a
            bus whose departure hasn't shown yet.

        Returns
        -------
        numpy.ndarray
            Seconds from each state's minute to the arrival at each position:
            0 at stops the bus was already seen to reach, and NaN at the first
            stop and where the chain is broken.
        """
        arrivals, _ = self._chain_times(traversal, restart)
        time = self.buses["time"].to_numpy()[:, None]
        # NaN where the bus was already there, which counts as now.
        reached = self._already_reached() if restart else False
        arrivals = np.where(reached, time, arrivals)
        return np.maximum(arrivals - time, 0.0)

    def chain_parts(
        self,
        requests: pd.DataFrame,
        traversal: np.ndarray | None = None,
        *,
        restart: bool = True,
    ) -> ForecastParts:
        """Return what :meth:`chain` forecasts at the stop before each request.

        Parameters
        ----------
        requests : pandas.DataFrame
            ``state`` and ``position``, as given to a model.
        traversal, restart
            As in :meth:`chain`.

        Returns
        -------
        ForecastParts
            Forecasts at the stop before each request.
        """
        arrivals, departures = self._chain_times(traversal, restart)
        state, position = requests["state"].to_numpy(), requests["position"].to_numpy()
        time = self.buses["time"].to_numpy()[state]
        unseen = np.zeros(len(state), dtype=bool)
        seen = self._seen_before(requests) if restart else (unseen, unseen)
        return ForecastParts(
            arrivals[state, position - 1] - time,
            departures[state, position - 1] - time,
            arrivals[state, position] - time,
            *seen,
        )

    def _seen_before(self, requests: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Mark requests whose bus was seen to reach, or leave, the stop before."""
        state, before = (
            requests["state"].to_numpy(),
            requests["position"].to_numpy() - 1,
        )
        departed = self.buses["left_position"].to_numpy()[state] >= before
        return self._already_reached()[state, before] | departed, departed

    def _already_reached(self) -> np.ndarray:
        """Mark the stops each bus was seen to reach, once its departure shows."""
        left = self.buses["left_position"].to_numpy()[:, None]
        at = self.buses["at_position"].to_numpy()[:, None]
        position = np.arange(self._visits.shape[1])
        reached = (left >= position) | (at == position)
        return (left >= 0) & (position > 0) & reached

    def _chain_times(
        self, traversal: np.ndarray | None, restart: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Chain arrivals and departures, NaN where the bus was seen to do them."""
        traversal = self.recurring_traversal if traversal is None else traversal
        if traversal.shape != self._visits.shape:
            raise ValueError("traversal needs one row per state and one column a stop.")
        recurring, buses = self._recurring, self.buses
        time = buses["time"].to_numpy()
        left = buses["left_position"].to_numpy() if restart else np.full(len(self), -1)
        at = np.where(left >= 0, buses["at_position"].to_numpy(), -1)
        moving = left >= 0
        left_time = buses["left_time"].to_numpy()
        reached_time = buses["reached_time"].to_numpy()
        anchor = self._prepared.visits["anchor"].to_numpy()[self._visits[:, 0]]
        arrivals = np.full(traversal.shape, np.nan)
        departures = np.full(traversal.shape, np.nan)
        previous = np.full(len(self), np.nan)
        for position in range(1, traversal.shape[1]):
            stop = position - 1
            leave = np.where(stop == 0, anchor, np.nan)
            if stop > 0:
                # Keep the time it was seen to arrive for a bus standing there.
                here = at == stop
                arrived = np.where(here, reached_time, previous)
                # A stop's holding rule is listed with the segment that leaves it.
                link = recurring.link_rows[self._visits[:, position]]
                ok = np.isfinite(arrived) & self._exists[:, position] & (link >= 0)
                leave[ok] = arrived[ok] + recurring.dwell.predict(
                    recurring.requests.iloc[link[ok]],
                    arrival_delay_seconds=(
                        arrived[ok] - self.scheduled_arrival[ok, stop]
                    ),
                )
                leave = np.where(here, np.maximum(leave, time), leave)
            departures[:, stop] = np.where(moving & (left >= stop), np.nan, leave)
            leave = np.where(moving & (left == stop), left_time, leave)
            arrive = leave + traversal[:, position]
            arrive = np.where(moving, np.maximum(arrive, time), arrive)
            done = moving & ((left >= position) | (at == position))
            previous = np.where(done, np.nan, arrive)
            arrivals[:, position] = previous
        return arrivals, departures

    def recent_traversals(self, max_buses: int = SLOWDOWN_BUSES) -> pd.DataFrame:
        """List earlier buses' latest finished trips over the segments ahead.

        Only buses of the same service day whose arrival at the end of the
        segment had been published by the state's minute are listed.

        Parameters
        ----------
        max_buses : int, default 3
            Most buses per state and segment, newest first.

        Returns
        -------
        pandas.DataFrame
            ``state``, ``position`` (the end of the segment), ``rank`` (0 is the
            newest), ``traversal``, ``recurring`` (its recurring forecast) and
            ``age`` (since it finished), in seconds.
        """
        columns = ["state", "position", "rank", "traversal", "recurring", "age"]
        source = self._prepared.traversals
        if not self._earlier_buses or source.empty:
            return pd.DataFrame({name: np.empty(0) for name in columns})
        visits = self._prepared.visits
        day = days_since_epoch(visits["service_day"])
        segment = self._segment_codes()
        into = source["visit"].to_numpy()
        group = segment[into] * 10_000 + day[into]
        order = np.lexsort((source["published"].to_numpy(), group))
        group, source = group[order], source.iloc[order]
        published = source["published"].to_numpy()

        left = self.buses["left_position"].to_numpy()
        columns_index = np.arange(self._visits.shape[1])
        wanted = self._exists & (columns_index > np.maximum(left, 0)[:, None])
        wanted &= columns_index != self.buses["at_position"].to_numpy()[:, None]
        state, position = np.nonzero(wanted)
        target = self._visits[state, position]
        own_day = day[target]
        use_day = own_day
        if self._other_day is not None:
            stand_in = {
                days_since_epoch(pd.Series([a]))[0]: days_since_epoch(pd.Series([b]))[0]
                for a, b in self._other_day.items()
            }
            use_day = np.array([stand_in.get(value, -1) for value in own_day])
        now = self._states["time"].to_numpy(float)[state] + 86_400 * (use_day - own_day)
        found = segment[target] * 10_000 + use_day
        end, _ = latest_row(group, published, found, now)
        start = np.searchsorted(group, found, side="left")
        parts = []
        for rank in range(max_buses):
            row = end - rank
            ok = (row >= start) & (use_day >= 0) & (segment[target] >= 0)
            row, chosen = row[ok], source.iloc[row[ok]]
            if (chosen["published"].to_numpy() > now[ok]).any():
                raise AssertionError("An earlier bus's future reached the live view.")
            parts.append(
                pd.DataFrame(
                    {
                        "state": state[ok],
                        "position": position[ok],
                        "rank": rank,
                        "traversal": (chosen["reached"] - chosen["left"]).to_numpy(),
                        "recurring": self._recurring.traversal[
                            chosen["visit"].to_numpy()
                        ],
                        "age": now[ok] - chosen["reached"].to_numpy(),
                    }
                )
            )
        result = pd.concat(parts, ignore_index=True)
        return result.loc[np.isfinite(result["recurring"])].reset_index(drop=True)

    def own_traversals(self) -> pd.DataFrame:
        """List the segments each bus itself has finished, in the same form.

        Returns
        -------
        pandas.DataFrame
            ``state``, ``position``, ``traversal``, ``recurring`` and ``age``.
        """
        source = self._prepared.traversals.sort_values(["journey", "published"])
        journey = source["journey"].to_numpy()
        wanted = self._states["journey"].to_numpy()
        now = self._states["time"].to_numpy(float)
        end, _ = latest_row(journey, source["published"].to_numpy(), wanted, now)
        start = np.searchsorted(journey, wanted, side="left")
        counts = np.maximum(end - start + 1, 0)
        state = np.repeat(np.arange(len(self)), counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        chosen = source.iloc[np.repeat(start, counts) + offset]
        visit = chosen["visit"].to_numpy()
        return pd.DataFrame(
            {
                "state": state,
                "position": self._prepared.visits["position"].to_numpy()[visit],
                "traversal": (chosen["reached"] - chosen["left"]).to_numpy(),
                "recurring": self._recurring.traversal[visit],
                "age": now[state] - chosen["reached"].to_numpy(),
            }
        )

    def _segment_codes(self) -> np.ndarray:
        """Number each visit's incoming segment; -1 where there is none."""
        links = self._prepared.links
        codes = np.full(len(self._prepared.visits), -1)
        codes[links["visit"].to_numpy("int64")] = pd.factorize(links["segment_key"])[0]
        return codes

    def transit_bc(self, requests: pd.DataFrame) -> pd.DataFrame:
        """Return Transit BC's newest estimate for each request.

        Parameters
        ----------
        requests : pandas.DataFrame
            ``visit`` and ``time``.

        Returns
        -------
        pandas.DataFrame
            ``arrival`` and ``departure`` (seconds after ``time``, as published,
            so they can be negative; NaN if there is none) and ``age`` in seconds.
        """
        source = self._prepared.estimates
        time = requests["time"].to_numpy(float)
        row, known = latest_row(
            source["visit"].to_numpy(),
            source["published"].to_numpy(),
            requests["visit"].to_numpy(),
            time,
        )
        published = np.where(known, source["published"].to_numpy()[row], np.nan)
        if (published[known] > time[known]).any():
            raise AssertionError("An estimate published after t reached the live view.")
        arrival, departure = (
            np.where(known, source[name].to_numpy()[row], np.nan)
            for name in ("arrival", "departure")
        )
        return pd.DataFrame(
            {
                "arrival": arrival - time,
                "departure": departure - time,
                "age": time - published,
            }
        )

    def transit_bc_parts(self, requests: pd.DataFrame) -> ForecastParts:
        """Return Transit BC's newest estimates at the stop before each request."""
        before = self._visits[requests["state"], requests["position"] - 1]
        there = self.transit_bc(requests.assign(visit=before))
        return ForecastParts(
            there["arrival"].to_numpy(),
            there["departure"].to_numpy(),
            self.transit_bc(requests)["arrival"].to_numpy(),
            *self._seen_before(requests),
        )

    def hide_earlier_buses(self) -> LiveView:
        """Return the same view with no earlier buses."""
        return self._copy(other_day=None, earlier_buses=False)

    def swap_earlier_buses(
        self, other_day: Mapping[pd.Timestamp, pd.Timestamp]
    ) -> LiveView:
        """Return the same view with earlier buses taken from other days."""
        return self._copy(other_day=other_day, earlier_buses=True)

    def _copy(self, **changes: Any) -> LiveView:
        """Copy the view, sharing its arrays, with new earlier-bus settings."""
        view = object.__new__(LiveView)
        view.__dict__.update(self.__dict__)
        view._other_day = changes["other_day"]
        view._earlier_buses = changes["earlier_buses"]
        return view


def days_since_epoch(days: pd.Series) -> np.ndarray:
    """Return service days as whole days since ``EPOCH``, never negative here."""
    return (pd.to_datetime(days) - EPOCH).dt.days.to_numpy("int64") + 1_000


def latest_row(
    groups: np.ndarray, published: np.ndarray, wanted: np.ndarray, time: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find each wanted group's last row published at or before a time.

    Parameters
    ----------
    groups, published : numpy.ndarray
        Integer group and publication time, sorted by both.
    wanted, time : numpy.ndarray
        Group to look in and the time to look back from.

    Returns
    -------
    row, known : numpy.ndarray
        Row number (one before the group's first row if nothing was published
        yet) and whether the row belongs to the wanted group.
    """
    wanted = np.asarray(wanted, dtype="int64")
    key = np.asarray(groups, dtype="int64") * KEY_WIDTH + np.asarray(published)
    row = np.searchsorted(key, wanted * KEY_WIDTH + time, side="right") - 1
    known = row >= 0
    known[known] = np.asarray(groups)[row[known]] == wanted[known]
    return row, known


# ------------------------------------------------------------------- training
@dataclass(frozen=True)
class TrainingWeek:
    """One week of training predictions, forecast without that week's data.

    Attributes
    ----------
    requests : pandas.DataFrame
        As passed to ``predict``.
    live : LiveView
        Its live view; the recurring forecast in it never saw the week.
    actual : numpy.ndarray
        True arrival for each request, in seconds after its minute.
    """

    requests: pd.DataFrame
    live: LiveView
    actual: np.ndarray


@dataclass(frozen=True)
class TrainingData:
    """Everything a live model may learn from, all final before the cutoff."""

    weeks: tuple[TrainingWeek, ...]

    def without(self, index: int) -> TrainingData:
        """Return the data with one week left out."""
        return TrainingData(self.weeks[:index] + self.weeks[index + 1 :])


class RealtimeModel(Protocol):
    """Interface every forecast of ours implements.

    Attributes
    ----------
    learns : bool
        Whether ``fit`` uses the training data. If so, the harness refits it
        with one week left out at a time to learn its lean honestly.
    uses_earlier_buses : bool
        Whether ``predict`` uses ``LiveView.recent_traversals``. If so, the
        harness runs the wrong-day check.

    Notes
    -----
    A model may also define ``predict_quantiles(requests, live, levels)``,
    returning one column per level.
    """

    learns: bool
    uses_earlier_buses: bool

    def fit(self, training: TrainingData) -> RealtimeModel:
        """Learn from live views, honest recurring errors and true arrivals."""

    def predict(self, requests: pd.DataFrame, live: LiveView) -> np.ndarray:
        """Return the predicted arrival of each request, in seconds after it.

        ``requests`` has ``state`` (row of the live view), ``position``,
        ``visit`` and ``time``.

        A model can also have ``predict_parts(requests, live)``, returning
        :class:`ForecastParts`. Its errors are then split by stop too.
        """


def make_requests(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split prediction rows into model requests and the states they share.

    Parameters
    ----------
    rows : pandas.DataFrame
        ``visit``, ``journey``, ``position`` and ``time``.

    Returns
    -------
    requests, states : pandas.DataFrame
        Requests in the order of ``rows``, without any outcome, and the unique
        (``journey``, ``time``) states that ``requests['state']`` points to.
    """
    keys = rows["journey"].to_numpy("int64") * KEY_WIDTH + rows["time"].to_numpy(
        "int64"
    )
    unique, state = np.unique(keys, return_inverse=True)
    states = pd.DataFrame({"journey": unique // KEY_WIDTH, "time": unique % KEY_WIDTH})
    requests = rows[["visit", "position", "time"]].reset_index(drop=True)
    requests.insert(0, "state", state)
    return requests, states


def training_weeks(days: pd.Series) -> pd.Series:
    """Label each service day with the Monday of its week."""
    return days - pd.to_timedelta(days.dt.dayofweek, unit="D")


# ------------------------------------------------------------- score and lean
def tolerance(ahead: np.ndarray, config: RealtimeConfig) -> np.ndarray:
    """Return ATSE's tolerance, in seconds, for a time ahead in seconds."""
    rule = config.atse
    minutes = np.asarray(ahead, dtype=float) / 60 + rule["offset_minutes"]
    return 60 * rule["scale"] * np.sqrt(minutes)


def atse_scores(
    predicted: np.ndarray, actual: np.ndarray, config: RealtimeConfig
) -> np.ndarray:
    """Return each prediction's ATSE score; their mean is the ATSE.

    Parameters
    ----------
    predicted, actual : numpy.ndarray
        Seconds after the minute of the prediction.
    config : RealtimeConfig
        Supplies the tolerance and the weight of early buses.
    """
    late = np.asarray(actual, dtype=float) - predicted
    size = np.where(late >= 0, late, -config.atse["early_weight"] * late)
    return size / tolerance(actual, config)


@dataclass(frozen=True)
class Lean:
    """Move a forecast earlier by an amount set by the minutes ahead it shows.

    Attributes
    ----------
    middles : numpy.ndarray
        Middle of each group of shown minutes ahead, in seconds.
    shifts : numpy.ndarray
        Seconds added to a forecast at each middle; negative is earlier.
    """

    middles: np.ndarray
    shifts: np.ndarray

    def apply(self, predicted: np.ndarray) -> np.ndarray:
        """Return leaned forecasts, never earlier than the present."""
        predicted = np.asarray(predicted, dtype=float)
        shift = np.interp(predicted, self.middles, self.shifts)
        return np.maximum(predicted + shift, 0.0)


def fit_lean(predicted: np.ndarray, actual: np.ndarray, config: RealtimeConfig) -> Lean:
    """Learn the shift that minimises ATSE in each group of shown minutes ahead.

    ATSE is a weighted pinball loss, so the best shift is a quantile of actual
    minus predicted arrival, weighted by one over the tolerance: the 25% one,
    because early buses count three times.

    Parameters
    ----------
    predicted, actual : numpy.ndarray
        Out-of-sample training forecasts and true arrivals, in seconds after
        the minute of the prediction. Rows with no forecast are ignored.
    config : RealtimeConfig
        Supplies the groups and ATSE's settings.

    Returns
    -------
    Lean
        Groups without training rows are interpolated from their neighbours.

    Raises
    ------
    ValueError
        If there is no usable row.
    """
    usable = np.isfinite(predicted) & np.isfinite(actual)
    predicted, actual = predicted[usable], actual[usable]
    if not len(predicted):
        raise ValueError("No training forecasts to learn a lean from.")
    edges = 60 * np.asarray(config.lean_edges_minutes, dtype=float)
    group = np.digitize(predicted, edges[1:-1])
    late, weight = actual - predicted, 1 / tolerance(actual, config)
    share = 1 / (1 + config.atse["early_weight"])
    middles, shifts = (edges[:-1] + edges[1:]) / 2, np.full(len(edges) - 1, np.nan)
    for index in range(len(shifts)):
        inside = group == index
        if inside.any():
            order = np.argsort(late[inside], kind="stable")
            total = np.cumsum(weight[inside][order])
            at = np.searchsorted(total, share * total[-1])
            shifts[index] = late[inside][order][min(at, len(order) - 1)]
    known = np.isfinite(shifts)
    return Lean(middles, np.interp(middles, middles[known], shifts[known]))


# ------------------------------------------------------------------ one fold
@dataclass(frozen=True)
class FittedFold:
    """Everything needed to forecast a fold again from raw data."""

    recurring_traversal_model: Any
    recurring: RecurringForecast
    models: Mapping[str, RealtimeModel]
    leans: Mapping[str, Lean]


@dataclass
class FoldResult:
    """Predictions of one fold, before and after the lean.

    Attributes
    ----------
    after, before : pandas.DataFrame
        Prediction rows with ``raw_<method>``, and ``lean_<method>`` in
        ``after``, in seconds after each row's minute.
    leans : pandas.DataFrame
        Learned shift by method and group.
    fitted : FittedFold
        Fitted models, for the changed-future check.
    """

    after: pd.DataFrame
    before: pd.DataFrame
    leans: pd.DataFrame
    fitted: FittedFold


def _predict(
    model: RealtimeModel, requests: pd.DataFrame, live: LiveView
) -> np.ndarray:
    """Predict and check the shape and the present-time floor."""
    predicted = np.asarray(model.predict(requests, live), dtype=float)
    if predicted.shape != (len(requests),):
        raise ValueError(f"Expected {len(requests)} forecasts, got {predicted.shape}.")
    if (predicted < 0).any():
        raise ValueError("A forecast of ours is earlier than the present.")
    return predicted


def stand_in_days(days: Sequence[pd.Timestamp], config: RealtimeConfig) -> dict:
    """Pair each fold day with another of the same type for the wrong-day check.

    Days of a type are paired with the next one in the fold, and the last with
    the first. A day alone in its type, and holidays, get no earlier buses.
    """
    holidays = {pd.Timestamp(day) for day in config.holidays}
    ordinary = sorted(pd.Timestamp(day) for day in days if day not in holidays)
    pairs = {}
    for weekend in (False, True):
        group = [day for day in ordinary if (day.dayofweek >= 5) == weekend]
        if len(group) > 1:
            pairs.update(zip(group, group[1:] + group[:1]))
    return pairs


def evaluate_fold(
    prepared: Prepared,
    after: pd.DataFrame,
    before: pd.DataFrame,
    fold: DayRange,
    label: str,
    models: Mapping[str, Any],
    config: RealtimeConfig,
) -> FoldResult:
    """Fit before the cutoff and forecast one fold with every method.

    Parameters
    ----------
    prepared : Prepared
        All loaded data.
    after, before : pandas.DataFrame
        Output of :func:`scored_requests`.
    fold : DayRange
        Service days to forecast.
    label : str
        Stored on every row.
    models : mapping of str to callable
        Method name to a function returning an unfitted model.
    config : RealtimeConfig
        Study definitions.

    Returns
    -------
    FoldResult
        Predictions, leans and fitted models.

    Raises
    ------
    AssertionError
        If training data was not final before the cutoff.
    """
    cutoff = clock_seconds(pd.Series([config.cutoff(fold)]))[0]
    holidays = [pd.Timestamp(day) for day in config.holidays]
    links = prepared.links
    train_links = links.loc[
        links["train_exclusion_reason"].eq("included")
        & links["available_at"].lt(cutoff)
    ]
    train_rows = after.loc[
        after["truth_known"].lt(cutoff) & ~after["service_day"].isin(holidays)
    ]
    fold_start = pd.Timestamp(fold.first_day)
    embargo = fold_start - pd.Timedelta(days=config.embargo_days)
    if train_links.empty or train_rows.empty:
        raise ValueError(f"Fold {label} has no training data.")
    assert train_links["service_day"].max() < embargo, "Links reach past the cutoff."
    assert train_rows["service_day"].max() < embargo, "Arrivals reach past the cutoff."

    link_weeks = training_weeks(train_links["service_day"])
    row_weeks = training_weeks(train_rows["service_day"])
    weeks, actual, transit_bc = [], [], []
    for week in sorted(row_weeks.unique()):
        recurring = fit_recurring(
            prepared, train_links.loc[link_weeks.ne(week)], config
        )
        rows = train_rows.loc[row_weeks.eq(week)]
        requests, states = make_requests(rows)
        live = LiveView(prepared, states, recurring)
        weeks.append(TrainingWeek(requests, live, rows["actual"].to_numpy()))
        actual.append(rows["actual"].to_numpy())
        transit_bc.append(live.transit_bc(requests)["arrival"].to_numpy())
    training, actual = TrainingData(tuple(weeks)), np.concatenate(actual)

    leans = {TRANSIT_BC: fit_lean(np.concatenate(transit_bc), actual, config)}
    fitted = {}
    for name, make in models.items():
        fitted[name] = make().fit(training)
        out_of_sample = []
        for index, week in enumerate(training.weeks):
            model = fitted[name]
            if model.learns:
                model = make().fit(training.without(index))
            out_of_sample.append(_predict(model, week.requests, week.live))
        leans[name] = fit_lean(np.concatenate(out_of_sample), actual, config)

    traversal_model = make_traversal_model(config.recurring_model, config.timezone)
    traversal_model.fit(train_links)
    recurring = fit_recurring(prepared, train_links, config)
    results = []
    for rows in (after, before):
        chosen = rows.loc[fold.contains(rows["service_day"])].reset_index(drop=True)
        chosen["fold"] = label
        requests, states = make_requests(chosen)
        live = LiveView(prepared, states, recurring)
        predicted = {TRANSIT_BC: live.transit_bc(requests)["arrival"].to_numpy()}
        if rows is after:
            for name, model in fitted.items():
                predicted[name] = _predict(model, requests, live)
            chosen["big_slowdown"] = big_slowdowns(requests, live, config)
            _add_controls(chosen, requests, live, fitted, leans, config)
            _add_ranges(chosen, requests, live, fitted)
            _add_parts(chosen, requests, live, fitted, prepared)
            for name, values in predicted.items():
                chosen[f"lean_{name}"] = leans[name].apply(values)
        else:
            if RECURRING in fitted:
                predicted[RECURRING] = _predict(fitted[RECURRING], requests, live)
            # Only these minutes show how well the first departure is forecast.
            first = chosen["position"].eq(1).to_numpy()
            parts = chosen.loc[first].copy()
            _add_parts(parts, requests.loc[first], live, fitted, prepared)
            held = [c for c in parts if c.startswith("hold_")]
            chosen = chosen.join(parts[["from_stop_id", *held]])
        for name, values in predicted.items():
            chosen[f"raw_{name}"] = values
        results.append(chosen)
    table = pd.DataFrame(
        [
            {
                "fold": label,
                "method": name,
                "minutes_shown": middle / 60,
                "shift_s": shift,
            }
            for name, lean in leans.items()
            for middle, shift in zip(lean.middles, lean.shifts)
        ]
    )
    return FoldResult(
        *results,
        leans=table,
        fitted=FittedFold(traversal_model, recurring, fitted, leans),
    )


def _add_controls(
    rows: pd.DataFrame,
    requests: pd.DataFrame,
    live: LiveView,
    fitted: Mapping[str, RealtimeModel],
    leans: Mapping[str, Lean],
    config: RealtimeConfig,
) -> None:
    """Add leaned forecasts made with no, or another day's, earlier buses."""
    swapped = stand_in_days(list(rows["service_day"].unique()), config)
    for name, model in fitted.items():
        if model.uses_earlier_buses:
            hidden = _predict(model, requests, live.hide_earlier_buses())
            other = _predict(model, requests, live.swap_earlier_buses(swapped))
            rows[f"hidden_{name}"] = leans[name].apply(hidden)
            rows[f"wrongday_{name}"] = leans[name].apply(other)


def _add_ranges(
    rows: pd.DataFrame,
    requests: pd.DataFrame,
    live: LiveView,
    fitted: Mapping[str, RealtimeModel],
) -> None:
    """Add range forecasts of the models that make them."""
    for name, model in fitted.items():
        if hasattr(model, "predict_quantiles"):
            values = model.predict_quantiles(requests, live, RANGE_LEVELS)
            for column, level in enumerate(RANGE_LEVELS):
                rows[f"q{100 * level:.0f}_{name}"] = values[:, column]


def _add_parts(
    rows: pd.DataFrame,
    requests: pd.DataFrame,
    live: LiveView,
    models: Mapping[str, RealtimeModel],
    prepared: Prepared,
) -> None:
    """Split each forecast's error into leaving the stop before and the travel.

    Adds ``from_stop_id`` and, for each method that gives its parts,
    ``hold_<method>`` and ``travel_<method>``: seconds the bus took longer than
    forecast. At the first stop ``hold_`` is how late it left. ``hold_`` is NaN
    once the bus was seen to leave, and both are NaN if vehicles didn't measure
    the time needed.
    """
    visits = prepared.visits
    before = prepared.grid[rows["journey"], rows["position"] - 1]
    time = rows["time"].to_numpy(float)
    reached = visits["arrival"].to_numpy()[before] - time
    left = visits["left"].to_numpy()[before] - time
    at_first = rows["position"].eq(1).to_numpy()
    rows["from_stop_id"] = visits["stop_id"].to_numpy()[before]
    parts = {TRANSIT_BC: live.transit_bc_parts(requests)}
    for name, model in models.items():
        if hasattr(model, "predict_parts"):
            parts[name] = model.predict_parts(requests, live)
    for name, part in parts.items():
        late_reaching = np.where(
            at_first | part.saw_arrival, 0.0, reached - part.arrive_before
        )
        late_leaving = np.where(part.saw_departure, 0.0, left - part.leave_before)
        late = rows["actual"].to_numpy() - part.arrive
        rows[f"hold_{name}"] = np.where(
            part.saw_departure, np.nan, late_leaving - late_reaching
        )
        rows[f"travel_{name}"] = late - late_leaving


def big_slowdowns(
    requests: pd.DataFrame, live: LiveView, config: RealtimeConfig
) -> np.ndarray:
    """Flag requests whose segments ahead have just cost earlier buses 4 min (#69).

    Adds up, from the bus to the requested stop, how much slower than the
    recurring forecast the last three buses were on average.
    """
    recent = live.recent_traversals(SLOWDOWN_BUSES)
    lost = np.zeros((len(live), live.recurring_traversal.shape[1]))
    if len(recent):
        mean = (recent["traversal"] - recent["recurring"]).groupby(
            [recent["state"], recent["position"]]
        )
        mean = mean.mean()
        lost[
            mean.index.get_level_values(0).to_numpy("int64"),
            mean.index.get_level_values(1).to_numpy("int64"),
        ] = mean.to_numpy()
    total = np.cumsum(lost, axis=1)
    return (
        total[requests["state"], requests["position"]]
        >= 60 * config.big_slowdown_minutes
    )


# ---------------------------------------------------------------- the checks
def alter_future(
    frame: pd.DataFrame, time: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Return raw rows with everything published after a time changed at random."""
    frame = frame.copy()
    later = clock_seconds(frame["feed_timestamp"]) > time
    count = int(later.sum())
    for column in ("arrival_time", "departure_time", "timestamp"):
        if column in frame:
            move = pd.to_timedelta(rng.integers(-900, 901, count), unit="s")
            frame.loc[later, column] = frame.loc[later, column] + move
    for column in ("arrival_delay", "departure_delay"):
        if column in frame:
            frame.loc[later, column] += rng.integers(-900, 901, count)
    if "current_stop_sequence" in frame:
        frame.loc[later, "current_stop_sequence"] = rng.integers(1, 15, count)
        frame.loc[later, "current_status"] = rng.integers(0, 3, count)
    return frame.loc[~later | (rng.random(len(frame)) > 0.2)]


def changed_future_difference(
    trip_updates: pd.DataFrame,
    vehicle_updates: pd.DataFrame,
    stops: pd.DataFrame,
    rows: pd.DataFrame,
    keys: pd.DataFrame,
    fitted: FittedFold,
    config: RealtimeConfig,
    rng: np.random.Generator,
) -> float:
    """Return the largest change in any forecast at one minute if the future differs.

    Rebuilds the whole pipeline for one service day after altering every row
    published after the minute, then forecasts the same predictions again.

    Parameters
    ----------
    trip_updates, vehicle_updates : pandas.DataFrame
        Raw rows of the day's journeys.
    stops : pandas.DataFrame
        Static stops.
    rows : pandas.DataFrame
        The fold's predictions at one minute, with their ``raw_`` columns.
    keys : pandas.DataFrame
        ``trip_instance_key`` and ``stop_sequence`` of each row.
    fitted : FittedFold
        The fold's fitted models.
    config : RealtimeConfig
        Study definitions.
    rng : numpy.random.Generator
        Source of the changes.

    Returns
    -------
    float
        Largest absolute difference in seconds, or infinity if a forecast
        appears or disappears.
    """
    time = float(rows["time"].iloc[0])
    day = rows["service_day"].iloc[0].date()
    window = DataWindow("check", "", "", day, day)
    altered = prepare_window(
        alter_future(trip_updates, time, rng),
        alter_future(vehicle_updates, time, rng),
        stops,
        config,
        window,
    )
    index = pd.MultiIndex.from_frame(
        altered.visits[["trip_instance_key", "stop_sequence"]]
    )
    visit = index.get_indexer(pd.MultiIndex.from_frame(keys))
    if (visit < 0).any():
        return np.inf
    requests, states = make_requests(
        altered.visits[["journey", "position"]]
        .iloc[visit]
        .assign(visit=visit, time=rows["time"].to_numpy())
    )
    usable = altered.links.loc[altered.links["link_ok"]].reset_index(drop=True)
    traversal = np.full(len(altered.visits), np.nan)
    link_rows = np.full(len(altered.visits), -1)
    target = usable["visit"].to_numpy("int64")
    traversal[target] = fitted.recurring_traversal_model.predict(
        usable[list(REQUEST_COLUMNS)]
    )
    link_rows[target] = np.arange(len(usable))
    recurring = replace(
        fitted.recurring,
        traversal=traversal,
        link_rows=link_rows,
        requests=usable[list(DWELL_REQUEST_COLUMNS)],
    )
    live = LiveView(altered, states, recurring)
    again = {TRANSIT_BC: live.transit_bc(requests)["arrival"].to_numpy()}
    for name, model in fitted.models.items():
        again[name] = _predict(model, requests, live)
    largest = 0.0
    for name, values in again.items():
        original = rows[f"raw_{name}"].to_numpy()
        if (np.isfinite(values) != np.isfinite(original)).any():
            return np.inf
        if np.isfinite(values).any():
            largest = max(largest, float(np.nanmax(np.abs(values - original))))
    return largest


# ------------------------------------------------------------------- scoring
def methods_in(rows: pd.DataFrame) -> list[str]:
    """Return the methods with a ``lean_`` column, in order."""
    return [name[5:] for name in rows if name.startswith("lean_")]


def periods(rows: pd.DataFrame, config: RealtimeConfig) -> np.ndarray:
    """Label each prediction weekday peak, weekday off-peak, evening or weekend."""
    local = (EPOCH + pd.to_timedelta(rows["time"], unit="s")).dt.tz_localize("UTC")
    hour = local.dt.tz_convert(config.timezone).dt.hour.to_numpy()
    weekend = rows["service_day"].dt.dayofweek.ge(5).to_numpy()
    peak = ((hour >= 6) & (hour < 9)) | ((hour >= 15) & (hour < 18))
    evening = (hour >= 18) | (hour < config.service_day_start_hour)
    return np.select(
        [weekend, evening, peak],
        ["weekend", "evening", "weekday peak"],
        default="weekday off-peak",
    )


def day_bootstrap(
    difference: np.ndarray,
    days: np.ndarray,
    reference: float,
    config: RealtimeConfig,
) -> dict[str, float]:
    """Return a mean paired difference and its 95% interval over service days.

    Parameters
    ----------
    difference : numpy.ndarray
        Score of one method minus another, per prediction.
    days : numpy.ndarray
        Service day of each prediction; whole days are resampled.
    reference : float
        The other method's mean score, for the relative change.
    config : RealtimeConfig
        Supplies the number of draws and the seed.

    Returns
    -------
    dict of str to float
        ``delta``, ``low``, ``high``, and the same as a share of ``reference``:
        ``change``, ``change_low``, ``change_high``.
    """
    codes, names = pd.factorize(days)
    total, count = np.bincount(codes, difference), np.bincount(codes)
    draws = np.random.default_rng(config.seed).integers(
        0, len(names), (config.bootstrap_reps, len(names))
    )
    means = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    delta = total.sum() / count.sum()
    return {
        "delta": delta,
        "low": low,
        "high": high,
        "change": delta / reference,
        "change_low": low / reference,
        "change_high": high / reference,
    }


def summarise(
    rows: pd.DataFrame, version: str, config: RealtimeConfig
) -> dict[str, dict[str, float]]:
    """Return every headline measure for each method.

    Parameters
    ----------
    rows : pandas.DataFrame
        Common prediction rows.
    version : {'lean', 'raw'}
        Which forecasts to score.
    config : RealtimeConfig
        Study definitions.

    Returns
    -------
    dict
        Method to measures: ``atse``, ``atse_0_15``, ``mae_s``, ``bias_s``
        (positive when buses come later than predicted), ``benchmark_pct``,
        ``very_large_pct`` with its early and late parts, and ``jump_s``.
    """
    actual = rows["actual"].to_numpy()
    limit = config.large_error_tolerances * tolerance(actual, config)
    near = actual < BENCHMARK_EDGES[-1]
    bucket = np.digitize(actual[near], BENCHMARK_EDGES[1:-1])
    ordered = rows.sort_values(["visit", "time"])
    follows = ordered["visit"].diff().eq(0) & ordered["time"].diff().eq(
        config.sample_seconds
    )
    result = {}
    for name in methods_in(rows):
        predicted = rows[f"{version}_{name}"].to_numpy()
        late = actual - predicted
        score = atse_scores(predicted, actual, config)
        hit = (late[near] >= -BENCHMARK_EARLY[bucket]) & (
            late[near] <= BENCHMARK_LATE[bucket]
        )
        clock = ordered[f"{version}_{name}"] + ordered["time"]
        result[name] = {
            "atse": score.mean(),
            "atse_0_15": score[near].mean(),
            "mae_s": np.abs(late).mean(),
            "bias_s": late.mean(),
            "benchmark_pct": 100 * pd.Series(hit).groupby(bucket).mean().mean(),
            "very_large_pct": 100 * (np.abs(late) > limit).mean(),
            "very_large_early_pct": 100 * (-late > limit).mean(),
            "very_large_late_pct": 100 * (late > limit).mean(),
            "jump_s": clock.diff().abs()[follows].mean(),
        }
    return result


def score_predictions(
    after: pd.DataFrame, before: pd.DataFrame, config: RealtimeConfig
) -> dict[str, Any]:
    """Score every method on the predictions all of them made.

    Parameters
    ----------
    after, before : pandas.DataFrame
        All folds' predictions after and before departure.
    config : RealtimeConfig
        Study definitions.

    Returns
    -------
    dict
        Tables keyed by name: ``coverage``, ``summary``, ``paired``, ``by_ahead``,
        ``by_fold``, ``by_group``, ``by_stop``, ``by_day``, ``holidays``,
        ``before_departure``, ``controls``, ``ranges`` and ``parts``, plus the
        row and day counts.
    """
    names = methods_in(after)
    finite = np.isfinite(after[[f"lean_{name}" for name in names]])
    coverage = pd.DataFrame(
        {"method": names, "missing_rows": (~finite).sum().to_numpy()}
    )
    common = after.loc[finite.all(axis=1)].reset_index(drop=True)
    holiday = common["service_day"].isin([pd.Timestamp(d) for d in config.holidays])
    rows = common.loc[~holiday].reset_index(drop=True)
    for version in ("lean", "raw"):
        for name in names:
            rows[f"score_{version}_{name}"] = atse_scores(
                rows[f"{version}_{name}"].to_numpy(), rows["actual"].to_numpy(), config
            )
    days = rows["service_day"].to_numpy()

    summary = pd.concat(
        {
            version: pd.DataFrame(summarise(rows, version, config)).T
            for version in ("lean", "raw")
        },
        names=["version", "method"],
    ).reset_index()
    paired = []
    for version in ("lean", "raw"):
        for reference in names:
            other = rows[f"score_{version}_{reference}"]
            for name in names:
                if name != reference:
                    gap = rows[f"score_{version}_{name}"] - other
                    paired.append(
                        {"version": version, "method": name, "reference": reference}
                        | day_bootstrap(gap.to_numpy(), days, other.mean(), config)
                    )

    edges = np.asarray(config.report_edges_minutes, dtype=float)
    labels = [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])]
    bin_index = np.digitize(rows["actual"] / 60, edges[1:-1])
    rows["ahead"] = np.array(labels)[bin_index]
    rows["period"] = periods(rows, config)
    first_days = pd.Series(
        [window.first_day for window in config.dev_windows], dtype=object
    )
    window_index = np.searchsorted(
        pd.to_datetime(first_days).to_numpy(), days, side="right"
    )
    rows["weeks"] = np.array(["", "weeks 1-6", "weeks 7-9", "test"])[
        np.minimum(window_index, 3)
    ]
    test_start = pd.Timestamp(config.test_window.first_day)
    rows.loc[rows["service_day"].ge(test_start), "weeks"] = "test"
    rows["slowdown"] = np.where(rows["big_slowdown"], "after a big slowdown", "other")

    groups = pd.concat(
        {
            column: _by_group(rows, column, names, config)
            for column in ("weeks", "period", "slowdown")
        },
        names=["kind"],
    ).reset_index(level=0)
    return {
        "rows": len(rows),
        "days": int(rows["service_day"].nunique()),
        "holiday_rows": int(holiday.sum()),
        "incomplete_rows": int(len(after) - len(common)),
        "coverage": coverage,
        "summary": summary,
        "paired": pd.DataFrame(paired),
        "by_ahead": _by_group(rows, "ahead", names, config, order=labels),
        "by_fold": _by_group(rows, "fold", names, config),
        "by_day": _by_group(rows, "service_day", names, config),
        "by_group": groups,
        "by_stop": _by_group(rows, "stop_id", names, config),
        "holidays": _holidays(common.loc[holiday], config),
        "before_departure": _before(before, config),
        "controls": _controls(rows, config),
        "ranges": _ranges(rows, names),
        "parts": _parts(rows, before, names, config),
    }


def _by_group(
    rows: pd.DataFrame,
    column: str,
    names: Sequence[str],
    config: RealtimeConfig,
    order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return ATSE, MAE and bias by group, one row per group and method."""
    groups = rows[column]
    counts = groups.value_counts()
    records = []
    for version in ("lean", "raw"):
        for name in names:
            late = rows["actual"] - rows[f"{version}_{name}"]
            limit = config.large_error_tolerances * tolerance(rows["actual"], config)
            table = pd.DataFrame(
                {
                    "atse": rows[f"score_{version}_{name}"].groupby(groups).mean(),
                    "mae_s": late.abs().groupby(groups).mean(),
                    "bias_s": late.groupby(groups).mean(),
                    "median_late_s": late.groupby(groups).median(),
                    "very_large_pct": 100 * (late.abs() > limit).groupby(groups).mean(),
                }
            )
            table["rows"] = counts.reindex(table.index)
            table = table.rename_axis("group").reset_index()
            records.append(table.assign(version=version, method=name))
    result = pd.concat(records, ignore_index=True)
    if order is not None:
        rank = result["group"].map({name: i for i, name in enumerate(order)})
        result = result.assign(rank=rank).sort_values(
            ["version", "method", "rank"], kind="stable"
        )
        result = result.drop(columns="rank").reset_index(drop=True)
    return result


def _holidays(rows: pd.DataFrame, config: RealtimeConfig) -> pd.DataFrame:
    """Score holidays on their own."""
    if rows.empty:
        return pd.DataFrame()
    table = pd.DataFrame(summarise(rows, "lean", config)).T
    return table.rename_axis("method").reset_index().assign(rows=len(rows))


def _before(rows: pd.DataFrame, config: RealtimeConfig) -> pd.DataFrame:
    """Score predictions made before departure. They never decide anything."""
    names = [name for name in (TRANSIT_BC, RECURRING) if f"raw_{name}" in rows]
    holidays = [pd.Timestamp(day) for day in config.holidays]
    ready = np.isfinite(rows[[f"raw_{name}" for name in names]]).all(axis=1)
    rows = rows.loc[ready & ~rows["service_day"].isin(holidays)]
    actual = rows["actual"].to_numpy()
    records = []
    for name in names:
        predicted = rows[f"raw_{name}"].to_numpy()
        records.append(
            {
                "method": name,
                "rows": len(rows),
                "atse": atse_scores(predicted, actual, config).mean(),
                "mae_s": np.abs(actual - predicted).mean(),
                "bias_s": (actual - predicted).mean(),
            }
        )
    return pd.DataFrame(records)


def _controls(rows: pd.DataFrame, config: RealtimeConfig) -> pd.DataFrame:
    """Compare models with their own forecasts given no, or the wrong, buses."""
    actual, records = rows["actual"].to_numpy(), []
    days = rows["service_day"].to_numpy()
    for column in rows:
        if column.startswith("hidden_"):
            name = column.removeprefix("hidden_")
            hidden = atse_scores(rows[column].to_numpy(), actual, config)
            wrong = atse_scores(rows[f"wrongday_{name}"].to_numpy(), actual, config)
            own = rows[f"score_lean_{name}"].to_numpy()
            for label, score in (("today's buses", own), ("wrong day", wrong)):
                gap = day_bootstrap(score - hidden, days, hidden.mean(), config)
                records.append({"method": name, "given": label} | gap)
    return pd.DataFrame(records)


def _ranges(rows: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Return how often buses arrive inside each model's 50% and 80% ranges."""
    records = []
    for name in names:
        if f"q10_{name}" in rows:
            inside = {
                f"inside_{width}_pct": 100
                * rows["actual"].between(rows[f"q{a}_{name}"], rows[f"q{b}_{name}"])
                for width, a, b in ((50, 25, 75), (80, 10, 90))
            }
            records.append(
                {"method": name} | {key: v.mean() for key, v in inside.items()}
            )
    return pd.DataFrame(records)


def _parts(
    after: pd.DataFrame,
    before: pd.DataFrame,
    names: Sequence[str],
    config: RealtimeConfig,
) -> pd.DataFrame:
    """Summarise errors in departure, holding and travel time by stop.

    Uses forecasts without the lean, on rows where every method has the part.
    Holding and travel come from the scored predictions. Departure from the
    first stop comes from predictions made before it, because the bus has
    already left in the scored ones. ``stop_id`` is the stop left for departure
    and holding, and the stop reached for travel; ``all`` covers every stop.
    """
    names = [name for name in names if f"travel_{name}" in after]
    if not names:
        return pd.DataFrame()
    holidays = [pd.Timestamp(day) for day in config.holidays]
    early = before.loc[before["position"].eq(1) & ~before["service_day"].isin(holidays)]
    records = []
    for part, column, stop, rows in (
        ("departure", "hold", "from_stop_id", early),
        ("holding", "hold", "from_stop_id", after.loc[after["position"].gt(1)]),
        ("travel", "travel", "stop_id", after),
    ):
        columns = [f"{column}_{name}" for name in names]
        late = rows.loc[rows[columns].notna().all(axis=1), [stop, *columns]]
        for frame in (late.assign(**{stop: "all"}), late):
            groups = frame.groupby(stop)
            for name, values in zip(names, columns):
                table = pd.DataFrame(
                    {
                        "mae_s": frame[values].abs().groupby(frame[stop]).mean(),
                        "bias_s": groups[values].mean(),
                        "rows": groups.size(),
                    }
                )
                table = table.rename_axis("stop_id").reset_index()
                records.append(table.assign(part=part, method=name))
    return pd.concat(records, ignore_index=True)


def wrong_day_passes(controls: pd.DataFrame, config: RealtimeConfig) -> bool:
    """Return whether no model gains 1% or more from the wrong day's buses."""
    if controls.empty:
        return True
    wrong = controls.loc[controls["given"].eq("wrong day"), "change"]
    return bool((wrong > -config.min_improvement_to_keep).all())


# --------------------------------------------------------------- a whole run
@dataclass(frozen=True)
class RawWindow:
    """Raw rows of one window, kept for the changed-future check."""

    window: DataWindow
    trip_updates: pd.DataFrame
    vehicle_updates: pd.DataFrame
    stops: pd.DataFrame


@dataclass
class StudyRun:
    """Everything one run produces.

    Attributes
    ----------
    after, before : pandas.DataFrame
        Predictions of every fold, with each visit's ``trip_instance_key`` and
        ``stop_sequence``.
    leans : pandas.DataFrame
        Learned leans.
    checks : pandas.DataFrame
        ``check``, ``passed`` and ``detail``.
    metrics : dict
        Output of :func:`score_predictions`; empty if a check failed.
    audit : pandas.DataFrame
        Visits by service day and reason for leaving them out.
    """

    after: pd.DataFrame
    before: pd.DataFrame
    leans: pd.DataFrame
    checks: pd.DataFrame
    metrics: dict[str, Any]
    audit: pd.DataFrame


# Forked workers read the prepared data from here instead of copying it.
_SHARED: dict[str, Any] = {}


def _in_parallel(task: Callable[[Any], Any], items: Sequence[Any], jobs: int) -> list:
    """Map a module-level function over items, in forked workers if asked."""
    if jobs <= 1:
        return [task(item) for item in items]
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        return pool.map(task, items, chunksize=1)


def _fold_task(index: int) -> FoldResult:
    """Evaluate one fold from the shared data."""
    shared = _SHARED
    return evaluate_fold(
        shared["prepared"],
        shared["after"],
        shared["before"],
        shared["folds"][index],
        shared["labels"][index],
        shared["models"],
        shared["config"],
    )


def _future_task(item: tuple[int, int, pd.Timestamp, float]) -> float:
    """Run the changed-future check at one sampled minute."""
    number, fold, day, time = item
    shared = _SHARED
    config, visits = shared["config"], shared["prepared"].visits
    rows = shared["results"][fold].after
    rows = rows.loc[rows["service_day"].eq(day) & rows["time"].eq(time)]
    keys = visits.loc[rows["visit"], ["trip_instance_key", "stop_sequence"]]
    raw = next(
        raw
        for raw in shared["raw"]
        if raw.window.first_day <= day.date() <= raw.window.last_day
    )
    journeys = visits.loc[visits["service_day"].eq(day), "trip_instance_key"]
    wanted = set(journeys)
    frames = []
    for name, frame in (
        ("trips", raw.trip_updates),
        ("vehicles", raw.vehicle_updates),
    ):
        near = shared["raw_days"][name][id(raw)]
        frame = frame.iloc[near.get(day, np.empty(0, int))]
        text = frame["trip_id"].astype(str) + "|"
        text += frame["trip_start_timestamp"].astype(str)
        frames.append(frame.loc[text.isin(wanted)])
    return changed_future_difference(
        *frames,
        raw.stops,
        rows,
        keys,
        shared["results"][fold].fitted,
        config,
        np.random.default_rng([config.seed, number]),
    )


def _rows_by_service_day(frame: pd.DataFrame, config: RealtimeConfig) -> dict:
    """Index raw rows by the service day their journey starts on."""
    start = frame["trip_start_timestamp"]
    days = (start - pd.Timedelta(hours=config.service_day_start_hour)).dt.normalize()
    return frame.groupby(days.to_numpy()).indices


def run_folds(
    config: RealtimeConfig,
    raw: Sequence[RawWindow],
    models: Mapping[str, Callable[[], RealtimeModel]],
    *,
    split: str = "dev",
    approved: bool = False,
    jobs: int = 1,
    future_samples: int = FUTURE_SAMPLES,
) -> StudyRun:
    """Forecast every fold, run the charter's checks and then score.

    Parameters
    ----------
    config : RealtimeConfig
        Study definitions.
    raw : sequence of RawWindow
        Raw rows of each window of the split.
    models : mapping of str to callable
        Method name to a function returning an unfitted model. Transit BC is
        always included.
    split : {'dev', 'test'}, default 'dev'
        Folds to score.
    approved : bool, default False
        Whether the owner approved opening the locked test.
    jobs : int, default 1
        Folds and checks to run at once.
    future_samples : int, default 200
        Minutes at which to run the changed-future check.

    Returns
    -------
    StudyRun
        Predictions, checks and, if every check passed, scores.
    """
    if split == "test":
        check_test_access(config, approved=approved)
    _, folds = config.split(split)
    prepared = combine_windows(
        [
            prepare_window(
                part.trip_updates, part.vehicle_updates, part.stops, config, part.window
            )
            for part in raw
        ]
    )
    check_locked_days(prepared, config, split)
    after, before = scored_requests(prepared, config)
    labels = [f"{split}{number + 1}" for number in range(len(folds))]
    _SHARED.update(
        prepared=prepared,
        after=after,
        before=before,
        folds=folds,
        labels=labels,
        models=models,
        config=config,
        raw=raw,
    )
    try:
        results = _in_parallel(_fold_task, range(len(folds)), jobs)
        _SHARED["results"] = results
        _SHARED["raw_days"] = {
            "trips": {id(p): _rows_by_service_day(p.trip_updates, config) for p in raw},
            "vehicles": {
                id(p): _rows_by_service_day(p.vehicle_updates, config) for p in raw
            },
        }
        minutes = pd.concat(
            [
                result.after[["service_day", "time"]].drop_duplicates().assign(fold=i)
                for i, result in enumerate(results)
            ]
        ).sample(future_samples, random_state=config.seed)
        sampled = list(
            zip(
                range(len(minutes)),
                minutes["fold"],
                minutes["service_day"],
                minutes["time"],
            )
        )
        changes = _in_parallel(_future_task, sampled, jobs)
    finally:
        _SHARED.clear()
    all_after = pd.concat([result.after for result in results], ignore_index=True)
    all_before = pd.concat([result.before for result in results], ignore_index=True)
    for rows in (all_after, all_before):
        # Row numbers mean nothing outside this run, so name each visit too.
        visits = prepared.visits.loc[rows["visit"]]
        rows["trip_instance_key"] = pd.Categorical(visits["trip_instance_key"])
        rows["stop_sequence"] = visits["stop_sequence"].to_numpy()
    checks = _check_table(prepared, all_after, all_before, changes, config, split)
    metrics: dict[str, Any] = {}
    if checks["passed"].all():
        metrics = score_predictions(all_after, all_before, config)
        controls = metrics["controls"]
        if not wrong_day_passes(controls, config):
            metrics = {"controls": controls}
        wrong = controls.loc[controls["given"].eq("wrong day")] if len(controls) else []
        checks.loc[len(checks)] = {
            "check": "Wrong day",
            "passed": wrong_day_passes(controls, config),
            "detail": (
                "; ".join(
                    f"{row.method} {100 * row.change:+.2f}%"
                    for row in wrong.itertuples()
                )
                if len(wrong)
                else "no model uses earlier buses"
            ),
        }
    return StudyRun(
        after=all_after,
        before=all_before,
        leans=pd.concat([result.leans for result in results], ignore_index=True),
        checks=checks,
        metrics=metrics,
        audit=prepared.audit,
    )


def _check_table(
    prepared: Prepared,
    after: pd.DataFrame,
    before: pd.DataFrame,
    changes: Sequence[float],
    config: RealtimeConfig,
    split: str,
) -> pd.DataFrame:
    """List the checks made before scoring. Two raise earlier if they fail."""
    names = methods_in(after)
    finite = np.isfinite(after[[f"raw_{name}" for name in names]])
    largest = max(changes, default=0.0)
    days = after["service_day"]
    locked = [
        item
        for item in config.locked_days
        if not (split == "test" and item.study == config.study)
    ]
    bad_days = any(
        item.contains(prepared.visits["service_day"]).any() for item in locked
    )
    return pd.DataFrame(
        [
            {
                "check": "Publication times",
                "passed": True,  # LiveView raises when it finds a later row
                "detail": f"{len(after) + len(before):,} predictions looked up",
            },
            {
                "check": "Changed future",
                "passed": largest <= FUTURE_TOLERANCE_SECONDS,
                "detail": f"largest change {largest:.2g} s at {len(changes)} minutes",
            },
            {
                "check": "Cutoffs",
                "passed": True,  # evaluate_fold raises
                "detail": f"{after['fold'].nunique()} folds",
            },
            {
                "check": "Identical rows",
                "passed": bool(finite.all(axis=1).mean() > MIN_COMPLETE_SHARE),
                "detail": "missing "
                + ", ".join(f"{n} {int((~finite[f'raw_{n}']).sum())}" for n in names),
            },
            {
                "check": "Locked days",
                "passed": not bad_days,
                "detail": f"{days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}",
            },
        ]
    )
