"""Tests for the real-time harness on a small synthetic route.

Five stops, one bus every 30 min from 08:00 to 10:30 local, on five weeks of
days. The timetable allows 300 s a segment. Every bus loses a fixed extra time
per segment that depends on the day, so the right answers are easy to work out.
"""

import json
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import forecasting.realtime_forecast_eval as harness
from forecasting.delay_forecast_eval import chain_with_dwell_model
from forecasting.dwell_models import StopHoldDwell
from forecasting.realtime_forecast_display import make_run_figures
from forecasting.realtime_models import make_realtime_model

STUDY = Path(__file__).parents[3] / "experiments" / "hwy97_realtime_delays"
STOPS = [f"s{i}" for i in range(1, 6)]
SEGMENT, DEGREE = 300, 111_195.0
FIRST_DAY = pd.Timestamp("2026-09-14")
MODELS = {
    "P": partial(make_realtime_model, "recurring"),
    "R1": partial(make_realtime_model, "restarted"),
}


def study_config():
    return harness.RealtimeConfig.from_json(STUDY / "config.json")


@pytest.fixture(scope="module")
def config():
    """The study's settings on the synthetic calendar, with simple models."""
    window = harness.DataWindow(
        "synthetic",
        "2026-09-14 10:00:00",
        "2026-10-19 10:00:00",
        date(2026, 9, 14),
        date(2026, 10, 18),
    )
    return replace(
        study_config(),
        recurring_model="segment_median",
        recurring_dwell="stop_median",
        dev_windows=(window,),
        folds=(
            harness.DayRange(date(2026, 10, 5), date(2026, 10, 11)),
            harness.DayRange(date(2026, 10, 12), date(2026, 10, 18)),
        ),
        holidays=(date(2026, 10, 12),),
        bootstrap_reps=50,
    )


def extra_seconds(day):
    """Return how much slower than the timetable each segment is that day."""
    return 20 + 10 * ((day - FIRST_DAY).days % 4)


def raw_rows(days=35):
    """Build trip updates and vehicle positions of the synthetic service."""
    updates, pings = [], []
    for number in range(days):
        day = FIRST_DAY + pd.Timedelta(days=number)
        for run in range(6):
            start = day + pd.Timedelta(hours=8, minutes=30 * run)
            depart = start + pd.Timedelta(hours=7)  # UTC
            trip = f"t{run}"
            pace = SEGMENT + extra_seconds(day)
            for stop in range(5):
                planned = depart + pd.Timedelta(seconds=SEGMENT * stop)
                actual = depart + pd.Timedelta(seconds=30 + pace * stop)
                reports = [(depart - pd.Timedelta(minutes=45), planned)]
                # Twenty minutes ahead it says 60 s late; 30 s ahead the truth.
                reports.append(
                    (
                        max(actual - pd.Timedelta(minutes=20), reports[0][0]),
                        planned + pd.Timedelta(seconds=60),
                    )
                )
                reports.append((actual - pd.Timedelta(seconds=30), actual))
                for published, arrival in reports:
                    delay = int((arrival - planned).total_seconds())
                    updates.append(
                        {
                            "feed_timestamp": published,
                            "trip_id": trip,
                            "trip_start_timestamp": start,
                            "trip_schedule_relationship": 0,
                            "trip_route_id": "97-KEL",
                            "trip_direction_id": 0,
                            "stop_sequence": stop + 1,
                            "stop_id": STOPS[stop],
                            "schedule_relationship": 0,
                            "arrival_delay": delay,
                            "arrival_time": arrival,
                            "departure_delay": delay,
                            "departure_time": arrival,
                        }
                    )
            # Passing each stop without standing there; the last is never reached.
            for second in range(-60, 30 + 4 * pace, 15):
                moved = max(second - 30, 0) / pace
                pings.append(
                    {
                        "feed_timestamp": depart + pd.Timedelta(seconds=second + 5),
                        "timestamp": depart + pd.Timedelta(seconds=second),
                        "trip_id": trip,
                        "trip_start_timestamp": start,
                        "trip_route_id": "97-KEL",
                        "trip_direction_id": 0,
                        "vehicle_id": f"v{run}",
                        "position_latitude": 49 + moved * 3000 / DEGREE,
                        "position_longitude": -119.0,
                        "position_speed": 10.0,
                        "current_stop_sequence": int(moved) + (2 if second > 30 else 1),
                        "current_status": 2 if second > 30 else 1,
                        "stop_id": STOPS[min(int(moved) + (second > 30), 4)],
                    }
                )
    updates, pings = pd.DataFrame(updates), pd.DataFrame(pings)
    updates = updates.sort_values("feed_timestamp", kind="stable", ignore_index=True)
    return updates.assign(id=np.arange(len(updates))), pings


@pytest.fixture(scope="module")
def raw(config):
    updates, pings = raw_rows()
    stops = pd.DataFrame(
        {
            "stop_id": STOPS,
            "stop_lat": 49 + np.arange(5) * 3000 / DEGREE,
            "stop_lon": -119.0,
        }
    )
    return harness.RawWindow(config.dev_windows[0], updates, pings, stops)


def prepare(raw, config, updates=None, pings=None):
    return harness.prepare_window(
        raw.trip_updates if updates is None else updates,
        raw.vehicle_updates if pings is None else pings,
        raw.stops,
        config,
        raw.window,
    )


@pytest.fixture(scope="module")
def prepared(raw, config):
    return prepare(raw, config)


@pytest.fixture(scope="module")
def run(raw, config):
    return harness.run_folds(config, [raw], MODELS, future_samples=12)


def view(prepared, config, states, **options):
    links = prepared.links
    training = links.loc[links["train_exclusion_reason"].eq("included")]
    recurring = harness.fit_recurring(prepared, training, config)
    return harness.LiveView(prepared, states, recurring, **options)


def first_stop_row(prepared, day, run):
    """Return the first visit of a day's numbered run."""
    visits = prepared.visits
    chosen = visits["service_day"].eq(pd.Timestamp(day)) & visits["position"].eq(0)
    return visits.loc[chosen].sort_values("scheduled_departure").iloc[run]


# ------------------------------------------------------------ score and lean
def test_atse_matches_the_documented_examples():
    config = study_config()
    late, early = harness.atse_scores(
        np.array([480.0, 720.0]), np.array([600.0, 600.0]), config
    )
    assert late == pytest.approx(0.51, abs=0.005)
    assert early == pytest.approx(1.54, abs=0.005)


@pytest.mark.parametrize("sign", [-1, 1])
def test_very_large_errors_depend_on_time_ahead(sign):
    rows = pd.DataFrame(
        {
            "visit": [0, 1],
            "time": [0, 0],
            "actual": [600.0, 600.0],
            "lean_R0": [600 + sign * 5.9 * 60, 600 + sign * 5.7 * 60],
        }
    )
    scores = harness.summarise(rows, "lean", study_config())["R0"]
    assert scores["very_large_pct"] == 50
    side = "early" if sign > 0 else "late"
    assert scores[f"very_large_{side}_pct"] == 50


def test_lean_recovers_a_known_shift():
    config = study_config()
    rng = np.random.default_rng(0)
    actual = rng.uniform(600, 900, 20_000)
    # A quarter of buses come before the forecast minus 30 s.
    predicted = actual + 30 - 40 * (rng.random(len(actual)) - 0.25)
    lean = harness.fit_lean(predicted, actual, config)
    assert lean.shifts[3] == pytest.approx(-30, abs=2)
    leaned = harness.atse_scores(lean.apply(predicted), actual, config).mean()
    assert leaned < harness.atse_scores(predicted, actual, config).mean()


def test_lean_uses_the_time_shown_not_the_actual_time():
    config = study_config()
    # Shown 8 min ahead but 25 min away; shown 25 min ahead and right.
    predicted = np.r_[np.full(50, 480.0), np.full(50, 1500.0)]
    actual = np.full(100, 1500.0)
    lean = harness.fit_lean(predicted, actual, config)
    assert lean.apply(np.array([480.0]))[0] == pytest.approx(1500)
    assert lean.apply(np.array([1500.0]))[0] == pytest.approx(1500)


def test_lean_never_predicts_before_the_present():
    lean = harness.Lean(np.array([90.0, 270.0]), np.array([-60.0, -60.0]))
    assert lean.apply(np.array([-20.0, 10.0, 100.0])).tolist() == [0, 0, 40]


# -------------------------------------------------------- the bus's progress
def replay(headings, stopped=None, every=10):
    n = len(headings)
    times = np.arange(n) * float(every)
    return harness.bus_progress(
        np.zeros(n, int),
        times + 5,
        times,
        np.array(headings),
        np.zeros(n, bool) if stopped is None else np.array(stopped, bool),
    )


def test_progress_times_a_bus_that_passes_without_stopping():
    progress, traversals = replay([1, 1, 2, 2, 3, 3, 4])
    assert progress["left_previous"].tolist()[2:] == [15, 15, 35, 35, 55]
    # Stop 2 was left when it was passed, so the first finished segment ends there.
    assert traversals[["sequence", "left", "reached", "published"]].values.tolist() == [
        [2, 15, 35, 45],
        [3, 35, 55, 65],
    ]


def test_progress_times_a_bus_that_stands_at_a_stop():
    progress, traversals = replay([1, 2, 2, 2, 3], [1, 0, 1, 1, 0])
    assert progress["reached"].iloc[2:4].tolist() == [15, 15]
    assert traversals["reached"].tolist() == [15]
    assert traversals["published"].tolist() == [25]


def test_progress_steps_back_with_the_feed():
    progress, _ = replay([1, 2, 7, 7, 2, 3])
    assert progress["left_previous"].tolist()[1:] == [5, 15, 15, 5, 45]


# ------------------------------------------------------------ the live view
def test_truth_comes_from_vehicles_and_the_last_stop_has_no_close_score(
    prepared, config
):
    after, _ = harness.scored_requests(prepared, config)
    last = prepared.visits["position"].eq(4)
    assert prepared.visits.loc[last, "arrival_source"].eq("report").all()
    assert (
        prepared.visits.loc[prepared.visits["position"].between(1, 3)]["arrival_source"]
        .eq("vehicle")
        .all()
    )
    assert after.loc[after["position"].eq(4), "actual"].min() >= 360
    assert after.loc[after["position"].eq(3), "actual"].min() < 60
    assert after["time"].mod(60).eq(0).all()


def test_an_estimate_published_a_second_later_changes_nothing(raw, prepared, config):
    bus = first_stop_row(prepared, "2026-10-06", 2)
    time = int(bus["scheduled_departure"] // 60 * 60 + 300)
    visit = prepared.grid[bus["journey"], 3]
    request = pd.DataFrame({"visit": [visit], "time": [time]})
    states = pd.DataFrame({"journey": [bus["journey"]], "time": [time]})
    before = view(prepared, config, states).transit_bc(request)["arrival"].iloc[0]
    newer = raw.trip_updates.loc[
        raw.trip_updates["trip_start_timestamp"].eq(pd.Timestamp("2026-10-06 09:00"))
        & raw.trip_updates["stop_sequence"].eq(4)
    ].iloc[[0]]
    results = []
    for delay in (0, 1):
        published = harness.EPOCH + pd.Timedelta(seconds=time + delay)
        row = newer.assign(
            feed_timestamp=published,
            arrival_time=published + pd.Timedelta(hours=1),
            id=10**7,
        )
        updates = pd.concat([raw.trip_updates, row], ignore_index=True)
        changed = prepare(raw, config, updates=updates)
        live = view(changed, config, states)
        results.append(live.transit_bc(request)["arrival"].iloc[0])
    assert results[0] == 3600  # published exactly at t, so it counts
    assert results[1] == before


def test_restarted_equals_recurring_until_the_departure_is_published(prepared, config):
    bus = first_stop_row(prepared, "2026-10-06", 2)
    seen = prepared.positions.loc[
        prepared.positions["journey"].eq(bus["journey"])
        & prepared.positions["heading"].eq(2)
    ].iloc[0]["published"]
    rows = pd.DataFrame(
        {
            "visit": prepared.grid[bus["journey"], 3],
            "journey": bus["journey"],
            "position": 3,
            "time": [int(seen) - 1, int(seen)],
        }
    )
    requests, states = harness.make_requests(rows)
    live = view(prepared, config, states)
    usual = MODELS["P"]().predict(requests, live)
    restarted = MODELS["R1"]().predict(requests, live)
    assert restarted[0] == usual[0]
    # It left 30 s late, give or take half the gap between two positions.
    assert restarted[1] - usual[1] == pytest.approx(30, abs=8)


def test_a_bus_overdue_at_its_next_stop_pushes_later_stops_back(raw, prepared, config):
    """Hide a bus's later positions, as if it were stuck on its first segment."""
    bus = first_stop_row(prepared, "2026-10-06", 2)
    departed = bus["scheduled_departure"]
    pings = raw.vehicle_updates
    stuck = pings["trip_start_timestamp"].eq(pd.Timestamp("2026-10-06 09:00"))
    late = harness.clock_seconds(pings["timestamp"]) > departed + 200
    changed = prepare(raw, config, pings=pings.loc[~(stuck & late)])
    time = int(departed // 60 * 60 + 900)
    live = view(
        changed, config, pd.DataFrame({"journey": [bus["journey"]], "time": [time]})
    )
    arrivals = live.chain()[0]
    assert arrivals[1] == 0
    assert arrivals[2] == pytest.approx(live.recurring_traversal[0, 2])


def test_recurring_chain_equals_the_recurring_studys(prepared, config):
    """The no-live-data forecast must be the recurring study's own."""
    config = replace(config, recurring_dwell="stop_hold")
    links = prepared.links
    training = links.loc[links["train_exclusion_reason"].eq("included")]
    recurring = harness.fit_recurring(prepared, training, config)
    visits = prepared.visits.loc[prepared.visits["service_day"].eq("2026-10-06")]
    frame = visits.assign(
        is_first_stop=visits["position"].eq(0),
        anchor_time=harness.EPOCH + pd.to_timedelta(visits["anchor"], unit="s"),
        scheduled_arrival=harness.EPOCH
        + pd.to_timedelta(visits["scheduled_arrival"], unit="s"),
    )
    for name in ("anchor_time", "scheduled_arrival"):
        frame[name] = frame[name].dt.tz_localize("UTC")
    chosen = links.loc[links["visit"].isin(visits.index)]
    delay, _ = chain_with_dwell_model(
        frame,
        chosen,
        recurring.traversal[chosen["visit"].to_numpy("int64")],
        StopHoldDwell().fit(training),
    )
    time = int(visits["anchor"].min() // 60 * 60 - 3600)
    journeys = visits["journey"].unique()
    states = pd.DataFrame({"journey": journeys, "time": time})
    live = harness.LiveView(prepared, states, recurring)
    row = np.searchsorted(journeys, visits["journey"])
    ours = live.chain(restart=False)[row, visits["position"]] + time
    later = visits["position"].gt(0).to_numpy()
    expected = visits["scheduled_arrival"].to_numpy() + delay.to_numpy()
    assert ours[later] == pytest.approx(expected[later], abs=1e-3)


def test_each_stop_is_held_by_its_own_rule(prepared, config):
    """A rule learned at one stop must not be applied at the next."""

    class HoldAt:
        uses_arrival_delay = True

        def __init__(self, stop_id):
            self.stop_id = stop_id

        def predict(self, requests, arrival_delay_seconds=None):
            return np.where(requests["from_stop_id"].eq(self.stop_id), 100.0, 0.0)

    links = prepared.links
    training = links.loc[links["train_exclusion_reason"].eq("included")]
    fitted = harness.fit_recurring(prepared, training, config)
    visits = prepared.visits.loc[prepared.visits["service_day"].eq("2026-10-06")]
    visits = visits.loc[visits["journey"].eq(visits["journey"].iloc[0])]
    time = int(visits["anchor"].iloc[0] // 60 * 60 - 3600)
    states = pd.DataFrame({"journey": [visits["journey"].iloc[0]], "time": [time]})

    def arrivals(stop_id):
        recurring = replace(fitted, dwell=HoldAt(stop_id))
        return harness.LiveView(prepared, states, recurring).chain(restart=False)[0]

    plain = arrivals("none")
    for held in range(1, len(visits) - 1):
        extra = arrivals(visits["stop_id"].iloc[held])[1:] - plain[1:]
        later = visits["position"].to_numpy()[1:] > held
        assert extra == pytest.approx(np.where(later, 100.0, 0.0))


def test_an_earlier_bus_still_on_a_segment_is_not_offered(prepared, config):
    """Seen from one bus, the bus ahead counts only once its arrival shows."""
    ahead, behind = (first_stop_row(prepared, "2026-10-06", i) for i in (1, 2))
    finished = prepared.traversals.loc[
        prepared.traversals["journey"].eq(ahead["journey"])
    ].set_index("sequence")["published"]
    for offset, expected in ((-1, 0), (0, 1)):
        states = pd.DataFrame(
            {"journey": [behind["journey"]], "time": [finished[3] + offset]}
        )
        recent = view(prepared, config, states).recent_traversals(1)
        newest = recent.loc[recent["position"].eq(2)].iloc[0]
        pace = SEGMENT + extra_seconds(pd.Timestamp("2026-10-06"))
        assert newest["traversal"] == pytest.approx(pace, abs=15)
        # Before it shows, the newest is the bus before that, 30 min older.
        assert (newest["age"] < 900) == bool(expected)


def test_earlier_buses_can_be_hidden_or_swapped_for_another_day(prepared, config):
    bus = first_stop_row(prepared, "2026-10-06", 4)
    time = bus["scheduled_departure"]
    live = view(
        prepared, config, pd.DataFrame({"journey": [bus["journey"]], "time": [time]})
    )
    assert live.hide_earlier_buses().recent_traversals().empty
    swapped = live.swap_earlier_buses(
        {pd.Timestamp("2026-10-06"): pd.Timestamp("2026-10-07")}
    ).recent_traversals(1)
    today = live.recent_traversals(1)
    gap = extra_seconds(pd.Timestamp("2026-10-07")) - extra_seconds(
        pd.Timestamp("2026-10-06")
    )
    assert (swapped["traversal"] - today["traversal"]).mean() == pytest.approx(
        gap, abs=8
    )
    assert swapped["age"].between(0, 3600).all()


def test_own_traversals_are_the_segments_already_finished(prepared, config):
    bus = first_stop_row(prepared, "2026-10-06", 4)
    states = pd.DataFrame(
        {"journey": [bus["journey"]], "time": [bus["scheduled_departure"] + 900]}
    )
    live = view(prepared, config, states)
    own = live.own_traversals()
    assert own["position"].tolist() == [1, 2]
    assert live.buses["left_position"].iloc[0] == 2


# --------------------------------------------------------- folds and checks
def test_training_errors_come_from_weeks_the_recurring_model_has_not_seen(
    prepared, config, monkeypatch
):
    after, before = harness.scored_requests(prepared, config)
    seen = []
    original = harness.fit_recurring

    def spy(data, training, settings):
        seen.append(set(harness.training_weeks(training["service_day"])))
        return original(data, training, settings)

    class Recorder:
        learns, uses_earlier_buses = True, False
        trainings = []

        def fit(self, training):
            self.trainings.append(len(training.weeks))
            return self

        def predict(self, requests, live):
            return live.chain()[requests["state"], requests["position"]]

    monkeypatch.setattr(harness, "fit_recurring", spy)
    harness.evaluate_fold(
        prepared, after, before, config.folds[0], "dev1", {"m": Recorder}, config
    )
    weeks = sorted(pd.to_datetime(["2026-09-14", "2026-09-21", "2026-09-28"]))
    assert seen[:-1] == [set(weeks) - {week} for week in weeks]
    assert seen[-1] == set(weeks)
    # Fitted once on everything, then once without each week for its lean.
    assert Recorder.trainings == [3, 2, 2, 2]


def test_run_passes_its_checks_and_ranks_the_forecasts(run):
    assert run.checks["passed"].all(), run.checks.to_string()
    summary = run.metrics["summary"].set_index(["version", "method"])
    assert summary.loc[("raw", "R1"), "mae_s"] < summary.loc[("raw", "P"), "mae_s"]
    assert run.metrics["holiday_rows"] > 0
    assert run.metrics["days"] == 13
    for method in ("R0", "P", "R1"):
        assert (run.after[f"lean_{method}"] >= 0).all()


def test_transit_bc_can_be_scored_alone(run, config):
    others = ["_P", "_R1"]
    after, before = (
        rows[[c for c in rows if not c.endswith(tuple(others))]]
        for rows in (run.after, run.before)
    )
    metrics = harness.score_predictions(after, before, config)
    assert set(metrics["summary"]["method"]) == {"R0"}
    assert metrics["paired"].empty


def test_saved_predictions_name_their_visit(run):
    for rows in (run.after, run.before):
        visit = rows.groupby("visit", observed=True)
        assert visit["trip_instance_key"].nunique().eq(1).all()
        assert visit["stop_sequence"].nunique().eq(1).all()
        keys = rows[["trip_instance_key", "stop_sequence"]].drop_duplicates()
        assert len(keys) == rows["visit"].nunique()


def test_scores_are_the_plain_mean_over_common_rows(run, config):
    rows = run.after.loc[run.after["service_day"].ne("2026-10-12")]
    late = (rows["actual"] - rows["lean_R1"]) / 60
    size = np.where(late >= 0, late, -3 * late)
    expected = (size / (1.2 * np.sqrt(rows["actual"] / 60 + 0.5))).mean()
    summary = run.metrics["summary"].set_index(["version", "method"])["atse"]
    assert summary[("lean", "R1")] == pytest.approx(expected)
    paired = run.metrics["paired"].set_index(["version", "method", "reference"])
    assert paired.loc[("lean", "R1", "R0"), "delta"] == pytest.approx(
        summary[("lean", "R1")] - summary[("lean", "R0")]
    )


def test_figures_draw_every_method_and_leave_gaps_open(run):
    metrics = dict(run.metrics)
    days = metrics["by_day"]
    late = pd.to_datetime(days["group"]).ge("2026-10-10")
    moved = pd.to_datetime(days["group"]) + pd.Timedelta(days=30)
    metrics["by_day"] = days.assign(
        group=pd.to_datetime(days["group"]).where(~late, moved)
    )
    stops = run.after["stop_id"].unique().tolist()
    # A few trips start partway along, where others are held.
    parts = metrics["parts"]
    short = parts.loc[parts["part"].eq("departure") & parts["stop_id"].eq("s1")]
    metrics["parts"] = pd.concat(
        [parts, short.assign(stop_id="s3", rows=1)], ignore_index=True
    )
    figures = make_run_figures(run.after, metrics, stops)
    assert len(figures) == 5
    first = figures["error_parts_by_stop"].data[0]
    assert first.x[0] == "s1 (start)"
    for trace in figures["atse_by_day"].data:
        assert np.isnan(np.asarray(trace.y, dtype=float)).sum() == 1
    assert len(figures["atse_by_minutes_ahead"].data) == 3


class Leaky:
    """Reads the truth it should never see."""

    learns = uses_earlier_buses = False

    def fit(self, training):
        return self

    def predict(self, requests, live):
        truth = live._prepared.visits["arrival"].to_numpy()[requests["visit"]]
        return np.maximum(np.nan_to_num(truth - requests["time"]), 0)


def test_a_model_that_sees_the_future_is_caught_and_nothing_is_scored(raw, config):
    result = harness.run_folds(
        config, [raw], MODELS | {"leaky": Leaky}, future_samples=6
    )
    checks = result.checks.set_index("check")["passed"]
    assert not checks["Changed future"]
    assert result.metrics == {}


def test_wrong_day_check_fails_a_model_that_gains_from_any_bus(config):
    table = pd.DataFrame(
        {"method": "m", "given": ["today's buses", "wrong day"], "change": [-0.05, 0.0]}
    )
    assert harness.wrong_day_passes(table, config)
    assert not harness.wrong_day_passes(table.assign(change=[-0.05, -0.02]), config)


def test_stand_in_days_share_a_type_and_skip_holidays(config):
    days = pd.date_range("2026-10-12", "2026-10-18")
    pairs = harness.stand_in_days(days, config)
    assert pd.Timestamp("2026-10-12") not in pairs
    assert all((a.dayofweek >= 5) == (b.dayofweek >= 5) for a, b in pairs.items())
    assert all(a != b for a, b in pairs.items())


def test_a_journey_with_a_schedule_hours_off_is_left_out(raw, config):
    updates = raw.trip_updates.copy()
    day = updates["trip_start_timestamp"].eq(pd.Timestamp("2026-10-06 09:00"))
    updates.loc[day, "trip_start_timestamp"] += pd.Timedelta(hours=1)
    updates.loc[day, "trip_id"] = "moved"
    changed = prepare(raw, config, updates=updates)
    moved = changed.visits["trip_instance_key"].str.startswith("moved")
    assert not changed.visits.loc[moved, "reason"].eq("included").any()


# --------------------------------------------------------------- locked days
def test_study_config_is_consistent():
    config = study_config()
    assert [fold.first_day for fold in config.folds][0] == date(2026, 9, 28)
    assert config.test_window.first_day == date(2027, 1, 1)
    assert config.to_dict() == json.loads(json.dumps(config.to_dict()))


@pytest.mark.parametrize(
    "change",
    [
        {"archive_end": "2026-11-12 00:00:00"},
        {"archive_end": "2027-01-02 00:00:00"},
    ],
)
def test_a_development_window_cannot_reach_a_locked_day(change):
    config = study_config()
    windows = (replace(config.dev_windows[0], **change), config.dev_windows[1])
    with pytest.raises(ValueError, match="locked days"):
        replace(config, dev_windows=windows)


def test_the_test_window_must_stay_locked():
    config = study_config()
    with pytest.raises(ValueError, match="must be locked"):
        replace(config, locked_days=config.locked_days[:1])


def test_loaded_journeys_on_locked_days_are_refused(prepared, config):
    locked = (
        harness.DayRange(date(2026, 10, 6), date(2026, 10, 6), "other"),
        *config.locked_days,
    )
    changed = replace(config, locked_days=config.locked_days)
    object.__setattr__(changed, "locked_days", locked)
    with pytest.raises(PermissionError, match="locked days"):
        harness.check_locked_days(prepared, changed, "dev")
    with pytest.raises(PermissionError, match="locked days"):
        harness.check_locked_days(prepared, changed, "test")


def test_the_locked_test_needs_approval_and_a_finished_archive(raw, config):
    config = study_config()
    early, late = pd.Timestamp("2027-02-08 12:00"), pd.Timestamp("2027-02-09 00:00")
    with pytest.raises(PermissionError, match="approval"):
        harness.check_test_access(config, approved=False, now=late)
    with pytest.raises(PermissionError, match="archived"):
        harness.check_test_access(config, approved=True, now=early)
    harness.check_test_access(config, approved=True, now=late)
    with pytest.raises(PermissionError):
        harness.run_folds(config, [raw], MODELS, split="test")


# ------------------------------------------------------------- parts by stop
def part_rows(prepared, config, after, model):
    """Return one journey's rows with their errors split by stop."""
    rows = after.loc[after["service_day"].eq("2026-10-06")]
    rows = rows.loc[rows["journey"].eq(rows["journey"].iloc[0])].reset_index(drop=True)
    requests, states = harness.make_requests(rows)
    live = view(prepared, config, states)
    harness._add_parts(rows, requests, live, {"m": model}, prepared)
    rows["raw_m"] = model.predict(requests, live)
    return rows


class Nudged:
    """R1 with one segment's travel time changed."""

    def __init__(self, position=0, seconds=0.0):
        self.position, self.seconds = position, seconds

    def _traversal(self, live):
        traversal = live.recurring_traversal.copy()
        traversal[:, self.position] += self.seconds
        return traversal

    def predict(self, requests, live):
        arrivals = live.chain(self._traversal(live))
        return arrivals[requests["state"], requests["position"]]

    def predict_parts(self, requests, live):
        return live.chain_parts(requests, self._traversal(live))


def test_a_wrong_travel_time_shows_only_on_its_own_segment(prepared, config):
    after, _ = harness.scored_requests(prepared, config)
    plain = part_rows(prepared, config, after, Nudged())
    slow = part_rows(prepared, config, after, Nudged(2, 40.0))
    # While the bus is on the segment, "should have arrived by now" can hide it.
    ahead = plain["hold_m"].notna()
    assert ahead.any()
    change = (slow["travel_m"] - plain["travel_m"])[ahead]
    expected = np.where(plain["position"][ahead].eq(2), -40.0, 0.0)
    assert change.to_numpy() == pytest.approx(expected)
    change = (slow["hold_m"] - plain["hold_m"])[ahead]
    assert change.to_numpy() == pytest.approx(np.zeros(len(change)))


@pytest.mark.parametrize("method", ["R0", "m"])
def test_parts_add_up_to_the_arrival_error(prepared, config, method):
    after, _ = harness.scored_requests(prepared, config)
    rows = part_rows(prepared, config, after, Nudged(3, 25.0))
    requests, states = harness.make_requests(rows)
    live = view(prepared, config, states)
    estimate = live.transit_bc(requests)["arrival"].to_numpy()
    rows["late_R0"] = rows["actual"] - estimate
    rows["late_m"] = rows["actual"] - rows["raw_m"]
    checked = 0
    for _, state in rows.sort_values("position").groupby("time"):
        # From one stop to the next, the error grows by exactly the two parts.
        parts = state[f"hold_{method}"].fillna(0) + state[f"travel_{method}"]
        grown = state[f"late_{method}"].diff()
        assert parts.iloc[1:].to_numpy() == pytest.approx(
            grown.iloc[1:].to_numpy(), abs=1e-6
        )
        checked += len(state) - 1
    assert checked > 10


def test_departure_error_is_only_counted_at_the_first_stop(run):
    parts = run.metrics["parts"]
    assert set(parts["part"]) == {"departure", "holding", "travel"}
    assert set(parts["method"]) == {"R0", "P", "R1"}
    departure = parts.loc[parts["part"].eq("departure") & parts["stop_id"].ne("all")]
    assert set(departure["stop_id"]) == {"s1"}
    # Buses leave 30 s late and P expects them on time.
    assert departure.set_index("method").loc["P", "bias_s"] == pytest.approx(30, abs=8)
    holding = parts.loc[parts["part"].eq("holding") & parts["stop_id"].ne("all")]
    assert "s1" not in set(holding["stop_id"])
    same = parts.groupby(["part", "stop_id"])["rows"].nunique()
    assert same.eq(1).all()


def test_a_model_without_parts_is_still_scored(run, config):
    after = run.after.drop(columns=["hold_R1", "travel_R1"])
    metrics = harness.score_predictions(after, run.before, config)
    assert set(metrics["parts"]["method"]) == {"R0", "P"}
    assert set(metrics["summary"]["method"]) == {"R0", "P", "R1"}
