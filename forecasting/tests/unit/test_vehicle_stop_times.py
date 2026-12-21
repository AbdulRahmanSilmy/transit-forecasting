import pandas as pd
import pytest

from forecasting.vehicle_stop_times import (
    combine_arrival_times,
    position_arrival_times,
    vehicle_stop_times,
)

START = pd.Timestamp("2026-10-07 09:00")
INCOMING, STOPPED, IN_TRANSIT = 0, 1, 2


def _pings(
    rows: list[tuple[int, int, int]], trip_id: str = "a", vehicle_id: str = "bus1"
) -> pd.DataFrame:
    """Build pings from (seconds, stop sequence, status) rows."""
    frame = pd.DataFrame(rows, columns=["s", "current_stop_sequence", "current_status"])
    frame["timestamp"] = pd.Timestamp("2026-10-07 16:00") + pd.to_timedelta(
        frame.pop("s"), unit="s"
    )
    frame["stop_id"] = "stop" + frame["current_stop_sequence"].astype(str)
    return frame.assign(
        trip_id=trip_id, trip_start_timestamp=START, vehicle_id=vehicle_id
    )


def _seconds(times: pd.Series) -> list[float]:
    return (times - pd.Timestamp("2026-10-07 16:00")).dt.total_seconds().tolist()


def test_midpoint_of_bracketing_pings_for_arrival_and_departure():
    pings = _pings(
        [(0, 1, STOPPED), (20, 2, IN_TRANSIT), (36, 2, STOPPED), (50, 2, STOPPED)]
        + [(70, 3, IN_TRANSIT), (80, 3, STOPPED)]
    )

    result = vehicle_stop_times(pings.sample(frac=1, random_state=0))

    assert result["stop_sequence"].tolist() == [1, 2, 3]
    assert result["stop_id"].tolist() == ["stop1", "stop2", "stop3"]
    assert result["stopped"].all()
    assert result["arrival_status"].tolist() == ["no_ping_before", "ok", "ok"]
    assert _seconds(result["arrival_time"])[1:] == [28, 75]
    assert result["arrival_gap_seconds"].tolist()[1:] == [16, 10]
    assert result["departure_status"].tolist() == ["ok", "ok", "not_reached"]
    assert _seconds(result["departure_time"])[:2] == [10, 60]
    assert result["departure_time"].isna().tolist() == [False, False, True]
    assert result["trip_start_timestamp"].eq(START).all()


def test_bus_that_does_not_stop_arrives_and_departs_together():
    pings = _pings([(0, 1, STOPPED), (10, 2, IN_TRANSIT), (30, 3, IN_TRANSIT)])

    result = vehicle_stop_times(pings).set_index("stop_sequence")

    assert result["stopped"].tolist() == [True, False, False]
    assert _seconds(result.loc[[2], "arrival_time"]) == [20]
    assert _seconds(result.loc[[2], "departure_time"]) == [20]
    assert result.loc[3, "arrival_status"] == "not_reached"


def test_jump_over_stops_is_not_measured():
    pings = _pings([(0, 1, STOPPED), (10, 2, IN_TRANSIT), (30, 5, IN_TRANSIT)])

    result = vehicle_stop_times(pings).set_index("stop_sequence")

    assert result.loc[2:4, "arrival_status"].eq("sequence_jump").all()
    assert result.loc[2:4, "arrival_time"].isna().all()
    assert pd.isna(result.loc[3, "stop_id"])
    assert result.loc[1, "departure_status"] == "ok"


def test_returning_to_a_passed_stop_contradicts_its_arrival():
    pings = _pings(
        [(0, 2, IN_TRANSIT), (10, 3, IN_TRANSIT), (20, 2, IN_TRANSIT), (30, 2, STOPPED)]
    )

    result = vehicle_stop_times(pings)

    assert result["arrival_status"].iloc[0] == "contradicted"


@pytest.mark.parametrize(("gap", "status"), [(60, "ok"), (61, "gap_too_long")])
def test_gap_limit_is_inclusive(gap, status):
    pings = _pings([(0, 2, IN_TRANSIT), (gap, 2, STOPPED)])

    result = vehicle_stop_times(pings)

    assert result["arrival_status"].tolist() == [status]
    assert result["arrival_time"].notna().tolist() == [status == "ok"]
    assert result["arrival_after"].notna().all()


def test_moving_up_at_the_stop_keeps_the_first_arrival():
    pings = _pings(
        [(0, 2, IN_TRANSIT), (10, 2, STOPPED), (20, 2, INCOMING), (30, 3, IN_TRANSIT)]
    )

    result = vehicle_stop_times(pings)

    assert result["arrival_status"].iloc[0] == "ok"
    assert _seconds(result["arrival_time"])[0] == 5


def test_later_ping_before_the_stop_contradicts_the_event():
    # The feed moved on to stop 2 while the bus was still laying over at stop 1.
    pings = _pings(
        [(0, 1, STOPPED), (10, 2, IN_TRANSIT), (20, 1, STOPPED), (30, 2, IN_TRANSIT)]
        + [(40, 2, STOPPED)]
    )

    result = vehicle_stop_times(pings)

    assert result["departure_status"].tolist() == ["contradicted", "not_reached"]
    assert result["departure_time"].isna().all()
    assert result["arrival_status"].tolist() == ["no_ping_before", "ok"]


def test_journeys_and_vehicles_are_kept_apart():
    first = _pings([(0, 1, STOPPED), (10, 2, IN_TRANSIT)])
    swapped = _pings([(20, 2, STOPPED)], vehicle_id="bus2")
    other = _pings([(5, 1, STOPPED), (25, 2, IN_TRANSIT)], trip_id="b")

    result = vehicle_stop_times(pd.concat([other, swapped, first]))

    assert result["trip_id"].tolist() == ["a", "a", "b", "b"]
    assert _seconds(result["departure_time"].iloc[[0, 2]]) == [5, 15]
    assert result["arrival_status"].iloc[1] == "vehicle_changed"


def test_missing_values_empty_input_and_timezones():
    pings = _pings([(0, 1, STOPPED), (10, 2, IN_TRANSIT)])
    undated = pings.assign(trip_start_timestamp=pd.NaT)
    before = pings.copy()

    result = vehicle_stop_times(pd.concat([pings, undated]))
    aware = vehicle_stop_times(
        pings.assign(timestamp=pings["timestamp"].dt.tz_localize("UTC"))
    )

    assert len(result) == 2
    pd.testing.assert_frame_equal(pings, before)
    assert str(aware["departure_time"].dt.tz) == "UTC"
    assert aware["departure_time"].dt.tz_localize(None).equals(result["departure_time"])
    empty = vehicle_stop_times(pings.iloc[0:0])
    assert empty.empty and list(empty.columns) == list(result.columns)


def test_invalid_input_is_rejected():
    pings = _pings([(0, 1, STOPPED)])
    with pytest.raises(ValueError, match="vehicle_id"):
        vehicle_stop_times(pings.drop(columns="vehicle_id"))
    with pytest.raises(ValueError, match="max_gap_seconds"):
        vehicle_stop_times(pings, max_gap_seconds=0)


def _located(rows: list[tuple[int, int, int, float, float]]) -> pd.DataFrame:
    """Build pings from (seconds, sequence, status, metres north, speed) rows."""
    pings = _pings([row[:3] for row in rows])
    metres = [row[3] for row in rows]
    return pings.assign(
        position_latitude=49.9 + pd.Series(metres) / 111_195.0,
        position_longitude=-119.4,
        position_speed=[row[4] for row in rows],
    )


STOPS = pd.DataFrame({"stop_id": ["stop2"], "stop_lat": [49.9], "stop_lon": [-119.4]})


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # 100 m away at 10 m/s: 50 m cruising (5 s), then braking at 1 m/s² (10 s).
        ([(0, 2, IN_TRANSIT, -100, 10), (20, 2, STOPPED, 0, 0)], 15),
        # Never later than the first ping that shows the bus there.
        ([(0, 2, IN_TRANSIT, -100, 10), (12, 2, STOPPED, 0, 0)], 12),
        # Queueing at the first ping: keep the midpoint.
        ([(0, 2, IN_TRANSIT, -30, 1), (20, 2, STOPPED, 0, 0)], 10),
        # Passing without stopping: a quarter of the way there at the first ping.
        ([(0, 2, IN_TRANSIT, -50, 10), (20, 3, IN_TRANSIT, 150, 10)], 5),
    ],
)
def test_position_places_the_arrival_between_the_pings(rows, expected):
    pings = _located(rows)
    stop_times = vehicle_stop_times(pings)

    result = position_arrival_times(stop_times, pings, STOPS)

    assert _seconds(result)[0] == pytest.approx(expected, abs=0.01)


def test_position_is_missing_far_from_the_stop_or_without_a_stop():
    pings = _located([(0, 2, IN_TRANSIT, 900, 10), (20, 3, IN_TRANSIT, 700, 10)])
    stop_times = vehicle_stop_times(pings)

    assert position_arrival_times(stop_times, pings, STOPS).isna().all()
    assert position_arrival_times(stop_times, pings, STOPS.iloc[0:0]).isna().all()
    with pytest.raises(ValueError, match="braking"):
        position_arrival_times(stop_times, pings, STOPS, braking=0)


def test_combine_prefers_vehicles_and_drops_old_reports():
    minute = pd.Timedelta(minutes=1)
    noon = pd.Timestamp("2026-10-07 12:00")
    vehicle = pd.Series([noon, pd.NaT, pd.NaT, pd.NaT], index=[5, 6, 7, 8])
    report = pd.Series([noon + minute, noon, noon, pd.NaT], index=vehicle.index)
    published = pd.Series(
        [noon, noon - 5 * minute, noon - 5.1 * minute, noon], index=vehicle.index
    )

    result = combine_arrival_times(vehicle, report, published)

    assert result["source"].tolist() == ["vehicle", "report", "none", "none"]
    assert result["time"].tolist()[:2] == [noon, noon]
    assert result["time"].isna().tolist() == [False, False, True, True]
    assert result.index.equals(vehicle.index)
