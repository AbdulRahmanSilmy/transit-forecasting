import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pandas as pd
import pytest

from forecasting import (
    BacktestDataset,
    backtest_data,
    download_backtest_data,
    get_backtest_dataset,
)


class _FakeConnection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_downloads_vehicle_and_trip_updates_and_closes_connection(monkeypatch) -> None:
    connection = _FakeConnection()
    connect_calls = []
    query_calls = []
    vehicle_updates = pd.DataFrame({"id": [2, 1]})
    trip_updates = pd.DataFrame({"id": [4, 3]})

    def fake_connect(**parameters):
        connect_calls.append(parameters)
        return connection

    def fake_read_sql_query(query, conn, params):
        query_calls.append((query, conn, params))
        if "TRANSIT_VEHICLE_TABLE" in query:
            return vehicle_updates
        return trip_updates

    monkeypatch.setattr(backtest_data.mysql.connector, "connect", fake_connect)
    monkeypatch.setattr(backtest_data.pd, "read_sql_query", fake_read_sql_query)

    result_vehicle_updates, result_trip_updates = download_backtest_data(
        connection_parameters={
            "host": "example.test",
            "user": "reader",
            "password": "test-password",
            "database": "transitdb",
            "port": "3307",
        }
    )

    assert result_vehicle_updates is vehicle_updates
    assert result_trip_updates is trip_updates
    assert connect_calls == [
        {
            "host": "example.test",
            "user": "reader",
            "password": "test-password",
            "database": "transitdb",
            "port": 3307,
        }
    ]
    assert len(query_calls) == 2
    assert query_calls[0][0] == backtest_data._VEHICLE_UPDATES_QUERY
    assert query_calls[1][0] == backtest_data._TRIP_UPDATES_QUERY
    assert all(call[2] == {"lookback_hours": 3} for call in query_calls)
    assert all(call[1] is connection for call in query_calls)
    assert connection.closed


@pytest.mark.parametrize("overrides", [(True, False), (False, True), (True, True)])
def test_download_accepts_independent_query_overrides(monkeypatch, overrides) -> None:
    connection = _FakeConnection()
    vehicle, trip = pd.DataFrame({"id": [1]}), pd.DataFrame({"id": [2]})
    queries = (
        "SELECT * FROM TRANSIT_VEHICLE_TABLE "
        "WHERE feed_timestamp >= NOW() - INTERVAL %(lookback_hours)s HOUR "
        "AND trip_route_id = %(route_id)s "
        "AND trip_direction_id = %(direction_id)s ORDER BY id DESC",
        "SELECT * FROM TRANSIT_TRIP_TABLE WHERE id >= %(min_id)s ORDER BY id DESC",
    )
    query_params = (
        {"lookback_hours": 168, "route_id": "97-KEL", "direction_id": 0},
        {"min_id": 42},
    )
    read_sql = Mock(side_effect=(vehicle, trip))
    monkeypatch.setattr(
        backtest_data.mysql.connector, "connect", Mock(return_value=connection)
    )
    monkeypatch.setattr(backtest_data.pd, "read_sql_query", read_sql)

    result = download_backtest_data(
        connection_parameters={
            "host": "example.test",
            "user": "reader",
            "password": "test-password",
            "database": "transitdb",
            "port": 3306,
        },
        vehicle_query=queries[0] if overrides[0] else None,
        vehicle_query_params=query_params[0] if overrides[0] else None,
        trip_query=queries[1] if overrides[1] else None,
        trip_query_params=query_params[1] if overrides[1] else None,
    )

    assert result[0] is vehicle
    assert result[1] is trip
    defaults = (backtest_data._VEHICLE_UPDATES_QUERY, backtest_data._TRIP_UPDATES_QUERY)
    assert read_sql.call_args_list == [
        call(
            queries[index] if overridden else defaults[index],
            connection,
            params=query_params[index] if overridden else {"lookback_hours": 3},
        )
        for index, overridden in enumerate(overrides)
    ]
    assert connection.closed


@pytest.mark.parametrize("query_name", ["vehicle_query", "trip_query"])
@pytest.mark.parametrize("query", ["", " \n", 1])
def test_download_rejects_invalid_queries_before_connecting(
    monkeypatch, query_name, query
) -> None:
    connect = Mock()
    monkeypatch.setattr(backtest_data.mysql.connector, "connect", connect)

    with pytest.raises(ValueError, match=query_name):
        download_backtest_data(**{query_name: query})

    connect.assert_not_called()


@pytest.mark.parametrize("failing_query", [0, 1])
def test_download_closes_connection_when_a_query_fails(
    monkeypatch, failing_query
) -> None:
    connection = _FakeConnection()
    monkeypatch.setattr(
        backtest_data.mysql.connector, "connect", Mock(return_value=connection)
    )
    outcomes = [pd.DataFrame(), pd.DataFrame()]
    outcomes[failing_query] = RuntimeError("Query failed")
    monkeypatch.setattr(backtest_data.pd, "read_sql_query", Mock(side_effect=outcomes))

    with pytest.raises(RuntimeError, match="Query failed"):
        download_backtest_data(
            connection_parameters={
                "host": "example.test",
                "user": "reader",
                "password": "test-password",
                "database": "transitdb",
                "port": 3306,
            },
            vehicle_query="SELECT * FROM TRANSIT_VEHICLE_TABLE WHERE id >= %(min_id)s",
            vehicle_query_params={"min_id": 1},
            trip_query="SELECT * FROM TRANSIT_TRIP_TABLE WHERE id >= %(min_id)s",
            trip_query_params={"min_id": 2},
        )

    assert connection.closed


def test_download_requires_database_environment_variables(monkeypatch) -> None:
    for variable in (
        "TRANSIT_DB_HOST",
        "TRANSIT_DB_USER",
        "TRANSIT_DB_PASSWORD",
        "TRANSIT_DB_NAME",
        "TRANSIT_DB_PORT",
    ):
        monkeypatch.delenv(variable, raising=False)

    with pytest.raises(RuntimeError, match="TRANSIT_DB_HOST"):
        download_backtest_data()


@pytest.mark.parametrize("lookback_hours", [0, -1, 1.5, True])
def test_download_rejects_invalid_lookback_hours(lookback_hours) -> None:
    with pytest.raises(ValueError, match="lookback_hours"):
        download_backtest_data(vehicle_query_params={"lookback_hours": lookback_hours})


@pytest.mark.parametrize(
    ("dataset_id", "selected"), [(None, "newest"), ("older", "older")]
)
def test_get_dataset_selects_cache_without_credentials_or_downloads(
    tmp_path: Path, monkeypatch, dataset_id: str | None, selected: str
) -> None:
    vehicle, trip = pd.DataFrame({"id": [1]}), pd.DataFrame({"id": [2]})
    load = Mock(return_value=(vehicle, trip))
    monkeypatch.setattr(
        backtest_data,
        "list_backtest_datasets",
        Mock(return_value=pd.DataFrame({"dataset_id": ["newest", "older"]})),
    )
    monkeypatch.setattr(backtest_data, "load_backtest_dataset", load)
    monkeypatch.setattr(
        backtest_data,
        "_connection_parameters_from_env_file",
        Mock(side_effect=AssertionError("Cache must not read credentials")),
    )
    monkeypatch.setattr(
        backtest_data,
        "download_backtest_data",
        Mock(side_effect=AssertionError("Cache must not download")),
    )

    result = get_backtest_dataset(
        tmp_path,
        dataset_id=dataset_id,
        vehicle_query="ignored in cache mode",
        vehicle_query_params={"lookback_hours": 168},
        trip_query="ignored in cache mode",
        trip_query_params={"min_id": 42},
    )

    assert isinstance(result, BacktestDataset)
    assert result.directory == tmp_path / "backtests" / selected
    assert result.static_data_dir == result.directory / "static_gtfs"
    assert result.vehicle_updates is vehicle
    assert result.trip_updates is trip
    load.assert_called_once_with(result.directory)


@pytest.mark.parametrize(
    ("saved_ids", "dataset_id", "message"),
    [
        ([], None, "No saved backtests"),
        (["saved"], "missing", "Unknown backtest dataset"),
    ],
)
def test_get_dataset_reports_missing_cache_without_fallback(
    tmp_path: Path, monkeypatch, saved_ids, dataset_id, message: str
) -> None:
    monkeypatch.setattr(
        backtest_data,
        "list_backtest_datasets",
        Mock(return_value=pd.DataFrame({"dataset_id": saved_ids})),
    )
    download = Mock(side_effect=AssertionError("No fallback download"))
    monkeypatch.setattr(backtest_data, "download_backtest_data", download)

    with pytest.raises(FileNotFoundError, match=message):
        get_backtest_dataset(tmp_path, dataset_id=dataset_id)

    download.assert_not_called()


def test_get_dataset_propagates_corrupt_cache_errors(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        backtest_data,
        "list_backtest_datasets",
        Mock(return_value=pd.DataFrame({"dataset_id": ["saved"]})),
    )
    monkeypatch.setattr(
        backtest_data,
        "load_backtest_dataset",
        Mock(side_effect=ValueError("checksum mismatch")),
    )
    download = Mock(side_effect=AssertionError("No fallback download"))
    monkeypatch.setattr(backtest_data, "download_backtest_data", download)

    with pytest.raises(ValueError, match="checksum mismatch"):
        get_backtest_dataset(tmp_path)

    download.assert_not_called()


@pytest.fixture
def dataset_downloads(tmp_path: Path, monkeypatch):
    download = Mock(return_value=(pd.DataFrame({"id": [1]}), pd.DataFrame({"id": [2]})))
    static = Mock(return_value=tmp_path / "static-source")
    save = Mock(return_value=tmp_path / "backtests/new-snapshot")
    monkeypatch.setattr(backtest_data, "download_backtest_data", download)
    monkeypatch.setattr(backtest_data, "download_static_gtfs", static)
    monkeypatch.setattr(backtest_data, "save_backtest_dataset", save)
    return download, static, save


def test_get_dataset_downloads_and_saves_matching_static_gtfs(
    tmp_path: Path, dataset_downloads
) -> None:
    download, static, save = dataset_downloads

    result = get_backtest_dataset(
        tmp_path,
        source="download",
        dataset_id="new-snapshot",
        vehicle_query_params={"lookback_hours": 24},
        trip_query_params={"lookback_hours": 24},
    )

    download.assert_called_once_with(
        connection_parameters=None,
        vehicle_query=None,
        vehicle_query_params={"lookback_hours": 24},
        trip_query=None,
        trip_query_params={"lookback_hours": 24},
    )
    static.assert_called_once_with(tmp_path / "static_gtfs_cache")
    save.assert_called_once_with(
        tmp_path / "backtests",
        *download.return_value,
        static.return_value,
        dataset_id="new-snapshot",
        lookback_hours=24,
        source="database",
    )
    assert result.directory == save.return_value
    assert result.vehicle_updates is download.return_value[0]
    assert result.trip_updates is download.return_value[1]


def test_get_dataset_forwards_custom_queries(tmp_path: Path, dataset_downloads) -> None:
    vehicle_query = (
        "SELECT * FROM TRANSIT_VEHICLE_TABLE "
        "WHERE feed_timestamp >= NOW() - INTERVAL %(lookback_hours)s HOUR "
        "AND trip_route_id = %(route_id)s AND trip_direction_id = %(direction_id)s"
    )
    vehicle_query_params = {
        "lookback_hours": 168,
        "route_id": "97-KEL",
        "direction_id": 0,
    }
    trip_query = "SELECT * FROM TRANSIT_TRIP_TABLE"

    get_backtest_dataset(
        tmp_path,
        source="download",
        vehicle_query=vehicle_query,
        vehicle_query_params=vehicle_query_params,
        trip_query=trip_query,
    )

    dataset_downloads[0].assert_called_once_with(
        connection_parameters=None,
        vehicle_query=vehicle_query,
        vehicle_query_params=vehicle_query_params,
        trip_query=trip_query,
        trip_query_params=None,
    )


def test_get_dataset_reads_file_overrides_without_changing_environment(
    tmp_path: Path, monkeypatch, dataset_downloads
) -> None:
    for variable in backtest_data._CONNECTION_ENV_VARS.values():
        monkeypatch.setenv(variable, "environment")
    env_file = tmp_path / "settings.env"
    env_file.write_text(
        "# Database settings\n\nexport TRANSIT_DB_HOST='file.example.test'\n"
        "TRANSIT_DB_PASSWORD='two words'\n"
        "R2_BUCKET=unrelated-setting\n"
    )
    original_environment = dict(os.environ)

    get_backtest_dataset(tmp_path, source="download", env_file=env_file)

    parameters = dataset_downloads[0].call_args.kwargs["connection_parameters"]
    assert parameters == {
        "host": "file.example.test",
        "password": "two words",
        "user": "environment",
        "database": "environment",
        "port": "environment",
    }
    assert dict(os.environ) == original_environment


@pytest.mark.parametrize(
    "content",
    [
        "TRANSIT_DB_HOST",
        "TRANSIT_DB_HOST=two words",
        "TRANSIT_DB_HOST=",
        "TRANSIT_DB_HOST='unclosed",
    ],
)
def test_get_dataset_reports_malformed_environment_files(
    tmp_path: Path, dataset_downloads, content: str
) -> None:
    env_file = tmp_path / "settings.env"
    env_file.write_text(content)

    with pytest.raises(ValueError):
        get_backtest_dataset(tmp_path, source="download", env_file=env_file)

    for operation in dataset_downloads:
        operation.assert_not_called()


def test_get_dataset_missing_optional_file_uses_existing_environment(
    tmp_path: Path, dataset_downloads
) -> None:
    get_backtest_dataset(tmp_path, source="download", env_file=tmp_path / "absent.env")

    dataset_downloads[0].assert_called_once_with(
        connection_parameters=None,
        vehicle_query=None,
        vehicle_query_params={"lookback_hours": 48},
        trip_query=None,
        trip_query_params={"lookback_hours": 48},
    )


@pytest.mark.parametrize("failing_operation", [0, 1])
def test_get_dataset_does_not_save_failed_downloads(
    tmp_path: Path, dataset_downloads, failing_operation: int
) -> None:
    dataset_downloads[failing_operation].side_effect = OSError("Download failed")

    with pytest.raises(OSError, match="Download failed"):
        get_backtest_dataset(tmp_path, source="download")

    dataset_downloads[2].assert_not_called()


def test_get_dataset_rejects_unknown_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Choose source"):
        get_backtest_dataset(tmp_path, source="other")


def test_get_dataset_r2_loads_both_tables_and_saves_snapshot(
    tmp_path: Path, monkeypatch, dataset_downloads
) -> None:
    _, static, save = dataset_downloads
    frames = {
        "vehicle_updates": pd.DataFrame({"id": [1]}),
        "trip_updates": pd.DataFrame({"id": [2]}),
    }
    load = Mock(side_effect=lambda table, **_: frames[table])
    monkeypatch.setattr(backtest_data, "load_archive_updates", load)
    info = {"content_hash": "abc", "feed_version": "v"}
    as_of = Mock(return_value=(tmp_path / "archived", info))
    monkeypatch.setattr(backtest_data, "get_static_gtfs_as_of", as_of)

    result = get_backtest_dataset(
        tmp_path,
        source="r2",
        dataset_id="r2-snapshot",
        env_file=tmp_path / ".env",
        archive_start="2026-09-01",
        archive_end="2026-09-02 23:59:59",
        route_id="97-KEL",
        direction_id=0,
    )

    expected = {
        "start": "2026-09-01",
        "end": "2026-09-02 23:59:59",
        "route_id": "97-KEL",
        "direction_id": 0,
        "env_file": tmp_path / ".env",
    }
    assert load.call_args_list == [
        call("vehicle_updates", **expected),
        call("trip_updates", **expected),
    ]
    as_of.assert_called_once_with(
        "2026-09-01", tmp_path / "static_gtfs_cache", env_file=tmp_path / ".env"
    )
    static.assert_not_called()
    save.assert_called_once_with(
        tmp_path / "backtests",
        frames["vehicle_updates"],
        frames["trip_updates"],
        tmp_path / "archived",
        dataset_id="r2-snapshot",
        source="r2",
        static_gtfs_info={"selection": "archived_as_of_start", **info},
    )
    assert result.trip_updates is frames["trip_updates"]


@pytest.fixture
def r2_window(monkeypatch):
    monkeypatch.setattr(
        backtest_data,
        "load_archive_updates",
        Mock(return_value=pd.DataFrame({"id": [1]})),
    )
    return {"source": "r2", "archive_start": "2026-06-01", "archive_end": "2026-06-02"}


def test_get_dataset_r2_auto_falls_back_to_current_static_with_warning(
    tmp_path: Path, monkeypatch, dataset_downloads, r2_window
) -> None:
    _, static, save = dataset_downloads
    static.return_value = tmp_path / "static_gtfs_cache" / "zipsha"
    monkeypatch.setattr(
        backtest_data,
        "get_static_gtfs_as_of",
        Mock(side_effect=LookupError("No static GTFS was archived by 2026-06-01.")),
    )

    with pytest.warns(UserWarning, match="today's static GTFS"):
        get_backtest_dataset(tmp_path, **r2_window)

    static.assert_called_once_with(tmp_path / "static_gtfs_cache")
    info = save.call_args.kwargs["static_gtfs_info"]
    assert info["selection"] == "current"
    assert info["reason"] == "window_predates_archive"
    assert info["zip_sha256"] == "zipsha"


def test_get_dataset_r2_archived_mode_raises_before_the_archive(
    tmp_path: Path, monkeypatch, dataset_downloads, r2_window
) -> None:
    monkeypatch.setattr(
        backtest_data,
        "get_static_gtfs_as_of",
        Mock(side_effect=LookupError("No static GTFS was archived")),
    )

    with pytest.raises(LookupError):
        get_backtest_dataset(tmp_path, static_gtfs="archived", **r2_window)

    dataset_downloads[1].assert_not_called()
    dataset_downloads[2].assert_not_called()


def test_get_dataset_r2_current_mode_skips_the_archive(
    tmp_path: Path, monkeypatch, dataset_downloads, r2_window
) -> None:
    as_of = Mock(side_effect=AssertionError("archive not used"))
    monkeypatch.setattr(backtest_data, "get_static_gtfs_as_of", as_of)

    get_backtest_dataset(tmp_path, static_gtfs="current", **r2_window)

    info = dataset_downloads[2].call_args.kwargs["static_gtfs_info"]
    assert (info["selection"], info["reason"]) == ("current", "requested")


def test_get_dataset_r2_rejects_unknown_static_mode(
    tmp_path: Path, dataset_downloads, r2_window
) -> None:
    with pytest.raises(ValueError, match="static_gtfs"):
        get_backtest_dataset(tmp_path, static_gtfs="latest", **r2_window)


def test_get_dataset_r2_replays_existing_snapshot_without_archive_access(
    tmp_path: Path, monkeypatch, dataset_downloads
) -> None:
    saved = tmp_path / "backtests/saved"
    saved.mkdir(parents=True)
    _write_window_metadata(
        saved, "2026-09-01T00:00:05+00:00", "2026-09-02T23:59:50+00:00"
    )
    load = Mock(side_effect=AssertionError("No archive access"))
    replay = Mock(return_value=SimpleNamespace(directory=saved))
    monkeypatch.setattr(backtest_data, "load_archive_updates", load)
    original = backtest_data.get_backtest_dataset

    def fake_get(data_dir, **kwargs):
        if kwargs.get("source") == "cache":
            return replay(data_dir, **kwargs)
        return original(data_dir, **kwargs)

    monkeypatch.setattr(backtest_data, "get_backtest_dataset", fake_get)

    result = original(
        tmp_path,
        source="r2",
        dataset_id="saved",
        archive_start="2026-09-01",
        archive_end="2026-09-02 23:59:59",
    )

    assert result is replay.return_value
    replay.assert_called_once_with(
        tmp_path, source="cache", dataset_id="saved", recover_trip_starts=True
    )
    for operation in dataset_downloads:
        operation.assert_not_called()


def _write_window_metadata(directory: Path, first: str, last: str) -> None:
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "vehicle_start_utc": first,
                "vehicle_end_utc": last,
                "trip_start_utc": first,
                "trip_end_utc": last,
            }
        )
    )


def test_get_dataset_r2_rejects_saved_snapshot_from_another_window(
    tmp_path: Path, monkeypatch, dataset_downloads
) -> None:
    saved = tmp_path / "backtests/saved"
    saved.mkdir(parents=True)
    _write_window_metadata(
        saved, "2026-05-25T05:26:59+00:00", "2026-07-10T22:14:15+00:00"
    )
    monkeypatch.setattr(
        backtest_data,
        "load_archive_updates",
        Mock(side_effect=AssertionError("No archive access")),
    )
    original = backtest_data.get_backtest_dataset
    monkeypatch.setattr(
        backtest_data,
        "get_backtest_dataset",
        lambda data_dir, **kwargs: SimpleNamespace(directory=saved),
    )

    with pytest.raises(ValueError, match="outside the requested window"):
        original(
            tmp_path,
            source="r2",
            dataset_id="saved",
            archive_start="2026-09-11 22:14:35",
            archive_end="2026-11-10 22:14:17",
        )


def test_get_dataset_r2_requires_window(tmp_path: Path, dataset_downloads) -> None:
    with pytest.raises(ValueError, match="archive_start and archive_end"):
        get_backtest_dataset(tmp_path, source="r2", archive_start="2026-09-01")


def _post_midnight_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Stored before data_ingestion 0.4.1: 00:14 local (07:14 UTC) has no descriptor.
    trip = pd.DataFrame(
        {
            "id": [1],
            "feed_timestamp": pd.to_datetime(["2026-11-05 07:00"]),
            "trip_id": ["late"],
            "trip_start_timestamp": pd.to_datetime([None]),
            "stop_sequence": [1],
            "arrival_time": pd.to_datetime(["2026-11-05 07:15"]),
            "arrival_delay": [60],
            "departure_time": pd.to_datetime(["2026-11-05 07:15"]),
            "departure_delay": [60],
        }
    )
    vehicle = pd.DataFrame(
        {
            "trip_id": ["late"],
            "trip_start_timestamp": pd.to_datetime([None]),
            "timestamp": pd.to_datetime(["2026-11-05 07:20"]),
            "feed_timestamp": pd.to_datetime(["2026-11-05 07:20"]),
        }
    )
    return vehicle, trip


@pytest.mark.parametrize("recover", [True, False])
def test_get_dataset_recovers_post_midnight_trip_starts(
    tmp_path: Path, monkeypatch, recover: bool
) -> None:
    vehicle, trip = _post_midnight_tables()
    monkeypatch.setattr(
        backtest_data,
        "list_backtest_datasets",
        Mock(return_value=pd.DataFrame({"dataset_id": ["saved"]})),
    )
    monkeypatch.setattr(
        backtest_data, "load_backtest_dataset", Mock(return_value=(vehicle, trip))
    )

    result = get_backtest_dataset(tmp_path, recover_trip_starts=recover)

    if recover:
        expected = pd.Timestamp("2026-11-05 00:14")
        assert result.trip_updates["trip_start_timestamp"].iloc[0] == expected
        assert result.vehicle_updates["trip_start_timestamp"].iloc[0] == expected
        assert result.trip_updates["trip_start_recovered"].all()
        assert result.vehicle_updates["trip_start_recovered"].all()
    else:
        assert result.trip_updates is trip
        assert result.vehicle_updates is vehicle
    assert trip["trip_start_timestamp"].isna().all()
