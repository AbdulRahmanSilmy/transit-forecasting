from __future__ import annotations

import io
import json
import os
import zipfile
from datetime import datetime, timezone

import pytest

from data_ingestion import static_gtfs

# pylint: disable=missing-docstring

_TABLES = {
    "stops.txt": b"stop_id\n1\n",
    "routes.txt": b"route_id\n97-KEL\n",
    "trips.txt": b"trip_id,route_id,service_id\nt1,97-KEL,s1\n",
    "stop_times.txt": b"trip_id,stop_id,stop_sequence\nt1,1,1\n",
    "calendar_dates.txt": b"service_id,date,exception_type\ns1,20261206,1\n",
    "feed_info.txt": (
        "﻿feed_publisher_name,feed_version,feed_start_date,feed_end_date\n"
        "Consat,202612060/x,20261204,20261219\n"
    ).encode("utf-8"),
}
_FETCHED_AT = datetime(2026, 12, 6, 10, 0, 5, tzinfo=timezone.utc)


def _zip(tables=None, *, member_time=(2026, 12, 5, 22, 53, 14), reverse=False):
    buffer = io.BytesIO()
    items = sorted((tables or _TABLES).items(), reverse=reverse)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in items:
            archive.writestr(zipfile.ZipInfo(name, date_time=member_time), data)
    return buffer.getvalue()


class MemoryStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.puts: list[str] = []

    def size(self, key):
        return len(self.objects[key]) if key in self.objects else None

    def put(self, key, data, content_type):
        assert content_type in ("application/zip", "application/json")
        self.objects[key] = data
        self.puts.append(key)


def _feed(data=None, fetched_at=_FETCHED_AT, **kwargs):
    return static_gtfs.FetchedFeed(data=data or _zip(), fetched_at=fetched_at, **kwargs)


def test_content_hash_ignores_member_times_and_order_but_not_content():
    first = _zip()
    second = _zip(member_time=(2026, 12, 6, 1, 0, 0), reverse=True)
    assert first != second
    one = static_gtfs.inspect_feed(first)
    two = static_gtfs.inspect_feed(second)
    assert one.content_hash == two.content_hash
    assert one.zip_sha256 != two.zip_sha256
    changed = static_gtfs.inspect_feed(
        _zip({**_TABLES, "calendar_dates.txt": b"service_id,date,exception_type\n"})
    )
    assert changed.content_hash != one.content_hash


def test_inspect_feed_reads_feed_info_without_bom():
    version = static_gtfs.inspect_feed(_zip())
    assert version.feed_version == "202612060/x"
    assert (version.feed_start_date, version.feed_end_date) == ("20261204", "20261219")
    assert version.tables == tuple(sorted(_TABLES))


def test_inspect_feed_allows_missing_feed_info():
    tables = {k: v for k, v in _TABLES.items() if k != "feed_info.txt"}
    assert static_gtfs.inspect_feed(_zip(tables)).feed_version is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b'{"error": "nope"}', "not a zip"),
        (
            _zip({k: v for k, v in _TABLES.items() if k != "stop_times.txt"}),
            "stop_times",
        ),
        (
            _zip({k: v for k, v in _TABLES.items() if k != "calendar_dates.txt"}),
            "calendar.txt or calendar_dates.txt",
        ),
    ],
)
def test_inspect_feed_rejects_invalid_archives(data, message):
    with pytest.raises(ValueError, match=message):
        static_gtfs.inspect_feed(data)


def test_keys_use_utc():
    local = datetime.fromisoformat("2026-12-05T23:30:00-07:00")
    assert static_gtfs.fetch_key(local) == (
        "static_gtfs/fetches/date=2026-12-06/063000Z.json"
    )
    assert static_gtfs.version_key("abc") == "static_gtfs/versions/content=abc/gtfs.zip"
    with pytest.raises(ValueError):
        static_gtfs.fetch_key(datetime(2026, 12, 6))


def test_archive_feed_uploads_a_version_once_and_records_every_fetch():
    store = MemoryStore()
    first = static_gtfs.archive_feed(store, _feed(url="u", last_modified="lm"))
    digest = first["content_hash"]
    assert first["new_version"] and first["record_written"]
    assert store.objects[static_gtfs.version_key(digest)] == _zip()
    meta = json.loads(store.objects[static_gtfs.version_key(digest, "version.json")])
    assert meta["first_fetched_at"] == "2026-12-06T10:00:05+00:00"
    assert meta["feed_version"] == "202612060/x"

    # Same tables re-zipped a day later: no new upload, a new record.
    later = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
    second = static_gtfs.archive_feed(
        store, _feed(_zip(member_time=(2026, 12, 6, 22, 0, 0)), fetched_at=later)
    )
    assert second["content_hash"] == digest
    assert not second["new_version"]
    record = json.loads(store.objects[static_gtfs.fetch_key(later)])
    assert record["content_hash"] == digest and record["new_version"] is False
    assert sum(key.endswith("gtfs.zip") for key in store.puts) == 1

    # Repeating a fetch time (a re-run backfill) does not rewrite its record.
    puts = len(store.puts)
    again = static_gtfs.archive_feed(store, _feed(fetched_at=later))
    assert not again["record_written"] and len(store.puts) == puts


def test_archive_feed_rejects_invalid_data_without_writing():
    store = MemoryStore()
    with pytest.raises(ValueError):
        static_gtfs.archive_feed(store, _feed(b"<html>error</html>"))
    assert not store.objects


def test_archive_feed_fails_when_the_stored_size_differs():
    class TruncatingStore(MemoryStore):
        def put(self, key, data, content_type):
            super().put(key, data[:-1], content_type)

    with pytest.raises(RuntimeError, match="stored"):
        static_gtfs.archive_feed(TruncatingStore(), _feed())


def test_download_feed_reads_headers():
    class Response:
        content = _zip()
        headers = {
            "Last-Modified": "Sun, 06 Dec 2026 05:53:17 GMT",
            "Content-Disposition": "attachment; filename=abc_gtfs_20261206_055315.zip",
        }

        def raise_for_status(self):
            pass

    class Session:
        def get(self, url, timeout):
            assert timeout == static_gtfs.DOWNLOAD_TIMEOUT_SECONDS
            self.url = url
            return Response()

    feed = static_gtfs.download_feed(
        "https://feed", session=Session(), source="nightly"
    )
    assert feed.filename == "abc_gtfs_20261206_055315.zip"
    assert feed.last_modified == "Sun, 06 Dec 2026 05:53:17 GMT"
    assert feed.url == "https://feed" and feed.source == "nightly"
    assert feed.fetched_at.tzinfo is not None


def _set_mtime(path, when):
    os.utime(path, (when.timestamp(), when.timestamp()))


def test_backfill_loads_zips_and_table_directories(tmp_path):
    cache = tmp_path / "cache" / "sha"
    cache.mkdir(parents=True)
    (cache / "gtfs.zip").write_bytes(_zip())
    _set_mtime(cache / "gtfs.zip", _FETCHED_AT)

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    older = {**_TABLES, "stop_times.txt": b"trip_id,stop_id,stop_sequence\nt0,1,1\n"}
    for name, data in older.items():
        (legacy / name).write_bytes(data)
    september = datetime(2026, 9, 10, 3, 36, 42, tzinfo=timezone.utc)
    _set_mtime(legacy / "stop_times.txt", september)

    dry = static_gtfs.backfill(None, [cache, legacy])
    assert [r["fetched_at"] for r in dry] == [
        september.isoformat(),
        _FETCHED_AT.isoformat(),
    ]
    assert dry[0]["rebuilt_from_tables"] and not dry[1]["rebuilt_from_tables"]

    store = MemoryStore()
    records = static_gtfs.backfill(store, [cache, legacy])
    assert [r["new_version"] for r in records] == [True, True]
    assert all(r["source"] == "backfill" for r in records)
    rebuilt = zipfile.ZipFile(
        io.BytesIO(store.objects[static_gtfs.version_key(records[0]["content_hash"])])
    )
    assert rebuilt.read("stop_times.txt") == older["stop_times.txt"]
    # Rebuilt tables hash the same as the original zip of those tables.
    assert (
        records[0]["content_hash"] == static_gtfs.inspect_feed(_zip(older)).content_hash
    )
    assert static_gtfs.rebuild_zip(
        sorted(legacy.glob("*.txt"))
    ) == static_gtfs.rebuild_zip(sorted(legacy.glob("*.txt"), reverse=True))


def test_load_saved_feed_requires_tables(tmp_path):
    with pytest.raises(FileNotFoundError):
        static_gtfs.load_saved_feed(tmp_path)


def test_load_r2_settings_needs_only_r2(tmp_path):
    env = {
        "R2_ACCOUNT_ID": "a",
        "R2_BUCKET": "b",
        "R2_ACCESS_KEY_ID": "k",
        "R2_SECRET_ACCESS_KEY": "s",
    }
    assert static_gtfs.load_r2_settings(environ=env)["bucket"] == "b"
    with pytest.raises(ValueError, match="R2_BUCKET"):
        static_gtfs.load_r2_settings(environ={**env, "R2_BUCKET": ""})
