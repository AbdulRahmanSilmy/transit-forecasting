from __future__ import annotations

import io
import json
import zipfile
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from forecasting import static_gtfs_archive as archive

# pylint: disable=missing-docstring


def _zip(tables: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as handle:
        for name, data in tables.items():
            handle.writestr(name, data)
    return buffer.getvalue()


def _tables(dates: list[str], service: str = "s1") -> dict[str, bytes]:
    rows = "".join(f"{service},{d},1\n" for d in dates)
    return {
        "stops.txt": b"stop_id\n1\n",
        "trips.txt": f"trip_id,service_id\nt1,{service}\n".encode(),
        "calendar_dates.txt": ("﻿service_id,date,exception_type\n" + rows).encode(),
        "feed_info.txt": b"feed_version\nv\n",
    }


def _digest(data: bytes) -> str:
    return archive.content_hash(zipfile.ZipFile(io.BytesIO(data)))


class Archive:
    """A local stand-in for the R2 layout written by data_ingestion."""

    def __init__(self, root: Path):
        self.root = root

    def add(self, fetched_at: str, tables: dict[str, bytes], feed_version: str) -> str:
        data = _zip(tables)
        digest = _digest(data)
        version = self.root / f"static_gtfs/versions/content={digest}"
        version.mkdir(parents=True, exist_ok=True)
        (version / "gtfs.zip").write_bytes(data)
        when = pd.Timestamp(fetched_at)
        fetch = self.root / f"static_gtfs/fetches/date={when:%Y-%m-%d}"
        fetch.mkdir(parents=True, exist_ok=True)
        record = {
            "fetched_at": when.isoformat(),
            "content_hash": digest,
            "feed_version": feed_version,
            "source": "nightly",
            "new_version": True,
            "rebuilt_from_tables": False,
        }
        (fetch / f"{when:%H%M%S}Z.json").write_text(json.dumps(record))
        return digest


@pytest.fixture
def store(tmp_path: Path):
    return Archive(tmp_path / "bucket")


def _kwargs(store: Archive) -> dict:
    return {"con": duckdb.connect(), "root": str(store.root)}


def test_content_hash_matches_data_ingestion_reference() -> None:
    # Value computed by data_ingestion.static_gtfs.content_hash; the two
    # packages must agree or archived versions cannot be verified.
    data = _zip({"stops.txt": b"stop_id\n1\n", "agency.txt": b"agency_id\nBCT\n"})
    assert _digest(data) == (
        "9fe87c7fba60058199b74bad28a32856570ab15a8e93dd88d146c16052b9e71b"
    )


def test_list_fetches_sorts_and_types_columns(store: Archive) -> None:
    store.add("2026-12-06T10:00:00+00:00", _tables(["20261206"]), "b")
    store.add("2026-12-05T10:00:00+00:00", _tables(["20261205"]), "a")

    fetches = archive.list_static_gtfs_fetches(**_kwargs(store))

    assert fetches["feed_version"].tolist() == ["a", "b"]
    assert str(fetches["fetched_at"].dt.tz) == "UTC"
    assert fetches["new_version"].tolist() == [True, True]
    assert fetches["last_modified"].isna().all()


def test_list_fetches_requires_records(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        archive.list_static_gtfs_fetches(con=duckdb.connect(), root=str(tmp_path))


def test_select_version_uses_latest_fetch_at_or_before(store: Archive) -> None:
    store.add("2026-12-05T10:00:00+00:00", _tables(["20261205"]), "a")
    store.add("2026-12-06T10:00:00+00:00", _tables(["20261206"]), "b")
    fetches = archive.list_static_gtfs_fetches(**_kwargs(store))

    pick = archive.select_static_gtfs_version
    assert pick(fetches, "2026-12-06 09:59:59")["feed_version"] == "a"
    assert pick(fetches, "2026-12-06 10:00:00")["feed_version"] == "b"
    assert pick(fetches, "2026-12-06T03:00:00-07:00")["feed_version"] == "b"
    with pytest.raises(LookupError, match="archive starts"):
        pick(fetches, "2026-12-05 09:00")


def test_get_as_of_downloads_verifies_and_reuses_cache(
    store: Archive, tmp_path: Path
) -> None:
    tables = _tables(["20261205"])
    digest = store.add("2026-12-05T10:00:00+00:00", tables, "a")
    cache = tmp_path / "cache"

    directory, info = archive.get_static_gtfs_as_of(
        "2026-12-05 12:00", cache, **_kwargs(store)
    )

    assert directory == cache / "archived" / digest
    assert (directory / "trips.txt").read_bytes() == tables["trips.txt"]
    assert (directory / "gtfs.zip").is_file()
    assert info == {
        "as_of": "2026-12-05T12:00:00+00:00",
        "content_hash": digest,
        "feed_version": "a",
        "fetched_at": "2026-12-05T10:00:00+00:00",
        "source": "nightly",
    }
    # The cached copy is used without reading the archive again.
    zip_path = store.root / f"static_gtfs/versions/content={digest}/gtfs.zip"
    zip_path.unlink()
    root = {"root": str(store.root)}
    assert archive.download_archived_static_gtfs(digest, cache, **root) == directory
    (directory / "trips.txt").write_text("tampered")
    with pytest.raises(ValueError, match="modified"):
        archive.download_archived_static_gtfs(digest, cache, **root)


def test_download_rejects_wrong_content(store: Archive, tmp_path: Path) -> None:
    digest = store.add("2026-12-05T10:00:00+00:00", _tables(["20261205"]), "a")
    zip_path = store.root / f"static_gtfs/versions/content={digest}/gtfs.zip"
    zip_path.write_bytes(_zip(_tables(["20261206"])))

    with pytest.raises(ValueError, match="content hash"):
        archive.download_archived_static_gtfs(
            digest, tmp_path / "c", root=str(store.root)
        )
    assert not (tmp_path / "c" / "archived" / digest).exists()


def test_download_rejects_member_paths(store: Archive, tmp_path: Path) -> None:
    data = _zip({**_tables(["20261205"]), "../evil.txt": b"x"})
    digest = _digest(data)
    version = store.root / f"static_gtfs/versions/content={digest}"
    version.mkdir(parents=True)
    (version / "gtfs.zip").write_bytes(data)

    with pytest.raises(ValueError, match="Unsafe"):
        archive.download_archived_static_gtfs(
            digest, tmp_path / "c", root=str(store.root)
        )


def test_service_dates_use_the_plan_known_on_each_day(
    store: Archive, tmp_path: Path
) -> None:
    # Each export lists dates from its export day onward, as the real feed does.
    early = store.add(
        "2026-12-04T10:00:00+00:00",
        _tables(["20261203", "20261204", "20261205", "20261206"], "old"),
        "dec04",
    )
    late = store.add(
        "2026-12-06T10:00:00+00:00", _tables(["20261206", "20261207"], "new"), "dec06"
    )

    with pytest.warns(UserWarning, match="2 date.*2026-12-02.*2026-12-08"):
        dates = archive.get_archived_service_dates(
            "2026-12-02", "2026-12-08", tmp_path / "cache", **_kwargs(store)
        )

    got = {
        row.service_date: (row.service_id, row.content_hash, row.retrospective)
        for row in dates.itertuples()
    }
    assert got == {
        # Before the first fetch, the first later fetch still lists Dec 3.
        date(2026, 12, 3): ("old", early, True),
        date(2026, 12, 4): ("old", early, False),
        # Dec 5: only the Dec 4 fetch existed by the end of the day.
        date(2026, 12, 5): ("old", early, False),
        date(2026, 12, 6): ("new", late, False),
        date(2026, 12, 7): ("new", late, False),
        # Dec 2 is before every version's first date and Dec 8 after the
        # newest version's last date, so both are omitted with a warning.
    }


def test_service_dates_apply_weekly_calendar_and_removals(
    store: Archive, tmp_path: Path
) -> None:
    tables = {
        **_tables(["20261207"], "extra"),
        "calendar.txt": (
            b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
            b"start_date,end_date\nweekday,1,1,1,1,1,0,0,20261201,20261231\n"
        ),
    }
    tables["calendar_dates.txt"] += b"weekday,20261208,2\n"
    store.add("2026-12-01T10:00:00+00:00", tables, "v")

    dates = archive.get_archived_service_dates(
        "2026-12-05", "2026-12-08", tmp_path / "cache", **_kwargs(store)
    )

    assert dates.groupby("service_date")["service_id"].apply(list).to_dict() == {
        date(2026, 12, 7): ["extra", "weekday"],
    }


def test_service_dates_reject_reversed_range(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="end"):
        archive.get_archived_service_dates(
            "2026-12-02",
            "2026-12-01",
            tmp_path,
            con=duckdb.connect(),
            root=str(tmp_path),
        )
