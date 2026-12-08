"""Archive every published version of the static GTFS feed to Cloudflare R2.

The publisher re-exports the feed almost daily, and its ``calendar_dates.txt``
lists only dates from the publication date onward, so the timetable planned
for a past date can only be recovered from a copy taken on or before that
date. This module keeps those copies::

    static_gtfs/versions/<hash>/gtfs.zip              original archive bytes
    static_gtfs/versions/<hash>/version.json          feed_info and table list
    static_gtfs/fetches/date=YYYY-MM-DD/HHMMSSZ.json  one record per fetch

``<hash>`` is the content hash of the tables (see :func:`content_hash`), not
of the zip bytes: the publisher's zips differ byte-for-byte even when every
table is identical. A version is uploaded once; a fetch record is written on
every fetch, so the version live on a given UTC day is a lookup.

The version folder is the bare hash, not ``content=<hash>``: DuckDB reads
``key=value`` folders as an extra column, and a ``content`` column collides
with the one ``read_blob`` and ``read_text`` return, which crashes them.

The nightly service (:mod:`data_ingestion.nightly`) calls :func:`capture`.
Run ``python -m data_ingestion.static_gtfs --help`` for the command line,
which also backfills copies saved earlier on another machine.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Protocol

import requests

from .archive import load_r2_settings

logger = logging.getLogger(__name__)

STATIC_PREFIX = "static_gtfs"
DEFAULT_STATIC_GTFS_URL = (
    "https://bct.tmix.se/Tmix.Cap.TdExport.WebApi/gtfs/?operatorIds=47"
)
REQUIRED_TABLES = ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt")
SERVICE_TABLES = ("calendar.txt", "calendar_dates.txt")
DOWNLOAD_TIMEOUT_SECONDS = 120
# Fixed member time for zips rebuilt from loose tables, so a rebuild is
# reproducible byte-for-byte.
_REBUILT_MEMBER_TIME = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class StaticVersion:
    """Identity and metadata of one static GTFS archive.

    Parameters
    ----------
    content_hash : str
        SHA-256 content hash of the tables; see :func:`content_hash`.
    zip_sha256 : str
        SHA-256 of the zip bytes.
    size_bytes : int
        Size of the zip.
    tables : tuple[str, ...]
        Member file names, sorted.
    feed_version, feed_start_date, feed_end_date : str or None
        Values from ``feed_info.txt``, or None when absent.
    """

    content_hash: str
    zip_sha256: str
    size_bytes: int
    tables: tuple[str, ...]
    feed_version: str | None
    feed_start_date: str | None
    feed_end_date: str | None


@dataclass(frozen=True)
class FetchedFeed:
    """A downloaded static GTFS archive and how it was obtained.

    Parameters
    ----------
    data : bytes
        Zip bytes.
    fetched_at : datetime.datetime
        Timezone-aware download time.
    url : str or None
        Source URL; None for backfilled copies of unknown origin.
    last_modified : str or None
        HTTP ``Last-Modified`` header, which is the publisher's export time.
    filename : str or None
        File name from the HTTP ``Content-Disposition`` header.
    source : str
        ``"nightly"``, ``"manual"`` or ``"backfill"``.
    rebuilt_from_tables : bool
        True when the zip was rebuilt from extracted tables because the
        original archive was not kept.
    """

    data: bytes
    fetched_at: datetime
    url: str | None = None
    last_modified: str | None = None
    filename: str | None = None
    source: str = "manual"
    rebuilt_from_tables: bool = False


class ObjectStore(Protocol):
    """Minimal object store interface used by :func:`archive_feed`."""

    def size(self, key: str) -> int | None:
        """Return an object's size in bytes, or None if it does not exist."""

    def put(self, key: str, data: bytes, content_type: str) -> None:
        """Write an object, replacing any existing one."""


class R2Store:
    """Cloudflare R2 bucket accessed through its S3-compatible API.

    Parameters
    ----------
    r2 : collections.abc.Mapping[str, str]
        ``account_id``, ``bucket``, ``access_key_id`` and
        ``secret_access_key``, as returned by
        :func:`data_ingestion.archive.load_r2_settings`.
    """

    def __init__(self, r2: Mapping[str, str]):
        import boto3  # pylint: disable=import-outside-toplevel

        self.bucket = r2["bucket"]
        self._client = boto3.client(
            "s3",
            endpoint_url=f"https://{r2['account_id']}.r2.cloudflarestorage.com",
            aws_access_key_id=r2["access_key_id"],
            aws_secret_access_key=r2["secret_access_key"],
            region_name="auto",
        )

    def size(self, key: str) -> int | None:
        """Return an object's size in bytes, or None if it does not exist.

        Parameters
        ----------
        key : str
            Object key.

        Returns
        -------
        int or None
            ``Content-Length`` of the object, or None when absent.
        """
        from botocore.exceptions import (  # pylint: disable=import-outside-toplevel
            ClientError,
        )

        try:
            head = self._client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                return None
            raise
        return int(head["ContentLength"])

    def put(self, key: str, data: bytes, content_type: str) -> None:
        """Write an object.

        Parameters
        ----------
        key : str
            Object key.
        data : bytes
            Object body.
        content_type : str
            MIME type stored with the object.
        """
        self._client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )


def content_hash(archive: zipfile.ZipFile) -> str:
    """Hash the members of a GTFS zip independently of how it was zipped.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Open archive.

    Returns
    -------
    str
        Hex SHA-256 over each file member, in name order, framed as
        ``name, NUL, 8-byte big-endian length, bytes``. Member timestamps,
        compression and order do not affect it.
    """
    digest = hashlib.sha256()
    for name in sorted(
        info.filename for info in archive.infolist() if not info.is_dir()
    ):
        data = archive.read(name)
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def inspect_feed(data: bytes) -> StaticVersion:
    """Validate a static GTFS zip and read its identity and feed_info.

    Parameters
    ----------
    data : bytes
        Zip bytes.

    Returns
    -------
    StaticVersion
        Hashes, table list and ``feed_info.txt`` values.

    Raises
    ------
    ValueError
        If ``data`` is not a zip, a required table is missing, or neither
        ``calendar.txt`` nor ``calendar_dates.txt`` is present.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ValueError("Static GTFS download is not a zip archive.") from error
    with archive:
        tables = tuple(
            sorted(info.filename for info in archive.infolist() if not info.is_dir())
        )
        missing = [name for name in REQUIRED_TABLES if name not in tables]
        if not any(name in tables for name in SERVICE_TABLES):
            missing.append(" or ".join(SERVICE_TABLES))
        if missing:
            raise ValueError("Static GTFS is missing: " + ", ".join(missing))
        feed_info = _read_feed_info(archive) if "feed_info.txt" in tables else {}
        digest = content_hash(archive)
    return StaticVersion(
        content_hash=digest,
        zip_sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        tables=tables,
        feed_version=feed_info.get("feed_version"),
        feed_start_date=feed_info.get("feed_start_date"),
        feed_end_date=feed_info.get("feed_end_date"),
    )


def version_key(digest: str, name: str = "gtfs.zip") -> str:
    """Return the key of a file stored for one version.

    Parameters
    ----------
    digest : str
        Content hash of the version.
    name : str, optional
        ``"gtfs.zip"`` or ``"version.json"``.

    Returns
    -------
    str
        Object key under ``static_gtfs/versions/``.
    """
    return f"{STATIC_PREFIX}/versions/{digest}/{name}"


def fetch_key(fetched_at: datetime) -> str:
    """Return the key of the record for a fetch made at ``fetched_at``.

    Parameters
    ----------
    fetched_at : datetime.datetime
        Timezone-aware fetch time.

    Returns
    -------
    str
        ``static_gtfs/fetches/date=YYYY-MM-DD/HHMMSSZ.json`` in UTC.
    """
    when = _as_utc(fetched_at)
    return f"{STATIC_PREFIX}/fetches/date={when:%Y-%m-%d}/{when:%H%M%S}Z.json"


def download_feed(
    url: str = DEFAULT_STATIC_GTFS_URL,
    *,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
    source: str = "manual",
) -> FetchedFeed:
    """Download the current static GTFS archive.

    Parameters
    ----------
    url : str, optional
        Static GTFS zip URL; defaults to BC Transit's Kelowna feed.
    timeout : float, optional
        Request timeout in seconds.
    session : requests.Session or None, optional
        HTTP session, replaceable in tests.
    source : str, optional
        Recorded in the fetch record.

    Returns
    -------
    FetchedFeed
        Downloaded bytes and response metadata.

    Raises
    ------
    requests.HTTPError
        If the server returns an error status.
    """
    response = (session or requests).get(url, timeout=timeout)
    response.raise_for_status()
    disposition = response.headers.get("Content-Disposition", "")
    match = re.search(r'filename="?([^";]+)"?', disposition)
    return FetchedFeed(
        data=response.content,
        fetched_at=datetime.now(timezone.utc),
        url=url,
        last_modified=response.headers.get("Last-Modified"),
        filename=match.group(1) if match else None,
        source=source,
    )


def archive_feed(store: ObjectStore, feed: FetchedFeed) -> dict:
    """Store a fetched archive's version (once) and its fetch record.

    Parameters
    ----------
    store : ObjectStore
        Destination bucket.
    feed : FetchedFeed
        Downloaded or backfilled archive.

    Returns
    -------
    dict
        The fetch record. ``new_version`` says whether the version was
        uploaded by this call, and ``record_written`` whether the record was
        (False when a record already exists for that fetch time, as on a
        repeated backfill).

    Raises
    ------
    ValueError
        If the archive is invalid (see :func:`inspect_feed`).
    RuntimeError
        If an uploaded zip's stored size differs from its length.
    """
    version = inspect_feed(feed.data)
    zip_key = version_key(version.content_hash)
    new_version = store.size(zip_key) is None
    if new_version:
        store.put(zip_key, feed.data, "application/zip")
        stored = store.size(zip_key)
        if stored != version.size_bytes:
            raise RuntimeError(
                f"{zip_key}: stored {stored} bytes, expected {version.size_bytes}."
            )
    meta_key = version_key(version.content_hash, "version.json")
    if new_version or store.size(meta_key) is None:
        meta = {
            **asdict(version),
            "first_fetched_at": _as_utc(feed.fetched_at).isoformat(),
            "source": feed.source,
            "rebuilt_from_tables": feed.rebuilt_from_tables,
        }
        store.put(meta_key, _to_json(meta), "application/json")
    record = {
        "fetched_at": _as_utc(feed.fetched_at).isoformat(),
        "content_hash": version.content_hash,
        "zip_sha256": version.zip_sha256,
        "size_bytes": version.size_bytes,
        "feed_version": version.feed_version,
        "feed_start_date": version.feed_start_date,
        "feed_end_date": version.feed_end_date,
        "url": feed.url,
        "last_modified": feed.last_modified,
        "filename": feed.filename,
        "source": feed.source,
        "rebuilt_from_tables": feed.rebuilt_from_tables,
        "new_version": new_version,
    }
    record_key = fetch_key(feed.fetched_at)
    record["record_written"] = store.size(record_key) is None
    if record["record_written"]:
        store.put(record_key, _to_json(record), "application/json")
    return record


def capture(
    r2: Mapping[str, str],
    url: str = DEFAULT_STATIC_GTFS_URL,
    *,
    store: ObjectStore | None = None,
    source: str = "nightly",
) -> dict:
    """Download the current static GTFS and archive it to R2.

    Parameters
    ----------
    r2 : collections.abc.Mapping[str, str]
        R2 settings; see :class:`R2Store`.
    url : str, optional
        Static GTFS zip URL.
    store : ObjectStore or None, optional
        Destination; defaults to an :class:`R2Store` for ``r2``.
    source : str, optional
        Recorded in the fetch record.

    Returns
    -------
    dict
        The fetch record from :func:`archive_feed`.
    """
    feed = download_feed(url, source=source)
    record = archive_feed(store or R2Store(r2), feed)
    logger.info(
        "Static GTFS %s (%s): %s",
        record["feed_version"],
        record["content_hash"][:12],
        "new version archived" if record["new_version"] else "unchanged",
    )
    return record


def load_saved_feed(path: str | Path) -> FetchedFeed:
    """Load a static GTFS copy saved earlier, for backfilling.

    Parameters
    ----------
    path : str or pathlib.Path
        A zip file, or a directory holding ``gtfs.zip`` or extracted
        ``.txt`` tables (as in ``data/static_gtfs_cache/<sha>/`` and
        ``data/backtests/<name>/static_gtfs/``).

    Returns
    -------
    FetchedFeed
        ``source="backfill"``. ``fetched_at`` is the file's modification
        time, the best record of when it was downloaded. Loose tables are
        rebuilt into a reproducible zip (``rebuilt_from_tables=True``).

    Raises
    ------
    FileNotFoundError
        If ``path`` holds neither a zip nor ``.txt`` tables.
    """
    path = Path(path)
    zip_path = path / "gtfs.zip" if path.is_dir() else path
    if zip_path.is_file():
        return FetchedFeed(
            data=zip_path.read_bytes(),
            fetched_at=_mtime(zip_path),
            filename=zip_path.name,
            source="backfill",
        )
    tables = sorted(path.glob("*.txt")) if path.is_dir() else []
    if not tables:
        raise FileNotFoundError(f"No gtfs.zip or .txt tables in {path}.")
    stop_times = path / "stop_times.txt"
    return FetchedFeed(
        data=rebuild_zip(tables),
        fetched_at=_mtime(stop_times if stop_times.is_file() else tables[0]),
        source="backfill",
        rebuilt_from_tables=True,
    )


def rebuild_zip(tables: Iterable[Path]) -> bytes:
    """Zip extracted GTFS tables reproducibly.

    Parameters
    ----------
    tables : collections.abc.Iterable[pathlib.Path]
        Table files; each is stored under its file name.

    Returns
    -------
    bytes
        Deflated zip with members in name order and a fixed timestamp.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for table in sorted(tables, key=lambda p: p.name):
            info = zipfile.ZipInfo(table.name, date_time=_REBUILT_MEMBER_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, table.read_bytes())
    return buffer.getvalue()


def backfill(
    store: ObjectStore | None,
    paths: Iterable[str | Path],
) -> list[dict]:
    """Archive static GTFS copies saved earlier.

    Parameters
    ----------
    store : ObjectStore or None
        Destination; None inspects the copies without uploading (dry run).
    paths : collections.abc.Iterable[str or pathlib.Path]
        Copies accepted by :func:`load_saved_feed`.

    Returns
    -------
    list[dict]
        One fetch record per path, in fetch-time order. In a dry run the
        records carry the version fields only.
    """
    feeds = sorted((load_saved_feed(p) for p in paths), key=lambda f: f.fetched_at)
    records = []
    for feed in feeds:
        if store is None:
            version = inspect_feed(feed.data)
            record = {
                "fetched_at": _as_utc(feed.fetched_at).isoformat(),
                "content_hash": version.content_hash,
                "feed_version": version.feed_version,
                "rebuilt_from_tables": feed.rebuilt_from_tables,
            }
        else:
            record = archive_feed(store, feed)
        records.append(record)
    return records


def _read_feed_info(archive: zipfile.ZipFile) -> dict[str, str]:
    text = archive.read("feed_info.txt").decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    return {k.strip(): (v or "").strip() for k, v in rows[0].items()} if rows else {}


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("Fetch times must be timezone-aware.")
    return value.astimezone(timezone.utc)


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _to_json(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> None:
    """Capture the current static GTFS, or backfill saved copies, to R2.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", type=Path, help="Settings file to read.")
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser(
        "capture", help="Download the current feed and archive it."
    )
    capture_parser.add_argument("--url", default=DEFAULT_STATIC_GTFS_URL)
    backfill_parser = commands.add_parser(
        "backfill", help="Archive copies saved earlier (zips or table directories)."
    )
    backfill_parser.add_argument("paths", nargs="+", type=Path)
    backfill_parser.add_argument(
        "--dry-run", action="store_true", help="Inspect without uploading."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    if args.command == "capture":
        capture(load_r2_settings(args.env_file), args.url, source="manual")
        return
    store = None if args.dry_run else R2Store(load_r2_settings(args.env_file))
    for record in backfill(store, args.paths):
        status = (
            "dry run"
            if store is None
            else ("new version" if record["new_version"] else "known version")
            + ("" if record["record_written"] else ", record already present")
        )
        logger.info(
            "%s %s %s: %s",
            record["fetched_at"],
            record["feed_version"],
            record["content_hash"][:12],
            status,
        )


if __name__ == "__main__":
    main()
