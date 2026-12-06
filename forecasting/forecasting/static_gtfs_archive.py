"""Read the static GTFS versions archived in Cloudflare R2.

``python -m data_ingestion.static_gtfs`` (run nightly on the Pi) keeps every
published version of the static feed::

    r2://<bucket>/static_gtfs/versions/content=<hash>/gtfs.zip
    r2://<bucket>/static_gtfs/fetches/date=YYYY-MM-DD/HHMMSSZ.json

A fetch record says which version (``content_hash``) was downloaded when
(``fetched_at``, UTC). This module treats the version of the latest fetch at
or before a moment as the version live then, downloads versions into a local
cache, and rebuilds which services were planned on past dates. The feed's
``calendar_dates.txt`` drops dates before each export, so the current feed
cannot answer that.

``<hash>`` is a SHA-256 over the zip's file members (name, length, bytes, in
name order); :func:`content_hash` must match ``data_ingestion.static_gtfs``.

Fetch records are listed with DuckDB, but version files are downloaded with
the S3 API (``boto3``): DuckDB's ``read_blob`` and ``read_text`` return a
``content`` column, which collides with the hive-style ``content=<hash>``
directory and fails with an internal error (DuckDB 2.0).
"""

from __future__ import annotations

import errno
import io
import warnings
import zipfile
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pandas as pd

from .r2_archive import _sql_literal, connect_r2_archive, read_r2_settings

STATIC_PREFIX = "static_gtfs"
AGENCY_TIMEZONE = "America/Vancouver"
_FETCH_COLUMNS = (
    "fetched_at",
    "content_hash",
    "feed_version",
    "feed_start_date",
    "feed_end_date",
    "source",
    "rebuilt_from_tables",
    "new_version",
    "last_modified",
)


def content_hash(archive: zipfile.ZipFile) -> str:
    """Hash a GTFS zip's members independently of how it was zipped.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Open archive.

    Returns
    -------
    str
        Hex SHA-256 over each file member in name order, framed as ``name,
        NUL, 8-byte big-endian length, bytes``.
    """
    digest = sha256()
    for name in sorted(
        info.filename for info in archive.infolist() if not info.is_dir()
    ):
        data = archive.read(name)
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def list_static_gtfs_fetches(
    *, env_file: str | Path | None = None, con=None, root: str | None = None
) -> pd.DataFrame:
    """List every archived static GTFS fetch, oldest first.

    Parameters
    ----------
    env_file : str or pathlib.Path or None, optional
        Settings file holding the ``R2_*`` credentials.
    con : duckdb.DuckDBPyConnection or None, optional
        Connection able to read ``root``; opened from ``env_file`` when None.
    root : str or None, optional
        Archive root such as ``r2://<bucket>``; defaults to the configured
        bucket. A local directory works too (used in tests).

    Returns
    -------
    pandas.DataFrame
        One row per fetch with ``fetched_at`` (UTC timestamps),
        ``content_hash``, ``feed_version``, ``feed_start_date``,
        ``feed_end_date``, ``source``, ``rebuilt_from_tables``,
        ``new_version`` and ``last_modified``, sorted by ``fetched_at``.

    Raises
    ------
    FileNotFoundError
        If the archive holds no fetch records.
    """
    con, root, owned = _open(con, root, env_file)
    try:
        pattern = f"{root}/{STATIC_PREFIX}/fetches/date=*/*.json"
        files = [
            row[0]
            for row in con.execute(
                f"SELECT file FROM glob({_sql_literal(pattern)})"
            ).fetchall()
        ]
        if not files:
            raise FileNotFoundError(f"No static GTFS fetch records under {root}.")
        listed = ", ".join(_sql_literal(f) for f in sorted(files))
        frame = con.execute(
            f"SELECT * FROM read_json([{listed}], union_by_name = true, "
            "columns = {"
            + ", ".join(f"{_sql_literal(c)}: 'VARCHAR'" for c in _FETCH_COLUMNS)
            + "})"
        ).df()
    finally:
        if owned:
            con.close()
    frame["fetched_at"] = pd.to_datetime(frame["fetched_at"], utc=True)
    for name in ("rebuilt_from_tables", "new_version"):
        frame[name] = frame[name].str.lower().eq("true")
    return frame.sort_values("fetched_at", ignore_index=True)


def select_static_gtfs_version(
    fetches: pd.DataFrame, as_of: str | datetime | pd.Timestamp
) -> pd.Series:
    """Return the fetch whose version was live at ``as_of``.

    Parameters
    ----------
    fetches : pandas.DataFrame
        Output of :func:`list_static_gtfs_fetches`.
    as_of : str or datetime.datetime or pandas.Timestamp
        Moment of interest. Naive values are UTC.

    Returns
    -------
    pandas.Series
        The latest fetch with ``fetched_at <= as_of``. A version may have been
        published up to a day before its first fetch, so this is the newest
        version known to be live, not necessarily the newest one published.

    Raises
    ------
    LookupError
        If ``as_of`` is before the first archived fetch.
    """
    moment = _as_utc(as_of)
    earlier = fetches[fetches["fetched_at"] <= moment]
    if earlier.empty:
        first = fetches["fetched_at"].min()
        raise LookupError(
            f"No static GTFS was archived by {moment.isoformat()}; the archive "
            f"starts at {first.isoformat() if pd.notna(first) else 'none'}."
        )
    return earlier.iloc[-1]


def download_archived_static_gtfs(
    digest: str,
    cache_dir: str | Path,
    *,
    env_file: str | Path | None = None,
    root: str | None = None,
) -> Path:
    """Fetch one archived version into a local, verified cache directory.

    Parameters
    ----------
    digest : str
        Content hash of the version.
    cache_dir : str or pathlib.Path
        Parent cache directory, conventionally ``data/static_gtfs_cache``.
        The version is stored in ``archived/<digest>/``.
    env_file : str or pathlib.Path or None, optional
        Settings file holding the ``R2_*`` credentials.
    root : str or None, optional
        As for :func:`list_static_gtfs_fetches`.

    Returns
    -------
    pathlib.Path
        Directory holding the extracted tables and ``gtfs.zip``. A cached
        copy is reused, without network access, after it is verified.

    Raises
    ------
    ValueError
        If the downloaded zip's content hash differs from ``digest``, a
        member name is not a plain file name, or a cached copy was modified.
    """
    snapshot = Path(cache_dir) / "archived" / digest
    if not snapshot.exists():
        payload = _read_object(
            root, f"{STATIC_PREFIX}/versions/content={digest}/gtfs.zip", env_file
        )
        files = _verified_members(payload, digest)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".gtfs-archive-", dir=snapshot.parent) as tmp:
            staging = Path(tmp)
            (staging / "gtfs.zip").write_bytes(payload)
            for name, data in files.items():
                (staging / name).write_bytes(data)
            try:
                staging.rename(snapshot)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    files = _verified_members((snapshot / "gtfs.zip").read_bytes(), digest)
    for name, data in files.items():
        if not (snapshot / name).is_file() or (snapshot / name).read_bytes() != data:
            raise ValueError(f"Cached static GTFS was modified: {snapshot / name}")
    return snapshot


def get_static_gtfs_as_of(
    as_of: str | datetime | pd.Timestamp,
    cache_dir: str | Path,
    *,
    env_file: str | Path | None = None,
    con=None,
    root: str | None = None,
) -> tuple[Path, dict]:
    """Download the archived static GTFS version live at ``as_of``.

    Parameters
    ----------
    as_of : str or datetime.datetime or pandas.Timestamp
        Moment of interest. Naive values are UTC.
    cache_dir : str or pathlib.Path
        Parent cache directory, conventionally ``data/static_gtfs_cache``.
    env_file, con, root
        As for :func:`list_static_gtfs_fetches`.

    Returns
    -------
    tuple[pathlib.Path, dict]
        Version directory and its provenance: ``as_of``, ``content_hash``,
        ``feed_version``, ``fetched_at`` and ``source`` of the selected fetch.

    Raises
    ------
    LookupError
        If ``as_of`` is before the first archived fetch.
    """
    con, root, owned = _open(con, root, env_file)
    try:
        fetch = select_static_gtfs_version(
            list_static_gtfs_fetches(con=con, root=root), as_of
        )
        directory = download_archived_static_gtfs(
            fetch["content_hash"], cache_dir, env_file=env_file, root=root
        )
    finally:
        if owned:
            con.close()
    return directory, _provenance(fetch, as_of)


def get_archived_service_dates(
    start: date | str,
    end: date | str,
    cache_dir: str | Path,
    *,
    env_file: str | Path | None = None,
    con=None,
    root: str | None = None,
    timezone: str = AGENCY_TIMEZONE,
) -> pd.DataFrame:
    """Rebuild the services planned on each service date from archived versions.

    For each date ``D`` the version used is the one from the latest fetch
    made before the end of ``D`` (local time) whose calendar still covers
    ``D``: the plan as known on the day. A version covers the dates from its
    first to its last listed calendar date, because the publisher drops past
    dates on each export. If no such fetch exists, the first fetch after
    ``D`` is used when it still covers ``D`` (``retrospective`` is True).

    Parameters
    ----------
    start, end : datetime.date or str
        Inclusive range of local service dates.
    cache_dir : str or pathlib.Path
        Parent cache directory for downloaded versions.
    env_file, con, root
        As for :func:`list_static_gtfs_fetches`.
    timezone : str, optional
        Agency time zone used to place fetches on service dates.

    Returns
    -------
    pandas.DataFrame
        One row per active service and date: ``service_date`` (date),
        ``service_id``, ``content_hash``, ``feed_version`` and
        ``retrospective``. Join the
        version's ``trips.txt`` on ``service_id`` (via
        :func:`download_archived_static_gtfs`) for the planned trips. Dates
        no archived version covers are omitted with a ``UserWarning``.

    Raises
    ------
    ValueError
        If ``end`` is before ``start``.
    """
    first, last = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if last < first:
        raise ValueError("end must not be earlier than start.")
    zone = ZoneInfo(timezone)
    con, root, owned = _open(con, root, env_file)
    try:
        fetches = list_static_gtfs_fetches(con=con, root=root)
        calendars: dict[str, tuple[pd.DataFrame, date, date]] = {}
        rows, uncovered = [], []
        day = first
        while day <= last:
            day_end = datetime.combine(
                day + timedelta(days=1), datetime.min.time(), zone
            )
            before = fetches["fetched_at"] < pd.Timestamp(day_end)
            # Newest fetch made by the end of the day first; then, as a
            # fallback, the first later fetch (later ones cover even less).
            ordered = [*fetches[before].iloc[::-1].iterrows()]
            ordered += [*fetches[~before].iloc[:1].iterrows()]
            chosen = None
            for _, fetch in ordered:
                digest = fetch["content_hash"]
                if digest not in calendars:
                    directory = download_archived_static_gtfs(
                        digest, cache_dir, env_file=env_file, root=root
                    )
                    calendars[digest] = _service_calendar(directory)
                _, covered_from, covered_to = calendars[digest]
                if covered_from <= day <= covered_to:
                    chosen = fetch
                    break
            if chosen is None:
                uncovered.append(day)
            else:
                services = calendars[chosen["content_hash"]][0]
                active = _active_services(services, day)
                retrospective = bool(chosen["fetched_at"] >= pd.Timestamp(day_end))
                rows.extend(
                    (
                        day,
                        service_id,
                        chosen["content_hash"],
                        chosen["feed_version"],
                        retrospective,
                    )
                    for service_id in active
                )
            day += timedelta(days=1)
    finally:
        if owned:
            con.close()
    if uncovered:
        warnings.warn(
            f"No archived static GTFS covers {len(uncovered)} date(s), first "
            f"{uncovered[0]}, last {uncovered[-1]}; they are omitted.",
            UserWarning,
            stacklevel=2,
        )
    return pd.DataFrame(
        rows,
        columns=[
            "service_date",
            "service_id",
            "content_hash",
            "feed_version",
            "retrospective",
        ],
    )


def _open(con, root: str | None, env_file):
    """Return a connection, the archive root, and whether we own the connection."""
    if con is not None and root is not None:
        return con, root, False
    if con is None and root is not None:
        import duckdb  # pylint: disable=import-outside-toplevel

        return duckdb.connect(), root, True
    if con is not None:
        return con, f"r2://{read_r2_settings(env_file)['bucket']}", False
    opened, bucket = connect_r2_archive(env_file)
    return opened, f"r2://{bucket}", True


def _read_object(root: str | None, key: str, env_file) -> bytes:
    """Read one archived object from R2 (S3 API) or from a local root."""
    if root is not None and not root.startswith("r2://"):
        return (Path(root) / key).read_bytes()
    import boto3  # pylint: disable=import-outside-toplevel

    settings = read_r2_settings(env_file)
    bucket = settings["bucket"] if root is None else root.removeprefix("r2://")
    client = boto3.client(
        "s3",
        endpoint_url=f"https://{settings['account_id']}.r2.cloudflarestorage.com",
        aws_access_key_id=settings["access_key_id"],
        aws_secret_access_key=settings["secret_access_key"],
        region_name="auto",
    )
    return client.get_object(Bucket=bucket, Key=key)["Body"].read()


def _verified_members(payload: bytes, digest: str) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        actual = content_hash(archive)
        if actual != digest:
            raise ValueError(
                f"Archived static GTFS content hash is {actual}, expected {digest}."
            )
        files = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if Path(name).name != name or name in ("", ".", "..", "gtfs.zip"):
                raise ValueError(f"Unsafe static GTFS member name: {name!r}")
            files[name] = archive.read(name)
    return files


def _service_calendar(directory: Path) -> tuple[pd.DataFrame, date, date]:
    """Read a version's calendar tables and the date range it covers."""
    frames = []
    bounds: list[date] = []
    calendar_path = directory / "calendar.txt"
    if calendar_path.is_file():
        calendar = pd.read_csv(calendar_path, dtype="string", encoding="utf-8-sig")
        calendar["kind"] = "weekly"
        frames.append(calendar)
        bounds += [_gtfs_date(v) for v in calendar["start_date"]]
        bounds += [_gtfs_date(v) for v in calendar["end_date"]]
    dates_path = directory / "calendar_dates.txt"
    if dates_path.is_file():
        exceptions = pd.read_csv(dates_path, dtype="string", encoding="utf-8-sig")
        exceptions["kind"] = "exception"
        frames.append(exceptions)
        bounds += [_gtfs_date(v) for v in exceptions["date"]]
    if not bounds:
        return pd.DataFrame(columns=["service_id", "kind"]), date.max, date.min
    return pd.concat(frames, ignore_index=True), min(bounds), max(bounds)


def _active_services(services: pd.DataFrame, day: date) -> list[str]:
    """Return the service IDs active on ``day`` (calendar plus exceptions)."""
    weekday = day.strftime("%A").lower()
    active: set[str] = set()
    weekly = services[services["kind"] == "weekly"]
    for _, row in weekly.iterrows():
        if (
            _gtfs_date(row["start_date"]) <= day <= _gtfs_date(row["end_date"])
            and str(row[weekday]) == "1"
        ):
            active.add(str(row["service_id"]))
    exceptions = services[services["kind"] == "exception"]
    today = exceptions[exceptions["date"].map(_gtfs_date) == day]
    for _, row in today.iterrows():
        if str(row["exception_type"]) == "1":
            active.add(str(row["service_id"]))
        elif str(row["exception_type"]) == "2":
            active.discard(str(row["service_id"]))
    return sorted(active)


def _gtfs_date(value) -> date:
    return datetime.strptime(str(value).strip(), "%Y%m%d").date()


def _as_utc(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _provenance(fetch: pd.Series, as_of) -> dict:
    return {
        "as_of": _as_utc(as_of).isoformat(),
        "content_hash": fetch["content_hash"],
        "feed_version": fetch["feed_version"],
        "fetched_at": fetch["fetched_at"].isoformat(),
        "source": fetch["source"],
    }
