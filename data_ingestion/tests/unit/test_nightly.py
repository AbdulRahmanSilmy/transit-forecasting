from __future__ import annotations

from datetime import datetime, time, timezone

import pytest

from data_ingestion import nightly

# pylint: disable=missing-docstring

_ENV = {
    "MYSQL_HOST": "mysql",
    "MYSQL_PORT": "3306",
    "MYSQL_USER": "u",
    "MYSQL_PASSWORD": "p",
    "MYSQL_DATABASE": "d",
    "R2_ACCOUNT_ID": "a",
    "R2_BUCKET": "b",
    "R2_ACCESS_KEY_ID": "k",
    "R2_SECRET_ACCESS_KEY": "s",
}


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (_utc(2026, 11, 19, 0, 10), _utc(2026, 11, 19, 0, 30)),
        (_utc(2026, 11, 19, 0, 30), _utc(2026, 11, 20, 0, 30)),
        (_utc(2026, 11, 19, 23, 59), _utc(2026, 11, 20, 0, 30)),
    ],
)
def test_next_run_is_strictly_after_now(now, expected):
    assert nightly.next_run(now, time(0, 30)) == expected


def test_parse_run_at_and_retain_days():
    assert nightly.parse_run_at("01:05") == time(1, 5)
    assert nightly.parse_retain_days(None) is None
    assert nightly.parse_retain_days(" ") is None
    assert nightly.parse_retain_days("14") == 14
    for bad in ("0", "-1", "x"):
        with pytest.raises(ValueError):
            nightly.parse_retain_days(bad)
    with pytest.raises(ValueError):
        nightly.parse_run_at("0030")


def test_run_once_prunes_only_when_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(nightly.archive, "run_export", lambda s: calls.append("export"))
    monkeypatch.setattr(
        nightly.retention, "prune", lambda s, retain_days: calls.append(retain_days)
    )
    nightly.run_once(object(), None)
    nightly.run_once(object(), 14)
    assert calls == ["export", "export", 14]


def test_run_steps_isolates_export_and_static_failures(monkeypatch):
    calls = []

    def failing_export(settings, retain_days):
        calls.append("export")
        raise RuntimeError("MySQL down")

    monkeypatch.setattr(nightly, "run_once", failing_export)
    monkeypatch.setattr(
        nightly.static_gtfs, "capture", lambda r2, url: calls.append(url)
    )
    settings = nightly.archive.load_archive_settings(environ=_ENV)
    assert nightly.run_steps(settings, None, "https://feed") is False
    assert calls == ["export", "https://feed"]

    def failing_capture(r2, url):
        raise ValueError("not a zip")

    monkeypatch.setattr(nightly, "run_once", lambda s, r: calls.append("ok"))
    monkeypatch.setattr(nightly.static_gtfs, "capture", failing_capture)
    assert nightly.run_steps(settings, None, "https://feed") is False
    assert nightly.run_steps(settings, None, "") is True
    assert calls[-2:] == ["ok", "ok"]


def test_main_sleeps_until_next_run_and_retries_after_failure(monkeypatch):
    outcomes = [False, True]
    seen = []

    def run_steps(settings, retain_days, static_url):
        seen.append((retain_days, static_url))
        return outcomes.pop(0)

    monkeypatch.setattr(nightly, "run_steps", run_steps)
    sleeps = []
    nightly.main(
        {**_ENV, "ARCHIVE_RETAIN_DAYS": "7"},
        sleep=sleeps.append,
        now=lambda: _utc(2026, 11, 19, 0, 0),
        max_runs=2,
    )
    assert sleeps == [3600.0]
    assert not outcomes
    assert seen == [(7, nightly.static_gtfs.DEFAULT_STATIC_GTFS_URL)] * 2


def test_main_passes_an_empty_static_url_to_skip_capture(monkeypatch):
    seen = []
    monkeypatch.setattr(
        nightly, "run_steps", lambda s, r, url: seen.append(url) or True
    )
    nightly.main({**_ENV, "STATIC_GTFS_URL": " "}, sleep=lambda s: None, max_runs=1)
    assert seen == [""]
