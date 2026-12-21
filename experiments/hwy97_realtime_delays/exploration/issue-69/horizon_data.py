"""Load the recurring study's saved development forecasts for issue #69.

Exploration only: nothing here builds, tunes or scores a real-time forecast.
The inputs are the per-visit and per-traversal files of the recurring study's
E018 run, forecast out of sample for service days 2026-09-28 to 2026-11-08.
The locked test (from 2026-11-11) is never read.

Columns used (meanings checked against ``delay_forecast_eval.evaluate_block``):

- ``truth_delay_seconds``: final reported arrival delay, seconds.
- ``calendar_arrival`` (UTC): scheduled arrival on the timetable clock. It equals
  ``scheduled_arrival`` except on 75 visits of 2026-11-02, whose feed schedule is
  an hour off. ``calendar_arrival + truth`` is the reported arrival time.
- ``actual_traversal_s``: upstream departure to downstream arrival, so the bus
  entered the segment at arrival minus this.
- ``pred_*`` starts the chain from Transit BC's first-stop estimate (always 0 s
  here); ``anchor_free_pred_*`` starts it from the actual first-stop departure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "harmonic_residual_hour_centred"
HOLIDAYS = ("2026-09-30", "2026-10-12")
LAST_ALLOWED_DAY = "2026-11-08"
LOCAL_TZ = "America/Vancouver"
PERIODS = (
    ("early", 0, 6),
    ("am_peak", 6, 9),
    ("midday", 9, 15),
    ("pm_peak", 15, 18),
    ("evening", 18, 24),
)


def load(artifacts: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the analysis tables of scored visits and segment traversals.

    Parameters
    ----------
    artifacts : str or pathlib.Path
        Folder of the E018 run holding ``predictions.csv.gz`` and
        ``traversals.csv.gz``.

    Returns
    -------
    visits : pandas.DataFrame
        One row per stop visit: ``arrive`` (minutes since 2026-09-01 local),
        ``err`` (delay minus recurring forecast), ``err_af`` (the same with the
        chain started from the actual departure) and ``dep_delay``, in seconds.
    links : pandas.DataFrame
        One row per traversal: ``enter`` and ``finish`` (minutes), the error in
        seconds ``err_s`` and in log ``err_log``, and ``z``, the log error
        standardised within its segment.
    """
    folder = Path(artifacts)
    key = ["trip_instance_key", "stop_sequence"]
    visits = pd.read_csv(
        folder / "predictions.csv.gz",
        parse_dates=["calendar_arrival"],
        usecols=[
            *key,
            "service_day",
            "calendar_arrival",
            "truth_delay_seconds",
            "fold",
            "actual_departure_delay_s",
            f"pred_{MODEL}",
            f"anchor_free_pred_{MODEL}",
        ],
    )
    assert visits["service_day"].max() <= LAST_ALLOWED_DAY
    visits = visits.loc[~visits["service_day"].isin(HOLIDAYS)].reset_index(drop=True)
    local = visits["calendar_arrival"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    visits["arrive"] = (
        (local - pd.Timestamp("2026-09-01")).dt.total_seconds()
        + visits["truth_delay_seconds"]
    ) / 60
    visits["err"] = visits["truth_delay_seconds"] - visits[f"pred_{MODEL}"]
    visits["err_af"] = (
        visits["truth_delay_seconds"] - visits[f"anchor_free_pred_{MODEL}"]
    )
    visits = visits.rename(columns={"actual_departure_delay_s": "dep_delay"})
    day = pd.to_datetime(visits["service_day"])
    visits["weekend"] = day.dt.dayofweek.ge(5)
    visits["day_start"] = (day - pd.Timestamp("2026-09-01")).dt.days * 1440.0
    visits["period"] = period(visits["arrive"])

    links = pd.read_csv(
        folder / "traversals.csv.gz",
        usecols=[
            *key,
            "segment_key",
            "upstream_is_first_stop",
            "actual_traversal_s",
            f"trav_{MODEL}",
        ],
    ).rename(columns={f"trav_{MODEL}": "rec_s"})
    links = links.merge(
        visits[[*key, "service_day", "fold", "weekend", "day_start", "arrive"]],
        on=key,
        validate="one_to_one",
    ).rename(columns={"arrive": "finish"})
    links["enter"] = links["finish"] - links["actual_traversal_s"] / 60
    links["err_s"] = links["actual_traversal_s"] - links["rec_s"]
    links["err_log"] = np.log(links["actual_traversal_s"] / links["rec_s"])
    # Two stop variants carry a handful of trips; too few to pair.
    links = links.loc[links.groupby("segment_key")["enter"].transform("size").ge(200)]
    by_segment = links.groupby("segment_key")["err_log"]
    links["z"] = (
        links["err_log"] - by_segment.transform("mean")
    ) / by_segment.transform("std")
    links["period"] = period(links["enter"])
    return visits, links.reset_index(drop=True)


def period(minutes: pd.Series) -> pd.Series:
    """Label local minutes with the recurring harness's time-of-day periods."""
    hour = (minutes / 60) % 24
    return pd.Series(
        np.select(
            [hour.ge(a) & hour.lt(b) for _, a, b in PERIODS],
            [p[0] for p in PERIODS],
            "?",
        ),
        index=minutes.index,
    )


def day_weights(n_days: int, reps: int, seed: int = 42) -> np.ndarray:
    """Return bootstrap counts of each service day, one row per replicate."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_days, np.full(n_days, 1 / n_days), size=reps).astype(float)
