"""What each kind of live information explains, by minutes ahead.

A row is one stop visit seen from one earlier moment ``t``:

- **After departure**: ``t`` is each moment the bus reached (or, at the first
  stop, left) an earlier stop.
- **Before departure**: ``t`` is a fixed number of minutes before the recurring
  forecast's arrival time, kept only while the *scheduled* departure is later.

``ahead`` is the recurring forecast's remaining time, so it is known at ``t``.
Counting back from the *actual* arrival would select on the outcome: only slow
trips are still 50 min from a stop after leaving.

What was already known at ``t``:

- ``own``: the bus's delay error now (delay minus recurring forecast). Missing
  before departure.
- ``probe``: over the segments still to run, the sum of the latest finished
  traversal's error by an earlier bus that service day (``probe3``: mean of the
  last three).
- ``stop_probe``: the previous bus's delay error at the target stop.
- ``*_control``: the same from another day at the same clock time.

These are used in correlations and straight-line fits only. They describe how
much the information could explain; they are not a forecast and are not scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BEFORE = (15, 30, 45, 60, 75, 90, 105, 120, 135, 150)


def _latest(links: pd.DataFrame, wanted: pd.DataFrame, n_last: int = 3) -> pd.DataFrame:
    """Return the latest finished traversals' errors for (segment, day, time) rows.

    Parameters
    ----------
    links : pandas.DataFrame
        Traversals with ``segment_key``, ``service_day``, ``clock_finish``
        (minutes into the service date) and ``err_log``.
    wanted : pandas.DataFrame
        Rows with ``segment_key``, ``probe_day`` and ``clock`` (minutes).
    n_last : int, optional
        How many traversals the ``mean`` column averages.

    Returns
    -------
    pandas.DataFrame
        ``last`` and ``mean`` log errors (0 when no bus has finished yet) and
        ``age`` in minutes (NaN then), aligned with ``wanted``.
    """
    out = pd.DataFrame({"last": 0.0, "mean": 0.0, "age": np.nan}, index=wanted.index)
    groups = {
        key: g.sort_values("clock_finish")
        for key, g in links.groupby(["segment_key", "service_day"])
    }
    for key, rows in wanted.groupby(["segment_key", "probe_day"]):
        probes = groups.get(key)
        if probes is None:
            continue
        finish, error = probes["clock_finish"].to_numpy(), probes["err_log"].to_numpy()
        count = np.searchsorted(finish, rows["clock"].to_numpy(), side="right")
        total = np.concatenate([[0.0], np.cumsum(error)])
        first = np.maximum(count - n_last, 0)
        some = count > 0
        index = rows.index[some]
        out.loc[index, "last"] = error[count[some] - 1]
        out.loc[index, "mean"] = (total[count] - total[first])[some] / (count - first)[
            some
        ]
        out.loc[index, "age"] = rows["clock"].to_numpy()[some] - finish[count[some] - 1]
    return out


def control_days(visits: pd.DataFrame) -> dict[str, str]:
    """Map each service day to the next one of its fold and day type (cyclic)."""
    days = (
        visits[["service_day", "fold", "weekend"]]
        .drop_duplicates()
        .sort_values("service_day")
    )
    result: dict[str, str] = {}
    for _, group in days.groupby(["fold", "weekend"]):
        values = group["service_day"].tolist()
        if len(values) > 1:
            result.update(zip(values, values[1:] + values[:1]))
    return result


def _moments(visits: pd.DataFrame, before: tuple[int, ...]) -> pd.DataFrame:
    """List (target visit, moment) rows with the bus's own state at that moment."""
    journeys = visits.groupby("trip_instance_key")
    position = journeys.cumcount().to_numpy()
    target = np.repeat(np.arange(len(visits)), position)
    earlier = np.concatenate(
        [np.arange(i - p, i) for i, p in enumerate(position)]
    ).astype(int)
    v = {
        c: visits[c].to_numpy()
        for c in (
            "arrive",
            "forecast",
            "err",
            "err_af",
            "depart",
            "dep_delay",
            "sched_depart",
            "stop_sequence",
        )
    }
    en_route = pd.DataFrame(
        {
            "target": target,
            "from_stop": v["stop_sequence"][earlier],
            "t": v["arrive"][earlier],
            "ahead": v["forecast"][target] - v["forecast"][earlier],
            "own": v["err"][earlier],
            "own_route": v["err_af"][earlier],
        }
    )
    at_departure = pd.DataFrame(
        {
            "target": np.arange(len(visits)),
            "from_stop": 1,
            "t": v["depart"],
            "ahead": v["forecast"] - v["sched_depart"],
            "own": v["dep_delay"],
            "own_route": 0.0,
        }
    )
    waiting = pd.concat(
        [
            pd.DataFrame(
                {
                    "target": np.arange(len(visits)),
                    "from_stop": 0,
                    "t": v["forecast"] - h,
                    "ahead": float(h),
                }
            ).loc[v["sched_depart"] > v["forecast"] - h]
            for h in before
        ]
    )
    return pd.concat([en_route, at_departure, waiting], ignore_index=True)


def build(
    visits: pd.DataFrame, links: pd.DataFrame, before: tuple[int, ...] = BEFORE
) -> pd.DataFrame:
    """Return one row per stop visit and earlier moment.

    Parameters
    ----------
    visits, links : pandas.DataFrame
        From :func:`horizon_data.load`.
    before : tuple of int, optional
        Minutes ahead looked at before departure.

    Returns
    -------
    pandas.DataFrame
        The target's ``err`` and ``err_af``, ``ahead`` (minutes), ``from_stop``
        (0 before departure, 1 at departure) and the known quantities of the
        module docstring, in seconds.
    """
    links = links.assign(clock_finish=links["finish"] - links["day_start"])
    first = links.loc[links["upstream_is_first_stop"]].set_index("trip_instance_key")[
        "enter"
    ]
    visits = visits.assign(depart=visits["trip_instance_key"].map(first)).dropna(
        subset=["depart"]
    )
    visits["sched_depart"] = visits["depart"] - visits["dep_delay"] / 60
    visits["forecast"] = visits["arrive"] - visits["err"] / 60
    segment = links.set_index(["trip_instance_key", "stop_sequence"])[
        ["segment_key", "rec_s"]
    ]
    visits = visits.join(segment, on=["trip_instance_key", "stop_sequence"])
    visits = visits.sort_values(["trip_instance_key", "stop_sequence"]).reset_index(
        drop=True
    )
    partner = control_days(visits)
    rows = _moments(visits, before)
    keep = [
        "trip_instance_key",
        "stop_sequence",
        "service_day",
        "weekend",
        "period",
        "err",
        "err_af",
        "dep_delay",
        "day_start",
    ]
    rows = rows.join(visits[keep], on="target")
    rows["clock"] = rows["t"] - rows["day_start"]

    # One row per segment still to run: from the stop after ``from_stop`` to the target.
    position = visits.groupby("trip_instance_key").cumcount().to_numpy()
    start = np.arange(len(visits)) - position
    stops = visits["stop_sequence"].to_numpy()
    parts = []
    for back in range(int(position.max()) + 1):
        stop = rows["target"].to_numpy() - back
        ok = stop >= start[rows["target"]]
        ok &= (
            np.where(ok, stops[np.maximum(stop, 0)], -1) > rows["from_stop"].to_numpy()
        )
        parts.append(pd.DataFrame({"row": np.flatnonzero(ok), "stop": stop[ok]}))
    todo = pd.concat(parts, ignore_index=True)
    todo["segment_key"] = visits["segment_key"].to_numpy()[todo["stop"]]
    todo["rec_s"] = visits["rec_s"].to_numpy()[todo["stop"]]
    todo["clock"] = rows["clock"].to_numpy()[todo["row"]]
    todo["day"] = rows["service_day"].to_numpy()[todo["row"]]
    todo = todo.dropna(subset=["segment_key"]).reset_index(drop=True)
    for suffix, days in (("", todo["day"]), ("_control", todo["day"].map(partner))):
        found = _latest(links, todo.assign(probe_day=days))
        rows["probe" + suffix] = (
            (todo["rec_s"] * np.expm1(found["last"])).groupby(todo["row"]).sum()
        )
        rows["probe3" + suffix] = (
            (todo["rec_s"] * np.expm1(found["mean"])).groupby(todo["row"]).sum()
        )
        if not suffix:
            rows["probe_age"] = found["age"].groupby(todo["row"]).mean()

    # The previous bus's delay error at the target stop itself.
    at_stop = visits.assign(
        segment_key=visits["stop_sequence"].astype(str),
        clock_finish=visits["arrive"] - visits["day_start"],
        err_log=visits["err"],
    )
    asked = rows.assign(segment_key=rows["stop_sequence"].astype(str))
    for suffix, days in (
        ("", rows["service_day"]),
        ("_control", rows["service_day"].map(partner)),
    ):
        rows["stop_probe" + suffix] = _latest(at_stop, asked.assign(probe_day=days))[
            "last"
        ]
    rows["day_index"] = pd.factorize(rows["service_day"], sort=True)[0]
    return rows.drop(columns=["target", "day_start"])


def explained(
    rows: pd.DataFrame, columns: list[str], weights: np.ndarray, target: str = "err"
) -> dict:
    """Share of the target's variance a straight-line fit explains, with day bootstrap.

    Parameters
    ----------
    rows : pandas.DataFrame
        Rows of one horizon, with ``day_index``.
    columns : list of str
        Explaining columns; a constant is always included.
    weights : numpy.ndarray
        Bootstrap day counts.
    target : str, optional
        Column to explain.

    Returns
    -------
    dict
        ``r2``, ``lo``, ``hi``, slopes, mean absolute error with the constant
        only (``mae0``) and with the fit (``mae1``), and the interval of the
        relative reduction (``cut``, ``cut_lo``, ``cut_hi``), whose replicates are
        in ``cut_draws``. The slopes are fitted once for ``cut`` and refitted per
        replicate for ``r2``.
    """
    x = np.column_stack([np.ones(len(rows)), *(rows[c].to_numpy() for c in columns)])
    y = rows[target].to_numpy()
    day = rows["day_index"].to_numpy()
    n_days, p = weights.shape[1], x.shape[1]
    xx = np.stack(
        [
            np.bincount(day, x[:, a] * x[:, b], n_days)
            for a in range(p)
            for b in range(p)
        ],
        1,
    )
    xy = np.stack([np.bincount(day, x[:, a] * y, n_days) for a in range(p)], 1)
    yy = np.bincount(day, y * y, n_days)

    def fit(w: np.ndarray) -> tuple[np.ndarray, float]:
        a, b = (w @ xx).reshape(p, p), w @ xy
        beta = np.linalg.solve(a, b)
        total = w @ yy - b[0] ** 2 / a[0, 0]
        return beta, 1 - (w @ yy - beta @ b) / total

    beta, r2 = fit(np.ones(n_days))
    base = np.bincount(day, np.abs(y - y.mean()), n_days)
    left = np.bincount(day, np.abs(y - x @ beta), n_days)
    draws = np.array([fit(w)[1] for w in weights])
    cut = 1 - (weights @ left) / (weights @ base)
    return {
        "n": len(rows),
        "r2": r2,
        "lo": np.percentile(draws, 2.5),
        "hi": np.percentile(draws, 97.5),
        **{f"slope_{c}": b for c, b in zip(columns, beta[1:])},
        "mae0": base.sum() / len(rows),
        "mae1": left.sum() / len(rows),
        "cut": 1 - left.sum() / base.sum(),
        "cut_lo": np.percentile(cut, 2.5),
        "cut_hi": np.percentile(cut, 97.5),
        "cut_draws": cut,
    }
