"""How alike are two Route 97 buses' traversal errors, by the time between them?

For every segment, each traversal (the target) is paired with every earlier
traversal that was already finished when the target entered the segment. The gap
is ``target enter - earlier finish``. For a real forecast this gap equals the
time until the bus reaches the segment plus the age of the earlier traversal.

Moments are kept per service day (or pair of days), so whole days can be
resampled and any subset of segments or periods pooled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from horizon_data import day_weights

GAP_EDGES = np.array(
    [0, 5, 10, 15, 20, 30, 40, 50, 60, 75, 90, 105, 120, 135, 150, 180], dtype=float
)
MOMENTS = ("n", "x", "y", "xx", "yy", "xy")


def add_values(links: pd.DataFrame) -> pd.DataFrame:
    """Add the versions of the traversal error that are correlated.

    Parameters
    ----------
    links : pandas.DataFrame
        Traversals from :func:`horizon_data.load`.

    Returns
    -------
    pandas.DataFrame
        With ``raw`` (log error standardised by segment), ``rank`` (its rank
        within the segment, centred), ``demeaned`` (raw minus the segment's mean that
        day) and ``shuffled`` (``demeaned`` shuffled within segment and day).
    """
    out = links.sort_values(["segment_key", "enter"]).reset_index(drop=True)
    out["raw"] = out["z"]
    out["rank"] = out.groupby("segment_key")["z"].rank(pct=True) - 0.5
    cell = [out["segment_key"], out["service_day"]]
    out["demeaned"] = out["raw"] - out.groupby(cell)["raw"].transform("mean")
    out["rank_demeaned"] = out["rank"] - out.groupby(cell)["rank"].transform("mean")
    rng = np.random.default_rng(42)
    out["shuffled"] = out.groupby(cell)["demeaned"].transform(
        lambda s: rng.permutation(s.to_numpy())
    )
    return out


def pair_moments(
    links: pd.DataFrame, value: str, *, cross_day: bool, edges: np.ndarray = GAP_EDGES
) -> pd.DataFrame:
    """Return pair moments by segment, target period, gap bin and day pair.

    Parameters
    ----------
    links : pandas.DataFrame
        Output of :func:`add_values`.
    value : str
        Column to correlate.
    cross_day : bool
        False pairs traversals of one service day. True pairs each target with
        traversals of the *other* days of the same forecast fold and day type
        (weekday or weekend), at the same clock gap. No live information can
        flow across such a pair, so this is the floor left by errors that repeat.
    edges : numpy.ndarray, optional
        Gap bin edges in minutes.

    Returns
    -------
    pandas.DataFrame
        One row per cell with the six moments in ``MOMENTS``.
    """
    days = np.sort(links["service_day"].unique())
    day_of = pd.Series(np.arange(len(days)), index=days)
    periods = np.sort(links["period"].unique())
    blocks = []
    for segment, rows in links.groupby("segment_key"):
        frames = {d: r for d, r in rows.groupby("service_day")}
        for d_target, target in frames.items():
            fold, weekend = target["fold"].iat[0], target["weekend"].iat[0]
            for d_probe, probe in frames.items():
                same = d_probe == d_target
                if same == cross_day:
                    continue
                if cross_day and (
                    probe["fold"].iat[0] != fold or probe["weekend"].iat[0] != weekend
                ):
                    continue
                gap = (target["enter"] - target["day_start"]).to_numpy()[:, None] - (
                    probe["finish"] - probe["day_start"]
                ).to_numpy()[None, :]
                bins = np.digitize(gap, edges) - 1
                keep = (gap >= edges[0]) & (bins < len(edges) - 1)
                j, i = np.nonzero(keep)
                x, y = probe[value].to_numpy()[i], target[value].to_numpy()[j]
                p = np.searchsorted(periods, target["period"].to_numpy())[j]
                cell = p * (len(edges) - 1) + bins[j, i]
                size = len(periods) * (len(edges) - 1)
                sums = [
                    np.bincount(cell, w, size)
                    for w in (None, x, y, x * x, y * y, x * y)
                ]
                block = pd.DataFrame(dict(zip(MOMENTS, sums)))
                block["period"] = np.repeat(periods, len(edges) - 1)
                block["bin"] = np.tile(np.arange(len(edges) - 1), len(periods))
                block = block.loc[block["n"].gt(0)]
                blocks.append(
                    block.assign(
                        segment=segment,
                        weekend=weekend,
                        d_target=day_of[d_target],
                        d_probe=day_of[d_probe],
                    )
                )
    return pd.concat(blocks, ignore_index=True)


def correlation(sums: np.ndarray) -> np.ndarray:
    """Return Pearson correlation from moments on the last axis."""
    n, x, y, xx, yy, xy = np.moveaxis(sums, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n * xy - x * y) / np.sqrt((n * xx - x * x) * (n * yy - y * y))


def curve(
    moments: pd.DataFrame, weights: np.ndarray, by: str = "bin"
) -> tuple[pd.DataFrame, np.ndarray]:
    """Correlation per group, with a service-day bootstrap.

    Parameters
    ----------
    moments : pandas.DataFrame
        From :func:`pair_moments`, optionally filtered.
    weights : numpy.ndarray
        Day counts per replicate, from :func:`horizon_data.day_weights`.
    by : str, optional
        Grouping column.

    Returns
    -------
    table : pandas.DataFrame
        ``pairs``, ``r``, ``lo`` and ``hi`` (95% interval) per group.
    draws : numpy.ndarray
        Correlation per replicate and group, for paired differences.
    """
    groups = np.sort(moments[by].unique())
    cell = moments.groupby([by, "d_target", "d_probe"], as_index=False)[
        list(MOMENTS)
    ].sum()
    values = cell[list(MOMENTS)].to_numpy()
    g = np.searchsorted(groups, cell[by])
    point = np.stack(
        [np.bincount(g, values[:, m], len(groups)) for m in range(6)], axis=1
    )
    a, b = cell["d_target"].to_numpy(), cell["d_probe"].to_numpy()
    draws = np.empty((len(weights), len(groups)))
    for r, w in enumerate(weights):
        # A pair of different days counts by the product of both days' weights.
        scale = np.where(a == b, w[a], w[a] * w[b])
        draws[r] = correlation(
            np.stack(
                [np.bincount(g, values[:, m] * scale, len(groups)) for m in range(6)],
                axis=1,
            )
        )
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    table = pd.DataFrame(
        {
            by: groups,
            "pairs": point[:, 0].astype(int),
            "r": correlation(point),
            "lo": lo,
            "hi": hi,
        }
    )
    return table, draws


def default_weights(links: pd.DataFrame, reps: int = 2000) -> np.ndarray:
    """Day bootstrap weights for the service days in ``links``."""
    return day_weights(links["service_day"].nunique(), reps)
