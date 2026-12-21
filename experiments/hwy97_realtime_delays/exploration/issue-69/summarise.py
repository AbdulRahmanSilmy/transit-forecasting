"""Build every table behind the issue #69 answer and cache it (about half a minute).

Run after ``run_pairs.py``. Prints the tables; the figures read the cached copies.
All intervals are 95% intervals from resampling whole service days.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horizon_data import day_weights
from minutes_ahead import build, explained
from pair_correlation import GAP_EDGES, curve

LONG_LINK = "103745->102853"  # link to stop 6: the longest, with about twice the error of the others
AHEAD_EDGES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60]
FLAG_S = (
    240  # "large slowdown": earlier buses lost at least 4 min on the segments ahead
)


def mean_ci(
    day: np.ndarray,
    value: np.ndarray,
    weights: np.ndarray,
    over: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Mean (or ratio of sums, with ``over``) and its day-bootstrap interval."""
    n = weights.shape[1]
    top = np.bincount(day, value, n)
    bottom = np.bincount(day, over, n)
    below = weights @ bottom
    draws = (weights @ top)[below > 0] / below[below > 0]
    return top.sum() / bottom.sum(), *np.percentile(draws, [2.5, 97.5])


def pair_tables(cache: Path, weights: np.ndarray) -> dict[str, pd.DataFrame]:
    """Correlation by gap: overall and long link against the rest, with controls."""
    tables = {}
    for name, keep in (("all", None), ("long_link", True), ("other_links", False)):

        def read(kind: str) -> pd.DataFrame:
            m = pd.read_parquet(cache / f"pairs_{kind}.parquet")
            return m if keep is None else m.loc[m["segment"].eq(LONG_LINK) == keep]

        out, draws = curve(read("raw_same"), weights)
        cross, cross_draws = curve(read("raw_cross"), weights)
        out["cross"], out["cross_lo"], out["cross_hi"] = (
            cross["r"],
            cross["lo"],
            cross["hi"],
        )
        out["excess"] = out["r"] - out["cross"]
        out["excess_lo"], out["excess_hi"] = np.nanpercentile(
            draws - cross_draws, [2.5, 97.5], axis=0
        )
        for kind in (
            "rank_same",
            "rank_cross",
            "demeaned_same",
            "demeaned_cross",
            "shuffled_same",
        ):
            t = curve(read(kind), weights)[0]
            out[kind] = t["r"]
            if kind == "demeaned_same":
                out["demeaned_lo"], out["demeaned_hi"] = t["lo"], t["hi"]
        out.insert(
            0, "gap", [f"{a:.0f}-{b:.0f}" for a, b in zip(GAP_EDGES, GAP_EDGES[1:])]
        )
        out.insert(1, "mid", (GAP_EDGES[:-1] + GAP_EDGES[1:]) / 2)
        tables[f"gap_{name}"] = out
    return tables


def ceiling(
    table: pd.DataFrame, headway: float = 15, age: float = 9, buses: int = 10
) -> pd.DataFrame:
    """Best-case variance share removable per segment by minutes until the bus reaches it.

    Fits ``a exp(-gap / tau)`` to the same-day minus cross-day correlation
    (gaps over 5 min) and combines ``buses`` earlier traversals optimally. A
    straight reading of the correlation curve, not a tuned forecast.
    """
    use = table.loc[table["mid"].gt(5)]
    best = None
    for tau in np.arange(5, 400, 1.0):
        base = np.exp(-use["mid"] / tau)
        a = (use["pairs"] * base * use["excess"]).sum() / (use["pairs"] * base**2).sum()
        sse = (use["pairs"] * (use["excess"] - a * base) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, a, tau)
    _, a, tau = best
    steps = np.arange(buses) * headway
    k = a * np.exp(-np.abs(steps[:, None] - steps[None, :]) / tau)
    np.fill_diagonal(k, 1)
    rows = []
    for lead in (5, 15, 30, 45, 60, 90, 120, 150):
        c = a * np.exp(-(lead + age + steps) / tau)
        best_share = c @ np.linalg.solve(k, c)
        rows.append(
            {
                "lead": lead,
                "one_bus": c[0] ** 2,
                "ten_buses": best_share,
                "sd_cut": 1 - np.sqrt(1 - best_share),
            }
        )
    return pd.DataFrame(rows).assign(a=a, tau=tau)


def own_table(rows: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """Mean absolute errors after departure and the share removed, by minutes ahead."""
    out = []
    for label, g in rows.groupby("bin", observed=True):
        day, one = g["day_index"].to_numpy(), np.ones(len(g))
        rec = g["err"].abs().to_numpy()
        shifted = (g["err"] - g["err"].median()).abs().to_numpy()
        carry = (g["err"] - g["own"]).abs().to_numpy()
        fit = explained(g, ["own"], weights)
        both = explained(g, ["own", "probe3"], weights)
        extra = both["cut"] - fit["cut"]
        extra_lo, extra_hi = np.percentile(
            both["cut_draws"] - fit["cut_draws"], [2.5, 97.5]
        )
        row = {
            "ahead": label,
            "n": len(g),
            "visits": g.groupby(["trip_instance_key", "stop_sequence"]).ngroups,
            "rec": rec.mean(),
            "shifted": shifted.mean(),
            "departure_only": g["err_af"].abs().mean(),
            "carry": carry.mean(),
        }
        row["diff"], row["diff_lo"], row["diff_hi"] = mean_ci(
            day, carry - rec, weights, one
        )
        row["cut"], row["cut_lo"], row["cut_hi"] = mean_ci(
            day, rec - carry, weights, rec
        )
        row["cut_shifted"], row["cut_shifted_lo"], row["cut_shifted_hi"] = mean_ci(
            day, shifted - carry, weights, shifted
        )
        row |= {
            "slope": fit["slope_own"],
            "r2": fit["r2"],
            "r2_lo": fit["lo"],
            "r2_hi": fit["hi"],
            "fit_cut": fit["cut"],
            "fit_cut_lo": fit["cut_lo"],
            "fit_cut_hi": fit["cut_hi"],
            "both_r2": both["r2"],
            "both_cut": both["cut"],
            "both_cut_lo": both["cut_lo"],
            "both_cut_hi": both["cut_hi"],
            "extra": extra,
            "extra_lo": extra_lo,
            "extra_hi": extra_hi,
        }
        out.append(row)
    return pd.DataFrame(out)


def probe_table(rows: pd.DataFrame, weights: np.ndarray, by: str) -> pd.DataFrame:
    """What earlier buses' traversals explain on their own, with the other-day control."""
    out = []
    for label, g in rows.groupby(by, observed=True):
        live, control = explained(g, ["probe3"], weights), explained(
            g, ["probe3_control"], weights
        )
        last, stop = explained(g, ["probe"], weights), explained(
            g, ["stop_probe"], weights
        )
        known = explained(g, ["dep_delay"], weights)
        out.append(
            {
                "ahead": label,
                "n": len(g),
                "age": g["probe_age"].mean(),
                "mae": g["err"].abs().mean(),
                "r2": live["r2"],
                "r2_lo": live["lo"],
                "r2_hi": live["hi"],
                "r2_control": control["r2"],
                "cut": live["cut"],
                "cut_lo": live["cut_lo"],
                "cut_hi": live["cut_hi"],
                "cut_last_bus": last["cut"],
                "cut_stop_probe": stop["cut"],
                "cut_stop_probe_lo": stop["cut_lo"],
                "cut_stop_probe_hi": stop["cut_hi"],
                "cut_departure_known": known["cut"],
            }
        )
    return pd.DataFrame(out)


def flag_table(rows: pd.DataFrame, weights: np.ndarray, by: str) -> pd.DataFrame:
    """Extra lateness when earlier buses lost at least ``FLAG_S`` on the segments ahead.

    The error left after carrying the bus's own delay (before departure: the
    recurring forecast's error) is compared between flagged and other moments of
    the same clock hour, so repeating time-of-day error doesn't count.
    """
    rows = rows.assign(
        left_over=rows["err"] - rows["own"].fillna(0),
        hour=(rows["clock"] // 60).astype(int),
    )
    n = weights.shape[1]
    out = []
    for label, g in rows.groupby(by, observed=True):
        row, draws = {"ahead": label}, {}
        for name, column in (("live", "probe"), ("control", "probe_control")):
            flagged = g[column].ge(FLAG_S).to_numpy()
            typical = g.loc[~flagged].groupby("hour")["left_over"].mean()
            excess = (g["left_over"] - g["hour"].map(typical)).to_numpy()
            ok = flagged & np.isfinite(excess)
            day = g["day_index"].to_numpy()[ok]
            value, lo, hi = mean_ci(day, excess[ok], weights, np.ones(ok.sum()))
            row |= {name: value, f"{name}_lo": lo, f"{name}_hi": hi}
            with np.errstate(invalid="ignore", divide="ignore"):
                draws[name] = (weights @ np.bincount(day, excess[ok], n)) / (
                    weights @ np.bincount(day, minlength=n)
                )
            if name == "live":
                worst = np.bincount(day, excess[ok], n).argmax()
                row |= {
                    "n": ok.sum(),
                    "days": len(np.unique(day)),
                    "share": flagged.mean(),
                    "without_worst_day": excess[ok][day != worst].mean(),
                }
        row["diff"] = row["live"] - row["control"]
        row["diff_lo"], row["diff_hi"] = np.nanpercentile(
            draws["live"] - draws["control"], [2.5, 97.5]
        )
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    """Compute, print and cache all tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="folder used by run_pairs.py")
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    cache = Path(args.cache)
    visits, links = pd.read_parquet(cache / "visits.parquet"), pd.read_parquet(
        cache / "links.parquet"
    )
    weights = day_weights(visits["service_day"].nunique(), args.reps)
    tables = pair_tables(cache, weights)
    for name in ("long_link", "other_links"):
        tables[f"ceiling_{name}"] = ceiling(tables[f"gap_{name}"])

    rows = build(visits, links).dropna(subset=["probe", "probe_control"])
    left = rows.loc[rows["from_stop"].gt(0) & rows["ahead"].le(60)].copy()
    before = rows.loc[rows["from_stop"].eq(0)].copy()
    left["bin"] = pd.cut(
        left["ahead"],
        AHEAD_EDGES,
        labels=[f"{a}-{b}" for a, b in zip(AHEAD_EDGES, AHEAD_EDGES[1:])],
    )
    left["wide"] = pd.cut(
        left["ahead"], [0, 15, 30, 60], labels=["0-15", "15-30", "30-60"]
    )
    before["wide"] = pd.cut(
        before["ahead"], [0, 40, 80, 160], labels=["15-30", "45-75", "90-150"]
    )
    tables["own"] = own_table(left, weights)
    tables["probe_after"] = probe_table(left, weights, "bin")
    tables["probe_before"] = probe_table(before, weights, "ahead")
    tables["flag_after"] = flag_table(left, weights, "bin")
    tables["flag_before"] = flag_table(before, weights, "ahead")

    # Does it vary by time of day and day type?
    split = []
    for phase, frame in (("after", left), ("before", before)):
        groups = [
            (p, frame.loc[~frame["weekend"] & frame["period"].eq(p)])
            for p in ("am_peak", "midday", "pm_peak", "evening")
        ]
        groups += [
            ("weekday", frame.loc[~frame["weekend"]]),
            ("weekend", frame.loc[frame["weekend"]]),
        ]
        for group, part in groups:
            for label, g in part.groupby("wide", observed=True):
                g = g.assign(day_index=pd.factorize(g["service_day"], sort=True)[0])
                w = day_weights(g["day_index"].max() + 1, 1000)
                probe = explained(g, ["probe3"], w)
                row = {
                    "phase": phase,
                    "group": group,
                    "ahead": label,
                    "n": len(g),
                    "days": w.shape[1],
                    "mae": g["err"].abs().mean(),
                    "probe_cut": probe["cut"],
                    "probe_lo": probe["cut_lo"],
                    "probe_hi": probe["cut_hi"],
                    "probe_r2": probe["r2"],
                }
                if phase == "after":
                    own = explained(g, ["own"], w)
                    row |= {
                        "own_cut": own["cut"],
                        "own_lo": own["cut_lo"],
                        "own_hi": own["cut_hi"],
                        "both_cut": explained(g, ["own", "probe3"], w)["cut"],
                        "carry": (g["err"] - g["own"]).abs().mean(),
                    }
                split.append(row)
    tables["split"] = pd.DataFrame(split)

    # How much rests on single days? Weekday daytime, dropping the most influential days.
    robust = []
    for phase, frame in (("after", left), ("before", before)):
        for hours, part in (
            ("all", frame),
            (
                "weekday 9-18",
                frame.loc[
                    ~frame["weekend"] & frame["period"].isin(["midday", "pm_peak"])
                ],
            ),
        ):
            for label, g in part.groupby("wide", observed=True):
                worst = (
                    (g["err"] ** 2)
                    .groupby(g["service_day"])
                    .sum()
                    .nlargest(3)
                    .index.tolist()
                )
                for dropped in (0, 1, 3):
                    kept = g.loc[~g["service_day"].isin(worst[:dropped])]
                    kept = kept.assign(
                        day_index=pd.factorize(kept["service_day"], sort=True)[0]
                    )
                    w = day_weights(kept["day_index"].max() + 1, 1000)
                    fit = explained(kept, ["probe3"], w)
                    row = {
                        "phase": phase,
                        "hours": hours,
                        "ahead": label,
                        "days_dropped": dropped,
                        "dropped": ",".join(worst[:dropped]),
                        "n": len(kept),
                        "probe_cut": fit["cut"],
                        "lo": fit["cut_lo"],
                        "hi": fit["cut_hi"],
                        "r2": fit["r2"],
                    }
                    if phase == "after":
                        own = explained(kept, ["own"], w)["cut"]
                        row |= {
                            "own_cut": own,
                            "extra": explained(kept, ["own", "probe3"], w)["cut"] - own,
                        }
                    robust.append(row)
    tables["robust"] = pd.DataFrame(robust)

    # Share of stop visits whose bus is still waiting to leave, by minutes ahead.
    tables["waiting"] = (
        before.groupby("ahead")
        .size()
        .div(len(visits))
        .rename("not_left_yet")
        .reset_index()
    )

    # Does the delay error survive to the next stop? Early and late arrivals apart.
    ordered = visits.sort_values(["trip_instance_key", "stop_sequence"])
    following = ordered.groupby("trip_instance_key")[
        ["stop_sequence", "truth_delay_seconds"]
    ].shift(-1)
    step = ordered.assign(
        next_stop=following["stop_sequence"],
        next_delay=following["truth_delay_seconds"],
    )
    step = step.loc[step["next_stop"].eq(step["stop_sequence"] + 1)]
    step["state"] = np.select(
        [step["truth_delay_seconds"].lt(-30), step["truth_delay_seconds"].gt(120)],
        ["early", "late"],
        "on_time",
    )
    step["day_index"] = pd.factorize(step["service_day"], sort=True)[0]
    hold = []
    for (stop, state), g in step.loc[step["state"].ne("on_time")].groupby(
        ["stop_sequence", "state"]
    ):
        x, y = g["truth_delay_seconds"].to_numpy(), g["next_delay"].to_numpy()
        if len(g) < 100:
            continue
        kept = [
            np.polyfit(x, y, 1, w=np.sqrt(w))[0]
            for w in weights[:500, g["day_index"].to_numpy()]
        ]
        lo, hi = np.percentile(kept, [2.5, 97.5])
        hold.append(
            {
                "stop": stop,
                "state": state,
                "n": len(g),
                "mean_delay": x.mean(),
                "mean_next": y.mean(),
                "kept": np.polyfit(x, y, 1)[0],
                "lo": lo,
                "hi": hi,
            }
        )
    tables["hold"] = pd.DataFrame(hold)

    pd.set_option("display.width", 260, "display.max_columns", 60)
    for name, table in tables.items():
        table.to_parquet(cache / f"table_{name}.parquet")
        print(f"\n== {name}")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
