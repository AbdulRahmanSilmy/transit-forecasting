"""Issue #67: is the final trip-update report good enough to score short forecasts?

Compares the final report with an arrival measured from vehicle positions, then
scores Transit BC's own estimates under both definitions on the same visits.
Only Transit BC's published estimates are scored.

Rule fixed before scoring: the definition matters if switching it moves the MAE
of any 0-15 min bucket by 5% or more (the improvement the recurring study asks
of a new model), or the overall ETA Accuracy Benchmark score by 1 point or more.

``--cache`` holds ``trip_updates.parquet`` and ``vehicle_updates.parquet``: the
Route 97 direction-0 rows of the ``2026-11-10_2_months_r2`` snapshot, newest
first. ``--stops`` is that snapshot's ``static_gtfs/stops.txt``. Run with this
checkout's package on the path::

    PYTHONPATH=forecasting conda run -n transit_env python \
        experiments/hwy97_realtime_delays/exploration/issue-67/arrival_truth.py \
        --cache CACHE --stops STOPS --out OUT
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.delay_forecast_eval import prepare_origin_visits
from forecasting.vehicle_stop_times import (
    combine_arrival_times,
    position_arrival_times,
    vehicle_stop_times,
)

ROUTE, DIRECTION = "97-KEL", 0
LAST_SERVICE_DAY = pd.Timestamp("2026-11-10")  # the locked test starts on 11-11
JOURNEY = ["trip_id", "trip_start_timestamp"]
VISIT = [*JOURNEY, "stop_sequence"]
SAMPLE_SECONDS = 30
AGE_EDGES = [-np.inf, 0, 1, 2, 5, 10, np.inf]
AGE_LABELS = ["after arrival", "0-1", "1-2", "2-5", "5-10", "over 10"]
BUCKET_EDGES = [0, 180, 360, 600, 900]
BUCKETS = ["0-3", "3-6", "6-10", "10-15"]
EARLY_LIMIT = np.array([30, 60, 60, 90])  # bus may arrive this much earlier ...
LATE_LIMIT = np.array([90, 150, 210, 270])  # ... or later than predicted
LONG_EDGES = [900, 1800, 3600, 10800]
LONG_BUCKETS = ["15-30", "30-60", "60-180"]
LONG_SAMPLE_SECONDS = 300
QUEENSWAY, UBCO = "102853", "140102"
REPS, SEED = 2000, 42


def seconds(delta: pd.Series) -> pd.Series:
    """Return a timedelta series in seconds."""
    return delta.dt.total_seconds()


def build_visits(cache: Path, stops_file: Path) -> pd.DataFrame:
    """Join each visit's final report to its vehicle-based arrival."""
    columns = ["feed_timestamp", *JOURNEY, "trip_schedule_relationship"]
    columns += ["trip_route_id", "trip_direction_id", "stop_sequence", "stop_id"]
    columns += ["schedule_relationship", "arrival_delay", "arrival_time"]
    columns += ["departure_delay", "departure_time"]
    updates = pd.read_parquet(cache / "trip_updates.parquet", columns=columns)
    updates["id"] = np.arange(len(updates))[::-1]  # the file is newest first
    prepared = prepare_origin_visits(updates, route_id=ROUTE, direction_id=DIRECTION)
    del updates
    gc.collect()
    print(prepared.audit.to_string())
    visits = prepared.visits
    visits["trip_start_timestamp"] = pd.to_datetime(
        visits["trip_instance_key"].str.split("|").str[1]
    )
    visits["trip_id"] = visits["trip_id"].astype(str)
    for column in (
        "final_arrival_time",
        "final_departure_time",
        "final_feed_timestamp",
    ):
        visits[column] = visits[column].dt.tz_localize(None).astype("datetime64[us]")
    if visits["service_day"].max() > LAST_SERVICE_DAY:
        raise RuntimeError("The input reaches into the locked test period.")
    keep = [*VISIT, "stop_id", "service_day", "is_first_stop", "final_arrival_time"]
    keep += ["final_departure_time", "final_feed_timestamp", "score_exclusion_reason"]
    visits = visits[keep]

    pings = pd.read_parquet(cache / "vehicle_updates.parquet")
    pings = pings.dropna(subset=["trip_start_timestamp"])
    pings["trip_id"] = pings["trip_id"].astype(str)
    events = vehicle_stop_times(pings)
    visits = visits.merge(events.drop(columns="stop_id"), on=VISIT, how="left")
    visits["arrival_status"] = visits["arrival_status"].fillna("no_pings")
    visits["age_min"] = (
        seconds(visits["final_arrival_time"] - visits["final_feed_timestamp"]) / 60
    )
    visits["age_group"] = pd.cut(
        visits["age_min"], AGE_EDGES, right=False, labels=AGE_LABELS
    )
    visits["difference_s"] = seconds(
        visits["final_arrival_time"] - visits["arrival_time"]
    )
    stops = pd.read_csv(stops_file, dtype={"stop_id": str})
    visits["stop_name"] = visits["stop_id"].map(stops.set_index("stop_id")["stop_name"])
    visits["stop_name"] = visits["stop_name"].astype(str)
    measured = visits.assign(
        stopped=visits["stopped"].eq(True), stop_id=visits["stop_id"].astype(str)
    )
    visits["arrival_position"] = position_arrival_times(measured, pings, stops)
    report = (visits["final_arrival_time"], visits["final_feed_timestamp"])
    for option, column in (("b", "arrival_time"), ("c", "arrival_position")):
        combined = combine_arrival_times(visits[column], *report)
        visits[f"option_{option}"] = combined["time"]
    return visits


def agreement(group: pd.DataFrame, column: str = "difference_s") -> pd.Series:
    """Summarise final report minus vehicle arrival, in seconds."""
    difference = group[column].dropna()
    size = difference.abs()
    return pd.Series(
        {
            "visits": len(group),
            "usable": len(size),
            "coverage": len(size) / max(len(group), 1),
            "within_30s": size.le(30).mean(),
            "within_60s": size.le(60).mean(),
            "bias": difference.mean(),
            "median": difference.median(),
            "median_abs": size.median(),
            "p95_abs": size.quantile(0.95),
            "p99_abs": size.quantile(0.99),
            "max_abs": size.max(),
        }
    )


def compare_reports(visits: pd.DataFrame, cache: Path) -> dict[str, pd.DataFrame]:
    """Tabulate agreement by report age, stop and hour, and shared timestamps."""
    fresh = visits[visits["score_exclusion_reason"].eq("included")]
    either = visits[
        visits["score_exclusion_reason"].isin(["included", "stale_final_report"])
    ]
    # E010 kept every bracket up to 60 s, including a few later contradicted.
    raw = either[either["arrival_gap_seconds"].le(60)].copy()
    middle = (raw["arrival_after"] - raw["arrival_before"]) / 2
    raw["difference_s"] = seconds(
        raw["final_arrival_time"] - (raw["arrival_before"] + middle)
    )
    reproduced = pd.DataFrame(
        {
            "fresh": agreement(raw[raw["score_exclusion_reason"].eq("included")]),
            "stale": agreement(raw[raw["score_exclusion_reason"].ne("included")]),
            "fresh_and_stale": agreement(raw),
        }
    ).T
    hour = (fresh["final_arrival_time"] - pd.Timedelta(hours=7)).dt.hour
    usable = fresh[fresh["difference_s"].notna()].copy()
    usable["position_difference_s"] = seconds(
        usable["final_arrival_time"] - usable["arrival_position"]
    )
    tables = {
        "e010_check": reproduced,
        "by_age": either.groupby("age_group", observed=False).apply(agreement),
        "by_age_without_ubco": either[either["stop_id"].ne(UBCO)]
        .groupby("age_group", observed=False)
        .apply(agreement),
        "by_stop": fresh.groupby(["stop_id", "stop_name"]).apply(agreement),
        "by_hour": fresh.groupby(hour.rename("hour")).apply(agreement),
        "by_stop_position_estimate": usable.groupby(["stop_id", "stop_name"]).apply(
            agreement, column="position_difference_s"
        ),
        "status": fresh.groupby(["stop_name", "arrival_status"])
        .size()
        .unstack(fill_value=0),
    }
    pings = pd.read_parquet(
        cache / "vehicle_updates.parquet",
        columns=[*JOURNEY, "timestamp", "current_stop_sequence", "current_status"],
    ).dropna(subset=["trip_start_timestamp"])
    pings["trip_id"] = pings["trip_id"].astype(str)
    pings = pings.drop_duplicates([*JOURNEY, "timestamp"])
    rows = {}
    for shift in (0, 3, 7):  # shifted copies give the rate expected by chance
        probe = usable[[*JOURNEY, "stop_sequence", "age_min"]].assign(
            timestamp=usable["final_arrival_time"] + pd.Timedelta(seconds=shift)
        )
        found = probe.merge(pings, on=[*JOURNEY, "timestamp"], how="left")
        hit = found["current_status"].notna()
        at_stop = hit & found["current_status"].le(1)
        after = found["age_min"].lt(0)
        rows[f"shifted {shift} s"] = {
            "all": hit.mean(),
            "published_after": hit[after].mean(),
            "published_before": hit[~after].mean(),
            "published_after_ping_at_stop": at_stop[after].mean(),
        }
    tables["report_equals_ping_time"] = pd.DataFrame(rows).T
    outside = pd.DataFrame(
        {
            "before_bracket": usable["final_arrival_time"] < usable["arrival_before"],
            "after_bracket": usable["final_arrival_time"] > usable["arrival_after"],
        }
    )
    tables["outside_bracket"] = outside.groupby(usable["stop_id"]).mean()
    return tables


def sample_estimates(
    visits: pd.DataFrame, cache: Path, step: int, horizon: int
) -> pd.DataFrame:
    """Read Transit BC's estimate in force every ``step`` s up to ``horizon`` s ahead.

    Sample times are multiples of ``step`` on the clock, so they don't depend
    on either definition of the arrival. The estimate in force is the visit's
    latest row published at or before the sample.
    """
    visits = visits.reset_index(drop=True)
    epoch = pd.Timestamp("2026-01-01")
    truths = {
        "report": "final_arrival_time",
        "vehicle": "arrival_time",
        "position": "arrival_position",
        "bracket_start": "arrival_before",
        "bracket_end": "arrival_after",
        "option_b": "option_b",
        "option_c": "option_c",
    }
    usable = visits["arrival_status"].eq("ok")
    clock = {name: seconds(visits[column] - epoch) for name, column in truths.items()}
    for name in ("bracket_start", "bracket_end"):
        clock[name] = clock[name].where(usable)
    main = pd.concat([clock["report"], clock["vehicle"]], axis=1)
    first = np.floor((main.min(axis=1) - horizon) / step).astype("int64")
    last = np.floor(main.max(axis=1) / step).astype("int64")
    counts = (last - first + 1).to_numpy()
    visit = np.repeat(np.arange(len(visits)), counts)
    steps = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    time = (np.repeat(first.to_numpy(), counts) + steps) * step

    updates = pd.read_parquet(
        cache / "trip_updates.parquet",
        columns=["feed_timestamp", *VISIT, "arrival_time"],
    ).iloc[::-1]
    updates["trip_id"] = updates["trip_id"].astype(str)
    updates = updates.merge(
        visits[VISIT].assign(visit=np.arange(len(visits))), on=VISIT, how="inner"
    )
    updates["published"] = seconds(updates["feed_timestamp"] - epoch).astype("int64")
    updates["predicted"] = seconds(updates["arrival_time"] - epoch)
    updates = updates[["visit", "published", "predicted"]].sort_values(
        ["visit", "published"], kind="stable", ignore_index=True
    )
    width = 10**9
    key = updates["visit"].to_numpy() * width + updates["published"].to_numpy()
    row = np.searchsorted(key, visit * width + time, side="right") - 1
    known = (row >= 0) & (updates["visit"].to_numpy()[row] == visit)
    final_row = updates.groupby("visit").tail(1)
    is_final = np.zeros(len(updates), dtype=bool)
    is_final[final_row.index] = True
    samples = pd.DataFrame(
        {
            "visit": visit.astype("int32"),
            "time": time,
            "predicted": np.where(known, updates["predicted"].to_numpy()[row], np.nan),
            "is_final": is_final[row] & known,
        }
    )
    for name, values in clock.items():
        samples[name] = values.to_numpy()[visit]
    for column in ("service_day", "stop_id", "age_min"):
        samples[column] = visits[column].to_numpy()[visit]
    samples["usable"] = usable.to_numpy()[visit]
    return samples


def score_rows(
    samples: pd.DataFrame,
    truth: str,
    bucket_by: str | None = None,
    edges: list[int] = BUCKET_EDGES,
) -> pd.DataFrame:
    """Score samples against one definition; the bucket is time to that arrival."""
    lead = samples[bucket_by or truth] - samples["time"]
    keep = lead.ge(edges[0]) & lead.lt(edges[-1]) & samples["predicted"].notna()
    chosen = samples[keep]
    bucket = np.digitize(lead[keep], edges) - 1
    error = (chosen["predicted"] - chosen[truth]).to_numpy()
    # Accuracy windows exist only for the benchmark's four buckets.
    window = np.minimum(bucket, len(EARLY_LIMIT) - 1)
    early, late = EARLY_LIMIT[window], LATE_LIMIT[window]
    return pd.DataFrame(
        {
            "service_day": chosen["service_day"].to_numpy(),
            "bucket": bucket,
            "n": 1,
            "abs": np.abs(error),
            "error": error,
            "hit": (error <= early) & (-error <= late),
            "too_late": error > early,
            "is_final": chosen["is_final"].to_numpy(),
        }
    )


def day_totals(scored: pd.DataFrame, buckets: int = 4) -> np.ndarray:
    """Sum scores to an array of service day x bucket x measure."""
    measures = ["n", "abs", "error", "hit", "too_late", "is_final"]
    totals = scored.groupby(["service_day", "bucket"])[measures].sum()
    days = totals.index.get_level_values(0).unique()
    index = pd.MultiIndex.from_product([days, range(buckets)])
    array = totals.reindex(index, fill_value=0).to_numpy(float)
    return array.reshape(len(days), buckets, len(measures))


def rates(totals: np.ndarray) -> np.ndarray:
    """Turn summed scores into MAE, bias, accuracy, missed-bus and final shares.

    The last row is the unweighted mean of the buckets.
    """
    values = totals[..., 1:] / totals[..., :1]
    return np.concatenate([values, values.mean(axis=-2, keepdims=True)], axis=-2)


def compare_definitions(
    first: pd.DataFrame, second: pd.DataFrame, buckets: list[str] = BUCKETS
) -> pd.DataFrame:
    """Score two definitions with intervals from resampling whole service days."""
    a, b = day_totals(first, len(buckets)), day_totals(second, len(buckets))
    if len(a) != len(b):
        raise RuntimeError("The definitions cover different service days.")
    draws = np.random.default_rng(SEED).integers(0, len(a), (REPS, len(a)))
    boot_a = rates(np.stack([a[draw].sum(axis=0) for draw in draws]))
    boot_b = rates(np.stack([b[draw].sum(axis=0) for draw in draws]))
    point_a, point_b = rates(a.sum(axis=0)), rates(b.sum(axis=0))
    rows = []
    for row, bucket in enumerate([*buckets, "mean"]):
        entry = {"bucket": bucket}
        if row < len(buckets):
            entry |= {"n_a": a[:, row, 0].sum(), "n_b": b[:, row, 0].sum()}
        for column, name in enumerate(["mae", "bias", "accuracy", "too_late"]):
            change = boot_b[:, row, column] - boot_a[:, row, column]
            low, high = np.quantile(change, [0.025, 0.975])
            entry |= {
                f"{name}_a": point_a[row, column],
                f"{name}_b": point_b[row, column],
                f"{name}_change": point_b[row, column] - point_a[row, column],
                f"{name}_low": low,
                f"{name}_high": high,
            }
        entry["mae_change_pct"] = 100 * entry["mae_change"] / entry["mae_a"]
        rows.append(entry)
    return pd.DataFrame(rows).set_index("bucket")


def noise_control(both: pd.DataFrame) -> pd.DataFrame:
    """Show how much of the change the vehicle method's own error could cause.

    Moving each vehicle arrival at random by up to half its ping gap repeats
    the method's largest possible error; the extra MAE is an upper estimate of
    what that error adds to the vehicle-based scores.
    """
    visits = both.drop_duplicates("visit").set_index("visit")
    gap = visits["bracket_end"] - visits["bracket_start"]
    shift = np.random.default_rng(SEED).uniform(-0.5, 0.5, len(visits)) * gap
    moved = both.assign(moved=both["position"] + both["visit"].map(shift))
    rows = {}
    for truth in ("report", "position", "moved"):
        values = rates(day_totals(score_rows(moved, truth)).sum(axis=0))
        rows[truth] = {
            f"{name} {bucket}": values[row, column]
            for column, name in ((0, "mae"), (2, "accuracy"))
            for row, bucket in enumerate(BUCKETS)
        }
    return pd.DataFrame(rows).T


def score_all(samples: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Score Transit BC's estimates under each definition and population."""
    both = samples[samples["usable"]]
    base = score_rows(both, "report")
    exchange = both["stop_id"].eq(QUEENSWAY)
    tables = {
        "main": compare_definitions(base, score_rows(both, "vehicle")),
        "same_samples": compare_definitions(
            score_rows(both, "report", "vehicle"), score_rows(both, "vehicle")
        ),
        "without_queensway": compare_definitions(
            score_rows(both[~exchange], "report"),
            score_rows(both[~exchange], "vehicle"),
        ),
        "queensway_only": compare_definitions(
            score_rows(both[exchange], "report"),
            score_rows(both[exchange], "vehicle"),
        ),
        "position_estimate": compare_definitions(base, score_rows(both, "position")),
        "position_without_queensway": compare_definitions(
            score_rows(both[~exchange], "report"),
            score_rows(both[~exchange], "position"),
        ),
        "bracket_start": compare_definitions(base, score_rows(both, "bracket_start")),
        "bracket_end": compare_definitions(base, score_rows(both, "bracket_end")),
    }
    tables["option_b"] = compare_definitions(
        score_rows(samples, "report"), score_rows(samples, "option_b")
    )
    tables["option_c"] = compare_definitions(
        score_rows(samples, "report"), score_rows(samples, "option_c")
    )
    tables["noise_control"] = noise_control(both)
    # Option A: does a tighter age limit on the report close the gap?
    rows = {}
    for limit in (10, 5, 2, 1, 0):
        kept = both[both["age_min"] <= limit]
        report = rates(day_totals(score_rows(kept, "report")).sum(axis=0))
        vehicle = rates(day_totals(score_rows(kept, "position")).sum(axis=0))
        rows[limit] = {
            "visits_kept": samples.loc[samples["age_min"] <= limit, "visit"].nunique(),
            "report_mae_0_3": report[0, 0],
            "vehicle_mae_0_3": vehicle[0, 0],
            "report_accuracy_0_3": report[0, 2],
            "vehicle_accuracy_0_3": vehicle[0, 2],
        }
    tables["option_a"] = pd.DataFrame(rows).T.rename_axis("max_age_min")
    # Selection: the same definition on visits with and without a vehicle arrival.
    rows = {}
    for name, chosen in {
        "vehicle arrival": both,
        "no vehicle arrival, UBCO": samples[
            ~samples["usable"] & samples["stop_id"].eq(UBCO)
        ],
        "no vehicle arrival, other stops": samples[
            ~samples["usable"] & samples["stop_id"].ne(UBCO)
        ],
    }.items():
        scored = score_rows(chosen, "report")
        values = rates(day_totals(scored).sum(axis=0))
        for row, bucket in enumerate([*BUCKETS, "mean"]):
            rows[(name, bucket)] = {
                "visits": chosen["visit"].nunique(),
                "mae": values[row, 0],
                "bias": values[row, 1],
                "accuracy": values[row, 2],
            }
    tables["selection"] = pd.DataFrame(rows).T
    # How often the estimate in force is the final report itself.
    shares = {}
    for name, truth, chosen in (
        ("time to vehicle arrival", "vehicle", both),
        ("time to reported arrival", "report", samples),
    ):
        scored = score_rows(chosen, truth)
        shares[name] = scored.groupby("bucket")["is_final"].mean()
    split = score_rows(both, "vehicle").groupby(["bucket", "is_final"])["abs"]
    under_report = score_rows(both, "report", "vehicle")
    shares["vehicle MAE when final"] = split.mean().unstack()[True]
    shares["vehicle MAE when not final"] = split.mean().unstack()[False]
    other = under_report.groupby(["bucket", "is_final"])["abs"].mean().unstack()
    shares["report MAE when not final"] = other[False]
    for name, chosen in (
        ("reported arrival, UBCO", samples[samples["stop_id"].eq(UBCO)]),
        ("reported arrival, other stops", samples[samples["stop_id"].ne(UBCO)]),
    ):
        scored = score_rows(chosen, "report")
        shares[name] = scored.groupby("bucket")["is_final"].mean()
    tables["estimate_is_final"] = pd.DataFrame(shares).set_axis(BUCKETS)
    return tables


def main() -> None:
    """Run every table and save them with the cached frames for figures.py."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stops", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    visits = build_visits(args.cache, args.stops)
    visits.to_parquet(args.out / "visits.parquet")
    tables = compare_reports(visits, args.cache)
    gc.collect()
    fresh = visits[visits["score_exclusion_reason"].eq("included")]
    samples = sample_estimates(fresh, args.cache, SAMPLE_SECONDS, BUCKET_EDGES[-1])
    samples.to_parquet(args.out / "samples.parquet")
    print(
        "sampled estimates",
        len(samples),
        "none in force",
        samples["predicted"].isna().sum(),
    )
    tables |= score_all(samples)
    del samples
    gc.collect()
    ahead = sample_estimates(fresh, args.cache, LONG_SAMPLE_SECONDS, LONG_EDGES[-1])
    for option in ("vehicle", "position"):
        tables[f"long_{option}"] = compare_definitions(
            *(
                score_rows(ahead[ahead["usable"]], truth, edges=LONG_EDGES)
                for truth in ("report", option)
            ),
            LONG_BUCKETS,
        )
    later = visits[~visits["is_first_stop"]]
    tables["visits_by_exclusion"] = later.groupby("score_exclusion_reason").agg(
        visits=("stop_id", "size"),
        vehicle_arrival=("arrival_time", "count"),
        within_60s=("difference_s", lambda values: values.abs().le(60).sum()),
        vehicle_not_nov_1=(
            "arrival_time",
            lambda values: values[
                visits.loc[values.index, "service_day"].ne(pd.Timestamp("2026-11-01"))
            ].count(),
        ),
        option_b=("option_b", "count"),
        option_c=("option_c", "count"),
    )
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv")
        print(f"\n== {name}\n{table.round(3).to_string()}")


if __name__ == "__main__":
    main()
