"""Issue #70: does the choice between MAE and the ETA Accuracy Benchmark matter?

Shifts all of Transit BC's published estimates earlier or later in 15 s steps
and finds the best shift under each measure. Only Transit BC's estimates are
used; no forecast of ours is built or scored.

Rule fixed before running: the choice matters if the best overall shifts differ
by more than one 15 s step and tuning for one measure costs at least 5% of MAE,
or 1 point of benchmark score, on the other. These are the thresholds #67 used.

The true arrival is the one the owner chose in #67: vehicle positions placed by
distance and speed, with a final report at most 5 min old filling in from 6 min
ahead. The benchmark's buckets and windows come from ``arrival_truth.py``, and
"overall" is the plain mean of the four buckets for both measures.

``--cache`` and ``--stops`` are the inputs of ``arrival_truth.py``. Run with both
the package and the #67 folder on the path::

    PYTHONPATH=forecasting:experiments/hwy97_realtime_delays/exploration/issue-67 \
        conda run -n transit_env python \
        experiments/hwy97_realtime_delays/exploration/issue-70/shift_estimates.py \
        --cache CACHE --stops STOPS --out OUT
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from arrival_truth import (
    BUCKET_EDGES,
    BUCKETS,
    EARLY_LIMIT,
    JOURNEY,
    LATE_LIMIT,
    QUEENSWAY,
    REPS,
    SAMPLE_SECONDS,
    SEED,
    build_visits,
    sample_estimates,
)

SHIFTS = np.arange(-300, 301, 15)  # negative: predict an earlier arrival
FALLBACK_FROM_SECONDS = 360
MEASURES = ("mae", "accuracy")
OVERALL = len(BUCKETS)


def load_visits(cache: Path, stops: Path, out: Path) -> pd.DataFrame:
    """Build the visits once and reuse the copy in ``out`` after that."""
    saved = out / "visits.parquet"
    if not saved.exists():
        build_visits(cache, stops).to_parquet(saved)
    return pd.read_parquet(saved)


def errors(
    samples: pd.DataFrame, truth: str = "option_c", fallback: bool = True
) -> pd.DataFrame:
    """Return predicted minus actual arrival for every sample in a bucket.

    With ``fallback``, visits without a vehicle arrival count from 6 min ahead
    only. Without it they are left out of every bucket. #67's sampler can stop
    one sample short when the distance-and-speed arrival is the latest of the
    three, which leaves out about 0.5% of the 0-3 min samples.
    """
    lead = samples[truth] - samples["time"]
    keep = lead.ge(0) & lead.lt(BUCKET_EDGES[-1]) & samples["predicted"].notna()
    keep &= samples["position"].notna() | (fallback & lead.ge(FALLBACK_FROM_SECONDS))
    chosen = samples[keep]
    result = chosen[["service_day", "stop_id", "visit", "time", "departed"]].copy()
    result["bucket"] = np.digitize(lead[keep], BUCKET_EDGES) - 1
    result["error"] = chosen["predicted"] - chosen[truth]
    result["lead"] = lead[keep]
    return result


def daily_curves(frame: pd.DataFrame, clip: bool = False) -> np.ndarray:
    """Sum the scores to service day x bucket x shift x (count, abs, hit).

    ``clip`` stops a shifted estimate from falling before the time it is shown.
    """
    day, _ = pd.factorize(frame["service_day"], sort=True)
    bucket = frame["bucket"].to_numpy()
    cell = day * len(BUCKETS) + bucket
    size = (day.max() + 1) * len(BUCKETS)
    early, late = EARLY_LIMIT[bucket], LATE_LIMIT[bucket]
    error, floor = frame["error"].to_numpy(), -frame["lead"].to_numpy()
    totals = np.empty((size, len(SHIFTS), 3))
    for column, shift in enumerate(SHIFTS):
        moved = error + shift
        if clip:
            moved = np.maximum(moved, floor)
        hit = (moved <= early) & (-moved <= late)
        totals[:, column, 0] = np.bincount(cell, minlength=size)
        totals[:, column, 1] = np.bincount(cell, np.abs(moved), size)
        totals[:, column, 2] = np.bincount(cell, hit, size)
    return totals.reshape(-1, len(BUCKETS), len(SHIFTS), 3)


def curves(totals: np.ndarray) -> np.ndarray:
    """Turn summed scores into (bucket + overall) x shift x (MAE, accuracy %)."""
    values = totals[..., 1:] / totals[..., :1] * [1, 100]
    return np.concatenate([values, values.mean(axis=-3, keepdims=True)], axis=-3)


def best_shifts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the index of the best shift under MAE and under the benchmark."""
    return values[..., 0].argmin(axis=-1), values[..., 1].argmax(axis=-1)


def at(values: np.ndarray, index: np.ndarray, measure: int) -> np.ndarray:
    """Read one measure at the given shift of every row."""
    return np.take_along_axis(values[..., measure], index[..., None], -1)[..., 0]


def trade_off(values: np.ndarray) -> dict[str, np.ndarray]:
    """Compare the best shifts, and what tuning for one costs on the other."""
    mae_best, benchmark_best = best_shifts(values)
    zero = np.full_like(mae_best, np.flatnonzero(SHIFTS == 0)[0])
    lowest, highest = at(values, mae_best, 0), at(values, benchmark_best, 1)
    paid = at(values, benchmark_best, 0)
    return {
        "mae_now": at(values, zero, 0),
        "accuracy_now": at(values, zero, 1),
        "best_shift_mae": SHIFTS[mae_best],
        "best_shift_benchmark": SHIFTS[benchmark_best],
        "shift_gap": SHIFTS[mae_best] - SHIFTS[benchmark_best],
        "mae_at_mae_best": lowest,
        "mae_at_benchmark_best": paid,
        "mae_lost_pct": 100 * (paid / lowest - 1),
        "accuracy_at_mae_best": at(values, mae_best, 1),
        "accuracy_at_benchmark_best": highest,
        "points_lost": highest - at(values, mae_best, 1),
    }


def summarise(totals: np.ndarray) -> pd.DataFrame:
    """Tabulate the trade-off with intervals from resampling service days."""
    draws = np.random.default_rng(SEED).integers(0, len(totals), (REPS, len(totals)))
    boot = trade_off(np.stack([curves(totals[draw].sum(axis=0)) for draw in draws]))
    table = pd.DataFrame(trade_off(curves(totals.sum(axis=0))))
    for name in ("best_shift_mae", "best_shift_benchmark", "shift_gap"):
        table[[f"{name}_low", f"{name}_high"]] = np.quantile(
            boot[name], [0.025, 0.975], axis=0
        ).T
    for name in ("mae_lost_pct", "points_lost"):
        table[[f"{name}_low", f"{name}_high"]] = np.quantile(
            boot[name], [0.025, 0.975], axis=0
        ).T
    table.insert(0, "n", [*totals[:, :, 0, 0].sum(axis=0), totals[:, :, 0, 0].sum()])
    return table.set_axis([*BUCKETS, "overall"]).rename_axis("bucket")


def describe(frame: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Describe the unshifted errors and what the benchmark's shift implies.

    If an arrival earlier than predicted costs ``r`` times as much as one later
    than predicted, the best estimate has a share ``1 / (1 + r)`` of arrivals
    before it. ``implied_ratio`` solves that for the benchmark's best shift.
    """
    rows = {}
    for bucket, group in frame.groupby("bucket"):
        error = group["error"]
        shift = table["best_shift_benchmark"].iloc[bucket]
        earlier = (error + shift > 0).mean()
        rows[BUCKETS[bucket]] = {
            "visits": group["visit"].nunique(),
            "bias": error.mean(),
            "median": error.median(),
            "sd": error.std(),
            "bus_before_window_pct": 100 * error.gt(EARLY_LIMIT[bucket]).mean(),
            "bus_after_window_pct": 100 * (-error).gt(LATE_LIMIT[bucket]).mean(),
            "bus_earlier_than_predicted_pct": 100 * error.gt(0).mean(),
            "earlier_at_benchmark_best_pct": 100 * earlier,
            "implied_ratio": (1 - earlier) / earlier,
        }
    return pd.DataFrame(rows).T.rename_axis("bucket")


def add_departed(samples: pd.DataFrame, visits: pd.DataFrame) -> None:
    """Mark samples taken after the bus left the first stop."""
    first = visits[visits["is_first_stop"]].set_index(JOURNEY)
    left = first["departure_time"].fillna(first["final_departure_time"])
    scored = visits[visits["score_exclusion_reason"].eq("included")]
    keys = pd.MultiIndex.from_frame(scored[JOURNEY])
    clock = (left.reindex(keys) - pd.Timestamp("2026-01-01")).dt.total_seconds()
    samples["departed"] = samples["time"] >= clock.to_numpy()[samples["visit"]]


def main() -> None:
    """Run the main comparison and its checks, and save every table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stops", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    visits = load_visits(args.cache, args.stops, args.out)
    fresh = visits[visits["score_exclusion_reason"].eq("included")]
    samples = sample_estimates(fresh, args.cache, SAMPLE_SECONDS, BUCKET_EDGES[-1])
    add_departed(samples, visits)
    samples.to_parquet(args.out / "samples.parquet")

    frame = errors(samples)
    totals = daily_curves(frame)
    main_table = summarise(totals)
    values = curves(totals.sum(axis=0))
    tables = {
        "main": main_table,
        "errors": describe(frame, main_table),
        "curves": pd.concat(
            {
                name: pd.DataFrame(values[row], index=SHIFTS, columns=MEASURES)
                for row, name in enumerate([*BUCKETS, "overall"])
            },
            names=["bucket", "shift"],
        ),
    }
    checks = {
        "main": (frame, False),
        "after departure only": (frame[frame["departed"]], False),
        "never shown in the past": (frame, True),
        "without Queensway": (frame[frame["stop_id"].ne(QUEENSWAY)], False),
        "no fallback": (errors(samples, fallback=False), False),
        "truth: ping midpoint": (errors(samples, "option_b"), False),
        "truth: final report": (errors(samples, "report"), False),
    }
    tables["checks"] = pd.concat(
        {name: summarise(daily_curves(*args)) for name, args in checks.items()},
        names=["check"],
    )
    # One shift per bucket instead of one for all four.
    each = main_table.iloc[:OVERALL]
    tables["shift_per_bucket"] = pd.DataFrame(
        {
            "mae": each[["mae_now", "mae_at_mae_best", "mae_at_benchmark_best"]]
            .mean()
            .to_numpy(),
            "accuracy": each[
                ["accuracy_now", "accuracy_at_mae_best", "accuracy_at_benchmark_best"]
            ]
            .mean()
            .to_numpy(),
        },
        index=["no shift", "tuned for MAE", "tuned for benchmark"],
    )
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv")
        if name != "curves":
            print(f"\n== {name}\n{table.round(2).to_string()}")
    overall = tables["curves"].loc["overall"]
    print("\n== overall curve\n", overall.loc[-150:90].round(2).to_string())


if __name__ == "__main__":
    main()
