"""Issue #70: can the benchmark prefer a worse forecast if it leans early?

Uses Transit BC's own estimates from a few minutes ago as forecasts that are
known to be worse than its current one, on exactly the same samples. Each is
scored as published and with an early lean. The lean is one shift for all
buckets, chosen for the benchmark on half of the service days and scored on the
other half, so no day is scored with a lean it helped to choose.

Run ``shift_estimates.py`` first with the same ``--out``, on the same path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from arrival_truth import BUCKET_EDGES, REPS, SAMPLE_SECONDS, SEED, sample_estimates
from shift_estimates import SHIFTS, add_departed, curves, daily_curves, errors

LAGS_MINUTES = (0, 1, 2, 3, 5)
ZERO = int(np.flatnonzero(SHIFTS == 0)[0])


def lagged_totals(samples: pd.DataFrame) -> dict[int, np.ndarray]:
    """Score each lag on the samples for which every lag has an estimate."""
    by_visit = samples.groupby("visit")["predicted"]
    steps = {lag: lag * 60 // SAMPLE_SECONDS for lag in LAGS_MINUTES}
    lagged = {lag: by_visit.shift(step) for lag, step in steps.items()}
    known = pd.concat(lagged, axis=1).notna().all(axis=1)
    return {
        lag: daily_curves(errors(samples.assign(predicted=values.where(known))))
        for lag, values in lagged.items()
    }


def leaned(totals: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return day x bucket x score with the lean chosen on the other days."""
    half = np.arange(len(totals)) % 2
    result, leans = np.empty((*totals.shape[:2], 3)), []
    for part in (0, 1):
        fitted = curves(totals[half != part].sum(axis=0))[-1, :, 1].argmax()
        result[half == part] = totals[half == part][:, :, fitted]
        leans.append(int(SHIFTS[fitted]))
    return result, leans


def overall(totals: np.ndarray) -> np.ndarray:
    """Return MAE and accuracy averaged over buckets, from summed scores."""
    return (totals[..., 1:] / totals[..., :1] * [1, 100]).mean(axis=-2)


def main() -> None:
    """Score every lag with and without the lean, against the current estimate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    visits = pd.read_parquet(args.out / "visits.parquet")
    fresh = visits[visits["score_exclusion_reason"].eq("included")]
    horizon = BUCKET_EDGES[-1] + max(LAGS_MINUTES) * 60
    samples = sample_estimates(fresh, args.cache, SAMPLE_SECONDS, horizon)
    add_departed(samples, visits)
    totals = lagged_totals(samples)
    days = len(totals[0])
    draws = np.random.default_rng(SEED).integers(0, days, (REPS, days))

    scores, notes = {}, {}
    for lag, values in totals.items():
        scores[(lag, "as published")] = values[:, :, ZERO]
        scores[(lag, "leaned early")], notes[lag] = leaned(values)
    reference = scores[(0, "as published")]
    base = overall(reference[draws].sum(axis=1))
    rows = {}
    for key, values in scores.items():
        point = overall(values.sum(axis=0))
        change = overall(values[draws].sum(axis=1)) - base
        low, high = np.quantile(change, [0.025, 0.975], axis=0)
        against = point - overall(reference.sum(axis=0))
        rows[key] = {
            "n": values[..., 0].sum(),
            "mae": point[0],
            "accuracy": point[1],
            "mae_change": against[0],
            "mae_low": low[0],
            "mae_high": high[0],
            "accuracy_change": against[1],
            "accuracy_low": low[1],
            "accuracy_high": high[1],
            "leans": notes[key[0]] if key[1] == "leaned early" else "",
        }
    table = pd.DataFrame(rows).T.rename_axis(["minutes_old", "version"])
    table.to_csv(args.out / "stale.csv")
    print(table.to_string(float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
