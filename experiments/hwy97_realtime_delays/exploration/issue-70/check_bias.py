"""Issue #70: is the benchmark's early lean only correcting late predictions?

Removes the median error of each group from Transit BC's estimates, then looks
for the best shift again. If late-running predictions caused the lean, it would
disappear. The correction uses the data it is scored on, so the corrected MAE is
a best case. Run ``shift_estimates.py`` first with the same ``--out``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from shift_estimates import SHIFTS, best_shifts, curves, daily_curves, errors

GROUPS = {
    "nothing": [],
    "bucket": ["bucket"],
    "stop and bucket": ["stop_id", "bucket"],
    "stop, hour and bucket": ["stop_id", "hour", "bucket"],
}


def main() -> None:
    """Print the median error by stop and the best shifts after correction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = errors(pd.read_parquet(args.out / "samples.parquet"))
    frame["hour"] = (frame["time"] // 3600 - 7) % 24  # British Columbia is UTC-7
    medians = frame.groupby(["stop_id", "bucket"])["error"].median().unstack()
    print("median error, s (positive: predicted too late)")
    print(medians.round(0).to_string())
    zero = list(SHIFTS).index(0)
    rows = {}
    for name, keys in GROUPS.items():
        corrected = frame
        if keys:
            middle = frame.groupby(keys)["error"].transform("median")
            corrected = frame.assign(error=frame["error"] - middle)
        overall = curves(daily_curves(corrected).sum(axis=0))[-1]
        _, best = best_shifts(overall)
        rows[name] = {
            "mae": overall[zero, 0],
            "benchmark": overall[zero, 1],
            "best_benchmark": overall[best, 1],
            "best_shift": SHIFTS[best],
        }
    print(pd.DataFrame(rows).T.round(1).to_string())


if __name__ == "__main__":
    main()
