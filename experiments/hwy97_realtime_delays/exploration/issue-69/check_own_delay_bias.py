"""Check how far ahead a bus's own delay helps once steady bias is removed.

The recurring forecast (E018) and the same forecast plus the bus's current
delay error both run early on average. Removing that bias from only one of
them makes the comparison unfair, so this script removes it from both. A
forecast is taken each time a bus reaches a stop. Descriptive only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FORECAST = "pred_harmonic_residual_hour_centred"
BUCKETS = ((5, 10), (15, 20), (25, 30), (35, 40), (40, 45), (45, 60))
OUTAGE = "2026-11-01"


def error_removed(rows: pd.DataFrame) -> float:
    """Share of average error removed by carrying the delay error forward.

    Parameters
    ----------
    rows : pandas.DataFrame
        ``error_later`` and ``error_now``: actual minus recurring delay (s).

    Returns
    -------
    float
        Percentage of the mean absolute error, both sides centred on their mean.
    """
    carried = rows["error_later"] - rows["error_now"]
    recurring = rows["error_later"]
    return 100 * (
        1
        - (carried - carried.mean()).abs().mean()
        / (recurring - recurring.mean()).abs().mean()
    )


def main() -> None:
    """Print the share of error removed for each bucket of minutes ahead."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=500)
    args = parser.parse_args()

    skipped = [*json.loads(args.config.read_text())["holidays"], OUTAGE]
    visits = pd.read_csv(args.artifacts / "predictions.csv.gz")
    visits = visits[
        ~visits["service_day"].isin(skipped) & np.isfinite(visits[FORECAST])
    ]
    keys = ["trip_instance_key", "service_day"]
    visits = visits[keys + ["stop_sequence"]].assign(
        expected=pd.to_datetime(visits["calendar_arrival"], utc=True)
        + pd.to_timedelta(visits[FORECAST], unit="s"),
        error=visits["truth_delay_seconds"] - visits[FORECAST],
    )
    pairs = visits.merge(visits, on=keys, suffixes=("_now", "_later"))
    pairs = pairs[pairs["stop_sequence_later"] > pairs["stop_sequence_now"]]
    ahead = (pairs["expected_later"] - pairs["expected_now"]).dt.total_seconds() / 60

    rng = np.random.default_rng(1)
    for low, high in BUCKETS:
        rows = pairs[(ahead >= low) & (ahead < high)]
        by_day = [day for _, day in rows.groupby("service_day")]
        draws = [
            error_removed(
                pd.concat(
                    [by_day[i] for i in rng.integers(len(by_day), size=len(by_day))]
                )
            )
            for _ in range(args.reps)
        ]
        interval = np.percentile(draws, [2.5, 97.5])
        print(
            f"{low}-{high} min: n={len(rows)}, removed {error_removed(rows):.1f}% "
            f"[{interval[0]:.1f}, {interval[1]:.1f}]"
        )


if __name__ == "__main__":
    main()
