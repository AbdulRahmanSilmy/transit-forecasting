"""Recompute issue #66's deciding number without pandas or analyse.py's code.

Reads the raw E018 forecasts and the incident CSV with the standard library and
prints the share of absolute error on trips near an incident, and the part above
the same stop's average on other trips::

    python check_error_share.py PATH_TO/predictions.csv.gz
"""

import csv
import gzip
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

FORECAST = "anchor_free_pred_harmonic_residual_hour_centred"
HOUR = timedelta(hours=1)

with open(Path(__file__).with_name("drivebc_incidents.csv")) as handle:
    windows = [
        (
            datetime.fromisoformat(row["created"]) - HOUR,
            datetime.fromisoformat(row["last_update"]) + HOUR,
        )
        for row in csv.DictReader(handle)
    ]

trips = defaultdict(list)
with gzip.open(sys.argv[1], "rt") as handle:
    for row in csv.DictReader(handle):
        if row["service_day"][:10] in ("2026-09-30", "2026-10-12"):
            continue
        late = float(row["truth_delay_seconds"])
        arrived = datetime.fromisoformat(row["calendar_arrival"]) + timedelta(
            seconds=late
        )
        trips[row["trip_instance_key"]].append(
            (arrived, row["stop_sequence"], abs(late - float(row[FORECAST])))
        )

near, other = [], []
for visits in trips.values():
    first, last = min(visits)[0], max(visits)[0]
    hit = any(last >= begin and first <= end for begin, end in windows)
    (near if hit else other).extend(visits)

by_stop = defaultdict(list)
for _, stop, error in other:
    by_stop[stop].append(error)
typical = {stop: sum(errors) / len(errors) for stop, errors in by_stop.items()}
total = sum(error for _, _, error in near + other)
print(f"visits {len(near) + len(other)}, near an incident {len(near)}")
print(f"MAE {total / (len(near) + len(other)):.1f} s")
print(f"all error on those trips {100 * sum(e for *_, e in near) / total:.2f}%")
print(
    "above the stop's average "
    f"{100 * sum(e - typical[stop] for _, stop, e in near) / total:.2f}%"
)
