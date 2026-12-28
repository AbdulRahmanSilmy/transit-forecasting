"""Cache the inputs for issue #66. Run each part on its own; they are independent.

    PYTHONPATH=forecasting conda run -n transit_env python prepare.py \\
        --data DATA --cache CACHE --part events|links|positions

``links`` also writes ``service.parquet``. ``DATA`` is the repository's ``data/`` folder. Only the recurring study's
development snapshot (2026-09-11 to 11-10) is read; it ends before the locked
test, and events created from 2026-11-10 on are dropped.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_TZ = "America/Vancouver"
SNAPSHOT = "backtests/2026-11-10_2_months_r2"
LAST_DAY = "2026-11-09"
SHAPE_ID = 51737  # Westbank Exchange to UBCO, 165 of 171 direction-0 trips
EVENTS_URL = (
    "https://api.open511.gov.bc.ca/events?format=json&status=ALL"
    "&event_type=INCIDENT&bbox=-119.70,49.80,-119.30,49.98"
    "&created=%3E2026-09-10&limit=500"
)
EVENTS_CSV = Path(__file__).with_name("drivebc_incidents.csv")


def to_local(times: pd.Series) -> pd.Series:
    """Convert UTC times (naive or aware) to naive local wall time."""
    aware = times.dt.tz_localize("UTC") if times.dt.tz is None else times
    return aware.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)


def fetch_events() -> pd.DataFrame:
    """Download Highway 97 incidents and keep what the analysis needs."""
    with urllib.request.urlopen(EVENTS_URL, timeout=60) as response:
        events = json.load(response)["events"]
    rows = [
        {
            "id": event["id"].split("/")[-1],
            "created": event["created"],
            "last_update": event["updated"],
            "severity": event["severity"],
            "direction": event["roads"][0].get("direction"),
            "description": event["description"].split(" Last update")[0],
        }
        for event in events
        if event["roads"][0]["name"] == "Highway 97"
        and event["created"][:10] <= LAST_DAY
    ]
    return pd.DataFrame(rows).sort_values("created")


def prepare_links(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return usable direction-0 link traversals and every visit's final status.

    Both follow the recurring harness's preparation. The second frame keeps the
    cancelled, skipped and untracked visits that scoring drops.
    """
    from forecasting.delay_forecast_eval import prepare_origin_visits

    prepared = prepare_origin_visits(
        pd.read_pickle(data / SNAPSHOT / "trip_updates.pkl"),
        route_id="97-KEL",
        direction_id=0,
    )
    key = ["trip_instance_key", "stop_sequence"]
    last_day = pd.Timestamp(LAST_DAY)
    links = prepared.links.loc[
        prepared.links["train_exclusion_reason"].eq("included")
        & prepared.links["service_day"].le(last_day),
        [*key, "service_day", "traversal_seconds"],
    ].merge(prepared.visits[[*key, "final_arrival_time"]], on=key)
    links["finish"] = to_local(links.pop("final_arrival_time"))
    links["enter"] = links["finish"] - pd.to_timedelta(
        links["traversal_seconds"], unit="s"
    )
    status = [
        "service_day",
        "final_schedule_relationship",
        "final_trip_schedule_relationship",
        "untracked_journey",
    ]
    in_window = prepared.visits["service_day"].le(last_day)
    return links, prepared.visits.loc[in_window, [*key, *status]]


def prepare_positions(data: Path) -> pd.DataFrame:
    """Return route-97 vehicle positions with their distance along the route."""
    folder = data / SNAPSHOT
    pings = pd.read_pickle(folder / "vehicle_updates.pkl")
    pings = pings.loc[
        pings["trip_route_id"].eq("97-KEL"),
        [
            "trip_id",
            "trip_start_timestamp",
            "timestamp",
            "position_latitude",
            "position_longitude",
        ],
    ].dropna()
    shape = pd.read_csv(folder / "static_gtfs/shapes.txt")
    shape = shape[shape["shape_id"].eq(SHAPE_ID)].sort_values("shape_pt_sequence")
    metre = 111_320.0
    east = metre * np.cos(np.radians(49.88))
    line = np.c_[shape["shape_pt_lon"] * east, shape["shape_pt_lat"] * metre]
    start, step = line[:-1], np.diff(line, axis=0)
    length = np.hypot(*step.T)
    before = np.r_[0, length.cumsum()[:-1]]
    points = np.c_[
        pings["position_longitude"] * east, pings["position_latitude"] * metre
    ]
    along, away = np.empty(len(points)), np.empty(len(points))
    for lo in range(0, len(points), 20_000):
        gap = points[lo : lo + 20_000, None] - start[None]
        share = np.clip((gap * step).sum(2) / np.maximum(length**2, 1e-9), 0, 1)
        distance = np.sqrt(((gap - share[..., None] * step) ** 2).sum(2))
        best, row = distance.argmin(1), np.arange(len(gap))
        along[lo : lo + 20_000] = before[best] + share[row, best] * length[best]
        away[lo : lo + 20_000] = distance[row, best]
    return pd.DataFrame(
        {
            "key": pings["trip_id"].astype(str)
            + "|"
            + pings["trip_start_timestamp"].astype(str),
            "time": to_local(pings["timestamp"]),
            "metres": along,
            "off_route": away,
        }
    ).query("off_route < 60")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--part", choices=("events", "links", "positions"), required=True
    )
    args = parser.parse_args()
    if args.part == "events":
        fetch_events().to_csv(EVENTS_CSV, index=False)
    elif args.part == "links":
        traversals, visit_status = prepare_links(args.data)
        traversals.to_parquet(args.cache / "links.parquet")
        visit_status.to_parquet(args.cache / "service.parquet")
    else:
        prepare_positions(args.data).to_parquet(args.cache / "positions.parquet")
