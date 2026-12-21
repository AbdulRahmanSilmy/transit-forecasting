"""Compute pair moments once and cache them (about a minute)."""

import argparse
from pathlib import Path

from horizon_data import load
from pair_correlation import add_values, curve, default_weights, pair_moments

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--artifacts", required=True, help="E018 artifacts folder")
parser.add_argument("--cache", required=True, help="scratch folder")
args = parser.parse_args()
cache = Path(args.cache)
cache.mkdir(parents=True, exist_ok=True)
visits, links = load(args.artifacts)
links = add_values(links)
visits.to_parquet(cache / "visits.parquet")
links.to_parquet(cache / "links.parquet")
weights = default_weights(links)
for value in ("raw", "rank", "demeaned", "rank_demeaned", "shuffled"):
    for cross in (False, True):
        if value == "shuffled" and cross:
            continue
        name = f"{value}_{'cross' if cross else 'same'}"
        moments = pair_moments(links, value, cross_day=cross)
        moments.to_parquet(cache / f"pairs_{name}.parquet")
        print(name)
        print(curve(moments, weights)[0].round(3).to_string())
