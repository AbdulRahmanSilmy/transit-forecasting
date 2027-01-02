"""Issue #68: print scores of the departure forecasts saved by ``compare_rules.py``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = [
    "transit_bc",
    "on_time",
    "constant",
    "rule_from_schedule",
    "rule",
    "rule_known_arrival",
]
LEADS = [60, 30, 15, 5]


def interval(rows: pd.DataFrame, method: str, base: str, reps: int = 2000) -> str:
    """Paired MAE difference with a 95% interval from resampling service days."""
    gain = (rows[method] - rows["truth"]).abs() - (rows[base] - rows["truth"]).abs()
    days = gain.groupby(rows["service_date"]).agg(["sum", "size"]).to_numpy()
    draws = np.random.default_rng(42).integers(0, len(days), (reps, len(days)))
    totals = days[draws].sum(axis=1)
    lo, hi = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return f"{gain.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main() -> None:
    """Print MAE and bias by lead for all and late departures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    table = pd.read_parquet(parser.parse_args().cache / "forecasts.parquet")
    table = table[table["lead"].isin(LEADS)]
    subsets = {
        "all": table["truth"].notna(),
        "over 2 min late": table["truth"] > 120,
        "over 5 min late": table["truth"] > 300,
        "arrived with under 2 min left": table["layover_left_s"] < 120,
    }
    print(
        table.groupby("lead")["state"]
        .value_counts(normalize=True)
        .unstack()
        .round(2)
        .to_string()
    )
    for name, mask in subsets.items():
        for lead in LEADS:
            rows = table[mask & table["lead"].eq(lead)]
            error = rows[METHODS].sub(rows["truth"], axis=0)
            cells = "  ".join(
                f"{m} {error[m].abs().mean():.1f} ({error[m].mean():+.0f})"
                for m in METHODS
            )
            print(f"{name}, {lead} min, n={len(rows)}: {cells}")
            print(
                f"    rule vs constant {interval(rows, 'rule', 'constant')}; rule vs Transit BC {interval(rows, 'rule', 'transit_bc')}; constant vs Transit BC {interval(rows, 'constant', 'transit_bc')}"
            )
    folds = table.assign(
        d=(table["rule"] - table["truth"]).abs()
        - (table["constant"] - table["truth"]).abs()
    )
    print(
        "rule minus constant by week\n",
        folds.pivot_table(index="fold", columns="lead", values="d")
        .round(1)
        .to_string(),
    )
    for lead in LEADS:
        rows = table[table["lead"].eq(lead)]
        for method in ("rule", "transit_bc"):
            flagged, late = rows[method] > 180, rows["truth"] > 300
            print(
                f"{lead} min, {method} predicts over 3 min: {flagged.sum()} flagged, {(flagged & late).sum()} of {late.sum()} departures over 5 min late caught, {(flagged & (rows['truth'] <= 120)).sum()} left under 2 min late"
            )


if __name__ == "__main__":
    main()
