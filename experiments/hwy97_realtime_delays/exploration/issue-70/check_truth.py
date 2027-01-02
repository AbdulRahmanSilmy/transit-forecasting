"""Issue #70, step 3: does the definition of the true arrival change the result?

Scores Transit BC's estimates with ATSE under the arrival times chosen in #67,
the feed's final report (the old definition) and the midpoint of the two vehicle
positions. ``shift_estimates.py`` does the same for MAE and the benchmark. Run
that first with the same ``--out``, on the same path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from arrival_truth import sample_estimates
from atse import HORIZON, SHIFTS, STEP_SECONDS, atse
from shift_estimates import FALLBACK_FROM_SECONDS, add_departed

TRUTHS = {
    "new arrival times (#67)": ("option_c", "position"),
    "old final report": ("report", None),
    "midpoint between positions": ("option_b", "vehicle"),
}


def main() -> None:
    """Print Transit BC's ATSE and best shift under each definition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    visits = pd.read_parquet(args.out / "visits.parquet")
    fresh = visits[visits["score_exclusion_reason"].eq("included")]
    samples = sample_estimates(fresh, args.cache, STEP_SECONDS, HORIZON * 60)
    add_departed(samples, visits)
    samples = samples[samples["departed"] & samples["predicted"].notna()]
    rows = {}
    for name, (truth, measured) in TRUTHS.items():
        lead = samples[truth] - samples["time"]
        keep = lead.ge(0) & lead.lt(HORIZON * 60)
        if measured:  # a final report may fill in from 6 min ahead only
            keep &= samples[measured].notna() | lead.ge(FALLBACK_FROM_SECONDS)
        ahead = lead[keep] / 60
        late = (samples[truth] - samples["predicted"])[keep] / 60
        scores = [atse(late - shift / 60, ahead).mean() for shift in SHIFTS]
        rows[name] = {
            "points": len(late),
            "atse": atse(late, ahead).mean(),
            "best_shift_s": SHIFTS[int(np.argmin(scores))],
            "at_best_shift": min(scores),
        }
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()
