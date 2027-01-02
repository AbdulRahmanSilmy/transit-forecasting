# ATSE: the deciding measure for the real-time study

**Asymmetric Tolerance-Scaled Error (ATSE)** is the average prediction error as
a share of the tolerance at that time ahead, with early buses counted 3 times.
Lower is better and 0 is perfect. A single prediction scores about 1 at the edge
of the [ETA Accuracy Benchmark](https://github.com/TransitApp/ETA-Accuracy-Benchmark)'s
window.

The owner chose it on 2027-01-01 to decide the Highway 97 real-time study
([#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70)). It
keeps the benchmark's two ideas, that early buses are worse for riders and that
larger errors are acceptable further ahead, without its four buckets or its
15-minute limit. The recurring study keeps MAE.

## Definition

For one prediction, let $e$ be the minutes the bus came after the predicted time
(negative if it came earlier), and $h$ the minutes from the prediction to the
actual arrival:

$$
\text{score} = \frac{1}{T(h)} \times
\begin{cases}
e & \text{if } e \ge 0 \\
3\,|e| & \text{if } e < 0
\end{cases}
\qquad T(h) = 1.2\sqrt{h + 0.5}
$$

ATSE is the plain average of the scores of all predictions. There are no buckets.

For a bus 10 min away the tolerance $T$ is 3.9 min. Arriving 2 min late scores
0.51, and 2 min early scores 1.54.

- **Actual arrival:** as decided in
  [#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67).
  It is measured from vehicle positions. From 6 min ahead, a final report at most
  5 min old fills in.
- **Predictions scored:** the one in force at evenly spaced clock times, from
  departure to 60 min ahead
  ([#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69)).
  The numbers here use one every 60 s.

## Where the constants come from

**Early counts 3 times.** The benchmark's late limits are 3, 2.5, 3.5 and 3 times
its early limits, 3 on average. Treating both edges of a window as equally bad
makes one early minute cost as much as three late ones. That step is an
assumption: the benchmark only says accurate or inaccurate, and nobody has
measured what riders prefer. With a ratio of 3, the best prediction is a time the
bus beats 25% of the time, so **predicting slightly early is intended**.

**The tolerance grows with the square root of time ahead.** Fitting
$a\sqrt{h + b}$ to the windows gives $a = 1.20$ and $b = 0.56$, rounded to 1.2 and
0.5. Counting relative gaps instead gives 1.14 and 0.89, which is at most 0.5 min
different at 60 min.

| Minutes ahead | 1.5 | 4.5 | 8 | 12.5 | 30 | 60 |
|---|---|---|---|---|---|---|
| Benchmark, late / early (min) | 1.5 / 0.5 | 2.5 / 1 | 3.5 / 1 | 4.5 / 1.5 | none | none |
| ATSE, late / early (min) | 1.7 / 0.6 | 2.7 / 0.9 | 3.5 / 1.2 | 4.3 / 1.4 | 6.6 / 2.2 | 9.3 / 3.1 |

A straight line fits the four windows equally well, so the benchmark can't settle
the shape past 15 min. The square root was chosen because Transit BC's real errors
grow that way. Its ATSE stays between 0.62 and 0.73 out to 55 min, so no time
ahead dominates the average. A straight line allows 16 min at 60 min ahead and
gives long predictions less and less say.

![ATSE's tolerance over the benchmark's windows and Transit BC's errors, and the average score by time ahead](../experiments/hwy97_realtime_delays/exploration/issue-70/figures/04_atse_tolerance.png)

## How it differs from the benchmark

These cases start from Transit BC's real errors and change one thing at a time.
The changes are simulated.

| What changes | Benchmark (higher is better) | ATSE (lower is better) |
|---|---|---|
| Every error halves | 78% → 94% | 0.66 → 0.33 |
| Errors inside the windows shrink to zero | 78% → 78% | 0.66 → 0.53 |
| Misses become 3 times as big | 78% → 78% | 0.66 → 1.02 |
| Errors past 15 min double | 78% → 78% | 0.66 → 1.02 |
| 2% of buses come 30 min later than predicted | 78% → 76% | 0.66 → 0.80 |

![The same five changes scored by both measures](../experiments/hwy97_realtime_delays/exploration/issue-70/figures/05_simulated_cases.png)

Invented cases at the edges of the windows:

| Case | Benchmark | ATSE |
|---|---|---|
| Always 90% of the way to the late limit | 100% | 0.90 |
| Exact 85% of the time, just past the early limit otherwise | 85% | 0.17 |
| One bus 45 s early, 3:05 ahead | accurate | 0.99 |
| The same bus, 2:55 ahead | inaccurate | 1.01 |

The benchmark is still easier to explain and can be compared with other agencies,
so it is reported next to ATSE.

## Transit BC's score

Route 97 direction 0, 2026-09-11 to 2026-11-10, after departure, 1.07 million
predictions: **ATSE 0.664**.

| Minutes ahead | Share of predictions | Share of ATSE | MAE | ATSE |
|---|---|---|---|---|
| 0–3 | 10.1% | 10.3% | 32 s | 0.68 |
| 3–6 | 9.4% | 9.8% | 54 s | 0.69 |
| 6–10 | 12.8% | 13.2% | 71 s | 0.68 |
| 10–15 | 13.9% | 13.4% | 92 s | 0.64 |
| 15–20 | 12.6% | 12.0% | 111 s | 0.63 |
| 20–30 | 21.2% | 20.1% | 137 s | 0.63 |
| 30–40 | 12.7% | 13.2% | 189 s | 0.69 |
| 40–50 | 5.8% | 6.2% | 249 s | 0.71 |
| 50–60 | 1.5% | 1.8% | 370 s | 0.77 |

Moving every Transit BC prediction 45 s earlier lowers its ATSE to 0.597. A model
of ours could beat the published 0.664 partly by predicting earlier, so report
both numbers when comparing with Transit BC.

## Does the definition of the true arrival matter?

Not for the conclusions. The best shifts are the same under the arrival times
chosen in #67, the feed's final report (the old definition) and the midpoint
between the two vehicle positions. MAE and the benchmark cover 0–15 min here, and
ATSE covers 0–60 min after departure.

| | New arrival times (#67) | Old final report | Midpoint between vehicle positions |
|---|---|---|---|
| Best shift for MAE | 0 s | 0 s | 0 s |
| Best shift for the benchmark | −45 s | −45 s | −45 s |
| MAE added by tuning for the benchmark | 23% | 25% | 20% |
| Benchmark points lost by tuning for MAE | 7.5 | 7.0 | 8.8 |
| Transit BC's ATSE, as published | 0.664 | 0.650 | 0.679 |
| Best shift for ATSE | −45 s | −45 s | −45 s |
| ATSE at its best shift | 0.597 | 0.594 | 0.598 |

It matters more close to arrival (see the 0–3 min limit below), so score every
forecast against the same arrival times.

## Known limits

- **Rare, very large errors move it a lot.** If 1% of buses come 30 min later than
  predicted, ATSE rises by 0.07. That cancels the gain from shrinking every error
  by 10%.
- **Scores at 0–3 min are approximate.** Depending on how the arrival is timed
  between two vehicle positions, Transit BC's ATSE there ranges from 0.59 to 0.74.
  For comparison, using predictions that are 1 min old raises it from 0.68 to
  0.90.
- **Few trips last 50 min or more unless they run late.** Predictions that far
  ahead are mostly for late buses, but they are only 1.5% of the total.
- **The last 3 min count less than in the benchmark:** 10% of the score, not 25%.
- **UBCO has no score under 6 min,** as decided in #67.

## Using it in the study

The study's [charter](../experiments/hwy97_realtime_delays/RESEARCH.md#measures)
names ATSE as the deciding measure, with every prediction weighted equally and no
error treated as free. Reported alongside it:

- the ETA Accuracy Benchmark, up to 15 min;
- MAE in seconds, by time ahead;
- ATSE for 0–15 min;
- bias by stop, because the overall figure hides it: Transit BC's median error
  runs from 68 s early to 54 s late depending on the stop and time ahead;
- the share of very large errors;
- how much predictions jump: the average absolute change between consecutive
  predictions for the same stop visit.

The charter also sets how much better ATSE must be for a model to win, what counts
as a very large error, and how Transit BC's estimates are shifted for a fair
comparison.

## Reproducing the numbers

The scripts are in
[experiments/hwy97_realtime_delays/exploration/issue-70/](../experiments/hwy97_realtime_delays/exploration/issue-70/).
Each one's docstring says how to run it.

| Script | What it does |
|---|---|
| `shift_estimates.py` | Finds the best shift under MAE and the benchmark. Run it first |
| `atse.py` | Defines ATSE, fits the tolerance and scores Transit BC |
| `simulate_metrics.py` | The simulated and invented cases |
| `stale_estimates.py`, `check_bias.py` | Checks on out-of-date and biased predictions |
| `check_truth.py` | ATSE under each definition of the true arrival |
| `recompute.py`, `recompute_atse.py` | Repeat the main numbers with separate code |

The metric isn't in the `forecasting` package yet. It belongs in the study's
harness, with unit tests, once the charter is approved.
