# Research charter: adjusting Route 97 delay forecasts in real time

This file steers the real-time study. The owner edits **Question, Definitions, Success criterion, Locked test, Decisions and backlog priority**. Agents may add to the Backlog and Findings sections, but must not change anything else without asking.

**Status: draft for the owner's review ([#86](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/86)).** No forecast is scored until the owner approves it by merging this file. The owner settled the six main choices below on 2027-01-01. For P3 the owner asked for a limit that depends on time ahead; the 1.5 multiple is the agent's choice, to confirm by merging. Three smaller sets of rules are new too: the definitions marked "This charter", the [1% rule for keeping a model](#keeping-a-model-during-development) and the [rules against using the future](#rules-against-using-the-future). The rest records decisions already made.

| # | Choice | Decision | Why |
|---|---|---|---|
| P1 | [What Transit BC is compared as](#comparing-with-transit-bc-fairly) | Decide against its estimates moved earlier by the same learned rule as ours. Report the published ones too | Predicting earlier, with no new information, already cuts its ATSE by 14% |
| P2 | [How much better a model must be](#success-criterion) | At least 5% lower ATSE than Transit BC, and at least 2% lower than our own forecast restarted from the bus's position | The locked test should be able to detect the first. The second asks whether modelling live traffic is worth it |
| P3 | [What counts as a very large error](#measures) | An error over 1.5 times the ATSE tolerance, so the limit grows with time ahead: 4.2 min at 5 min ahead, 9.9 min at 30 | The same miss matters more close to arrival. 1.2% of Transit BC's estimates, holding 6% of its ATSE |
| P4 | [Locked test](#data-and-splits) | 2027-01-01 to 2027-02-07 | Collection has only just begun, so no result can have been seen. Same timetable as the development weeks, except on New Year's Day |
| P5 | [Development weeks](#data-and-splits) | The recurring study's six weeks plus three new ones, 2026-11-30 to 2026-12-19 | The first six have been studied closely already. The new three check that a result holds elsewhere |
| P6 | [Order of work](#backlog) | Simple methods first, as the literature review suggests | A complex model stays only if it beats the best simpler one |

## Question

For Route `97-KEL`, direction 0 (Highway 97), once a bus has left its first stop:

1. **Is our forecast better than Transit BC's?** At the same moment, does the recurring forecast, adjusted with live observations, predict arrivals at the stops ahead better than Transit BC's current estimate?
2. **Do earlier buses help?** Does what earlier Route 97 buses have just experienced improve the forecast beyond restarting it from the bus's own position?

The working idea is that the recurring forecast says what usually happens, and live observations move it towards what is happening today. How far it moves should depend on how old the observation is and how far ahead the bus is.

**In scope:** live data from the bus itself and from earlier Route 97 buses in the same direction.

**Out of scope:**

- forecasting how late a bus will leave its first stop, which gets its own study ([#84](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/84));
- DriveBC incidents as an input ([#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66)); they may label unusual days in error analysis;
- buses from other routes, and direction 1;
- changing the recurring model, which this study uses as it is.

## What the literature review says, and how this charter uses it

From [the review](../../docs/realtime-delay-literature-review.md) ([#63](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/63)), with what our own data added:

| Finding | Source | Used here as |
|---|---|---|
| Updating a historical estimate with live data is the field's main approach | Chen et al. 2004; Shalaby & Farhan 2004; Fei et al. 2011 | The study's overall design |
| Most of the gain close to arrival comes from knowing where the bus is | The Kalman filter bus papers. Ours ([#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69)): carrying the bus's own delay forward removes 53% of the error 5–10 min ahead and about 8% beyond 35 min | Baseline R1, which later models must beat |
| Recent buses' travel times can simply replace history | Transit app's production method (2021); Cats & Loutos 2016 | Method R2 |
| The weight on live data should fall with time ahead | Rice & van Zwet 2004 | Method R3 |
| A slowdown's information fades with the time between buses | Achar et al. 2020. Ours (#69): the correlation between two buses falls from 0.30 at 5–10 min apart to 0.09 at 50–60 min | The fading term in C1 |
| Incidents pull simple filters too far, so the model needs to tolerate outliers | Rodriguez-Deniz & Villani 2022; Fei et al. 2013 | Candidate C2 |
| A learned model with live features is a strong, cheap challenger | Studies using the preceding bus as a feature | Candidate C3 |
| Delay passes from stop to stop, and holding at stops breaks straight-line rules | Corman & Kecman 2018. Ours (#69): lateness carries on almost in full, early running mostly doesn't | Keep the chain and the recurring study's holding rule |
| Riders notice forecasts that jump around | Transit app (2021) | Jumpiness is reported on every run |
| Early buses cost riders more than late ones | ETA Accuracy Benchmark (2024) | [ATSE](../../docs/atse-metric.md), the deciding measure |
| Deep networks need far more data than one route's few months | The review's comparison of methods | Not in the backlog |

**One point changes because of ATSE.** The recurring study needed forecasts that are right on average. ATSE's best forecast is instead a time the bus beats only 25% of the time. Adding up each segment's early-leaning time doesn't give that, because it leans too far. So models either pass a range of outcomes along the chain and take the 25% point at each stop, or predict the middle and rely on the [lean](#comparing-with-transit-bc-fairly).

**Before building:** most sources were read only as abstracts. Read Rodriguez-Deniz & Villani (2022) in full before C2, and Achar et al. (2020) before C1.

## Definitions (frozen once approved)

| Item | Definition | Decided in |
|---|---|---|
| Prediction | The predicted arrival time of one bus at one stop ahead, in force at time $t$. Every forecast is read at each whole minute on the clock | [#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70) |
| When it counts | From the bus's actual departure from its first stop until it reaches the stop, and at most 60 min before that arrival | [#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69) |
| Before departure | The recurring forecast, reported separately. It never decides anything | #69 |
| True arrival | From vehicle positions, placed between two position reports by distance and speed (`position_arrival_times`). From 6 min ahead, a final report at most 5 min old fills in (`combine_arrival_times`). Under 6 min nothing fills in, so UBCO, the last stop, has no score there | [#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67) |
| Actual departure | From vehicle positions, or the final report if there is none. Used to choose which predictions count, never as an input | #70's scoring |
| What is known at $t$ | Rows whose `feed_timestamp` is at or before $t$. A position counts from when the feed published it, not when it was measured | This charter |
| Recurring forecast | The recurring study's best model (E018): `harmonic_residual_hour_centred` travel times with the `stop_hold` holding rule, refitted in each fold. Changing it is the owner's decision | This charter |
| Chain | $d_k = d_{k-1} + T_k + W_k - S_k$, as in the recurring study: delay at a stop is the delay at the previous stop, plus travel and holding time, minus the scheduled time | [Recurring charter](../hwy97_recurring_delays/RESEARCH.md) |
| No forecasts in the past | Our forecasts are never earlier than $t$. Transit BC's published estimates are left as they are | This charter |

**Left out of scoring, and counted in every run:** cancelled trips, skipped stops, untracked journeys, journeys whose schedule clock doesn't match, visits with no usable true arrival or departure, and minutes when Transit BC shows no estimate. The first stop isn't scored. Holidays are scored separately.

## Measures

**ATSE decides** (owner, 2027-01-01, #70). Each error is divided by a tolerance that grows with time ahead, a bus that comes earlier than predicted counts 3 times, and every prediction has equal weight. Lower is better. [Full definition](../../docs/atse-metric.md).

**The difference between two forecasts** is always taken on the same predictions. Its 95% interval comes from resampling whole service days, because predictions on the same day are related.

Every run also reports:

- ATSE for 0–15 min ahead;
- ATSE and mean absolute error in seconds, by time ahead: 0–3, 3–6, 6–10, 10–15, 15–20, 20–30, 30–40, 40–50 and 50–60 min;
- the ETA Accuracy Benchmark, up to 15 min;
- bias by stop;
- **where the error comes from (owner, 2027-01-01):** mean absolute error and bias of the first departure, of the holding time at each stop and of the travel time to each stop. These diagnose a model and never decide;
- **very large errors (P3):** the share of predictions whose error is over 1.5 times the [tolerance](../../docs/atse-metric.md), split into buses that came early and late ([limits below](#very-large-errors));
- jumpiness: the average absolute change between one minute's prediction and the next for the same stop visit;
- results for weekday peak, weekday off-peak, evening and weekend, and for each fold;
- results after a big slowdown, where earlier buses have just lost 4 min or more on the segments ahead, because averages hide these cases (#69).

Models that produce a range also report how often the bus arrives inside their 50% and 80% ranges.

### Very large errors

**Decided (P3).** How bad a miss is depends on how far away the bus still was, so the limit is 1.5 times ATSE's tolerance: $1.8\sqrt{h + 0.5}$ min, where $h$ is the minutes until the bus actually arrived. It is the same for early and late buses.

| Minutes until arrival | 1 | 5 | 10 | 20 | 30 | 45 | 60 |
|---|---|---|---|---|---|---|---|
| Very large if off by more than (min) | 2.2 | 4.2 | 5.8 | 8.1 | 9.9 | 12.1 | 14.0 |

A flat 10 min would flag almost nothing close to arrival and far too much an hour out. Share of Transit BC's published estimates flagged, 2026-09-11 to 11-10:

| Limit | All | Under 10 min ahead | From 50 min ahead | Share of its ATSE |
|---|---|---|---|---|
| Flat 10 min | 1.20% | 0.03% | 16.2% | 5.3% |
| **1.5 × tolerance** | **1.15%** | **0.35%** | **6.4%** | **5.9%** |
| 2 × tolerance | 0.29% | 0.12% | 1.5% | 2.5% |

Twice the tolerance leaves few cases to compare. Very large errors are reported; they don't decide anything.

### Comparing with Transit BC fairly

**Decided (P1).** ATSE rewards predicting slightly early, and Transit BC doesn't aim for that. A model of ours could beat its published estimates on that alone. On the recurring study's six development weeks, using only Transit BC's own estimates:

| Transit BC's estimates | ATSE | Change | Mean absolute error |
|---|---|---|---|
| As published | 0.663 | | 116 s |
| Moved earlier by one fixed amount (40 s) | 0.586 | −12% | 128 s |
| Moved earlier by an amount that depends on time ahead (16 s to about 2.5 min) | **0.570** | **−14%** | 138 s |
| The same, plus an adjustment for each stop | 0.566 | −15% | 140 s |

So every forecast, Transit BC's included, gets the same final step, called the **lean**: it is moved earlier by an amount that depends on how many minutes ahead it shows. The amounts are learned only from days before the ones scored, by the same rule for all.

- **Decides:** leaned forecast against leaned forecast. This asks who has the better information.
- **Also reported:** every forecast without the lean, including Transit BC as published, which is what riders see today.

The adjustment for each stop is left out because it adds under 1%.

## Forecasts compared on every run

| ID | Forecast at time $t$ | What it shows |
|---|---|---|
| **R0** | Transit BC's latest estimate | The forecast to beat |
| **P** | The recurring forecast with no live data, as made before the trip | What live data adds in total |
| **R1** | The recurring forecast restarted from the delay last observed for this bus | What the bus's own position adds. Until its departure shows in the feed, R1 equals P |
| **Current best** | The best model so far, if it isn't R1 | What a new model adds |

R2, R3 and C1 to C3 in the [backlog](#backlog) are tested against these. A more complex model is kept only if it beats the best simpler one.

## Success criterion

**Decided (P2).** Fixed before any model is scored. The owner may revise it until the locked test is opened, never after. On the locked test, with every forecast leaned the same way:

| Claim | Passes if the final model's ATSE is |
|---|---|
| **1. Better than Transit BC** | at least **5%** lower than R0, with the whole 95% interval below zero |
| **2. The live model adds something** | at least **2%** lower than R1, with the whole 95% interval below zero |

The study succeeds if both pass. If only the first does, the result is still useful: restarting the recurring forecast from the bus's position is enough, and the live traffic model isn't worth its complexity.

To answer the question about earlier buses, the final model is also scored with their data removed. That difference is reported with its interval, but has no pass mark of its own.

- **Why 5%:** it is the recurring study's margin, and about half of what Transit BC loses when its estimates are 2 min out of date (10%). The test should be able to detect it: in the recurring study, the interval around our difference from Transit BC was ±3.2% over 39 days, which suggests about ±3.3% over the test's 37 ordinary days. That used another measure and longer horizons, so it is only a guide.
- **Why 2%:** earlier buses removed a further 2–6 points of the recurring forecast's error from 10 min ahead, and little closer in (#69). A 5% margin would probably reject a real gain. The 2% is a judgement, not a calculation.

### Keeping a model during development

A new model replaces the current best only if its leaned ATSE is at least **1%** lower, its 95% interval is below zero, and it doesn't get worse on the three December weeks together. Closely related forecasts can be separated to about ±1% over the development days, so smaller gains can't be told from noise.

The same 1% is this study's limit for the `research-loop` skill's gain estimate: if even a best-in-hindsight version of an idea would gain less, ask the owner before building it.

## Data and splits

**Decided (P4, P5).** Service days run from 03:00 to 03:00, `America/Vancouver`. From late November on, every day used except New Year's Day has the same Route 97 timetable, stop by stop, as the same weekday in mid-November.

| Service days | Use |
|---|---|
| 2026-09-11 to 09-27 | Training only |
| 2026-09-28 to 11-08 | Development weeks 1–6, the same as the recurring study's |
| 2026-11-09 | Training only |
| 2026-11-10 to 11-25 | **Not loaded.** The recurring study's locked test is 11-11 to 11-24; the days either side keep it clear |
| 2026-11-26 to 11-29 | Training only |
| 2026-11-30 to 12-19 | Development weeks 7–9 (the last has six days) |
| 2026-12-20 to 12-31 | Not used: mostly holiday service, with 61 weekday trips instead of 70 |
| **2027-01-01 to 02-07** | **Locked test:** 37 ordinary days, plus New Year's Day, which is a holiday and scored separately |

- **Each development week** is forecast by models trained only on data that was final before the day preceding it. Weeks 1–6 and 7–9 are also reported separately.
- **The locked test works the same way:** the chosen model's design and settings are fixed, and it is refitted before 1 January and then before each Monday, on all the usable days up to then. For 1 to 3 January the latest training day is 19 December. No one looks at a result in between.
- **It is opened once,** by the owner, for the final model. Until then agents never load, score or plot any day from 2027-01-01 to 2027-02-07, even for another purpose. The same goes for the recurring study's locked test.
- **If the feed fails** and fewer than 32 of the 37 ordinary test days are usable, the owner decides what to do before anyone sees a score.

**Why not late November?** 2026-11-26 to 12-19 is already collected and could be the test, which would give an answer sooner. Starting on 1 January is better because no result can have been seen, it is two weeks longer, and the November and December days can then be used for development. The published timetable matches November's at every stop on every test day but New Year's Day, which has 32 trips instead of a Friday's 72. [UBC Okanagan](https://okanagan.calendar.ubc.ca/academic-year-202627/all-months) has classes from 5 January until after the test ends, so 2 to 4 January may be quieter than usual. The cost is that the test can't run before about 9 February. Winter weather may also make these weeks different from most development weeks.

## Rules against using the future

The harness checks these on every run and stops if one fails.

1. **Nothing published after $t$** reaches a forecast made at $t$.
2. **Changing the future changes nothing:** for a sample of times, altering every row published after $t$ leaves the forecasts at $t$ identical.
3. **Training data was final before the cutoff.** This covers the recurring model, the live model and the lean.
4. **The live model learns from honest errors.** It is trained on how far buses were from recurring forecasts that hadn't seen those days, by leaving out one week at a time within the training data. Errors on days the recurring model has already seen are too small.
5. **All forecasts are scored on identical predictions.** Anything a method can't predict is counted and reported, never dropped silently.
6. **Wrong-day check:** the model is rerun with live data from earlier buses taken from another day of the same type at the same clock time. It must not beat the same model given no earlier buses by the 1% margin. If it does, the gain isn't coming from today's traffic.

## Decisions

Already made by the owner:

- [x] Horizon: from departure to the last stop, up to about 60 min ahead (2026-12-27, #69).
- [x] True arrival: vehicle positions, with a fresh final report from 6 min ahead (2026-12-27, #67).
- [x] Deciding measure: ATSE, with other measures alongside (2027-01-01, #70).
- [x] DriveBC incidents are not a model input (2027-01-01, #66).
- [x] Departure delay goes to a separate study (2027-01-01, #68, #84).

Settled in the charter review (2027-01-01, #86):

- [x] P1: compare with Transit BC leaned, and report it as published.
- [x] P2: margins of 5% over Transit BC and 2% over R1.
- [x] P3: the limit for a very large error grows with time ahead.
- [ ] P3, the multiple: 1.5 times the tolerance. Chosen by the agent; merging confirms it.
- [x] P4: locked test 2027-01-01 to 2027-02-07.
- [x] P5: nine development weeks.
- [x] P6: the backlog order.

## Backlog

**Priority lives on the GitHub project [Hwy 97 real-time delays (live adjustment)](https://github.com/users/AbdulRahmanSilmy/projects/4)**, not in this table. Tickets are opened once the charter is approved. Hypotheses here are numbered `RT1`, `RT2` and so on, and log entries `RT-E001`, so they can't be confused with the recurring study's.

| ID | Hypothesis | Cheapest test | Status |
|---|---|---|---|
| RT0 ([#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88)) | Build the harness and score R0, P and R1 | Reproduce Transit BC's ATSE on weeks 1–6 (0.663 as published) before scoring anything of ours | waiting for the owner's review |
| RT1 ([#89](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/89)) | **R2:** the latest Route 97 travel times are better than the usual ones on the segments just ahead, and worse further on | Replace each segment's usual time with a recent-weighted average from earlier buses; compare with R1 by time ahead | proposed |
| RT2 ([#90](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/90)) | **R3:** a blend of recent and usual times, weighted by time ahead and the age of the observation, beats both | Fit the weights from training days | proposed |
| RT3 ([#91](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/91)) | **C1:** a model of each segment's current state, fading back to usual over time and linked to neighbouring segments, beats the blend | Kalman filter on how far travel times are from usual | proposed |
| RT4 ([#92](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/92)) | **C2:** letting the model tolerate outliers, or switch between normal and incident traffic, helps after big slowdowns | C1 with heavier tails; judge on the big-slowdown results as well as overall | proposed |
| RT5 ([#93](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/93)) | **C3:** a learned model with live features beats the structured ones | Gradient-boosted trees on the error left by R1 | proposed |
| RT6 ([#94](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/94)) | A bus that has been slow for its conditions so far stays slow on the next segments | Add the bus's own recent pace to the best model so far | proposed |
| RT7 ([#95](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/95)) | The holding rule is wrong at stop 12: the feed shows early buses waiting there, but vehicle positions show 65% left more than 30 s early (#69) | Learn that stop's rule from vehicle departures; compare errors at stops 13 and 14 | proposed |
| RT8 ([#97](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/97)) | Our travel time to the second stop is too slow, because the feed's first departure is about 27 s earlier than the real one (RT-E003) | Learn that segment from vehicle departures; compare travel error there and ATSE at the first stops | proposed |

The link to stop 6 deserves attention throughout. It is the longest segment and the only one where earlier buses clearly carry information for over an hour (#69).

## Evidence for the choices

The numbers behind P1 to P3 use Transit BC's published estimates only, from 2026-09-11 to 2026-11-10. No forecast of ours was scored and no locked day was loaded. Scripts are in [exploration/issue-86/](exploration/issue-86/); the main numbers were repeated with separate code.

| | Main | Separate code |
|---|---|---|
| ATSE as published, weeks 1–6 | 0.6631 | 0.6631 |
| ATSE leaned by time ahead | 0.5697 | 0.5699 |
| 95% interval of that change over 37 days, either side | 1.28% | 1.28% |
| Very large errors, over 1.5 × tolerance | 1.15%, holding 5.9% of ATSE | 1.15%, holding 5.9% of ATSE |
| Predictions more than 10 min off | 1.20%, holding 5.3% of ATSE | 1.20%, holding 5.3% of ATSE |

The timetable comparison for P4 and P5 uses the archived static timetables, not bus data.

## Findings

None yet. Add one bullet per concluded result, with the log entry behind it.
