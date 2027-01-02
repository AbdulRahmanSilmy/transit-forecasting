# How the delay models fit together

The forecast of a bus's delay is built from four models. Each one answers a
different question, and they are learned in separate studies so that each can be
scored on its own.

![Four models feed a chain that predicts the delay at each stop ahead](images/model_map.svg)

Blue boxes are models: a solid edge means built, a dashed edge means planned.
Rounded shapes are the values passed between them. The red one is the forecast.

## The chain

Delay builds up stop by stop. A bus's delay arriving at stop $k$ is its delay at
the previous stop, plus how much longer than scheduled it took to get there:

$$d_k = d_{k-1} + T_k + W_k - S_k$$

| Term | Meaning | Comes from |
|---|---|---|
| $d_0$ | How late the bus leaves its first stop | Departure model, or the observed delay once the bus has left |
| $T_k$ | Travel time from the previous stop | Recurring model, later adjusted by the real-time model |
| $W_k$ | Time spent waiting at the previous stop | Holding model |
| $S_k$ | Scheduled time for both | The timetable in BC Transit's feed |

The departure model and the travel-time models never feed each other directly.
They only meet in the chain, so one can be replaced without retraining the other.

## The four models

| Model | What it learns | State | Code |
|---|---|---|---|
| **Recurring travel time** | The usual travel time on each road segment, by time of day and day of week | Built | [traversal_models.py](../forecasting/forecasting/traversal_models.py) |
| **Holding time** | Which stops make early buses wait for the timetable, and how late buses recover there | Built | [dwell_models.py](../forecasting/forecasting/dwell_models.py) |
| **Real-time travel time** | How far today's traffic is from usual, from earlier Route 97 buses | Planned | None yet |
| **First-stop departure delay** | How late a bus will leave, before it has left | Planned | None yet. Two earlier attempts are described under the [recurring](#recurring-study-the-usual-pattern) and [departure](#departure-study-how-late-the-bus-starts) studies |

## What each study learns

Each study is set up by a charter, which fixes its question, its definitions and
how it is judged. The departure study doesn't have one yet. It is described here by
the decisions already made, and its charter may change them.

### Recurring study: the usual pattern

[Charter](../experiments/hwy97_recurring_delays/RESEARCH.md) ·
[log](../experiments/hwy97_recurring_delays/LOG.md) ·
[results](recurring-study-results.md) ·
[project](https://github.com/users/AbdulRahmanSilmy/projects/3)

**Question:** using only repeated patterns, can the chain beat BC Transit's
earliest estimate, made about 150 min before arrival?

**In the diagram:** it learns *recurring travel time* and *holding time*. The
starting delay is BC Transit's earliest estimate, which is almost always 0.

**How it learned travel time:**

| Approach | Outcome |
|---|---|
| Median by segment, weekday and hour | The baseline to beat |
| A smooth daily and weekly curve for each segment, fitted so that unusual trips count less | Kept |
| A correction for sharp hourly peaks, such as the afternoon rush | Kept: 1.7 s lower error (E017) |
| One curve shape shared or partly shared by all segments | Dropped: it flattened the peaks (E005, E006) |
| An offset for each segment's recent level | Dropped: worse delay error (E007) |
| A sharper daily curve | Dropped: no clear gain over the hourly correction (E019, E020) |
| Adding summer data | Dropped: summer traffic follows a different pattern (E021) |

**How it learned holding time:** it began with the typical wait at each stop. It
now predicts that the bus leaves at its arrival delay plus a usual change, but no
earlier than a learned limit at stops that hold. Four of the route's 12
intermediate stops do. This cut error by 9.8 s (E018).

**What it left out:** a departure model based on weekday and hour
([anchor_models.py](../forecasting/forecasting/anchor_models.py)) removed the
average bias but made the arrival error slightly worse, 136.3 s against 134.6 s
(E009). Departure delay was then left to later work.

**Judged by:** average delay error (MAE) against BC Transit, on a locked
two-week test that hasn't been run yet.

### Real-time study: what is different today

[Charter](../experiments/hwy97_realtime_delays/RESEARCH.md) ·
[log](../experiments/hwy97_realtime_delays/LOG.md) ·
[background and proposed models](realtime-delay-literature-review.md) ·
[project](https://github.com/users/AbdulRahmanSilmy/projects/4)

**Question:** once the bus has left, how much do live observations improve the
recurring forecast?

**In the diagram:** it will learn *real-time travel time*. It starts from the
recurring travel time and moves it towards what earlier Route 97 buses have just
experienced. The holding model stays in the chain, and the starting delay is the
bus's own observed delay.

**How it plans to learn it:** start with simple methods and keep a more complex
one only if it does better. The order is the recurring forecast restarted from
the bus's live delay, then recent buses' travel times, then a blend of recent and
usual, then a model that lets live information fade with time
([proposed steps](realtime-delay-literature-review.md#5-recommendation-for-the-study)).

**What the preparation showed**
([#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69)):

- **The bus's own delay matters most.** Carrying it forward removes about half of
  the error 5–10 min ahead, and about 8% beyond 35 min.
- **Earlier buses add a little more,** 2–6 percentage points from 10 min ahead.
  After a big slowdown they help for longer.

**Already decided:**

| Decision | Choice |
|---|---|
| How far ahead ([#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69)) | From departure to the last stop, up to about 60 min. Buses that haven't left get the recurring forecast, reported separately |
| True arrival time ([#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67)) | Measured from vehicle positions |
| Judged by ([#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70)) | [ATSE](atse-metric.md), which counts early buses more heavily than late ones |
| Road incidents from DriveBC ([#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66)) | Not used |

### Departure study: how late the bus starts

Charter not written yet ·
[#84](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/84)

**Question:** before a bus leaves its first stop, how late will it leave?

**In the diagram:** it will learn *first-stop departure delay*, which supplies
the starting delay until the bus leaves. The observed delay then replaces it.

**What a first look showed**
([#68](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/68)). It
tested a new rule based on the bus's previous trip, in its own scripts
([PR #80](https://github.com/AbdulRahmanSilmy/transit-forecasting/pull/80)). It
didn't use or compare against the recurring study's weekday-and-hour model.

- **A late previous trip predicts very late departures.** Of the departures over
  5 min late, 54% followed a bus that arrived with under 2 min of layover left.
- **Those departures are rare,** about 3% of the total, so a simple rule based on
  the previous trip barely moves the average: 53.0 s of error against 54.4 s for
  always predicting the typical delay, 15 min ahead.
- **The model will need other signals too.** Knowing the bus's arrival exactly
  would only bring the error down to 51.4 s.

## Which parts are used when

The holding model is used in every case.

| Forecast | Starting delay | Travel time |
|---|---|---|
| Recurring study, today | BC Transit's earliest estimate, almost always 0 | Recurring |
| Real-time study, bus has left | The bus's observed delay | Recurring, adjusted in real time |
| Real-time study, bus hasn't left | Same as the recurring study | Recurring |
| All combined, bus hasn't left | Departure model's prediction | Recurring, adjusted where live data still helps |
