# Early warning of cancelled trips

Could riders be warned that a trip is cancelled earlier than BC Transit's own
feed says so, for example from DriveBC road events? This page records a first
look, made while checking DriveBC incidents as a model input
([#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66)). It
isn't part of any study, and no work is planned.

**Short answer:** possibly, for a major closure. In the one case seen, DriveBC
reported the closure 15 min before BC Transit marked the first trip cancelled.
One event is too few to say how often this would help.

## What BC Transit provides

- **Trip updates (stored):** `trip_schedule_relationship = 3` marks a cancelled
  trip. Trips usually enter the feed 2 h before departure, so that is the
  earliest warning it can give.
- **Service alerts (not stored):** BC Transit also publishes an alerts feed.
  Ingesting it is ticket
  [#53](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/53). It
  may announce closures or cancellations sooner; nobody has checked.

## The bridge closure of 2026-09-22

DriveBC created its report of the W.R. Bennett Bridge closure at 05:29 and last
updated it at 08:53. Over that morning the feed marked 14 Route 97 trips toward
UBCO as cancelled, with departures from 05:44 to 09:04.

| | Result |
|---|---|
| First cancellation in the feed | 05:44, 15 min after DriveBC's report |
| DriveBC's lead over each trip's cancellation | 15 to 95 min |
| Notice the feed gave before departure | 15 to 120 min for 13 trips, none for the 05:44 trip |
| Trips already cancelled when they entered the feed | 6 of 14 |
| Later changed back to scheduled | 9 of 14, from 07:12 on |
| Trips with a bus reporting positions | 13 of 14 |

So "cancelled" rarely meant that no bus ran. Of the five trips that stayed
cancelled, two ran only before the bridge (stops 1–5), two only after it
(stops 6–14), and one had no bus. A rider would need to know which stops are
still served, not only that the trip is cancelled.

## The rest of the period

From 2026-09-11 to 11-10, 5 of the other 3,322 trips were ever marked cancelled,
on five different days.

- Only two were marked before departure, by 8 and 16 min. All five had a bus
  reporting positions.
- None fell on a day with a Highway 97 incident in DriveBC.
- The other seven Highway 97 incidents led to no cancellations on this route
  and direction.

DriveBC could therefore help with full closures, but not with the occasional
single cancellation.

## Limits

- One closure, one route and one direction. The snapshot has no trips away from
  UBCO.
- Trips that didn't run but were never marked cancelled are not counted.
- DriveBC's creation time is the earliest its report could have been seen. Its
  API returns only the latest version of an event, so what it first said is
  unknown.
- DriveBC construction events were not checked.

## If someone picks this up

1. Ingest service alerts (#53) and check whether they come before the
   cancellations in trip updates.
2. Save DriveBC events as they are published, to keep the first version and the
   time it appeared.
3. Define a cancellation by the stops a bus actually served, using vehicle
   positions, because the feed's status alone is misleading.
4. Collect more closures, on more routes and in both directions, before building
   anything.

## Method

Trip updates and vehicle positions come from the local snapshot
`2026-11-10_2_months_r2` (Route 97, direction 0). A trip is `trip_id` +
`trip_start_timestamp`. Its cancellation time is the first `feed_timestamp` with
status 3, converted to local time and compared with `trip_start_timestamp`. A
bus "reported positions" if any vehicle row matches the trip. The eight DriveBC
incidents are in
[drivebc_incidents.csv](../experiments/hwy97_realtime_delays/exploration/issue-66/drivebc_incidents.csv).
