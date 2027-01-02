# GTFS-Realtime data reference

What the stored realtime data contains, how to read it, and the known quirks
to handle before trusting a number. For loading data, see
[backtest-data.md](backtest-data.md). For the system around it, see
[architecture.md](architecture.md).

## Source

BC Transit publishes GTFS-Realtime for Kelowna under operator ID 47 (URLs in
[data_ingestion/config.yaml](../data_ingestion/config.yaml)):

| Feed | Stored as (MySQL / R2) | Poll interval |
|---|---|---|
| Trip updates: predicted arrival and departure per stop | `TRANSIT_TRIP_TABLE` / `trip_updates` | 5 s |
| Vehicle positions | `TRANSIT_VEHICLE_TABLE` / `vehicle_updates` | 5 s |

The matching static GTFS (timetable, stops, shapes) is downloaded by
`forecasting.download_static_gtfs` and saved with each backtest snapshot. That
is the version live when the snapshot is built, not during its window. Every
published version since 2026-09-10 is also archived in R2 under `static_gtfs/`
(see the [data_ingestion README](../data_ingestion/README.md#static-gtfs-archive)). MySQL
and R2 hold the same columns. `load_archive_updates` returns the same dtypes
as a MySQL download.

## What a row is

The ingestion service writes a row only when something has changed, so the
tables are **change logs, not snapshots of every poll**.

- **Trip updates:** one row per `(trip_id, stop_id)` each time any of its
  arrival or departure delay, time or uncertainty changes. A stop whose
  prediction stays the same for an hour has one row for that hour.
- **Vehicle positions:** one row per vehicle each time its `timestamp`
  advances, about every 15 s while in service.

To rebuild what the feed said at time *t*, take each stop's latest row with
`feed_timestamp <= t`. `forecasting.get_trip_updates_for_trip` does this for
vehicle rows (see the `trip-vehicle-update-merging` skill).

The change-tracking state lives in memory, so **every restart of the
ingestion container writes the full current feed again**. This creates
duplicate rows at each restart ([#6](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/6)).
Deduplicate on all value columns if counts matter.

## Columns

Times are naive `TIMESTAMP` values. **Every time column is UTC except
`trip_start_timestamp`, which is local wall time.**

### Trip updates

| Column | Meaning |
|---|---|
| `id` | Auto-increment row ID, in insert order |
| `feed_timestamp` | Feed header time of the publication that carried this row (UTC). The archive is partitioned by this column's UTC day |
| `trip_id` | Static GTFS trip ID. It repeats every service day, so it does not identify a journey on its own |
| `trip_start_timestamp` | Trip start descriptor: the feed's `start_date` + `start_time`, **local** wall time, matching the static timetable. Stored as null for trips starting at or after midnight before data_ingestion 0.4.1; `get_backtest_dataset` fills those at load time (see [quirks](#known-quirks)) |
| `trip_route_id`, `trip_direction_id` | Route (for example `97-KEL`) and GTFS direction (0 or 1) |
| `trip_schedule_relationship` | Trip-level status: 0 scheduled, 1 added, 3 cancelled, 7 deleted, 8 new. The hwy97 harness drops 3 and 7 |
| `stop_sequence`, `stop_id` | Position of the stop in the trip, and the static stop ID |
| `schedule_relationship` | Stop-level status: 0 scheduled, 1 skipped, 2 no data. The hwy97 harness drops 1 and 2 |
| `arrival_delay`, `departure_delay` | Predicted (or, after the event, reported) delay in seconds; positive is late |
| `arrival_time`, `departure_time` | Predicted or reported event time (UTC). Scheduled time = event time − delay |
| `arrival_uncertainty`, `departure_uncertainty` | Almost always 0; not informative |

### Vehicle positions

| Column | Meaning |
|---|---|
| `id`, `feed_timestamp` | As above |
| `entity_id` | Feed entity ID |
| `vehicle_id`, `vehicle_label` | Bus identifiers (strings) |
| `trip_id`, `trip_start_timestamp`, `trip_route_id`, `trip_direction_id`, `trip_schedule_relationship` | The trip the bus is assigned to; same meaning as in trip updates |
| `timestamp` | Time the position was measured (UTC); usually 3 to 8 s before `feed_timestamp` |
| `position_latitude`, `position_longitude` | WGS84 position |
| `position_bearing` | Degrees clockwise from north |
| `position_speed` | Metres per second |
| `position_odometer` | Metres; a per-vehicle counter, not reset per trip |
| `current_stop_sequence`, `stop_id` | The stop the bus is at or heading to |
| `current_status` | 0 incoming at, 1 stopped at, 2 in transit to `current_stop_sequence` |
| `congestion_level` | Almost always 1 (running smoothly); not informative |
| `read_timestamp` | When the Pi inserted the row. Normally about 3 s after `feed_timestamp`, but it depends on the Pi's clock; use `feed_timestamp` for analysis |

## Identifying journeys and visits

- **Journey (dated trip):** `trip_id` + `trip_start_timestamp`. The study
  harness writes this as `trip_instance_key = "<trip_id>|<start descriptor>"`.
- **Stop visit:** a journey plus `stop_sequence`.
- **Final report:** a visit's last published row. It is used as truth (with the
  caveats below), but it is often the feed's last prediction, not a record made
  after the bus has passed.
- **Origin publication:** a journey's first published row, about 150 minutes
  before arrival. This is Transit BC's earliest estimate.
- **Trip updates ↔ vehicle positions:** match on `trip_id` +
  `trip_start_timestamp`. 99.3% of route-97 journeys have pings
  ([#12](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/12)).

## Time zones and clocks

- **Event times are physical.** The header clock agrees with real time to
  within seconds, and at a reported arrival time the bus's GPS position is at
  the stop (median 52 m).
- **British Columbia has kept UTC−7 all year since 2026-03-08.** There was no
  fall-back on 2026-11-01. A timezone database older than tzdata 2026a still
  switches to UTC−8, which makes every local time from Nov 1 onwards look one
  hour early. That bug looked like a feed defect for weeks
  ([#13](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/13)).
  Keep tzdata current in every environment that converts to
  `America/Vancouver`. A unit test in `forecasting` fails if it is stale.
- **Feed clock vs timetable clock.** `forecasting.feed_clock` measures each
  journey's whole-hour offset between its feed schedule (converted to local
  time) and its start descriptor. With a current timezone database the offset
  is 0 for almost every journey. Calendar features keyed to the timetable
  clock stay correct even if a conversion is wrong.
- **Service day:** studies use the local date with a 03:00 cutover, so a bus
  running at 00:30 belongs to the previous day's service.

## Known quirks

Check this list before trusting any result built on the raw tables.

| Quirk | Effect | How it is handled | Reference |
|---|---|---|---|
| **Stale final reports.** The feed sometimes stops updating a stop long before the bus reaches it, so the final report is an old prediction, often a 0 s schedule-only estimate | About 3% of route-97 direction-0 visits have a final report published more than 10 min before the arrival it reports. Scored as truth, they make Transit BC look perfect | The hwy97 harness excludes them as `stale_final_report`; at stops 2–14 none of the checked cases matched vehicle positions | [#12](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/12) |
| **On-time first-stop departures look stale.** The feed leaves an on-time first-stop departure at its 0 s origin estimate | Looks like the stale case above, but 91% are within 60 s of vehicle positions | The harness keeps them for first-link training (E010) | [#12](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/12) |
| **Most final reports are predictions.** On route 97 direction 0, 65% of fresh final reports were published before the arrival they give, nearly all within 2 min of it | Close to arrival, Transit BC's estimate is sometimes the final report itself (13% of the time at 0–3 min; 45% at UBCO), so scoring it against that report gives it zero error | Score forecasts made less than about 6 min ahead against vehicle positions; see [below](#how-good-is-the-final-report-as-truth) | [#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67) |
| **Queensway Exchange arrivals are recorded early.** The feed records arrival about 170 m before Bay B (stop `102853`); at other stops the bus is within about 30 m | Final arrivals there are about 20 s earlier than the bus stopping. Vehicle positions can be early too: in about a quarter of visits the first `STOPPED_AT` ping is still more than 50 m from the bay | Not corrected; report the stop separately in short-horizon scores | [#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67) |
| **No vehicle arrival at the last stop.** The trip's last ping is about 220 m short of UBCO (stop `140102`) and never `STOPPED_AT` | Arrivals at UBCO can't be measured from the trip's own pings: 3,078 of 39,916 scored visits (8%) from Sep 11 to Nov 10, 2026. With vehicle-based truth, UBCO has no score for forecasts made less than 6 min before arrival. Its final reports can't stand in there, because Transit BC's estimate is the final report itself in 45% of 0–3 min samples at UBCO | `vehicle_stop_times` returns `not_reached`. From 6 min ahead, a final report at most 5 min old is used instead (`combine_arrival_times`). The same bus's next trip can time it: at the other end of the route (stop `140004`) this found 99% of arrivals, 96% of them within 60 s of the final report ([#68](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/68)). Not tried at UBCO | [#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67) |
| **Transit BC's predictions are biased by stop.** Overall the median error is near zero in the last 8 min, but single stops run early or late | On route 97 direction 0, Sep 11 to Nov 10, 2026, the median prediction up to 15 min ahead ranges from 68 s too early (stop `140071`) to 54 s too late (UBCO, stop `140102`) | Not corrected; report bias by stop, because the overall figure hides it | [#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70) |
| **Vehicle stop sequences sometimes jump.** `current_stop_sequence` can skip stops, or move on and come back, while the bus is kilometres away | The first ping past a stop is then not an arrival (about 30 of 36,000 route-97 visits, but half of the differences over 60 s) | `vehicle_stop_times` marks these `sequence_jump` or `contradicted` and gives no time | [#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67) |
| **Untracked journeys.** Every final arrival and departure delay is exactly 0 s | Schedule-only data, not observations; 93 of 3,336 journeys from Sep 11 to Nov 10, 2026 | Excluded as `untracked_journey` | [#21](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/21) |
| **Feed outage on 2026-11-01.** About one capture every 30 min, all schedule-only predictions, which also applied the old fall-back | The whole day is unusable | Excluded as untracked | [#13](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/13) |
| **Schedules an hour off on 2026-11-02.** The day after the outage, some journeys' feed schedules were still a whole hour away from their timetable | Seven Route 97 direction-0 journeys. Transit BC's predictions for them were far off too: their average ATSE is 3.5, against 0.66 overall | The real-time harness leaves them out as `schedule_hours_off` | [#88](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/88) |
| **Stop 12 departures look on time when the bus left early.** For Route 97 direction-0 buses that reach stop 12 more than 30 s early, the feed's final departure delay is exactly 0 s | The feed shows a hold at stop 12 that mostly didn't happen: 65% of these buses (n = 184, 2026-09-28 to 11-08) were already heading for stop 13 more than 30 s before the scheduled departure, against 5–25% at stops 3, 6 and 10, where buses do wait. The traversal from stop 12 then looks too short by the same amount; the arrival at stop 13 is unaffected | Not handled. Based on the first position heading for the next stop, a rough departure time; check it again before relying on stop-12 departures | [#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69) |
| **Missing start descriptor after midnight.** Until data_ingestion 0.4.1 (deployed 2026-11-27), trips whose GTFS `start_time` is `24:00:00` or later failed to parse, so `trip_start_timestamp` is stored as null in MySQL and in R2 | 3.2% of route-97 trip-update rows and 5.2% of vehicle rows (trips scheduled 00:00–03:00 local) had no dated journey | Ingestion now parses `start_date` + `start_time` as a duration. `get_backtest_dataset` fills older rows (`recover_trip_starts=True`, column `trip_start_recovered`): the descriptor is the local first-stop scheduled departure in the journey's earliest publication, and vehicle rows copy the nearest journey of the same trip. On blanked known descriptors this matches 99.8% of rows exactly; misses are journeys first seen mid-route (left null) and the 2026-11-01 outage, whose feed schedule is an hour off. Vehicle rows of trips with no trip updates stay null | [#36](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/36) |
| **Bridge closure on 2026-09-22.** The W.R. Bennett Bridge was closed southbound from about 05:30 to 08:53 | Route 97 direction 0 lost most of its morning service: 1 of 16 trips due out 05:40–09:20 served every stop, against 13–14 on nearby weekdays. The rest are cancelled, partly skipped or untracked | Those visits are already excluded from scoring, so forecast errors do not show the disruption | [#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66) |
| **Cancelled trips often still run.** `trip_schedule_relationship = 3` can mean that only some stops are served, and it can change back to 0 | Of 19 Route 97 direction-0 trips ever marked cancelled from Sep 11 to Nov 10, 2026, 18 had a bus reporting positions and 12 later went back to scheduled | The hwy97 harness looks only at the last status. Use vehicle positions to tell whether a bus ran | [#83](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/83) |
| **Static `calendar_dates.txt` only looks forward.** The static feed has no `calendar.txt`; each daily export lists service dates from its export date to `feed_end_date` and drops past dates | The current feed cannot say which trips were planned on a past date; only a copy taken on or before that date can | Every version is archived nightly from 2026-12-06 (earlier copies backfilled from 2026-09-10) | [#52](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/52) |
| **Static timetable changed in autumn 2026.** `stop_times.txt` differs between `202609090` and `202610220`; from 2026-10-22 to 2026-12-06 only `calendar_dates.txt` and `feed_info.txt` changed | Snapshots saved before the static GTFS archive pair June–Sept 2026 realtime data with the later timetable. The hwy97 harness is unaffected because it takes the schedule from the realtime feed | New snapshots save the archived version live at the window start (`static_gtfs="auto"`); load past versions with `get_static_gtfs_as_of`. The archive starts on 2026-09-10, so earlier windows have no archived version. See [backtest-data.md](backtest-data.md#static-gtfs-for-an-r2-snapshot) | [#52](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/52) |
| **Holiday service from 2026-12-21 to 2027-01-01.** Route 97 direction 0 runs 61 trips on most weekdays instead of 70 (72 on Fridays), and 32 on Dec 25, Dec 26 and Jan 1. Sunday Dec 27 is normal | Mixing these days with ordinary ones mixes two levels of service. On either side, from Nov 26 to Dec 20 and from Jan 2 to Feb 7, the published timetable matches the same weekday in mid-November at every stop | The real-time study leaves out Dec 20 to 31, and scores Jan 1 separately as a holiday | [#86](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/86) |
| **A weekday timetable is missing from the static archive.** On weekdays from 2026-09-15 to 2026-10-21, no Route 97 trip ID in the feed exists in the archived version live on that date (`202609090`). From 2026-10-05 the IDs match `202610220` | Joining realtime trips to `trips.txt` by `trip_id` (for `block_id`, for example) finds nothing on those days | Join on direction and scheduled start time. Block order is the same in both versions for every start time they share; one direction-0 departure moved from 16:25 to 16:40 | [#68](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/68) |
| **Vehicles step back a stop near direction-1 stop 12.** On 25% of Route 97 direction-1 trips, `current_stop_sequence` moves past stop 12 and then returns to it | `vehicle_stop_times` marks the departure `contradicted` and gives no time, so code that keeps only `ok` rows thinks the bus is still short of a stop it has left | For live progress, also use `departure_after` of `contradicted` and `gap_too_long` rows | [#68](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/68) |
| **Vehicle departures from the first stop are later than the feed's.** On route 97 direction 0, `vehicle_stop_times` gives a median 28 s after a final report at most 5 min old (n = 1,724) | A forecast of 0 s, such as Transit BC's, looks up to 20 s worse against vehicle departures | Not corrected; say which definition a first-stop score uses | [#68](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/68) |
| **Static zips differ byte for byte for identical tables.** The publisher builds a new zip each export | Hashing the zip stores duplicates | The R2 archive identifies versions by a hash of the tables | [#52](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/52) |
| **Duplicate rows after ingestion restarts** | Repeated rows at each deploy or reboot | Not handled at ingestion | [#6](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/6) |
| **Archive coverage gaps.** Trip updates start on 2026-01-11, but January to May 2026 is empty (a few days have rows). **Route-tagged data starts on 2026-06-11**: from June 5–10 there are rows with no `trip_route_id`. Later gaps: June 25–27 (partial or empty) and August 3 and 11 (partial) | Long training histories are shorter than the calendar suggests | Check `list_archive_days` and daily route-tagged counts before choosing a window | LOG E003 and E021 in [experiments/hwy97_recurring_delays/LOG.md](../experiments/hwy97_recurring_delays/LOG.md) |
| **Timetable change on 2026-09-08** (the Tuesday after Labour Day). Route 97 direction 0 goes from 55 to 70 weekday trips, and scheduled run time moves between links (±60 s on links 7, 11 and 14). Summer service before it also runs slower at midday and on links 3, 6 and 7, and has no school peaks in August | Training across the change mixes two regimes. In E021, equal-weight summer history hurt a smooth harmonic model and helped a calendar median, and shifted learned dwell offsets | Treat history before 2026-09-08 as another timetable (weight it or leave it out) | LOG E021, [#16](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/16) |
| **Stale tzdata** | Local times one hour early from 2026-11-01 | Update tzdata; guard test | [#13](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/13) |

## How good is the final report as truth?

Compared with arrival and departure times measured from vehicle positions over
the hwy97 development window ([#12](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/12)):

| Final reports that are fresh (published near the event) | Within 30 s | Within 60 s |
|---|---|---|
| Arrivals (n = 36,252) | 97% | 99.9% |
| Departures (n = 38,136) | 88% | 98% |

Fresh final reports are a good proxy for what happened. Stale ones are not.

[#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67) checked
whether that is close enough for forecasts made minutes before arrival. It is
from about 6 min ahead, but not in the last 3 min:

- **Report age hardly matters up to 5 min:** 95–99% of arrivals are within 30 s
  in every group. All 20 reports over 5 min old that vehicles could check (from
  8 journeys) were wrong by more than 60 s.
- **Scoring Transit BC's own estimates against vehicle arrivals** raises their
  MAE by 10–15% at 0–3 min and 3–4% at 3–6 min, and changes it by less than 2%
  further ahead.

`forecasting.vehicle_stop_times` measures arrivals and departures from the two
pings around each event. Their midpoint is about 4 s early for arrivals, because
the bus is usually still about 100 m away at the first ping.
`position_arrival_times` corrects for that with distance and speed. These times
are not fully independent of the final report: when a report is published after
the arrival, its time often equals a ping's `timestamp`.

## Glossary

| Term | Meaning |
|---|---|
| Publication | One feed header (`feed_timestamp`) and the rows it carried |
| Segment, link | The directed path between two consecutive stops of a trip |
| Traversal `T_k` | Time from departing the upstream stop to arriving at the downstream stop; excludes dwell |
| Dwell `W_k` | Time spent at a stop, from arrival to departure |
| Scheduled allowance `S_k` | Scheduled time for the segment, from the timetable |
| Delay dynamics identity | $d_k = d_{k-1} + T_k + W_k - S_k$: delay changes by how much a segment and its dwell run over or under schedule |
| Lead | Time from the forecast's origin publication to the event |
| Timepoint | A stop where buses running early wait for their scheduled time; on route 97 direction 0, stops 6 and 10 show this |
