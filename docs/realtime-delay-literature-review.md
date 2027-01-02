# Literature review: real-time adjustment of recurring traversal forecasts

Background reading for the `hwy97_realtime_delays` study, whose
[charter](../experiments/hwy97_realtime_delays/RESEARCH.md) builds on it. The recurring study ([RESEARCH.md](../experiments/hwy97_recurring_delays/RESEARCH.md))
predicts arrival delay from calendar patterns alone, chained through

$$d_k = d_{k-1} + T_k + W_k - S_k .$$

It leaves three things to a real-time method: anomalous traversal increases
(incidents, unusual congestion), the first-stop departure delay $d_0$, and
prediction at short horizons. This review asks which published approaches
best combine a **recurring (historical) estimate** with **live observations**,
and whether a Bayesian prior-to-posterior update is the right frame.

**Scope: Route 97 buses only.** Live observations come from the target bus and
from earlier Route 97 buses in the same direction, in line with the project's
[one-route-first scope](../README.md#scope-one-route-first-general-design).
Using buses from other routes that share a road segment is future work
([section 6](#6-future-work-probes-from-other-routes)).

Written 2026-12-07. Most sources were checked at abstract level; the
"Read before relying on it" column in the reference list says where the full
text should be read before borrowing a detail.

## 1. The short answer

- **The Bayesian idea is the field's mainstream, not a niche.** "Historical
  estimate updated by live observations" is what Kalman filters, Bayesian
  dynamic linear models and Bayesian networks all do. Bus examples go back to
  Chen et al. (2004: a neural network's historical estimate corrected by a
  Kalman filter) and Shalaby & Farhan (2004: separate Kalman filters for running
  and dwell time). An open-source production system, TheTransitClock, takes
  GTFS-RT vehicle positions in and publishes GTFS-RT trip updates out with a
  Kalman filter (Crudden & Berrebi 2023).
- **The part that decides success is not the update rule, it is the model of
  what is being updated and how fast its information decays.** A bus 90 min
  from a segment learns little from a traversal observed now. The literature
  handles this either with a state that reverts to the historical mean over time
  (state-space and DLM models) or with weights on "current" vs "historical"
  that depend on the lead time (Rice & van Zwet 2004).
- **Three refinements of your proposal are well supported:**
  1. Update a latent **per-segment congestion state** (the residual from the
     recurring forecast), observed through the recent traversals of *earlier
     Route 97 buses*, not the target bus's own traversal.
  2. Use a **robust or regime-switching likelihood** (Student-t, or a normal vs
     incident switch). Gaussian updates are pulled hard by single outliers, and
     incidents are exactly what this study is for.
  3. Respect the **skew** of traversal times, in a way that keeps the chained
     sum mean-unbiased (the lesson of H8 in the recurring study).
- **Strong competitors to benchmark against, cheapest first:** a "current
  status" estimate (latest probe traversal), a lead-time-dependent linear blend
  of current and historical (Rice & van Zwet), and a gradient-boosted residual
  model with real-time features. Several studies find simple methods hard to
  beat (Sinn et al. 2012; Rice & van Zwet 2004; BusTr 2020's emphasis on
  feature choice over architecture). Transit app's production model is a
  historical model with a recency-weighted override per stop-to-stop link
  (section 3.7).
- **Score the way the industry does, too.** The ETA Accuracy Benchmark
  (Transit, Swiftly and others, 2024) counts a prediction as accurate if the
  bus arrives inside an asymmetric window that narrows as the bus approaches.
  It can score Transit BC's feed directly. Its early-is-worse asymmetry led to
  the study's own deciding measure, [ATSE](atse-metric.md).

My recommendation is in [section 5](#5-recommendation-for-the-study).

## 2. What signals we actually have

The approach should be chosen for the data, so this is the starting point.

| Signal | Where | Notes |
|---|---|---|
| The target bus's own progress | Vehicle positions (~15 s), trip updates | Gives the observed delay at the last stop passed. This turns $d_0$ into an observation once the bus departs, and makes $d_{\text{now}}$ the anchor for the remaining chain |
| Preceding buses on Route 97, same direction | Same feeds | The only probes of current segment conditions in scope. **About 4 direction-0 trips per hour on weekdays (7:00–18:00), 2–3 on weekday evenings and 2 at weekends.** Weekday service combines two `service_id` calendars, so count both |
| Transit BC's own updated estimate | Trip updates | Both a comparator and a candidate feature. A model may use it as input as long as only publications at or before the forecast time are used |
| Incidents, closures | DriveBC Open511 API (`api.open511.gov.bc.ca/events`, no key), plus an annual historical archive back to 2006 | Not ingested today. The only external signal of non-recurring events on Hwy 97 |
| Road traffic speeds | Commercial feeds only (Google, HERE, TomTom) | BusTr (Barnes et al. 2020) shows how much car traffic can say about buses, but this data isn't available to us |

**Implication:** observed Route 97 buses (2026-09-11 to 11-10) pass a stop about
15 min apart on weekdays from 7:00 to 18:00, 21 min apart at other weekday hours
and 30 min apart on weekend days. At a random moment the latest traversal of a
segment is therefore about 9, 11 and 16 min old on average. A bus that has just
left the first stop is up to about an hour from the last one (planned run time:
median 47 min, maximum 60). So the **decay of information with age and lead
time** is the core modelling question, more than the choice of filter.

## 3. Families of approaches

### 3.1 Historical + current blending (varying-coefficient regression)

**Rice & van Zwet (2004)** predict future travel time as a linear function of
the "current status" travel time, with coefficients that vary with departure
time and horizon:

$$\hat T(t, \Delta) = \alpha(t, \Delta) + \beta(t, \Delta)\, T^{*}(t).$$

As the lead $\Delta$ grows, $\beta$ shrinks and $\alpha$ tends to the historical
mean. It's an empirical-Bayes posterior mean in disguise (weight on the
observation = signal variance over total variance), but the weights are fitted
directly, not derived from a model. The authors reported it competing well with
harder approaches on Los Angeles freeways.

**Cats & Loutos (2016)** showed for Stockholm trunk buses that adding
downstream travel conditions to a timetable-based prediction scheme cut MAE by
25%.

- *Fit for us:* excellent as a first real-time baseline. It slots straight into
  the chain (replace $\hat T_k$ by the blend), needs no distributional
  assumptions, and its fitted $\beta(\text{lead})$ curve is itself a finding:
  it shows how long real-time information stays useful.
- *Limits:* point forecasts only; one coefficient set per (segment, hour, lead)
  cell can be thin, so cells need pooling or smoothing.

### 3.2 Kalman filters and state-space models (your proposal, classical form)

- **Shalaby & Farhan (2004):** two Kalman filters, one for running time and one
  for dwell time, run alternately along the route (Toronto, AVL + APC data).
  They report higher accuracy than conventional models and adaptation to changing
  conditions.
- **Chen, Liu, Xia & Chien (2004):** an ANN provides the baseline (historical)
  travel time and a Kalman filter adjusts it with the bus's latest location as it
  travels. This is the closest classic analogue of "recurring prior + real-time
  likelihood".
- **Achar, Bharathi, Kumar & Vanajakshi (2020), spatial Kalman filter:** learns
  spatial correlation between consecutive segments **and temporal correlation
  between successive trips as a function of their time gap**, then writes it as
  a linear state-space model. The time-gap-dependent correlation is exactly the
  "information decay" this study needs.
- **Dhivyabharathi et al. (2019):** traversal times are approximately lognormal,
  so they model and predict in log space with lognormal-optimal predictors.
- **Crudden & Berrebi (2023), TheTransitClock:** a network-wide Kalman filter
  deployment on Metro Transit (Minneapolis–St. Paul), over 900 buses on 167
  routes, reported as more accurate and stable than the schedule-based method.
  Same input and output formats as our data, so it's a credible industrial
  baseline. (A search snippet suggests part of the implementation is
  regression-based; read the full text before quoting its design.)

**Bayesian dynamic linear models (DLM)**, the explicitly Bayesian form of the
same idea:

- **Fei, Lu & Liu (2011):** travel time = historical median + time-varying
  random fluctuation + evolution error, with **adaptive evolution noise** so
  the filter speeds up when incidents or weather break the pattern (I-66 loop
  data). A 2013 follow-up adds **Markov switching** between regimes.
- **Kwak & Geroliminis (2021):** a DLM trained analytically on historical data,
  which gives an MMSE-optimal linear predictor. Gains are largest at short
  horizons, compared with instantaneous travel time, kNN, SVR and ANN.

*Fit for us:* the natural home for your idea. Concretely: let
$x_{k}(t) = \log T_k(t) - \log \hat T^{\text{rec}}_k(t)$ be segment $k$'s
residual from the recurring forecast. It evolves as a mean-reverting AR(1) in
time, so for a gap $\Delta t$,

$$x_k(t+\Delta t) = \rho_k(\Delta t)\, x_k(t) + w, \qquad \rho_k(\Delta t) = e^{-\Delta t/\tau_k},$$

and each probe traversal is a noisy observation of $x_k$. The forecast for
a segment the bus reaches in 45 min automatically shrinks back towards the
recurring prior. Spatial correlation between adjacent segments (Achar et al.)
lets a slow traversal on link 6 raise the estimate for link 7 before any bus
has crossed it.

*Limits:* Gaussian errors in log space are fragile under heavy tails, and
the log-space mean must be retransformed, or the chained sum is biased low
(recurring study E006, E007, H8).

### 3.3 Fully Bayesian probabilistic and regime models

- **Rodriguez-Deniz & Villani (2022):** short-term effects from route and
  preceding-trip spatiotemporal features, long-run effects from date/time
  variables and Gaussian processes, with **Student-t errors**. On Stockholm
  high-frequency buses, Student-t models beat Gaussian ones on log predictive
  score and give quantities like P(delay > threshold). This is the closest
  published match to "recurring prior + real-time likelihood" with a robust
  likelihood.
- **Chen et al. (2023, *Transportation Science*), Bayesian Gaussian mixture:**
  a joint distribution of link travel times along a route. Conditioning on the
  links already traversed gives the posterior for the remaining links, a direct
  form of "update the rest of the trip from what has been observed".
- **Chen et al. (2025, *Transportation Research Part B*), Bayesian Markov
  regime-switching VAR:** forecasts bus travel time (with occupancy)
  conditional on partially observed outcomes, estimated by MCMC. It improves on
  the Gaussian mixture in both means and uncertainty.
- **Woodard et al. (2017), TRIP (Microsoft):** latent congestion states per
  segment form a Markov chain along the route, giving multimodal travel-time
  distributions that can be updated en route. Point accuracy matched Bing Maps,
  and intervals were better.
- **Sun et al. (2025 preprint), hybrid Markov model:** uses GTFS data
  (Gainesville, FL) to predict real-time bus travel time with uncertainty
  bounds from transitions between predicted link travel times. The setting is
  close to ours.

*Fit for us:* regime models suit Hwy 97 well, because a segment is either
"normal" or "blocked" and a two-state mixture captures that better than a
widened Gaussian. MCMC is fine offline; for real-time use, a switching Kalman
filter or particle filter is the cheap approximation.

### 3.4 Delay propagation as a Bayesian network (rail analogue)

**Corman & Kecman (2018)** model train-delay propagation as a Bayesian network
of event delays. As monitoring data arrives, the distributions of all
downstream events are updated in real time, and uncertainty shrinks as the
horizon shortens. Lessan, Fu & Wen (2019) report a hybrid Bayesian network for
train delays with over 80% accuracy within 60 min.

*Fit for us:* our chain is already this structure: a directed sequence of
arrival and departure events linked by traversal and dwell. The
**`stop_hold` dwell rule** (departure = max(arrival + c, h)) is a nonlinearity
that a linear Kalman filter can't carry exactly, but a Bayesian network or
Monte Carlo propagation can. This means the
Bayesian update can stay **local to each segment's traversal state**, and the
existing chain propagates samples to delays.

### 3.5 Direct machine-learning predictors with real-time features

- **Yu, Lam & Tam (2011):** at stops served by several routes, models using
  running times from all routes beat single-route models (SVM best among SVM,
  ANN, kNN and linear regression). Multi-route probes are out of scope for now
  ([section 6](#6-future-work-probes-from-other-routes)).
- **Sinn, Yoon, Calabrese & Bouillet (2012), Dublin:** non-parametric kernel
  regression on real-time GPS beat linear regression, kNN and a delay-based
  baseline. Simple, local methods do well.
- **Gradient-boosted trees with preceding-bus features** (several studies):
  the last bus's traversal of a segment and the time since it passed are
  the standard features. Hybrids of GBRT with a preceding-trip model beat each
  alone.
- **Petersen, Rodrigues & Pereira (2019):** a convolutional LSTM predicts all
  links for several steps ahead (Copenhagen) and quickly catches small irregular
  peaks. It outperformed the deployed system.
- **BusTr (Barnes et al. 2020, Google):** predicts bus travel time per segment
  and stop from real-time road traffic, then sums them. Its 30% MAPE gain
  over DeepTTE came largely from feature choice. **Google Maps' GNN ETA
  (Derrow-Pinion et al. 2021)** is the large-scale road-network version.
- **Reich et al. (2019) survey:** proposes classifying ETA methods by the
  **information used** rather than the algorithm. It's the right lens here,
  since the real gains come from which signals reach the model.

*Fit for us:* deep sequence and graph models need far more data than one
route's few months. A gradient-boosted model that predicts the **residual**
from the recurring chain, with features such as the latest probe traversal
residual, its age, the target bus's current delay, lead time and hour, is a
cheap and strong challenger to any Bayesian filter. It's the honest test of
whether the Bayesian structure adds anything.

### 3.6 Uncertainty and evaluation

- **Büchel & Corman (2020):** review of distributions for bus running and
  dwell time variability; useful for choosing the likelihood.
- **van Hinsbergen, van Lint & van Zuylen (2009):** Bayesian committees of
  neural networks with confidence intervals. Combining models by Bayesian
  evidence is an option if no single model wins.
- **O'Sullivan et al. (2016):** arrival-prediction errors are heteroscedastic
  (they grow with horizon); intervals can be estimated from past errors with a
  metamodel. That's close to split-conformal calibration and is a cheap way to
  add intervals to any point model.
- **Petersen et al. (2021):** prediction intervals at 80/90/95% for horizons up
  to 45 min, used for transfer holding decisions.

### 3.7 Industry practice: Transit app's predictions and the ETA Accuracy Benchmark

Two practitioner sources from Transit (the trip-planning app), read in full.
They are company posts, not peer-reviewed, so treat their accuracy claims as
marketing; the method and the metric are the useful parts.

**Method (Transit 2021, "better predictions").** Transit runs its own ETA model
alongside agency feeds in 25+ cities (piloted in Montreal):

- A **historical model per stop and line**, fitted to minimise the difference
  between predicted and actual arrival.
- A **recency override**: "When we have transit data from the last few hours
  … our model uses that data in lieu of historical predictions." It keeps
  stop-to-stop travel times (a→b, b→c, …) from recent buses and predicts with
  "a weighted average — where the recorded travel times from more recent
  trips carry more weight." That is the per-segment, recency-weighted "current
  status" estimate (R2 below), used in production. It doesn't blend with
  history, it replaces it, so it has none of the decay towards the prior that
  Rice & van Zwet or a mean-reverting filter give.
- A **jitter penalty**: training also penalised predictions that jump around
  between updates (their example: 5, 3, 8, 3, 10 min). Riders notice
  instability as much as error.
- **Per-line source selection**: they show whichever is better, their model or
  the agency's, and only badge their own where it is more than 20% more
  accurate. They report their model "very rarely" loses to the agency's on a
  line, and the subtitle claims up to 80% more accuracy.
- Failure modes they name: poor real-time vehicle locations, long idling at
  the first stop, and long mid-route dwells. These are our $d_0$ and
  `stop_hold` problems.

**Metric (ETA Accuracy Benchmark, 2024).** An industry definition backed by
Transit, Swiftly, Ito World, Cambridge Systematics, Cal-ITP, MBTA, RTD and
others, based on a method IBI Group developed for RTD Denver. Predictions are
sampled repeatedly from GTFS-RT. Each is put in a bucket by **time from the
sample to the actual arrival**, and counted accurate if the actual arrival
falls in an **asymmetric** window around the prediction (early arrivals are
penalised more, because riders miss the bus):

| Time to actual arrival | Accurate if the bus arrives between |
|---|---|
| 0–3 min | 30 s early and 1.5 min late |
| 3–6 min | 1 min early and 2.5 min late |
| 6–10 min | 1 min early and 3.5 min late |
| 10–15 min | 1.5 min early and 4.5 min late |

Buckets include their start and exclude their end; windows include both
edges. Accuracy is the share of accurate predictions per bucket, and the
overall score is the **unweighted mean of the four buckets**, which gives the
short buckets more weight.

*Fit for us:*

- The benchmark is a ready-made, industry-comparable **secondary metric**,
  and it can score Transit BC's feed directly. Our trip-update tables are
  change logs, so the prediction in force at a sample time is the latest row
  at or before it ([gtfs-rt-data.md](gtfs-rt-data.md)).
- It stops at 15 min. Longer leads, where the recurring prior matters, need
  our own buckets (e.g. 15–30, 30–60, 60–150 min) with MAE.
- Its asymmetry conflicts with our MAE-based scoring. Under an asymmetric
  loss, the best point forecast is a **lower quantile**, slightly earlier than
  the median. A model tuned for MAE and one tuned for the benchmark will
  differ. The study decides on [ATSE](atse-metric.md), a continuous version of
  the benchmark (open question 5 in
  [section 5](#5-recommendation-for-the-study)).

## 4. Comparison

| Approach | What gets updated | Skew / incidents | Data needed | Fits our chain | Effort |
|---|---|---|---|---|---|
| Current status (latest probe) | Nothing, it replaces the prior | No | Minimal | Yes | Very low |
| Recency-weighted override (Transit app) | Nothing, recent trips replace history | Partly (averaging) | Minimal | Yes, per segment | Very low |
| Rice & van Zwet blend | Point forecast, weights by lead | Partly (via fit) | Moderate | Yes, per segment | Low |
| Kalman filter / DLM on log residual | Latent segment state | Gaussian; adaptive noise helps | Moderate | Yes; holds via Monte Carlo | Medium |
| Robust / switching DLM, Student-t | Latent state + regime | **Yes** | Moderate | Yes | Medium–high |
| Bayesian mixture / regime VAR (MCMC) | Joint link distribution | Yes | High | Replaces the chain | High |
| Bayesian network of events | All downstream event delays | Via discretisation | Moderate | Mirrors the chain | Medium–high |
| GBDT residual model | Nothing latent; learned map | Partly | Moderate | Yes, per segment | Low–medium |
| Deep sequence / graph models | Learned | Partly | **Very high** | Replaces the chain | High |

## 5. Recommendation for the study

**Don't commit to one method; commit to a ladder that lets a Bayesian filter
earn its place**, in the style of the recurring study's B0–B3:

| ID | Forecast at time $t$ | Question it answers |
|---|---|---|
| R0 | Transit BC's latest estimate published at or before $t$ | The target to beat at every lead |
| R1 | Recurring chain (E018 candidate) re-anchored at the bus's observed delay at its last stop | How much does re-anchoring alone give? (The literature suggests most of the short-lead gain) |
| R2 | R1 with each segment's recent Route 97 traversals in place of the recurring estimate: the latest one, or a recency-weighted average over the last few hours (Transit app's override) | Is raw real-time information useful, and up to what lead? |
| R3 | Rice & van Zwet blend of R1 and R2, weights by lead and hour | The cheap empirical-Bayes answer |
| C1 | Kalman / DLM on log residuals, mean-reverting AR(1) in time, adjacent-segment correlation, mean-unbiased retransform | Your Bayesian proposal |
| C2 | C1 with a Student-t or two-regime (normal / incident) likelihood | Does robustness pay on incident days? |
| C3 | GBDT residual model with real-time features | Does a learned map beat the structured filter? |

Evidence from the literature for each design choice:

- **Re-anchor first.** Once the bus has left, $d_0$ is observed, not
  predicted. Every Kalman-based bus paper updates from the bus's current
  position, so R1 isolates how much comes from that alone.
- **Model the decay explicitly.** Fit $\rho(\Delta t)$ or $\beta(\text{lead})$
  from data (Achar et al.; Rice & van Zwet). The **autocorrelation of segment
  residuals against the time gap between Route 97 buses** is the single most
  informative first plot. It says whether real-time data still helps at 15, 45
  or 90 min, and so whether the study's horizon should be minutes or hours. With
  Route 97 buses alone, few gaps are shorter than about 10 min.
- **Use earlier Route 97 buses as the probes**, same direction only. Several
  studies use the preceding bus's traversal and its age as the standard
  real-time features (section 3.5).
- **Robust likelihood.** Student-t or switching (Rodriguez-Deniz & Villani;
  Fei et al. 2013) rather than a Gaussian.
- **Keep the chain and propagate samples** through `stop_hold`, so the dwell
  nonlinearity and timepoint holding stay exact (as in Corman & Kecman's
  network).
- **Score at rolling origins.** Make forecasts at many times per journey
  (e.g. every stop departure or every 5 min), not just at the first
  publication, and score by lead-time bin against R0 **at the same time**. If
  C1 or C2 is the candidate, add a probabilistic score (CRPS, interval
  coverage); otherwise a Bayesian model's main advantage goes unmeasured.
- **Report the ETA Accuracy Benchmark, MAE and jitter alongside ATSE.** The
  benchmark scores leads up to 15 min the way the industry does, Transit BC's
  feed included (section 3.7). Jitter (e.g. mean absolute change between
  consecutive forecasts for the same stop visit) catches the instability that
  an un-smoothed "current status" forecast like R2 tends to have, and that a
  filter like C1 smooths out.

Open questions to settle with the owner in the charter, each with its own issue:

1. **Horizon** ([#69](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/69)). Minutes-ahead (where real-time dominates) or the full 150 min
   (where it must hand back to the recurring prior)? The decay plot should
   decide this.
   **Decided for now (owner, 2026-12-27):** from departure to the last stop, up to
   about 60 min ahead. Stops whose bus hasn't left yet get the recurring forecast
   and are reported separately.
2. **External data** ([#66](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/66)). Ingest DriveBC Open511 events as an incident signal (a
   regime indicator for C2), or keep the study feed-only?
   **Decided (owner, 2027-01-01):** DriveBC incidents are not a model input.
   Trips near one hold 6.0% of the recurring forecast's error, and only 3.2% is
   above normal for those stops. They can still label unusual days in error
   analysis.
3. **Truth for short leads** ([#67](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/67)). The stale-final-report rule and position-based
   arrivals ([#12](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/12)) matter more at short horizons, where errors are small.
   **Decided (owner, 2026-12-27):** the true arrival comes from vehicle positions,
   placed between the two pings by the bus's distance and speed. From 6 min
   ahead, a final report at most 5 min old fills in where there is no vehicle
   arrival. Under 6 min there is no fallback, so UBCO, the last stop, has no
   score there for now. The final report made Transit BC's error look 10–15%
   lower at 0–3 min.
4. **Departure delay $d_0$ before the bus leaves** ([#68](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/68)). The recurring study
   deferred it here. The literature reviewed doesn't treat it directly, so it
   needs its own exploration. One hypothesis: the same vehicle's lateness on its
   previous trip (from vehicle positions) predicts the next departure.
   **Result:** it does for very late departures only. Of the
   departures over 5 min late, 54% followed a bus that arrived with under 2 min
   of layover left. But a rule based on it lowers the average departure error by
   only 1.4 s of 54 s against a constant typical delay, and knowing the arrival
   exactly would give 3.0 s.
   **Decided (owner, 2027-01-01):** forecasts start at departure, as in question
   1. Departure delay gets a separate study with its own model
   ([#84](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/84)),
   which can later supply $d_0$ for buses that haven't left yet.
5. **Which loss decides** ([#70](https://github.com/AbdulRahmanSilmy/transit-forecasting/issues/70)). Symmetric MAE (as in the recurring study) or the
   ETA Accuracy Benchmark's asymmetric windows? Under the benchmark, the best
   point forecast leans early, so the choice changes what the models are tuned
   for.
   **Decided (owner, 2027-01-01):** neither. The study decides on
   [Asymmetric Tolerance-Scaled Error (ATSE)](atse-metric.md), a continuous
   version of the benchmark. It counts early buses 3 times, divides each error by
   a tolerance that grows with the square root of time ahead, and averages every
   prediction from departure to 60 min ahead. The benchmark and MAE are reported
   alongside. On Transit BC's estimates the two disagreed clearly: MAE is best
   with no shift, the benchmark 45 s earlier.

## 6. Future work: probes from other routes

Out of scope for now: none of our forecasts in the ladder above (R1–R3, C1–C3)
uses another route's buses. Kept here for when the study widens.

- Route 98 shares **5 of the 13** direction-0 links and would add about 1–3
  trips per hour there, so segment information on those links would be fresher.
- Yu, Lam & Tam (2011) found that models using running times from all routes at
  a shared stop beat single-route models.
- The per-segment state in C1 would extend naturally: another route's traversal
  is one more noisy observation of the same segment. Whether the two routes'
  traversal times are comparable (stops served, dwell) would need checking first.

## References

| Reference | Read before relying on it |
|---|---|
| Achar, A., Bharathi, D., Kumar, B. A. & Vanajakshi, L. (2020). Bus arrival time prediction: A spatial Kalman filter approach. *IEEE T-ITS* 21(3), 1298–1307. [IEEE](https://ieeexplore.ieee.org/abstract/document/8691701) | How the trip-gap correlation is parameterised |
| Barnes, R. et al. (2020). BusTr: Predicting bus travel times from real-time traffic. *KDD 2020*. [arXiv:2007.00882](https://arxiv.org/abs/2007.00882) | |
| Büchel, B. & Corman, F. (2020). Review on statistical modeling of travel time variability for road-based public transport. *Frontiers in Built Environment* 6:70. [Frontiers](https://www.frontiersin.org/article/10.3389/fbuil.2020.00070) | Which distributions it recommends |
| Cats, O. & Loutos, G. (2016). Evaluating the added-value of online bus arrival prediction schemes. *Transportation Research Part A* 86, 35–55. [RePEc](https://econpapers.repec.org/RePEc:eee:transa:v:86:y:2016:i:c:p:35-55) | |
| Chen, M., Liu, X., Xia, J. & Chien, S. I. (2004). A dynamic bus-arrival time prediction model based on APC data. *Computer-Aided Civil and Infrastructure Engineering* 19(5), 364–376. [NJIT](https://digitalcommons.njit.edu/fac_pubs/20249) | Exact filter equations |
| Chen, X. et al. (2023). Probabilistic forecasting of bus travel time with a Bayesian Gaussian mixture model. *Transportation Science*. [arXiv:2206.06915](https://arxiv.org/abs/2206.06915) | |
| Chen, X. et al. (2025). Conditional forecasting of bus travel time and passenger occupancy with Bayesian Markov regime-switching vector autoregression. *Transportation Research Part B* 192. [arXiv:2401.17387](https://arxiv.org/abs/2401.17387) | |
| Corman, F. & Kecman, P. (2018). Stochastic prediction of train delays in real-time using Bayesian networks. *Transportation Research Part C* 95, 599–615. [ETH preprint](https://research-collection.ethz.ch/bitstream/handle/20.500.11850/281218/Unbenannt.pdf?sequence=5) | |
| Crudden, S. Ó. & Berrebi, S. (2023). An open-source framework to implement Kalman filter bus arrival predictions. *Networks and Spatial Economics* 23(2). [Springer](https://link.springer.com/article/10.1007/s11067-021-09541-w) | **Yes:** whether it is a Kalman filter or regression throughout |
| Derrow-Pinion, A. et al. (2021). ETA prediction with graph neural networks in Google Maps. *CIKM 2021*. [arXiv:2108.11482](https://arxiv.org/abs/2108.11482) | |
| Dhivyabharathi, B., Kumar, B. A., Achar, A. & Vanajakshi, L. (2019). Bus travel time prediction: A lognormal auto-regressive (AR) modeling approach. [arXiv:1904.03444](https://arxiv.org/abs/1904.03444) | Whether a Kalman filter is used |
| DriveBC Open511 API. [Help](https://api.open511.gov.bc.ca/help); [historical events](https://open.canada.ca/data/en/dataset/cdf6ab31-fa03-479a-b6e0-f9a0c71edf91) | Terms of use, rate limits |
| Fei, X., Lu, C.-C. & Liu, K. (2011). A Bayesian dynamic linear model approach for real-time short-term freeway travel time prediction. *Transportation Research Part C* 19(6), 1306–1318. [TRID](https://trid.trb.org/View/1118504) | The adaptive-noise scheme |
| Fei, X. et al. (2013). Bayesian dynamic linear model with switching for real-time short-term freeway travel time prediction with license plate recognition data. [IBM Research](https://researcher.ibm.com/publications/bayesian-dynamic-linear-model-with-switching-for-real-time-short-term-freeway-travel-time-prediction-with-license-plate-recognition-data) | |
| Kwak, S. & Geroliminis, N. (2021). Travel time prediction for congested freeways with a dynamic linear model. *IEEE T-ITS* 22(12), 7667–7677. [arXiv:2009.01016](https://arxiv.org/abs/2009.01016) | |
| Lessan, J., Fu, L. & Wen, C. (2019). A hybrid Bayesian network model for predicting delays in train operations. *Computers & Industrial Engineering* 127. [UWSpace](https://uwspace.uwaterloo.ca/handle/10012/15617) | |
| O'Sullivan, A. et al. (2016). Uncertainty in bus arrival time predictions: Treating heteroscedasticity with a metamodel approach. [MIT](https://mobility.mit.edu/biblio/osullivan-uncertainty-bus-arrival-time-predictions-treating-heteroscedasticity) | |
| Petersen, N. C., Rodrigues, F. & Pereira, F. C. (2019). Multi-output bus travel time prediction with convolutional LSTM neural network. *Expert Systems with Applications* 120, 426–435. [arXiv:1903.02791](https://arxiv.org/abs/1903.02791) | |
| Petersen, N. C. et al. (2021). Short-term bus travel time prediction for transfer synchronization with intelligent uncertainty handling. [arXiv:2104.06819](https://arxiv.org/abs/2104.06819) | |
| Reich, T. et al. (2019). Survey of ETA prediction methods in public transport networks. [arXiv:1904.05037](https://arxiv.org/abs/1904.05037) | |
| Rice, J. & van Zwet, E. (2004). A simple and effective method for predicting travel times on freeways. *IEEE T-ITS* 5(3), 200–207. [PDF](https://statistics.berkeley.edu/sites/default/files/tech-reports/664.pdf) | |
| Rodriguez-Deniz, H. & Villani, M. (2022). Robust real-time delay predictions in a network of high-frequency urban buses. *IEEE T-ITS*. [arXiv:2106.13576](https://arxiv.org/abs/2106.13576) | **Yes:** the closest design to the proposal |
| Shalaby, A. & Farhan, A. (2004). Prediction model of bus arrival and departure times using AVL and APC data. *Journal of Public Transportation* 7(1), 41–61. [USF](https://digitalcommons.usf.edu/jpt/vol7/iss1/3) | |
| Sinn, M., Yoon, J. W., Calabrese, F. & Bouillet, E. (2012). Predicting arrival times of buses using real-time GPS measurements. *IEEE ITSC 2012*. [DOI](https://doi.org/10.1109/ITSC.2012.6338767) | |
| Sun et al. (2025). Real-time bus travel time prediction and reliability quantification: A hybrid Markov model. [arXiv:2503.05907](https://arxiv.org/abs/2503.05907) | Preprint; confirm the author list |
| Transit (2021, Oct 28). Public transit ETAs are often fantastically wrong. Is there a more reliable way to predict the bus? [Transit blog](https://blog.transitapp.com/better-predictions/) | Company post; accuracy claims not independently verified |
| Transit (2024, Apr 11). How on-target is that ETA, really? Now there's a way to know. [Transit blog](https://blog.transitapp.com/how-on-target-is-that-eta-really-now-theres-a-way-to-know/); spec: [ETA Accuracy Benchmark](https://github.com/TransitApp/ETA-Accuracy-Benchmark) | |
| van Hinsbergen, C. P. I. J., van Lint, J. W. C. & van Zuylen, H. J. (2009). Bayesian committee of neural networks to predict travel times with confidence intervals. *Transportation Research Part C* 17(5), 498–509. [TU Delft](https://repository.tudelft.nl/record/uuid:6bce5840-ce22-468e-b9bf-ed5e007881ad) | |
| Woodard, D. et al. (2017). Predicting travel time reliability using mobile phone GPS data. *Transportation Research Part C* 75, 30–44. [PDF](https://www.erichorvitz.com/travel_time_variance.pdf) | |
| Yu, B., Lam, W. H. K. & Tam, M. L. (2011). Bus arrival time prediction at bus stop with multiple routes. *Transportation Research Part C* 19(6), 1157–1170. [PolyU](https://research.polyu.edu.hk/en/publications/bus-arrival-time-prediction-at-bus-stop-with-multiple-routes/) | |
