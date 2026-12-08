# Literature review: real-time adjustment of recurring traversal forecasts

Background reading for the planned `hwy97_realtime_delays` study (no charter
yet). The recurring study ([RESEARCH.md](../experiments/hwy97_recurring_delays/RESEARCH.md))
predicts arrival delay from calendar patterns alone, chained through

$$d_k = d_{k-1} + T_k + W_k - S_k .$$

It leaves three things to a real-time method: anomalous traversal increases
(incidents, unusual congestion), the first-stop departure delay $d_0$, and
prediction at short horizons. This review asks which published approaches
best combine a **recurring (historical) estimate** with **live observations**,
and whether a Bayesian prior-to-posterior update is the right frame.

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
     recurring forecast), observed through *other* buses' recent traversals,
     not the target bus's own traversal.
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
  feature choice over architecture).

My recommendation is in [section 5](#5-recommendation-for-the-study).

## 2. What signals we actually have

The approach should be chosen for the data, so this is the starting point.

| Signal | Where | Notes |
|---|---|---|
| The target bus's own progress | Vehicle positions (~15 s), trip updates | Gives the observed delay at the last stop passed. This turns $d_0$ into an observation once the bus departs, and makes $d_{\text{now}}$ the anchor for the remaining chain |
| Preceding buses on Route 97, same direction | Same feeds | The main probes of current segment conditions. One weekday calendar in the latest cached static GTFS has **about 2–3 direction-0 trips per hour** |
| Route 98 buses on shared links | Same feeds | Route 98 shares **5 of the 13** direction-0 links, adding about 1–3 trips per hour there. Yu, Lam & Tam (2011) found multi-route probes beat single-route ones |
| Transit BC's own updated estimate | Trip updates | Both a comparator and a candidate feature. A model may use it as input as long as only publications at or before the forecast time are used |
| Incidents, closures | DriveBC Open511 API (`api.open511.gov.bc.ca/events`, no key), plus an annual historical archive back to 2006 | Not ingested today. The only external signal of non-recurring events on Hwy 97 |
| Road traffic speeds | Commercial feeds only (Google, HERE, TomTom) | BusTr (Barnes et al. 2020) shows how much car traffic can say about buses, but this data isn't available to us |

**Implication:** with a probe every 10–30 min, any segment's congestion
estimate is usually 5–20 min old when used, and a bus reaching the far end of
the route is 60+ min ahead. So the **decay of information with age and lead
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
  ANN, kNN and linear regression).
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

## 4. Comparison

| Approach | What gets updated | Skew / incidents | Data needed | Fits our chain | Effort |
|---|---|---|---|---|---|
| Current status (latest probe) | Nothing, it replaces the prior | No | Minimal | Yes | Very low |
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
| R2 | R1 with each segment's latest probe traversal ("current status") | Is raw real-time information useful, and up to what lead? |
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
  residuals against the time gap between buses** is the single most informative
  first plot. It says whether real-time data helps at 10, 30 or 90 min, and so
  whether the study's horizon should be minutes or hours.
- **Use other buses as probes, including Route 98** on the 5 shared links
  (Yu, Lam & Tam).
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

Open questions to settle with the owner in the charter:

1. **Horizon.** Minutes-ahead (where real-time dominates) or the full 150 min
   (where it must hand back to the recurring prior)? The decay plot should
   decide this.
2. **External data.** Ingest DriveBC Open511 events as an incident signal (a
   regime indicator for C2), or keep the study feed-only?
3. **Truth for short leads.** The stale-final-report rule and position-based
   arrivals (issue #12) matter more at short horizons, where errors are small.
4. **Departure delay $d_0$ before the bus leaves.** The recurring study
   deferred it here. The literature reviewed doesn't treat it directly, so it
   needs its own exploration. One hypothesis: the same vehicle's lateness on its
   previous trip (from vehicle positions) predicts the next departure.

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
| van Hinsbergen, C. P. I. J., van Lint, J. W. C. & van Zuylen, H. J. (2009). Bayesian committee of neural networks to predict travel times with confidence intervals. *Transportation Research Part C* 17(5), 498–509. [TU Delft](https://repository.tudelft.nl/record/uuid:6bce5840-ce22-468e-b9bf-ed5e007881ad) | |
| Woodard, D. et al. (2017). Predicting travel time reliability using mobile phone GPS data. *Transportation Research Part C* 75, 30–44. [PDF](https://www.erichorvitz.com/travel_time_variance.pdf) | |
| Yu, B., Lam, W. H. K. & Tam, M. L. (2011). Bus arrival time prediction at bus stop with multiple routes. *Transportation Research Part C* 19(6), 1157–1170. [PolyU](https://research.polyu.edu.hk/en/publications/bus-arrival-time-prediction-at-bus-stop-with-multiple-routes/) | |
