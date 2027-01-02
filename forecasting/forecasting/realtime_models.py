"""Real-time arrival forecasts for the ``hwy97_realtime_delays`` study.

Each model follows :class:`~forecasting.realtime_forecast_eval.RealtimeModel`
and sees only a :class:`~forecasting.realtime_forecast_eval.LiveView`. Register
new models in :func:`make_realtime_model`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .realtime_forecast_eval import (
        ForecastParts,
        LiveView,
        RealtimeModel,
        TrainingData,
    )


class RecurringArrival:
    """The recurring forecast with no live data, as made before the trip (P)."""

    learns = False
    uses_earlier_buses = False

    def fit(self, training: TrainingData) -> RecurringArrival:
        """Return the model unchanged; the harness fits the recurring forecast."""
        return self

    def predict(self, requests: pd.DataFrame, live: LiveView) -> np.ndarray:
        """Return seconds from each request's minute to the forecast arrival."""
        arrivals = live.chain(restart=False)
        return arrivals[requests["state"], requests["position"]]

    def predict_parts(self, requests: pd.DataFrame, live: LiveView) -> ForecastParts:
        """Return the forecast at the stop before each request."""
        return live.chain_parts(requests, restart=False)


class RestartedArrival:
    """The recurring forecast restarted from the bus's last observed delay (R1).

    Equal to :class:`RecurringArrival` until the bus's departure shows.
    """

    learns = False
    uses_earlier_buses = False

    def fit(self, training: TrainingData) -> RestartedArrival:
        """Return the model unchanged; the harness fits the recurring forecast."""
        return self

    def predict(self, requests: pd.DataFrame, live: LiveView) -> np.ndarray:
        """Return seconds from each request's minute to the forecast arrival."""
        return live.chain()[requests["state"], requests["position"]]

    def predict_parts(self, requests: pd.DataFrame, live: LiveView) -> ForecastParts:
        """Return the forecast at the stop before each request."""
        return live.chain_parts(requests)


def make_realtime_model(name: str) -> RealtimeModel:
    """Construct a registered real-time model.

    Parameters
    ----------
    name : str
        ``'recurring'`` (P) or ``'restarted'`` (R1).

    Returns
    -------
    RealtimeModel
        Unfitted model.

    Raises
    ------
    ValueError
        For an unknown name.
    """
    models = {"recurring": RecurringArrival, "restarted": RestartedArrival}
    if name not in models:
        raise ValueError(f"Unknown real-time model {name!r}.")
    return models[name]()
