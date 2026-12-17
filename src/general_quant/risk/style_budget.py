"""Trailing covariances for completed, non-overlapping monthly industry returns."""

import numpy as np
import pandas as pd
from .industry import IndustryCovarianceSnapshotService


def monthly_covariance(clock, returns, ids, cut, window, shrink):
    # Use one row per completed holding period. No daily horizon conversion.
    dates = pd.DatetimeIndex(clock.label_available_at)
    asof = pd.DatetimeIndex(clock.execution_close_date.iloc[cut:]) - pd.Timedelta(
        days=1
    )
    if not dates.is_monotonic_increasing or not dates.is_unique or not 0 <= shrink <= 1:
        raise ValueError("invalid month labels or shrinkage")
    n = len(ids)
    data = pd.DataFrame(
        {
            "date": dates.repeat(n),
            "industry": np.tile(ids, len(clock)),
            "return": (returns - returns.mean(1, keepdims=True)).ravel(),
        }
    )
    service = IndustryCovarianceSnapshotService()
    snapshots = service.build(
        data, signal_dates=asof, lookback=window, minimum_observations=30
    )
    key = pd.MultiIndex.from_product([asof, ids, ids])
    panel = snapshots.set_index(["as_of_date", "industry", "industry_2"]).loc[
        key, "covariance"
    ]
    cov = panel.to_numpy().reshape(-1, n, n)
    limits = dates.searchsorted(asof, side="right")
    if (limits > np.arange(cut, len(clock)) - 1).any():
        raise ValueError("risk clock consumed an unsettled holding period")
    return cov * (1 - shrink) + np.eye(n) * cov * shrink, cov, limits
