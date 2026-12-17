"""PIT-safe industry-return covariance snapshots for industry portfolios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .services import RiskContractError


@dataclass(frozen=True)
class IndustryCovarianceSnapshotService:
    """Estimate trailing industry covariance using only returns known by signal."""

    methodology: str = "trailing_industry_return_covariance_v1"

    def build(
        self,
        returns: pd.DataFrame,
        *,
        signal_dates: Iterable[pd.Timestamp | str],
        date_column: str = "date",
        industry_column: str = "industry",
        return_column: str = "return",
        lookback: int = 252,
        minimum_observations: int = 60,
        forecast_horizon_trading_days: int = 1,
    ) -> pd.DataFrame:
        required = {date_column, industry_column, return_column}
        missing = sorted(required - set(returns))
        if missing:
            raise RiskContractError(f"industry return frame missing columns: {missing}")
        if lookback < 2 or minimum_observations < 2 or minimum_observations > lookback:
            raise RiskContractError(
                "invalid industry covariance lookback/minimum observations"
            )
        if (
            isinstance(forecast_horizon_trading_days, bool)
            or int(forecast_horizon_trading_days) <= 0
        ):
            raise RiskContractError("forecast_horizon_trading_days must be positive")
        forecast_horizon_trading_days = int(forecast_horizon_trading_days)
        frame = returns[list(required)].copy()
        frame[date_column] = pd.to_datetime(
            frame[date_column], errors="coerce"
        ).dt.normalize()
        frame[industry_column] = frame[industry_column].astype(str)
        frame[return_column] = pd.to_numeric(frame[return_column], errors="coerce")
        if (
            frame[date_column].isna().any()
            or frame.duplicated([date_column, industry_column]).any()
        ):
            raise RiskContractError(
                "industry returns contain invalid dates or duplicate keys"
            )
        wide = frame.pivot(
            index=date_column, columns=industry_column, values=return_column
        ).sort_index()
        rows: list[dict[str, object]] = []
        for signal_date in sorted(
            {pd.Timestamp(value).normalize() for value in signal_dates}
        ):
            history = wide.loc[wide.index <= signal_date].tail(lookback)
            complete = history.dropna(axis=1, how="all")
            if len(complete) < minimum_observations or complete.shape[1] < 2:
                raise RiskContractError(
                    f"industry covariance has insufficient history on {signal_date.date()}"
                )
            covariance = complete.cov(min_periods=minimum_observations)
            if covariance.isna().any(axis=None):
                raise RiskContractError(
                    f"industry covariance is incomplete on {signal_date.date()}"
                )
            values = covariance.to_numpy(dtype=float)
            eigenvalues, eigenvectors = np.linalg.eigh((values + values.T) / 2.0)
            repaired = (
                eigenvectors @ np.diag(np.maximum(eigenvalues, 1e-12)) @ eigenvectors.T
            )
            for left_index, left in enumerate(covariance.index.astype(str)):
                for right_index, right in enumerate(covariance.columns.astype(str)):
                    rows.append(
                        {
                            "as_of_date": signal_date,
                            "industry": left,
                            "industry_2": right,
                            "covariance_daily": float(
                                repaired[left_index, right_index]
                            ),
                            "covariance": float(
                                repaired[left_index, right_index]
                                * forecast_horizon_trading_days
                            ),
                            "forecast_horizon_trading_days": forecast_horizon_trading_days,
                            "lookback": lookback,
                            "observation_count": int(len(complete)),
                            "minimum_eigenvalue_before_repair": float(
                                eigenvalues.min()
                            ),
                            "methodology": self.methodology,
                        }
                    )
        return pd.DataFrame(rows)

    def build_from_prices(
        self,
        prices: pd.DataFrame,
        *,
        signal_dates: Iterable[pd.Timestamp | str],
        date_column: str = "date",
        industry_column: str = "industry",
        price_column: str = "close",
        lookback: int = 252,
        minimum_observations: int = 60,
        forecast_horizon_trading_days: int = 1,
    ) -> pd.DataFrame:
        required = {date_column, industry_column, price_column}
        missing = sorted(required - set(prices))
        if missing:
            raise RiskContractError(f"industry price frame missing columns: {missing}")
        frame = prices[list(required)].copy()
        frame[date_column] = pd.to_datetime(
            frame[date_column], errors="coerce"
        ).dt.normalize()
        frame[industry_column] = frame[industry_column].astype(str)
        frame = frame.sort_values([industry_column, date_column], kind="mergesort")
        frame["industry_return"] = frame.groupby(industry_column, observed=True)[
            price_column
        ].pct_change(fill_method=None)
        return self.build(
            frame,
            signal_dates=signal_dates,
            date_column=date_column,
            industry_column=industry_column,
            return_column="industry_return",
            lookback=lookback,
            minimum_observations=minimum_observations,
            forecast_horizon_trading_days=forecast_horizon_trading_days,
        )


__all__ = ["IndustryCovarianceSnapshotService"]
