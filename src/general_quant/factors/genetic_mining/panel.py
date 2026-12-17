"""Read-only NumPy panel snapshot consumed by the genetic evaluator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .terminals import TerminalSpec


SNAPSHOT_SCHEMA_VERSION = "industry_genetic_snapshot_v1"


@dataclass(frozen=True)
class PanelSnapshot:
    snapshot_id: str
    dates: np.ndarray
    industries: tuple[str, ...]
    signal_indices: np.ndarray
    daily_values: Mapping[str, np.ndarray]
    global_values: Mapping[str, np.ndarray]
    eligibility: np.ndarray
    forward_returns: np.ndarray
    return_available_at: np.ndarray
    terminal_specs: Mapping[str, TerminalSpec]
    lineage: Mapping[str, Any]

    def __post_init__(self) -> None:
        dates = np.asarray(self.dates, dtype="datetime64[ns]")
        signals = np.asarray(self.signal_indices, dtype=np.int32)
        eligible = np.asarray(self.eligibility, dtype=bool)
        returns = np.asarray(self.forward_returns, dtype=np.float32)
        available = np.asarray(self.return_available_at, dtype="datetime64[ns]")
        shape = (len(signals), len(self.industries))
        if (
            eligible.shape != shape
            or returns.shape != shape
            or available.shape != shape
        ):
            raise ValueError(f"monthly snapshot arrays must have shape {shape}")

        daily = {
            name: _readonly(
                np.asarray(values, dtype=np.float32),
                (len(dates), len(self.industries)),
                name,
            )
            for name, values in self.daily_values.items()
        }
        global_values = {
            name: _readonly(np.asarray(values, dtype=np.float32), (len(dates),), name)
            for name, values in self.global_values.items()
        }
        object.__setattr__(self, "dates", _freeze(dates))
        object.__setattr__(self, "signal_indices", _freeze(signals))
        object.__setattr__(self, "eligibility", _freeze(eligible))
        object.__setattr__(self, "forward_returns", _freeze(returns))
        object.__setattr__(self, "return_available_at", _freeze(available))
        object.__setattr__(self, "daily_values", MappingProxyType(daily))
        object.__setattr__(self, "global_values", MappingProxyType(global_values))
        object.__setattr__(
            self, "terminal_specs", MappingProxyType(dict(self.terminal_specs))
        )
        object.__setattr__(self, "lineage", MappingProxyType(dict(self.lineage)))

    @property
    def signal_dates(self) -> np.ndarray:
        return self.dates[self.signal_indices]

    @property
    def monthly_shape(self) -> tuple[int, int]:
        return self.eligibility.shape

    def manifest(self) -> dict[str, Any]:
        return {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "snapshot_id": self.snapshot_id,
            "date_start": str(self.dates[0]) if len(self.dates) else None,
            "date_end": str(self.dates[-1]) if len(self.dates) else None,
            "daily_dates": int(len(self.dates)),
            "signal_months": int(len(self.signal_indices)),
            "industries": list(self.industries),
            "industry_count": int(len(self.industries)),
            "daily_terminals": sorted(self.daily_values),
            "global_terminals": sorted(self.global_values),
            "lineage": dict(self.lineage),
        }

    @classmethod
    def from_long_frames(
        cls,
        *,
        daily: pd.DataFrame,
        signal_dates: Sequence[pd.Timestamp | str],
        eligibility: pd.DataFrame,
        forward_returns: pd.DataFrame,
        terminal_specs: Mapping[str, TerminalSpec],
        lineage: Mapping[str, Any],
        global_daily: pd.DataFrame | None = None,
    ) -> "PanelSnapshot":
        dates = pd.DatetimeIndex(
            pd.to_datetime(daily["date"]).dt.normalize().unique()
        ).sort_values()
        industries = tuple(sorted(daily["industry"].astype(str).unique()))
        date_index = pd.Index(dates)
        signal_index = np.asarray(
            [
                date_index.get_loc(pd.Timestamp(value).normalize())
                for value in signal_dates
            ],
            dtype=np.int32,
        )

        daily_values = {
            name: _pivot(daily, "date", "industry", name, dates, industries, np.float32)
            for name in terminal_specs
            if terminal_specs[name].value_type.is_daily_industry
        }
        global_values: dict[str, np.ndarray] = {}
        if global_daily is not None:
            global_frame = global_daily.copy()
            global_frame["date"] = pd.to_datetime(global_frame["date"]).dt.normalize()
            global_frame = (
                global_frame.drop_duplicates("date", keep="last")
                .set_index("date")
                .reindex(dates)
            )
            global_values = {
                name: global_frame[name].to_numpy(dtype=np.float32)
                for name in terminal_specs
                if terminal_specs[name].value_type.is_daily_global
            }

        signal_dates_index = pd.DatetimeIndex(dates[signal_index])
        eligible = _pivot(
            eligibility,
            "signal_date",
            "industry",
            "is_eligible",
            signal_dates_index,
            industries,
            bool,
            fill_value=False,
        )
        returns = _pivot(
            forward_returns,
            "signal_date",
            "industry",
            "forward_return",
            signal_dates_index,
            industries,
            np.float32,
        )
        available = _pivot(
            forward_returns,
            "signal_date",
            "industry",
            "return_available_at",
            signal_dates_index,
            industries,
            "datetime64[ns]",
        )
        snapshot_id = build_snapshot_id(lineage)
        return cls(
            snapshot_id=snapshot_id,
            dates=dates.to_numpy(dtype="datetime64[ns]"),
            industries=industries,
            signal_indices=signal_index,
            daily_values=daily_values,
            global_values=global_values,
            eligibility=eligible,
            forward_returns=returns,
            return_available_at=available,
            terminal_specs=terminal_specs,
            lineage=lineage,
        )


def build_snapshot_id(lineage: Mapping[str, Any]) -> str:
    payload = json.dumps(
        lineage, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _pivot(
    frame: pd.DataFrame,
    date_column: str,
    industry_column: str,
    value_column: str,
    dates: pd.DatetimeIndex,
    industries: Sequence[str],
    dtype: Any,
    *,
    fill_value: Any = np.nan,
) -> np.ndarray:
    source = frame[[date_column, industry_column, value_column]].copy()
    source[date_column] = pd.to_datetime(source[date_column]).dt.normalize()
    source[industry_column] = source[industry_column].astype(str)
    table = source.pivot(
        index=date_column, columns=industry_column, values=value_column
    )
    table = table.reindex(index=dates, columns=industries)
    if fill_value is not np.nan:
        table = table.fillna(fill_value)
    return table.to_numpy(dtype=dtype)


def _readonly(values: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    if values.shape != shape:
        raise ValueError(
            f"terminal {name!r} must have shape {shape}, got {values.shape}"
        )
    return _freeze(values)


def _freeze(values: np.ndarray) -> np.ndarray:
    values.setflags(write=False)
    return values


__all__ = ["PanelSnapshot", "SNAPSHOT_SCHEMA_VERSION", "build_snapshot_id"]
