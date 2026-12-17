"""Audited terminal catalog and pure raw-panel transformations."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .syntax import AstNode
from .types import (
    CrossSectionScope,
    Frequency,
    NumericDomain,
    PITStatus,
    SemanticType,
    ValueType,
)


TERMINAL_REGISTRY_VERSION = "industry_genetic_terminals_v2"


@dataclass(frozen=True)
class TerminalSpec:
    name: str
    family: str
    source_columns: tuple[str, ...]
    value_type: ValueType
    description: str
    scale: float = 1.0
    sampling_weight: float = 1.0
    research_role: str = "raw_terminal"
    prior_ancestor: str | None = None
    lineage_status: str = "audited"

    def node(self) -> AstNode:
        return AstNode.terminal(
            self.name,
            self.value_type,
            family=self.family,
            prior_ancestor=self.prior_ancestor,
        )


def _industry(
    name: str,
    family: str,
    source_columns: str | tuple[str, ...],
    semantic: SemanticType,
    domain: NumericDomain,
    description: str,
    *,
    scale: float = 1.0,
) -> TerminalSpec:
    columns = (source_columns,) if isinstance(source_columns, str) else source_columns
    return TerminalSpec(
        name,
        family,
        columns,
        ValueType(
            Frequency.DAILY,
            CrossSectionScope.INDUSTRY,
            semantic,
            domain,
            PITStatus.ROLLING_PAST_ONLY,
        ),
        description,
        scale,
    )


def _global(
    name: str,
    description: str,
    *,
    domain: NumericDomain = NumericDomain.SIGNED,
) -> TerminalSpec:
    return TerminalSpec(
        name,
        "global_market",
        (name,),
        ValueType(
            Frequency.DAILY,
            CrossSectionScope.GLOBAL,
            SemanticType.GLOBAL_STATE,
            domain,
            PITStatus.GLOBAL_POINT_IN_TIME,
        ),
        description,
    )


_RAW_SPECS = (
    _industry(
        "close",
        "price",
        "close",
        SemanticType.PRICE_LEVEL,
        NumericDomain.POSITIVE,
        "Industry close index level.",
    ),
    _industry(
        "open",
        "price",
        "open",
        SemanticType.PRICE_LEVEL,
        NumericDomain.POSITIVE,
        "Industry open index level.",
    ),
    _industry(
        "high",
        "price",
        "high",
        SemanticType.PRICE_LEVEL,
        NumericDomain.POSITIVE,
        "Industry high index level.",
    ),
    _industry(
        "low",
        "price",
        "low",
        SemanticType.PRICE_LEVEL,
        NumericDomain.POSITIVE,
        "Industry low index level.",
    ),
    _industry(
        "preclose",
        "price",
        "preclose",
        SemanticType.PRICE_LEVEL,
        NumericDomain.POSITIVE,
        "Previous close index level.",
    ),
    _industry(
        "daily_return",
        "return",
        ("close", "preclose"),
        SemanticType.RETURN,
        NumericDomain.SIGNED,
        "close / preclose - 1.",
    ),
    _industry(
        "intraday_return",
        "return",
        ("close", "open"),
        SemanticType.RETURN,
        NumericDomain.SIGNED,
        "close / open - 1.",
    ),
    _industry(
        "overnight_return",
        "return",
        ("open", "preclose"),
        SemanticType.RETURN,
        NumericDomain.SIGNED,
        "open / preclose - 1.",
    ),
    _industry(
        "high_low_range",
        "return",
        ("high", "low"),
        SemanticType.RETURN,
        NumericDomain.NON_NEGATIVE,
        "high / low - 1.",
    ),
    _industry(
        "volume",
        "liquidity",
        "volume",
        SemanticType.VOLUME,
        NumericDomain.NON_NEGATIVE,
        "Industry constituent volume.",
    ),
    _industry(
        "amount",
        "liquidity",
        "amount",
        SemanticType.AMOUNT,
        NumericDomain.NON_NEGATIVE,
        "Industry constituent traded amount.",
    ),
    _industry(
        "turnover",
        "liquidity",
        "turnover",
        SemanticType.TURNOVER,
        NumericDomain.NON_NEGATIVE,
        "Turnover as decimal.",
        scale=0.01,
    ),
    _industry(
        "turnover_free_float",
        "liquidity",
        "turnover_free_float",
        SemanticType.TURNOVER,
        NumericDomain.NON_NEGATIVE,
        "Free-float turnover as decimal.",
        scale=0.01,
    ),
    _industry(
        "amplitude",
        "volatility",
        "amplitude",
        SemanticType.VOLATILITY,
        NumericDomain.NON_NEGATIVE,
        "Daily amplitude as decimal.",
        scale=0.01,
    ),
    _industry(
        "mkt_cap_float",
        "size",
        "mkt_cap_float",
        SemanticType.AMOUNT,
        NumericDomain.POSITIVE,
        "Industry float market capitalization.",
    ),
    _industry(
        "free_float_shares",
        "size",
        "free_float_shares",
        SemanticType.VOLUME,
        NumericDomain.POSITIVE,
        "Industry free-float shares.",
    ),
    _industry(
        "pe_ex_neg_weighted",
        "valuation",
        "pe_ex_neg_weighted",
        SemanticType.VALUATION_RATIO,
        NumericDomain.POSITIVE,
        "Weighted positive-earnings PE.",
    ),
    _industry(
        "pe_median",
        "valuation",
        "pe_median",
        SemanticType.VALUATION_RATIO,
        NumericDomain.SIGNED,
        "Median PE.",
    ),
    _industry(
        "pb_weighted",
        "valuation",
        "pb_weighted",
        SemanticType.VALUATION_RATIO,
        NumericDomain.SIGNED,
        "Weighted PB.",
    ),
    _industry(
        "pb_median",
        "valuation",
        "pb_median",
        SemanticType.VALUATION_RATIO,
        NumericDomain.SIGNED,
        "Median PB.",
    ),
    _industry(
        "ps_ttm",
        "valuation",
        "ps_ttm",
        SemanticType.VALUATION_RATIO,
        NumericDomain.SIGNED,
        "TTM PS.",
    ),
    _industry(
        "pcf_ttm",
        "valuation",
        "pcf_ttm",
        SemanticType.VALUATION_RATIO,
        NumericDomain.SIGNED,
        "TTM price-to-cash-flow.",
    ),
    _industry(
        "dividend_yield",
        "valuation",
        "dividend_yield",
        SemanticType.GENERIC_RATIO,
        NumericDomain.SIGNED,
        "Dividend yield as decimal.",
        scale=0.01,
    ),
    _industry(
        "wind_pe_percentile",
        "valuation_percentile",
        "wind_pe_percentile",
        SemanticType.BOUNDED_VALUE,
        NumericDomain.BOUNDED,
        "Published same-day PE history percentile.",
    ),
    _industry(
        "wind_pb_percentile",
        "valuation_percentile",
        "wind_pb_percentile",
        SemanticType.BOUNDED_VALUE,
        NumericDomain.BOUNDED,
        "Published same-day PB history percentile.",
    ),
    _industry(
        "wind_ps_percentile",
        "valuation_percentile",
        "wind_ps_percentile",
        SemanticType.BOUNDED_VALUE,
        NumericDomain.BOUNDED,
        "Published same-day PS history percentile.",
    ),
    _industry(
        "wind_pcf_percentile",
        "valuation_percentile",
        "wind_pcf_percentile",
        SemanticType.BOUNDED_VALUE,
        NumericDomain.BOUNDED,
        "Published same-day PCF history percentile.",
    ),
    _industry(
        "wind_dividend_yield_percentile",
        "valuation_percentile",
        "wind_dividend_yield_percentile",
        SemanticType.BOUNDED_VALUE,
        NumericDomain.BOUNDED,
        "Published same-day dividend-yield history percentile.",
    ),
    _industry(
        "net_buy_amount",
        "capital_flow",
        "net_buy_amount",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day industry net-buy amount.",
    ),
    _industry(
        "active_buy_amount",
        "capital_flow",
        "active_buy_amount",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day industry active-buy amount.",
    ),
    _industry(
        "all_active_buy_amount",
        "capital_flow",
        "all_active_buy_amount",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day all-active-buy amount.",
    ),
    _industry(
        "open_active_buy_amount",
        "capital_flow",
        "open_active_buy_amount",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day open-session active-buy amount.",
    ),
    _industry(
        "tail_active_buy_amount",
        "capital_flow",
        "tail_active_buy_amount",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day close-session active-buy amount.",
    ),
    _industry(
        "main_inflow",
        "capital_flow",
        "main_inflow",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day main-fund inflow.",
    ),
    _industry(
        "open_main_inflow",
        "capital_flow",
        "open_main_inflow",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day open-session main-fund inflow.",
    ),
    _industry(
        "tail_main_inflow",
        "capital_flow",
        "tail_main_inflow",
        SemanticType.AMOUNT,
        NumericDomain.SIGNED,
        "Same-day close-session main-fund inflow.",
    ),
    _industry(
        "component_count",
        "research_breadth",
        "component_count",
        SemanticType.POSITIVE_VALUE,
        NumericDomain.NON_NEGATIVE,
        "Same-day source component count; research-only lineage.",
    ),
    _industry(
        "up_count",
        "research_breadth",
        "up_count",
        SemanticType.POSITIVE_VALUE,
        NumericDomain.NON_NEGATIVE,
        "Same-day advancing component count; research-only lineage.",
    ),
    _industry(
        "down_count",
        "research_breadth",
        "down_count",
        SemanticType.POSITIVE_VALUE,
        NumericDomain.NON_NEGATIVE,
        "Same-day declining component count; research-only lineage.",
    ),
    _industry(
        "limit_up_count",
        "research_breadth",
        "limit_up_count",
        SemanticType.POSITIVE_VALUE,
        NumericDomain.NON_NEGATIVE,
        "Same-day limit-up component count; research-only lineage.",
    ),
    _industry(
        "limit_down_count",
        "research_breadth",
        "limit_down_count",
        SemanticType.POSITIVE_VALUE,
        NumericDomain.NON_NEGATIVE,
        "Same-day limit-down component count; research-only lineage.",
    ),
)

RAW_TERMINALS: Mapping[str, TerminalSpec] = MappingProxyType(
    {spec.name: spec for spec in _RAW_SPECS}
)

GLOBAL_TERMINALS: Mapping[str, TerminalSpec] = MappingProxyType(
    {
        "market_return": _global(
            "market_return", "CSI All Share close-to-close return."
        ),
        "market_above_120d": _global(
            "market_above_120d",
            "Registered binary state: CSI All Share close above trailing 120-day mean.",
            domain=NumericDomain.BOOLEAN,
        ),
    }
)


DEFAULT_RAW_TERMINALS = (
    "daily_return",
    "intraday_return",
    "overnight_return",
    "high_low_range",
    "volume",
    "amount",
    "turnover",
    "turnover_free_float",
    "amplitude",
    "mkt_cap_float",
    "pb_weighted",
    "ps_ttm",
    "dividend_yield",
)


PREUNLOCK_RAW_TERMINALS = tuple(RAW_TERMINALS)


def build_raw_terminal_frame(
    daily_bars: pd.DataFrame,
    terminal_names: Iterable[str],
) -> pd.DataFrame:
    names = tuple(dict.fromkeys(map(str, terminal_names)))
    specs = [RAW_TERMINALS[name] for name in names]
    required = {"date", "industry"}
    required.update(column for spec in specs for column in spec.source_columns)
    missing = sorted(required - set(daily_bars))
    if missing:
        raise KeyError(
            f"industry daily panel misses terminal source columns: {missing}"
        )

    source = daily_bars.loc[:, sorted(required)].copy()
    output = source[["date", "industry"]].copy()
    numeric = {
        column: pd.to_numeric(source[column], errors="coerce")
        for column in required - {"date", "industry"}
    }
    for spec in specs:
        if spec.name == "daily_return":
            values = _safe_ratio(numeric["close"], numeric["preclose"]) - 1.0
        elif spec.name == "intraday_return":
            values = _safe_ratio(numeric["close"], numeric["open"]) - 1.0
        elif spec.name == "overnight_return":
            values = _safe_ratio(numeric["open"], numeric["preclose"]) - 1.0
        elif spec.name == "high_low_range":
            values = _safe_ratio(numeric["high"], numeric["low"]) - 1.0
        else:
            values = numeric[spec.source_columns[0]] * spec.scale
        output[spec.name] = values.replace([np.inf, -np.inf], np.nan)
    return output


def build_global_terminal_frame(broad_index: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "index_code", "close"}
    missing = sorted(required - set(broad_index))
    if missing:
        raise KeyError(f"broad-index panel misses columns: {missing}")
    source = broad_index.loc[
        broad_index["index_code"].astype(str).eq("csi_all_share"), ["date", "close"]
    ].copy()
    source["date"] = pd.to_datetime(source["date"]).dt.normalize()
    source = source.sort_values("date", kind="mergesort").drop_duplicates(
        "date", keep="last"
    )
    close = pd.to_numeric(source["close"], errors="coerce")
    source["market_return"] = close.pct_change(fill_method=None)
    trailing = close.rolling(120, min_periods=120).mean()
    source["market_above_120d"] = np.where(
        trailing.notna(), (close > trailing).astype(float), np.nan
    )
    return source[["date", "market_return", "market_above_120d"]].reset_index(drop=True)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.where(denominator.abs() > 1e-8))


__all__ = [
    "DEFAULT_RAW_TERMINALS",
    "GLOBAL_TERMINALS",
    "PREUNLOCK_RAW_TERMINALS",
    "RAW_TERMINALS",
    "TERMINAL_REGISTRY_VERSION",
    "TerminalSpec",
    "build_global_terminal_frame",
    "build_raw_terminal_frame",
]
