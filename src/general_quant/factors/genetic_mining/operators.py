"""Operator metadata and compact type rules for genetic expressions."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from .types import (
    CrossSectionScope,
    Frequency,
    NumericDomain,
    PITStatus,
    SemanticType,
    ValueType,
)


OPERATOR_REGISTRY_VERSION = "industry_genetic_operators_v1"
WINDOWS = (5, 10, 20, 40, 60, 120, 240)
ALLOWED_CONSTANTS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)


class GeneticTypeError(ValueError):
    """An AST edge violates a declared frequency, scope, or semantic rule."""


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    arity: int
    category: str
    complexity: float
    commutative: bool = False


def _op(
    name: str,
    arity: int,
    category: str,
    complexity: float,
    *,
    commutative: bool = False,
) -> OperatorSpec:
    return OperatorSpec(name, arity, category, complexity, commutative)


_SPECS = (
    _op("add", 2, "elementwise_binary", 1.0, commutative=True),
    _op("sub", 2, "elementwise_binary", 1.0),
    _op("mul", 2, "elementwise_binary", 1.0, commutative=True),
    _op("safe_div", 2, "elementwise_binary", 1.0),
    _op("neg", 1, "elementwise_unary", 1.0),
    _op("abs", 1, "elementwise_unary", 1.0),
    _op("signed_log1p", 1, "elementwise_unary", 1.0),
    _op("signed_sqrt", 1, "elementwise_unary", 1.0),
    _op("min2", 2, "elementwise_binary", 1.0, commutative=True),
    _op("max2", 2, "elementwise_binary", 1.0, commutative=True),
    _op("mean2", 2, "elementwise_binary", 1.0, commutative=True),
    _op("delay", 2, "time_series_unary", 2.0),
    _op("delta", 2, "time_series_unary", 2.0),
    _op("ts_mean", 2, "time_series_unary", 2.0),
    _op("ts_sum", 2, "time_series_unary", 2.0),
    _op("ts_std", 2, "time_series_unary", 2.0),
    _op("ts_min", 2, "time_series_unary", 2.0),
    _op("ts_max", 2, "time_series_unary", 2.0),
    _op("ts_median", 2, "time_series_unary", 2.0),
    _op("ts_rank", 2, "time_series_unary", 2.0),
    _op("ts_zscore", 2, "time_series_unary", 2.0),
    _op("ewm_mean", 2, "time_series_unary", 2.0),
    _op("ts_corr", 3, "time_series_binary", 3.0),
    _op("ts_cov", 3, "time_series_binary", 3.0),
    _op("cs_rank", 1, "cross_section", 1.5),
    _op("cs_zscore", 1, "cross_section", 1.5),
    _op("cs_winsorize", 1, "cross_section", 1.5),
    _op("cs_demean", 1, "cross_section", 1.5),
    _op("cs_signed_rank", 1, "cross_section", 1.5),
    _op("state_mul", 2, "global_state", 1.0),
    _op("state_scale", 2, "global_state", 1.0),
    _op("state_gate", 2, "global_state", 3.0),
)

OPERATOR_REGISTRY: Mapping[str, OperatorSpec] = MappingProxyType(
    {spec.name: spec for spec in _SPECS}
)

_DIMENSIONLESS = {
    SemanticType.RETURN,
    SemanticType.GROWTH_RATE,
    SemanticType.TURNOVER,
    SemanticType.VOLATILITY,
    SemanticType.VALUATION_RATIO,
    SemanticType.GENERIC_RATIO,
    SemanticType.RANK_VALUE,
    SemanticType.ZSCORE_VALUE,
    SemanticType.BOUNDED_VALUE,
    SemanticType.POSITIVE_VALUE,
    SemanticType.SIGNED_VALUE,
    SemanticType.GLOBAL_STATE,
}


def infer_output_type(name: str, children: Sequence[ValueType]) -> ValueType:
    try:
        spec = OPERATOR_REGISTRY[name]
    except KeyError as exc:
        raise GeneticTypeError(f"unknown genetic operator: {name}") from exc
    if len(children) != spec.arity:
        raise GeneticTypeError(f"{name} expects {spec.arity} children")

    if spec.category == "elementwise_unary":
        source = children[0]
        _require_panel(source, name)
        semantic = {
            "abs": SemanticType.POSITIVE_VALUE,
            "signed_log1p": SemanticType.SIGNED_VALUE,
            "signed_sqrt": SemanticType.SIGNED_VALUE,
        }.get(name, source.semantic_type)
        domain = NumericDomain.POSITIVE if name == "abs" else NumericDomain.SIGNED
        return _with_semantic(source, semantic, domain)

    if spec.category == "elementwise_binary":
        left, right = children
        panel = _broadcast_panel(left, right, name)
        if name in {"add", "sub", "min2", "max2", "mean2"}:
            _require_add_compatible(left, right, name)
            return panel
        return _with_semantic(panel, SemanticType.GENERIC_RATIO, NumericDomain.SIGNED)

    if spec.category.startswith("time_series"):
        source = children[0]
        if not source.is_daily_industry:
            raise GeneticTypeError(f"{name} requires a DailyIndustryPanel")
        if spec.category == "time_series_binary":
            other = children[1]
            if not other.is_daily_industry:
                raise GeneticTypeError(f"{name} requires two DailyIndustryPanel inputs")
        window = children[-1]
        if window.semantic_type is not SemanticType.WINDOW_DAYS:
            raise GeneticTypeError(f"{name} requires a WindowDays argument")
        semantic, domain = {
            "ts_std": (SemanticType.VOLATILITY, NumericDomain.NON_NEGATIVE),
            "ts_rank": (SemanticType.BOUNDED_VALUE, NumericDomain.BOUNDED),
            "ts_zscore": (SemanticType.ZSCORE_VALUE, NumericDomain.SIGNED),
            "ts_corr": (SemanticType.BOUNDED_VALUE, NumericDomain.BOUNDED),
            "ts_cov": (SemanticType.SIGNED_VALUE, NumericDomain.SIGNED),
            "delta": (SemanticType.SIGNED_VALUE, NumericDomain.SIGNED),
        }.get(name, (source.semantic_type, source.numeric_domain))
        return _with_semantic(source, semantic, domain)

    if spec.category == "cross_section":
        source = children[0]
        if not (source.is_daily_industry or source.is_monthly_industry):
            raise GeneticTypeError(f"{name} requires an industry panel")
        semantic, domain = {
            "cs_rank": (SemanticType.RANK_VALUE, NumericDomain.BOUNDED),
            "cs_signed_rank": (SemanticType.RANK_VALUE, NumericDomain.BOUNDED),
            "cs_zscore": (SemanticType.ZSCORE_VALUE, NumericDomain.SIGNED),
            "cs_demean": (SemanticType.SIGNED_VALUE, NumericDomain.SIGNED),
            "cs_winsorize": (source.semantic_type, source.numeric_domain),
        }[name]
        return ValueType(
            Frequency.MONTHLY,
            CrossSectionScope.INDUSTRY,
            semantic,
            domain,
            source.pit_status,
        )

    industry, state = children
    if not industry.is_daily_industry or not state.is_daily_global:
        raise GeneticTypeError(
            f"{name} requires DailyIndustryPanel then DailyGlobalSeries"
        )
    if state.semantic_type is not SemanticType.GLOBAL_STATE:
        raise GeneticTypeError(f"{name} second input must be a registered GlobalState")
    if name == "state_gate" and state.numeric_domain is not NumericDomain.BOOLEAN:
        raise GeneticTypeError(
            "state_gate requires a pre-registered boolean GlobalState"
        )
    return industry


def _require_panel(value: ValueType, name: str) -> None:
    if value.is_scalar:
        raise GeneticTypeError(f"{name} does not accept a scalar root")


def _broadcast_panel(left: ValueType, right: ValueType, name: str) -> ValueType:
    if left.is_scalar and right.is_scalar:
        raise GeneticTypeError(f"{name} must produce a panel, not a scalar")
    if left.is_scalar:
        return right
    if right.is_scalar:
        return left
    if (
        left.frequency is not right.frequency
        or left.cross_section_scope is not right.cross_section_scope
    ):
        raise GeneticTypeError(f"{name} cannot mix frequency or cross-section scope")
    return left


def _require_add_compatible(left: ValueType, right: ValueType, name: str) -> None:
    if left.is_scalar or right.is_scalar:
        panel = right if left.is_scalar else left
        if panel.semantic_type not in _DIMENSIONLESS:
            raise GeneticTypeError(f"{name} cannot add a scalar to dimensional data")
        return
    if left.semantic_type == right.semantic_type:
        return
    if left.semantic_type in _DIMENSIONLESS and right.semantic_type in _DIMENSIONLESS:
        return
    raise GeneticTypeError(f"{name} requires compatible semantics")


def _with_semantic(
    source: ValueType,
    semantic: SemanticType,
    domain: NumericDomain,
) -> ValueType:
    return ValueType(
        source.frequency,
        source.cross_section_scope,
        semantic,
        domain,
        source.pit_status,
    )


__all__ = [
    "ALLOWED_CONSTANTS",
    "GeneticTypeError",
    "OPERATOR_REGISTRY",
    "OPERATOR_REGISTRY_VERSION",
    "OperatorSpec",
    "WINDOWS",
    "infer_output_type",
]
