"""Type vocabulary for the industry-factor genetic expression graph."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class Frequency(str, Enum):
    DAILY = "daily"
    MONTHLY = "monthly"
    SCALAR = "scalar"


class CrossSectionScope(str, Enum):
    INDUSTRY = "industry"
    GLOBAL = "global"
    SCALAR = "scalar"


class SemanticType(str, Enum):
    PRICE_LEVEL = "price_level"
    RETURN = "return"
    GROWTH_RATE = "growth_rate"
    VOLUME = "volume"
    AMOUNT = "amount"
    TURNOVER = "turnover"
    VOLATILITY = "volatility"
    FUNDAMENTAL_STOCK = "fundamental_stock"
    FUNDAMENTAL_FLOW = "fundamental_flow"
    FUNDAMENTAL_RATIO = "fundamental_ratio"
    VALUATION_RATIO = "valuation_ratio"
    GENERIC_RATIO = "generic_ratio"
    RANK_VALUE = "rank_value"
    ZSCORE_VALUE = "zscore_value"
    BOUNDED_VALUE = "bounded_value"
    POSITIVE_VALUE = "positive_value"
    SIGNED_VALUE = "signed_value"
    GLOBAL_STATE = "global_state"
    EVENT_AGE = "event_age"
    COVERAGE_RATIO = "coverage_ratio"
    WINDOW_DAYS = "window_days"


class NumericDomain(str, Enum):
    POSITIVE = "positive"
    NON_NEGATIVE = "non_negative"
    SIGNED = "signed"
    BOUNDED = "bounded"
    BOOLEAN = "boolean"
    INTEGER = "integer"


class PITStatus(str, Enum):
    ROLLING_PAST_ONLY = "rolling_past_only"
    POINT_IN_TIME = "point_in_time"
    GLOBAL_POINT_IN_TIME = "global_point_in_time"
    STATIC_CONSTANT = "static_constant"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class ValueType:
    frequency: Frequency
    cross_section_scope: CrossSectionScope
    semantic_type: SemanticType
    numeric_domain: NumericDomain
    pit_status: PITStatus

    @property
    def is_daily_industry(self) -> bool:
        return (
            self.frequency is Frequency.DAILY
            and self.cross_section_scope is CrossSectionScope.INDUSTRY
        )

    @property
    def is_monthly_industry(self) -> bool:
        return (
            self.frequency is Frequency.MONTHLY
            and self.cross_section_scope is CrossSectionScope.INDUSTRY
        )

    @property
    def is_daily_global(self) -> bool:
        return (
            self.frequency is Frequency.DAILY
            and self.cross_section_scope is CrossSectionScope.GLOBAL
        )

    @property
    def is_scalar(self) -> bool:
        return self.cross_section_scope is CrossSectionScope.SCALAR

    def to_dict(self) -> dict[str, str]:
        return {
            "frequency": self.frequency.value,
            "cross_section_scope": self.cross_section_scope.value,
            "semantic_type": self.semantic_type.value,
            "numeric_domain": self.numeric_domain.value,
            "pit_status": self.pit_status.value,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ValueType":
        return cls(
            frequency=Frequency(value["frequency"]),
            cross_section_scope=CrossSectionScope(value["cross_section_scope"]),
            semantic_type=SemanticType(value["semantic_type"]),
            numeric_domain=NumericDomain(value["numeric_domain"]),
            pit_status=PITStatus(value["pit_status"]),
        )


SCALAR_TYPE = ValueType(
    Frequency.SCALAR,
    CrossSectionScope.SCALAR,
    SemanticType.GENERIC_RATIO,
    NumericDomain.SIGNED,
    PITStatus.STATIC_CONSTANT,
)

WINDOW_DAYS_TYPE = ValueType(
    Frequency.SCALAR,
    CrossSectionScope.SCALAR,
    SemanticType.WINDOW_DAYS,
    NumericDomain.INTEGER,
    PITStatus.STATIC_CONSTANT,
)


__all__ = [
    "CrossSectionScope",
    "Frequency",
    "NumericDomain",
    "PITStatus",
    "SCALAR_TYPE",
    "SemanticType",
    "ValueType",
    "WINDOW_DAYS_TYPE",
]
