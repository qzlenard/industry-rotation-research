"""Transaction-cost contracts and deterministic linear implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class TransactionCostModelPort(Protocol):
    """Price executed risky-asset trades without changing the execution ledger."""

    def calculate(self, trades: pd.DataFrame) -> tuple[float, pd.DataFrame]: ...


@dataclass(frozen=True)
class LinearTransactionCostModel:
    """Apply separate proportional costs to purchases and sales."""

    buy_bps: float = 10.0
    sell_bps: float = 10.0
    model_version: str = "linear_one_way_v1"

    def __post_init__(self) -> None:
        if self.buy_bps < 0 or self.sell_bps < 0:
            raise ValueError("transaction-cost rates cannot be negative")

    def calculate(self, trades: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        if "executed_trade_weight" not in trades:
            raise ValueError("trades require executed_trade_weight")
        detail = trades.copy()
        weights = pd.to_numeric(detail["executed_trade_weight"], errors="coerce")
        if weights.isna().any():
            raise ValueError("executed_trade_weight must be numeric")
        detail["buy_weight"] = weights.clip(lower=0.0)
        detail["sell_weight"] = (-weights).clip(lower=0.0)
        detail["buy_cost"] = detail["buy_weight"] * float(self.buy_bps) / 10000.0
        detail["sell_cost"] = detail["sell_weight"] * float(self.sell_bps) / 10000.0
        detail["transaction_cost"] = detail["buy_cost"] + detail["sell_cost"]
        detail["cost_model_version"] = self.model_version
        return float(detail["transaction_cost"].sum()), detail


__all__ = ["LinearTransactionCostModel", "TransactionCostModelPort"]
