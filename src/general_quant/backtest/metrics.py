from __future__ import annotations

import numpy as np
import pandas as pd


def annual_return(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Annualized compounded return."""
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.empty:
        return np.nan
    return float((1.0 + r).prod() ** (periods_per_year / len(r)) - 1.0)


def annual_vol(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Annualized volatility."""
    r = pd.to_numeric(returns, errors="coerce").dropna()
    return float(r.std(ddof=0) * np.sqrt(periods_per_year)) if len(r) else np.nan


def sharpe(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Annualized Sharpe ratio with zero risk-free rate."""
    vol = annual_vol(returns, periods_per_year)
    return (
        annual_return(returns, periods_per_year) / vol
        if pd.notna(vol) and vol != 0
        else np.nan
    )


def max_drawdown(nav: pd.Series) -> float:
    """Maximum drawdown from a net asset value series."""
    n = pd.to_numeric(nav, errors="coerce").dropna()
    if n.empty:
        return np.nan
    return float((n / n.cummax() - 1.0).min())


def downside_vol(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Annualized downside volatility."""
    r = pd.to_numeric(returns, errors="coerce").dropna()
    neg = r[r < 0]
    return float(neg.std(ddof=0) * np.sqrt(periods_per_year)) if len(neg) else np.nan


def sortino(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Sortino ratio with zero target return."""
    dv = downside_vol(returns, periods_per_year)
    return (
        annual_return(returns, periods_per_year) / dv
        if pd.notna(dv) and dv != 0
        else np.nan
    )


def information_ratio(
    strategy: pd.Series, benchmark: pd.Series, periods_per_year: int = 12
) -> float:
    """Annualized information ratio versus benchmark."""
    active = pd.to_numeric(strategy, errors="coerce") - pd.to_numeric(
        benchmark, errors="coerce"
    )
    tracking = active.std(ddof=0) * np.sqrt(periods_per_year)
    return (
        float(active.mean() * periods_per_year / tracking)
        if pd.notna(tracking) and tracking != 0
        else np.nan
    )


def portfolio_metrics(
    nav: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    turnover: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute portfolio metrics requested by the framework."""
    strategy = monthly_returns.get("strategy_return", pd.Series(dtype=float))
    benchmark = monthly_returns.get("benchmark_return", pd.Series(dtype=float))
    excess = strategy - benchmark
    nav_series = nav.get("nav", pd.Series(dtype=float))
    yearly = monthly_returns.copy()
    if not yearly.empty:
        yearly["year"] = pd.to_datetime(yearly["period_end"]).dt.year
        yearly_ret = yearly.groupby("year")["strategy_return"].apply(
            lambda s: (1 + s).prod() - 1
        )
    else:
        yearly_ret = pd.Series(dtype=float)
    mdd = max_drawdown(nav_series)
    ann = annual_return(strategy)
    values = {
        "annual_return": ann,
        "annual_vol": annual_vol(strategy),
        "sharpe": sharpe(strategy),
        "max_drawdown": mdd,
        "calmar": ann / abs(mdd)
        if pd.notna(ann) and pd.notna(mdd) and mdd != 0
        else np.nan,
        "monthly_win_rate": float((strategy > 0).mean()) if len(strategy) else np.nan,
        "average_monthly_return": float(strategy.mean()) if len(strategy) else np.nan,
        "monthly_return_std": float(strategy.std(ddof=0)) if len(strategy) else np.nan,
        "information_ratio": information_ratio(strategy, benchmark),
        "excess_annual_return": annual_return(excess),
        "downside_vol": downside_vol(strategy),
        "sortino": sortino(strategy),
        "average_turnover": float(turnover["turnover"].mean())
        if turnover is not None and not turnover.empty
        else np.nan,
        "total_turnover": float(turnover["turnover"].sum())
        if turnover is not None and not turnover.empty
        else np.nan,
        "total_transaction_cost": float(
            monthly_returns.get("cost", pd.Series(dtype=float)).sum()
        ),
        "best_month": float(strategy.max()) if len(strategy) else np.nan,
        "worst_month": float(strategy.min()) if len(strategy) else np.nan,
        "best_year": float(yearly_ret.max()) if len(yearly_ret) else np.nan,
        "worst_year": float(yearly_ret.min()) if len(yearly_ret) else np.nan,
    }
    return pd.DataFrame({"metric": list(values.keys()), "value": list(values.values())})


def factor_metrics(
    factor_ic: pd.Series,
    factor_values: pd.Series,
    target: pd.Series,
    top_bottom_return: float = np.nan,
    group_monotonicity_score: float = np.nan,
    turnover_proxy: float = np.nan,
) -> dict[str, float]:
    """Compute factor-level metrics."""
    ic = pd.to_numeric(factor_ic, errors="coerce").dropna()
    coverage = (
        float(
            pd.concat([factor_values, target], axis=1).dropna().shape[0]
            / len(factor_values)
        )
        if len(factor_values)
        else np.nan
    )
    return {
        "rank_ic_mean": float(ic.mean()) if len(ic) else np.nan,
        "rank_ic_std": float(ic.std(ddof=0)) if len(ic) else np.nan,
        "rank_icir": float(ic.mean() / ic.std(ddof=0))
        if len(ic) and ic.std(ddof=0)
        else np.nan,
        "rank_ic_positive_ratio": float((ic > 0).mean()) if len(ic) else np.nan,
        "top_bottom_return": top_bottom_return,
        "group_monotonicity_score": group_monotonicity_score,
        "factor_coverage": coverage,
        "factor_missing_ratio": 1.0 - coverage if pd.notna(coverage) else np.nan,
        "factor_turnover_proxy": turnover_proxy,
    }
