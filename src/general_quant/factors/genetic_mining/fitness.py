"""Walk-forward gates and lexicographic fitness for monthly industry factors."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .evaluator import VectorizedEvaluator
from .panel import PanelSnapshot
from .syntax import AstNode


@dataclass(frozen=True)
class NumericGateConfig:
    finite_ratio_min: float = 0.99
    coverage_min: float = 0.90
    min_industries_per_month: int = 24
    valid_month_ratio_min: float = 0.95
    min_unique_values_per_month: int = 8
    extreme_value_ratio_max: float = 0.01
    extreme_value_threshold: float = 1e12


@dataclass(frozen=True)
class FoldSpec:
    fold_id: str
    calibration_start: str
    calibration_end: str
    validation_start: str
    validation_end: str
    embargo_months: int = 1


DEFAULT_FOLDS = (
    FoldSpec("fold_1", "2010-01-01", "2016-12-31", "2017-01-01", "2019-12-31"),
    FoldSpec("fold_2", "2010-01-01", "2019-12-31", "2020-01-01", "2022-12-31"),
    FoldSpec("fold_3", "2010-01-01", "2022-12-31", "2023-01-01", "2024-12-31"),
)


@dataclass(frozen=True)
class FitnessTuple:
    valid: bool
    robust_ic: float
    median_fold_icir: float
    positive_month_ratio: float
    incremental_ic: float
    novelty: float
    negative_complexity: float

    def better_than(
        self, other: "FitnessTuple", *, robust_tolerance: float = 0.0025
    ) -> bool:
        if self.valid != other.valid:
            return self.valid
        if not self.valid:
            return False
        if abs(self.robust_ic - other.robust_ic) >= robust_tolerance:
            return self.robust_ic > other.robust_ic
        return (
            self.median_fold_icir,
            self.positive_month_ratio,
            self.incremental_ic,
            self.novelty,
            self.negative_complexity,
        ) > (
            other.median_fold_icir,
            other.positive_month_ratio,
            other.incremental_ic,
            other.novelty,
            other.negative_complexity,
        )


@dataclass(frozen=True)
class FactorFitness:
    expression_hash: str
    valid: bool
    failure_code: str | None
    direction: float
    direction_period: str
    direction_ic: float
    direction_confidence: float
    finite_ratio: float
    coverage_mean: float
    coverage_min: float
    valid_month_ratio: float
    valid_months: int
    raw_rank_ic_mean: float
    raw_rank_ic_ir: float
    oriented_rank_ic_mean: float
    oriented_rank_ic_ir: float
    robust_ic: float
    median_fold_icir: float
    positive_month_ratio: float
    incremental_rank_ic: float
    incremental_ic_status: str
    novelty: float
    max_corr_archive: float
    max_corr_active_library: float
    active_library_status: str
    risk_exposure_status: str
    rank_turnover: float
    top5_relative_return: float
    top5_minus_bottom5: float
    top5_hit_ratio: float
    top5_turnover: float
    complexity: float
    node_count: int
    depth: int
    phenotype_hash: str
    fold_metrics: tuple[dict[str, float | str], ...]
    monthly_ic: np.ndarray
    fitness: FitnessTuple

    def as_record(self) -> dict[str, object]:
        row = dict(self.__dict__)
        row.pop("monthly_ic")
        row.pop("fitness")
        row.update(
            {
                "fitness_valid": bool(self.fitness.valid),
                "fitness_robust_ic": self.fitness.robust_ic,
                "fitness_median_fold_icir": self.fitness.median_fold_icir,
                "fitness_positive_month_ratio": self.fitness.positive_month_ratio,
                "fitness_incremental_ic": self.fitness.incremental_ic,
                "fitness_novelty": self.fitness.novelty,
                "fitness_negative_complexity": self.fitness.negative_complexity,
            }
        )
        row["fold_metrics"] = list(self.fold_metrics)
        return row


@dataclass(frozen=True)
class FastEvaluation:
    expression_hash: str
    valid: bool
    failure_code: str | None
    direction: float
    oriented_rank_ic_mean: float
    positive_month_ratio: float
    coverage_mean: float
    valid_month_ratio: float
    rank_turnover: float
    complexity: float
    phenotype_hash: str

    @property
    def sort_key(self) -> tuple[float, ...]:
        return (
            float(self.valid),
            _finite_or(self.oriented_rank_ic_mean, -np.inf),
            _finite_or(self.positive_month_ratio, -np.inf),
            self.coverage_mean,
            -self.complexity,
        )


def evaluate_fast_batch(
    *,
    expressions: Sequence[AstNode],
    values: np.ndarray,
    snapshot: PanelSnapshot,
    evaluator: VectorizedEvaluator,
    folds: Sequence[FoldSpec] = DEFAULT_FOLDS,
    gates: NumericGateConfig = NumericGateConfig(),
) -> tuple[FastEvaluation, ...]:
    factors = np.asarray(values, dtype=np.float32)
    eligible = np.broadcast_to(snapshot.eligibility[None, :, :], factors.shape)
    finite = eligible & np.isfinite(factors)
    eligible_count = eligible.sum(axis=-1)
    finite_count = finite.sum(axis=-1)
    coverage = np.divide(
        finite_count,
        eligible_count,
        out=np.zeros(finite_count.shape, dtype=float),
        where=eligible_count > 0,
    )
    finite_ratio = finite.sum(axis=(1, 2)) / np.maximum(eligible.sum(axis=(1, 2)), 1)
    unique_count = _unique_count(factors, finite)
    valid_month = (
        (finite_count >= gates.min_industries_per_month)
        & (coverage >= gates.coverage_min)
        & (unique_count >= gates.min_unique_values_per_month)
    )
    valid_month_ratio = valid_month.sum(axis=1) / np.maximum(
        (eligible_count > 0).sum(axis=1), 1
    )
    extreme_ratio = (finite & (np.abs(factors) > gates.extreme_value_threshold)).sum(
        axis=(1, 2)
    ) / np.maximum(finite.sum(axis=(1, 2)), 1)
    raw_ic = evaluator.rank_ic(
        factors, minimum_industries=gates.min_industries_per_month
    )
    raw_ic = np.where(valid_month, raw_ic, np.nan)
    ranks = rankdata(
        np.where(finite, factors, np.nan), axis=-1, method="average", nan_policy="omit"
    )
    turnover = _rank_turnover(ranks)
    dates = pd.DatetimeIndex(snapshot.signal_dates)
    validation_segments: list[np.ndarray] = []
    latest_direction = np.ones(factors.shape[0], dtype=float)
    for fold in folds:
        calibration, validation = _fold_masks(dates, snapshot.return_available_at, fold)
        direction_ic = _axis_nanmean(raw_ic[:, calibration], axis=1)
        direction = np.where(
            np.isfinite(direction_ic) & (direction_ic < 0.0), -1.0, 1.0
        )
        latest_direction = direction
        validation_segments.append(raw_ic[:, validation] * direction[:, None])
    oriented = (
        np.concatenate(validation_segments, axis=1)
        if validation_segments
        else np.empty((len(expressions), 0))
    )
    outputs = []
    for index, expression in enumerate(expressions):
        failure = _failure_code(
            finite_ratio[index], valid_month_ratio[index], extreme_ratio[index], gates
        )
        oriented_mean = _nanmean(oriented[index])
        outputs.append(
            FastEvaluation(
                expression_hash=expression.structural_hash,
                valid=failure is None and np.isfinite(oriented_mean),
                failure_code=failure
                if failure is not None
                else (
                    None if np.isfinite(oriented_mean) else "insufficient_fold_evidence"
                ),
                direction=float(latest_direction[index]),
                oriented_rank_ic_mean=oriented_mean,
                positive_month_ratio=_positive_ratio(oriented[index]),
                coverage_mean=float(np.mean(coverage[index])),
                valid_month_ratio=float(valid_month_ratio[index]),
                rank_turnover=float(turnover[index]),
                complexity=expression.complexity,
                phenotype_hash=_phenotype_hash(ranks[index]),
            )
        )
    return tuple(outputs)


def evaluate_fitness_batch(
    *,
    expressions: Sequence[AstNode],
    values: np.ndarray,
    snapshot: PanelSnapshot,
    evaluator: VectorizedEvaluator,
    folds: Sequence[FoldSpec] = DEFAULT_FOLDS,
    gates: NumericGateConfig = NumericGateConfig(),
    archive_values: np.ndarray | None = None,
) -> tuple[FactorFitness, ...]:
    factors = np.asarray(values, dtype=np.float32)
    batch_size, month_count, _ = factors.shape
    eligible = np.broadcast_to(snapshot.eligibility[None, :, :], factors.shape)
    finite = eligible & np.isfinite(factors)
    eligible_count = eligible.sum(axis=-1)
    finite_count = finite.sum(axis=-1)
    coverage = np.divide(
        finite_count,
        eligible_count,
        out=np.zeros((batch_size, month_count), dtype=float),
        where=eligible_count > 0,
    )
    finite_ratio = finite.sum(axis=(1, 2)) / np.maximum(eligible.sum(axis=(1, 2)), 1)
    unique_count = _unique_count(factors, finite)
    valid_month = (
        (finite_count >= gates.min_industries_per_month)
        & (coverage >= gates.coverage_min)
        & (unique_count >= gates.min_unique_values_per_month)
    )
    valid_month_ratio = valid_month.sum(axis=1) / np.maximum(
        (eligible_count > 0).sum(axis=1), 1
    )
    extreme_ratio = (finite & (np.abs(factors) > gates.extreme_value_threshold)).sum(
        axis=(1, 2)
    ) / np.maximum(finite.sum(axis=(1, 2)), 1)

    raw_ic = evaluator.rank_ic(
        factors, minimum_industries=gates.min_industries_per_month
    )
    raw_ic = np.where(valid_month, raw_ic, np.nan)
    factor_ranks = rankdata(
        np.where(finite, factors, np.nan), axis=-1, method="average", nan_policy="omit"
    )
    rank_turnover = _rank_turnover(factor_ranks)
    phenotype_hashes = tuple(_phenotype_hash(row) for row in factor_ranks)
    max_corr_archive = _max_archive_correlation(factor_ranks, archive_values)

    dates = pd.DatetimeIndex(snapshot.signal_dates)
    outputs: list[FactorFitness] = []
    for index, expression in enumerate(expressions):
        failure = _failure_code(
            finite_ratio[index], valid_month_ratio[index], extreme_ratio[index], gates
        )
        fold_rows: list[dict[str, float | str]] = []
        oriented_segments: list[np.ndarray] = []
        raw_segments: list[np.ndarray] = []
        oriented_values = np.full(
            (month_count, factors.shape[-1]), np.nan, dtype=np.float32
        )
        latest_direction = 1.0
        latest_direction_ic = np.nan
        latest_period = "unavailable"
        for fold in folds:
            calibration, validation = _fold_masks(
                dates, snapshot.return_available_at, fold
            )
            calibration_ic = raw_ic[index, calibration]
            direction_ic = _nanmean(calibration_ic)
            direction = (
                1.0 if not np.isfinite(direction_ic) or direction_ic >= 0.0 else -1.0
            )
            validation_ic = raw_ic[index, validation]
            oriented_ic = validation_ic * direction
            oriented_values[validation] = factors[index, validation] * direction
            raw_segments.append(validation_ic)
            oriented_segments.append(oriented_ic)
            latest_direction = direction
            latest_direction_ic = direction_ic
            latest_period = f"{fold.calibration_start}:{fold.calibration_end}"
            fold_rows.append(
                {
                    "fold_id": fold.fold_id,
                    "direction": direction,
                    "direction_ic": direction_ic,
                    "raw_ic_mean": _nanmean(validation_ic),
                    "oriented_ic_mean": _nanmean(oriented_ic),
                    "oriented_icir": _icir(oriented_ic),
                    "positive_month_ratio": _positive_ratio(oriented_ic),
                    "valid_months": int(np.isfinite(oriented_ic).sum()),
                }
            )

        raw_oos = (
            np.concatenate(raw_segments)
            if raw_segments
            else np.asarray([], dtype=float)
        )
        oriented_oos = (
            np.concatenate(oriented_segments)
            if oriented_segments
            else np.asarray([], dtype=float)
        )
        fold_ic = np.asarray(
            [row["oriented_ic_mean"] for row in fold_rows], dtype=float
        )
        fold_icir = np.asarray([row["oriented_icir"] for row in fold_rows], dtype=float)
        robust_ic = _nanmedian(fold_ic) - 0.5 * _nanmedian(
            np.abs(fold_ic - _nanmedian(fold_ic))
        )
        portfolio = _portfolio_metrics(
            oriented_values, snapshot.forward_returns, snapshot.eligibility
        )
        novelty = (
            1.0 - max_corr_archive[index]
            if np.isfinite(max_corr_archive[index])
            else 1.0
        )
        incremental = np.nan
        valid = failure is None and np.isfinite(robust_ic)
        fit = FitnessTuple(
            valid=valid,
            robust_ic=robust_ic if valid else -np.inf,
            median_fold_icir=_nanmedian(fold_icir) if valid else -np.inf,
            positive_month_ratio=_positive_ratio(oriented_oos) if valid else 0.0,
            incremental_ic=0.0 if valid else -np.inf,
            novelty=novelty,
            negative_complexity=-expression.complexity,
        )
        outputs.append(
            FactorFitness(
                expression_hash=expression.structural_hash,
                valid=valid,
                failure_code=failure
                if failure is not None
                else (None if valid else "insufficient_fold_evidence"),
                direction=latest_direction,
                direction_period=latest_period,
                direction_ic=latest_direction_ic,
                direction_confidence=abs(latest_direction_ic)
                if np.isfinite(latest_direction_ic)
                else 0.0,
                finite_ratio=float(finite_ratio[index]),
                coverage_mean=float(np.mean(coverage[index])),
                coverage_min=float(np.min(coverage[index])),
                valid_month_ratio=float(valid_month_ratio[index]),
                valid_months=int(valid_month[index].sum()),
                raw_rank_ic_mean=_nanmean(raw_oos),
                raw_rank_ic_ir=_icir(raw_oos),
                oriented_rank_ic_mean=_nanmean(oriented_oos),
                oriented_rank_ic_ir=_icir(oriented_oos),
                robust_ic=robust_ic,
                median_fold_icir=_nanmedian(fold_icir),
                positive_month_ratio=_positive_ratio(oriented_oos),
                incremental_rank_ic=incremental,
                incremental_ic_status="unavailable_active_library_withdrawn",
                novelty=novelty,
                max_corr_archive=float(max_corr_archive[index]),
                max_corr_active_library=np.nan,
                active_library_status="withdrawn_quality_failure",
                risk_exposure_status="not_run_public_risk_enrichment_required",
                rank_turnover=float(rank_turnover[index]),
                top5_relative_return=portfolio["top5_relative_return"],
                top5_minus_bottom5=portfolio["top5_minus_bottom5"],
                top5_hit_ratio=portfolio["top5_hit_ratio"],
                top5_turnover=portfolio["top5_turnover"],
                complexity=expression.complexity,
                node_count=expression.node_count,
                depth=expression.depth,
                phenotype_hash=phenotype_hashes[index],
                fold_metrics=tuple(fold_rows),
                monthly_ic=raw_ic[index].copy(),
                fitness=fit,
            )
        )
    return tuple(outputs)


def _fold_masks(
    dates: pd.DatetimeIndex,
    available_at: np.ndarray,
    fold: FoldSpec,
) -> tuple[np.ndarray, np.ndarray]:
    calibration_start = pd.Timestamp(fold.calibration_start)
    calibration_end = pd.Timestamp(fold.calibration_end)
    validation_start = pd.Timestamp(fold.validation_start)
    validation_end = pd.Timestamp(fold.validation_end)
    embargo_start = validation_start - pd.DateOffset(months=fold.embargo_months)
    available_ns = available_at.astype("datetime64[ns]").astype("int64")
    nat = np.iinfo(np.int64).min
    month_available_ns = np.max(
        np.where(available_ns == nat, nat, available_ns), axis=1
    )
    month_available = month_available_ns.astype("datetime64[ns]")
    calibration = (
        (dates >= calibration_start)
        & (dates <= calibration_end)
        & (dates < embargo_start)
        & (month_available < np.datetime64(validation_start, "ns"))
    )
    validation = (dates >= validation_start) & (dates <= validation_end)
    return np.asarray(calibration), np.asarray(validation)


def _failure_code(
    finite_ratio: float,
    valid_month_ratio: float,
    extreme_ratio: float,
    gates: NumericGateConfig,
) -> str | None:
    if finite_ratio < gates.finite_ratio_min:
        return "finite_ratio_below_minimum"
    if valid_month_ratio < gates.valid_month_ratio_min:
        return "valid_month_ratio_below_minimum"
    if extreme_ratio > gates.extreme_value_ratio_max:
        return "extreme_value_ratio_above_maximum"
    return None


def _unique_count(values: np.ndarray, finite: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.where(finite, values, np.inf), axis=-1)
    count = finite.sum(axis=-1)
    changes = np.isfinite(ordered[..., 1:]) & (ordered[..., 1:] != ordered[..., :-1])
    return (count > 0).astype(int) + changes.sum(axis=-1)


def _rank_turnover(ranks: np.ndarray) -> np.ndarray:
    left = ranks[:, :-1, :]
    right = ranks[:, 1:, :]
    mask = np.isfinite(left) & np.isfinite(right)
    count = mask.sum(axis=-1)
    left_mean = np.sum(np.where(mask, left, 0.0), axis=-1) / np.maximum(count, 1)
    right_mean = np.sum(np.where(mask, right, 0.0), axis=-1) / np.maximum(count, 1)
    lc = np.where(mask, left - left_mean[..., None], 0.0)
    rc = np.where(mask, right - right_mean[..., None], 0.0)
    denominator = np.sqrt(np.sum(lc**2, axis=-1) * np.sum(rc**2, axis=-1))
    correlation = np.divide(
        np.sum(lc * rc, axis=-1),
        denominator,
        out=np.full(denominator.shape, np.nan),
        where=denominator > 0,
    )
    turnover = 1.0 - correlation
    finite = np.isfinite(turnover)
    return np.divide(
        np.sum(np.where(finite, turnover, 0.0), axis=1),
        finite.sum(axis=1),
        out=np.full(turnover.shape[0], np.nan),
        where=finite.sum(axis=1) > 0,
    )


def _portfolio_metrics(
    oriented_values: np.ndarray,
    returns: np.ndarray,
    eligibility: np.ndarray,
) -> dict[str, float]:
    mask = eligibility & np.isfinite(oriented_values) & np.isfinite(returns)
    ranks = rankdata(
        np.where(mask, oriented_values, np.nan),
        axis=-1,
        method="average",
        nan_policy="omit",
    )
    count = mask.sum(axis=-1, keepdims=True)
    top = mask & (ranks > np.maximum(count - 5, 0))
    bottom = mask & (ranks <= 5)
    top_return = np.divide(
        np.sum(np.where(top, returns, 0.0), axis=-1),
        top.sum(axis=-1),
        out=np.full(returns.shape[0], np.nan),
        where=top.sum(axis=-1) > 0,
    )
    bottom_return = np.divide(
        np.sum(np.where(bottom, returns, 0.0), axis=-1),
        bottom.sum(axis=-1),
        out=np.full(returns.shape[0], np.nan),
        where=bottom.sum(axis=-1) > 0,
    )
    benchmark = np.divide(
        np.sum(np.where(mask, returns, 0.0), axis=-1),
        mask.sum(axis=-1),
        out=np.full(returns.shape[0], np.nan),
        where=mask.sum(axis=-1) > 0,
    )
    overlap = (top[1:] & top[:-1]).sum(axis=-1)
    top_turnover = 1.0 - overlap / np.maximum(top[1:].sum(axis=-1), 1)
    spread = top_return - bottom_return
    return {
        "top5_relative_return": _nanmean(top_return - benchmark),
        "top5_minus_bottom5": _nanmean(spread),
        "top5_hit_ratio": _positive_ratio(spread),
        "top5_turnover": _nanmean(top_turnover),
    }


def _max_archive_correlation(
    ranks: np.ndarray,
    archive_values: np.ndarray | None,
) -> np.ndarray:
    if archive_values is None or np.asarray(archive_values).size == 0:
        return np.full(ranks.shape[0], np.nan)
    archive = np.asarray(archive_values, dtype=float)
    if archive.ndim == 2:
        archive = archive[None, :, :]
    archive_rank = rankdata(archive, axis=-1, method="average", nan_policy="omit")
    output = np.full(ranks.shape[0], np.nan)
    for index, candidate in enumerate(ranks):
        correlations = [_flat_correlation(candidate, row) for row in archive_rank]
        finite = [abs(value) for value in correlations if np.isfinite(value)]
        output[index] = max(finite) if finite else np.nan
    return output


def _flat_correlation(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 8:
        return np.nan
    return float(np.corrcoef(left[mask], right[mask])[0, 1])


def _phenotype_hash(ranks: np.ndarray) -> str:
    normalized = np.nan_to_num(ranks, nan=-9999.0).astype(np.float32, copy=False)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def _icir(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) < 2:
        return np.nan
    std = finite.std(ddof=1)
    return float(finite.mean() / std * np.sqrt(12.0)) if std > 0 else np.nan


def _positive_ratio(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float((finite > 0).mean()) if len(finite) else np.nan


def _nanmean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if len(finite) else np.nan


def _nanmedian(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.median(finite)) if len(finite) else np.nan


def _axis_nanmean(values: np.ndarray, *, axis: int) -> np.ndarray:
    finite = np.isfinite(values)
    return np.divide(
        np.sum(np.where(finite, values, 0.0), axis=axis),
        finite.sum(axis=axis),
        out=np.full(values.shape[0], np.nan),
        where=finite.sum(axis=axis) > 0,
    )


def _finite_or(value: float, default: float) -> float:
    return float(value) if np.isfinite(value) else default


__all__ = [
    "DEFAULT_FOLDS",
    "FactorFitness",
    "FastEvaluation",
    "FitnessTuple",
    "FoldSpec",
    "NumericGateConfig",
    "evaluate_fitness_batch",
    "evaluate_fast_batch",
]
