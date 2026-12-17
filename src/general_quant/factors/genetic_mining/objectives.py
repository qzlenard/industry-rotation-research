"""Task-neutral objective measurements for genetic factor candidates.

The search grammar and evaluator produce candidate values.  This module only
maps those values and an explicitly supplied target into measurements.  It
contains no industry-specific data loading, run paths, search policy, or
portfolio accounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ObjectiveFamily = Literal[
    "rank_ic",
    "hard_topk",
    "soft_topk",
    "soft_topk_rank",
    "excess_rank_ndcg",
]


@dataclass(frozen=True)
class ObjectiveSpec:
    objective_id: str
    family: ObjectiveFamily
    target_id: str
    top_k: int = 5
    soft_weights: tuple[float, ...] = ()
    aggregation: str = "mean_valid_month"

    def __post_init__(self) -> None:
        if not self.objective_id or not self.target_id:
            raise ValueError("objective_id and target_id are required")
        if (
            self.family
            in {
                "hard_topk",
                "soft_topk",
                "soft_topk_rank",
                "excess_rank_ndcg",
            }
            and self.top_k < 1
        ):
            raise ValueError("top_k must be positive")
        if self.family in {"soft_topk", "soft_topk_rank"}:
            weights = np.asarray(self.soft_weights, dtype=float)
            if len(weights) < 2 or not np.isfinite(weights).all():
                raise ValueError(f"{self.family} requires finite rank weights")
            if np.any(weights <= 0) or np.any(np.diff(weights) >= 0):
                raise ValueError(
                    f"{self.family} weights must be positive and strictly decreasing"
                )


@dataclass(frozen=True)
class NumericMeasurementGate:
    finite_ratio_min: float = 0.90
    coverage_min: float = 0.90
    minimum_entities: int = 24
    valid_month_ratio_min: float = 0.90
    minimum_unique_values: int = 8
    extreme_value_ratio_max: float = 0.01
    extreme_value_threshold: float = 1.0e12


@dataclass(frozen=True)
class ObjectiveBatch:
    summary: pd.DataFrame
    monthly_score: np.ndarray
    direction: np.ndarray
    valid_month: np.ndarray
    audit: Mapping[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class CapabilityBatch:
    summary: pd.DataFrame
    monthly: Mapping[str, np.ndarray]
    topk_membership: np.ndarray


def rank_weights(
    entity_count: int,
    *,
    effective_k: float,
    family: Literal["exponential", "discounted"] = "exponential",
) -> tuple[np.ndarray, float]:
    """Derive monotone weights from concentration, never from OOS outcomes."""

    if entity_count < 2:
        raise ValueError("entity_count must be at least two")
    if not 1.0 < float(effective_k) < float(entity_count):
        raise ValueError("effective_k must lie strictly between one and entity_count")

    def build(parameter: float) -> np.ndarray:
        ranks = np.arange(1, entity_count + 1, dtype=float)
        if family == "exponential":
            raw = np.exp(-(ranks - 1.0) / parameter)
        elif family == "discounted":
            raw = 1.0 / np.log2(ranks + parameter)
        else:  # pragma: no cover - Literal protects normal callers.
            raise ValueError(f"unsupported weighting family: {family}")
        return raw / raw.sum()

    low = 1.0e-6
    high = 1.0e6
    for _ in range(120):
        middle = (low + high) * 0.5
        weights = build(middle)
        concentration = 1.0 / float(np.square(weights).sum())
        if concentration < effective_k:
            low = middle
        else:
            high = middle
    parameter = (low + high) * 0.5
    weights = build(parameter)
    return weights, float(parameter)


def effective_k(weights: Sequence[float]) -> float:
    values = np.asarray(weights, dtype=float)
    values = values / values.sum()
    return 1.0 / float(np.square(values).sum())


def evaluate_objective_batch(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    *,
    calibration_mask: np.ndarray,
    validation_mask: np.ndarray,
    oos_mask: np.ndarray,
    spec: ObjectiveSpec,
    gates: NumericMeasurementGate = NumericMeasurementGate(),
    require_oos_for_valid: bool = True,
    fixed_direction: np.ndarray | None = None,
) -> ObjectiveBatch:
    """Measure one objective and freeze direction on calibration only.

    For tail objectives, direction is selected by comparing the two possible
    orientations on calibration data.  This avoids incorrectly assuming that
    reversing a hard/soft tail score is equivalent to multiplying its return
    by minus one.
    """

    factors, targets, eligible = _validate_arrays(values, target, eligibility)
    valid_month, diagnostics = _candidate_numeric_gate(factors, eligible, gates)
    plus, plus_audit = _monthly_metric_with_audit(
        factors, targets, eligible, spec, direction=1.0
    )
    minus, minus_audit = _monthly_metric_with_audit(
        factors, targets, eligible, spec, direction=-1.0
    )
    plus = np.where(valid_month, plus, np.nan)
    minus = np.where(valid_month, minus, np.nan)
    calibration_plus = _row_mean(plus[:, np.asarray(calibration_mask, dtype=bool)])
    calibration_minus = _row_mean(minus[:, np.asarray(calibration_mask, dtype=bool)])
    if fixed_direction is None:
        direction = np.where(
            np.isfinite(calibration_minus)
            & (~np.isfinite(calibration_plus) | (calibration_minus > calibration_plus)),
            -1.0,
            1.0,
        )
    else:
        direction = np.asarray(fixed_direction, dtype=float)
        if (
            direction.shape != (factors.shape[0],)
            or not np.isin(direction, (-1.0, 1.0)).all()
        ):
            raise ValueError(
                "fixed_direction must contain one +/-1 value per candidate"
            )
    monthly = np.where(direction[:, None] > 0, plus, minus)
    audit = {
        name: np.where(
            direction[:, None] > 0,
            np.asarray(plus_audit[name]),
            np.asarray(minus_audit[name]),
        )
        for name in plus_audit.keys() & minus_audit.keys()
    }
    calibration = _row_mean(monthly[:, np.asarray(calibration_mask, dtype=bool)])
    validation = _row_mean(monthly[:, np.asarray(validation_mask, dtype=bool)])
    oos = _row_mean(monthly[:, np.asarray(oos_mask, dtype=bool)])
    oos_evidence = (
        np.isfinite(oos) if require_oos_for_valid else np.ones_like(oos, dtype=bool)
    )
    valid = (
        diagnostics["finite_ratio"].ge(gates.finite_ratio_min).to_numpy()
        & diagnostics["valid_month_ratio"].ge(gates.valid_month_ratio_min).to_numpy()
        & diagnostics["extreme_value_ratio"]
        .le(gates.extreme_value_ratio_max)
        .to_numpy()
        & np.isfinite(calibration)
        & np.isfinite(validation)
        & oos_evidence
    )
    summary = diagnostics.copy()
    summary["objective_id"] = spec.objective_id
    summary["objective_family"] = spec.family
    summary["target_id"] = spec.target_id
    summary["direction"] = direction
    summary["calibration_score"] = calibration
    summary["inner_score"] = validation
    summary["oos_objective_score"] = oos
    summary["calibration_valid_months"] = np.isfinite(
        monthly[:, np.asarray(calibration_mask, dtype=bool)]
    ).sum(axis=1)
    summary["inner_valid_months"] = np.isfinite(
        monthly[:, np.asarray(validation_mask, dtype=bool)]
    ).sum(axis=1)
    summary["oos_valid_months"] = np.isfinite(
        monthly[:, np.asarray(oos_mask, dtype=bool)]
    ).sum(axis=1)
    summary["measurement_valid"] = valid
    if "idcg_invalid" in audit:
        summary["idcg_invalid_months"] = np.asarray(
            audit["idcg_invalid"], dtype=bool
        ).sum(axis=1)
    summary["oos_required_for_validity"] = bool(require_oos_for_valid)
    summary["failure_code"] = np.where(
        valid,
        "",
        np.where(
            diagnostics["finite_ratio"].to_numpy() < gates.finite_ratio_min,
            "finite_ratio_below_minimum",
            np.where(
                diagnostics["valid_month_ratio"].to_numpy()
                < gates.valid_month_ratio_min,
                "valid_month_ratio_below_minimum",
                np.where(
                    diagnostics["extreme_value_ratio"].to_numpy()
                    > gates.extreme_value_ratio_max,
                    "extreme_value_ratio_above_maximum",
                    "insufficient_period_evidence",
                ),
            ),
        ),
    )
    return ObjectiveBatch(summary, monthly, direction, valid_month, audit)


def evaluate_capabilities_batch(
    values: np.ndarray,
    raw_target: np.ndarray,
    residual_target: np.ndarray,
    eligibility: np.ndarray,
    *,
    directions: np.ndarray,
    oos_mask: np.ndarray,
    top_k: int,
    soft_weights: Sequence[float],
    minimum_entities: int = 24,
) -> CapabilityBatch:
    """Return a common OOS capability vector under one frozen orientation."""

    factors, raw, eligible = _validate_arrays(values, raw_target, eligibility)
    residual = np.asarray(residual_target, dtype=float)
    if residual.shape != raw.shape:
        raise ValueError("raw_target and residual_target must have identical shapes")
    oriented = factors * np.asarray(directions, dtype=float)[:, None, None]
    raw_rank = _rank_ic(oriented, raw, eligible, minimum_entities)
    residual_rank = _rank_ic(oriented, residual, eligible, minimum_entities)
    raw_tail = _hard_topk(oriented, raw, eligible, top_k, minimum_entities)
    residual_tail = _hard_topk(oriented, residual, eligible, top_k, minimum_entities)
    residual_soft = _soft_topk(
        oriented,
        residual,
        eligible,
        np.asarray(soft_weights, dtype=float),
        minimum_entities,
    )
    residual_soft_rank, _f4_audit = _soft_topk_rank(
        oriented,
        residual,
        eligible,
        np.asarray(soft_weights, dtype=float),
        minimum_entities,
    )
    excess_ndcg, ndcg_audit = _excess_rank_ndcg(
        oriented,
        residual,
        eligible,
        top_k,
        minimum_entities,
    )
    selected = np.asarray(oos_mask, dtype=bool)
    monthly = {
        "raw_rank_ic": raw_rank,
        "raw_topk_spread": raw_tail["spread"],
        "residual_rank_ic": residual_rank,
        "residual_hard_topk_spread": residual_tail["spread"],
        "residual_softtopk": residual_soft,
        "residual_soft_return": residual_soft,
        "residual_softtopk_rank": residual_soft_rank,
        "raw_ndcg5": ndcg_audit["raw_ndcg5"],
        "random_ndcg5_baseline": ndcg_audit["random_ndcg5_baseline"],
        "excess_residual_rank_ndcg5": excess_ndcg,
        "longk_raw_return": raw_tail["long"],
        "longk_raw_excess": raw_tail["long"] - raw_tail["benchmark"],
        "longk_residual_return": residual_tail["long"],
    }
    summary = pd.DataFrame(
        {name: _row_mean(metric[:, selected]) for name, metric in monthly.items()}
    )
    membership = raw_tail["membership"][:, selected, :]
    summary["topk_turnover"] = _membership_turnover(membership)
    hard_cliff, soft_cliff = _boundary_cliffs(
        oriented[:, selected, :],
        residual[selected, :],
        eligible[:, selected, :],
        top_k=top_k,
        soft_weights=np.asarray(soft_weights, dtype=float),
        minimum_entities=minimum_entities,
    )
    summary["hard_topk_boundary_cliff"] = hard_cliff
    summary["soft_topk_boundary_cliff"] = soft_cliff
    summary["soft_to_hard_cliff_ratio"] = np.divide(
        soft_cliff,
        hard_cliff,
        out=np.full_like(soft_cliff, np.nan),
        where=hard_cliff > 0,
    )
    return CapabilityBatch(summary, monthly, membership)


def signal_risk_fingerprint(
    values: np.ndarray,
    exposures: np.ndarray,
    eligibility: np.ndarray,
    *,
    month_mask: np.ndarray,
    factor_names: Sequence[str],
    minimum_entities: int = 24,
) -> pd.DataFrame:
    """Summarize candidate signal beta/correlation to supplied PIT exposures."""

    factors = np.asarray(values, dtype=float)
    risk = np.asarray(exposures, dtype=float)
    eligible = np.asarray(eligibility, dtype=bool)
    if factors.ndim != 3 or risk.ndim != 3:
        raise ValueError(
            "values and exposures must be candidate/month/entity and month/entity/factor"
        )
    if factors.shape[1:] != eligible.shape or risk.shape[:2] != eligible.shape:
        raise ValueError("risk fingerprint array shapes do not align")
    if risk.shape[2] != len(tuple(factor_names)):
        raise ValueError("factor_names does not match exposure axis")
    selected = np.asarray(month_mask, dtype=bool)
    rows: list[dict[str, object]] = []
    for factor_index, factor_name in enumerate(factor_names):
        x = risk[selected, :, factor_index]
        y = factors[:, selected, :]
        mask = (
            eligible[selected][None, :, :] & np.isfinite(y) & np.isfinite(x)[None, :, :]
        )
        count = mask.sum(axis=-1)
        xm = np.divide(
            np.where(mask, x[None, :, :], 0.0).sum(axis=-1),
            count,
            out=np.full(count.shape, np.nan, dtype=float),
            where=count > 0,
        )
        ym = np.divide(
            np.where(mask, y, 0.0).sum(axis=-1),
            count,
            out=np.full(count.shape, np.nan, dtype=float),
            where=count > 0,
        )
        xc = np.where(mask, x[None, :, :] - xm[..., None], 0.0)
        yc = np.where(mask, y - ym[..., None], 0.0)
        covariance = np.sum(xc * yc, axis=-1)
        xvar = np.sum(np.square(xc), axis=-1)
        yvar = np.sum(np.square(yc), axis=-1)
        beta = np.divide(
            covariance,
            xvar,
            out=np.full(covariance.shape, np.nan),
            where=(count >= minimum_entities) & (xvar > 0),
        )
        correlation = np.divide(
            covariance,
            np.sqrt(xvar * yvar),
            out=np.full(covariance.shape, np.nan),
            where=(count >= minimum_entities) & (xvar > 0) & (yvar > 0),
        )
        for candidate_index in range(factors.shape[0]):
            finite_beta = beta[candidate_index, np.isfinite(beta[candidate_index])]
            finite_corr = correlation[
                candidate_index, np.isfinite(correlation[candidate_index])
            ]
            rows.append(
                {
                    "candidate_index": candidate_index,
                    "risk_factor": str(factor_name),
                    "mean_beta": float(finite_beta.mean())
                    if len(finite_beta)
                    else np.nan,
                    "mean_abs_beta": float(np.abs(finite_beta).mean())
                    if len(finite_beta)
                    else np.nan,
                    "mean_correlation": float(finite_corr.mean())
                    if len(finite_corr)
                    else np.nan,
                    "mean_abs_correlation": float(np.abs(finite_corr).mean())
                    if len(finite_corr)
                    else np.nan,
                    "valid_months": int(len(finite_corr)),
                }
            )
    return pd.DataFrame(rows)


def _validate_arrays(
    values: np.ndarray, target: np.ndarray, eligibility: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    factors = np.asarray(values, dtype=float)
    targets = np.asarray(target, dtype=float)
    eligible = np.asarray(eligibility, dtype=bool)
    if factors.ndim != 3:
        raise ValueError("values must have shape candidate x month x entity")
    if targets.shape != factors.shape[1:] or eligible.shape != targets.shape:
        raise ValueError("target and eligibility must match the month/entity axes")
    return factors, targets, np.broadcast_to(eligible[None, :, :], factors.shape)


def _candidate_numeric_gate(
    values: np.ndarray,
    eligible: np.ndarray,
    gates: NumericMeasurementGate,
) -> tuple[np.ndarray, pd.DataFrame]:
    finite = eligible & np.isfinite(values)
    eligible_count = eligible.sum(axis=-1)
    finite_count = finite.sum(axis=-1)
    coverage = np.divide(
        finite_count,
        eligible_count,
        out=np.zeros(finite_count.shape, dtype=float),
        where=eligible_count > 0,
    )
    ordered = np.sort(np.where(finite, values, np.inf), axis=-1)
    changes = np.isfinite(ordered[..., 1:]) & (ordered[..., 1:] != ordered[..., :-1])
    unique = (finite_count > 0).astype(int) + changes.sum(axis=-1)
    valid_month = (
        (finite_count >= gates.minimum_entities)
        & (coverage >= gates.coverage_min)
        & (unique >= gates.minimum_unique_values)
    )
    finite_ratio = finite.sum(axis=(1, 2)) / np.maximum(eligible.sum(axis=(1, 2)), 1)
    valid_month_ratio = valid_month.sum(axis=1) / np.maximum(
        (eligible_count > 0).sum(axis=1), 1
    )
    extreme = (finite & (np.abs(values) > gates.extreme_value_threshold)).sum(
        axis=(1, 2)
    ) / np.maximum(finite.sum(axis=(1, 2)), 1)
    diagnostics = pd.DataFrame(
        {
            "finite_ratio": finite_ratio,
            "coverage_mean": coverage.mean(axis=1),
            "coverage_min": coverage.min(axis=1),
            "valid_month_ratio": valid_month_ratio,
            "extreme_value_ratio": extreme,
        }
    )
    return valid_month, diagnostics


def _monthly_metric(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    spec: ObjectiveSpec,
    *,
    direction: float,
) -> np.ndarray:
    metric, _audit = _monthly_metric_with_audit(
        values, target, eligibility, spec, direction=direction
    )
    return metric


def _monthly_metric_with_audit(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    spec: ObjectiveSpec,
    *,
    direction: float,
) -> tuple[np.ndarray, Mapping[str, np.ndarray]]:
    oriented = values * float(direction)
    if spec.family == "rank_ic":
        return _rank_ic(oriented, target, eligibility, 2), {}
    if spec.family == "hard_topk":
        return (
            _hard_topk(oriented, target, eligibility, spec.top_k, 2)["spread"],
            {},
        )
    if spec.family == "soft_topk":
        return (
            _soft_topk(
                oriented,
                target,
                eligibility,
                np.asarray(spec.soft_weights, dtype=float),
                2,
            ),
            {},
        )
    if spec.family == "soft_topk_rank":
        return _soft_topk_rank(
            oriented,
            target,
            eligibility,
            np.asarray(spec.soft_weights, dtype=float),
            2,
        )
    if spec.family == "excess_rank_ndcg":
        return _excess_rank_ndcg(
            oriented,
            target,
            eligibility,
            spec.top_k,
            2,
        )
    raise ValueError(f"unsupported objective family: {spec.family}")


def _rank_ic(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    minimum_entities: int,
) -> np.ndarray:
    mask = eligibility & np.isfinite(values) & np.isfinite(target)[None, :, :]
    left = rankdata(
        np.where(mask, values, np.nan), axis=-1, method="average", nan_policy="omit"
    )
    right = rankdata(
        np.where(mask, target[None, :, :], np.nan),
        axis=-1,
        method="average",
        nan_policy="omit",
    )
    count = mask.sum(axis=-1)
    left_mean = np.nansum(left, axis=-1) / np.maximum(count, 1)
    right_mean = np.nansum(right, axis=-1) / np.maximum(count, 1)
    lc = np.where(mask, left - left_mean[..., None], 0.0)
    rc = np.where(mask, right - right_mean[..., None], 0.0)
    numerator = np.sum(lc * rc, axis=-1)
    denominator = np.sqrt(np.sum(lc**2, axis=-1) * np.sum(rc**2, axis=-1))
    return np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan),
        where=(count >= minimum_entities) & (denominator > 0),
    )


def _hard_topk(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    top_k: int,
    minimum_entities: int,
) -> dict[str, np.ndarray]:
    mask = eligibility & np.isfinite(values) & np.isfinite(target)[None, :, :]
    clean = np.where(mask, values, -np.inf)
    order = np.argsort(-clean, axis=-1, kind="stable")
    membership = np.zeros(mask.shape, dtype=bool)
    np.put_along_axis(
        membership,
        order[..., :top_k],
        np.take_along_axis(mask, order[..., :top_k], axis=-1),
        axis=-1,
    )
    count = mask.sum(axis=-1)
    top_count = membership.sum(axis=-1)
    rest = mask & ~membership
    rest_count = rest.sum(axis=-1)
    long_return = np.divide(
        np.where(membership, target[None, :, :], 0.0).sum(axis=-1),
        top_count,
        out=np.full(top_count.shape, np.nan, dtype=float),
        where=(count >= minimum_entities) & (top_count == top_k),
    )
    rest_return = np.divide(
        np.where(rest, target[None, :, :], 0.0).sum(axis=-1),
        rest_count,
        out=np.full(rest_count.shape, np.nan, dtype=float),
        where=(count >= minimum_entities) & (rest_count > 0),
    )
    benchmark = np.divide(
        np.where(mask, target[None, :, :], 0.0).sum(axis=-1),
        count,
        out=np.full(count.shape, np.nan, dtype=float),
        where=count >= minimum_entities,
    )
    return {
        "long": long_return,
        "rest": rest_return,
        "spread": long_return - rest_return,
        "benchmark": benchmark,
        "membership": membership,
    }


def _soft_topk(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    soft_weights: np.ndarray,
    minimum_entities: int,
) -> np.ndarray:
    if values.shape[-1] != len(soft_weights):
        raise ValueError("soft weight count must equal the entity axis")
    mask = eligibility & np.isfinite(values) & np.isfinite(target)[None, :, :]
    order = np.argsort(-np.where(mask, values, -np.inf), axis=-1, kind="stable")
    rank_position = np.empty(order.shape, dtype=int)
    positions = np.broadcast_to(np.arange(values.shape[-1], dtype=int), order.shape)
    np.put_along_axis(rank_position, order, positions, axis=-1)
    positive = np.take(soft_weights, rank_position)
    positive = np.where(mask, positive, 0.0)
    positive_sum = positive.sum(axis=-1, keepdims=True)
    positive = np.divide(
        positive,
        positive_sum,
        out=np.zeros_like(positive),
        where=positive_sum > 0,
    )
    count = mask.sum(axis=-1, keepdims=True)
    benchmark = np.divide(
        mask.astype(float),
        count,
        out=np.zeros(mask.shape, dtype=float),
        where=count > 0,
    )
    output = np.sum(
        (positive - benchmark) * np.where(mask, target[None, :, :], 0.0), axis=-1
    )
    return np.where(count[..., 0] >= minimum_entities, output, np.nan)


def _descending_average_ranks(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Spearman-compatible descending ranks with average ranks for ties."""

    return rankdata(
        np.where(mask, -np.asarray(values, dtype=float), np.nan),
        axis=-1,
        method="average",
        nan_policy="omit",
    )


def _tie_excess(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Number of valid entities beyond the number of distinct values."""

    ordered = np.sort(np.where(mask, values, np.inf), axis=-1)
    finite = np.isfinite(ordered)
    distinct_after_first = (
        finite[..., 1:] & finite[..., :-1] & (ordered[..., 1:] != ordered[..., :-1])
    ).sum(axis=-1)
    count = mask.sum(axis=-1)
    unique = (count > 0).astype(int) + distinct_after_first
    return count - unique


def _soft_topk_rank(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    soft_weights: np.ndarray,
    minimum_entities: int,
) -> tuple[np.ndarray, Mapping[str, np.ndarray]]:
    """F4: exponential prediction-rank weights applied to rank relevance."""

    if values.shape[-1] != len(soft_weights):
        raise ValueError("soft weight count must equal the entity axis")
    mask = eligibility & np.isfinite(values) & np.isfinite(target)[None, :, :]
    count = mask.sum(axis=-1)
    signal_rank = _descending_average_ranks(values, mask)
    return_rank = _descending_average_ranks(target[None, :, :], mask)
    denominator = np.maximum(count - 1, 1)[..., None]
    relevance = 1.0 - 2.0 * (return_rank - 1.0) / denominator

    # F3's executed exponential kernel is represented by its persisted rank
    # weights.  Linear interpolation in log-weight space preserves that exact
    # exponential family for fractional average ranks created by ties.
    log_weight = np.log(np.asarray(soft_weights, dtype=float))
    prediction_weight = np.exp(
        np.interp(
            np.nan_to_num(signal_rank, nan=1.0).reshape(-1),
            np.arange(1, len(soft_weights) + 1, dtype=float),
            log_weight,
        ).reshape(signal_rank.shape)
    )
    prediction_weight = np.where(mask, prediction_weight, 0.0)
    prediction_weight /= np.maximum(
        prediction_weight.sum(axis=-1, keepdims=True), 1e-300
    )
    raw_score = np.sum(prediction_weight * np.where(mask, relevance, 0.0), axis=-1)

    position = np.arange(1, values.shape[-1] + 1, dtype=float)
    active_position = position[None, None, :] <= count[..., None]
    ideal_weight = np.where(active_position, soft_weights[None, None, :], 0.0)
    ideal_weight /= np.maximum(ideal_weight.sum(axis=-1, keepdims=True), 1e-300)
    ideal_relevance = 1.0 - 2.0 * (position[None, None, :] - 1.0) / denominator
    ideal = np.sum(ideal_weight * ideal_relevance, axis=-1)
    tolerance = np.finfo(float).eps * 128.0
    valid = (count >= minimum_entities) & np.isfinite(ideal) & (ideal > tolerance)
    score = np.divide(
        raw_score,
        ideal,
        out=np.full(raw_score.shape, np.nan, dtype=float),
        where=valid,
    )
    audit = {
        "n_eligible": count,
        "n_signal_ties": _tie_excess(values, mask),
        "n_return_ties": _tie_excess(
            np.broadcast_to(target[None, :, :], values.shape), mask
        ),
        "f4_ideal_normalizer": ideal,
    }
    return score, audit


def _excess_rank_ndcg(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    top_k: int,
    minimum_entities: int,
) -> tuple[np.ndarray, Mapping[str, np.ndarray]]:
    """F5: tie-aware linear-gain Excess Rank-NDCG@K.

    The random baseline is analytic.  Prediction ties receive the mean
    discount of the rank positions occupied by their tie group, including
    ties that straddle the K/K+1 boundary.
    """

    if top_k < 1 or top_k >= values.shape[-1]:
        raise ValueError("top_k must be positive and below the entity count")
    mask = eligibility & np.isfinite(values) & np.isfinite(target)[None, :, :]
    count = mask.sum(axis=-1)
    return_rank = _descending_average_ranks(target[None, :, :], mask)
    relevance = 1.0 - (return_rank - 1.0) / np.maximum(count - 1, 1)[..., None]

    ranked_values = np.where(mask, -values, np.nan)
    rank_start = rankdata(
        ranked_values, axis=-1, method="min", nan_policy="omit"
    ).astype(float)
    rank_end = rankdata(ranked_values, axis=-1, method="max", nan_policy="omit").astype(
        float
    )
    tie_count = rank_end - rank_start + 1.0
    rank_start = np.nan_to_num(rank_start, nan=1.0).astype(int)
    rank_end = np.nan_to_num(rank_end, nan=0.0).astype(int)
    tie_count = np.nan_to_num(tie_count, nan=0.0).astype(int)

    discounts = np.zeros(values.shape[-1] + 1, dtype=float)
    positions = np.arange(1, top_k + 1, dtype=float)
    discounts[1 : top_k + 1] = 1.0 / np.log2(positions + 1.0)
    prefix = np.cumsum(discounts)
    upper = np.minimum(rank_end, top_k)
    lower = np.minimum(np.maximum(rank_start - 1, 0), top_k)
    assigned_discount = np.divide(
        prefix[upper] - prefix[lower],
        np.maximum(tie_count, 1),
        out=np.zeros(values.shape, dtype=float),
        where=tie_count > 0,
    )
    assigned_discount = np.where(mask, assigned_discount, 0.0)
    dcg = np.sum(assigned_discount * np.where(mask, relevance, 0.0), axis=-1)

    ideal_relevance = np.sort(np.where(mask, relevance, -np.inf), axis=-1)[..., ::-1][
        ..., :top_k
    ]
    top_discounts = discounts[1 : top_k + 1]
    idcg = np.sum(
        np.where(np.isfinite(ideal_relevance), ideal_relevance, 0.0) * top_discounts,
        axis=-1,
    )
    tolerance = np.finfo(float).eps * 128.0
    idcg_valid = np.isfinite(idcg) & (idcg > tolerance)
    raw_ndcg = np.divide(
        dcg,
        idcg,
        out=np.full(dcg.shape, np.nan, dtype=float),
        where=idcg_valid,
    )
    mean_relevance = np.divide(
        np.where(mask, relevance, 0.0).sum(axis=-1),
        count,
        out=np.full(count.shape, np.nan, dtype=float),
        where=count > 0,
    )
    baseline = np.divide(
        mean_relevance * top_discounts.sum(),
        idcg,
        out=np.full(idcg.shape, np.nan, dtype=float),
        where=idcg_valid,
    )
    baseline_gap = 1.0 - baseline
    valid = (
        (count >= minimum_entities)
        & idcg_valid
        & np.isfinite(baseline_gap)
        & (baseline_gap > tolerance)
    )
    excess = np.divide(
        raw_ndcg - baseline,
        baseline_gap,
        out=np.full(raw_ndcg.shape, np.nan, dtype=float),
        where=valid,
    )
    audit = {
        "n_eligible": count,
        "n_signal_ties": _tie_excess(values, mask),
        "n_return_ties": _tie_excess(
            np.broadcast_to(target[None, :, :], values.shape), mask
        ),
        "idcg": idcg,
        "idcg_invalid": ~idcg_valid,
        "random_ndcg5_baseline": baseline,
        "raw_ndcg5": raw_ndcg,
        "excess_ndcg5": excess,
    }
    return excess, audit


def boundary_swap_objectives(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    *,
    top_k: int,
    soft_weights: Sequence[float],
    minimum_entities: int = 24,
) -> Mapping[str, np.ndarray]:
    """Controlled rank-K/rank-(K+1) swap for F2/F3/F4/F5."""

    factors, targets, eligible = _validate_arrays(values, target, eligibility)
    if top_k >= factors.shape[-1]:
        raise ValueError("boundary swap requires an entity below rank K")
    mask = eligible & np.isfinite(factors) & np.isfinite(targets)[None, :, :]
    order = np.argsort(-np.where(mask, factors, -np.inf), axis=-1, kind="stable")
    kth_index = order[..., top_k - 1 : top_k]
    next_index = order[..., top_k : top_k + 1]
    swapped = factors.copy()
    kth_value = np.take_along_axis(factors, kth_index, axis=-1)
    next_value = np.take_along_axis(factors, next_index, axis=-1)
    np.put_along_axis(swapped, kth_index, next_value, axis=-1)
    np.put_along_axis(swapped, next_index, kth_value, axis=-1)

    weights = np.asarray(soft_weights, dtype=float)
    original_f2 = _hard_topk(factors, targets, eligible, top_k, minimum_entities)[
        "spread"
    ]
    swapped_f2 = _hard_topk(swapped, targets, eligible, top_k, minimum_entities)[
        "spread"
    ]
    original_f3 = _soft_topk(factors, targets, eligible, weights, minimum_entities)
    swapped_f3 = _soft_topk(swapped, targets, eligible, weights, minimum_entities)
    original_f4, _ = _soft_topk_rank(
        factors, targets, eligible, weights, minimum_entities
    )
    swapped_f4, _ = _soft_topk_rank(
        swapped, targets, eligible, weights, minimum_entities
    )
    original_f5, _ = _excess_rank_ndcg(
        factors, targets, eligible, top_k, minimum_entities
    )
    swapped_f5, _ = _excess_rank_ndcg(
        swapped, targets, eligible, top_k, minimum_entities
    )
    return {
        "F2": np.abs(swapped_f2 - original_f2),
        "F3": np.abs(swapped_f3 - original_f3),
        "F4": np.abs(swapped_f4 - original_f4),
        "F5": np.abs(swapped_f5 - original_f5),
    }


def _membership_turnover(membership: np.ndarray) -> np.ndarray:
    if membership.shape[1] < 2:
        return np.full(membership.shape[0], np.nan)
    count = membership.sum(axis=-1, keepdims=True)
    weights = np.divide(
        membership.astype(float),
        count,
        out=np.zeros(membership.shape, dtype=float),
        where=count > 0,
    )
    turnover = np.abs(weights[:, 1:, :] - weights[:, :-1, :]).sum(axis=-1)
    return _row_mean(turnover)


def _boundary_cliffs(
    values: np.ndarray,
    target: np.ndarray,
    eligibility: np.ndarray,
    *,
    top_k: int,
    soft_weights: np.ndarray,
    minimum_entities: int,
) -> tuple[np.ndarray, np.ndarray]:
    mask = eligibility & np.isfinite(values) & np.isfinite(target)[None, :, :]
    order = np.argsort(-np.where(mask, values, -np.inf), axis=-1, kind="stable")
    kth = np.take_along_axis(
        target[None, :, :], order[..., top_k - 1 : top_k], axis=-1
    )[..., 0]
    next_value = np.take_along_axis(
        target[None, :, :], order[..., top_k : top_k + 1], axis=-1
    )[..., 0]
    count = mask.sum(axis=-1)
    masked_target = np.where(mask, target[None, :, :], 0.0)
    mean = np.divide(
        masked_target.sum(axis=-1),
        count,
        out=np.full(count.shape, np.nan, dtype=float),
        where=count > 0,
    )
    deviation = np.where(mask, target[None, :, :] - mean[..., None], 0.0)
    variance = np.divide(
        np.square(deviation).sum(axis=-1),
        count,
        out=np.full(count.shape, np.nan, dtype=float),
        where=count > 0,
    )
    scale = np.sqrt(np.maximum(variance, 0.0))
    gap = np.abs(next_value - kth)
    hard = gap * (1.0 / top_k + 1.0 / np.maximum(count - top_k, 1))
    soft = gap * abs(float(soft_weights[top_k - 1] - soft_weights[top_k]))
    valid = (count >= minimum_entities) & np.isfinite(scale) & (scale > 0)
    hard = np.where(valid, hard / scale, np.nan)
    soft = np.where(valid, soft / scale, np.nan)
    return _row_mean(hard), _row_mean(soft)


def _row_mean(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    finite = np.isfinite(data)
    return np.divide(
        np.where(finite, data, 0.0).sum(axis=1),
        finite.sum(axis=1),
        out=np.full(data.shape[0], np.nan),
        where=finite.sum(axis=1) > 0,
    )


__all__ = [
    "boundary_swap_objectives",
    "CapabilityBatch",
    "NumericMeasurementGate",
    "ObjectiveBatch",
    "ObjectiveSpec",
    "effective_k",
    "evaluate_capabilities_batch",
    "evaluate_objective_batch",
    "rank_weights",
    "signal_risk_fingerprint",
]
