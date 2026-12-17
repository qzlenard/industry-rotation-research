"""DAG-aware NumPy evaluator and vectorized monthly RankIC kernels."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import rankdata

from .dag import CompiledDag, DagNode, compile_dag
from .panel import PanelSnapshot
from .syntax import AstNode


EVALUATOR_VERSION = "industry_genetic_numpy_v1"
SAMPLING_POLICY_VERSION = "calendar_month_last_available_v1"


@dataclass(frozen=True)
class EvaluationProfile:
    elapsed_seconds: float
    dag_nodes: int
    ast_nodes: int
    cse_reuse_ratio: float
    peak_live_array_bytes: int
    rolling_seconds: float
    sampling_seconds: float
    ranking_seconds: float


@dataclass(frozen=True)
class EvaluationBatch:
    values: np.ndarray
    expression_hashes: tuple[str, ...]
    dag: CompiledDag
    profile: EvaluationProfile


class VectorizedEvaluator:
    def __init__(
        self, snapshot: PanelSnapshot, *, safe_div_epsilon: float = 1e-8
    ) -> None:
        self.snapshot = snapshot
        self.safe_div_epsilon = float(safe_div_epsilon)
        self.total_ranking_seconds = 0.0

    def evaluate(self, expressions: Sequence[AstNode]) -> EvaluationBatch:
        started = time.perf_counter()
        dag = compile_dag(expressions)
        values: dict[str, Any] = {}
        remaining = {row.node_hash: row.reference_count for row in dag.nodes}
        root_hashes = set(dag.roots)
        rolling_seconds = 0.0
        sampling_seconds = 0.0
        peak_bytes = 0

        levels: dict[int, list[DagNode]] = defaultdict(list)
        for row in dag.nodes:
            levels[row.level].append(row)

        for level in sorted(levels):
            operations: dict[tuple[Any, ...], list[DagNode]] = defaultdict(list)
            for row in levels[level]:
                node = row.node
                if node.kind == "terminal":
                    if node.value_type.is_daily_global:
                        values[row.node_hash] = self.snapshot.global_values[node.name]
                    else:
                        values[row.node_hash] = self.snapshot.daily_values[node.name]
                elif node.kind in {"constant", "window"}:
                    values[row.node_hash] = node.literal
                else:
                    operations[_batch_key(row)].append(row)

            for group in operations.values():
                op_started = time.perf_counter()
                outputs, sampled = self._evaluate_group(group, values)
                elapsed = time.perf_counter() - op_started
                if group[0].node.name.startswith("ts_") or group[0].node.name in {
                    "delay",
                    "delta",
                    "ewm_mean",
                }:
                    rolling_seconds += elapsed
                if sampled:
                    sampling_seconds += elapsed
                for row, output in zip(group, outputs, strict=True):
                    values[row.node_hash] = output
                for row in group:
                    for child_hash in row.child_hashes:
                        remaining[child_hash] -= 1
                        if remaining[child_hash] == 0 and child_hash not in root_hashes:
                            values.pop(child_hash, None)
            peak_bytes = max(peak_bytes, _live_array_bytes(values))

        roots = np.stack(
            [np.asarray(values[root], dtype=np.float32) for root in dag.roots], axis=0
        )
        roots = np.where(self.snapshot.eligibility[None, :, :], roots, np.nan).astype(
            np.float32, copy=False
        )
        elapsed = time.perf_counter() - started
        return EvaluationBatch(
            values=roots,
            expression_hashes=dag.roots,
            dag=dag,
            profile=EvaluationProfile(
                elapsed_seconds=elapsed,
                dag_nodes=dag.unique_node_count,
                ast_nodes=dag.ast_node_count,
                cse_reuse_ratio=dag.cse_reuse_ratio,
                peak_live_array_bytes=peak_bytes,
                rolling_seconds=rolling_seconds,
                sampling_seconds=sampling_seconds,
                ranking_seconds=0.0,
            ),
        )

    def rank_ic(
        self,
        factor_values: np.ndarray,
        *,
        minimum_industries: int = 8,
    ) -> np.ndarray:
        started = time.perf_counter()
        factors = np.asarray(factor_values, dtype=np.float64)
        if factors.ndim == 2:
            factors = factors[None, :, :]
        returns = np.broadcast_to(
            self.snapshot.forward_returns[None, :, :], factors.shape
        ).astype(np.float64)
        eligible = np.broadcast_to(self.snapshot.eligibility[None, :, :], factors.shape)
        mask = eligible & np.isfinite(factors) & np.isfinite(returns)
        factor_rank = rankdata(
            np.where(mask, factors, np.nan),
            axis=-1,
            method="average",
            nan_policy="omit",
        )
        return_rank = rankdata(
            np.where(mask, returns, np.nan),
            axis=-1,
            method="average",
            nan_policy="omit",
        )
        counts = mask.sum(axis=-1)
        factor_mean = np.nansum(factor_rank, axis=-1) / np.maximum(counts, 1)
        return_mean = np.nansum(return_rank, axis=-1) / np.maximum(counts, 1)
        factor_centered = np.where(mask, factor_rank - factor_mean[..., None], 0.0)
        return_centered = np.where(mask, return_rank - return_mean[..., None], 0.0)
        covariance = np.sum(factor_centered * return_centered, axis=-1)
        denominator = np.sqrt(
            np.sum(factor_centered**2, axis=-1) * np.sum(return_centered**2, axis=-1)
        )
        output = np.divide(
            covariance,
            denominator,
            out=np.full_like(covariance, np.nan),
            where=(counts >= minimum_industries) & (denominator > 0),
        )
        self.total_ranking_seconds += time.perf_counter() - started
        return output

    def _evaluate_group(
        self,
        rows: Sequence[DagNode],
        values: dict[str, Any],
    ) -> tuple[np.ndarray, bool]:
        node = rows[0].node
        arguments: list[Any] = []
        for position, child in enumerate(node.children):
            if child.kind in {"constant", "window"}:
                arguments.append(child.literal)
            else:
                arguments.append(
                    np.stack(
                        [
                            np.asarray(values[row.child_hashes[position]])
                            for row in rows
                        ],
                        axis=0,
                    )
                )
        sampled = (
            node.name.startswith("cs_")
            and node.children[0].value_type.is_daily_industry
        )
        if sampled:
            arguments[0] = arguments[0][:, self.snapshot.signal_indices, :]
        output = _apply_batch(
            node.name,
            arguments,
            signal_indices=self.snapshot.signal_indices,
            safe_div_epsilon=self.safe_div_epsilon,
        )
        return np.asarray(output, dtype=np.float32), sampled


def _batch_key(row: DagNode) -> tuple[Any, ...]:
    node = row.node
    literals = tuple(
        (index, child.kind, child.literal)
        for index, child in enumerate(node.children)
        if child.kind in {"constant", "window"}
    )
    types = tuple(
        (
            child.value_type.frequency.value,
            child.value_type.cross_section_scope.value,
        )
        for child in node.children
    )
    return node.name, literals, types


def _apply_batch(
    name: str,
    arguments: Sequence[Any],
    *,
    signal_indices: np.ndarray,
    safe_div_epsilon: float,
) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if name == "add":
            return arguments[0] + arguments[1]
        if name == "sub":
            return arguments[0] - arguments[1]
        if name == "mul":
            return arguments[0] * arguments[1]
        if name == "safe_div":
            numerator, denominator = arguments
            return np.divide(
                numerator,
                denominator,
                out=np.full(
                    np.broadcast_shapes(np.shape(numerator), np.shape(denominator)),
                    np.nan,
                    dtype=np.float32,
                ),
                where=np.isfinite(denominator)
                & (np.abs(denominator) > safe_div_epsilon),
            )
        if name == "neg":
            return -arguments[0]
        if name == "abs":
            return np.abs(arguments[0])
        if name == "signed_log1p":
            return np.sign(arguments[0]) * np.log1p(np.abs(arguments[0]))
        if name == "signed_sqrt":
            return np.sign(arguments[0]) * np.sqrt(np.abs(arguments[0]))
        if name == "min2":
            return np.minimum(arguments[0], arguments[1])
        if name == "max2":
            return np.maximum(arguments[0], arguments[1])
        if name == "mean2":
            return (arguments[0] + arguments[1]) * 0.5
        if name == "delay":
            return _delay(arguments[0], int(arguments[1]))
        if name == "delta":
            return arguments[0] - _delay(arguments[0], int(arguments[1]))
        if name in {
            "ts_mean",
            "ts_sum",
            "ts_std",
            "ts_min",
            "ts_max",
            "ts_median",
            "ts_rank",
            "ts_zscore",
            "ewm_mean",
        }:
            return _rolling_unary(name, arguments[0], int(arguments[1]))
        if name in {"ts_corr", "ts_cov"}:
            return _rolling_binary(name, arguments[0], arguments[1], int(arguments[2]))
        if name.startswith("cs_"):
            source = arguments[0]
            return _cross_section(name, source)
        if name in {"state_mul", "state_scale", "state_gate"}:
            industry, state = arguments
            expanded = state[..., None]
            if name == "state_mul":
                return industry * expanded
            if name == "state_scale":
                return industry * (1.0 + expanded)
            return np.where(
                np.isfinite(expanded), np.where(expanded > 0.0, industry, 0.0), np.nan
            )
    raise KeyError(f"unimplemented genetic operator: {name}")


def _delay(values: np.ndarray, window: int) -> np.ndarray:
    output = np.full(values.shape, np.nan, dtype=np.float32)
    output[:, window:, :] = values[:, :-window, :]
    return output


def _rolling_unary(name: str, values: np.ndarray, window: int) -> np.ndarray:
    view = np.lib.stride_tricks.sliding_window_view(values, window, axis=1)
    valid = np.isfinite(view).all(axis=-1)
    if name == "ts_mean":
        reduced = np.mean(view, axis=-1)
    elif name == "ts_sum":
        reduced = np.sum(view, axis=-1)
    elif name == "ts_std":
        reduced = np.std(view, axis=-1, ddof=0)
    elif name == "ts_min":
        reduced = np.min(view, axis=-1)
    elif name == "ts_max":
        reduced = np.max(view, axis=-1)
    elif name == "ts_median":
        reduced = np.median(view, axis=-1)
    elif name == "ts_rank":
        last = view[..., -1]
        less = np.sum(view < last[..., None], axis=-1)
        equal = np.sum(view == last[..., None], axis=-1)
        reduced = (less + 0.5 * equal) / window
    elif name == "ts_zscore":
        mean = np.mean(view, axis=-1)
        std = np.std(view, axis=-1, ddof=0)
        reduced = np.divide(
            view[..., -1] - mean,
            std,
            out=np.full(mean.shape, np.nan, dtype=np.float32),
            where=std > 1e-8,
        )
    else:
        weights = np.power(1.0 - 2.0 / (window + 1.0), np.arange(window - 1, -1, -1))
        weights = weights / weights.sum()
        reduced = np.sum(view * weights, axis=-1)
    reduced = np.where(valid, reduced, np.nan)
    output = np.full(values.shape, np.nan, dtype=np.float32)
    output[:, window - 1 :, :] = reduced
    return output


def _rolling_binary(
    name: str, left: np.ndarray, right: np.ndarray, window: int
) -> np.ndarray:
    left_view = np.lib.stride_tricks.sliding_window_view(left, window, axis=1)
    right_view = np.lib.stride_tricks.sliding_window_view(right, window, axis=1)
    valid = np.isfinite(left_view).all(axis=-1) & np.isfinite(right_view).all(axis=-1)
    left_centered = left_view - np.mean(left_view, axis=-1, keepdims=True)
    right_centered = right_view - np.mean(right_view, axis=-1, keepdims=True)
    covariance = np.mean(left_centered * right_centered, axis=-1)
    if name == "ts_cov":
        reduced = covariance
    else:
        denominator = np.std(left_view, axis=-1) * np.std(right_view, axis=-1)
        reduced = np.divide(
            covariance,
            denominator,
            out=np.full(covariance.shape, np.nan, dtype=np.float32),
            where=denominator > 1e-8,
        )
    output = np.full(left.shape, np.nan, dtype=np.float32)
    output[:, window - 1 :, :] = np.where(valid, reduced, np.nan)
    return output


def _cross_section(name: str, values: np.ndarray) -> np.ndarray:
    if name in {"cs_rank", "cs_signed_rank"}:
        ranks = rankdata(values, axis=-1, method="average", nan_policy="omit")
        count = np.isfinite(values).sum(axis=-1, keepdims=True)
        percentile = np.divide(
            ranks - 1.0,
            count - 1.0,
            out=np.full(ranks.shape, np.nan, dtype=np.float64),
            where=count > 1,
        )
        return percentile * 2.0 - 1.0 if name == "cs_signed_rank" else percentile
    if name == "cs_zscore":
        finite = np.isfinite(values)
        count = finite.sum(axis=-1, keepdims=True)
        mean = np.divide(
            np.sum(np.where(finite, values, 0.0), axis=-1, keepdims=True),
            count,
            out=np.full(values.shape[:-1] + (1,), np.nan, dtype=np.float32),
            where=count > 0,
        )
        variance = np.divide(
            np.sum(np.where(finite, (values - mean) ** 2, 0.0), axis=-1, keepdims=True),
            count,
            out=np.full(mean.shape, np.nan, dtype=np.float32),
            where=count > 0,
        )
        std = np.sqrt(variance)
        return np.divide(
            values - mean,
            std,
            out=np.full(values.shape, np.nan, dtype=np.float32),
            where=std > 1e-8,
        )
    if name == "cs_demean":
        finite = np.isfinite(values)
        count = finite.sum(axis=-1, keepdims=True)
        mean = np.divide(
            np.sum(np.where(finite, values, 0.0), axis=-1, keepdims=True),
            count,
            out=np.full(values.shape[:-1] + (1,), np.nan, dtype=np.float32),
            where=count > 0,
        )
        return values - mean
    lower = _finite_quantile(values, 0.05)
    upper = _finite_quantile(values, 0.95)
    return np.clip(values, lower, upper)


def _finite_quantile(values: np.ndarray, quantile: float) -> np.ndarray:
    finite = np.isfinite(values)
    count = finite.sum(axis=-1, keepdims=True)
    ordered = np.sort(np.where(finite, values, np.inf), axis=-1)
    position = np.maximum(count - 1, 0) * quantile
    lower_index = np.floor(position).astype(int)
    upper_index = np.ceil(position).astype(int)
    lower = np.take_along_axis(ordered, lower_index, axis=-1)
    upper = np.take_along_axis(ordered, upper_index, axis=-1)
    output = lower + (upper - lower) * (position - lower_index)
    return np.where(count > 0, output, np.nan)


def _live_array_bytes(values: dict[str, Any]) -> int:
    return int(
        sum(value.nbytes for value in values.values() if isinstance(value, np.ndarray))
    )


__all__ = [
    "EVALUATOR_VERSION",
    "SAMPLING_POLICY_VERSION",
    "EvaluationBatch",
    "EvaluationProfile",
    "VectorizedEvaluator",
]
