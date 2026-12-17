"""Vectorized measurement and inference primitives for Stage0'/Stage1A'."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata


@dataclass(frozen=True)
class BootstrapMeasurement:
    summary: pd.DataFrame
    means: np.ndarray
    sample_indices: np.ndarray


@dataclass(frozen=True)
class PairedBootstrapDifference:
    raw_delta: float
    bootstrap_delta_mean: float
    bootstrap_delta_se: float
    ci90_low: float
    ci90_high: float
    primary_resolved: bool
    statistical_tie: bool
    winner: int


def moving_block_sample_indices(
    length: int,
    *,
    repetitions: int,
    block_length: int,
    random_seed: int,
) -> np.ndarray:
    """Create one keyed draw bank reusable by every candidate comparison."""

    if int(length) < 2:
        raise ValueError("bootstrap length must be at least two")
    if int(repetitions) < 20:
        raise ValueError("bootstrap repetitions must be at least 20")
    block = max(1, min(int(block_length), int(length)))
    block_count = int(np.ceil(int(length) / block))
    rng = np.random.default_rng(int(random_seed))
    starts = rng.integers(0, int(length), size=(int(repetitions), block_count))
    offsets = np.arange(block, dtype=int)
    return ((starts[..., None] + offsets) % int(length)).reshape(int(repetitions), -1)[
        :, : int(length)
    ]


def bootstrap_score_vectors(
    monthly_score: np.ndarray, sample_indices: np.ndarray
) -> np.ndarray:
    """Vectorized candidate bootstrap means for a precomputed draw bank.

    The return shape is ``bootstrap_draw x candidate`` so pair deltas are a
    single subtraction and never trigger resampling inside a selection loop.
    """

    values = np.asarray(monthly_score, dtype=float)
    indices = np.asarray(sample_indices, dtype=int)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or indices.ndim != 2:
        raise ValueError("monthly scores and sample indices must be 2-D")
    if indices.size == 0 or indices.min() < 0 or indices.max() >= values.shape[1]:
        raise ValueError("bootstrap draw bank does not align with monthly scores")
    sampled = values[:, indices]
    finite = np.isfinite(sampled)
    count = finite.sum(axis=-1)
    return np.divide(
        np.where(finite, sampled, 0.0).sum(axis=-1),
        count,
        out=np.full(count.shape, np.nan, dtype=float),
        where=count > 0,
    ).T


def paired_bootstrap_difference(
    score_left: float,
    score_right: float,
    bootstrap_left: np.ndarray,
    bootstrap_right: np.ndarray,
) -> PairedBootstrapDifference:
    """Summarize a shared-draw paired delta with a preregistered 90% CI."""

    left = np.asarray(bootstrap_left, dtype=float)
    right = np.asarray(bootstrap_right, dtype=float)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("paired bootstrap vectors must be aligned 1-D arrays")
    delta = left - right
    finite = delta[np.isfinite(delta)]
    raw = float(score_left) - float(score_right)
    if len(finite) < 2:
        return PairedBootstrapDifference(
            raw, np.nan, np.nan, np.nan, np.nan, False, True, 0
        )
    low, high = np.quantile(finite, [0.05, 0.95])
    winner = -1 if low > 0 else (1 if high < 0 else 0)
    return PairedBootstrapDifference(
        raw,
        float(finite.mean()),
        float(finite.std(ddof=1)),
        float(low),
        float(high),
        bool(winner != 0),
        bool(winner == 0),
        int(winner),
    )


def moving_block_bootstrap_measurement(
    monthly_score: np.ndarray,
    *,
    repetitions: int,
    block_length: int,
    random_seed: int,
) -> BootstrapMeasurement:
    """Measure within-candidate mean uncertainty with shared time blocks.

    Candidate rows are evaluated together against the exact same resampled
    month indices.  The only loop hidden by this routine is NumPy's compiled
    gather/reduction path; there is no candidate-wise Python evaluation loop.
    """

    values = np.asarray(monthly_score, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("monthly_score must be candidate x at least two months")
    if repetitions < 20:
        raise ValueError("bootstrap repetitions must be at least 20")
    length = values.shape[1]
    block = max(1, min(int(block_length), length))
    indices = moving_block_sample_indices(
        length,
        repetitions=repetitions,
        block_length=block,
        random_seed=random_seed,
    )
    means = bootstrap_score_vectors(values, indices)
    candidate_mean = _row_nanmean(values)
    se = np.nanstd(means, axis=0, ddof=1)
    quantiles = np.nanquantile(means, [0.05, 0.025, 0.95, 0.975], axis=0)
    summary = pd.DataFrame(
        {
            "candidate_index": np.arange(values.shape[0], dtype=int),
            "inner_mean": candidate_mean,
            "measurement_se": se,
            "ci90_low": quantiles[0],
            "ci95_low": quantiles[1],
            "ci90_high": quantiles[2],
            "ci95_high": quantiles[3],
            "valid_months": np.isfinite(values).sum(axis=1),
            "bootstrap_repetitions": int(repetitions),
            "block_length": block,
        }
    )
    return BootstrapMeasurement(summary, means, indices)


def adjacent_pair_resolution(
    score: np.ndarray,
    bootstrap_means: np.ndarray,
    *,
    oos_capability: np.ndarray,
    maximum_pairs: int = 512,
) -> pd.DataFrame:
    """Return inner and descriptive OOS resolution on deterministic neighbors."""

    primary = np.asarray(score, dtype=float)
    boot = np.asarray(bootstrap_means, dtype=float)
    oos = np.asarray(oos_capability, dtype=float)
    if boot.ndim != 2 or boot.shape[1] != len(primary) or oos.shape != primary.shape:
        raise ValueError("resolution inputs do not align")
    valid = np.flatnonzero(np.isfinite(primary))
    if len(valid) < 2:
        return pd.DataFrame()
    ordered = valid[np.argsort(primary[valid], kind="mergesort")]
    left = ordered[:-1]
    right = ordered[1:]
    if len(left) > int(maximum_pairs):
        positions = (
            np.linspace(0, len(left) - 1, int(maximum_pairs)).round().astype(int)
        )
        left = left[positions]
        right = right[positions]
    delta = boot[:, right] - boot[:, left]
    finite = np.isfinite(delta)
    count = finite.sum(axis=0)
    probability = np.divide(
        (np.where(finite, delta, -np.inf) > 0).sum(axis=0),
        count,
        out=np.full(len(left), np.nan),
        where=count > 0,
    )
    pair_se = np.nanstd(delta, axis=0, ddof=1)
    score_delta = primary[right] - primary[left]
    oos_delta = oos[right] - oos[left]
    return pd.DataFrame(
        {
            "left_candidate_index": left,
            "right_candidate_index": right,
            "inner_score_delta": score_delta,
            "pair_measurement_se": pair_se,
            "inner_probability_right_gt_left": probability,
            "oos_capability_delta": oos_delta,
            "oos_direction_agrees": np.sign(score_delta) == np.sign(oos_delta),
            "oos_is_descriptive_only": True,
        }
    )


def objective_disagreement_matrix(
    score_matrix: np.ndarray,
    *,
    objective_keys: Sequence[str],
) -> pd.DataFrame:
    """Vectorized pairwise Spearman geometry across objective columns."""

    values = np.asarray(score_matrix, dtype=float)
    keys = tuple(str(value) for value in objective_keys)
    if values.ndim != 2 or values.shape[1] != len(keys):
        raise ValueError("score_matrix must be candidate x objective")
    ranks = rankdata(values, axis=0, method="average", nan_policy="omit")
    rows: list[dict[str, object]] = []
    for left in range(len(keys)):
        for right in range(left + 1, len(keys)):
            mask = np.isfinite(ranks[:, left]) & np.isfinite(ranks[:, right])
            correlation = (
                float(np.corrcoef(ranks[mask, left], ranks[mask, right])[0, 1])
                if mask.sum() >= 3
                else np.nan
            )
            rows.append(
                {
                    "objective_left": keys[left],
                    "objective_right": keys[right],
                    "spearman": correlation,
                    "candidate_count": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def score_distribution(values: np.ndarray) -> Mapping[str, float | int]:
    data = np.asarray(values, dtype=float)
    finite = data[np.isfinite(data)]
    if not len(finite):
        return {
            "count": int(len(data)),
            "valid_ratio": 0.0,
            "unique_score_count": 0,
        }
    quantiles = np.quantile(finite, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    std = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
    centered = finite - finite.mean()
    skewness = float(np.mean(np.power(centered / std, 3))) if std > 0 else 0.0
    tail_threshold = float(np.quantile(np.abs(centered), 0.95))
    tail_concentration = float(
        np.abs(centered[np.abs(centered) >= tail_threshold]).sum()
        / max(np.abs(centered).sum(), np.finfo(float).eps)
    )
    rounded = np.round(finite, 12)
    _, counts = np.unique(rounded, return_counts=True)
    return {
        "count": int(len(data)),
        "valid_ratio": float(len(finite) / max(len(data), 1)),
        "mean": float(finite.mean()),
        "median": float(quantiles[3]),
        "std": std,
        "q01": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "q25": float(quantiles[2]),
        "q75": float(quantiles[4]),
        "q95": float(quantiles[5]),
        "q99": float(quantiles[6]),
        "skewness": skewness,
        "tail_concentration": tail_concentration,
        "tie_rate": float(counts[counts > 1].sum() / len(finite)),
        "unique_score_count": int(len(counts)),
    }


def percentile_transfer(
    score: np.ndarray,
    capabilities: pd.DataFrame,
    *,
    percentages: Sequence[float] = (0.01, 0.05, 0.10, 0.20),
) -> pd.DataFrame:
    primary = np.asarray(score, dtype=float)
    valid = np.flatnonzero(np.isfinite(primary))
    if not len(valid):
        return pd.DataFrame()
    ordered = valid[np.argsort(primary[valid], kind="mergesort")[::-1]]
    numeric = capabilities.select_dtypes(include=[np.number]).columns
    rows: list[dict[str, object]] = []
    for percentage in percentages:
        count = max(1, int(np.ceil(len(ordered) * float(percentage))))
        selected = capabilities.iloc[ordered[:count]]
        baseline = capabilities.iloc[valid]
        for name in numeric:
            top_value = float(pd.to_numeric(selected[name], errors="coerce").mean())
            baseline_value = float(
                pd.to_numeric(baseline[name], errors="coerce").mean()
            )
            rows.append(
                {
                    "percentile": float(percentage),
                    "candidate_count": count,
                    "capability": str(name),
                    "selected_mean": top_value,
                    "universe_mean": baseline_value,
                    "enrichment": top_value - baseline_value,
                }
            )
    return pd.DataFrame(rows)


def mutation_locality(
    parent_score: np.ndarray,
    child_score: np.ndarray,
) -> Mapping[str, float | int]:
    parent = np.asarray(parent_score, dtype=float)
    child = np.asarray(child_score, dtype=float)
    mask = np.isfinite(parent) & np.isfinite(child)
    if mask.sum() < 3:
        return {"pair_count": int(mask.sum()), "parent_child_spearman": np.nan}
    parent_rank = rankdata(parent[mask], method="average")
    child_rank = rankdata(child[mask], method="average")
    correlation = float(np.corrcoef(parent_rank, child_rank)[0, 1])
    delta = child[mask] - parent[mask]
    rank_turnover = float(
        np.mean(
            np.abs(
                parent_rank / max(len(parent_rank), 1)
                - child_rank / max(len(child_rank), 1)
            )
        )
    )
    return {
        "pair_count": int(mask.sum()),
        "parent_child_spearman": correlation,
        "mean_abs_score_delta": float(np.mean(np.abs(delta))),
        "median_abs_score_delta": float(np.median(np.abs(delta))),
        "local_rank_turnover": rank_turnover,
    }


def hierarchical_fold_seed_bootstrap(
    frame: pd.DataFrame,
    *,
    value_column: str,
    fold_column: str = "outer_fold",
    seed_column: str = "seed",
    repetitions: int = 4000,
    random_seed: int = 20261201,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fold-first, seed-within-fold bootstrap plus leave-one-fold-out rows."""

    table = frame.pivot(index=fold_column, columns=seed_column, values=value_column)
    values = table.to_numpy(dtype=float)
    fold_count, seed_count = values.shape
    if fold_count < 2 or seed_count < 1:
        raise ValueError("hierarchical bootstrap requires at least two folds")
    rng = np.random.default_rng(int(random_seed))
    fold_draw = rng.integers(0, fold_count, size=(int(repetitions), fold_count))
    seed_draw = rng.integers(
        0, seed_count, size=(int(repetitions), fold_count, seed_count)
    )
    sampled = values[fold_draw[..., None], seed_draw]
    bootstrap_mean = np.nanmean(sampled, axis=(1, 2))
    finite = bootstrap_mean[np.isfinite(bootstrap_mean)]
    point = float(np.nanmean(values))
    summary = pd.DataFrame(
        [
            {
                "value_column": value_column,
                "point_estimate": point,
                "ci90_low": float(np.quantile(finite, 0.05)),
                "ci90_high": float(np.quantile(finite, 0.95)),
                "ci95_low": float(np.quantile(finite, 0.025)),
                "ci95_high": float(np.quantile(finite, 0.975)),
                "fold_sign_positive": int((np.nanmean(values, axis=1) > 0).sum()),
                "fold_sign_negative": int((np.nanmean(values, axis=1) < 0).sum()),
                "seed_sign_positive": int((np.nanmean(values, axis=0) > 0).sum()),
                "seed_sign_negative": int((np.nanmean(values, axis=0) < 0).sum()),
                "fold_count": fold_count,
                "seed_count": seed_count,
                "bootstrap_repetitions": int(repetitions),
                "inference_unit": "outer_fold_x_seed",
                "candidate_iid_inference": False,
            }
        ]
    )
    lofo_rows = []
    for index, fold in enumerate(table.index.astype(str)):
        keep = np.arange(fold_count) != index
        lofo_rows.append(
            {
                "left_out_fold": fold,
                "estimate": float(np.nanmean(values[keep])),
                "full_estimate": point,
                "delta_from_full": float(np.nanmean(values[keep]) - point),
                "value_column": value_column,
            }
        )
    return summary, pd.DataFrame(lofo_rows)


def _row_nanmean(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    return np.divide(
        np.where(finite, values, 0.0).sum(axis=1),
        count,
        out=np.full(values.shape[0], np.nan),
        where=count > 0,
    )


__all__ = [
    "BootstrapMeasurement",
    "PairedBootstrapDifference",
    "adjacent_pair_resolution",
    "bootstrap_score_vectors",
    "hierarchical_fold_seed_bootstrap",
    "moving_block_bootstrap_measurement",
    "moving_block_sample_indices",
    "paired_bootstrap_difference",
    "mutation_locality",
    "objective_disagreement_matrix",
    "percentile_transfer",
    "score_distribution",
]
