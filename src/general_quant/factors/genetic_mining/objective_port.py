"""Task-neutral objective and ranking ports for the genetic search kernel.

The GP kernel owns proposals, lineage, budgets, and diversity.  A concrete
objective port owns measurement; a ranking policy owns all comparison rules.
The legacy raw RankIC adapter is intentionally isolated here so the kernel
does not import task-specific fitness implementations.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from .evaluator import VectorizedEvaluator
from .objectives import (
    NumericMeasurementGate,
    ObjectiveSpec,
    evaluate_objective_batch,
)
from .panel import PanelSnapshot
from .prime_metrics import bootstrap_score_vectors, paired_bootstrap_difference
from .syntax import AstNode


@dataclass(frozen=True)
class ComparatorContract:
    """Fully explicit ordering semantics persisted with every formal run."""

    policy_id: str
    primary_score: str
    primary_direction: str
    tie_policy: str
    secondary_policy: tuple[str, ...] = ()
    complexity_policy: str = "none"
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        if self.primary_direction not in {"maximize", "minimize"}:
            raise ValueError("primary_direction must be maximize or minimize")
        if float(self.epsilon) < 0:
            raise ValueError("comparator epsilon cannot be negative")

    def as_record(self) -> dict[str, Any]:
        row = asdict(self)
        row["secondary_policy"] = list(self.secondary_policy)
        return row


@dataclass(frozen=True)
class RankingDecision:
    """One auditable pairwise comparison; negative means left ranks first."""

    comparison: int
    primary_score_left: float
    primary_score_right: float
    primary_score_delta: float
    epsilon: float
    primary_resolved: bool
    parsimony_used: bool
    secondary_policy_used: str
    reason: str
    bootstrap_delta_mean: float = np.nan
    bootstrap_delta_se: float = np.nan
    ci90_low: float = np.nan
    ci90_high: float = np.nan
    statistical_tie: bool = False
    secondary_score_left: float = np.nan
    secondary_score_right: float = np.nan
    secondary_score_delta: float = np.nan
    secondary_resolved: bool = False
    intervention: bool = False

    def __post_init__(self) -> None:
        if self.comparison not in {-1, 0, 1}:
            raise ValueError("comparison must be -1, 0, or 1")


class RankingPolicy(ABC):
    """Comparison policy independent from objective measurement."""

    contract: ComparatorContract

    @abstractmethod
    def decide(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        """Return a deterministic ordering decision for two full metrics."""

    def compare(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> int:
        return self.decide(
            left,
            right,
            left_complexity=left_complexity,
            right_complexity=right_complexity,
        ).comparison

    def parent_child_decision(
        self,
        child: Any,
        parent: Any,
        *,
        child_complexity: float,
        parent_complexity: float,
    ) -> tuple[bool, RankingDecision]:
        decision = self.decide(
            child,
            parent,
            left_complexity=child_complexity,
            right_complexity=parent_complexity,
        )
        return decision.comparison < 0, decision


def _score(metric: Any) -> float:
    value = float(getattr(metric, "primary_score"))
    return value if np.isfinite(value) else -np.inf


def _valid(metric: Any) -> bool:
    return bool(getattr(metric, "valid", False))


@dataclass(frozen=True)
class PrimaryOnlyRankingPolicy(RankingPolicy):
    """P0: rank only by the objective's primary score."""

    primary_score_name: str = "inner_score"
    contract: ComparatorContract = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "contract",
            ComparatorContract(
                policy_id="P0_PRIMARY_ONLY",
                primary_score=self.primary_score_name,
                primary_direction="maximize",
                tie_policy="exact_primary_tie_then_expression_hash",
                secondary_policy=(),
                complexity_policy="none",
                epsilon=0.0,
            ),
        )

    def decide(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        del left_complexity, right_complexity
        left_valid = _valid(left)
        right_valid = _valid(right)
        left_score = _score(left)
        right_score = _score(right)
        delta = left_score - right_score
        if left_valid != right_valid:
            comparison = -1 if left_valid else 1
            reason = "validity"
        elif not left_valid:
            comparison = 0
            reason = "both_invalid"
        elif delta > 0:
            comparison = -1
            reason = "primary_score"
        elif delta < 0:
            comparison = 1
            reason = "primary_score"
        else:
            comparison = 0
            reason = "exact_primary_tie"
        return RankingDecision(
            comparison,
            left_score,
            right_score,
            delta,
            0.0,
            bool(delta != 0 and left_valid and right_valid),
            False,
            "none",
            reason,
        )


@dataclass(frozen=True)
class UncertaintyParsimonyRankingPolicy(RankingPolicy):
    """P1: use lower complexity only inside an inner-only uncertainty band."""

    epsilon: float
    primary_score_name: str = "inner_score"
    contract: ComparatorContract = field(init=False)

    def __post_init__(self) -> None:
        epsilon = float(self.epsilon)
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("P1 epsilon must be finite and non-negative")
        object.__setattr__(
            self,
            "contract",
            ComparatorContract(
                policy_id="P1_UNCERTAINTY_PARSIMONY",
                primary_score=self.primary_score_name,
                primary_direction="maximize",
                tie_policy="absolute_primary_delta_le_inner_uncertainty",
                secondary_policy=(),
                complexity_policy="prefer_lower_complexity_within_epsilon",
                epsilon=epsilon,
            ),
        )

    def decide(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        left_valid = _valid(left)
        right_valid = _valid(right)
        left_score = _score(left)
        right_score = _score(right)
        delta = left_score - right_score
        epsilon = float(self.epsilon)
        primary_resolved = bool(left_valid and right_valid and abs(delta) > epsilon)
        parsimony_used = False
        if left_valid != right_valid:
            comparison = -1 if left_valid else 1
            reason = "validity"
        elif not left_valid:
            comparison = 0
            reason = "both_invalid"
        elif primary_resolved:
            comparison = -1 if delta > 0 else 1
            reason = "primary_score_resolved"
        elif left_complexity < right_complexity:
            comparison = -1
            parsimony_used = True
            reason = "parsimony_within_epsilon"
        elif left_complexity > right_complexity:
            comparison = 1
            parsimony_used = True
            reason = "parsimony_within_epsilon"
        else:
            comparison = 0
            parsimony_used = True
            reason = "complexity_tie_within_epsilon"
        return RankingDecision(
            comparison,
            left_score,
            right_score,
            delta,
            epsilon,
            primary_resolved,
            parsimony_used,
            "none",
            reason,
        )


class PairwiseUncertaintyRankingPolicy(RankingPolicy):
    """Shared-bank paired 90% CI comparator with candidate/pair memoization."""

    def __init__(
        self,
        *,
        sample_indices: np.ndarray,
        month_mask: np.ndarray,
        policy_id: str = "PAIRWISE_UNCERTAINTY_CI90",
        primary_score_name: str = "inner_score",
    ) -> None:
        indices = np.asarray(sample_indices, dtype=int)
        mask = np.asarray(month_mask, dtype=bool)
        if indices.ndim != 2 or mask.ndim != 1:
            raise ValueError("pairwise comparator draw bank/mask shapes are invalid")
        if int(mask.sum()) < 2 or indices.max(initial=-1) >= int(mask.sum()):
            raise ValueError(
                "pairwise comparator bank does not align with inner months"
            )
        self.sample_indices = indices
        self.month_mask = mask
        self.contract = ComparatorContract(
            policy_id=policy_id,
            primary_score=primary_score_name,
            primary_direction="maximize",
            tie_policy="paired_moving_block_bootstrap_ci90_contains_zero",
            secondary_policy=(),
            complexity_policy="none",
            epsilon=0.0,
        )
        self._monthly_cache: dict[tuple[str, str], np.ndarray] = {}
        self._bootstrap_cache: dict[tuple[str, str], np.ndarray] = {}
        self._pair_cache: dict[tuple[str, str, str], Any] = {}

    @staticmethod
    def _candidate_id(metric: Any) -> str:
        return str(getattr(metric, "expression_hash"))

    @staticmethod
    def _attribute_score(metric: Any, attribute: str) -> float:
        value = float(getattr(metric, attribute))
        return value if np.isfinite(value) else -np.inf

    def _bootstrap_vector(self, metric: Any, attribute: str) -> np.ndarray:
        candidate_id = self._candidate_id(metric)
        cache_key = (attribute, candidate_id)
        if cache_key not in self._bootstrap_cache:
            monthly_attribute = (
                "monthly_score"
                if attribute == "primary_score"
                else "secondary_monthly_score"
            )
            monthly = np.asarray(getattr(metric, monthly_attribute), dtype=float)
            if monthly.shape != self.month_mask.shape:
                raise ValueError(
                    "candidate monthly score does not align with inner mask"
                )
            selected = np.asarray(monthly[self.month_mask], dtype=float)
            self._monthly_cache[cache_key] = selected
            self._bootstrap_cache[cache_key] = bootstrap_score_vectors(
                selected[None, :], self.sample_indices
            )[:, 0]
        return self._bootstrap_cache[cache_key]

    def _paired(self, left: Any, right: Any, attribute: str) -> Any:
        left_id = self._candidate_id(left)
        right_id = self._candidate_id(right)
        direct = left_id <= right_id
        first, second = (left, right) if direct else (right, left)
        key = (attribute, self._candidate_id(first), self._candidate_id(second))
        if key not in self._pair_cache:
            self._pair_cache[key] = paired_bootstrap_difference(
                self._attribute_score(first, attribute),
                self._attribute_score(second, attribute),
                self._bootstrap_vector(first, attribute),
                self._bootstrap_vector(second, attribute),
            )
        result = self._pair_cache[key]
        if direct:
            return result
        return type(result)(
            raw_delta=-float(result.raw_delta),
            bootstrap_delta_mean=-float(result.bootstrap_delta_mean),
            bootstrap_delta_se=float(result.bootstrap_delta_se),
            ci90_low=-float(result.ci90_high),
            ci90_high=-float(result.ci90_low),
            primary_resolved=bool(result.primary_resolved),
            statistical_tie=bool(result.statistical_tie),
            winner=-int(result.winner),
        )

    def decide(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        del left_complexity, right_complexity
        left_valid = _valid(left)
        right_valid = _valid(right)
        left_score = _score(left)
        right_score = _score(right)
        raw_delta = left_score - right_score
        if left_valid != right_valid:
            return RankingDecision(
                -1 if left_valid else 1,
                left_score,
                right_score,
                raw_delta,
                0.0,
                True,
                False,
                "none",
                "validity",
            )
        if not left_valid:
            return RankingDecision(
                0,
                left_score,
                right_score,
                raw_delta,
                0.0,
                False,
                False,
                "none",
                "both_invalid",
                statistical_tie=True,
            )
        paired = self._paired(left, right, "primary_score")
        return RankingDecision(
            int(paired.winner),
            left_score,
            right_score,
            float(paired.raw_delta),
            0.0,
            bool(paired.primary_resolved),
            False,
            "none",
            "primary_ci90_resolved" if paired.primary_resolved else "statistical_tie",
            bootstrap_delta_mean=float(paired.bootstrap_delta_mean),
            bootstrap_delta_se=float(paired.bootstrap_delta_se),
            ci90_low=float(paired.ci90_low),
            ci90_high=float(paired.ci90_high),
            statistical_tie=bool(paired.statistical_tie),
        )

    def cache_diagnostics(self) -> Mapping[str, int]:
        return {
            "candidate_monthly_score_cache_entries": len(self._monthly_cache),
            "candidate_bootstrap_score_cache_entries": len(self._bootstrap_cache),
            "pair_result_cache_entries": len(self._pair_cache),
            "bootstrap_draw_count": int(self.sample_indices.shape[0]),
        }


class HierarchicalPairwiseRankingPolicy(PairwiseUncertaintyRankingPolicy):
    """F1 primary; use one task-specific objective only on F1 CI ties."""

    def __init__(
        self,
        *,
        sample_indices: np.ndarray,
        month_mask: np.ndarray,
        secondary_objective_id: str,
    ) -> None:
        super().__init__(
            sample_indices=sample_indices,
            month_mask=month_mask,
            policy_id=f"HIERARCHICAL_F1_{secondary_objective_id}_CI90",
            primary_score_name="F1",
        )
        self.secondary_objective_id = str(secondary_objective_id)
        self.contract = ComparatorContract(
            policy_id=f"HIERARCHICAL_F1_{self.secondary_objective_id}_CI90",
            primary_score="F1",
            primary_direction="maximize",
            tie_policy="paired_F1_ci90_then_paired_secondary_ci90",
            secondary_policy=(self.secondary_objective_id,),
            complexity_policy="none",
            epsilon=0.0,
        )

    def decide(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        primary = super().decide(
            left,
            right,
            left_complexity=left_complexity,
            right_complexity=right_complexity,
        )
        if primary.comparison != 0 or not primary.statistical_tie:
            return primary
        if not (_valid(left) and _valid(right)):
            return primary
        secondary = self._paired(left, right, "secondary_score")
        left_secondary = self._attribute_score(left, "secondary_score")
        right_secondary = self._attribute_score(right, "secondary_score")
        return RankingDecision(
            int(secondary.winner),
            primary.primary_score_left,
            primary.primary_score_right,
            primary.primary_score_delta,
            0.0,
            False,
            False,
            self.secondary_objective_id,
            "secondary_ci90_resolved"
            if secondary.primary_resolved
            else "primary_and_secondary_statistical_tie",
            bootstrap_delta_mean=primary.bootstrap_delta_mean,
            bootstrap_delta_se=primary.bootstrap_delta_se,
            ci90_low=primary.ci90_low,
            ci90_high=primary.ci90_high,
            statistical_tie=True,
            secondary_score_left=left_secondary,
            secondary_score_right=right_secondary,
            secondary_score_delta=float(secondary.raw_delta),
            secondary_resolved=bool(secondary.primary_resolved),
            intervention=bool(secondary.primary_resolved),
        )


@dataclass(frozen=True)
class LegacyRawRankingPolicy(RankingPolicy):
    """Explicit compatibility contract reproducing the historical engine."""

    robust_tolerance: float = 0.0025
    parent_improvement_threshold: float = 0.0025
    parent_neutral_tolerance: float = 0.0025
    parent_parsimony_ratio: float = 0.90
    parent_novelty_margin: float = 0.05
    contract: ComparatorContract = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "contract",
            ComparatorContract(
                policy_id="LEGACY_RAW_RANKIC_V1_EXPLICIT",
                primary_score="robust_ic",
                primary_direction="maximize",
                tie_policy="absolute_delta_below_0.0025",
                secondary_policy=(
                    "median_fold_icir",
                    "positive_month_ratio",
                    "incremental_ic",
                    "novelty",
                    "negative_complexity",
                ),
                complexity_policy="legacy_negative_complexity_last_secondary",
                epsilon=float(self.robust_tolerance),
            ),
        )

    def decide(
        self,
        left: Any,
        right: Any,
        *,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        del left_complexity, right_complexity
        left_score = float(getattr(left, "robust_ic", np.nan))
        right_score = float(getattr(right, "robust_ic", np.nan))
        delta = left_score - right_score
        if left.fitness.better_than(
            right.fitness, robust_tolerance=float(self.robust_tolerance)
        ):
            comparison = -1
        elif right.fitness.better_than(
            left.fitness, robust_tolerance=float(self.robust_tolerance)
        ):
            comparison = 1
        else:
            comparison = 0
        primary_resolved = bool(
            _valid(left)
            and _valid(right)
            and np.isfinite(delta)
            and abs(delta) >= float(self.robust_tolerance)
        )
        return RankingDecision(
            comparison,
            left_score,
            right_score,
            delta,
            float(self.robust_tolerance),
            primary_resolved,
            False,
            "none" if primary_resolved else "legacy_secondary_tuple",
            "legacy_fitness_tuple",
        )

    def parent_child_decision(
        self,
        child: Any,
        parent: Any,
        *,
        child_complexity: float,
        parent_complexity: float,
    ) -> tuple[bool, RankingDecision]:
        child_score = float(getattr(child, "robust_ic", np.nan))
        parent_score = float(getattr(parent, "robust_ic", np.nan))
        improvement = child_score - parent_score
        similar = abs(improvement) < float(self.parent_neutral_tolerance)
        parsimony = bool(
            similar
            and child_complexity
            <= parent_complexity * float(self.parent_parsimony_ratio)
        )
        novelty = bool(
            similar
            and float(getattr(child, "novelty", -np.inf))
            >= float(getattr(parent, "novelty", -np.inf))
            + float(self.parent_novelty_margin)
        )
        if improvement >= float(self.parent_improvement_threshold):
            won = True
            reason = "legacy_primary_improvement"
        elif parsimony:
            won = True
            reason = "legacy_parent_parsimony"
        elif novelty:
            won = True
            reason = "legacy_parent_novelty"
        else:
            won = False
            reason = "legacy_parent_rejected"
        return won, RankingDecision(
            -1 if won else 1,
            child_score,
            parent_score,
            improvement,
            float(self.parent_neutral_tolerance),
            bool(improvement >= float(self.parent_improvement_threshold)),
            parsimony,
            "novelty" if novelty else "none",
            reason,
        )


class ObjectivePort(ABC):
    """Opaque task measurement boundary consumed by :class:`GeneticSearch`."""

    objective_id: str

    @abstractmethod
    def prepare_context(
        self,
        *,
        snapshot: PanelSnapshot,
        evaluator: VectorizedEvaluator,
        folds: Sequence[Any] | None,
        gates: Any | None,
    ) -> Any:
        """Build an immutable, task-owned context before proposal evaluation."""

    @abstractmethod
    def evaluate_fast_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: Any,
    ) -> tuple[Any, ...]:
        """Return cheap gate/shortlist metrics for one vectorized batch."""

    @abstractmethod
    def evaluate_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: Any,
        archive_values: np.ndarray | None,
    ) -> tuple[Any, ...]:
        """Return full objective metrics for one vectorized batch."""

    def evaluate_candidate(
        self,
        *,
        expression: AstNode,
        values: np.ndarray,
        context: Any,
        archive_values: np.ndarray | None = None,
    ) -> Any:
        batch = self.evaluate_batch(
            expressions=(expression,),
            values=np.asarray(values, dtype=float)[None, ...],
            context=context,
            archive_values=archive_values,
        )
        return batch[0]

    @abstractmethod
    def fast_sort_key(self, metric: Any) -> tuple[float, ...]:
        """Return a deterministic descending shortlist key."""

    @abstractmethod
    def primary_score(self, metric: Any) -> float:
        """Return the one score optimized by the active ranking policy."""

    def compare(
        self,
        left: Any,
        right: Any,
        *,
        ranking_policy: RankingPolicy,
        left_complexity: float,
        right_complexity: float,
    ) -> RankingDecision:
        return ranking_policy.decide(
            left,
            right,
            left_complexity=left_complexity,
            right_complexity=right_complexity,
        )

    def diagnostics(self, metric: Any) -> Mapping[str, Any]:
        as_record = getattr(metric, "as_record", None)
        return dict(as_record()) if callable(as_record) else dict(vars(metric))


@dataclass(frozen=True)
class _RawContext:
    snapshot: PanelSnapshot
    evaluator: VectorizedEvaluator
    folds: tuple[Any, ...]
    gates: Any


class RawRankICObjectivePort(ObjectivePort):
    """Historical Raw-RankIC implementation behind the generic port."""

    objective_id = "industry_raw_rankic_v1"

    def prepare_context(
        self,
        *,
        snapshot: PanelSnapshot,
        evaluator: VectorizedEvaluator,
        folds: Sequence[Any] | None,
        gates: Any | None,
    ) -> _RawContext:
        from .fitness import DEFAULT_FOLDS, NumericGateConfig

        return _RawContext(
            snapshot,
            evaluator,
            tuple(DEFAULT_FOLDS if folds is None else folds),
            NumericGateConfig() if gates is None else gates,
        )

    def evaluate_fast_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _RawContext,
    ) -> tuple[Any, ...]:
        from .fitness import evaluate_fast_batch

        return evaluate_fast_batch(
            expressions=expressions,
            values=values,
            snapshot=context.snapshot,
            evaluator=context.evaluator,
            folds=context.folds,
            gates=context.gates,
        )

    def evaluate_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _RawContext,
        archive_values: np.ndarray | None,
    ) -> tuple[Any, ...]:
        from .fitness import evaluate_fitness_batch

        return evaluate_fitness_batch(
            expressions=expressions,
            values=values,
            snapshot=context.snapshot,
            evaluator=context.evaluator,
            folds=context.folds,
            gates=context.gates,
            archive_values=archive_values,
        )

    def fast_sort_key(self, metric: Any) -> tuple[float, ...]:
        return tuple(metric.sort_key)

    def primary_score(self, metric: Any) -> float:
        return float(metric.robust_ic)


@dataclass(frozen=True)
class ObjectiveFastMetric:
    expression_hash: str
    valid: bool
    failure_code: str | None
    direction: float
    primary_score: float
    calibration_score: float
    coverage_mean: float
    valid_month_ratio: float
    complexity: float
    phenotype_hash: str

    @property
    def sort_key(self) -> tuple[float, ...]:
        return (
            float(self.valid),
            self.primary_score if np.isfinite(self.primary_score) else -np.inf,
            self.calibration_score if np.isfinite(self.calibration_score) else -np.inf,
            self.coverage_mean,
            -self.complexity,
        )


@dataclass(frozen=True)
class ObjectiveMetric:
    expression_hash: str
    objective_id: str
    valid: bool
    failure_code: str | None
    direction: float
    primary_score: float
    calibration_score: float
    novelty: float
    max_corr_archive: float
    complexity: float
    node_count: int
    depth: int
    phenotype_hash: str
    monthly_score: np.ndarray = field(repr=False)
    measurement: Mapping[str, Any] = field(default_factory=dict, repr=False)
    secondary_objective_id: str | None = None
    secondary_score: float = np.nan
    secondary_monthly_score: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=float), repr=False
    )

    @property
    def robust_ic(self) -> float:
        """Compatibility alias for observation-only legacy workers."""

        return self.primary_score

    def as_record(self) -> dict[str, Any]:
        return {
            "expression_hash": self.expression_hash,
            "objective_id": self.objective_id,
            "valid": self.valid,
            "failure_code": self.failure_code,
            "direction": self.direction,
            "primary_score": self.primary_score,
            "calibration_score": self.calibration_score,
            "novelty": self.novelty,
            "max_corr_archive": self.max_corr_archive,
            "complexity": self.complexity,
            "node_count": self.node_count,
            "depth": self.depth,
            "phenotype_hash": self.phenotype_hash,
            "secondary_objective_id": self.secondary_objective_id,
            "secondary_score": self.secondary_score,
            **dict(self.measurement),
        }


@dataclass(frozen=True)
class _VectorContext:
    spec: ObjectiveSpec
    target: np.ndarray
    eligibility: np.ndarray
    calibration_mask: np.ndarray
    validation_mask: np.ndarray
    gates: NumericMeasurementGate


@dataclass(frozen=True)
class _HierarchicalVectorContext:
    primary_spec: ObjectiveSpec
    secondary_spec: ObjectiveSpec
    target: np.ndarray
    eligibility: np.ndarray
    calibration_mask: np.ndarray
    validation_mask: np.ndarray
    gates: NumericMeasurementGate


class VectorizedObjectivePort(ObjectivePort):
    """Batch objective implementation used by F0/F1/F3 formal searches."""

    def __init__(
        self,
        *,
        spec: ObjectiveSpec,
        target: np.ndarray,
        eligibility: np.ndarray,
        calibration_mask: np.ndarray,
        validation_mask: np.ndarray,
        gates: NumericMeasurementGate = NumericMeasurementGate(),
    ) -> None:
        self.objective_id = spec.objective_id
        self._spec = spec
        self._target = np.asarray(target, dtype=float)
        self._eligibility = np.asarray(eligibility, dtype=bool)
        self._calibration_mask = np.asarray(calibration_mask, dtype=bool)
        self._validation_mask = np.asarray(validation_mask, dtype=bool)
        self._gates = gates

    def prepare_context(
        self,
        *,
        snapshot: PanelSnapshot,
        evaluator: VectorizedEvaluator,
        folds: Sequence[Any] | None,
        gates: Any | None,
    ) -> _VectorContext:
        del evaluator, folds
        shape = snapshot.monthly_shape
        if self._target.shape != shape or self._eligibility.shape != shape:
            raise ValueError(
                "objective target/eligibility does not align with snapshot"
            )
        if self._calibration_mask.shape != (
            shape[0],
        ) or self._validation_mask.shape != (shape[0],):
            raise ValueError("objective masks do not align with snapshot months")
        if np.any(self._calibration_mask & self._validation_mask):
            raise ValueError("calibration and validation masks must be disjoint")
        resolved_gates = self._gates if gates is None else gates
        if not isinstance(resolved_gates, NumericMeasurementGate):
            raise TypeError("VectorizedObjectivePort requires NumericMeasurementGate")
        return _VectorContext(
            self._spec,
            self._target,
            self._eligibility,
            self._calibration_mask,
            self._validation_mask,
            resolved_gates,
        )

    def _measure(
        self,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _VectorContext,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        measured = evaluate_objective_batch(
            np.asarray(values, dtype=float),
            context.target,
            context.eligibility,
            calibration_mask=context.calibration_mask,
            validation_mask=context.validation_mask,
            oos_mask=np.zeros_like(context.validation_mask),
            spec=context.spec,
            gates=context.gates,
            require_oos_for_valid=False,
        )
        if len(measured.summary) != len(expressions):
            raise RuntimeError("objective measurement batch identity mismatch")
        ranks = rankdata(
            np.asarray(values, dtype=float),
            axis=-1,
            method="average",
            nan_policy="omit",
        )
        phenotype = np.asarray([_phenotype_hash(row) for row in ranks], dtype=object)
        return measured, ranks, phenotype

    def evaluate_fast_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _VectorContext,
    ) -> tuple[ObjectiveFastMetric, ...]:
        measured, _ranks, phenotype = self._measure(expressions, values, context)
        rows = measured.summary.reset_index(drop=True)
        return tuple(
            ObjectiveFastMetric(
                expression.structural_hash,
                bool(row.measurement_valid),
                str(row.failure_code) or None,
                float(row.direction),
                float(row.inner_score),
                float(row.calibration_score),
                float(row.coverage_mean),
                float(row.valid_month_ratio),
                float(expression.complexity),
                str(phenotype[index]),
            )
            for index, (expression, row) in enumerate(
                zip(expressions, rows.itertuples(index=False), strict=True)
            )
        )

    def evaluate_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _VectorContext,
        archive_values: np.ndarray | None,
    ) -> tuple[ObjectiveMetric, ...]:
        measured, ranks, phenotype = self._measure(expressions, values, context)
        max_corr = _max_pairwise_rank_correlation(ranks, archive_values)
        novelty = np.where(np.isfinite(max_corr), 1.0 - max_corr, 1.0)
        rows = measured.summary.reset_index(drop=True)
        output: list[ObjectiveMetric] = []
        for index, (expression, row) in enumerate(
            zip(expressions, rows.to_dict("records"), strict=True)
        ):
            output.append(
                ObjectiveMetric(
                    expression.structural_hash,
                    context.spec.objective_id,
                    bool(row["measurement_valid"]),
                    str(row["failure_code"]) or None,
                    float(row["direction"]),
                    float(row["inner_score"]),
                    float(row["calibration_score"]),
                    float(novelty[index]),
                    float(max_corr[index]) if np.isfinite(max_corr[index]) else np.nan,
                    float(expression.complexity),
                    int(expression.node_count),
                    int(expression.depth),
                    str(phenotype[index]),
                    np.asarray(measured.monthly_score[index], dtype=float),
                    row,
                )
            )
        return tuple(output)

    def fast_sort_key(self, metric: ObjectiveFastMetric) -> tuple[float, ...]:
        return metric.sort_key

    def primary_score(self, metric: ObjectiveMetric) -> float:
        return float(metric.primary_score)


class HierarchicalVectorizedObjectivePort(VectorizedObjectivePort):
    """Measure F1 and one rank-based Top-K secondary under one orientation."""

    def __init__(
        self,
        *,
        primary_spec: ObjectiveSpec,
        secondary_spec: ObjectiveSpec,
        target: np.ndarray,
        eligibility: np.ndarray,
        calibration_mask: np.ndarray,
        validation_mask: np.ndarray,
        gates: NumericMeasurementGate = NumericMeasurementGate(),
    ) -> None:
        if primary_spec.family != "rank_ic":
            raise ValueError("hierarchical primary must be F1 rank_ic")
        if secondary_spec.family not in {"soft_topk_rank", "excess_rank_ndcg"}:
            raise ValueError("hierarchical secondary must be F4 or F5")
        super().__init__(
            spec=primary_spec,
            target=target,
            eligibility=eligibility,
            calibration_mask=calibration_mask,
            validation_mask=validation_mask,
            gates=gates,
        )
        self.objective_id = f"{primary_spec.objective_id}+{secondary_spec.objective_id}"
        self._secondary_spec = secondary_spec

    def prepare_context(
        self,
        *,
        snapshot: PanelSnapshot,
        evaluator: VectorizedEvaluator,
        folds: Sequence[Any] | None,
        gates: Any | None,
    ) -> _HierarchicalVectorContext:
        primary = super().prepare_context(
            snapshot=snapshot,
            evaluator=evaluator,
            folds=folds,
            gates=gates,
        )
        return _HierarchicalVectorContext(
            primary.spec,
            self._secondary_spec,
            primary.target,
            primary.eligibility,
            primary.calibration_mask,
            primary.validation_mask,
            primary.gates,
        )

    def _hierarchical_measure(
        self,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _HierarchicalVectorContext,
    ) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        factors = np.asarray(values, dtype=float)
        primary = evaluate_objective_batch(
            factors,
            context.target,
            context.eligibility,
            calibration_mask=context.calibration_mask,
            validation_mask=context.validation_mask,
            oos_mask=np.zeros_like(context.validation_mask),
            spec=context.primary_spec,
            gates=context.gates,
            require_oos_for_valid=False,
        )
        secondary = evaluate_objective_batch(
            factors,
            context.target,
            context.eligibility,
            calibration_mask=context.calibration_mask,
            validation_mask=context.validation_mask,
            oos_mask=np.zeros_like(context.validation_mask),
            spec=context.secondary_spec,
            gates=context.gates,
            require_oos_for_valid=False,
            fixed_direction=primary.direction,
        )
        ranks = rankdata(factors, axis=-1, method="average", nan_policy="omit")
        phenotype = np.asarray([_phenotype_hash(row) for row in ranks], dtype=object)
        if len(primary.summary) != len(expressions) or len(secondary.summary) != len(
            expressions
        ):
            raise RuntimeError("hierarchical measurement batch identity mismatch")
        return primary, secondary, ranks, phenotype

    def evaluate_fast_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _HierarchicalVectorContext,
    ) -> tuple[ObjectiveFastMetric, ...]:
        primary, secondary, _ranks, phenotype = self._hierarchical_measure(
            expressions, values, context
        )
        primary_rows = primary.summary.reset_index(drop=True)
        secondary_rows = secondary.summary.reset_index(drop=True)
        return tuple(
            ObjectiveFastMetric(
                expression.structural_hash,
                bool(row.measurement_valid)
                and bool(secondary_rows.loc[index, "measurement_valid"]),
                (
                    str(row.failure_code) or None
                    if not bool(row.measurement_valid)
                    else str(secondary_rows.loc[index, "failure_code"]) or None
                ),
                float(row.direction),
                float(row.inner_score),
                float(row.calibration_score),
                float(row.coverage_mean),
                float(row.valid_month_ratio),
                float(expression.complexity),
                str(phenotype[index]),
            )
            for index, (expression, row) in enumerate(
                zip(expressions, primary_rows.itertuples(index=False), strict=True)
            )
        )

    def evaluate_batch(
        self,
        *,
        expressions: Sequence[AstNode],
        values: np.ndarray,
        context: _HierarchicalVectorContext,
        archive_values: np.ndarray | None,
    ) -> tuple[ObjectiveMetric, ...]:
        primary, secondary, ranks, phenotype = self._hierarchical_measure(
            expressions, values, context
        )
        max_corr = _max_pairwise_rank_correlation(ranks, archive_values)
        novelty = np.where(np.isfinite(max_corr), 1.0 - max_corr, 1.0)
        primary_rows = primary.summary.reset_index(drop=True).to_dict("records")
        secondary_rows = secondary.summary.reset_index(drop=True).to_dict("records")
        output: list[ObjectiveMetric] = []
        for index, expression in enumerate(expressions):
            p_row = primary_rows[index]
            s_row = secondary_rows[index]
            measurement = {
                **p_row,
                **{f"primary_{name}": value for name, value in p_row.items()},
                **{f"secondary_{name}": value for name, value in s_row.items()},
            }
            valid = bool(p_row["measurement_valid"]) and bool(
                s_row["measurement_valid"]
            )
            failure = (
                ""
                if valid
                else str(
                    p_row["failure_code"]
                    if not bool(p_row["measurement_valid"])
                    else s_row["failure_code"]
                )
            )
            output.append(
                ObjectiveMetric(
                    expression_hash=expression.structural_hash,
                    objective_id=self.objective_id,
                    valid=valid,
                    failure_code=failure or None,
                    direction=float(p_row["direction"]),
                    primary_score=float(p_row["inner_score"]),
                    calibration_score=float(p_row["calibration_score"]),
                    novelty=float(novelty[index]),
                    max_corr_archive=float(max_corr[index])
                    if np.isfinite(max_corr[index])
                    else np.nan,
                    complexity=float(expression.complexity),
                    node_count=int(expression.node_count),
                    depth=int(expression.depth),
                    phenotype_hash=str(phenotype[index]),
                    monthly_score=np.asarray(primary.monthly_score[index], dtype=float),
                    measurement=measurement,
                    secondary_objective_id=context.secondary_spec.objective_id,
                    secondary_score=float(s_row["inner_score"]),
                    secondary_monthly_score=np.asarray(
                        secondary.monthly_score[index], dtype=float
                    ),
                )
            )
        return tuple(output)


def _phenotype_hash(ranks: np.ndarray) -> str:
    normalized = np.nan_to_num(ranks, nan=-9999.0).astype(np.float32, copy=False)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def _max_pairwise_rank_correlation(
    candidate_ranks: np.ndarray,
    archive_values: np.ndarray | None,
) -> np.ndarray:
    """Vectorized candidate×archive masked Spearman correlation maxima."""

    candidates = np.asarray(candidate_ranks, dtype=float)
    if archive_values is None or np.asarray(archive_values).size == 0:
        return np.full(candidates.shape[0], np.nan)
    archive = np.asarray(archive_values, dtype=float)
    if archive.ndim == 2:
        archive = archive[None, ...]
    archive_ranks = rankdata(archive, axis=-1, method="average", nan_policy="omit")
    x = candidates.reshape(candidates.shape[0], -1)
    y = archive_ranks.reshape(archive_ranks.shape[0], -1)
    mx = np.isfinite(x).astype(float)
    my = np.isfinite(y).astype(float)
    x0 = np.nan_to_num(x, nan=0.0)
    y0 = np.nan_to_num(y, nan=0.0)
    count = mx @ my.T
    sum_x = x0 @ my.T
    sum_y = mx @ y0.T
    sum_x2 = np.square(x0) @ my.T
    sum_y2 = mx @ np.square(y0).T
    cross = x0 @ y0.T
    mean_term = np.divide(
        sum_x * sum_y,
        count,
        out=np.zeros_like(cross),
        where=count > 0,
    )
    covariance = cross - mean_term
    var_x = sum_x2 - np.divide(
        np.square(sum_x), count, out=np.zeros_like(sum_x2), where=count > 0
    )
    var_y = sum_y2 - np.divide(
        np.square(sum_y), count, out=np.zeros_like(sum_y2), where=count > 0
    )
    correlation = np.divide(
        covariance,
        np.sqrt(np.maximum(var_x, 0.0) * np.maximum(var_y, 0.0)),
        out=np.full_like(covariance, np.nan),
        where=(count >= 8) & (var_x > 0) & (var_y > 0),
    )
    return np.nanmax(np.abs(correlation), axis=1)


__all__ = [
    "ComparatorContract",
    "HierarchicalPairwiseRankingPolicy",
    "HierarchicalVectorizedObjectivePort",
    "LegacyRawRankingPolicy",
    "ObjectiveFastMetric",
    "ObjectiveMetric",
    "ObjectivePort",
    "PairwiseUncertaintyRankingPolicy",
    "PrimaryOnlyRankingPolicy",
    "RankingDecision",
    "RankingPolicy",
    "RawRankICObjectivePort",
    "UncertaintyParsimonyRankingPolicy",
    "VectorizedObjectivePort",
]
