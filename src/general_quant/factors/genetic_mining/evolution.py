"""Minimal typed genetic search built on the vectorized evaluator."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from functools import cmp_to_key
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

from .evaluator import EvaluationProfile, VectorizedEvaluator
from .objective_port import (
    LegacyRawRankingPolicy,
    ObjectivePort,
    RankingPolicy,
    RawRankICObjectivePort,
)
from .operators import OPERATOR_REGISTRY, WINDOWS
from .panel import PanelSnapshot
from .syntax import AstNode, canonicalize
from .terminals import TerminalSpec


CHECKPOINT_SCHEMA_VERSION = "industry_genetic_checkpoint_v1"


@dataclass(frozen=True)
class SearchConfig:
    initial_candidate_reservoir: int = 6000
    population_size: int = 1200
    generations: int = 15
    tournament_size: int = 7
    elitism_rate: float = 0.05
    init_depth_min: int = 2
    init_depth_max: int = 4
    init_max_nodes: int = 13
    max_depth: int = 5
    max_nodes: int = 17
    max_complexity: float = 24.0
    max_ts_operator_count: int = 4
    max_binary_ts_operator_count: int = 2
    max_cs_operator_count: int = 2
    max_global_state_terminals: int = 2
    max_prior_factor_terminals: int = 2
    max_distinct_terminal_families: int = 4
    p_crossover: float = 0.38
    p_subtree_mutation: float = 0.18
    p_point_mutation: float = 0.10
    p_terminal_mutation: float = 0.10
    p_window_mutation: float = 0.08
    p_normalization_mutation: float = 0.06
    p_hoist_mutation: float = 0.05
    p_reproduction: float = 0.05
    full_top_fraction: float = 0.30
    full_novelty_fraction: float = 0.10
    max_mating_events_per_parent: int = 3
    parent_improvement_threshold: float = 0.0025
    parent_neutral_tolerance: float = 0.0025
    parent_parsimony_ratio: float = 0.90
    parent_novelty_margin: float = 0.05
    niche_correlation: float = 0.95
    niche_population_share: float = 0.02
    archive_size: int = 100
    expression_batch_size: int = 16
    random_seed: int = 20260805

    @classmethod
    def smoke(cls, *, random_seed: int = 20260805) -> "SearchConfig":
        return cls(
            initial_candidate_reservoir=96,
            population_size=24,
            generations=3,
            tournament_size=4,
            archive_size=16,
            expression_batch_size=16,
            random_seed=random_seed,
        )

    def rates(self) -> "SearchRates":
        return SearchRates(
            crossover=self.p_crossover,
            subtree_mutation=self.p_subtree_mutation,
            point_mutation=self.p_point_mutation,
            terminal_mutation=self.p_terminal_mutation,
            window_mutation=self.p_window_mutation,
            normalization_mutation=self.p_normalization_mutation,
            hoist_mutation=self.p_hoist_mutation,
            reproduction=self.p_reproduction,
        )


@dataclass(frozen=True)
class SearchRates:
    crossover: float
    subtree_mutation: float
    point_mutation: float
    terminal_mutation: float
    window_mutation: float
    normalization_mutation: float
    hoist_mutation: float
    reproduction: float


@dataclass(frozen=True)
class Individual:
    individual_id: str
    expression: AstNode
    birth_generation: int
    birth_operator: str
    parent_ids: tuple[str, ...]
    seed_origin: str
    fast: Any | None = None
    fitness: Any | None = None

    @property
    def expression_hash(self) -> str:
        return self.expression.structural_hash

    def as_record(self) -> dict[str, Any]:
        nodes = tuple(self.expression.walk())
        return {
            "individual_id": self.individual_id,
            "expression_hash": self.expression_hash,
            "expression_string": self.expression.expression,
            "expression_ast_json": self.expression.canonical_json,
            "direction": self.fitness.direction
            if self.fitness
            else (self.fast.direction if self.fast else np.nan),
            "birth_generation": self.birth_generation,
            "birth_operator": self.birth_operator,
            "parent_ids": list(self.parent_ids),
            "seed_origin": self.seed_origin,
            "terminal_families": sorted(
                {node.terminal_family for node in nodes if node.terminal_family}
            ),
            "prior_ancestors": sorted(
                {node.prior_ancestor for node in nodes if node.prior_ancestor}
            ),
            "depth": self.expression.depth,
            "node_count": self.expression.node_count,
            "complexity": self.expression.complexity,
            "status": "full"
            if self.fitness
            else ("fast" if self.fast else "generated"),
            "failure_code": self.fitness.failure_code
            if self.fitness
            else (self.fast.failure_code if self.fast else None),
        }


@dataclass(frozen=True)
class GenerationSummary:
    generation: int
    generated: int
    structural_unique: int
    numerical_unique: int
    fast_valid: int
    full_evaluated: int
    population: int
    archive: int
    best_robust_ic: float
    mean_complexity: float
    p_crossover: float
    p_subtree_mutation: float
    p_terminal_mutation: float
    p_hoist_mutation: float
    full_selected_new: int = 0
    full_computed_new: int = 0
    full_cache_hits: int = 0
    full_parent_reuses: int = 0
    full_population_records: int = 0
    full_failed: int = 0
    archive_new_entries: int = 0


@dataclass(frozen=True)
class SearchResult:
    population: tuple[Individual, ...]
    archive: tuple[Individual, ...]
    all_individuals: tuple[Individual, ...]
    values: Mapping[str, np.ndarray] = field(repr=False)
    generations: tuple[GenerationSummary, ...]
    profiles: tuple[EvaluationProfile, ...]
    ranking_seconds: float
    birth_audit: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class _Birth:
    expression: AstNode
    operator: str
    parent_ids: tuple[str, ...]
    seed_origin: str = "evolution"
    audit_id: int | None = None


class GeneticSearch:
    def __init__(
        self,
        *,
        snapshot: PanelSnapshot,
        terminal_specs: Mapping[str, TerminalSpec],
        config: SearchConfig = SearchConfig(),
        folds: Sequence[Any] | None = None,
        gates: Any | None = None,
        seed_expressions: Sequence[AstNode] = (),
        objective_port: ObjectivePort | None = None,
        ranking_policy: RankingPolicy | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.terminal_specs = dict(terminal_specs)
        self.config = config
        self.seed_expressions = tuple(seed_expressions)
        self.evaluator = VectorizedEvaluator(snapshot)
        self.objective_port = objective_port or RawRankICObjectivePort()
        self.objective_context = self.objective_port.prepare_context(
            snapshot=snapshot,
            evaluator=self.evaluator,
            folds=folds,
            gates=gates,
        )
        self.folds = tuple(
            folds if folds is not None else getattr(self.objective_context, "folds", ())
        )
        self.gates = (
            gates
            if gates is not None
            else getattr(self.objective_context, "gates", None)
        )
        self.ranking_policy = ranking_policy or LegacyRawRankingPolicy(
            parent_improvement_threshold=config.parent_improvement_threshold,
            parent_neutral_tolerance=config.parent_neutral_tolerance,
            parent_parsimony_ratio=config.parent_parsimony_ratio,
            parent_novelty_margin=config.parent_novelty_margin,
        )
        self.rng = np.random.default_rng(config.random_seed)
        self.rates = config.rates()
        self.values: dict[str, np.ndarray] = {}
        self.profiles: list[EvaluationProfile] = []
        self.all_individuals: list[Individual] = []
        self.birth_audit: list[dict[str, Any]] = []
        self.full_cache: dict[str, tuple[Any, Any]] = {}
        self.individual_by_id: dict[str, Individual] = {}
        self.full_stats: dict[int, dict[str, int]] = {}

    def propose_initial_reservoir(self) -> tuple[AstNode, ...]:
        """Return objective-neutral initial ASTs without measuring or selecting."""

        if self.birth_audit or self.all_individuals:
            raise RuntimeError("proposal extraction requires a fresh search instance")
        return tuple(birth.expression for birth in self._initial_reservoir())

    def propose_random_pool(
        self,
        *,
        attempted_proposals: int,
    ) -> tuple[AstNode, ...]:
        """Emit an exact-attempt, structure-valid unique Random-P AST pool.

        The loop is intentionally event-serial because keyed RNG state and AST
        canonicalization define proposal identity.  All downstream numerical
        measurement remains vectorized.
        """

        target = int(attempted_proposals)
        if target <= 0:
            raise ValueError("attempted_proposals must be positive")
        if self.birth_audit or self.all_individuals:
            raise RuntimeError("proposal extraction requires a fresh search instance")
        unique: dict[str, AstNode] = {}
        for _ in range(target):
            expression = canonicalize(self._random_expression())
            failure = self._structure_failure(expression)
            audit_id = self._record_attempt(
                expression=expression,
                operator="random_P_proposal",
                generation=0,
                parent_ids=(),
                seed_origin="objective_neutral_random_P",
                structure_failure=failure,
            )
            if failure is not None:
                continue
            if expression.structural_hash in unique:
                self.birth_audit[audit_id]["rejection_reason"] = "structural_duplicate"
                continue
            unique[expression.structural_hash] = expression
        return tuple(unique.values())

    def propose_controlled_mutation(
        self,
        expression: AstNode,
        *,
        family: str,
        random_seed: int,
    ) -> AstNode:
        """Generate one keyed, objective-independent local mutation."""

        operators = {
            "subtree_mutation": self._subtree_mutation,
            "point_mutation": self._point_mutation,
            "terminal_mutation": self._terminal_mutation,
            "window_mutation": self._window_mutation,
            "normalization_mutation": self._normalization_mutation,
            "hoist_mutation": self._hoist_mutation,
        }
        if family not in operators:
            raise ValueError(f"unsupported controlled mutation family: {family}")
        original_rng = self.rng
        try:
            self.rng = np.random.default_rng(int(random_seed))
            child = canonicalize(operators[family](expression))
        finally:
            self.rng = original_rng
        return child

    def proposal_structure_failure(self, expression: AstNode) -> str | None:
        """Return the canonical search structure-gate failure, if any.

        Proposal-only research adapters use this narrow public query so they
        do not duplicate the kernel's frozen structural contract.  It performs
        no objective measurement and does not mutate search state.
        """

        return self._structure_failure(canonicalize(expression))

    def run(
        self,
        *,
        checkpoint_dir: str | Path | None = None,
        resume_checkpoint: str | Path | None = None,
    ) -> SearchResult:
        checkpoint_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if checkpoint_root is not None:
            checkpoint_root.mkdir(parents=True, exist_ok=True)

        if resume_checkpoint is None:
            births = self._initial_reservoir()
            evaluated = self._evaluate_births(births, generation=0, archive=())
            population = self._select_population(
                [item for item in evaluated if item.fitness and item.fitness.valid],
                self.config.population_size,
            )
            archive = self._update_archive((), population)
            self._finalize_birth_audit(
                evaluated,
                previous_population=(),
                population=population,
                previous_archive=(),
                archive=archive,
            )
            generation_start = 1
            summaries = [
                self._summary(
                    0,
                    births,
                    evaluated,
                    population,
                    archive,
                    previous_population=(),
                    previous_archive=(),
                )
            ]
            self.rates = adapt_search_rates(
                self.rates,
                structural_unique_ratio=summaries[0].structural_unique
                / max(summaries[0].generated, 1),
                numerical_unique_ratio=summaries[0].numerical_unique
                / max(summaries[0].structural_unique, 1),
                complexity_stagnant=False,
            )
            if checkpoint_root is not None:
                self._write_checkpoint(
                    checkpoint_root / "generation_000.json", 0, population, archive
                )
        else:
            generation, population_births, archive_births, rng_state, rates = (
                _read_checkpoint(resume_checkpoint)
            )
            self.rng.bit_generator.state = rng_state
            self.rates = rates
            population_rows = self._evaluate_births(
                population_births, generation=generation, archive=()
            )
            archive_rows = self._evaluate_births(
                archive_births, generation=generation, archive=()
            )
            population = tuple(
                item for item in population_rows if item.fitness and item.fitness.valid
            )
            archive = tuple(
                item for item in archive_rows if item.fitness and item.fitness.valid
            )
            generation_start = generation + 1
            summaries = []

        best_history = [
            max(
                (self.primary_score(item) for item in population if item.fitness),
                default=-np.inf,
            )
        ]
        for generation in range(generation_start, self.config.generations + 1):
            previous_population = tuple(population)
            previous_archive = tuple(archive)
            births = self._breed(population, generation)
            evaluated = self._evaluate_births(
                births, generation=generation, archive=archive
            )
            accepted = [
                item
                for item in evaluated
                if self._wins_parent_competition(item, population)
            ]
            candidates = [*population, *accepted]
            population = self._select_population(
                candidates, self.config.population_size
            )
            archive = self._update_archive(archive, population)
            self._finalize_birth_audit(
                evaluated,
                previous_population=previous_population,
                population=population,
                previous_archive=previous_archive,
                archive=archive,
            )
            summaries.append(
                self._summary(
                    generation,
                    births,
                    evaluated,
                    population,
                    archive,
                    previous_population=previous_population,
                    previous_archive=previous_archive,
                )
            )
            best_history.append(
                max(
                    (self.primary_score(item) for item in population if item.fitness),
                    default=-np.inf,
                )
            )
            if (
                len(best_history) >= 5
                and max(best_history[-4:]) <= best_history[-5] + 1e-12
            ):
                population = self._novelty_restart(population, archive, generation)
            complexity_stagnant = (
                len(summaries) >= 2
                and summaries[-1].mean_complexity > summaries[-2].mean_complexity
                and summaries[-1].best_robust_ic < summaries[-2].best_robust_ic + 0.001
            )
            self.rates = adapt_search_rates(
                self.rates,
                structural_unique_ratio=summaries[-1].structural_unique
                / max(summaries[-1].generated, 1),
                numerical_unique_ratio=summaries[-1].numerical_unique
                / max(summaries[-1].structural_unique, 1),
                complexity_stagnant=complexity_stagnant,
            )
            if checkpoint_root is not None:
                self._write_checkpoint(
                    checkpoint_root / f"generation_{generation:03d}.json",
                    generation,
                    population,
                    archive,
                )

        return SearchResult(
            population=tuple(population),
            archive=tuple(archive),
            all_individuals=tuple(self.all_individuals),
            values=dict(self.values),
            generations=tuple(summaries),
            profiles=tuple(self.profiles),
            ranking_seconds=self.evaluator.total_ranking_seconds,
            birth_audit=tuple(dict(row) for row in self.birth_audit),
        )

    def random_search(self, evaluation_budget: int) -> SearchResult:
        unique: dict[str, _Birth] = {}
        attempts = 0
        while len(unique) < evaluation_budget and attempts < evaluation_budget * 30:
            expression = canonicalize(self._random_expression())
            attempts += 1
            failure = self._structure_failure(expression)
            audit_id = self._record_attempt(
                expression=expression,
                operator="random_search",
                generation=0,
                parent_ids=(),
                seed_origin="random_search",
                structure_failure=failure,
            )
            if failure is not None:
                continue
            if expression.structural_hash in unique:
                self.birth_audit[audit_id]["rejection_reason"] = "structural_duplicate"
                continue
            unique[expression.structural_hash] = _Birth(
                expression,
                "random_search",
                (),
                "random_search",
                audit_id,
            )
        births = tuple(unique.values())
        evaluated = self._evaluate_births(births, generation=0, archive=())
        population = self._select_population(
            [item for item in evaluated if item.fitness and item.fitness.valid],
            min(self.config.population_size, len(evaluated)),
        )
        archive = self._update_archive((), population)
        self._finalize_birth_audit(
            evaluated,
            previous_population=(),
            population=population,
            previous_archive=(),
            archive=archive,
        )
        return SearchResult(
            tuple(population),
            tuple(archive),
            tuple(self.all_individuals),
            dict(self.values),
            (self._summary(0, births, evaluated, population, archive),),
            tuple(self.profiles),
            self.evaluator.total_ranking_seconds,
            tuple(dict(row) for row in self.birth_audit),
        )

    def random_search_full_budget(self, full_evaluation_budget: int) -> SearchResult:
        """Random baseline with an explicit count of newly computed FULL records."""

        if full_evaluation_budget <= 0:
            raise ValueError("full_evaluation_budget must be positive")
        candidate_target = max(
            full_evaluation_budget * 4,
            full_evaluation_budget + self.config.population_size,
        )
        unique: dict[str, _Birth] = {}
        attempts = 0
        while len(unique) < candidate_target and attempts < candidate_target * 40:
            expression = canonicalize(self._random_expression())
            attempts += 1
            failure = self._structure_failure(expression)
            audit_id = self._record_attempt(
                expression=expression,
                operator="random_match_full",
                generation=0,
                parent_ids=(),
                seed_origin="random_match_full",
                structure_failure=failure,
            )
            if failure is not None:
                continue
            if expression.structural_hash in unique:
                self.birth_audit[audit_id]["rejection_reason"] = "structural_duplicate"
                continue
            unique[expression.structural_hash] = _Birth(
                expression,
                "random_match_full",
                (),
                "random_match_full",
                audit_id,
            )
        births = tuple(unique.values())
        evaluated = self._evaluate_births(
            births,
            generation=0,
            archive=(),
            full_budget_override=full_evaluation_budget,
        )
        population = self._select_population(
            [item for item in evaluated if item.fitness and item.fitness.valid],
            min(self.config.population_size, full_evaluation_budget),
        )
        archive = self._update_archive((), population)
        self._finalize_birth_audit(
            evaluated,
            previous_population=(),
            population=population,
            previous_archive=(),
            archive=archive,
        )
        return SearchResult(
            tuple(population),
            tuple(archive),
            tuple(self.all_individuals),
            dict(self.values),
            (self._summary(0, births, evaluated, population, archive),),
            tuple(self.profiles),
            self.evaluator.total_ranking_seconds,
            tuple(dict(row) for row in self.birth_audit),
        )

    def _initial_reservoir(self) -> tuple[_Birth, ...]:
        target = self.config.initial_candidate_reservoir
        unique: dict[str, _Birth] = {}
        for seed in self.seed_expressions:
            expression = canonicalize(seed)
            failure = self._structure_failure(expression)
            audit_id = self._record_attempt(
                expression=expression,
                operator="prior_seed",
                generation=0,
                parent_ids=(),
                seed_origin="prior_expression_seed",
                structure_failure=failure,
            )
            if (
                failure is not None
                or expression.node_count > self.config.init_max_nodes
            ):
                if failure is None:
                    self.birth_audit[audit_id]["passed_structure_gate"] = False
                    self.birth_audit[audit_id]["rejection_reason"] = "init_max_nodes"
                continue
            if expression.structural_hash in unique:
                self.birth_audit[audit_id]["rejection_reason"] = "structural_duplicate"
                continue
            unique[expression.structural_hash] = _Birth(
                expression,
                "prior_seed",
                (),
                "prior_expression_seed",
                audit_id,
            )
            if len(unique) >= target:
                return tuple(unique.values())
        attempts = 0
        while len(unique) < target and attempts < target * 30:
            is_template = attempts % 5 == 0
            expression = canonicalize(
                self._template_expression()
                if is_template
                else self._random_expression()
            )
            attempts += 1
            seed_origin = "financial_template" if is_template else "raw_random"
            failure = self._structure_failure(expression)
            audit_id = self._record_attempt(
                expression=expression,
                operator="initialization",
                generation=0,
                parent_ids=(),
                seed_origin=seed_origin,
                structure_failure=failure,
            )
            if failure is not None:
                continue
            if expression.node_count > self.config.init_max_nodes:
                self.birth_audit[audit_id]["passed_structure_gate"] = False
                self.birth_audit[audit_id]["rejection_reason"] = "init_max_nodes"
                continue
            if expression.structural_hash in unique:
                self.birth_audit[audit_id]["rejection_reason"] = "structural_duplicate"
                continue
            unique[expression.structural_hash] = _Birth(
                expression,
                "initialization",
                (),
                seed_origin,
                audit_id,
            )
        return tuple(unique.values())

    def _evaluate_births(
        self,
        births: Sequence[_Birth],
        *,
        generation: int,
        archive: Sequence[Individual],
        full_budget_override: int | None = None,
    ) -> tuple[Individual, ...]:
        valid_births: list[_Birth] = []
        for birth in births:
            failure = self._structure_failure(birth.expression)
            audit_id = birth.audit_id
            if audit_id is None:
                audit_id = self._record_attempt(
                    expression=birth.expression,
                    operator=birth.operator,
                    generation=generation,
                    parent_ids=birth.parent_ids,
                    seed_origin=birth.seed_origin,
                    structure_failure=failure,
                )
                birth = replace(birth, audit_id=audit_id)
            if failure is None:
                valid_births.append(birth)
        cached: dict[str, tuple[_Birth, Any, Any]] = {}
        uncached_births: list[_Birth] = []
        parent_reuses = 0
        for birth in valid_births:
            cache_row = self.full_cache.get(birth.expression.structural_hash)
            if cache_row is None:
                uncached_births.append(birth)
                continue
            fast_metric, full_metric = cache_row
            cached[birth.expression.structural_hash] = (birth, fast_metric, full_metric)
            if any(
                self.individual_by_id.get(parent_id) is not None
                and self.individual_by_id[parent_id].expression_hash
                == birth.expression.structural_hash
                for parent_id in birth.parent_ids
            ):
                parent_reuses += 1

        fast_rows: list[tuple[_Birth, Any]] = []
        for start in range(0, len(uncached_births), self.config.expression_batch_size):
            chunk = uncached_births[start : start + self.config.expression_batch_size]
            expressions = [birth.expression for birth in chunk]
            batch = self.evaluator.evaluate(expressions)
            self.profiles.append(batch.profile)
            fast = self.objective_port.evaluate_fast_batch(
                expressions=expressions,
                values=batch.values,
                context=self.objective_context,
            )
            for birth, metric, value in zip(chunk, fast, batch.values, strict=True):
                self.values[birth.expression.structural_hash] = value
                fast_rows.append((birth, metric))

        full_births = self._full_shortlist(fast_rows)
        if full_budget_override is not None:
            full_births = tuple(
                sorted(
                    (row for row in fast_rows if row[1].valid),
                    key=lambda row: (
                        self.objective_port.fast_sort_key(row[1]),
                        row[0].expression.structural_hash,
                    ),
                    reverse=True,
                )[:full_budget_override]
            )
        full_hashes = {birth.expression.structural_hash for birth, _ in full_births}
        archive_values = (
            np.stack([self.values[item.expression_hash] for item in archive], axis=0)
            if archive
            else None
        )
        full_metrics: dict[str, Any] = {}
        for start in range(0, len(full_births), self.config.expression_batch_size):
            chunk = full_births[start : start + self.config.expression_batch_size]
            expressions = [birth.expression for birth, _ in chunk]
            values = np.stack(
                [self.values[expression.structural_hash] for expression in expressions],
                axis=0,
            )
            metrics = self.objective_port.evaluate_batch(
                expressions=expressions,
                values=values,
                context=self.objective_context,
                archive_values=archive_values,
            )
            full_metrics.update((metric.expression_hash, metric) for metric in metrics)

        new_individuals = tuple(
            Individual(
                individual_id=f"g{generation:03d}_{birth.expression.structural_hash[:12]}",
                expression=birth.expression,
                birth_generation=generation,
                birth_operator=birth.operator,
                parent_ids=birth.parent_ids,
                seed_origin=birth.seed_origin,
                fast=fast,
                fitness=full_metrics.get(birth.expression.structural_hash),
            )
            for birth, fast in fast_rows
        )
        cached_individuals = {
            expression_hash: Individual(
                individual_id=f"g{generation:03d}_{expression_hash[:12]}",
                expression=birth.expression,
                birth_generation=generation,
                birth_operator=birth.operator,
                parent_ids=birth.parent_ids,
                seed_origin=birth.seed_origin,
                fast=fast,
                fitness=fitness,
            )
            for expression_hash, (birth, fast, fitness) in cached.items()
        }
        new_by_hash = {item.expression_hash: item for item in new_individuals}
        individuals = tuple(
            cached_individuals.get(birth.expression.structural_hash)
            or new_by_hash[birth.expression.structural_hash]
            for birth in valid_births
        )
        for item, (birth, fast) in zip(new_individuals, fast_rows, strict=True):
            if birth.audit_id is None:
                continue
            row = self.birth_audit[birth.audit_id]
            row["passed_numeric_gate"] = bool(fast.valid)
            row["selected_for_full"] = item.expression_hash in full_hashes
            row["full_was_computed"] = item.fitness is not None
            row["child_fitness"] = (
                self.primary_score(item)
                if item.fitness and np.isfinite(self.primary_score(item))
                else np.nan
            )
            row["numerical_phenotype_hash"] = fast.phenotype_hash
            if not fast.valid:
                row["rejection_reason"] = fast.failure_code or "numeric_gate_failed"
            elif item.expression_hash not in full_hashes:
                row["rejection_reason"] = "not_selected_for_full"
            elif item.fitness is not None and not item.fitness.valid:
                row["rejection_reason"] = (
                    item.fitness.failure_code or "full_evaluation_failed"
                )
            if item.fitness is not None:
                self.full_cache[item.expression_hash] = (fast, item.fitness)
        for expression_hash, (birth, fast, fitness) in cached.items():
            if birth.audit_id is None:
                continue
            row = self.birth_audit[birth.audit_id]
            row["passed_numeric_gate"] = bool(fast.valid)
            row["selected_for_full"] = True
            row["full_was_computed"] = False
            row["full_cache_hit"] = True
            row["child_fitness"] = (
                self.primary_score(fitness)
                if np.isfinite(self.primary_score(fitness))
                else np.nan
            )
            row["numerical_phenotype_hash"] = fast.phenotype_hash
            if not fitness.valid:
                row["rejection_reason"] = (
                    fitness.failure_code or "cached_full_evaluation_failed"
                )
        generation_stats = self.full_stats.setdefault(
            generation,
            {
                "full_selected_new": 0,
                "full_computed_new": 0,
                "full_cache_hits": 0,
                "full_parent_reuses": 0,
                "full_failed": 0,
            },
        )
        increment = {
            "full_selected_new": len(full_births),
            "full_computed_new": len(full_metrics),
            "full_cache_hits": len(cached),
            "full_parent_reuses": parent_reuses,
            "full_failed": sum(not metric.valid for metric in full_metrics.values()),
        }
        for name, value in increment.items():
            generation_stats[name] += int(value)
        self.all_individuals.extend(individuals)
        self.individual_by_id.update((item.individual_id, item) for item in individuals)
        return individuals

    def _full_shortlist(
        self,
        rows: Sequence[tuple[_Birth, Any]],
    ) -> tuple[tuple[_Birth, Any], ...]:
        valid = [row for row in rows if row[1].valid]
        valid.sort(
            key=lambda row: (
                self.objective_port.fast_sort_key(row[1]),
                row[0].expression.structural_hash,
            ),
            reverse=True,
        )
        top_count = math.ceil(len(rows) * self.config.full_top_fraction)
        novelty_count = math.ceil(len(rows) * self.config.full_novelty_fraction)
        selected = valid[:top_count]
        selected_hashes = {row[0].expression.structural_hash for row in selected}
        seen_phenotypes = {row[1].phenotype_hash for row in selected}
        for row in valid[top_count:]:
            if len(selected) >= top_count + novelty_count:
                break
            if row[1].phenotype_hash not in seen_phenotypes:
                selected.append(row)
                selected_hashes.add(row[0].expression.structural_hash)
                seen_phenotypes.add(row[1].phenotype_hash)
        minimum = min(self.config.population_size, len(valid))
        for row in valid:
            if len(selected) >= minimum:
                break
            if row[0].expression.structural_hash not in selected_hashes:
                selected.append(row)
                selected_hashes.add(row[0].expression.structural_hash)
        return tuple(selected)

    def _breed(
        self, population: Sequence[Individual], generation: int
    ) -> tuple[_Birth, ...]:
        births: dict[str, _Birth] = {}
        mating_counts = {item.individual_id: 0 for item in population}
        attempts = 0
        while (
            len(births) < self.config.population_size
            and attempts < self.config.population_size * 40
        ):
            attempts += 1
            parent = self._tournament(population, mating_counts)
            if parent is None:
                break
            roll = self.rng.random()
            if roll < self.rates.crossover:
                other = self._tournament(
                    population, mating_counts, exclude=parent.individual_id
                )
                if other is None:
                    continue
                child = self._crossover(parent.expression, other.expression)
                operator = "crossover"
                parents = (parent.individual_id, other.individual_id)
                mating_counts[other.individual_id] += 1
            else:
                child, operator = self._mutate(
                    parent.expression, roll - self.rates.crossover
                )
                parents = (parent.individual_id,)
            mating_counts[parent.individual_id] += 1
            child = canonicalize(child)
            failure = self._structure_failure(child)
            audit_id = self._record_attempt(
                expression=child,
                operator=operator,
                generation=generation,
                parent_ids=parents,
                seed_origin="evolution",
                structure_failure=failure,
            )
            if failure is not None:
                continue
            if child.structural_hash in births:
                self.birth_audit[audit_id]["rejection_reason"] = "structural_duplicate"
                continue
            births[child.structural_hash] = _Birth(
                child,
                operator,
                parents,
                "evolution",
                audit_id,
            )
        return tuple(births.values())

    def _tournament(
        self,
        population: Sequence[Individual],
        mating_counts: Mapping[str, int],
        *,
        exclude: str | None = None,
    ) -> Individual | None:
        available = [
            item
            for item in population
            if item.individual_id != exclude
            and mating_counts[item.individual_id]
            < self.config.max_mating_events_per_parent
        ]
        if not available:
            return None
        size = min(self.config.tournament_size, len(available))
        contenders = [
            available[index]
            for index in self.rng.choice(len(available), size=size, replace=False)
        ]
        return self._sort(contenders)[0]

    def _mutate(self, expression: AstNode, roll: float) -> tuple[AstNode, str]:
        thresholds = (
            (self.rates.subtree_mutation, self._subtree_mutation, "subtree_mutation"),
            (self.rates.point_mutation, self._point_mutation, "point_mutation"),
            (
                self.rates.terminal_mutation,
                self._terminal_mutation,
                "terminal_mutation",
            ),
            (self.rates.window_mutation, self._window_mutation, "window_mutation"),
            (
                self.rates.normalization_mutation,
                self._normalization_mutation,
                "normalization_mutation",
            ),
            (self.rates.hoist_mutation, self._hoist_mutation, "hoist_mutation"),
        )
        cursor = 0.0
        for probability, function, label in thresholds:
            cursor += probability
            if roll < cursor:
                return function(expression), label
        return expression, "reproduction"

    def _crossover(self, left: AstNode, right: AstNode) -> AstNode:
        left_paths = list(left.paths())
        self.rng.shuffle(left_paths)
        right_by_type: dict[object, list[tuple[int, ...]]] = {}
        for path in right.paths():
            right_by_type.setdefault(right.at(path).value_type, []).append(path)
        for path in left_paths:
            target = left.at(path)
            matches = right_by_type.get(target.value_type, [])
            if matches:
                donor = right.at(matches[int(self.rng.integers(len(matches)))])
                return left.replace(path, donor)
        return left

    def _subtree_mutation(self, expression: AstNode) -> AstNode:
        paths = expression.paths()
        path = paths[int(self.rng.integers(len(paths)))]
        target = expression.at(path)
        if target.value_type.is_monthly_industry:
            replacement = self._random_expression_for_type(target)
        elif target.value_type.is_daily_industry:
            replacement = self._random_daily_for_type(target, depth=2)
        elif target.value_type.is_daily_global:
            matches = [
                spec
                for spec in self._global_specs()
                if spec.value_type == target.value_type
            ]
            replacement = self._weighted_terminal(matches).node() if matches else target
        else:
            replacement = (
                AstNode.window(int(self.rng.choice(WINDOWS)))
                if target.kind == "window"
                else target
            )
        return expression.replace(path, replacement)

    def _random_expression_for_type(self, target: AstNode) -> AstNode:
        for _ in range(20):
            candidate = self._random_expression()
            if candidate.value_type == target.value_type:
                return candidate
        return target

    def _random_daily_for_type(self, target: AstNode, *, depth: int) -> AstNode:
        for _ in range(20):
            candidate = self._random_daily(depth)
            if candidate.value_type == target.value_type:
                return candidate
        terminals = [
            spec
            for spec in self.terminal_specs.values()
            if spec.value_type == target.value_type
        ]
        return self._weighted_terminal(terminals).node() if terminals else target

    def _point_mutation(self, expression: AstNode) -> AstNode:
        candidates = [
            path
            for path in expression.paths()
            if expression.at(path).kind == "operator"
        ]
        if not candidates:
            return expression
        path = candidates[int(self.rng.integers(len(candidates)))]
        target = expression.at(path)
        category = OPERATOR_REGISTRY[target.name].category
        alternatives = [
            name
            for name, spec in OPERATOR_REGISTRY.items()
            if spec.category == category
            and spec.arity == len(target.children)
            and name != target.name
        ]
        self.rng.shuffle(alternatives)
        for name in alternatives:
            try:
                return expression.replace(path, AstNode.op(name, *target.children))
            except ValueError:
                continue
        return expression

    def _terminal_mutation(self, expression: AstNode) -> AstNode:
        candidates = [
            path
            for path in expression.paths()
            if expression.at(path).kind == "terminal"
        ]
        if not candidates:
            return expression
        path = candidates[int(self.rng.integers(len(candidates)))]
        target = expression.at(path)
        alternatives = [
            spec
            for spec in self.terminal_specs.values()
            if spec.value_type == target.value_type and spec.name != target.name
        ]
        return (
            expression.replace(path, self._weighted_terminal(alternatives).node())
            if alternatives
            else expression
        )

    def _window_mutation(self, expression: AstNode) -> AstNode:
        candidates = [
            path for path in expression.paths() if expression.at(path).kind == "window"
        ]
        if not candidates:
            return expression
        path = candidates[int(self.rng.integers(len(candidates)))]
        current = int(expression.at(path).literal)
        alternatives = [value for value in WINDOWS if value != current]
        return expression.replace(
            path, AstNode.window(int(self.rng.choice(alternatives)))
        )

    def _normalization_mutation(self, expression: AstNode) -> AstNode:
        if expression.kind == "operator" and expression.name.startswith("cs_"):
            choices = [
                "cs_rank",
                "cs_zscore",
                "cs_demean",
                "cs_signed_rank",
                "cs_winsorize",
            ]
            choices.remove(expression.name)
            return AstNode.op(str(self.rng.choice(choices)), expression.children[0])
        return AstNode.op("cs_rank", expression)

    def _hoist_mutation(self, expression: AstNode) -> AstNode:
        paths = expression.paths()[1:]
        matches = [
            path
            for path in paths
            if expression.at(path).value_type == expression.value_type
        ]
        return (
            expression.at(matches[int(self.rng.integers(len(matches)))])
            if matches
            else expression
        )

    def _random_expression(self) -> AstNode:
        depth = int(
            self.rng.integers(
                self.config.init_depth_min, self.config.init_depth_max + 1
            )
        )
        daily = self._random_daily(max(1, depth - 1))
        cross_section = str(
            self.rng.choice(
                ["cs_rank", "cs_zscore", "cs_demean", "cs_signed_rank", "cs_winsorize"]
            )
        )
        return canonicalize(AstNode.op(cross_section, daily))

    def _template_expression(self) -> AstNode:
        terminal = self._random_industry_terminal()
        window = AstNode.window(int(self.rng.choice(WINDOWS)))
        choice = int(self.rng.integers(4 if self._global_specs() else 3))
        if choice == 0:
            daily = AstNode.op("ts_mean", terminal, window)
        elif choice == 1:
            numerator = AstNode.op("ts_mean", terminal, window)
            denominator = AstNode.op(
                "ts_std", terminal, AstNode.window(int(self.rng.choice(WINDOWS)))
            )
            daily = AstNode.op("safe_div", numerator, denominator)
        elif choice == 2:
            daily = AstNode.op("mul", AstNode.op("delta", terminal, window), terminal)
        else:
            daily = AstNode.op("state_mul", terminal, self._random_global_terminal())
        return canonicalize(AstNode.op("cs_rank", daily))

    def _random_daily(self, depth: int) -> AstNode:
        if depth <= 1 or self.rng.random() < 0.30:
            return self._random_industry_terminal()
        choices = ["unary", "time_series", "binary"]
        if self._global_specs():
            choices.append("state")
        category = str(self.rng.choice(choices))
        if category == "unary":
            return AstNode.op(
                str(self.rng.choice(["neg", "abs", "signed_log1p", "signed_sqrt"])),
                self._random_daily(depth - 1),
            )
        if category == "time_series":
            operator = str(
                self.rng.choice(
                    [
                        "delay",
                        "delta",
                        "ts_mean",
                        "ts_sum",
                        "ts_std",
                        "ts_min",
                        "ts_max",
                        "ts_median",
                        "ts_rank",
                        "ts_zscore",
                        "ewm_mean",
                    ]
                )
            )
            return AstNode.op(
                operator,
                self._random_daily(depth - 1),
                AstNode.window(int(self.rng.choice(WINDOWS))),
            )
        if category == "state":
            state_operators = ["state_mul", "state_scale"]
            if any(
                spec.value_type.numeric_domain.value == "boolean"
                for spec in self._global_specs()
            ):
                state_operators.append("state_gate")
            operator = str(self.rng.choice(state_operators))
            return AstNode.op(
                operator,
                self._random_daily(depth - 1),
                self._random_global_terminal(boolean_only=operator == "state_gate"),
            )
        operator = str(self.rng.choice(["mul", "safe_div", "mean2"]))
        left = self._random_daily(depth - 1)
        right = self._random_daily(depth - 1)
        try:
            return AstNode.op(operator, left, right)
        except ValueError:
            return AstNode.op("mul", left, right)

    def _random_industry_terminal(self) -> AstNode:
        specs = [
            spec
            for spec in self.terminal_specs.values()
            if spec.value_type.is_daily_industry
        ]
        return self._weighted_terminal(specs).node()

    def _random_global_terminal(self, *, boolean_only: bool = False) -> AstNode:
        specs = self._global_specs()
        if boolean_only:
            specs = [
                spec
                for spec in specs
                if spec.value_type.numeric_domain.value == "boolean"
            ]
        return self._weighted_terminal(specs).node()

    def _weighted_terminal(self, specs: Sequence[TerminalSpec]) -> TerminalSpec:
        if not specs:
            raise ValueError("at least one compatible terminal is required")
        weights = np.asarray(
            [max(float(spec.sampling_weight), 0.0) for spec in specs], dtype=float
        )
        probabilities = weights / weights.sum() if weights.sum() > 0 else None
        return specs[int(self.rng.choice(len(specs), p=probabilities))]

    def _global_specs(self) -> list[TerminalSpec]:
        return [
            spec
            for spec in self.terminal_specs.values()
            if spec.value_type.is_daily_global
        ]

    def _structure_failure(self, expression: AstNode) -> str | None:
        nodes = tuple(expression.walk())
        if not expression.value_type.is_monthly_industry:
            return "invalid_root_type"
        if expression.depth > self.config.max_depth:
            return "max_depth"
        if expression.node_count > self.config.max_nodes:
            return "max_nodes"
        if expression.complexity > self.config.max_complexity:
            return "max_complexity"
        operators = [node for node in nodes if node.kind == "operator"]
        if (
            sum(
                OPERATOR_REGISTRY[node.name].category.startswith("time_series")
                for node in operators
            )
            > self.config.max_ts_operator_count
        ):
            return "max_ts_operator_count"
        if (
            sum(
                OPERATOR_REGISTRY[node.name].category == "time_series_binary"
                for node in operators
            )
            > self.config.max_binary_ts_operator_count
        ):
            return "max_binary_ts_operator_count"
        if (
            sum(
                OPERATOR_REGISTRY[node.name].category == "cross_section"
                for node in operators
            )
            > self.config.max_cs_operator_count
        ):
            return "max_cs_operator_count"
        terminals = [node for node in nodes if node.kind == "terminal"]
        if (
            sum(node.value_type.is_daily_global for node in terminals)
            > self.config.max_global_state_terminals
        ):
            return "max_global_state_terminals"
        if (
            sum(node.prior_ancestor is not None for node in terminals)
            > self.config.max_prior_factor_terminals
        ):
            return "max_prior_factor_terminals"
        if (
            len({node.terminal_family for node in terminals})
            > self.config.max_distinct_terminal_families
        ):
            return "max_terminal_families"
        return None

    def _wins_parent_competition(
        self,
        child: Individual,
        population: Sequence[Individual],
    ) -> bool:
        if not child.fitness or not child.fitness.valid:
            return False
        parent_by_id = {item.individual_id: item for item in population}
        parents = [
            parent_by_id[parent_id]
            for parent_id in child.parent_ids
            if parent_id in parent_by_id
        ]
        if not parents:
            return True
        parent = self._sort(parents)[0]
        if not parent.fitness or not parent.fitness.valid:
            return True
        won, _decision = self.ranking_policy.parent_child_decision(
            child.fitness,
            parent.fitness,
            child_complexity=float(child.expression.complexity),
            parent_complexity=float(parent.expression.complexity),
        )
        return bool(won)

    def _select_population(
        self,
        candidates: Sequence[Individual],
        target: int,
    ) -> tuple[Individual, ...]:
        unique: dict[str, Individual] = {}
        for item in self._sort(candidates):
            unique.setdefault(item.expression_hash, item)
        niche_limit = max(1, math.ceil(target * self.config.niche_population_share))
        selected: list[Individual] = []
        niches: list[tuple[str, int]] = []
        for item in unique.values():
            niche_index = self._matching_niche(item, niches)
            if niche_index is None:
                niches.append((item.expression_hash, 1))
                selected.append(item)
            elif niches[niche_index][1] < niche_limit:
                representative, count = niches[niche_index]
                niches[niche_index] = (representative, count + 1)
                selected.append(item)
            if len(selected) >= target:
                break
        return tuple(selected)

    def _matching_niche(
        self,
        item: Individual,
        niches: Sequence[tuple[str, int]],
    ) -> int | None:
        left = self.values[item.expression_hash]
        for index, (representative, _) in enumerate(niches):
            if (
                abs(_factor_correlation(left, self.values[representative]))
                >= self.config.niche_correlation
            ):
                return index
        return None

    def _update_archive(
        self,
        archive: Sequence[Individual],
        candidates: Sequence[Individual],
    ) -> tuple[Individual, ...]:
        merged = self._sort([*archive, *candidates])
        selected: list[Individual] = []
        seen: set[str] = set()
        for item in merged:
            if (
                item.expression_hash in seen
                or not item.fitness
                or not item.fitness.valid
            ):
                continue
            if all(
                abs(
                    _factor_correlation(
                        self.values[item.expression_hash],
                        self.values[other.expression_hash],
                    )
                )
                < self.config.niche_correlation
                for other in selected
            ):
                selected.append(item)
                seen.add(item.expression_hash)
            if len(selected) >= self.config.archive_size:
                break
        return tuple(selected)

    def _novelty_restart(
        self,
        population: Sequence[Individual],
        archive: Sequence[Individual],
        generation: int,
    ) -> tuple[Individual, ...]:
        keep = max(1, math.ceil(len(population) * 0.80))
        retained = list(self._sort(population)[:keep])
        births = _deduplicate_births(
            tuple(
                _Birth(self._random_expression(), "novelty_restart", ())
                for _ in range(len(population) - keep)
            )
        )
        evaluated = self._evaluate_births(
            births, generation=generation, archive=archive
        )
        updated = self._select_population(
            [*retained, *evaluated], self.config.population_size
        )
        updated_archive = self._update_archive(archive, updated)
        self._finalize_birth_audit(
            evaluated,
            previous_population=population,
            population=updated,
            previous_archive=archive,
            archive=updated_archive,
        )
        return updated

    def _sort(self, individuals: Sequence[Individual]) -> list[Individual]:
        def compare(left: Individual, right: Individual) -> int:
            if left.fitness is None and right.fitness is None:
                return -1 if left.expression_hash < right.expression_hash else 1
            if left.fitness is None:
                return 1
            if right.fitness is None:
                return -1
            decision = self.objective_port.compare(
                left.fitness,
                right.fitness,
                ranking_policy=self.ranking_policy,
                left_complexity=float(left.expression.complexity),
                right_complexity=float(right.expression.complexity),
            )
            if decision.comparison:
                return decision.comparison
            return (
                -1
                if left.expression_hash < right.expression_hash
                else (1 if left.expression_hash > right.expression_hash else 0)
            )

        return sorted(individuals, key=cmp_to_key(compare))

    def primary_score(self, value: Individual | Any) -> float:
        """Return the active objective score without exposing task semantics."""

        metric = value.fitness if isinstance(value, Individual) else value
        if metric is None:
            return np.nan
        return float(self.objective_port.primary_score(metric))

    def _record_attempt(
        self,
        *,
        expression: AstNode,
        operator: str,
        generation: int,
        parent_ids: Sequence[str],
        seed_origin: str,
        structure_failure: str | None,
    ) -> int:
        audit_id = len(self.birth_audit)
        self.birth_audit.append(
            {
                "birth_attempt_id": audit_id,
                "child_id": f"g{generation:03d}_{expression.structural_hash[:12]}",
                "expression_hash": expression.structural_hash,
                "parent_ids": list(parent_ids),
                "birth_operator": operator,
                "birth_generation": generation,
                "seed_origin": seed_origin,
                "parent_fitness": np.nan,
                "child_fitness": np.nan,
                "fitness_delta": np.nan,
                "primary_score": np.nan,
                "primary_score_delta": np.nan,
                "epsilon_F": float(self.ranking_policy.contract.epsilon),
                "primary_resolved": False,
                "parsimony_used": False,
                "secondary_policy_used": "none",
                "selected_parent": None,
                "complexity_delta": np.nan,
                "phenotype_corr_to_parent": np.nan,
                "passed_structure_gate": structure_failure is None,
                "passed_numeric_gate": False,
                "selected_for_full": False,
                "full_was_computed": False,
                "full_cache_hit": False,
                "won_parent_child_competition": False,
                "entered_population": False,
                "entered_archive": False,
                "numerical_phenotype_hash": None,
                "rejection_reason": structure_failure or "",
            }
        )
        return audit_id

    def _finalize_birth_audit(
        self,
        evaluated: Sequence[Individual],
        *,
        previous_population: Sequence[Individual],
        population: Sequence[Individual],
        previous_archive: Sequence[Individual],
        archive: Sequence[Individual],
    ) -> None:
        del previous_archive
        parents = {item.individual_id: item for item in previous_population}
        population_hashes = {item.expression_hash for item in population}
        archive_hashes = {item.expression_hash for item in archive}
        audit_by_key = {
            (int(row["birth_generation"]), str(row["expression_hash"])): row
            for row in self.birth_audit
            if bool(row["passed_structure_gate"])
            and str(row["rejection_reason"]) != "structural_duplicate"
        }
        for child in evaluated:
            row = audit_by_key.get((child.birth_generation, child.expression_hash))
            if row is None:
                continue
            parent_rows = [
                parents[parent_id]
                for parent_id in child.parent_ids
                if parent_id in parents
            ]
            parent = self._sort(parent_rows)[0] if parent_rows else None
            if parent is not None and parent.fitness is not None:
                parent_score = self.primary_score(parent)
                row["parent_fitness"] = parent_score
                row["selected_parent"] = parent.individual_id
                row["complexity_delta"] = float(
                    child.expression.complexity - parent.expression.complexity
                )
                row["phenotype_corr_to_parent"] = float(
                    _factor_correlation(
                        self.values[child.expression_hash],
                        self.values[parent.expression_hash],
                    )
                )
                if child.fitness is not None and np.isfinite(self.primary_score(child)):
                    child_score = self.primary_score(child)
                    row["primary_score"] = child_score
                    row["fitness_delta"] = float(child_score - parent_score)
                    row["primary_score_delta"] = float(child_score - parent_score)
                    _won, decision = self.ranking_policy.parent_child_decision(
                        child.fitness,
                        parent.fitness,
                        child_complexity=float(child.expression.complexity),
                        parent_complexity=float(parent.expression.complexity),
                    )
                    row["epsilon_F"] = float(decision.epsilon)
                    row["primary_resolved"] = bool(decision.primary_resolved)
                    row["parsimony_used"] = bool(decision.parsimony_used)
                    row["secondary_policy_used"] = str(decision.secondary_policy_used)
            elif child.fitness is not None:
                row["primary_score"] = self.primary_score(child)
            won = self._wins_parent_competition(child, previous_population)
            row["won_parent_child_competition"] = bool(won)
            row["entered_population"] = child.expression_hash in population_hashes
            row["entered_archive"] = child.expression_hash in archive_hashes
            if row["entered_population"] or row["entered_archive"]:
                row["rejection_reason"] = ""
            elif child.fitness is not None and child.fitness.valid and not won:
                row["rejection_reason"] = "lost_parent_child_competition"
            elif child.fitness is not None and child.fitness.valid:
                row["rejection_reason"] = "population_niche_or_capacity"

    def _summary(
        self,
        generation: int,
        births: Sequence[_Birth],
        evaluated: Sequence[Individual],
        population: Sequence[Individual],
        archive: Sequence[Individual],
        *,
        previous_population: Sequence[Individual] = (),
        previous_archive: Sequence[Individual] = (),
    ) -> GenerationSummary:
        numerical = {item.fast.phenotype_hash for item in evaluated if item.fast}
        full_stats = self.full_stats.get(generation, {})
        return GenerationSummary(
            generation=generation,
            generated=len(births),
            structural_unique=len(
                {birth.expression.structural_hash for birth in births}
            ),
            numerical_unique=len(numerical),
            fast_valid=sum(bool(item.fast and item.fast.valid) for item in evaluated),
            full_evaluated=sum(item.fitness is not None for item in evaluated),
            population=len(population),
            archive=len(archive),
            best_robust_ic=max(
                (self.primary_score(item) for item in population if item.fitness),
                default=np.nan,
            ),
            mean_complexity=float(
                np.mean([item.expression.complexity for item in population])
            )
            if population
            else np.nan,
            p_crossover=self.rates.crossover,
            p_subtree_mutation=self.rates.subtree_mutation,
            p_terminal_mutation=self.rates.terminal_mutation,
            p_hoist_mutation=self.rates.hoist_mutation,
            full_selected_new=int(full_stats.get("full_selected_new", 0)),
            full_computed_new=int(full_stats.get("full_computed_new", 0)),
            full_cache_hits=int(full_stats.get("full_cache_hits", 0)),
            full_parent_reuses=int(full_stats.get("full_parent_reuses", 0)),
            full_population_records=len(population),
            full_failed=int(full_stats.get("full_failed", 0)),
            archive_new_entries=len(
                {item.expression_hash for item in archive}
                - {item.expression_hash for item in previous_archive}
            ),
        )

    def _write_checkpoint(
        self,
        path: Path,
        generation: int,
        population: Sequence[Individual],
        archive: Sequence[Individual],
    ) -> None:
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "generation": generation,
            "rng_state": self.rng.bit_generator.state,
            "search_rates": asdict(self.rates),
            "population": [_checkpoint_row(item) for item in population],
            "archive": [_checkpoint_row(item) for item in archive],
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        temporary.replace(path)


def _read_checkpoint(
    path: str | Path,
) -> tuple[int, tuple[_Birth, ...], tuple[_Birth, ...], Mapping[str, Any], SearchRates]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema: {payload['schema_version']}")

    def rows(name: str) -> tuple[_Birth, ...]:
        return tuple(
            _Birth(
                expression=AstNode.from_dict(row["expression"]),
                operator="checkpoint_resume",
                parent_ids=tuple(row.get("parent_ids", ())),
                seed_origin=row.get("seed_origin", "checkpoint"),
            )
            for row in payload[name]
        )

    return (
        int(payload["generation"]),
        rows("population"),
        rows("archive"),
        payload["rng_state"],
        SearchRates(**payload["search_rates"]),
    )


def _checkpoint_row(item: Individual) -> dict[str, Any]:
    return {
        "individual_id": item.individual_id,
        "expression": item.expression.to_dict(),
        "parent_ids": list(item.parent_ids),
        "seed_origin": item.seed_origin,
    }


def _deduplicate_births(births: Sequence[_Birth]) -> tuple[_Birth, ...]:
    output: dict[str, _Birth] = {}
    for birth in births:
        expression = canonicalize(birth.expression)
        output.setdefault(
            expression.structural_hash, replace(birth, expression=expression)
        )
    return tuple(output.values())


def _factor_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = rankdata(left, axis=-1, method="average", nan_policy="omit")
    right_rank = rankdata(right, axis=-1, method="average", nan_policy="omit")
    mask = np.isfinite(left_rank) & np.isfinite(right_rank)
    if mask.sum() < 8:
        return 0.0
    correlation = np.corrcoef(left_rank[mask], right_rank[mask])[0, 1]
    return float(correlation) if np.isfinite(correlation) else 0.0


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def adapt_search_rates(
    rates: SearchRates,
    *,
    structural_unique_ratio: float,
    numerical_unique_ratio: float,
    complexity_stagnant: bool,
) -> SearchRates:
    crossover = rates.crossover
    subtree = rates.subtree_mutation
    terminal = rates.terminal_mutation
    hoist = rates.hoist_mutation
    if structural_unique_ratio < 0.60 or numerical_unique_ratio < 0.50:
        crossover -= 0.10
        subtree += 0.05
        terminal += 0.03
        hoist += 0.02
    if complexity_stagnant:
        shift = min(0.03, crossover)
        crossover -= shift
        hoist += shift
    return replace(
        rates,
        crossover=max(crossover, 0.0),
        subtree_mutation=subtree,
        terminal_mutation=terminal,
        hoist_mutation=hoist,
    )


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "GenerationSummary",
    "GeneticSearch",
    "Individual",
    "SearchConfig",
    "SearchRates",
    "SearchResult",
    "adapt_search_rates",
]
