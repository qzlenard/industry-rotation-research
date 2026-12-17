"""Matched numerical budgets for syntactic proposals and evolutionary proposals."""

import json
from collections import Counter
import numpy as np
from scipy.stats import rankdata

from .evolution import GeneticSearch, SearchConfig
from .evaluator import VectorizedEvaluator
from .syntax import AstNode, canonicalize


def unit_ranks(x):
    ok = np.isfinite(x)
    r = rankdata(np.where(ok, x, np.nan), axis=-1, nan_policy="omit")
    r = np.where(ok, r - (ok.sum(-1, keepdims=True) + 1) / 2, 0.0)
    den = np.linalg.norm(r, axis=-1, keepdims=True)
    return np.divide(
        r,
        den,
        out=np.zeros_like(r),
        where=(den > 1.0e-12) & (ok.sum(-1, keepdims=True) >= 24),
    )


def ic_matrix(values, y):
    good = np.isfinite(values) & np.isfinite(y)
    a = unit_ranks(np.where(good, values, np.nan))
    b = unit_ranks(np.where(good, y, np.nan))
    return np.where(
        (np.abs(a).sum(-1) > 0) & (np.abs(b).sum(-1) > 0), (a * b).sum(-1), np.nan
    )


def distinct(values, order, n, limit, groups=None):
    """Threshold on absolute cosine of historical per-month unit ranks."""
    ranks = unit_ranks(values).reshape(len(values), -1)
    ranks /= np.maximum(np.linalg.norm(ranks, axis=1, keepdims=True), 1.0e-12)
    ids = []
    families = set()
    for k in order:
        if groups is not None and groups[k] in families:
            continue
        if ids and abs(ranks[ids] @ ranks[k]).max() > limit:
            continue
        if not np.any(ranks[k]):
            continue
        ids.append(int(k))
        if groups is not None:
            families.add(groups[k])
        if len(ids) == n:
            break
    return ids


def evaluate_nodes(s, nodes, ix):
    res = []
    for start in range(0, len(nodes), 12):
        part = VectorizedEvaluator(s).evaluate(nodes[start : start + 12])
        res.append(part.values[:, ix, :].astype(np.float32))
    return np.concatenate(res)


def fitness(values, y, minimum):
    ic = ic_matrix(values, y)
    count = np.isfinite(ic).sum(1)
    mu = np.nansum(ic, 1) / np.maximum(count, 1)
    return np.where(count >= minimum, np.abs(mu), -1.0), count, mu


def proposals(snapshot, terms, seed, cfg, attempts):
    gen = GeneticSearch(
        snapshot=snapshot,
        terminal_specs=terms,
        folds=(),
        config=SearchConfig(
            random_seed=int(seed),
            init_depth_min=3,
            init_depth_max=5,
            max_nodes=cfg["max_nodes"],
            init_max_nodes=cfg["max_nodes"],
        ),
    )
    pool = gen.propose_random_pool(attempted_proposals=attempts)
    return gen, [
        n for n in pool if cfg["min_nodes"] <= n.node_count <= cfg["max_nodes"]
    ]


def offspring(gen, rng, parents, n, seen, lo):
    result = []
    stats = Counter()
    modes = [
        "subtree_mutation",
        "point_mutation",
        "terminal_mutation",
        "window_mutation",
        "normalization_mutation",
        "hoist_mutation",
    ]
    for _ in range(n * 250):
        p = parents[rng.integers(len(parents))]
        stats["attempts"] += 1
        try:
            if rng.random() < 0.4:
                q = parents[rng.integers(len(parents))]
                # Use the kernel's native typed subtree exchange and structure gate.
                child = canonicalize(gen._crossover(p, q))
                typ = "crossover"
            else:
                typ = "mutation"
                child = gen.propose_controlled_mutation(
                    p,
                    family=str(rng.choice(modes)),
                    random_seed=int(rng.integers(2**32)),
                )
            if (
                child.node_count < lo
                or gen.proposal_structure_failure(child) is not None
            ):
                continue
            h = child.structural_hash
        except (ValueError, TypeError, IndexError, KeyError):
            stats["invalid"] += 1
            continue
        if h not in seen:
            seen.add(h)
            result.append(child)
            stats[typ] += 1
            if len(result) == n:
                return result, stats
    raise ValueError("insufficient distinct typed children")


def paired_search(s, terms, seed, indices, y, cfg, n):
    if not np.isnat(s.return_available_at).all() or len(y) != len(indices):
        raise ValueError("requires label-free bank and sliced discovery outcomes")
    rng = np.random.default_rng(seed)
    init, extra, rounds = [cfg[k] for k in ("initial", "additional", "rounds")]
    gen, pool = proposals(s, terms, seed, cfg, 2200)
    if len(pool) < init + extra * rounds:
        raise ValueError("random reservoir")
    v0 = evaluate_nodes(s, pool[:init], indices)
    rows = []
    selected = {}
    for a in ["R", "G"]:
        nodes = pool[:init]
        seen = {v.structural_hash for v in nodes}
        values = v0.copy()
        audit = Counter()
        for turn in range(rounds + 1):
            fit, count, mu = fitness(values, y, cfg["min_ic_months"])
            order = np.flatnonzero(fit >= 0)
            order = order[np.argsort(-fit[order], kind="stable")]
            ids = distinct(values, order, n, cfg["max_rank_similarity"])
            if len(ids) < n:
                raise ValueError(("insufficient qualified search inputs", len(ids)))
            if turn == rounds:
                break
            if a == "R":
                born = pool[len(nodes) : len(nodes) + extra]
            else:
                born, stat = offspring(
                    gen, rng, [nodes[i] for i in ids], extra, seen, cfg["min_nodes"]
                )
                audit.update(stat)
            values = np.concatenate([values, evaluate_nodes(s, born, indices)])
            nodes = nodes + born
        assert (
            len(nodes)
            == len({k.structural_hash for k in nodes})
            == init + extra * rounds
        )
        selected[a] = [nodes[i] for i in ids]
        for i, node in enumerate(nodes):
            rows.append(
                dict(
                    source=a,
                    slot=i,
                    round=max(0, (i - init) // extra + 1),
                    expression_hash=node.structural_hash,
                    nodes=node.node_count,
                    formula=node.expression,
                    ast_json=node.canonical_json,
                    chosen=i in ids,
                    observations=int(count[i]),
                    signed_mean=float(mu[i]),
                    fitness=float(fit[i]),
                    crosses=audit["crossover"],
                    mutations=audit["mutation"],
                    child_attempts=audit["attempts"],
                )
            )
    return selected, rows
