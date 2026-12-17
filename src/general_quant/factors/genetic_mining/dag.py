"""Cross-expression common-subexpression DAG compilation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from .syntax import AstNode, canonicalize, validate_root


@dataclass(frozen=True)
class DagNode:
    node_hash: str
    node: AstNode
    child_hashes: tuple[str, ...]
    level: int
    reference_count: int


@dataclass(frozen=True)
class CompiledDag:
    nodes: tuple[DagNode, ...]
    roots: tuple[str, ...]
    root_nodes: tuple[AstNode, ...]
    by_hash: Mapping[str, DagNode]
    ast_node_count: int

    @property
    def unique_node_count(self) -> int:
        return len(self.nodes)

    @property
    def cse_reuse_ratio(self) -> float:
        return 1.0 - self.unique_node_count / max(self.ast_node_count, 1)


def compile_dag(expressions: Sequence[AstNode]) -> CompiledDag:
    canonical = tuple(canonicalize(expression) for expression in expressions)
    for expression in canonical:
        validate_root(expression)

    nodes: dict[str, AstNode] = {}
    levels: dict[str, int] = {}
    references: Counter[str] = Counter()

    def visit(node: AstNode) -> str:
        node_hash = node.structural_hash
        if node_hash in nodes:
            return node_hash
        child_hashes = tuple(visit(child) for child in node.children)
        nodes[node_hash] = node
        levels[node_hash] = (
            0 if not child_hashes else 1 + max(levels[item] for item in child_hashes)
        )
        references.update(child_hashes)
        return node_hash

    roots = tuple(visit(expression) for expression in canonical)
    references.update(roots)
    ordered_hashes = sorted(nodes, key=lambda item: (levels[item], item))
    rows = tuple(
        DagNode(
            node_hash=node_hash,
            node=nodes[node_hash],
            child_hashes=tuple(
                child.structural_hash for child in nodes[node_hash].children
            ),
            level=levels[node_hash],
            reference_count=references[node_hash],
        )
        for node_hash in ordered_hashes
    )
    return CompiledDag(
        nodes=rows,
        roots=roots,
        root_nodes=canonical,
        by_hash=MappingProxyType({row.node_hash: row for row in rows}),
        ast_node_count=sum(expression.node_count for expression in canonical),
    )


__all__ = ["CompiledDag", "DagNode", "compile_dag"]
