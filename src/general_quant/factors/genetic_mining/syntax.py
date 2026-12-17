"""Immutable typed AST plus NaN-safe canonical rewrites."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .operators import (
    ALLOWED_CONSTANTS,
    OPERATOR_REGISTRY,
    WINDOWS,
    GeneticTypeError,
    infer_output_type,
)
from .types import SCALAR_TYPE, WINDOW_DAYS_TYPE, ValueType


@dataclass(frozen=True)
class AstNode:
    kind: str
    name: str
    value_type: ValueType
    children: tuple["AstNode", ...] = ()
    literal: float | int | None = None
    terminal_family: str | None = None
    prior_ancestor: str | None = None

    @classmethod
    def terminal(
        cls,
        name: str,
        value_type: ValueType,
        *,
        family: str,
        prior_ancestor: str | None = None,
    ) -> "AstNode":
        return cls(
            "terminal",
            name,
            value_type,
            terminal_family=family,
            prior_ancestor=prior_ancestor,
        )

    @classmethod
    def constant(cls, value: float, *, derived: bool = False) -> "AstNode":
        numeric = float(value)
        if numeric not in ALLOWED_CONSTANTS and not (derived and numeric == 0.0):
            raise GeneticTypeError(f"constant must be one of {ALLOWED_CONSTANTS}")
        return cls("constant", "constant", SCALAR_TYPE, literal=numeric)

    @classmethod
    def window(cls, value: int) -> "AstNode":
        if int(value) not in WINDOWS:
            raise GeneticTypeError(f"window must be one of {WINDOWS}")
        return cls("window", "window", WINDOW_DAYS_TYPE, literal=int(value))

    @classmethod
    def op(cls, name: str, *children: "AstNode") -> "AstNode":
        output = infer_output_type(name, [child.value_type for child in children])
        return cls("operator", name, output, tuple(children))

    def to_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "kind": self.kind,
            "name": self.name,
            "value_type": self.value_type.to_dict(),
        }
        if self.children:
            row["children"] = [child.to_dict() for child in self.children]
        if self.literal is not None:
            row["literal"] = self.literal
        if self.terminal_family is not None:
            row["terminal_family"] = self.terminal_family
        if self.prior_ancestor is not None:
            row["prior_ancestor"] = self.prior_ancestor
        return row

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AstNode":
        children = tuple(cls.from_dict(child) for child in value.get("children", ()))
        node = cls(
            kind=str(value["kind"]),
            name=str(value["name"]),
            value_type=ValueType.from_dict(value["value_type"]),
            children=children,
            literal=value.get("literal"),
            terminal_family=value.get("terminal_family"),
            prior_ancestor=value.get("prior_ancestor"),
        )
        if node.kind == "operator":
            expected = infer_output_type(
                node.name, [child.value_type for child in children]
            )
            if expected != node.value_type:
                raise GeneticTypeError(
                    f"serialized type does not match operator {node.name}"
                )
        return node

    @property
    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    @property
    def structural_hash(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()

    @property
    def expression(self) -> str:
        if self.kind == "terminal":
            return self.name
        if self.kind in {"constant", "window"}:
            return str(self.literal)
        return f"{self.name}({','.join(child.expression for child in self.children)})"

    @property
    def node_count(self) -> int:
        return 1 + sum(child.node_count for child in self.children)

    @property
    def depth(self) -> int:
        return 1 + max((child.depth for child in self.children), default=0)

    @property
    def complexity(self) -> float:
        if self.kind == "terminal":
            own = 1.5 if self.prior_ancestor else 1.0
        elif self.kind in {"constant", "window"}:
            own = 0.0
        else:
            own = OPERATOR_REGISTRY[self.name].complexity
        return own + sum(child.complexity for child in self.children)

    def walk(self) -> Iterable["AstNode"]:
        yield self
        for child in self.children:
            yield from child.walk()

    def paths(self) -> tuple[tuple[int, ...], ...]:
        output: list[tuple[int, ...]] = []

        def visit(node: AstNode, path: tuple[int, ...]) -> None:
            output.append(path)
            for index, child in enumerate(node.children):
                visit(child, (*path, index))

        visit(self, ())
        return tuple(output)

    def at(self, path: tuple[int, ...]) -> "AstNode":
        node = self
        for index in path:
            node = node.children[index]
        return node

    def replace(self, path: tuple[int, ...], replacement: "AstNode") -> "AstNode":
        if not path:
            return replacement
        index = path[0]
        children = list(self.children)
        children[index] = children[index].replace(path[1:], replacement)
        return AstNode.op(self.name, *children)


def canonicalize(node: AstNode) -> AstNode:
    if node.kind != "operator":
        return node
    children = tuple(canonicalize(child) for child in node.children)
    name = node.name
    spec = OPERATOR_REGISTRY[name]
    if spec.commutative:
        children = tuple(sorted(children, key=lambda child: child.structural_hash))

    if name == "neg" and children[0].kind == "operator" and children[0].name == "neg":
        return children[0].children[0]
    if name == "add":
        if _is_literal(children[0], 0.0):
            return children[1]
        if _is_literal(children[1], 0.0):
            return children[0]
    if name == "mul":
        if _is_literal(children[0], 1.0):
            return children[1]
        if _is_literal(children[1], 1.0):
            return children[0]
    if (
        name == "delay"
        and children[0].kind == "operator"
        and children[0].name == "delay"
    ):
        combined = int(children[0].children[1].literal) + int(children[1].literal)
        if combined in WINDOWS:
            return AstNode.op(
                "delay", children[0].children[0], AstNode.window(combined)
            )
    if (
        name == "cs_rank"
        and children[0].kind == "operator"
        and children[0].name == "cs_rank"
    ):
        return children[0]

    folded = _fold_constants(name, children)
    return folded if folded is not None else AstNode.op(name, *children)


def canonical_hash(node: AstNode) -> str:
    return canonicalize(node).structural_hash


def _fold_constants(name: str, children: tuple[AstNode, ...]) -> AstNode | None:
    if not children or any(child.kind != "constant" for child in children):
        return None
    values = [float(child.literal) for child in children]
    if name == "neg":
        result = -values[0]
    elif name == "abs":
        result = abs(values[0])
    elif name == "signed_log1p":
        result = math.copysign(math.log1p(abs(values[0])), values[0])
    elif name == "signed_sqrt":
        result = math.copysign(math.sqrt(abs(values[0])), values[0])
    elif name == "add":
        result = values[0] + values[1]
    elif name == "sub":
        result = values[0] - values[1]
    elif name == "mul":
        result = values[0] * values[1]
    elif name == "safe_div" and abs(values[1]) > 1e-8:
        result = values[0] / values[1]
    elif name == "min2":
        result = min(values)
    elif name == "max2":
        result = max(values)
    elif name == "mean2":
        result = sum(values) / 2.0
    else:
        return None
    if result in ALLOWED_CONSTANTS:
        return AstNode.constant(result)
    return AstNode.constant(0.0, derived=True) if result == 0.0 else None


def _is_literal(node: AstNode, value: float) -> bool:
    return node.kind == "constant" and float(node.literal) == value


def validate_root(node: AstNode) -> None:
    if not node.value_type.is_monthly_industry:
        raise GeneticTypeError("genetic factor root must be a MonthlyIndustryPanel")


__all__ = ["AstNode", "canonical_hash", "canonicalize", "validate_root"]
