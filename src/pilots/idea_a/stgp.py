"""Strongly-Typed Genetic Programming (STGP) grammar and baseline policies for Idea A."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np


SCALAR_TERMINALS = (
    "entropy_now",
    "top2_margin",
    "max_prob",
    "step_t",
    "tokens_ratio",
    "budget_rem",
    "cost_next",
)

VEC_TERMINALS = (
    "wm_flip_prob",
    "wm_info_gain",
    "wm_epistemic",
    "spatial_prior",
    "unvisited_mask",
)

BOOL_TERMINALS = ("can_step", "has_budget")


def _pdiv(a: Any, b: Any) -> Any:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        b_arr = np.asarray(b, dtype=np.float64)
        safe = np.where(np.abs(b_arr) > 1e-6, b_arr, np.sign(b_arr) * 1e-6 + 1e-6)
        return np.clip(np.asarray(a, dtype=np.float64) / safe, -50.0, 50.0)
    return float(np.clip(a / b if abs(b) > 1e-6 else a / (1e-6 if b >= 0 else -1e-6), -50.0, 50.0))


@dataclass
class GPNode:
    """Typed expression tree node."""

    ret_type: str  # "Scalar", "ActionVec", "Bool", "Action"
    op: str
    children: list[GPNode]
    const: float | None = None

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def to_str(self) -> str:
        if self.op == "const":
            return f"{self.const:.3f}"
        if not self.children:
            return self.op
        args = ", ".join(c.to_str() for c in self.children)
        return f"{self.op}({args})"


def _eval_node(node: GPNode, ctx: dict[str, Any], n_actions: int) -> Any:
    op = node.op
    if op == "const":
        return float(node.const or 0.0)
    if not node.children:
        val = ctx[op]
        if node.ret_type == "ActionVec":
            return np.asarray(val, dtype=np.float64).copy()
        return val

    if op == "if_action":
        if not bool(ctx["can_step"]) or not bool(ctx["has_budget"]):
            return None
        stop_flag = bool(_eval_node(node.children[0], ctx, n_actions))
        if stop_flag:
            return None
        scores = np.asarray(_eval_node(node.children[1], ctx, n_actions), dtype=np.float64)
        valid = np.asarray(ctx["unvisited_mask"], dtype=np.float64) > 0.5
        if not np.any(valid):
            return None
        scores = np.where(valid, np.nan_to_num(scores, nan=-1e9, posinf=1e6, neginf=-1e9), -1e12)
        return int(np.argmax(scores))

    if op == "if_scalar":
        cond = bool(_eval_node(node.children[0], ctx, n_actions))
        return float(_eval_node(node.children[1 if cond else 2], ctx, n_actions))

    vals = [_eval_node(c, ctx, n_actions) for c in node.children]
    if op == "+":
        return float(np.clip(vals[0] + vals[1], -50.0, 50.0))
    if op == "-":
        return float(np.clip(vals[0] - vals[1], -50.0, 50.0))
    if op == "*":
        return float(np.clip(vals[0] * vals[1], -50.0, 50.0))
    if op == "pdiv":
        return float(_pdiv(vals[0], vals[1]))
    if op == "log1p":
        return float(np.log1p(max(0.0, vals[0])))
    if op == "max":
        return float(max(vals[0], vals[1]))
    if op == "min":
        return float(min(vals[0], vals[1]))
    if op == "lt":
        return bool(vals[0] < vals[1])
    if op == "gt":
        return bool(vals[0] > vals[1])
    if op == "and":
        return bool(vals[0] and vals[1])
    if op == "or":
        return bool(vals[0] or vals[1])
    if op == "not":
        return bool(not vals[0])
    if op == "vec_add":
        return np.clip(vals[0] + vals[1], -50.0, 50.0)
    if op == "vec_sub":
        return np.clip(vals[0] - vals[1], -50.0, 50.0)
    if op == "vec_mul":
        return np.clip(vals[0] * vals[1], -50.0, 50.0)
    if op == "vec_div":
        return _pdiv(vals[0], vals[1])
    if op == "vec_scale":
        return np.clip(float(vals[0]) * np.asarray(vals[1], dtype=np.float64), -50.0, 50.0)
    if op == "vec_mask_visited":
        return np.asarray(vals[0], dtype=np.float64) * np.asarray(ctx["unvisited_mask"], dtype=np.float64)
    raise ValueError(f"Unknown GP op: {op!r}")


class GPProgram:
    """Strongly-typed active perception policy tree."""

    def __init__(self, root: GPNode, n_actions: int = 4) -> None:
        assert root.ret_type == "Action", "GPProgram root must have type Action"
        self.root = root
        self.n_actions = int(n_actions)

    def evaluate(self, ctx: dict[str, Any]) -> int | None:
        return _eval_node(self.root, ctx, self.n_actions)

    def size(self) -> int:
        return self.root.size()

    def depth(self) -> int:
        return self.root.depth()

    def to_str(self) -> str:
        return self.root.to_str()

    def copy(self) -> GPProgram:
        return GPProgram(copy.deepcopy(self.root), n_actions=self.n_actions)


def _rand_terminal(ret_type: str, rng: np.random.Generator, allow_wm: bool) -> GPNode:
    if ret_type == "Scalar":
        if rng.random() < 0.30:
            return GPNode("Scalar", "const", [], const=float(rng.uniform(-1.5, 2.5)))
        op = str(rng.choice(SCALAR_TERMINALS))
        return GPNode("Scalar", op, [])
    if ret_type == "ActionVec":
        pool = VEC_TERMINALS if allow_wm else ("spatial_prior", "unvisited_mask")
        op = str(rng.choice(pool))
        return GPNode("ActionVec", op, [])
    if ret_type == "Bool":
        if rng.random() < 0.85:
            choice = int(rng.integers(0, 3))
            if choice == 0:
                return GPNode("Bool", "lt", [
                    GPNode("Scalar", "entropy_now", []),
                    GPNode("Scalar", "const", [], const=float(rng.uniform(0.15, 1.20))),
                ])
            if choice == 1:
                return GPNode("Bool", "gt", [
                    GPNode("Scalar", "max_prob", []),
                    GPNode("Scalar", "const", [], const=float(rng.uniform(0.45, 0.95))),
                ])
            return GPNode("Bool", "gt", [
                GPNode("Scalar", "top2_margin", []),
                GPNode("Scalar", "const", [], const=float(rng.uniform(0.15, 0.85))),
            ])
        flag = str(rng.choice(BOOL_TERMINALS))
        return GPNode("Bool", "not", [GPNode("Bool", flag, [])])
    raise ValueError(f"No terminal for type {ret_type!r}")


def _rand_tree(ret_type: str, max_depth: int, rng: np.random.Generator, allow_wm: bool) -> GPNode:
    if ret_type == "Action":
        if max_depth <= 1:
            return GPNode("Action", "if_action", [
                _rand_terminal("Bool", rng, allow_wm),
                _rand_terminal("ActionVec", rng, allow_wm),
            ])
        return GPNode("Action", "if_action", [
            _rand_tree("Bool", max_depth - 1, rng, allow_wm),
            _rand_tree("ActionVec", max_depth - 1, rng, allow_wm),
        ])

    if max_depth <= 1 or rng.random() < 0.38:
        return _rand_terminal(ret_type, rng, allow_wm)

    if ret_type == "Scalar":
        op = str(rng.choice(["+", "-", "*", "pdiv", "log1p", "max", "min", "if_scalar"]))
        if op == "log1p":
            return GPNode("Scalar", op, [_rand_tree("Scalar", max_depth - 1, rng, allow_wm)])
        if op == "if_scalar":
            return GPNode("Scalar", op, [
                _rand_tree("Bool", max_depth - 1, rng, allow_wm),
                _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
                _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
            ])
        return GPNode("Scalar", op, [
            _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
            _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
        ])

    if ret_type == "Bool":
        op = str(rng.choice(["lt", "gt", "and", "or", "not"]))
        if op == "not":
            return GPNode("Bool", op, [_rand_tree("Bool", max_depth - 1, rng, allow_wm)])
        if op in ("and", "or"):
            return GPNode("Bool", op, [
                _rand_tree("Bool", max_depth - 1, rng, allow_wm),
                _rand_tree("Bool", max_depth - 1, rng, allow_wm),
            ])
        return GPNode("Bool", op, [
            _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
            _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
        ])

    if ret_type == "ActionVec":
        op = str(rng.choice(["vec_add", "vec_sub", "vec_mul", "vec_div", "vec_scale", "vec_mask_visited"]))
        if op == "vec_mask_visited":
            return GPNode("ActionVec", op, [_rand_tree("ActionVec", max_depth - 1, rng, allow_wm)])
        if op == "vec_scale":
            return GPNode("ActionVec", op, [
                _rand_tree("Scalar", max_depth - 1, rng, allow_wm),
                _rand_tree("ActionVec", max_depth - 1, rng, allow_wm),
            ])
        return GPNode("ActionVec", op, [
            _rand_tree("ActionVec", max_depth - 1, rng, allow_wm),
            _rand_tree("ActionVec", max_depth - 1, rng, allow_wm),
        ])

    raise ValueError(f"Unsupported type: {ret_type!r}")


def random_program(
    rng: np.random.Generator,
    max_depth: int = 5,
    n_actions: int = 4,
    allow_wm: bool = True,
) -> GPProgram:
    return GPProgram(_rand_tree("Action", max_depth, rng, allow_wm), n_actions=n_actions)


def _collect_nodes(node: GPNode, parent: GPNode | None = None, child_idx: int = -1):
    items = [(node, parent, child_idx)]
    for i, c in enumerate(node.children):
        items.extend(_collect_nodes(c, node, i))
    return items


def subtree_crossover(
    p1: GPProgram,
    p2: GPProgram,
    rng: np.random.Generator,
    max_depth: int = 6,
) -> GPProgram:
    c1 = p1.copy()
    nodes1 = [x for x in _collect_nodes(c1.root) if x[1] is not None]
    nodes2 = [x for x in _collect_nodes(p2.root) if x[1] is not None]
    if not nodes1 or not nodes2:
        return c1
    target, parent, cidx = nodes1[int(rng.integers(0, len(nodes1)))]
    donors = [n for n, _, _ in nodes2 if n.ret_type == target.ret_type]
    if not donors:
        return c1
    donor = copy.deepcopy(donors[int(rng.integers(0, len(donors)))])
    parent.children[cidx] = donor
    if c1.depth() > max_depth:
        return p1.copy()
    return c1


def mutate_program(
    p: GPProgram,
    rng: np.random.Generator,
    max_depth: int = 6,
    allow_wm: bool = True,
) -> GPProgram:
    child = p.copy()
    nodes = [x for x in _collect_nodes(child.root) if x[1] is not None]
    if not nodes:
        return random_program(rng, max_depth=min(5, max_depth), n_actions=p.n_actions, allow_wm=allow_wm)
    target, parent, cidx = nodes[int(rng.integers(0, len(nodes)))]
    if target.op == "const" and rng.random() < 0.7:
        target.const = float(np.clip((target.const or 0.0) + rng.normal(0.0, 0.35), -3.0, 4.0))
        return child
    sub_depth = max(1, min(3, max_depth - 1))
    parent.children[cidx] = _rand_tree(target.ret_type, sub_depth, rng, allow_wm)
    if child.depth() > max_depth:
        return p.copy()
    return child


class StaticPolicy:
    """Fixed non-adaptive acquisition schedule (baseline)."""

    def __init__(self, action_seq: tuple[int, ...]) -> None:
        self.action_seq = action_seq

    def evaluate(self, ctx: dict[str, Any]) -> int | None:
        t = int(round(ctx["step_t"]))
        if t >= len(self.action_seq) or not bool(ctx["can_step"]):
            return None
        return int(self.action_seq[t])

    def size(self) -> int:
        return 1 + len(self.action_seq)


class GreedyInfoGainPolicy:
    """Myopic baseline: stop if entropy < threshold, else pick highest WM info gain."""

    def __init__(self, stop_entropy: float = 0.45) -> None:
        self.stop_entropy = float(stop_entropy)

    def evaluate(self, ctx: dict[str, Any]) -> int | None:
        if not bool(ctx["can_step"]) or float(ctx["entropy_now"]) <= self.stop_entropy:
            return None
        scores = np.asarray(ctx["wm_info_gain"], dtype=np.float64)
        valid = np.asarray(ctx["unvisited_mask"], dtype=np.float64) > 0.5
        if not np.any(valid):
            return None
        return int(np.argmax(np.where(valid, scores, -1e9)))

    def size(self) -> int:
        return 1


class ThresholdLinearPolicy:
    """Compact linear policy baseline (parameterizable for Weighted-Sum GA / CMA-ES)."""

    def __init__(self, weights: np.ndarray) -> None:
        self.w = np.asarray(weights, dtype=np.float64)

    def evaluate(self, ctx: dict[str, Any]) -> int | None:
        if not bool(ctx["can_step"]):
            return None
        stop_score = (
            self.w[0]
            + self.w[1] * float(ctx["entropy_now"])
            + self.w[2] * float(ctx["top2_margin"])
            + self.w[3] * float(ctx["step_t"])
        )
        if stop_score < 0.0:
            return None
        scores = (
            self.w[4] * np.asarray(ctx["wm_flip_prob"], dtype=np.float64)
            + self.w[5] * np.asarray(ctx["wm_info_gain"], dtype=np.float64)
            + self.w[6] * np.asarray(ctx["wm_epistemic"], dtype=np.float64)
            + self.w[7] * np.asarray(ctx["spatial_prior"], dtype=np.float64)
        )
        valid = np.asarray(ctx["unvisited_mask"], dtype=np.float64) > 0.5
        if not np.any(valid):
            return None
        return int(np.argmax(np.where(valid, scores, -1e9)))

    def size(self) -> int:
        return int(self.w.size)
