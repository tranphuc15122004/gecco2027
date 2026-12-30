"""Closed, total, strongly-typed 2-head STGP grammar for Alibi-GP."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import rankdata

from alibi_gp.graph import FEATURES, TokenGraph

EDGE_TYPES: tuple[str, ...] = ("E_hid", "E_lex", "E_span")
DIR_CHOICES: tuple[str, ...] = ("both", "upstream", "downstream")
ALLOWED_K: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
MAX_DEPTH: int = 6
MAX_UNIQUE_NODES: int = 36
MAX_TOTAL_COALITION: int = 16
CONST_LO: float = -2.0
CONST_HI: float = 2.0
OUT_LO: float = -10.0
OUT_HI: float = 10.0
SENTINEL_EXCL: float = -10.0
EPS_DIV: float = 1e-6


@dataclass(frozen=True)
class ASTNode:
    op: str
    out_type: str  # "Scalar" | "Vec" | "Mask"
    children: tuple["ASTNode", ...] = ()
    value: Any = None  # float for Const, str for terminal/edge/dir, int for ConstInt


@dataclass(frozen=True)
class Program:
    gate: ASTNode
    score_a: ASTNode
    score_b: ASTNode
    k_a: int
    k_b: int


def _clean_scalar(val: float) -> float:
    if not np.isfinite(val):
        return 0.0
    return float(np.clip(val, OUT_LO, OUT_HI))


def _clean_vec(arr: np.ndarray) -> np.ndarray:
    out = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, OUT_LO, OUT_HI).astype(np.float32)


def _div_safe_scalar(a: float, b: float) -> float:
    denom = (b + EPS_DIV) if b >= 0.0 else (b - EPS_DIV)
    return _clean_scalar(a / denom)


def _div_safe_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.where(b >= 0.0, b + EPS_DIV, b - EPS_DIV)
    return _clean_vec(a / denom)


def _sigmoid_safe(arr: np.ndarray) -> np.ndarray:
    x = np.clip(np.nan_to_num(arr, nan=0.0, posinf=OUT_HI, neginf=OUT_LO), -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _rank_norm(vec: np.ndarray, elig: np.ndarray) -> np.ndarray:
    out = np.zeros_like(vec, dtype=np.float32)
    idx = np.flatnonzero(elig)
    n = idx.size
    if n == 0:
        return out
    if n == 1:
        out[idx[0]] = 0.5
        return out
    vals = vec[idx]
    if np.allclose(vals, vals[0]):
        out[idx] = 0.5
        return out
    ranks = rankdata(vals, method="average") - 1.0  # 0..n-1
    out[idx] = (ranks / float(n - 1)).astype(np.float32)
    return _clean_vec(out)


def _topk_mask(vec: np.ndarray, k: int, elig: np.ndarray) -> np.ndarray:
    mask = np.zeros(vec.shape[0], dtype=bool)
    idx = np.flatnonzero(elig)
    if idx.size == 0:
        return mask
    k_eff = min(int(k), int(idx.size))
    # Deterministic tie-break by lower token index.
    ranked = sorted(idx.tolist(), key=lambda i: (-float(vec[i]), i))
    for i in ranked[:k_eff]:
        mask[i] = True
    return mask


def _propagate(
    vec: np.ndarray,
    adj_lists: list[list[int]],
    mode: str,
) -> np.ndarray:
    L = vec.shape[0]
    out = np.zeros(L, dtype=np.float32)
    if mode == "mean":
        for i, nbrs in enumerate(adj_lists):
            if nbrs:
                out[i] = float(np.mean(vec[nbrs]))
    elif mode == "max":
        for i, nbrs in enumerate(adj_lists):
            if nbrs:
                out[i] = float(np.max(vec[nbrs]))
    elif mode == "two_hop_max":
        # Fix M12: skip dead-end first-hop neighbors instead of injecting spurious 0.0 over negative values!
        one_hop_val = np.full(L, -np.inf, dtype=np.float32)
        for i, nbrs in enumerate(adj_lists):
            if nbrs:
                one_hop_val[i] = float(np.max(vec[nbrs]))
        for i, nbrs in enumerate(adj_lists):
            valid = [float(one_hop_val[j]) for j in nbrs if np.isfinite(one_hop_val[j])]
            if valid:
                out[i] = float(max(valid))
    else:
        raise ValueError(f"Unknown prop mode: {mode!r}")
    return _clean_vec(out)


def _eval_node(node: ASTNode, graph: TokenGraph) -> Any:
    elig = graph.eligible_mask
    L = graph.length
    op = node.op

    # Terminals
    if op == "Const":
        return _clean_scalar(float(node.value))
    if op == "Feat":
        return _clean_vec(graph.feature_map[str(node.value)])

    # Scalar ops
    if node.out_type == "Scalar":
        if op in ("Max", "Mean", "Std", "Q90", "Q10"):
            v = _eval_node(node.children[0], graph)
            vals = v[elig]
            if vals.size == 0:
                return 0.0
            if op == "Max":
                return _clean_scalar(float(np.max(vals)))
            if op == "Mean":
                return _clean_scalar(float(np.mean(vals)))
            if op == "Std":
                return _clean_scalar(float(np.std(vals)))
            if op == "Q90":
                return _clean_scalar(float(np.quantile(vals, 0.90)))
            return _clean_scalar(float(np.quantile(vals, 0.10)))
        if op == "DotMean":
            v1 = _eval_node(node.children[0], graph)
            v2 = _eval_node(node.children[1], graph)
            if not np.any(elig):
                return 0.0
            return _clean_scalar(float(np.mean(v1[elig] * v2[elig])))
        if op == "SAdd":
            return _clean_scalar(_eval_node(node.children[0], graph) + _eval_node(node.children[1], graph))
        if op == "SSub":
            return _clean_scalar(_eval_node(node.children[0], graph) - _eval_node(node.children[1], graph))
        if op == "SMul":
            return _clean_scalar(_eval_node(node.children[0], graph) * _eval_node(node.children[1], graph))
        if op == "SDivSafe":
            return _div_safe_scalar(_eval_node(node.children[0], graph), _eval_node(node.children[1], graph))
        if op == "SThreshold":
            return _clean_scalar(_eval_node(node.children[0], graph) - float(node.value))
        raise ValueError(f"Unknown Scalar op: {op!r}")

    # Mask ops
    if node.out_type == "Mask":
        if op == "TopKMask":
            v = _eval_node(node.children[0], graph)
            return _topk_mask(v, int(node.value), elig)
        raise ValueError(f"Unknown Mask op: {op!r}")

    # Vec ops
    if op == "RankNorm":
        return _rank_norm(_eval_node(node.children[0], graph), elig)
    if op == "VAdd":
        return _clean_vec(_eval_node(node.children[0], graph) + _eval_node(node.children[1], graph))
    if op == "VSub":
        return _clean_vec(_eval_node(node.children[0], graph) - _eval_node(node.children[1], graph))
    if op == "VMul":
        return _clean_vec(_eval_node(node.children[0], graph) * _eval_node(node.children[1], graph))
    if op == "VNeg":
        return _clean_vec(-_eval_node(node.children[0], graph))
    if op == "VDivSafe":
        return _div_safe_vec(_eval_node(node.children[0], graph), _eval_node(node.children[1], graph))
    if op == "Sigmoid":
        return _sigmoid_safe(_eval_node(node.children[0], graph))
    if op == "Abs":
        return _clean_vec(np.abs(_eval_node(node.children[0], graph)))
    if op == "MaxEl":
        return _clean_vec(np.maximum(_eval_node(node.children[0], graph), _eval_node(node.children[1], graph)))
    if op == "MinEl":
        return _clean_vec(np.minimum(_eval_node(node.children[0], graph), _eval_node(node.children[1], graph)))
    if op == "Scale":
        return _clean_vec(_eval_node(node.children[0], graph) * float(node.value))
    if op == "GateIfGt":
        v1 = _eval_node(node.children[0], graph)
        v2 = _eval_node(node.children[1], graph)
        v4 = _eval_node(node.children[2], graph)
        c = float(node.value)
        return _clean_vec(np.where(v1 > (v2 + c), v4, v1))
    if op in ("PropMean", "PropMax", "TwoHopMax"):
        v = _eval_node(node.children[0], graph)
        etype, direction = node.value
        adj_lists = graph.adj[etype][direction]
        mode = "mean" if op == "PropMean" else ("max" if op == "PropMax" else "two_hop_max")
        return _propagate(v, adj_lists, mode=mode)
    if op == "MaskToVec":
        m = _eval_node(node.children[0], graph)
        return m.astype(np.float32) if L > 0 else np.zeros(0, dtype=np.float32)
    if op == "ExcludeMask":
        v = _eval_node(node.children[0], graph)
        m = _eval_node(node.children[1], graph)
        return _clean_vec(np.where(m, SENTINEL_EXCL, v))
    raise ValueError(f"Unknown Vec op: {op!r}")


def evaluate_program(prog: Program, graph: TokenGraph) -> tuple[bool, list[int], list[int]]:
    """Evaluate 2-head program on TokenGraph -> (fired, A, B).

    Enforces abstention if Gate <= 0, n_elig < 4, |A| < 2, or |B| < 2.
    Enforces strict disjointness A ∩ B = ∅, exclusion of F, and |A| + |B| <= 16.
    """
    elig_idx = np.flatnonzero(graph.eligible_mask)
    if elig_idx.size < 4:
        return False, [], []
    gate_val = _eval_node(prog.gate, graph)
    if not np.isfinite(gate_val) or gate_val <= 0.0:
        return False, [], []

    score_a = _eval_node(prog.score_a, graph)
    score_b = _eval_node(prog.score_b, graph)

    # Select A: top k_a eligible tokens with score_a > 0 (tie-break: lowest index).
    cand_a = [int(i) for i in elig_idx if float(score_a[i]) > 0.0]
    cand_a.sort(key=lambda i: (-float(score_a[i]), i))
    k_a_cap = min(int(prog.k_a), MAX_TOTAL_COALITION - 2)
    set_a = cand_a[:k_a_cap]
    if len(set_a) < 2:
        return False, [], []

    a_lookup = set(set_a)
    cand_b = [int(i) for i in elig_idx if int(i) not in a_lookup and float(score_b[i]) > 0.0]
    cand_b.sort(key=lambda i: (-float(score_b[i]), i))
    k_b_cap = min(int(prog.k_b), MAX_TOTAL_COALITION - len(set_a))
    set_b = cand_b[:k_b_cap]
    if len(set_b) < 2:
        return False, [], []

    return True, sorted(set_a), sorted(set_b)


def node_depth(node: ASTNode) -> int:
    if not node.children:
        return 1
    return 1 + max(node_depth(c) for c in node.children)


def program_depth(prog: Program) -> int:
    return max(node_depth(prog.gate), node_depth(prog.score_a), node_depth(prog.score_b))


def _unique_subtrees(node: ASTNode, seen: set[ASTNode]) -> None:
    seen.add(node)
    for c in node.children:
        _unique_subtrees(c, seen)


def unique_node_count(prog: Program) -> int:
    """Count unique AST nodes across all three heads (shared DAG subtrees counted once)."""
    seen: set[ASTNode] = set()
    _unique_subtrees(prog.gate, seen)
    _unique_subtrees(prog.score_a, seen)
    _unique_subtrees(prog.score_b, seen)
    return len(seen)


def _contains_relational(node: ASTNode) -> bool:
    if node.op in ("PropMean", "PropMax", "TwoHopMax"):
        return True
    if node.op == "Feat" and node.value == "lex_deg":
        return True
    return any(_contains_relational(c) for c in node.children)


def _is_valid_program(prog: Program, allow_relational: bool = True) -> bool:
    base_ok = (
        prog.gate.out_type == "Scalar"
        and prog.score_a.out_type == "Vec"
        and prog.score_b.out_type == "Vec"
        and prog.k_a in ALLOWED_K
        and prog.k_b in ALLOWED_K
        and program_depth(prog) <= MAX_DEPTH
        and unique_node_count(prog) <= MAX_UNIQUE_NODES
    )
    if not base_ok:
        return False
    if not allow_relational:
        return not (_contains_relational(prog.gate) or _contains_relational(prog.score_a) or _contains_relational(prog.score_b))
    return True


def _rand_const(rng: np.random.Generator) -> float:
    return float(np.clip(rng.uniform(CONST_LO, CONST_HI), CONST_LO, CONST_HI))


def _random_tree(
    out_type: str,
    max_depth: int,
    rng: np.random.Generator,
    allow_relational: bool = True,
) -> ASTNode:
    if max_depth <= 1:
        if out_type == "Scalar":
            return ASTNode("Const", "Scalar", (), _rand_const(rng))
        if out_type == "Vec":
            feats = FEATURES if allow_relational else tuple(f for f in FEATURES if f != "lex_deg")
            return ASTNode("Feat", "Vec", (), str(rng.choice(feats)))
        if out_type == "Mask":
            v = _random_tree("Vec", 1, rng, allow_relational=allow_relational)
            return ASTNode("TopKMask", "Mask", (v,), int(rng.choice(ALLOWED_K)))
        raise ValueError(f"Unknown type: {out_type!r}")

    if out_type == "Scalar":
        choices = ["Max", "Mean", "Std", "Q90", "Q10", "DotMean", "SAdd", "SSub", "SMul", "SDivSafe", "SThreshold", "Const"]
        op = str(rng.choice(choices))
        if op == "Const":
            return ASTNode("Const", "Scalar", (), _rand_const(rng))
        if op in ("Max", "Mean", "Std", "Q90", "Q10"):
            return ASTNode(op, "Scalar", (_random_tree("Vec", max_depth - 1, rng, allow_relational),))
        if op == "DotMean":
            return ASTNode(
                op, "Scalar",
                (
                    _random_tree("Vec", max_depth - 1, rng, allow_relational),
                    _random_tree("Vec", max_depth - 1, rng, allow_relational),
                ),
            )
        if op == "SThreshold":
            return ASTNode(
                op, "Scalar",
                (_random_tree("Scalar", max_depth - 1, rng, allow_relational),),
                _rand_const(rng),
            )
        return ASTNode(
            op, "Scalar",
            (
                _random_tree("Scalar", max_depth - 1, rng, allow_relational),
                _random_tree("Scalar", max_depth - 1, rng, allow_relational),
            ),
        )

    if out_type == "Mask":
        return ASTNode(
            "TopKMask", "Mask",
            (_random_tree("Vec", max_depth - 1, rng, allow_relational),),
            int(rng.choice(ALLOWED_K)),
        )

    # Vec
    base_ops = [
        "Feat", "RankNorm", "VAdd", "VSub", "VMul", "VNeg", "VDivSafe",
        "Sigmoid", "Abs", "MaxEl", "MinEl", "Scale", "GateIfGt",
        "MaskToVec", "ExcludeMask",
    ]
    if allow_relational:
        base_ops.extend(["PropMean", "PropMax", "TwoHopMax"])
    op = str(rng.choice(base_ops))
    if op == "Feat":
        feats = FEATURES if allow_relational else tuple(f for f in FEATURES if f != "lex_deg")
        return ASTNode("Feat", "Vec", (), str(rng.choice(feats)))
    if op in ("RankNorm", "VNeg", "Sigmoid", "Abs"):
        return ASTNode(op, "Vec", (_random_tree("Vec", max_depth - 1, rng, allow_relational),))
    if op == "Scale":
        return ASTNode(op, "Vec", (_random_tree("Vec", max_depth - 1, rng, allow_relational),), _rand_const(rng))
    if op in ("VAdd", "VSub", "VMul", "VDivSafe", "MaxEl", "MinEl"):
        return ASTNode(
            op, "Vec",
            (
                _random_tree("Vec", max_depth - 1, rng, allow_relational),
                _random_tree("Vec", max_depth - 1, rng, allow_relational),
            ),
        )
    if op == "GateIfGt":
        return ASTNode(
            op, "Vec",
            (
                _random_tree("Vec", max_depth - 1, rng, allow_relational),
                _random_tree("Vec", max_depth - 1, rng, allow_relational),
                _random_tree("Vec", max_depth - 1, rng, allow_relational),
            ),
            _rand_const(rng),
        )
    if op in ("PropMean", "PropMax", "TwoHopMax"):
        etype = str(rng.choice(EDGE_TYPES))
        direction = str(rng.choice(DIR_CHOICES))
        return ASTNode(op, "Vec", (_random_tree("Vec", max_depth - 1, rng, allow_relational),), (etype, direction))
    if op == "MaskToVec":
        return ASTNode(op, "Vec", (_random_tree("Mask", max_depth - 1, rng, allow_relational),))
    if op == "ExcludeMask":
        return ASTNode(
            op, "Vec",
            (
                _random_tree("Vec", max_depth - 1, rng, allow_relational),
                _random_tree("Mask", max_depth - 1, rng, allow_relational),
            ),
        )
    raise ValueError(f"Unhandled Vec op: {op!r}")


def random_program(
    rng: np.random.Generator,
    max_depth: int = 4,
    allow_relational: bool = True,
) -> Program:
    """Sample a valid random 2-head program respecting depth <= 6 and unique nodes <= 36."""
    d_cap = max(1, min(int(max_depth), MAX_DEPTH - 1))
    for _ in range(30):
        gate = _random_tree("Scalar", int(rng.integers(1, d_cap + 1)), rng, allow_relational)
        sa = _random_tree("Vec", int(rng.integers(1, d_cap + 1)), rng, allow_relational)
        sb = _random_tree("Vec", int(rng.integers(1, d_cap + 1)), rng, allow_relational)
        prog = Program(
            gate=gate,
            score_a=sa,
            score_b=sb,
            k_a=int(rng.choice(ALLOWED_K)),
            k_b=int(rng.choice(ALLOWED_K)),
        )
        if _is_valid_program(prog):
            return prog
    # Guaranteed tiny fallback.
    feats = FEATURES if allow_relational else tuple(f for f in FEATURES if f != "lex_deg")
    return Program(
        gate=ASTNode("Const", "Scalar", (), 0.5),
        score_a=ASTNode("Feat", "Vec", (), str(rng.choice(feats))),
        score_b=ASTNode("Feat", "Vec", (), str(rng.choice(feats))),
        k_a=4,
        k_b=4,
    )


def _collect_paths(node: ASTNode, prefix: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], ASTNode]]:
    out = [(prefix, node)]
    for i, c in enumerate(node.children):
        out.extend(_collect_paths(c, prefix + (i,)))
    return out


def _replace_at_path(root: ASTNode, path: tuple[int, ...], replacement: ASTNode) -> ASTNode:
    if not path:
        return replacement
    idx = path[0]
    new_children = list(root.children)
    new_children[idx] = _replace_at_path(new_children[idx], path[1:], replacement)
    return ASTNode(root.op, root.out_type, tuple(new_children), root.value)


def _replace_head(prog: Program, head: str, new_node: ASTNode) -> Program:
    if head == "gate":
        return Program(new_node, prog.score_a, prog.score_b, prog.k_a, prog.k_b)
    if head == "score_a":
        return Program(prog.gate, new_node, prog.score_b, prog.k_a, prog.k_b)
    return Program(prog.gate, prog.score_a, new_node, prog.k_a, prog.k_b)


def _get_head(prog: Program, head: str) -> ASTNode:
    return getattr(prog, head)


def subtree_crossover(
    p1: Program,
    p2: Program,
    rng: np.random.Generator,
    retries: int = 8,
    allow_relational: bool = True,
) -> Program:
    """Type-preserving subtree crossover respecting allow_relational closure (M13)."""
    for _ in range(retries):
        if rng.random() < 0.5:
            head_pair = ("gate", "gate") if rng.random() < 0.4 else (str(rng.choice(["score_a", "score_b"])), str(rng.choice(["score_a", "score_b"])))
            h1, h2 = head_pair
        else:
            h1 = str(rng.choice(["gate", "score_a", "score_b"]))
            h2 = str(rng.choice(["gate", "score_a", "score_b"]))
        paths1 = _collect_paths(_get_head(p1, h1))
        paths2 = _collect_paths(_get_head(p2, h2))
        path1, n1 = paths1[int(rng.integers(0, len(paths1)))]
        matches = [n for _, n in paths2 if n.out_type == n1.out_type and (allow_relational or not _contains_relational(n))]
        if not matches:
            continue
        donor = matches[int(rng.integers(0, len(matches)))]
        cand_head = _replace_at_path(_get_head(p1, h1), path1, donor)
        cand = _replace_head(p1, h1, cand_head)
        if _is_valid_program(cand, allow_relational=allow_relational):
            return cand
    return copy.deepcopy(p1)


def mutate_subtree(
    prog: Program,
    rng: np.random.Generator,
    allow_relational: bool = True,
    retries: int = 8,
) -> Program:
    for _ in range(retries):
        if rng.random() < 0.15:
            if rng.random() < 0.5:
                cand = Program(prog.gate, prog.score_a, prog.score_b, int(rng.choice(ALLOWED_K)), prog.k_b)
            else:
                cand = Program(prog.gate, prog.score_a, prog.score_b, prog.k_a, int(rng.choice(ALLOWED_K)))
            if _is_valid_program(cand, allow_relational=allow_relational):
                return cand
        h = str(rng.choice(["gate", "score_a", "score_b"]))
        paths = _collect_paths(_get_head(prog, h))
        path, target = paths[int(rng.integers(0, len(paths)))]
        avail_depth = max(1, MAX_DEPTH - len(path))
        sub = _random_tree(target.out_type, min(3, avail_depth), rng, allow_relational=allow_relational)
        cand = _replace_head(prog, h, _replace_at_path(_get_head(prog, h), path, sub))
        if _is_valid_program(cand, allow_relational=allow_relational):
            return cand
    return copy.deepcopy(prog)


def mutate_rewire(prog: Program, rng: np.random.Generator, allow_relational: bool = True) -> Program:
    """Rewire relation type or direction mask inside PropMean/PropMax/TwoHopMax (no-op if pointwise)."""
    if not allow_relational:
        return copy.deepcopy(prog)
    rel_locs: list[tuple[str, tuple[int, ...], ASTNode]] = []
    for h in ("gate", "score_a", "score_b"):
        for path, node in _collect_paths(_get_head(prog, h)):
            if node.op in ("PropMean", "PropMax", "TwoHopMax"):
                rel_locs.append((h, path, node))
    if not rel_locs:
        return copy.deepcopy(prog)
    h, path, node = rel_locs[int(rng.integers(0, len(rel_locs)))]
    etype, direction = node.value
    if rng.random() < 0.5:
        etype = str(rng.choice(EDGE_TYPES))
    else:
        direction = str(rng.choice(DIR_CHOICES))
    new_node = ASTNode(node.op, node.out_type, node.children, (etype, direction))
    cand = _replace_head(prog, h, _replace_at_path(_get_head(prog, h), path, new_node))
    return cand if _is_valid_program(cand, allow_relational=allow_relational) else copy.deepcopy(prog)


def mutate_const(prog: Program, rng: np.random.Generator, sigma: float = 0.25) -> Program:
    """Gaussian perturbation of ephemeral floats, clipped back into [-2.0, 2.0]."""
    c_locs: list[tuple[str, tuple[int, ...], ASTNode]] = []
    for h in ("gate", "score_a", "score_b"):
        for path, node in _collect_paths(_get_head(prog, h)):
            if node.op in ("Const", "SThreshold", "Scale", "GateIfGt"):
                c_locs.append((h, path, node))
    if not c_locs:
        return copy.deepcopy(prog)
    h, path, node = c_locs[int(rng.integers(0, len(c_locs)))]
    new_val = float(np.clip(float(node.value) + rng.normal(0.0, sigma), CONST_LO, CONST_HI))
    new_node = ASTNode(node.op, node.out_type, node.children, new_val)
    cand = _replace_head(prog, h, _replace_at_path(_get_head(prog, h), path, new_node))
    return cand if _is_valid_program(cand) else copy.deepcopy(prog)


def hoist_shrink(prog: Program, rng: np.random.Generator) -> Program:
    """Promote a type-compatible child subtree to shrink AST size."""
    cands: list[tuple[str, tuple[int, ...], ASTNode]] = []
    for h in ("gate", "score_a", "score_b"):
        for path, node in _collect_paths(_get_head(prog, h)):
            for c in node.children:
                if c.out_type == node.out_type:
                    cands.append((h, path, c))
    if not cands:
        return copy.deepcopy(prog)
    h, path, child = cands[int(rng.integers(0, len(cands)))]
    cand = _replace_head(prog, h, _replace_at_path(_get_head(prog, h), path, child))
    return cand if _is_valid_program(cand) else copy.deepcopy(prog)


def semantic_fingerprint(prog: Program, graphs: Sequence[TokenGraph]) -> list[tuple[frozenset[int], frozenset[int]] | None]:
    fp: list[tuple[frozenset[int], frozenset[int]] | None] = []
    for g in graphs:
        fired, set_a, set_b = evaluate_program(prog, g)
        if not fired:
            fp.append(None)
        else:
            fp.append((frozenset(set_a), frozenset(set_b)))
    return fp


def _jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    union = a | b
    if not union:
        return 1.0
    return float(len(a & b)) / float(len(union))


def semantic_similarity(
    fp1: Sequence[tuple[frozenset[int], frozenset[int]] | None],
    fp2: Sequence[tuple[frozenset[int], frozenset[int]] | None],
) -> float:
    if len(fp1) != len(fp2):
        raise ValueError("Fingerprints must have identical length")
    if not fp1:
        return 1.0
    total = 0.0
    for x, y in zip(fp1, fp2):
        if x is None and y is None:
            total += 1.0
        elif x is None or y is None:
            total += 0.0
        else:
            total += 0.5 * (_jaccard(x[0], y[0]) + _jaccard(x[1], y[1]))
    return total / float(len(fp1))
