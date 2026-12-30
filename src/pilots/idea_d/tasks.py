"""Verifiable reasoning tasks for Idea D: 4x4 Sudoku, safe-AST Countdown, GSM8K."""

from __future__ import annotations

import ast
import json
import operator
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TaskInstance:
    task_id: str
    task_type: str  # "sudoku", "countdown", "gsm8k"
    prompt: str
    answer_meta: dict[str, Any]


# ---------------------------------------------------------------------------
# 4x4 Sudoku
# ---------------------------------------------------------------------------

_BASE_SUDOKU_4 = np.array([
    [1, 2, 3, 4],
    [3, 4, 1, 2],
    [2, 1, 4, 3],
    [4, 3, 2, 1],
], dtype=int)


def _permute_sudoku_4(rng: np.random.Generator) -> np.ndarray:
    grid = _BASE_SUDOKU_4.copy()
    # Relabel symbols 1..4
    sym = rng.permutation([1, 2, 3, 4])
    grid = sym[grid - 1]
    # Permute bands and rows within bands
    row_order = []
    for band in rng.permutation([0, 1]):
        row_order.extend([band * 2 + int(r) for r in rng.permutation([0, 1])])
    col_order = []
    for stack in rng.permutation([0, 1]):
        col_order.extend([stack * 2 + int(c) for c in rng.permutation([0, 1])])
    grid = grid[row_order][:, col_order]
    if rng.random() < 0.5:
        grid = grid.T
    return grid


def format_sudoku_grid(grid: np.ndarray) -> str:
    return "\n".join(" ".join(str(int(v)) for v in row) for row in grid)


def generate_sudoku_4x4(n: int = 100, n_blanks: int = 6, seed: int = 0, task_type: str = "sudoku") -> list[TaskInstance]:
    rng = np.random.default_rng(seed)
    tasks: list[TaskInstance] = []
    for i in range(n):
        sol = _permute_sudoku_4(rng)
        puzzle = sol.copy()
        blanks = rng.choice(16, size=min(10, max(2, n_blanks)), replace=False)
        for idx in blanks:
            puzzle[idx // 4, idx % 4] = 0
        puz_str = format_sudoku_grid(puzzle)
        prompt = (
            "Solve this 4x4 Sudoku. Each row, each column, and each 2x2 box must contain digits 1, 2, 3, 4.\n"
            "Output ONLY 4 lines of 4 space-separated digits (replacing 0s).\n"
            f"Puzzle:\n{puz_str}\nSolution:\n"
        )
        tasks.append(
            TaskInstance(
                task_id=f"{task_type}_{i:04d}",
                task_type=task_type,
                prompt=prompt,
                answer_meta={"puzzle": puzzle.tolist(), "solution": sol.tolist()},
            )
        )
    return tasks


def _is_valid_sudoku_4x4_cand(puz: np.ndarray, cand: list[int]) -> bool:
    arr = np.array(cand, dtype=int).reshape(4, 4)
    clue_mask = puz > 0
    if not np.all(arr[clue_mask] == puz[clue_mask]):
        return False
    target = {1, 2, 3, 4}
    for r in range(4):
        if set(arr[r].tolist()) != target:
            return False
    for c in range(4):
        if set(arr[:, c].tolist()) != target:
            return False
    for br in (0, 2):
        for bc in (0, 2):
            if set(arr[br : br + 2, bc : bc + 2].ravel().tolist()) != target:
                return False
    return True


def verify_sudoku_4x4(puzzle: list[list[int]], text: str) -> tuple[bool, list[int] | None]:
    """Verify 4x4 Sudoku solution text against puzzle clues and constraints."""
    puz = np.array(puzzle, dtype=int)
    # Prefer contiguous 4-line blocks of 4 standalone digits (robust to preambles like "4x4 Sudoku:").
    grid_rows: list[list[int]] = []
    for line in text.splitlines():
        row_d = [int(ch) for ch in re.findall(r"\b[1-4]\b", line)]
        if len(row_d) == 4:
            grid_rows.append(row_d)
        elif ":" in line:
            after = [int(ch) for ch in re.findall(r"\b[1-4]\b", line.split(":", 1)[-1])]
            if len(after) == 4:
                grid_rows.append(after)
    if len(grid_rows) >= 4:
        first_cand = [d for row in grid_rows[:4] for d in row]
        for start in range(len(grid_rows) - 3):
            cand = [d for row in grid_rows[start : start + 4] for d in row]
            if _is_valid_sudoku_4x4_cand(puz, cand):
                return True, cand
        return False, first_cand

    digits = [int(ch) for ch in re.findall(r"[1-4]", text)]
    if len(digits) < 16:
        return False, None
    cand = digits[-16:] if len(digits) > 16 else digits[:16]
    return _is_valid_sudoku_4x4_cand(puz, cand), cand


# ---------------------------------------------------------------------------
# Countdown (safe AST verifier — ZERO eval())
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _safe_eval_ast(node: ast.AST, used_numbers: list[int]) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body, used_numbers)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if not np.isfinite(val) or abs(val - round(val)) > 1e-9:
            raise ValueError("Only integer literals allowed")
        used_numbers.append(int(round(val)))
        return val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        # Allow unary sign ONLY on non-literals or reject negative literal ambiguity safely.
        v = _safe_eval_ast(node.operand, used_numbers)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left, used_numbers)
        right = _safe_eval_ast(node.right, used_numbers)
        if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
            raise ZeroDivisionError("division by zero")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def extract_expression(text: str) -> str:
    """Extract the arithmetic expression portion from model output."""
    line = text.strip().split("\n")[0]
    if "=" in line:
        # Take left-hand side of equality if RHS looks numeric, else search candidate expr.
        lhs, rhs = line.split("=", 1)
        if re.search(r"[+\-*/]", lhs):
            line = lhs
        else:
            line = rhs
    m = re.search(r"[\d\s()+\-*/]+", line)
    return m.group(0).strip() if m else line.strip()


def _candidate_countdown_exprs(text: str) -> list[str]:
    cands: list[str] = []
    seen: set[str] = set()

    def _add(expr: str) -> None:
        e = expr.strip()
        if e and e not in seen:
            seen.add(e)
            cands.append(e)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pieces = [line]
        if ":" in line:
            after = line.split(":", 1)[1].strip()
            if after:
                pieces.append(after)
        for piece in pieces:
            _add(extract_expression(piece))
            if "=" in piece:
                lhs, rhs = piece.split("=", 1)
                _add(lhs)
                _add(rhs)
                _add(extract_expression(lhs))
                _add(extract_expression(rhs))
    _add(extract_expression(text))
    return cands


def extract_math_answer(text: str) -> str | None:
    """Extract content of the last balanced \\boxed{...} expression (returns None if missing/unclosed)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 0
    for j in range(start, len(text)):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                ans = text[start:j].strip()
                return ans if ans else None
            depth -= 1
    return None


def normalize_math_answer(ans: str | None) -> str:
    """Normalize LaTeX math answer strings for canonical voting and equivalence checks."""
    if not ans:
        return "__INVALID__"
    s = str(ans).strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".") if s else "__INVALID__"


def _math_to_float(s: str) -> float | None:
    import fractions

    t = s.strip()
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", t)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = int(m.group(3))
        return None if den == 0 else sign * float(m.group(2)) / float(den)
    try:
        return float(fractions.Fraction(t))
    except Exception:
        pass
    try:
        val = float(t.replace(",", ""))
        return val if np.isfinite(val) else None
    except Exception:
        return None


def verify_math(gold: str, text: str) -> bool:
    """Verify MATH/MATH-500 response via balanced \\boxed{...} extraction + exact/numeric equivalence."""
    pred_raw = extract_math_answer(text)
    if pred_raw is None:
        return False
    p_norm = normalize_math_answer(pred_raw)
    g_norm = normalize_math_answer(gold)
    if p_norm == "__INVALID__" or g_norm == "__INVALID__":
        return False
    if p_norm == g_norm:
        return True
    pv = _math_to_float(p_norm)
    gv = _math_to_float(g_norm)
    if pv is not None and gv is not None:
        return abs(pv - gv) <= 1e-4 * max(1.0, abs(gv))
    return False


def verify_countdown(numbers: list[int], target: int, text: str) -> bool:
    """Strictly verify the primary Countdown expression using Python's ast module (zero eval, aligned with voting!)."""
    expected = Counter(int(n) for n in numbers)
    for expr in _candidate_countdown_exprs(text):
        if not expr or len(expr) > 120:
            continue
        try:
            tree = ast.parse(expr, mode="eval")
            used: list[int] = []
            val = _safe_eval_ast(tree, used)
        except Exception:
            continue
        return Counter(used) == expected and abs(val - float(target)) < 1e-6
    return False


def generate_countdown(n: int = 100, seed: int = 0) -> list[TaskInstance]:
    rng = np.random.default_rng(seed)
    ops = [("+", operator.add), ("-", operator.sub), ("*", operator.mul)]
    tasks: list[TaskInstance] = []
    attempts = 0
    while len(tasks) < n and attempts < n * 40:
        attempts += 1
        nums = [int(x) for x in rng.integers(1, 13, size=4)]
        perm = rng.permutation(nums).tolist()
        op_choices = [ops[int(rng.integers(0, len(ops)))] for _ in range(3)]
        try:
            v1 = op_choices[0][1](perm[0], perm[1])
            v2 = op_choices[1][1](v1, perm[2])
            target = op_choices[2][1](v2, perm[3])
        except Exception:
            continue
        if not (10 <= target <= 99):
            continue
        expr = f"(({perm[0]} {op_choices[0][0]} {perm[1]}) {op_choices[1][0]} {perm[2]}) {op_choices[2][0]} {perm[3]}"
        assert verify_countdown(nums, int(target), expr)
        prompt = (
            f"Use each of the numbers {nums} exactly once with +, -, *, / and parentheses to make {int(target)}.\n"
            "Output ONLY the arithmetic expression (e.g., (2 + 3) * 4).\nExpression: "
        )
        tasks.append(
            TaskInstance(
                task_id=f"countdown_{len(tasks):04d}",
                task_type="countdown",
                prompt=prompt,
                answer_meta={"numbers": nums, "target": int(target), "example_solution": expr},
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# GSM8K (local HF cache friendly)
# ---------------------------------------------------------------------------

def extract_gsm8k_number(text: str) -> str | None:
    if "####" in text:
        tail = text.split("####")[-1]
        m = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", tail)
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def verify_gsm8k(gold: str, text: str) -> bool:
    pred = extract_gsm8k_number(text)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold.replace(",", ""))) < 1e-4
    except Exception:
        return pred.strip() == gold.strip()


def _load_frozen_gsm8k_split(split_tag: str, n: int, seed: int) -> list[TaskInstance] | None:
    """Load frozen GSM8K dev/confirmatory prompts bundled on disk (avoids datasets dep)."""
    if int(seed) != 0:
        return None
    p = Path(__file__).parent / "data" / "gsm8k_splits.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data.get(split_tag)
    if not rows or int(n) > len(rows):
        return None
    return [
        TaskInstance(
            task_id=str(r["task_id"]),
            task_type=str(r["task_type"]),
            prompt=str(r["prompt"]),
            answer_meta=dict(r["answer_meta"]),
        )
        for r in rows[: int(n)]
    ]


def load_gsm8k_subset(n: int = 50, seed: int = 0) -> list[TaskInstance]:
    frozen = _load_frozen_gsm8k_split("dev", n=n, seed=seed)
    if frozen is not None:
        return frozen

    from datasets import load_dataset

    try:
        ds = load_dataset("openai/gsm8k", "main", split="test", download_mode="reuse_dataset_if_exists")
    except Exception:
        ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    chosen.sort()
    tasks: list[TaskInstance] = []
    for idx in chosen:
        row = ds[int(idx)]
        gold = extract_gsm8k_number(row["answer"]) or ""
        prompt = (
            f"Question: {row['question'].strip()}\n"
            "Solve step by step concisely and end with '#### <final_number>'.\nAnswer:\n"
        )
        tasks.append(
            TaskInstance(
                task_id=f"gsm8k_{int(idx):04d}",
                task_type="gsm8k",
                prompt=prompt,
                answer_meta={"gold": gold},
            )
        )
    return tasks


def generate_countdown_3(n: int = 100, seed: int = 0) -> list[TaskInstance]:
    """Generate 3-number Countdown tasks (sweet-spot difficulty for 7B-8B dLLMs)."""
    rng = np.random.default_rng(seed)
    ops = [("+", operator.add), ("-", operator.sub), ("*", operator.mul)]
    tasks: list[TaskInstance] = []
    attempts = 0
    while len(tasks) < n and attempts < n * 40:
        attempts += 1
        nums = [int(x) for x in rng.integers(1, 13, size=3)]
        perm = rng.permutation(nums).tolist()
        op_choices = [ops[int(rng.integers(0, len(ops)))] for _ in range(2)]
        try:
            v1 = op_choices[0][1](perm[0], perm[1])
            target = op_choices[1][1](v1, perm[2])
        except Exception:
            continue
        if not (10 <= target <= 60):
            continue
        expr = f"({perm[0]} {op_choices[0][0]} {perm[1]}) {op_choices[1][0]} {perm[2]}"
        assert verify_countdown(nums, int(target), expr)
        prompt = (
            f"Use each of the numbers {nums} exactly once with +, -, *, / and parentheses to make {int(target)}.\n"
            "Output ONLY the arithmetic expression (e.g., (2 + 3) * 4).\nExpression: "
        )
        tasks.append(
            TaskInstance(
                task_id=f"countdown3_{len(tasks):04d}",
                task_type="countdown3",
                prompt=prompt,
                answer_meta={"numbers": nums, "target": int(target), "example_solution": expr},
            )
        )
    return tasks


def extract_canonical_answer(task: TaskInstance, text: str) -> str:
    """Strictly verifier-free canonical answer extraction for true majority voting."""
    if task.task_type in ("sudoku", "sudoku_hard"):
        grid_rows: list[list[int]] = []
        for line in text.splitlines():
            row_d = [int(ch) for ch in re.findall(r"\b[1-4]\b", line)]
            if len(row_d) == 4:
                grid_rows.append(row_d)
            elif ":" in line:
                after = [int(ch) for ch in re.findall(r"\b[1-4]\b", line.split(":", 1)[-1])]
                if len(after) == 4:
                    grid_rows.append(after)
        if len(grid_rows) >= 4:
            cand = [d for row in grid_rows[:4] for d in row]
            return "".join(str(d) for d in cand)
        digits = [int(ch) for ch in re.findall(r"[1-4]", text)]
        if len(digits) < 16:
            return "__INVALID__"
        cand = digits[-16:] if len(digits) > 16 else digits[:16]
        return "".join(str(d) for d in cand)

    if task.task_type in ("countdown", "countdown3"):
        for expr in _candidate_countdown_exprs(text):
            if not expr or len(expr) > 120:
                continue
            try:
                tree = ast.parse(expr, mode="eval")
                used: list[int] = []
                _safe_eval_ast(tree, used)
                return re.sub(r"\s+", "", expr)
            except Exception:
                continue
        return "__INVALID__"

    if task.task_type == "gsm8k":
        pred = extract_gsm8k_number(text)
        if pred is None:
            return "__INVALID__"
        try:
            val = float(pred.replace(",", ""))
            if not np.isfinite(val):
                return "__INVALID__"
            if abs(val - round(val)) < 1e-6:
                return str(int(round(val)))
            return f"{val:g}"
        except Exception:
            return pred.strip() or "__INVALID__"

    if task.task_type == "math":
        return normalize_math_answer(extract_math_answer(text))

    raise ValueError(f"Unknown task_type: {task.task_type!r}")


def load_domain_tasks(
    domain: str,
    n_tasks: int = 50,
    split_tag: str = "dev",
    seed: int = 0,
) -> list[TaskInstance]:
    """Load dev (seed=0) or strictly disjoint confirmatory (seed=1000) task sets."""
    d = domain.strip().lower()
    st = split_tag.strip().lower()
    if st == "dev":
        if d == "sudoku_hard":
            return generate_sudoku_4x4(n=n_tasks, n_blanks=9, seed=seed, task_type="sudoku_hard")
        if d == "countdown3":
            return generate_countdown_3(n=n_tasks, seed=seed)
        if d == "gsm8k":
            return load_gsm8k_subset(n=n_tasks, seed=seed)
        raise ValueError(f"Unsupported domain: {domain!r}")

    if st == "confirmatory":
        conf_seed = 1000 + int(seed)
        if d == "sudoku_hard":
            dev = generate_sudoku_4x4(n=50, n_blanks=9, seed=seed, task_type="sudoku_hard")
            dev_prompts = {t.prompt for t in dev}
            pool = generate_sudoku_4x4(n=n_tasks + 80, n_blanks=9, seed=conf_seed, task_type="sudoku_hard")
            out: list[TaskInstance] = []
            for t in pool:
                if t.prompt in dev_prompts:
                    continue
                out.append(TaskInstance(f"sudoku_hard_conf_{len(out):04d}", t.task_type, t.prompt, t.answer_meta))
                if len(out) >= n_tasks:
                    break
            assert len(out) == n_tasks, f"Only found {len(out)}/{n_tasks} disjoint sudoku_hard confirmatory tasks"
            return out
        if d == "countdown3":
            dev = generate_countdown_3(n=50, seed=seed)
            dev_prompts = {t.prompt for t in dev}
            pool = generate_countdown_3(n=n_tasks + 80, seed=conf_seed)
            out = []
            for t in pool:
                if t.prompt in dev_prompts:
                    continue
                out.append(TaskInstance(f"countdown3_conf_{len(out):04d}", t.task_type, t.prompt, t.answer_meta))
                if len(out) >= n_tasks:
                    break
            assert len(out) == n_tasks, f"Only found {len(out)}/{n_tasks} disjoint countdown3 confirmatory tasks"
            return out
        if d == "gsm8k":
            frozen = _load_frozen_gsm8k_split("confirmatory", n=n_tasks, seed=seed)
            if frozen is not None:
                return frozen

            from datasets import load_dataset

            try:
                ds = load_dataset("openai/gsm8k", "main", split="test", download_mode="reuse_dataset_if_exists")
            except Exception:
                ds = load_dataset("openai/gsm8k", "main", split="test")
            dev_rng = np.random.default_rng(seed)
            dev_idx = set(int(x) for x in dev_rng.choice(len(ds), size=min(50, len(ds)), replace=False))
            remaining = [i for i in range(len(ds)) if i not in dev_idx]
            rng = np.random.default_rng(conf_seed)
            chosen = rng.choice(remaining, size=min(n_tasks, len(remaining)), replace=False)
            chosen.sort()
            out = []
            for idx in chosen:
                row = ds[int(idx)]
                gold = extract_gsm8k_number(row["answer"]) or ""
                prompt = (
                    f"Question: {row['question'].strip()}\n"
                    "Solve step by step concisely and end with '#### <final_number>'.\nAnswer:\n"
                )
                out.append(TaskInstance(f"gsm8k_{int(idx):04d}", "gsm8k", prompt, {"gold": gold}))
            return out
        raise ValueError(f"Unsupported domain: {domain!r}")

    raise ValueError(f"Unsupported split_tag: {split_tag!r}")


def verify_task_output(task: TaskInstance, text: str) -> bool:
    if task.task_type in ("sudoku", "sudoku_hard"):
        ok, _ = verify_sudoku_4x4(task.answer_meta["puzzle"], text)
        return ok
    if task.task_type in ("countdown", "countdown3"):
        return verify_countdown(task.answer_meta["numbers"], task.answer_meta["target"], text)
    if task.task_type == "gsm8k":
        return verify_gsm8k(task.answer_meta["gold"], text)
    if task.task_type == "math":
        return verify_math(task.answer_meta["gold"], text)
    raise ValueError(f"Unknown task_type: {task.task_type!r}")


def generate_countdown_4(
    n: int = 100,
    seed: int = 0,
    excluded_canon: set[tuple[tuple[int, ...], int]] | None = None,
) -> list[TaskInstance]:
    """Generate canonically deduplicated 4-number Countdown tasks."""
    rng = np.random.default_rng(seed)
    ops = [("+", operator.add), ("-", operator.sub), ("*", operator.mul)]
    seen = set(excluded_canon) if excluded_canon is not None else set()
    tasks: list[TaskInstance] = []
    attempts = 0
    while len(tasks) < n and attempts < n * 100:
        attempts += 1
        nums = [int(x) for x in rng.integers(1, 13, size=4)]
        perm = rng.permutation(nums).tolist()
        op_choices = [ops[int(rng.integers(0, len(ops)))] for _ in range(3)]
        try:
            v1 = op_choices[0][1](perm[0], perm[1])
            v2 = op_choices[1][1](v1, perm[2])
            target = int(op_choices[2][1](v2, perm[3]))
        except Exception:
            continue
        if not (10 <= target <= 99):
            continue
        key = (tuple(sorted(nums)), target)
        if key in seen:
            continue
        expr = f"(({perm[0]} {op_choices[0][0]} {perm[1]}) {op_choices[1][0]} {perm[2]}) {op_choices[2][0]} {perm[3]}"
        if not verify_countdown(nums, target, expr):
            continue
        seen.add(key)
        prompt = (
            f"Use each of the numbers {nums} exactly once with +, -, *, / and parentheses to make {target}.\n"
            "Output ONLY the arithmetic expression (e.g., (2 + 3) * 4).\nExpression: "
        )
        tasks.append(
            TaskInstance(
                task_id=f"countdown4_{len(tasks):04d}",
                task_type="countdown",
                prompt=prompt,
                answer_meta={"numbers": nums, "target": target, "example_solution": expr, "canon_key": f"{list(key[0])}:{key[1]}"},
            )
        )
    if len(tasks) < n:
        raise RuntimeError(f"Only generated {len(tasks)}/{n} unique Countdown-4 tasks")
    return tasks


def load_alibi_split(
    domain: str,
    split_name: str,
    splits_dir: str | Path | None = None,
    n_limit: int | None = None,
) -> list[TaskInstance]:
    """Load strictly disjoint Alibi-GP split JSON (NEVER silently falls back to test)."""
    d = domain.strip().lower()
    st = split_name.strip().lower()
    if st not in ("train", "dev", "mechanism", "confirmation"):
        raise ValueError(f"Invalid Alibi-GP split_name: {split_name!r}")
    if splits_dir is not None:
        base = Path(splits_dir)
        fpath = base / f"{d}.json"
    else:
        repo_root = Path(__file__).resolve().parents[3]
        cache_path = repo_root / "data_cache" / "alibi_gp_splits" / f"{d}.json"
        bundled_path = repo_root / "src" / "alibi_gp" / "data" / "splits" / f"{d}.json"
        fpath = cache_path if cache_path.exists() else bundled_path
    if not fpath.exists():
        raise ValueError(
            f"Missing frozen disjoint Alibi-GP split file {fpath}. "
            "Refusing to fall back to split='test'. Run `python -m alibi_gp.build_splits` first."
        )
    data = json.loads(fpath.read_text(encoding="utf-8"))
    if st not in data:
        raise ValueError(f"Split {st!r} missing from {fpath}")
    rows = data[st]
    if n_limit is not None:
        rows = rows[: int(n_limit)]
    return [
        TaskInstance(
            task_id=str(r["task_id"]),
            task_type=str(r["task_type"]),
            prompt=str(r["prompt"]),
            answer_meta=dict(r["answer_meta"]),
        )
        for r in rows
    ]
