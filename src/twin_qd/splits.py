"""Strict three-way split governance for Twin-QD (Set A / Set B / locked Set C)."""

from __future__ import annotations

import numpy as np

SET_A_RANGE: tuple[int, int] = (10000, 19999)  # Discovery Train & R_twin training
SET_B_RANGE: tuple[int, int] = (20000, 29999)  # Pilot / Dev / Calibration (NO Set C!)
SET_C_RANGE: tuple[int, int] = (30000, 39999)  # Locked final test (NEVER touched in pilot!)


def guard_set_c(split_name: str, allow_set_c: bool = False) -> str:
    """Raise RuntimeError if Set C is ever accessed without explicit unlock."""
    s = split_name.strip().upper()
    if s not in ("A", "B", "C"):
        raise ValueError(f"Unknown Twin-QD split: {split_name!r} (expected 'A', 'B', or 'C')")
    if s == "C" and not allow_set_c:
        raise RuntimeError(
            "LOCKED SET C ACCESS BLOCKED: Set C must never be touched during pilot, "
            "threshold calibration, or hyperparameter tuning."
        )
    return s


def sample_split_seeds(
    split_name: str,
    n: int,
    rng_seed: int = 0,
    allow_set_c: bool = False,
) -> list[int]:
    """Deterministically sample unique integer env seeds strictly inside the split range."""
    s = guard_set_c(split_name, allow_set_c=allow_set_c)
    lo, hi = {"A": SET_A_RANGE, "B": SET_B_RANGE, "C": SET_C_RANGE}[s]
    total = hi - lo + 1
    if int(n) > total:
        raise ValueError(f"Requested {n} seeds from split {s} (capacity {total})")
    rng = np.random.default_rng(int(rng_seed) + ord(s) * 1009)
    chosen = rng.choice(np.arange(lo, hi + 1, dtype=int), size=int(n), replace=False)
    return [int(x) for x in chosen]
