"""Preallocated strictly disjoint Set B seed blocks and locked Set C guard (Plan v2 / P1.6)."""

from __future__ import annotations

import zlib

import numpy as np

SET_A_RANGE: tuple[int, int] = (10000, 19999)
SET_B_RANGE: tuple[int, int] = (20000, 29999)
SET_C_RANGE: tuple[int, int] = (30000, 39999)  # LOCKED — never accessed in Prob phase.

# Preallocated strictly disjoint blocks inside Set B (20000..29999).
SET_B_BLOCKS: dict[str, tuple[int, int]] = {
    "B_cal": (20000, 20999),     # Step 1 calibration (20 goals)
    "B_prev": (21000, 22999),    # Step 1 prevalence (60 goals + sensitivity/same_start/ood)
    "B_int": (23000, 25999),     # Step 2 prospective 4-way fork intervention
    "B_enrich": (26000, 29999),  # Step 3 mechanism enrichment (>=200 rev + >=200 ctrl)
}


def guard_set_c(split_name: str, allow_set_c: bool = False) -> str:
    """Raise RuntimeError if Set C is ever accessed without explicit unlock."""
    s = split_name.strip()
    su = s.upper()
    if su == "C" and not allow_set_c:
        raise RuntimeError(
            "LOCKED SET C ACCESS BLOCKED: Set C (30000..39999) must never be touched "
            "during the LNDI Prob phase (Steps 0-3)."
        )
    if su not in ("A", "B", "C") and s not in SET_B_BLOCKS:
        raise ValueError(
            f"Unknown split/block {split_name!r}; expected 'A', 'B', 'C', or one of {sorted(SET_B_BLOCKS)}."
        )
    return s


def assert_blocks_disjoint() -> bool:
    """Verify all Set B blocks are strictly pairwise disjoint, inside Set B, and disjoint from Set C."""
    items = list(SET_B_BLOCKS.items())
    b_lo, b_hi = SET_B_RANGE
    c_lo, c_hi = SET_C_RANGE
    for name, (lo, hi) in items:
        if lo > hi:
            raise AssertionError(f"Invalid block range for {name}: {(lo, hi)}")
        if lo < b_lo or hi > b_hi:
            raise AssertionError(f"Block {name}={(lo, hi)} escapes Set B={SET_B_RANGE}")
        if not (hi < c_lo or lo > c_hi):
            raise AssertionError(f"Block {name}={(lo, hi)} overlaps locked Set C={SET_C_RANGE}")
    for i in range(len(items)):
        n1, (lo1, hi1) = items[i]
        for j in range(i + 1, len(items)):
            n2, (lo2, hi2) = items[j]
            if not (hi1 < lo2 or hi2 < lo1):
                raise AssertionError(f"Blocks {n1}={(lo1, hi1)} and {n2}={(lo2, hi2)} overlap")
    return True


def allocate_goal_seeds(
    block_name: str,
    n_goals: int,
    env_name: str,
    offset: int = 0,
    allow_set_c: bool = False,
) -> list[int]:
    """Deterministically allocate unique integer goal seeds strictly inside `block_name`."""
    guard_set_c(block_name, allow_set_c=allow_set_c)
    if block_name not in SET_B_BLOCKS:
        raise ValueError(f"Expected a Set B block in {sorted(SET_B_BLOCKS)}, got {block_name!r}")
    lo, hi = SET_B_BLOCKS[block_name]
    if lo <= SET_C_RANGE[1] and hi >= SET_C_RANGE[0]:
        raise RuntimeError("LOCKED SET C ACCESS BLOCKED")
    cap = hi - lo + 1
    if int(offset) < 0 or int(n_goals) < 0 or int(offset) + int(n_goals) > cap:
        raise ValueError(
            f"Requested slice [{offset}, {offset + n_goals}) exceeds {block_name} capacity {cap} ({lo}..{hi})."
        )
    env_tag = zlib.crc32(env_name.strip().lower().encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(np.uint64(env_tag) + np.uint64(lo * 131 + 17))
    perm = rng.permutation(np.arange(lo, hi + 1, dtype=np.int64))
    chosen = perm[int(offset) : int(offset) + int(n_goals)]
    return [int(x) for x in chosen.tolist()]
