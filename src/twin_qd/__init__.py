"""Twin-QD: Coevolutionary Decision-Incompatibility Illumination for JEPA World Models."""

from twin_qd.accounting import ComputeLedger
from twin_qd.splits import SET_A_RANGE, SET_B_RANGE, SET_C_RANGE, guard_set_c, sample_split_seeds
from twin_qd.witness import (
    WitnessCandidate,
    canonicalize_orientation,
    check_hard_predicates,
    compute_minimax_regret_from_matrix,
    compute_search_score,
    wilson_ci_95,
)

__all__ = [
    "ComputeLedger",
    "SET_A_RANGE",
    "SET_B_RANGE",
    "SET_C_RANGE",
    "WitnessCandidate",
    "canonicalize_orientation",
    "check_hard_predicates",
    "compute_minimax_regret_from_matrix",
    "compute_search_score",
    "guard_set_c",
    "sample_split_seeds",
    "wilson_ci_95",
]
