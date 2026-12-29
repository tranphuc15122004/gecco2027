"""Shared utilities for reproducible GECCO 2027 Go/No-Go pilots."""

from .cache import EvalCache, StrictRevealCache, make_cache_key
from .repro import (
    collect_env_info,
    get_git_sha,
    resolve_dtype,
    resolve_hf_model_path,
    set_all_seeds,
    write_summary_json,
)
from .stats import (
    holm_bonferroni,
    hypervolume_2d,
    hypervolume_3d,
    mann_whitney_test,
    nondominated_indices,
    normalized_hypervolume,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
    wilson_ci,
)
from .timing import CUDATimer

__all__ = [
    "CUDATimer",
    "EvalCache",
    "StrictRevealCache",
    "collect_env_info",
    "get_git_sha",
    "holm_bonferroni",
    "hypervolume_2d",
    "hypervolume_3d",
    "make_cache_key",
    "mann_whitney_test",
    "nondominated_indices",
    "normalized_hypervolume",
    "paired_bootstrap_ci",
    "resolve_dtype",
    "resolve_hf_model_path",
    "set_all_seeds",
    "wilcoxon_signed_rank",
    "wilson_ci",
    "write_summary_json",
]
