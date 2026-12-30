"""Separate 5-column compute accounting ledger for Twin-QD with CUDA synchronization."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def _sync_cuda_if_available(enabled: bool) -> None:
    if not enabled:
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


@dataclass
class ComputeLedger:
    """Tracks all 5 mandatory compute columns separately (never conflated)."""

    primitive_transitions: int = 0
    resets_restores: int = 0
    cache_adjusted_vit_encodes: int = 0
    vit_cache_hits: int = 0
    predictor_transitions: int = 0
    predictor_backward_passes: int = 0
    wall_clock_sec: float = 0.0
    atomic_interactions: int = 0
    _t0: float | None = field(default=None, repr=False)
    _sync_active: bool = field(default=True, repr=False)

    def start_timer(self, sync_cuda: bool = True) -> None:
        self._sync_active = bool(sync_cuda)
        _sync_cuda_if_available(self._sync_active)
        self._t0 = time.perf_counter()

    def stop_timer(self, sync_cuda: bool | None = None) -> None:
        if self._t0 is not None:
            use_sync = self._sync_active if sync_cuda is None else bool(sync_cuda)
            _sync_cuda_if_available(use_sync)
            self.wall_clock_sec += time.perf_counter() - self._t0
            self._t0 = None

    def add(
        self,
        primitive_transitions: int = 0,
        resets_restores: int = 0,
        vit_encodes: int = 0,
        vit_cache_hits: int = 0,
        predictor_transitions: int = 0,
        predictor_backward_passes: int = 0,
        atomic_interactions: int = 0,
    ) -> None:
        self.primitive_transitions += int(primitive_transitions)
        self.resets_restores += int(resets_restores)
        self.cache_adjusted_vit_encodes += int(vit_encodes)
        self.vit_cache_hits += int(vit_cache_hits)
        self.predictor_transitions += int(predictor_transitions)
        self.predictor_backward_passes += int(predictor_backward_passes)
        self.atomic_interactions += int(atomic_interactions)

    def merge(self, other: "ComputeLedger") -> None:
        self.primitive_transitions += other.primitive_transitions
        self.resets_restores += other.resets_restores
        self.cache_adjusted_vit_encodes += other.cache_adjusted_vit_encodes
        self.vit_cache_hits += other.vit_cache_hits
        self.predictor_transitions += other.predictor_transitions
        self.predictor_backward_passes += other.predictor_backward_passes
        self.wall_clock_sec += other.wall_clock_sec
        self.atomic_interactions += other.atomic_interactions

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_transitions": int(self.primitive_transitions),
            "resets_restores": int(self.resets_restores),
            "cache_adjusted_vit_encodes": int(self.cache_adjusted_vit_encodes),
            "vit_cache_hits": int(self.vit_cache_hits),
            "predictor_transitions": int(self.predictor_transitions),
            "predictor_backward_passes": int(self.predictor_backward_passes),
            "atomic_interactions": int(self.atomic_interactions),
            "wall_clock_sec": round(float(self.wall_clock_sec), 4),
        }
