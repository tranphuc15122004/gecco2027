"""Separate compute accounting ledger with stage/worker timers, VRAM, and host RSS tracking (P1-16)."""

from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field
from typing import Any


def _sync_cuda(enabled: bool) -> str | None:
    if not enabled:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:
        return f"cuda_sync_error:{type(exc).__name__}:{exc}"
    return None


def _memory_snapshot() -> tuple[float, float, float]:
    """Return (peak_alloc_mib, peak_reserved_mib, host_rss_mib)."""
    alloc_mib = 0.0
    resv_mib = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            alloc_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            resv_mib = float(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0))
    except Exception:
        pass
    # ru_maxrss is in KiB on Linux.
    rss_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    return alloc_mib, resv_mib, rss_mib


@dataclass
class LndiComputeLedger:
    """Tracks every distinct physical, rendering, encoder, predictor, timing, VRAM, and RSS column."""

    primitive_transitions: int = 0
    physics_only_transitions: int = 0
    render_calls: int = 0
    resets_restores: int = 0
    prefix_replays: int = 0
    vit_encodes: int = 0
    predictor_transitions: int = 0
    predictor_backward_passes: int = 0
    init_wall_clock_sec: float = 0.0
    wall_clock_sec: float = 0.0          # Single-process elapsed / stage wall clock
    worker_wall_clock_sec: float = 0.0   # Summed across merged parallel workers
    peak_vram_mib: float = 0.0           # Alias for peak allocated MiB
    peak_vram_alloc_mib: float = 0.0
    peak_vram_reserved_mib: float = 0.0
    host_rss_mib: float = 0.0
    warnings: list[str] = field(default_factory=list)
    _t0: float | None = field(default=None, repr=False)
    _sync_active: bool = field(default=True, repr=False)

    def start_timer(self, sync_cuda: bool = True) -> None:
        self._sync_active = bool(sync_cuda)
        err = _sync_cuda(self._sync_active)
        if err:
            self.warnings.append(err)
        self._t0 = time.perf_counter()

    def stop_timer(self, sync_cuda: bool | None = None) -> None:
        if self._t0 is not None:
            use_sync = self._sync_active if sync_cuda is None else bool(sync_cuda)
            err = _sync_cuda(use_sync)
            if err:
                self.warnings.append(err)
            dt = time.perf_counter() - self._t0
            self.wall_clock_sec += dt
            self.worker_wall_clock_sec += dt
            self._t0 = None
        self.record_memory()

    def record_init_time(self, dt_sec: float) -> None:
        self.init_wall_clock_sec += float(max(0.0, dt_sec))

    def record_memory(self) -> None:
        alloc_mib, resv_mib, rss_mib = _memory_snapshot()
        self.peak_vram_alloc_mib = max(self.peak_vram_alloc_mib, alloc_mib)
        self.peak_vram_mib = self.peak_vram_alloc_mib
        self.peak_vram_reserved_mib = max(self.peak_vram_reserved_mib, resv_mib)
        self.host_rss_mib = max(self.host_rss_mib, rss_mib)

    def record_vram(self) -> None:
        self.record_memory()

    def add(
        self,
        primitive_transitions: int = 0,
        physics_only_transitions: int = 0,
        render_calls: int = 0,
        resets_restores: int = 0,
        prefix_replays: int = 0,
        vit_encodes: int = 0,
        predictor_transitions: int = 0,
        predictor_backward_passes: int = 0,
    ) -> None:
        self.primitive_transitions += int(primitive_transitions)
        self.physics_only_transitions += int(physics_only_transitions)
        self.render_calls += int(render_calls)
        self.resets_restores += int(resets_restores)
        self.prefix_replays += int(prefix_replays)
        self.vit_encodes += int(vit_encodes)
        self.predictor_transitions += int(predictor_transitions)
        self.predictor_backward_passes += int(predictor_backward_passes)

    def merge(self, other: "LndiComputeLedger", parallel: bool = True) -> None:
        self.primitive_transitions += other.primitive_transitions
        self.physics_only_transitions += other.physics_only_transitions
        self.render_calls += other.render_calls
        self.resets_restores += other.resets_restores
        self.prefix_replays += other.prefix_replays
        self.vit_encodes += other.vit_encodes
        self.predictor_transitions += other.predictor_transitions
        self.predictor_backward_passes += other.predictor_backward_passes
        self.init_wall_clock_sec += other.init_wall_clock_sec
        self.worker_wall_clock_sec += other.worker_wall_clock_sec
        if parallel:
            self.wall_clock_sec = max(self.wall_clock_sec, other.wall_clock_sec)
        else:
            self.wall_clock_sec += other.wall_clock_sec
        self.peak_vram_alloc_mib = max(self.peak_vram_alloc_mib, other.peak_vram_alloc_mib)
        self.peak_vram_mib = self.peak_vram_alloc_mib
        self.peak_vram_reserved_mib = max(self.peak_vram_reserved_mib, other.peak_vram_reserved_mib)
        self.host_rss_mib = max(self.host_rss_mib, other.host_rss_mib)
        if other.warnings:
            self.warnings.extend(other.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_transitions": int(self.primitive_transitions),
            "physics_only_transitions": int(self.physics_only_transitions),
            "render_calls": int(self.render_calls),
            "resets_restores": int(self.resets_restores),
            "prefix_replays": int(self.prefix_replays),
            "vit_encodes": int(self.vit_encodes),
            "predictor_transitions": int(self.predictor_transitions),
            "predictor_backward_passes": int(self.predictor_backward_passes),
            "init_wall_clock_sec": round(float(self.init_wall_clock_sec), 4),
            "wall_clock_sec": round(float(self.wall_clock_sec), 4),
            "worker_wall_clock_sec": round(float(self.worker_wall_clock_sec), 4),
            "peak_vram_mib": round(float(self.peak_vram_mib), 2),
            "peak_vram_alloc_mib": round(float(self.peak_vram_alloc_mib), 2),
            "peak_vram_reserved_mib": round(float(self.peak_vram_reserved_mib), 2),
            "host_rss_mib": round(float(self.host_rss_mib), 2),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LndiComputeLedger":
        alloc = float(d.get("peak_vram_alloc_mib", d.get("peak_vram_mib", 0.0)))
        return cls(
            primitive_transitions=int(d.get("primitive_transitions", 0)),
            physics_only_transitions=int(d.get("physics_only_transitions", 0)),
            render_calls=int(d.get("render_calls", 0)),
            resets_restores=int(d.get("resets_restores", 0)),
            prefix_replays=int(d.get("prefix_replays", 0)),
            vit_encodes=int(d.get("vit_encodes", 0)),
            predictor_transitions=int(d.get("predictor_transitions", 0)),
            predictor_backward_passes=int(d.get("predictor_backward_passes", 0)),
            init_wall_clock_sec=float(d.get("init_wall_clock_sec", 0.0)),
            wall_clock_sec=float(d.get("wall_clock_sec", 0.0)),
            worker_wall_clock_sec=float(d.get("worker_wall_clock_sec", d.get("wall_clock_sec", 0.0))),
            peak_vram_mib=alloc,
            peak_vram_alloc_mib=alloc,
            peak_vram_reserved_mib=float(d.get("peak_vram_reserved_mib", 0.0)),
            host_rss_mib=float(d.get("host_rss_mib", 0.0)),
            warnings=list(d.get("warnings", [])),
        )
