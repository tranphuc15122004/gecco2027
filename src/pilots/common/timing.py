"""CUDA-synchronized wall-clock timer."""

from __future__ import annotations

import time

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class CUDATimer:
    """Context manager measuring synchronized elapsed milliseconds."""

    def __init__(self, use_cuda: bool | None = None) -> None:
        if use_cuda is None:
            self.use_cuda = bool(torch is not None and torch.cuda.is_available())
        else:
            self.use_cuda = bool(use_cuda and torch is not None and torch.cuda.is_available())
        self._t0: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> CUDATimer:
        if self.use_cuda:
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.use_cuda:
            torch.cuda.synchronize()
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
