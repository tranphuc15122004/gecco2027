"""LNDI (Latent-Near Decision Incompatibility) Prob-Phase diagnostic package.

Strictly method-agnostic diagnostic suite for frozen self-supervised latent world models
(DINO-WM on Push-T, Wall, and optional PointMaze gated at Step 0).
All diagnostics operate strictly inside preallocated disjoint blocks of Set B (20000..29999);
Set C (30000..39999) stays locked.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "2.0.0"
