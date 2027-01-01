"""Parametric, division-by-zero-free Wall collision physics (fixes P0-04).

Replaces upstream `third_party/dino_wm/env/wall/envs/utils.py`, whose slope formula
`a = d[1] / d[0]` creates NaNs on vertical trajectories and misses doorway-edge contacts.
"""

from __future__ import annotations

import math

import numpy as np

WALL_PHYSICS_VERSION = "parametric_v1"
_EPS = 1e-12
_REBOUND = 0.5
_WALL_MARGIN = 0.3


def _point_in_wall_rect(
    x: float,
    y: float,
    left_wall_x: float,
    right_wall_x: float,
    hole_y: float,
    door_space: float,
) -> bool:
    """True if (x, y) lies strictly inside a solid middle-wall segment (outside doorway aperture)."""
    in_x = left_wall_x < x < right_wall_x
    in_door = (hole_y - door_space) <= y <= (hole_y + door_space)
    return bool(in_x and not in_door)


def _segment_hit_vertical(
    x1: float,
    y1: float,
    dx: float,
    dy: float,
    x_plane: float,
    y_min: float,
    y_max: float,
    hole_y: float | None = None,
    door_space: float = 0.0,
) -> tuple[float, float, float] | None:
    """Earliest t in [0, 1] where P(t) crosses vertical plane x=x_plane outside optional doorway."""
    if abs(dx) <= _EPS:
        return None
    t = (x_plane - x1) / dx
    if t < -_EPS or t > 1.0 + _EPS:
        return None
    tc = min(1.0, max(0.0, t))
    y_hit = y1 + tc * dy
    if y_hit < y_min - _EPS or y_hit > y_max + _EPS:
        return None
    if hole_y is not None and (hole_y - door_space) <= y_hit <= (hole_y + door_space):
        return None
    return tc, x_plane, y_hit


def _segment_hit_horizontal(
    x1: float,
    y1: float,
    dx: float,
    dy: float,
    y_plane: float,
    x_min: float,
    x_max: float,
) -> tuple[float, float, float] | None:
    """Earliest t in [0, 1] where P(t) crosses horizontal plane y=y_plane for x in [x_min, x_max]."""
    if abs(dy) <= _EPS:
        return None
    t = (y_plane - y1) / dy
    if t < -_EPS or t > 1.0 + _EPS:
        return None
    tc = min(1.0, max(0.0, t))
    x_hit = x1 + tc * dx
    if x_hit < x_min - _EPS or x_hit > x_max + _EPS:
        return None
    return tc, x_hit, y_plane


def check_wall_intersect_parametric(
    pos1: np.ndarray,
    pos2: np.ndarray,
    wall_x: float,
    hole_y: float,
    wall_width: float = 6.0,
    door_space: float = 4.0,
    border_wall_loc: float = 5.0,
    img_size: float = 65.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Parametric earliest-intersection solver guaranteeing finite valid non-tunneling outcomes.

    Returns (intersect_point, rebounded_point) or (None, None) when path is completely free.
    """
    p1 = np.asarray(pos1, dtype=np.float64).reshape(2)
    p2 = np.asarray(pos2, dtype=np.float64).reshape(2)
    if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
        raise ValueError(f"Non-finite Wall transition input: pos1={p1}, pos2={p2}")

    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx = x2 - x1
    dy = y2 - y1

    b_left = float(border_wall_loc) - 1.0
    b_right = float(img_size) - float(border_wall_loc)
    b_top = float(border_wall_loc) - 1.0
    b_bot = float(img_size) - float(border_wall_loc)

    half_w = float(wall_width) // 2.0
    w_left = float(wall_x) - half_w
    w_right = float(wall_x) + half_w
    d_bot = float(hole_y) - float(door_space)
    d_top = float(hole_y) + float(door_space)

    # Candidate hits: (t, ix, iy, nx, ny) where (nx, ny) is outward unit normal opposing entry.
    hits: list[tuple[float, float, float, float, float]] = []

    # 1. Outer border walls (always active).
    for x_pl, nx in ((b_left, 1.0), (b_right, -1.0)):
        if (x_pl == b_left and dx < -_EPS) or (x_pl == b_right and dx > _EPS):
            h = _segment_hit_vertical(x1, y1, dx, dy, x_pl, b_top, b_bot)
            if h is not None:
                hits.append((h[0], h[1], h[2], nx, 0.0))
    for y_pl, ny in ((b_top, 1.0), (b_bot, -1.0)):
        if (y_pl == b_top and dy < -_EPS) or (y_pl == b_bot and dy > _EPS):
            h = _segment_hit_horizontal(x1, y1, dx, dy, y_pl, b_left, b_right)
            if h is not None:
                hits.append((h[0], h[1], h[2], 0.0, ny))

    # 2. Middle wall vertical faces (blocked outside full [hole_y-door_space, hole_y+door_space]).
    if dx > _EPS and x1 <= w_left + _EPS:
        h = _segment_hit_vertical(x1, y1, dx, dy, w_left, b_top, b_bot, hole_y=float(hole_y), door_space=float(door_space))
        if h is not None:
            hits.append((h[0], h[1], h[2], -1.0, 0.0))
    if dx < -_EPS and x1 >= w_right - _EPS:
        h = _segment_hit_vertical(x1, y1, dx, dy, w_right, b_top, b_bot, hole_y=float(hole_y), door_space=float(door_space))
        if h is not None:
            hits.append((h[0], h[1], h[2], 1.0, 0.0))

    # 3. Doorway horizontal top/bottom caps (inclusive boundary: catches starts ON d_top/d_bot moving into wall!).
    if dy > _EPS and y1 <= d_top + _EPS:
        h = _segment_hit_horizontal(x1, y1, dx, dy, d_top, w_left, w_right)
        if h is not None:
            hits.append((h[0], h[1], h[2], 0.0, -1.0))
    if dy < -_EPS and y1 >= d_bot - _EPS:
        h = _segment_hit_horizontal(x1, y1, dx, dy, d_bot, w_left, w_right)
        if h is not None:
            hits.append((h[0], h[1], h[2], 0.0, 1.0))

    if not hits:
        # Safety guard: if a degenerate step still lands inside solid middle wall, clamp back to p1.
        if _point_in_wall_rect(x2, y2, w_left, w_right, float(hole_y), float(door_space)):
            return p1.astype(np.float32), p1.astype(np.float32)
        return None, None

    hits.sort(key=lambda item: item[0])
    _, ix, iy, nx, ny = hits[0]
    rx = ix + nx * _REBOUND
    ry = iy + ny * _REBOUND

    # Clamp strictly inside valid outer room bounds.
    rx = min(b_right - _WALL_MARGIN, max(b_left + _WALL_MARGIN, rx))
    ry = min(b_bot - _WALL_MARGIN, max(b_top + _WALL_MARGIN, ry))

    # Never rebound inside the solid middle wall body.
    if _point_in_wall_rect(rx, ry, w_left, w_right, float(hole_y), float(door_space)):
        if x1 <= w_left:
            rx = w_left - _WALL_MARGIN
        elif x1 >= w_right:
            rx = w_right + _WALL_MARGIN
        else:
            ry = min(d_top - _WALL_MARGIN, max(d_bot + _WALL_MARGIN, ry))

    inter = np.array([ix, iy], dtype=np.float32)
    reb = np.array([rx, ry], dtype=np.float32)
    if not (np.all(np.isfinite(inter)) and np.all(np.isfinite(reb))):
        raise ValueError(f"Parametric Wall solver produced non-finite output: inter={inter}, reb={reb}")
    return inter, reb
