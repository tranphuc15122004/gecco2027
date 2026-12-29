"""MiniGrid trajectory panel and semantics-preserving presentation genomes for Idea B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw


# 10 discrete semantics-preserving presentation parameters.
GENOME_CARDINALITY = (
    3,  # 0: layout (0=horizontal strip, 1=2x2 grid, 2=vertical strip)
    4,  # 1: border_px (0, 6, 12, 20)
    4,  # 2: padding_rgb_idx
    4,  # 3: scale_idx (0.80, 0.87, 0.94, 1.00)
    4,  # 4: spacing_px (4, 10, 18, 26)
    3,  # 5: frame_label_style (0=none, 1=T1..T4, 2=Step 1..4)
    3,  # 6: legend_pos (0=none, 1=top, 2=bottom)
    4,  # 7: prompt_template_idx
    3,  # 8: bg_tone_idx (dark, neutral, light)
    2,  # 9: resample_mode (nearest vs bilinear)
)

BORDER_VALS = (0, 6, 12, 20)
PAD_COLORS = ((20, 20, 24), (242, 242, 242), (35, 50, 72), (235, 224, 204))
SCALES = (0.80, 0.87, 0.94, 1.00)
SPACING_VALS = (4, 10, 18, 26)
BG_TONES = ((18, 18, 18), (128, 128, 128), (246, 246, 246))

PROMPT_TEMPLATES = (
    "These 4 chronological frames show a {env} grid world where the red triangle is the agent and the bright green square is the goal. In the final frame, is the red triangle on top of the bright green goal square? Answer strictly Yes or No.",
    "Inspect the sequential {env} grid-world snapshots (red triangle = agent, bright green square = goal). Looking at the last frame, did the red triangle reach and sit inside the bright green goal square? Answer Yes or No.",
    "Look carefully at the {env} trajectory panels (legend: red triangle is the agent, bright green square is the goal). In the final snapshot, is the agent located on the green goal tile? Reply strictly Yes or No.",
    "Evaluate this {env} grid-world attempt shown across the panels (red triangle = agent, bright green tile = goal). Does the final frame show the red triangle on the green goal square? Answer Yes or No.",
)


@dataclass
class MiniGridPanelItem:
    item_id: str
    group_idx: int
    env_name: str
    label: int  # 1 = success, 0 = failure
    frames: list[Image.Image]


def _draw_fallback_frame(size_grid: int, agent_pos: tuple[int, int], goal_pos: tuple[int, int], hazards: list[tuple[int, int]], key_pos: tuple[int, int] | None, px: int = 128) -> Image.Image:
    """Clean MiniGrid-style symbolic frame fallback when gym rendering fails."""
    img = Image.new("RGB", (px, px), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    cell = px / size_grid
    for r in range(size_grid):
        for c in range(size_grid):
            x0, y0 = int(c * cell), int(r * cell)
            x1, y1 = int((c + 1) * cell), int((r + 1) * cell)
            is_wall = r == 0 or c == 0 or r == size_grid - 1 or c == size_grid - 1
            color = (110, 110, 110) if is_wall else (32, 32, 36)
            draw.rectangle([x0, y0, x1, y1], fill=color, outline=(55, 55, 60))
    # Goal (bright green with clear border so it stays recognizable under agent)
    gx, gy = goal_pos
    draw.rectangle(
        [int(gx * cell + 1), int(gy * cell + 1), int((gx + 1) * cell - 1), int((gy + 1) * cell - 1)],
        fill=(40, 205, 85),
        outline=(160, 255, 180),
        width=2,
    )
    # Hazards (lava orange)
    for hx, hy in hazards:
        draw.rectangle([int(hx * cell + 2), int(hy * cell + 2), int((hx + 1) * cell - 2), int((hy + 1) * cell - 2)], fill=(235, 110, 30))
    # Key (yellow circle)
    if key_pos is not None:
        kx, ky = key_pos
        draw.ellipse([int(kx * cell + 3), int(ky * cell + 3), int((kx + 1) * cell - 3), int((ky + 1) * cell - 3)], fill=(240, 220, 40))
    # Agent (red triangle)
    ax, ay = agent_pos
    draw.polygon([
        (int((ax + 0.8) * cell), int((ay + 0.5) * cell)),
        (int((ax + 0.2) * cell), int((ay + 0.2) * cell)),
        (int((ax + 0.2) * cell), int((ay + 0.8) * cell)),
    ], fill=(230, 50, 50))
    return img


def _get_env_frame(env: Any, px: int) -> Image.Image:
    """Render full unoccluded MiniGrid frame (highlight=False keeps colors crisp)."""
    try:
        arr = env.unwrapped.get_frame(highlight=False, tile_size=32)
    except Exception:
        arr = env.render()
    return Image.fromarray(arr).convert("RGB").resize((px, px), Image.Resampling.NEAREST)


def _find_tile(grid: Any, tile_type: str) -> tuple[int, int] | None:
    for i in range(grid.width):
        for j in range(grid.height):
            obj = grid.get(i, j)
            if obj is not None and obj.type == tile_type:
                return (i, j)
    return None


def _bfs_grid_path(
    grid: Any,
    start: tuple[int, int],
    target: tuple[int, int],
    pass_closed_doors: bool = False,
) -> list[tuple[int, int]] | None:
    from collections import deque

    q: deque[tuple[int, int]] = deque([start])
    prev: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while q:
        x, y = q.popleft()
        if (x, y) == target:
            path: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = (x, y)
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            path.reverse()
            return path
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < grid.width and 0 <= ny < grid.height):
                continue
            if (nx, ny) in prev:
                continue
            obj = grid.get(nx, ny)
            if obj is not None:
                if obj.type in ("wall", "lava"):
                    continue
                if obj.type == "door" and not getattr(obj, "is_open", False) and not pass_closed_doors:
                    continue
            prev[(nx, ny)] = (x, y)
            q.append((nx, ny))
    return None


def _dir_between(src: tuple[int, int], dst: tuple[int, int], fallback: int = 0) -> int:
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    if dx > 0:
        return 0  # right
    if dy > 0:
        return 1  # down
    if dx < 0:
        return 2  # left
    if dy < 0:
        return 3  # up
    return fallback


def _render_real_minigrid_frames(env_id: str, success: bool, seed: int, px: int = 224) -> list[Image.Image]:
    """Generate 4 unambiguous chronological keyframes using BFS on real `minigrid`."""
    import gymnasium as gym
    import minigrid  # noqa: F401 - registers MiniGrid envs

    env = gym.make(env_id, render_mode="rgb_array")
    try:
        env.reset(seed=seed)
        unwrapped = env.unwrapped
        grid = unwrapped.grid
        start = (int(unwrapped.agent_pos[0]), int(unwrapped.agent_pos[1]))
        goal_coord = _find_tile(grid, "goal")
        key_coord = _find_tile(grid, "key")
        door_coord = _find_tile(grid, "door")
        if goal_coord is None:
            return []

        if success:
            frame0 = _get_env_frame(env, px)
            if key_coord is not None and door_coord is not None:
                p_key = _bfs_grid_path(grid, start, key_coord, pass_closed_doors=False)
                p_door = _bfs_grid_path(grid, key_coord, door_coord, pass_closed_doors=True)
                p_goal = _bfs_grid_path(grid, door_coord, goal_coord, pass_closed_doors=True)
                if not (p_key and p_door and p_goal):
                    return []
                # Frame 1: agent picks up the yellow key.
                key_obj = grid.get(*key_coord)
                unwrapped.agent_pos = np.array(key_coord)
                if len(p_key) >= 2:
                    unwrapped.agent_dir = _dir_between(p_key[-2], p_key[-1], int(unwrapped.agent_dir))
                if key_obj is not None:
                    unwrapped.carrying = key_obj
                    grid.set(*key_coord, None)
                frame1 = _get_env_frame(env, px)

                # Frame 2: door is unlocked/open and agent stands adjacent to green goal facing it.
                door_obj = grid.get(*door_coord)
                if door_obj is not None:
                    door_obj.is_locked = False
                    door_obj.is_open = True
                unwrapped.carrying = None
                pre_goal = p_goal[-2] if len(p_goal) >= 2 else door_coord
                unwrapped.agent_pos = np.array(pre_goal)
                unwrapped.agent_dir = _dir_between(pre_goal, goal_coord, int(unwrapped.agent_dir))
                frame2 = _get_env_frame(env, px)

                # Frame 3: agent steps ONTO the green goal tile (highlight=False preserves green tile).
                unwrapped.agent_pos = np.array(goal_coord)
                unwrapped.agent_dir = _dir_between(pre_goal, goal_coord, int(unwrapped.agent_dir))
                frame3 = _get_env_frame(env, px)
                return [frame0, frame1, frame2, frame3]

            path = _bfs_grid_path(grid, start, goal_coord, pass_closed_doors=False)
            if not path or len(path) < 2:
                return []
            idx1 = max(1, len(path) // 3)
            idx2 = max(idx1, len(path) - 2)
            key_idxs = [0, idx1, idx2, len(path) - 1]
            frames = [frame0]
            for ki in key_idxs[1:]:
                pos = path[ki]
                unwrapped.agent_pos = np.array(pos)
                if ki < len(path) - 1:
                    unwrapped.agent_dir = _dir_between(pos, path[ki + 1], int(unwrapped.agent_dir))
                elif ki >= 1:
                    unwrapped.agent_dir = _dir_between(path[ki - 1], pos, int(unwrapped.agent_dir))
                frames.append(_get_env_frame(env, px))
            return frames

        # Failure trajectory: agent stays at least Manhattan distance >= 2 from green goal
        # across all 4 frames, leaving the green goal visibly empty and untouched.
        safe_cells: list[tuple[int, int]] = []
        for i in range(1, grid.width - 1):
            for j in range(1, grid.height - 1):
                if abs(i - goal_coord[0]) + abs(j - goal_coord[1]) < 2:
                    continue
                obj = grid.get(i, j)
                if obj is not None:
                    continue
                p_reach = _bfs_grid_path(grid, start, (i, j), pass_closed_doors=False)
                if p_reach is not None:
                    safe_cells.append((i, j))
        if not safe_cells:
            return []
        rng = np.random.default_rng(seed)
        # Prefer cells spread out away from start to show movement without goal arrival.
        safe_cells.sort(key=lambda c: abs(c[0] - start[0]) + abs(c[1] - start[1]), reverse=True)
        far_cells = safe_cells[: max(1, len(safe_cells) // 2)]
        chosen_positions = [start]
        cur = start
        for _ in range(3):
            pool = [c for c in far_cells if c != cur] or safe_cells
            nxt = pool[int(rng.integers(0, len(pool)))]
            chosen_positions.append(nxt)
            cur = nxt
        frames = []
        for step_i, pos in enumerate(chosen_positions):
            unwrapped.agent_pos = np.array(pos)
            if step_i > 0:
                unwrapped.agent_dir = _dir_between(chosen_positions[step_i - 1], pos, int(unwrapped.agent_dir))
            frames.append(_get_env_frame(env, px))
        return frames
    finally:
        env.close()


def _env_to_gym_id(name: str) -> str:
    mapping = {
        "DoorKey": "MiniGrid-DoorKey-6x6-v0",
        "LavaGap": "MiniGrid-LavaGapS6-v0",
        "KeyCorridor": "MiniGrid-KeyCorridorS3R2-v0",
        "MultiRoom": "MiniGrid-MultiRoom-N2-S4-v0",
    }
    return mapping.get(name, "MiniGrid-Empty-6x6-v0")


def generate_minigrid_panel(
    env_pair: tuple[str, str] = ("DoorKey", "LavaGap"),
    k_per_group: int = 16,
    seed: int = 0,
    frame_px: int = 224,
) -> list[MiniGridPanelItem]:
    """Generate balanced binary panel across two MiniGrid task families."""
    use_real = True
    try:
        import minigrid  # noqa: F401
    except Exception:
        use_real = False

    items: list[MiniGridPanelItem] = []
    half = k_per_group // 2
    for g_idx, env_name in enumerate(env_pair):
        gym_id = _env_to_gym_id(env_name)
        for i in range(k_per_group):
            label = 1 if i < half else 0
            item_seed = seed * 1000 + g_idx * 100 + i
            frames: list[Image.Image]
            if use_real:
                try:
                    frames = _render_real_minigrid_frames(gym_id, bool(label), item_seed, px=frame_px)
                except Exception:
                    frames = []
            else:
                frames = []
            if len(frames) != 4:
                # Deterministic fallback grid trajectory.
                hazards = [(3, 2), (3, 3)] if env_name == "LavaGap" else []
                key_pos = (1, 3) if env_name in ("DoorKey", "KeyCorridor") else None
                goal_pos = (4, 4)
                path = [(1, 1), (2, 1), (3, 1), goal_pos] if label else [(1, 1), (1, 2), (2, 2), (2, 4)]
                frames = [
                    _draw_fallback_frame(6, pos, goal_pos, hazards, key_pos, px=frame_px)
                    for pos in path
                ]
            items.append(
                MiniGridPanelItem(
                    item_id=f"{env_name}_{g_idx}_{i:02d}",
                    group_idx=g_idx,
                    env_name=env_name,
                    label=label,
                    frames=frames,
                )
            )
    return items


def render_presentation(item: MiniGridPanelItem, genome: Sequence[int]) -> tuple[Image.Image, str]:
    """Apply semantics-preserving presentation transform genome to a 4-frame panel item."""
    g = [int(v) % c for v, c in zip(genome, GENOME_CARDINALITY)]
    layout, border_i, pad_i, scale_i, space_i, label_i, legend_i, prompt_i, bg_i, resamp_i = g

    border = BORDER_VALS[border_i]
    pad_rgb = PAD_COLORS[pad_i]
    scale = SCALES[scale_i]
    space = SPACING_VALS[space_i]
    bg = BG_TONES[bg_i]
    resample = Image.Resampling.NEAREST if resamp_i == 0 else Image.Resampling.BILINEAR

    base_w, base_h = item.frames[0].size
    tw = max(64, int(round(base_w * scale)))
    th = max(64, int(round(base_h * scale)))
    tiles = [fr.resize((tw, th), resample) for fr in item.frames]

    if layout == 0:  # horizontal 4x1
        cols, rows = 4, 1
    elif layout == 1:  # 2x2 grid
        cols, rows = 2, 2
    else:  # vertical 1x4
        cols, rows = 1, 4

    top_bar = 18 if legend_i == 1 else 0
    bot_bar = 18 if legend_i == 2 else 0
    cw = border * 2 + cols * tw + (cols - 1) * space
    ch = border * 2 + rows * th + (rows - 1) * space + top_bar + bot_bar

    canvas = Image.new("RGB", (cw, ch), pad_rgb)
    draw = ImageDraw.Draw(canvas)
    inner_x0, inner_y0 = border, border + top_bar
    draw.rectangle([inner_x0 - 2, inner_y0 - 2, cw - border + 2, ch - border - bot_bar + 2], fill=bg)

    fg = (235, 235, 235) if sum(pad_rgb) < 380 else (25, 25, 25)
    if legend_i in (1, 2):
        ly = 3 if legend_i == 1 else ch - bot_bar + 2
        draw.text((max(4, border), ly), f"{item.env_name} | 4 frames", fill=fg)

    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x = inner_x0 + c * (tw + space)
        y = inner_y0 + r * (th + space)
        canvas.paste(tile, (x, y))
        if label_i == 1:
            txt = f"T{idx + 1}"
            draw.rectangle([x, y, x + 22, y + 13], fill=(0, 0, 0))
            draw.text((x + 2, y + 1), txt, fill=(255, 255, 255))
        elif label_i == 2:
            txt = f"Step {idx + 1}"
            draw.rectangle([x, y, x + 44, y + 13], fill=(0, 0, 0))
            draw.text((x + 2, y + 1), txt, fill=(255, 255, 255))

    # Keep cells larger than Qwen2.5-VL's 28x28 merged visual token size while staying bounded.
    max_side = 1024
    if max(canvas.width, canvas.height) > max_side:
        ratio = max_side / max(canvas.width, canvas.height)
        canvas = canvas.resize((max(64, int(canvas.width * ratio)), max(64, int(canvas.height * ratio))), Image.Resampling.BILINEAR)

    prompt = PROMPT_TEMPLATES[prompt_i].format(env=item.env_name)
    return canvas, prompt


def genome_to_vector(genome: Sequence[int]) -> list[float]:
    return [float(int(v)) / max(1.0, float(c - 1)) for v, c in zip(genome, GENOME_CARDINALITY)]


def random_genome(rng: np.random.Generator) -> tuple[int, ...]:
    return tuple(int(rng.integers(0, c)) for c in GENOME_CARDINALITY)


def uniform_crossover(g1: Sequence[int], g2: Sequence[int], rng: np.random.Generator) -> tuple[int, ...]:
    return tuple(int(g1[i] if rng.random() < 0.5 else g2[i]) for i in range(len(GENOME_CARDINALITY)))


def bounded_mutate(genome: Sequence[int], rng: np.random.Generator, p_mut: float = 0.25) -> tuple[int, ...]:
    out = list(genome)
    for i, card in enumerate(GENOME_CARDINALITY):
        if rng.random() < p_mut:
            step = -1 if rng.random() < 0.5 else 1
            out[i] = (out[i] + step) % card
    if out == list(genome):
        idx = int(rng.integers(0, len(GENOME_CARDINALITY)))
        out[idx] = (out[idx] + 1) % GENOME_CARDINALITY[idx]
    return tuple(out)


def vns_local_neighbor(genome: Sequence[int], k_step: int, rng: np.random.Generator) -> tuple[int, ...]:
    out = list(genome)
    idxs = rng.choice(len(GENOME_CARDINALITY), size=min(k_step, len(GENOME_CARDINALITY)), replace=False)
    for idx in idxs:
        i = int(idx)
        out[i] = int(rng.integers(0, GENOME_CARDINALITY[i]))
    return tuple(out)
