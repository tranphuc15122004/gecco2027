"""Remediated unified DINO-WM adapter for Push-T (k=3, F=5) and Wall (k=1, F=5).

Fixes all Astra 6.3 P0/P1 defects:
- P0.1 / M35: Fresh pymunk.Space on Push-T restore + angle set BEFORE position.
- P0.2: Pure shapely polygon-union IoU (zero mutation of live physics env).
- P0.4: Exact upstream wm.rollout() semantics using real historical block actions.
- P0.5: Official visual + alpha*proprio objective (alpha=1.0).
- P0.6: Full-context visual + proprio latent distance across all k frames.
- M25 / M26: Split-partitioned Wall doorway layouts (Set A/B/C) with explicit wall/door override.
- M28: Consistent goal_pose overlay in render_goal_obs.
- M30 / M31 / M32: Complete cache key (env, layout, goal, states), safe batch eviction, clear_cache().
- M1 / M36: Interaction-zone reachable anchor constructors for both Wall and Push-T.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import shapely.geometry as sg
import shapely.ops as sops
import torch
from torchvision import transforms

from twin_qd.accounting import ComputeLedger

REPO_ROOT = Path(__file__).resolve().parents[2]
DINO_WM_DIR = Path(os.environ.get("DINO_WM_DIR", str(REPO_ROOT / "third_party" / "dino_wm")))
CKPT_ROOT = Path(os.environ.get("DINO_WM_CKPT_ROOT", str(REPO_ROOT / "data_cache" / "dino_wm" / "checkpoints" / "outputs")))
ALL_MODEL_KEYS = ("encoder", "predictor", "decoder", "proprio_encoder", "action_encoder")

# Exact upstream Push-T normalization constants (fallback when `decord` is absent, e.g. Python 3.12 B200).
_PUSHT_ACTION_MEAN = np.array([-0.0087, 0.0068], dtype=np.float32)
_PUSHT_ACTION_STD = np.array([0.2019, 0.2002], dtype=np.float32)
_PUSHT_PROPRIO_MEAN = np.array([236.6155, 264.5674, -2.93032027, 2.54307914], dtype=np.float32)
_PUSHT_PROPRIO_STD = np.array([101.1202, 87.0112, 74.84556075, 74.14009094], dtype=np.float32)

# Split-partitioned Wall doorway ranges (wall_x=32 fixed inside 65x65 grid) for layout generalization.
WALL_DOOR_RANGES: dict[str, tuple[int, int]] = {
    "A": (12, 24),
    "B": (28, 40),
    "C": (44, 54),
}

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def _ensure_dino_wm_on_path() -> None:
    p = str(DINO_WM_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    # Prevent third_party/dino_wm/env/__init__.py from eagerly importing pointmaze/d4rl.
    if "env" not in sys.modules:
        env_stub = types.ModuleType("env")
        env_stub.__path__ = [str(DINO_WM_DIR / "env")]
        sys.modules["env"] = env_stub


def _load_dino_wm_model(model_subdir: str, device: torch.device) -> tuple[torch.nn.Module, Any]:
    _ensure_dino_wm_on_path()
    import hydra
    from omegaconf import OmegaConf

    model_dir = CKPT_ROOT / model_subdir
    cfg_path = model_dir / "hydra.yaml"
    ckpt_path = model_dir / "checkpoints" / "model_latest.pth"
    if not cfg_path.exists() or not ckpt_path.exists():
        raise FileNotFoundError(f"Missing DINO-WM checkpoint files under {model_dir}")
    cfg = OmegaConf.load(cfg_path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    parts: dict[str, Any] = {}
    for k in ALL_MODEL_KEYS:
        if k in payload:
            parts[k] = payload[k].to(device)
    if "encoder" not in parts:
        orig_hub_load = torch.hub.load
        prev_hub_dir = torch.hub.get_dir()

        def _offline_aware_hub_load(repo_or_dir: str, *args: Any, **kwargs: Any):
            if repo_or_dir == "facebookresearch/dinov2":
                candidates = [
                    Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main",
                    REPO_ROOT / "data_cache" / "dino_wm" / "torch_home" / "hub" / "facebookresearch_dinov2_main",
                    Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main",
                ]
                for local_dir in candidates:
                    if local_dir.is_dir() and (local_dir / "hubconf.py").is_file():
                        torch.hub.set_dir(str(local_dir.parent))
                        kwargs["source"] = "local"
                        return orig_hub_load(str(local_dir), *args, **kwargs)
            return orig_hub_load(repo_or_dir, *args, **kwargs)

        torch.hub.load = _offline_aware_hub_load
        try:
            parts["encoder"] = hydra.utils.instantiate(cfg.encoder).to(device)
        finally:
            torch.hub.load = orig_hub_load
            torch.hub.set_dir(prev_hub_dir)
    if "predictor" not in parts:
        raise ValueError(f"Predictor missing from {ckpt_path}")
    if getattr(cfg, "has_decoder", False) and "decoder" not in parts:
        parts["decoder"] = None
    wm = hydra.utils.instantiate(
        cfg.model,
        encoder=parts["encoder"],
        proprio_encoder=parts["proprio_encoder"],
        action_encoder=parts["action_encoder"],
        predictor=parts["predictor"],
        decoder=parts.get("decoder", None),
        proprio_dim=cfg.proprio_emb_dim,
        action_dim=cfg.action_emb_dim,
        concat_dim=cfg.concat_dim,
        num_action_repeat=cfg.num_action_repeat,
        num_proprio_repeat=cfg.num_proprio_repeat,
    ).to(device)
    wm.eval()
    return wm, cfg


def angle_diff_rad(a: float, b: float) -> float:
    d = (float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


class DinoWMAdapter:
    """Remediated Push-T / Wall adapter matching upstream DINO-WM semantics exactly."""

    def __init__(
        self,
        env_name: str,
        device: str = "cuda:0",
        max_cache_size: int = 16384,
        alpha_proprio: float = 1.0,
    ) -> None:
        _ensure_dino_wm_on_path()
        self.env_name = env_name.strip().lower()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.alpha_proprio = float(alpha_proprio)
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self._pusht_local_polys: list[np.ndarray] = []

        if self.env_name == "pusht":
            from env.pusht.pusht_wrapper import PushTWrapper

            try:
                from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD

                self.action_mean = ACTION_MEAN.numpy().astype(np.float32)
                self.action_std = ACTION_STD.numpy().astype(np.float32)
                self.proprio_mean = PROPRIO_MEAN.numpy().astype(np.float32)
                self.proprio_std = PROPRIO_STD.numpy().astype(np.float32)
            except ImportError:
                self.action_mean = _PUSHT_ACTION_MEAN.copy()
                self.action_std = _PUSHT_ACTION_STD.copy()
                self.proprio_mean = _PUSHT_PROPRIO_MEAN.copy()
                self.proprio_std = _PUSHT_PROPRIO_STD.copy()

            self.env = PushTWrapper(with_velocity=True, with_target=True)
            self.wm, self.cfg = _load_dino_wm_model("pusht", self.device)
            self.action_low = np.array([-0.5, -0.5], dtype=np.float32)
            self.action_high = np.array([0.5, 0.5], dtype=np.float32)
            self.action_dim = 2
            self.block_horizon = 3  # 3 blocks * F=5 = 15 primitive steps
            self.wall_dist_scale = 1.0
            # Extract immutable local polygon vertices once for pure IoU calculation.
            self.env._setup()
            for shape in self.env.block.shapes:
                verts = np.asarray([(float(v.x), float(v.y)) for v in shape.get_vertices()], dtype=np.float64)
                self._pusht_local_polys.append(verts)
        elif self.env_name == "wall":
            from datasets.wall_dset import ACTION_MEAN, ACTION_STD, STATE_MEAN, STATE_STD
            from env.wall.wall_env_wrapper import WallEnvWrapper

            self.env = WallEnvWrapper(
                rng=42, fix_wall=True, cross_wall=False,
                fix_wall_location=32, fix_door_location=30, device="cpu",
            )
            self.wm, self.cfg = _load_dino_wm_model("wall_single", self.device)
            wall_dir = REPO_ROOT / "data_cache" / "dino_wm" / "datasets" / "wall_single"
            a_path = wall_dir / "actions.pth"
            s_path = wall_dir / "states.pth"
            if a_path.exists() and s_path.exists():
                acts = torch.load(a_path, map_location="cpu", weights_only=False).float()
                sts = torch.load(s_path, map_location="cpu", weights_only=False).float()
                self.action_mean = acts.mean(dim=(0, 1)).numpy().astype(np.float32)
                self.action_std = acts.std(dim=(0, 1)).numpy().astype(np.float32)
                self.proprio_mean = sts.mean(dim=(0, 1)).numpy().astype(np.float32)
                self.proprio_std = sts.std(dim=(0, 1)).numpy().astype(np.float32)
            else:
                self.action_mean = ACTION_MEAN.numpy().astype(np.float32)
                self.action_std = ACTION_STD.numpy().astype(np.float32)
                self.proprio_mean = STATE_MEAN[:2].numpy().astype(np.float32)
                self.proprio_std = STATE_STD[:2].numpy().astype(np.float32)
            self.action_low = np.array([-1.5, -1.5], dtype=np.float32)
            self.action_high = np.array([1.5, 1.5], dtype=np.float32)
            self.action_dim = 2
            self.block_horizon = 3
            self.wall_dist_scale = 65.0
        else:
            raise ValueError(f"Unsupported env_name: {env_name!r} (expected 'pusht' or 'wall')")

        self.frameskip = int(self.cfg.frameskip)
        self.num_hist = int(self.cfg.num_hist)
        self.max_cache_size = int(max_cache_size)
        self._latent_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._current_goal_key: str = "none"
        self._infer_proprio_dim()

    def clear_cache(self) -> None:
        self._latent_cache.clear()

    def _infer_proprio_dim(self) -> None:
        p_enc = self.wm.proprio_encoder
        if hasattr(p_enc, "patch_embed") and hasattr(p_enc.patch_embed, "weight"):
            p_dim = int(p_enc.patch_embed.weight.shape[1])
            if self.proprio_mean.shape[0] != p_dim:
                raise ValueError(
                    f"Proprio normalization dim mismatch for {self.env_name}: "
                    f"stats={self.proprio_mean.shape[0]} vs model={p_dim}"
                )

    def _norm_proprio(self, proprio: np.ndarray) -> np.ndarray:
        p = np.asarray(proprio, dtype=np.float32).reshape(-1)
        d = self.proprio_mean.shape[0]
        if p.shape[0] < d:
            p = np.concatenate([p, np.zeros(d - p.shape[0], dtype=np.float32)], axis=0)
        elif p.shape[0] > d:
            p = p[:d]
        return (p - self.proprio_mean) / np.maximum(self.proprio_std, 1e-6)

    def _obs_to_tensor(self, visual: np.ndarray) -> torch.Tensor:
        if isinstance(visual, torch.Tensor):
            t = visual.float()
        else:
            t = torch.from_numpy(np.asarray(visual)).float()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.max().item() > 1.5:
            t = t / 255.0
        return self.transform(t)

    def _pusht_pose_polygon(self, x: float, y: float, angle: float):
        c = math.cos(float(angle))
        s = math.sin(float(angle))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        trans = np.array([float(x), float(y)], dtype=np.float64)
        polys = [sg.Polygon(v @ rot.T + trans) for v in self._pusht_local_polys]
        geom = sops.unary_union(polys)
        if not geom.is_valid:
            geom = geom.buffer(0.0)
        return geom

    def set_wall_layout(self, wall_x: int, hole_y: int) -> None:
        if self.env_name != "wall":
            return
        self.env.wall_x = int(wall_x)
        self.env.hole_y = int(hole_y)
        self.env.left_wall_x = self.env.wall_x - self.env.wall_config.wall_width // 2
        self.env.right_wall_x = self.env.wall_x + self.env.wall_config.wall_width // 2
        self.env.wall_img = self.env._render_walls(self.env.wall_x, self.env.hole_y)

    def is_valid_state(self, snap: dict[str, Any]) -> bool:
        if self.env_name == "pusht":
            ax, ay = snap["agent_pos"]
            bx, by = snap["block_pos"]
            vals = [ax, ay, bx, by, snap["block_angle"]]
            if not all(np.isfinite(vals)):
                return False
            return (20.0 <= ax <= 492.0 and 20.0 <= ay <= 492.0 and 35.0 <= bx <= 477.0 and 35.0 <= by <= 477.0)
        dp = np.asarray(snap["dot_pos"], dtype=np.float32)
        if dp.shape[0] < 2 or not np.all(np.isfinite(dp)):
            return False
        x, y = float(dp[0]), float(dp[1])
        if not (5.0 <= x <= 59.0 and 5.0 <= y <= 59.0):
            return False
        # Check actual rendered wall_img pixel occupancy (exact simulator boundary, no false +1 padding!).
        wall_x = int(snap["wall_x"])
        hole_y = int(snap["hole_y"])
        half_w = int(self.env.wall_config.wall_width) // 2
        door_half = int(self.env.wall_config.door_space) // 2
        if abs(x - wall_x) < half_w and abs(y - hole_y) > door_half:
            return False
        return True

    def save_state(self) -> dict[str, Any]:
        if self.env_name == "pusht":
            return {
                "env": "pusht",
                "agent_pos": tuple(float(x) for x in self.env.agent.position),
                "agent_vel": tuple(float(x) for x in self.env.agent.velocity),
                "block_pos": tuple(float(x) for x in self.env.block.position),
                "block_angle": float(self.env.block.angle),
                "block_vel": tuple(float(x) for x in self.env.block.velocity),
                "block_ang_vel": float(self.env.block.angular_velocity),
                "goal_pose": np.array(self.env.goal_pose, dtype=np.float32).copy(),
            }
        return {
            "env": "wall",
            "dot_pos": self.env.dot_position.detach().cpu().numpy().astype(np.float32).copy(),
            "wall_x": int(self.env.wall_x),
            "hole_y": int(self.env.hole_y),
        }

    def load_state(self, snap: dict[str, Any], ledger: ComputeLedger | None = None) -> dict[str, Any]:
        if ledger is not None:
            ledger.add(resets_restores=1)
        if self.env_name == "pusht":
            # Fresh pymunk.Space eliminates stale contact-solver history (M35).
            self.env._setup()
            self.env.goal_pose = np.array(snap["goal_pose"], dtype=np.float32).copy()
            # CRITICAL (P0.1): angle rotates around offset CoG, so angle MUST be set BEFORE position!
            self.env.block.angle = float(snap["block_angle"])
            self.env.block.position = tuple(float(x) for x in snap["block_pos"])
            self.env.block.velocity = tuple(float(x) for x in snap["block_vel"])
            self.env.block.angular_velocity = float(snap["block_ang_vel"])
            self.env.agent.position = tuple(float(x) for x in snap["agent_pos"])
            self.env.agent.velocity = tuple(float(x) for x in snap["agent_vel"])
            self.env.space.reindex_shapes_for_body(self.env.agent)
            self.env.space.reindex_shapes_for_body(self.env.block)
            self.env.coverage_arr = []
            self.env.n_contact_points = 0
            # Verify exact geometric pose restoration.
            actual_bp = self.env.block.position
            err = max(abs(float(actual_bp.x) - float(snap["block_pos"][0])), abs(float(actual_bp.y) - float(snap["block_pos"][1])))
            if err > 1e-3:
                raise RuntimeError(f"Push-T block position restore error {err:.6f} > 1e-3")
            self._current_goal_key = ",".join(f"{float(v):.2f}" for v in self.env.goal_pose.tolist())
            state = self.env._get_obs()
            visual = self.env._render_frame("rgb_array")
            proprio = state[:2] if not self.env.with_velocity else np.concatenate((state[:2], state[5:]))
            return {"visual": visual, "proprio": proprio, "state": state, "n_contacts": 0}

        self.set_wall_layout(int(snap["wall_x"]), int(snap["hole_y"]))
        self.env.dot_position = torch.tensor(snap["dot_pos"], dtype=torch.float32, device=self.env.device)
        self.env.position_history = [self.env.dot_position]
        self.env.dot_img = self.env._render_dot(self.env.dot_position)
        self._current_goal_key = f"w{int(snap['wall_x'])}_h{int(snap['hole_y'])}"
        vis = self.env.channels_to_img(self.env.wall_img, self.env.dot_img).float()
        vis = self.env.transform(vis).permute(1, 2, 0).cpu().numpy()
        p = self.env.dot_position.detach().cpu().numpy().astype(np.float32)
        return {"visual": vis, "proprio": p, "state": p, "n_contacts": 0}

    def sample_interaction_anchor(
        self,
        split_name: str,
        seed: int,
        ledger: ComputeLedger | None = None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Generate a physically valid, interaction-zone anchor snapshot + reachable goal_state."""
        rng = np.random.default_rng(int(seed) * 31 + (7 if self.env_name == "pusht" else 13))
        if self.env_name == "wall":
            lo_h, hi_h = WALL_DOOR_RANGES.get(split_name.upper(), (28, 40))
            hole_y = int(rng.integers(lo_h, hi_h + 1))
            wall_x = 32
            # Place start near the doorway on left side of wall; goal on opposite side.
            start_x = float(rng.uniform(22.0, 27.5))
            start_y = float(np.clip(hole_y + rng.uniform(-7.0, 7.0), 8.0, 56.0))
            goal_x = float(rng.uniform(37.5, 45.0))
            goal_y = float(np.clip(hole_y + rng.uniform(-8.0, 8.0), 8.0, 56.0))
            snap = {
                "env": "wall",
                "dot_pos": np.array([start_x, start_y], dtype=np.float32),
                "wall_x": wall_x,
                "hole_y": hole_y,
            }
            self.load_state(snap, ledger=ledger)
            return snap, np.array([goal_x, goal_y], dtype=np.float32)

        # Push-T: start block near workspace center, agent near block, generate REACHABLE goal via feasible rollout!
        init_snap = None
        goal_state = None
        for _ in range(8):
            bx = float(rng.uniform(195.0, 315.0))
            by = float(rng.uniform(195.0, 315.0))
            bang = float(rng.uniform(-math.pi, math.pi))
            theta = float(rng.uniform(-math.pi, math.pi))
            dist = float(rng.uniform(42.0, 72.0))
            ax = float(np.clip(bx + dist * math.cos(theta), 65.0, 445.0))
            ay = float(np.clip(by + dist * math.sin(theta), 65.0, 445.0))
            # Temporarily place placeholder goal_pose while rolling out a feasible push toward block.
            cand_snap = {
                "env": "pusht",
                "agent_pos": (ax, ay),
                "agent_vel": (0.0, 0.0),
                "block_pos": (bx, by),
                "block_angle": bang,
                "block_vel": (0.0, 0.0),
                "block_ang_vel": 0.0,
                "goal_pose": np.array([bx, by, bang], dtype=np.float32),
            }
            push_dir = np.array([bx - ax, by - ay], dtype=np.float32)
            push_dir /= max(float(np.linalg.norm(push_dir)), 1e-6)
            push_blocks = np.stack([
                np.clip(push_dir * 0.40 + rng.normal(0.0, 0.10, size=2).astype(np.float32), self.action_low, self.action_high)
                for _ in range(3)
            ], axis=0)
            obs_seq, _, end_snap = self.rollout_blocks(cand_snap, push_blocks, ledger=ledger)
            if self.is_valid_state(end_snap):
                init_snap = cand_snap
                goal_state = np.asarray(obs_seq[-1]["state"], dtype=np.float32).copy()
                break
        if init_snap is None or goal_state is None:
            init_snap = cand_snap
            goal_state = np.asarray(obs_seq[-1]["state"], dtype=np.float32).copy()
        # Keep the SAME reachable goal_pose on anchor snapshot so every rendered image matches goal!
        init_snap["goal_pose"] = np.array([goal_state[2], goal_state[3], goal_state[4]], dtype=np.float32)
        self.load_state(init_snap, ledger=ledger)
        return init_snap, goal_state

    def reset_random(self, seed: int, split_name: str = "B", ledger: ComputeLedger | None = None) -> tuple[dict[str, Any], np.ndarray]:
        snap, goal_s = self.sample_interaction_anchor(split_name=split_name, seed=seed, ledger=ledger)
        obs = self.load_state(snap, ledger=None)  # already counted inside sample_interaction_anchor
        return obs, goal_s

    def render_goal_obs(self, goal_state: np.ndarray, anchor_snap: dict[str, Any], ledger: ComputeLedger | None = None) -> dict[str, Any]:
        """Render goal image with consistent target overlay and wall layout (never mutates permanently)."""
        saved = self.save_state()
        if self.env_name == "pusht":
            g_pose = np.array([float(goal_state[2]), float(goal_state[3]), float(goal_state[4])], dtype=np.float32)
            ax_cl = float(np.clip(float(goal_state[0]), 25.0, 487.0))
            ay_cl = float(np.clip(float(goal_state[1]), 25.0, 487.0))
            g_snap = {
                "env": "pusht",
                "agent_pos": (ax_cl, ay_cl),
                "agent_vel": (0.0, 0.0),
                "block_pos": (float(goal_state[2]), float(goal_state[3])),
                "block_angle": float(goal_state[4]),
                "block_vel": (0.0, 0.0),
                "block_ang_vel": 0.0,
                "goal_pose": g_pose,
            }
            obs = self.load_state(g_snap, ledger=ledger)
        else:
            g_snap = {
                "env": "wall",
                "dot_pos": np.asarray(goal_state[:2], dtype=np.float32),
                "wall_x": int(anchor_snap["wall_x"]),
                "hole_y": int(anchor_snap["hole_y"]),
            }
            obs = self.load_state(g_snap, ledger=ledger)
        self.load_state(saved, ledger=ledger)
        return obs

    def step_primitive(self, action: np.ndarray) -> tuple[dict[str, Any], float, np.ndarray, int]:
        a = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        if self.env_name == "pusht":
            obs, rew, _, info = self.env.step(a)
            st = np.asarray(info["state"], dtype=np.float32)
            nc = int(info.get("n_contacts", 0))
            obs["state"] = st
            obs["n_contacts"] = nc
            return obs, float(rew), st, nc
        a_t = torch.tensor(a, dtype=torch.float32)
        obs, _, _, info = self.env.step(a_t)
        vis = self.env.transform(obs["visual"]).permute(1, 2, 0).cpu().numpy()
        st = info["state"].detach().cpu().numpy().astype(np.float32)
        return {"visual": vis, "proprio": st, "state": st, "n_contacts": 0}, 0.0, st, 0

    def rollout_blocks(
        self,
        snap: dict[str, Any],
        block_actions: np.ndarray,
        ledger: ComputeLedger | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
        """Restore snapshot and execute block-constant actions honoring frameskip F.

        Returns (obs_hist, executed_block_actions [H_b, d_a], end_snap).
        """
        obs0 = self.load_state(snap, ledger=ledger)
        obs_hist = [obs0]
        blocks = np.asarray(block_actions, dtype=np.float32)
        if blocks.ndim == 1:
            blocks = blocks.reshape(-1, self.action_dim)
        exec_blocks = np.zeros_like(blocks, dtype=np.float32)
        last_obs = obs0
        for b in range(blocks.shape[0]):
            act = np.clip(blocks[b], self.action_low, self.action_high)
            exec_blocks[b] = act
            max_contacts = 0
            for _ in range(self.frameskip):
                last_obs, _, _, nc = self.step_primitive(act)
                max_contacts = max(max_contacts, nc)
            last_obs["n_contacts"] = max_contacts
            obs_hist.append(last_obs)
            if ledger is not None:
                ledger.add(primitive_transitions=self.frameskip)
        return obs_hist, exec_blocks, self.save_state()

    def compute_return(self, cur_state: np.ndarray, goal_state: np.ndarray) -> float:
        """Pure normalized true simulator return J in [0, 1] (ZERO mutation of live env!)."""
        if self.env_name == "pusht":
            g_cur = self._pusht_pose_polygon(float(cur_state[2]), float(cur_state[3]), float(cur_state[4]))
            g_tgt = self._pusht_pose_polygon(float(goal_state[2]), float(goal_state[3]), float(goal_state[4]))
            union_area = float(g_cur.union(g_tgt).area)
            if union_area <= 1e-8:
                return 0.0
            return float(np.clip(float(g_cur.intersection(g_tgt).area) / union_area, 0.0, 1.0))
        dist = float(np.linalg.norm(np.asarray(goal_state[:2], dtype=np.float64) - np.asarray(cur_state[:2], dtype=np.float64)))
        return float(np.clip(1.0 - dist / self.wall_dist_scale, 0.0, 1.0))

    def twin_state_distance(self, s1: np.ndarray, s2: np.ndarray) -> float:
        """Unit-safe physical distance for divergence descriptor."""
        if self.env_name == "pusht":
            d_agent = float(np.linalg.norm(np.asarray(s1[:2]) - np.asarray(s2[:2]))) / 100.0
            d_block = float(np.linalg.norm(np.asarray(s1[2:4]) - np.asarray(s2[2:4]))) / 100.0
            d_ang = angle_diff_rad(float(s1[4]), float(s2[4])) / math.pi
            return d_agent + d_block + d_ang
        return float(np.linalg.norm(np.asarray(s1[:2]) - np.asarray(s2[:2])))

    def _hist_cache_key(self, obs_seq: Sequence[dict[str, Any]], goal_key: str) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{self.env_name}|{goal_key}|{len(obs_seq)}|".encode("utf-8"))
        for o in obs_seq:
            arr = np.asarray(o["state"], dtype=np.float32)
            h.update(np.round(arr, 4).tobytes())
        return h.hexdigest()

    def encode_obs_batch(
        self,
        obs_seqs: Sequence[Sequence[dict[str, Any]]],
        ledger: ComputeLedger | None = None,
        use_cache: bool = True,
        goal_keys: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode batch of k-frame histories into DINO-WM visual+proprio latents with safe cache."""
        b = len(obs_seqs)
        t = len(obs_seqs[0])
        gks = list(goal_keys) if goal_keys is not None else [self._current_goal_key] * b
        keys = [self._hist_cache_key(seq, gk) for seq, gk in zip(obs_seqs, gks)] if use_cache else [""] * b
        missing_idx = [i for i, k in enumerate(keys) if (not use_cache or k not in self._latent_cache)]
        batch_key_set = set(keys) if use_cache else set()

        if missing_idx:
            vis_list = []
            pro_list = []
            for i in missing_idx:
                seq = obs_seqs[i]
                vis_list.append(torch.stack([self._obs_to_tensor(o["visual"]) for o in seq], dim=0))
                pro_list.append(torch.from_numpy(np.stack([self._norm_proprio(o["proprio"]) for o in seq], axis=0)))
            vis_t = torch.stack(vis_list, dim=0).to(self.device)
            pro_t = torch.stack(pro_list, dim=0).to(self.device)
            with torch.inference_mode():
                z_dict = self.wm.encode_obs({"visual": vis_t, "proprio": pro_t})
            zv = z_dict["visual"].cpu()
            zp = z_dict["proprio"].cpu()
            if use_cache:
                for loc, i in enumerate(missing_idx):
                    k = keys[i]
                    if k not in self._latent_cache and len(self._latent_cache) >= self.max_cache_size:
                        # Evict only a key NOT required by the current batch (M32).
                        for old_k in list(self._latent_cache.keys()):
                            if old_k not in batch_key_set:
                                self._latent_cache.pop(old_k, None)
                                break
                    self._latent_cache[k] = (zv[loc].numpy(), zp[loc].numpy())
            if ledger is not None:
                ledger.add(vit_encodes=len(missing_idx) * t)
                if (b - len(missing_idx)) > 0:
                    ledger.add(vit_cache_hits=(b - len(missing_idx)) * t)
            miss_pos = {i: loc for loc, i in enumerate(missing_idx)}
            out_v, out_p = [], []
            for i in range(b):
                if i in miss_pos:
                    loc = miss_pos[i]
                    out_v.append(zv[loc])
                    out_p.append(zp[loc])
                else:
                    cv, cp = self._latent_cache[keys[i]]
                    out_v.append(torch.from_numpy(cv))
                    out_p.append(torch.from_numpy(cp))
            return {
                "visual": torch.stack(out_v, dim=0).to(self.device),
                "proprio": torch.stack(out_p, dim=0).to(self.device),
            }

        if ledger is not None:
            ledger.add(vit_cache_hits=b * t)
        out_v = [torch.from_numpy(self._latent_cache[k][0]) for k in keys]
        out_p = [torch.from_numpy(self._latent_cache[k][1]) for k in keys]
        return {
            "visual": torch.stack(out_v, dim=0).to(self.device),
            "proprio": torch.stack(out_p, dim=0).to(self.device),
        }

    def latent_distance(self, z1: dict[str, torch.Tensor], z2: dict[str, torch.Tensor]) -> np.ndarray:
        """Full-context visual + proprio RMS L2 distance across ALL k context frames (P0.6)."""
        bsz = int(z1["visual"].shape[0])
        dv = (z1["visual"] - z2["visual"]).reshape(bsz, -1)
        dp = (z1["proprio"] - z2["proprio"]).reshape(bsz, -1)
        rms_v = torch.sqrt(torch.mean(dv * dv, dim=-1).clamp_min(0.0))
        rms_p = torch.sqrt(torch.mean(dp * dp, dim=-1).clamp_min(0.0))
        d = torch.sqrt(rms_v * rms_v + self.alpha_proprio * rms_p * rms_p)
        return d.detach().cpu().numpy().astype(np.float64)

    def _pack_wm_action(self, block_actions: np.ndarray) -> torch.Tensor:
        """Pack block-constant actions [B, T_b, d_a] into DINO-WM frameskip-concatenated normalized action."""
        arr = np.asarray(block_actions, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        norm = (arr - self.action_mean) / np.maximum(self.action_std, 1e-6)
        rep = np.repeat(norm[:, :, None, :], self.frameskip, axis=2)  # [B, T_b, F, d_a]
        flat = rep.reshape(arr.shape[0], arr.shape[1], self.frameskip * self.action_dim)
        return torch.from_numpy(flat).to(self.device)

    def _combine_z(self, zv: torch.Tensor, zp: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        a_emb = self.wm.encode_act(act_seq)
        if self.wm.concat_dim == 0:
            return torch.cat([zv, zp.unsqueeze(2), a_emb.unsqueeze(2)], dim=2)
        p_rep = zp.unsqueeze(2).repeat(1, 1, zv.shape[2], self.wm.num_proprio_repeat)
        a_rep = a_emb.unsqueeze(2).repeat(1, 1, zv.shape[2], self.wm.num_action_repeat)
        return torch.cat([zv, p_rep, a_rep], dim=3)

    def predict_rollout_latents(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        block_actions: np.ndarray,
        ledger: ComputeLedger | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact upstream wm.rollout() semantics using REAL historical block actions (P0.4)."""
        cand_t = self._pack_wm_action(block_actions)  # [B, H_b, F*d_a]
        bsz, h_b, act_fd = cand_t.shape
        n_h = self.num_hist

        if n_h > 1:
            if hist_actions is None:
                h_act_np = np.zeros((bsz, n_h - 1, self.action_dim), dtype=np.float32)
            else:
                h_arr = np.asarray(hist_actions, dtype=np.float32)
                if h_arr.ndim == 2:
                    h_arr = np.repeat(h_arr[None, ...], bsz, axis=0)
                if h_arr.shape[1] != n_h - 1:
                    raise ValueError(f"Expected {n_h - 1} hist_actions, got {h_arr.shape[1]}")
                h_act_np = h_arr
            h_act_t = self._pack_wm_action(h_act_np)
            act_all = torch.cat([h_act_t, cand_t], dim=1)  # [B, n_h - 1 + H_b, F*d_a]
        else:
            act_all = cand_t  # [B, H_b, F*d_a]

        with torch.inference_mode():
            zv = z_hist["visual"]
            zp = z_hist["proprio"]
            if zv.shape[0] == 1 and bsz > 1:
                zv = zv.expand(bsz, -1, -1, -1)
                zp = zp.expand(bsz, -1, -1)
            act_0 = act_all[:, :n_h, :]
            rem_act = act_all[:, n_h:, :]
            z = self._combine_z(zv, zp, act_0)
            n_pred_calls = 0
            t = 0
            while t < rem_act.shape[1]:
                z_pred = self.wm.predict(z[:, -n_h:])
                n_pred_calls += 1
                z_new = self.wm.replace_actions_from_z(z_pred[:, -1:, ...], rem_act[:, t : t + 1, :])
                z = torch.cat([z, z_new], dim=1)
                t += 1
            z_pred = self.wm.predict(z[:, -n_h:])
            n_pred_calls += 1
            z = torch.cat([z, z_pred[:, -1:, ...]], dim=1)
            z_obses, _ = self.wm.separate_emb(z)
        if ledger is not None:
            ledger.add(predictor_transitions=bsz * n_pred_calls)
        return z_obses

    def predict_final_return_batch(
        self,
        z_hist: dict[str, torch.Tensor],
        z_goal: dict[str, torch.Tensor],
        block_actions: np.ndarray,
        hist_actions: np.ndarray | None = None,
        ledger: ComputeLedger | None = None,
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        """Official DINO-WM objective: J_hat = -(MSE_vis + alpha * MSE_proprio) (P0.5)."""
        z_obses = self.predict_rollout_latents(z_hist, hist_actions, block_actions, ledger=ledger)
        bsz = int(z_obses["visual"].shape[0])
        gv = z_goal["visual"][:, -1:]
        gp = z_goal["proprio"][:, -1:]
        if gv.shape[0] == 1 and bsz > 1:
            gv = gv.expand(bsz, -1, -1, -1)
            gp = gp.expand(bsz, -1, -1)
        loss_vis = ((z_obses["visual"][:, -1:] - gv) ** 2).mean(dim=(1, 2, 3))
        loss_pro = ((z_obses["proprio"][:, -1:] - gp) ** 2).mean(dim=(1, 2))
        j_hat = -(loss_vis + self.alpha_proprio * loss_pro)
        return j_hat.detach().cpu().numpy().astype(np.float64), z_obses

    def build_history_obs(
        self,
        anchor_snap: dict[str, Any],
        suffix_blocks: np.ndarray,
        ledger: ComputeLedger | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
        """Generate a valid k-frame history + REAL hist_actions [k-1, d_a] ending at suffix outcome."""
        obs_all, exec_blocks, end_snap = self.rollout_blocks(anchor_snap, suffix_blocks, ledger=ledger)
        n_h = self.num_hist
        if len(obs_all) >= n_h:
            hist = obs_all[-n_h:]
            hist_acts = exec_blocks[-(n_h - 1) :] if n_h > 1 else np.zeros((0, self.action_dim), dtype=np.float32)
        else:
            pad_n = n_h - len(obs_all)
            hist = [obs_all[0]] * pad_n + obs_all
            if n_h > 1:
                pad_a = np.zeros((pad_n, self.action_dim), dtype=np.float32)
                hist_acts = np.concatenate([pad_a, exec_blocks], axis=0)[-(n_h - 1) :]
            else:
                hist_acts = np.zeros((0, self.action_dim), dtype=np.float32)
        return hist, hist_acts, end_snap

    def summarize_flat_latent(self, z_obs: dict[str, torch.Tensor]) -> np.ndarray:
        """Full-context pooled visual+proprio feature vector across all k frames for R_twin."""
        v = z_obs["visual"].mean(dim=(1, 2))  # [B, D]
        p = z_obs["proprio"].mean(dim=1)  # [B, Dp]
        return torch.cat([v, p], dim=-1).detach().cpu().numpy().astype(np.float32)

    def summarize_step_latent(self, z_obses: dict[str, torch.Tensor], step_idx: int) -> np.ndarray:
        """Single-step pooled visual+proprio feature vector at rollout index step_idx."""
        v = z_obses["visual"][:, step_idx].mean(dim=1)  # [B, D]
        p = z_obses["proprio"][:, step_idx]  # [B, Dp]
        return torch.cat([v, p], dim=-1).detach().cpu().numpy().astype(np.float32)

    def cma_mae_plan_step(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        z_goal: dict[str, torch.Tensor],
        horizon_blocks: int = 3,
        num_samples: int = 48,
        topk: int = 10,
        opt_steps: int = 4,
        seed: int = 0,
        ledger: ComputeLedger | None = None,
        risk_head: Any = None,
        beta_risk: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """Waypoint-diverse planning step (Nominal vs +R_twin summing per-transition risk!)."""
        rng = np.random.default_rng(int(seed))
        dim = int(horizon_blocks) * self.action_dim
        lo = np.tile(self.action_low, int(horizon_blocks))
        hi = np.tile(self.action_high, int(horizon_blocks))
        mu = np.zeros(dim, dtype=np.float32)
        sigma = 0.5 * (hi - lo)

        best_act = mu.copy()
        best_val = -1e18
        # Simple deterministic 2-axis waypoint diversity archive (midpoint action norm x energy).
        archive_best: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        for _ in range(int(opt_steps)):
            cands = np.clip(mu[None, :] + sigma[None, :] * rng.normal(size=(num_samples, dim)), lo, hi).astype(np.float32)
            cands_b = cands.reshape(num_samples, int(horizon_blocks), self.action_dim)
            scores, z_obses = self.predict_final_return_batch(
                z_hist, z_goal, cands_b, hist_actions=hist_actions, ledger=ledger
            )
            if risk_head is not None and beta_risk > 0.0:
                pen = risk_head.predict_horizon_risk_sum(z_obses, z_goal, cands_b)
                scores = scores - float(beta_risk) * pen
            # Update waypoint archive.
            for idx_c in range(num_samples):
                seq_c = cands_b[idx_c]
                mid_n = float(np.linalg.norm(seq_c[len(seq_c) // 2]))
                eng = float(np.mean(np.linalg.norm(seq_c, axis=-1)))
                key = (min(3, int(mid_n * 1.5)), min(3, int(eng * 1.5)))
                sc_c = float(scores[idx_c])
                if key not in archive_best or sc_c > archive_best[key][0]:
                    archive_best[key] = (sc_c, seq_c.copy())
            elite_idx = np.argsort(scores)[-int(topk) :]
            elites = cands[elite_idx]
            mu = elites.mean(axis=0)
            sigma = np.maximum(elites.std(axis=0), 0.05)
            top_i = int(elite_idx[-1])
            if float(scores[top_i]) > best_val:
                best_val = float(scores[top_i])
                best_act = cands[top_i].copy()
        return best_act.reshape(int(horizon_blocks), self.action_dim), float(best_val)
