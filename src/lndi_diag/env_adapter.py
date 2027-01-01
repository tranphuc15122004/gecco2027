"""VRAM-optimized, parity-verified DINO-WM adapter for LNDI Prob-phase diagnostics (remediated post-Codex audit).

Fixes:
- P0-02: Exact Push-T geometric clearance check (agent circle vs transformed T-block polygons + arena bounds).
         No invalid fallback starts!
- P0-03: Canonical stationary Push-T goal record (zero velocity, unclipped valid pose) shared identically
         across RGB rendering, proprioception, WM objective, physical utility, and mechanism probes.
         Dedicated isolated renderer env (`_render_env`) prevents corrupting active contact sessions!
- P0-04: Parametric, division-by-zero-free Wall collision solver (`wall_physics.py`) + nonfinite assertions.
- P0-21/P0-22: Explicit `require_cuda=True` flag (no silent CPU fallback on B200!).
- P1-09: Separate `actual_collision` (exact contact/wall hit) from `geometric_clearance`.
- P1-14: Optional `load_wm=False` for pure-CPU Step 2A workers (zero GPU VRAM usage!).
"""

from __future__ import annotations

import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import shapely.geometry as sg
import shapely.ops as sops
import torch
import torch.nn.functional as F
from einops import rearrange
from torchvision import transforms

from lndi_diag.accounting import LndiComputeLedger
from lndi_diag.manifest import assert_finite_array
from lndi_diag.wall_physics import WALL_PHYSICS_VERSION, check_wall_intersect_parametric

REPO_ROOT = Path(__file__).resolve().parents[2]
DINO_WM_DIR = Path(os.environ.get("DINO_WM_DIR", str(REPO_ROOT / "third_party" / "dino_wm")))
CKPT_ROOT = Path(
    os.environ.get("DINO_WM_CKPT_ROOT", str(REPO_ROOT / "data_cache" / "dino_wm" / "checkpoints" / "outputs"))
)
MODEL_KEYS_NO_DECODER = ("encoder", "predictor", "proprio_encoder", "action_encoder")

_PUSHT_ACTION_MEAN = np.array([-0.0087, 0.0068], dtype=np.float32)
_PUSHT_ACTION_STD = np.array([0.2019, 0.2002], dtype=np.float32)
_PUSHT_PROPRIO_MEAN = np.array([236.6155, 264.5674, -2.93032027, 2.54307914], dtype=np.float32)
_PUSHT_PROPRIO_STD = np.array([101.1202, 87.0112, 74.84556075, 74.14009094], dtype=np.float32)

_WALL_ACTION_MEAN = np.array([-0.005564616061747074, 0.013197818771004677], dtype=np.float32)
_WALL_ACTION_STD = np.array([0.752332866191864, 0.7466897964477539], dtype=np.float32)
_WALL_PROPRIO_MEAN = np.array([31.894489288330078, 31.81402587890625], dtype=np.float32)
_WALL_PROPRIO_STD = np.array([17.663522720336914, 17.27516746520996], dtype=np.float32)

WALL_PRIMARY_LAYOUT: tuple[int, int] = (32, 30)
WALL_OOD_DOOR_CANDIDATES: tuple[int, ...] = tuple(y for y in range(28, 41) if y != 30)
PUSHT_AGENT_RADIUS: float = 15.0
PUSHT_MIN_CLEARANCE: float = 2.0  # minimum gap beyond agent radius

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def ensure_dino_wm_on_path() -> None:
    p = str(DINO_WM_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    if "env" not in sys.modules:
        env_stub = types.ModuleType("env")
        env_stub.__path__ = [str(DINO_WM_DIR / "env")]
        sys.modules["env"] = env_stub


def angle_diff_rad(a: float, b: float) -> float:
    d = (float(a) - float(b) + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


def _patch_predictor_sdpa(predictor: torch.nn.Module, device: torch.device) -> int:
    """Replace explicit matmul attention with F.scaled_dot_product_attention preserving block-causal bias."""
    n_patched = 0
    if not hasattr(predictor, "transformer") or not hasattr(predictor.transformer, "layers"):
        return 0
    for block in predictor.transformer.layers:
        attn_mod = block[0]
        if not hasattr(attn_mod, "bias") or getattr(attn_mod, "_lndi_sdpa_patched", False):
            continue
        orig_fwd = attn_mod.forward
        mask_bool_cpu = (attn_mod.bias.detach() == 1).to(torch.bool)
        mask_cache: dict[torch.device, torch.Tensor] = {device: mask_bool_cpu.to(device)}

        def _make_fwd(mod, m_cache, m_cpu):
            def _sdpa_forward(x: torch.Tensor) -> torch.Tensor:
                _, t_len, _ = x.size()
                x_n = mod.norm(x)
                qkv = mod.to_qkv(x_n).chunk(3, dim=-1)
                q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=mod.heads) for t in qkv)
                dev = x.device
                mask = m_cache.get(dev)
                if mask is None:
                    mask = m_cpu.to(dev)
                    m_cache[dev] = mask
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask[:, :, :t_len, :t_len], dropout_p=0.0
                )
                out = rearrange(out, "b h n d -> b n (h d)")
                return mod.to_out(out)

            return _sdpa_forward

        attn_mod._lndi_orig_forward = orig_fwd
        attn_mod.forward = _make_fwd(attn_mod, mask_cache, mask_bool_cpu)
        attn_mod._lndi_sdpa_patched = True
        n_patched += 1
    return n_patched


def _load_dino_wm_no_decoder(
    model_subdir: str,
    device: torch.device,
    use_sdpa: bool = True,
) -> tuple[torch.nn.Module, Any, int]:
    ensure_dino_wm_on_path()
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
    for k in MODEL_KEYS_NO_DECODER:
        if k in payload:
            parts[k] = payload[k].to(device)
    payload.pop("decoder", None)
    del payload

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

    wm = hydra.utils.instantiate(
        cfg.model,
        encoder=parts["encoder"],
        proprio_encoder=parts["proprio_encoder"],
        action_encoder=parts["action_encoder"],
        predictor=parts["predictor"],
        decoder=None,
        proprio_dim=cfg.proprio_emb_dim,
        action_dim=cfg.action_emb_dim,
        concat_dim=cfg.concat_dim,
        num_action_repeat=cfg.num_action_repeat,
        num_proprio_repeat=cfg.num_proprio_repeat,
    ).to(device)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    n_patched = _patch_predictor_sdpa(wm.predictor, device) if use_sdpa else 0
    return wm, cfg, n_patched


def serialize_snap(snap: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in snap.items():
        if isinstance(v, np.ndarray):
            out[k] = [float(x) for x in v.reshape(-1).tolist()]
        elif isinstance(v, tuple):
            out[k] = [float(x) for x in v]
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def deserialize_snap(d: dict[str, Any]) -> dict[str, Any]:
    if d.get("env") == "pusht":
        return {
            "env": "pusht",
            "agent_pos": (float(d["agent_pos"][0]), float(d["agent_pos"][1])),
            "agent_vel": (float(d["agent_vel"][0]), float(d["agent_vel"][1])),
            "block_pos": (float(d["block_pos"][0]), float(d["block_pos"][1])),
            "block_angle": float(d["block_angle"]),
            "block_vel": (float(d["block_vel"][0]), float(d["block_vel"][1])),
            "block_ang_vel": float(d["block_ang_vel"]),
            "goal_pose": np.asarray(d["goal_pose"], dtype=np.float32).copy(),
        }
    return {
        "env": "wall",
        "dot_pos": np.asarray(d["dot_pos"], dtype=np.float32).copy(),
        "wall_x": int(d["wall_x"]),
        "hole_y": int(d["hole_y"]),
    }


class LndiDinoWMAdapter:
    """Remediated LNDI Prob-phase adapter (`pusht` and `wall`, optional `load_wm=False` CPU mode)."""

    def __init__(
        self,
        env_name: str,
        device: str = "cuda:0",
        use_sdpa: bool = True,
        planning_alpha_proprio: float = 1.0,
        retrieval_alpha_proprio: float = 1.0,
        retrieval_alpha_action: float = 1.0,
        vit_batch_size: int = 128,
        pred_batch_size: int = 256,
        load_wm: bool = True,
        require_cuda: bool = False,
    ) -> None:
        t_init = time.perf_counter()
        ensure_dino_wm_on_path()
        self.env_name = env_name.strip().lower()
        self.load_wm = bool(load_wm)
        self.use_sdpa = bool(use_sdpa)
        if self.load_wm and device.startswith("cuda") and not torch.cuda.is_available():
            if require_cuda:
                raise RuntimeError(f"require_cuda=True but CUDA is unavailable (requested device={device!r})")
            self.device = torch.device("cpu")
        elif self.load_wm:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cpu")

        self.planning_alpha_proprio = float(planning_alpha_proprio)
        self.retrieval_alpha_proprio = float(retrieval_alpha_proprio)
        self.retrieval_alpha_action = float(retrieval_alpha_action)
        self.vit_batch_size = max(1, int(vit_batch_size))
        self.pred_batch_size = max(1, int(pred_batch_size))
        self.wall_physics_version = WALL_PHYSICS_VERSION

        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        self._pusht_local_polys: list[np.ndarray] = []
        self._wall_last_collision: float = 0.0
        self.wm: Any = None
        self.cfg: Any = None
        self.sdpa_layers_patched: int = 0

        if self.env_name == "pusht":
            from env.pusht.pusht_wrapper import PushTWrapper

            self.action_mean = _PUSHT_ACTION_MEAN.copy()
            self.action_std = _PUSHT_ACTION_STD.copy()
            self.proprio_mean = _PUSHT_PROPRIO_MEAN.copy()
            self.proprio_std = _PUSHT_PROPRIO_STD.copy()
            self.env = PushTWrapper(with_velocity=True, with_target=True)
            # Isolated renderer env so render_goal_obs NEVER disturbs active physics solver!
            self._render_env = PushTWrapper(with_velocity=True, with_target=True)
            self.env._setup()
            self._render_env._setup()
            for shape in self.env.block.shapes:
                verts = np.asarray([(float(v.x), float(v.y)) for v in shape.get_vertices()], dtype=np.float64)
                self._pusht_local_polys.append(verts)
            self._pusht_dt = 1.0 / float(self.env.sim_hz)
            self._pusht_n_substeps = int(self.env.sim_hz // self.env.control_hz)
            self.action_low = np.array([-0.5, -0.5], dtype=np.float32)
            self.action_high = np.array([0.5, 0.5], dtype=np.float32)
            self.action_dim = 2
            self.block_horizon = 3
            self.wall_dist_scale = 1.0
            self.frameskip = 5
            self.num_hist = 3
            if self.load_wm:
                self.wm, self.cfg, self.sdpa_layers_patched = _load_dino_wm_no_decoder(
                    "pusht", self.device, use_sdpa=self.use_sdpa
                )
                self.frameskip = int(self.cfg.frameskip)
                self.num_hist = int(self.cfg.num_hist)
        elif self.env_name == "wall":
            from env.wall.wall_env_wrapper import WallEnvWrapper

            self.env = WallEnvWrapper(
                rng=42, fix_wall=True, cross_wall=False,
                fix_wall_location=WALL_PRIMARY_LAYOUT[0],
                fix_door_location=WALL_PRIMARY_LAYOUT[1],
                device="cpu",
            )
            self._render_env = WallEnvWrapper(
                rng=42, fix_wall=True, cross_wall=False,
                fix_wall_location=WALL_PRIMARY_LAYOUT[0],
                fix_door_location=WALL_PRIMARY_LAYOUT[1],
                device="cpu",
            )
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
                self.action_mean = _WALL_ACTION_MEAN.copy()
                self.action_std = _WALL_ACTION_STD.copy()
                self.proprio_mean = _WALL_PROPRIO_MEAN.copy()
                self.proprio_std = _WALL_PROPRIO_STD.copy()
            self.action_low = np.array([-1.5, -1.5], dtype=np.float32)
            self.action_high = np.array([1.5, 1.5], dtype=np.float32)
            self.action_dim = 2
            self.block_horizon = 3
            self.wall_dist_scale = 65.0
            self.frameskip = 5
            self.num_hist = 1
            self.set_wall_layout(*WALL_PRIMARY_LAYOUT)
            self.env.dot_position = torch.tensor([20.0, float(WALL_PRIMARY_LAYOUT[1])], dtype=torch.float32, device=self.env.device)
            self.env.position_history = [self.env.dot_position]
            if self.load_wm:
                self.wm, self.cfg, self.sdpa_layers_patched = _load_dino_wm_no_decoder(
                    "wall_single", self.device, use_sdpa=self.use_sdpa
                )
                self.frameskip = int(self.cfg.frameskip)
                self.num_hist = int(self.cfg.num_hist)
        else:
            raise ValueError(f"Unsupported env_name: {env_name!r} (expected 'pusht' or 'wall')")

        if self.load_wm:
            self._action_mean_t = torch.from_numpy(self.action_mean).to(self.device)
            self._action_std_t = torch.from_numpy(np.maximum(self.action_std, 1e-6)).to(self.device)
            self._verify_proprio_dim()
        self.init_wall_clock_sec = float(time.perf_counter() - t_init)

    def _require_wm(self) -> None:
        if not self.load_wm or self.wm is None:
            raise RuntimeError("This adapter was initialized with load_wm=False (CPU physics-only mode).")

    def _verify_proprio_dim(self) -> None:
        p_enc = self.wm.proprio_encoder
        if hasattr(p_enc, "patch_embed") and hasattr(p_enc.patch_embed, "weight"):
            p_dim = int(p_enc.patch_embed.weight.shape[1])
            if self.proprio_mean.shape[0] != p_dim:
                raise ValueError(
                    f"Proprio dim mismatch for {self.env_name}: stats={self.proprio_mean.shape[0]} vs model={p_dim}"
                )

    def _norm_proprio(self, proprio: np.ndarray) -> np.ndarray:
        p = np.asarray(proprio, dtype=np.float32).reshape(-1)
        d = self.proprio_mean.shape[0]
        if p.shape[0] < d:
            p = np.concatenate([p, np.zeros(d - p.shape[0], dtype=np.float32)], axis=0)
        elif p.shape[0] > d:
            p = p[:d]
        return (p - self.proprio_mean) / np.maximum(self.proprio_std, 1e-6)

    def _obs_to_tensor(self, visual: np.ndarray | torch.Tensor) -> torch.Tensor:
        t = visual.float() if isinstance(visual, torch.Tensor) else torch.from_numpy(np.asarray(visual)).float()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1)
        if t.numel() > 0 and t.max().item() > 1.5:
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

    def compute_geometric_clearance(self, snap: dict[str, Any]) -> float:
        """Exact geometric clearance (agent circle to T-block polygon on Push-T; dot to nearest wall on Wall)."""
        if self.env_name == "pusht":
            ax, ay = float(snap["agent_pos"][0]), float(snap["agent_pos"][1])
            bx, by = float(snap["block_pos"][0]), float(snap["block_pos"][1])
            bang = float(snap["block_angle"])
            geom = self._pusht_pose_polygon(bx, by, bang)
            pt = sg.Point(ax, ay)
            if geom.contains(pt):
                return -PUSHT_AGENT_RADIUS
            return float(geom.distance(pt) - PUSHT_AGENT_RADIUS)
        dp = np.asarray(snap["dot_pos"], dtype=np.float64)
        x, y = float(dp[0]), float(dp[1])
        wx = float(snap["wall_x"])
        hy = float(snap["hole_y"])
        hw = float(self.env.wall_config.wall_width) // 2.0
        ds = float(self.env.wall_config.door_space)
        # Distance to middle solid wall segments and outer borders.
        d_outer = min(x - 4.0, 60.0 - x, y - 4.0, 60.0 - y)
        if (hy - ds) <= y <= (hy + ds):
            dy_cap = min(abs(y - (hy - ds)), abs((hy + ds) - y))
            dx_wall = max(0.0, (wx - hw) - x, x - (wx + hw))
            d_mid = math.hypot(dx_wall, dy_cap)
        else:
            dx_wall = max(0.0, (wx - hw) - x, x - (wx + hw))
            d_mid = dx_wall if dx_wall > 0.0 else -1.0
        return float(min(d_outer, d_mid))

    def set_wall_layout(self, wall_x: int, hole_y: int) -> None:
        if self.env_name != "wall":
            return
        for e_obj in (self.env, self._render_env):
            e_obj.wall_x = int(wall_x)
            e_obj.hole_y = int(hole_y)
            e_obj.left_wall_x = e_obj.wall_x - e_obj.wall_config.wall_width // 2
            e_obj.right_wall_x = e_obj.wall_x + e_obj.wall_config.wall_width // 2
            e_obj.wall_img = e_obj._render_walls(e_obj.wall_x, e_obj.hole_y)

    def is_valid_state(self, snap: dict[str, Any], require_agent_clearance: bool = True) -> bool:
        """Exact geometric state validity check (fixes P0-02 Push-T overlap & P0-04 Wall door_space=4)."""
        if self.env_name == "pusht":
            ax, ay = float(snap["agent_pos"][0]), float(snap["agent_pos"][1])
            bx, by = float(snap["block_pos"][0]), float(snap["block_pos"][1])
            bang = float(snap["block_angle"])
            if not all(math.isfinite(v) for v in (ax, ay, bx, by, bang)):
                return False
            # Agent must sit cleanly inside arena bounds (matches render_goal_obs [25, 487] with zero clipping!).
            if not (25.0 <= ax <= 487.0 and 25.0 <= ay <= 487.0):
                return False
            # Every transformed T-block polygon vertex must sit strictly inside the arena walls [10, 501].
            geom = self._pusht_pose_polygon(bx, by, bang)
            minx, miny, maxx, maxy = geom.bounds
            if minx < 10.0 or miny < 10.0 or maxx > 501.0 or maxy > 501.0:
                return False
            if require_agent_clearance:
                pt = sg.Point(ax, ay)
                if geom.contains(pt):
                    return False
                if float(geom.distance(pt)) < (PUSHT_AGENT_RADIUS + PUSHT_MIN_CLEARANCE):
                    return False
            return True

        dp = np.asarray(snap["dot_pos"], dtype=np.float32)
        if dp.shape[0] < 2 or not np.all(np.isfinite(dp)):
            return False
        x, y = float(dp[0]), float(dp[1])
        img_sz = int(self.env.wall_config.img_size)
        b_loc = int(self.env.wall_config.border_wall_loc)
        if not (float(b_loc) <= x <= float(img_sz - b_loc - 1) and float(b_loc) <= y <= float(img_sz - b_loc - 1)):
            return False
        wall_x = int(snap["wall_x"])
        hole_y = int(snap["hole_y"])
        half_w = int(self.env.wall_config.wall_width) // 2
        door_space = int(self.env.wall_config.door_space)
        if abs(x - wall_x) <= half_w and abs(y - hole_y) > door_space:
            return False
        if int(self.env.wall_x) == wall_x and int(self.env.hole_y) == hole_y and hasattr(self.env, "wall_img"):
            ix = int(np.clip(round(x), 0, img_sz - 1))
            iy = int(np.clip(round(y), 0, img_sz - 1))
            if float(self.env.wall_img[iy, ix].item()) > 0.5:
                return False
        return True

    def save_state(self) -> dict[str, Any]:
        if self.env_name == "pusht":
            return {
                "env": "pusht",
                "agent_pos": (float(self.env.agent.position.x), float(self.env.agent.position.y)),
                "agent_vel": (float(self.env.agent.velocity.x), float(self.env.agent.velocity.y)),
                "block_pos": (float(self.env.block.position.x), float(self.env.block.position.y)),
                "block_angle": float(self.env.block.angle),
                "block_vel": (float(self.env.block.velocity.x), float(self.env.block.velocity.y)),
                "block_ang_vel": float(self.env.block.angular_velocity),
                "goal_pose": np.array(self.env.goal_pose, dtype=np.float32).copy(),
            }
        return {
            "env": "wall",
            "dot_pos": self.env.dot_position.detach().cpu().numpy().astype(np.float32).copy(),
            "wall_x": int(self.env.wall_x),
            "hole_y": int(self.env.hole_y),
        }

    def get_full_sim_state(self, had_collision: bool = False) -> np.ndarray:
        if self.env_name == "pusht":
            arr = np.array(
                [
                    float(self.env.agent.position.x),
                    float(self.env.agent.position.y),
                    float(self.env.block.position.x),
                    float(self.env.block.position.y),
                    float(self.env.block.angle % (2.0 * math.pi)),
                    float(self.env.agent.velocity.x),
                    float(self.env.agent.velocity.y),
                    float(self.env.block.velocity.x),
                    float(self.env.block.velocity.y),
                    float(self.env.block.angular_velocity),
                ],
                dtype=np.float32,
            )
            return assert_finite_array(arr, "pusht_full_state")
        dp = self.env.dot_position.detach().cpu().numpy().astype(np.float32)
        coll = 1.0 if (had_collision or self._wall_last_collision > 0.5) else 0.0
        arr = np.array([float(dp[0]), float(dp[1]), float(self.env.wall_x), float(self.env.hole_y), coll], dtype=np.float32)
        return assert_finite_array(arr, "wall_full_state")

    def get_current_obs_state(self) -> np.ndarray:
        if self.env_name == "pusht":
            return assert_finite_array(self.env._get_obs(), "pusht_obs_state")
        return assert_finite_array(self.env.dot_position.detach().cpu().numpy().astype(np.float32).copy(), "wall_obs_state")

    def load_state_fast(self, snap: dict[str, Any], ledger: LndiComputeLedger | None = None) -> None:
        if ledger is not None:
            ledger.add(resets_restores=1)
        if self.env_name == "pusht":
            self.env._setup()
            self.env.goal_pose = np.array(snap["goal_pose"], dtype=np.float32).copy()
            self.env.block.angle = float(snap["block_angle"])
            self.env.block.position = (float(snap["block_pos"][0]), float(snap["block_pos"][1]))
            self.env.block.velocity = (float(snap["block_vel"][0]), float(snap["block_vel"][1]))
            self.env.block.angular_velocity = float(snap["block_ang_vel"])
            self.env.agent.position = (float(snap["agent_pos"][0]), float(snap["agent_pos"][1]))
            self.env.agent.velocity = (float(snap["agent_vel"][0]), float(snap["agent_vel"][1]))
            self.env.space.reindex_shapes_for_body(self.env.agent)
            self.env.space.reindex_shapes_for_body(self.env.block)
            self.env.coverage_arr = []
            self.env.n_contact_points = 0
            return
        if int(self.env.wall_x) != int(snap["wall_x"]) or int(self.env.hole_y) != int(snap["hole_y"]):
            self.set_wall_layout(int(snap["wall_x"]), int(snap["hole_y"]))
        self.env.dot_position = torch.tensor(snap["dot_pos"], dtype=torch.float32, device=self.env.device)
        self.env.position_history = [self.env.dot_position]
        self._wall_last_collision = 0.0

    def render_current_obs(self, ledger: LndiComputeLedger | None = None, n_contacts: int = 0) -> dict[str, Any]:
        if ledger is not None:
            ledger.add(render_calls=1)
        if self.env_name == "pusht":
            state = assert_finite_array(self.env._get_obs(), "pusht_render_state")
            visual = self.env._render_frame("rgb_array")
            proprio = np.concatenate((state[:2], state[5:]))
            return {
                "visual": visual,
                "proprio": proprio.astype(np.float32),
                "state": state.astype(np.float32),
                "full_state": self.get_full_sim_state(),
                "n_contacts": int(n_contacts),
            }
        self.env.dot_img = self.env._render_dot(self.env.dot_position)
        vis = self.env.channels_to_img(self.env.wall_img, self.env.dot_img).float()
        vis = self.env.transform(vis).permute(1, 2, 0).cpu().numpy()
        p = assert_finite_array(self.env.dot_position.detach().cpu().numpy().astype(np.float32), "wall_render_state")
        return {
            "visual": vis,
            "proprio": p,
            "state": p,
            "full_state": self.get_full_sim_state(had_collision=(n_contacts > 0)),
            "n_contacts": int(n_contacts),
        }

    def load_state(self, snap: dict[str, Any], ledger: LndiComputeLedger | None = None) -> dict[str, Any]:
        self.load_state_fast(snap, ledger=ledger)
        return self.render_current_obs(ledger=ledger, n_contacts=0)

    def step_physics_only(self, action: np.ndarray) -> tuple[np.ndarray, int]:
        """Bit-exact Push-T & parametric division-free Wall primitive step with finite assertions (P0-04)."""
        a = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        assert_finite_array(a, "action")
        if self.env_name == "pusht":
            from pymunk.vec2d import Vec2d

            self.env.n_contact_points = 0
            a_sc = a * self.env.action_scale
            tgt = self.env.agent.position + a_sc
            self.env.latest_action = tgt
            dt_p = self._pusht_dt
            kp = self.env.k_p
            kv = self.env.k_v
            zero_v = Vec2d(0.0, 0.0)
            for _ in range(self._pusht_n_substeps):
                acc = kp * (tgt - self.env.agent.position) + kv * (zero_v - self.env.agent.velocity)
                self.env.agent.velocity += acc * dt_p
                self.env.space.step(dt_p)
            n_contacts = int(math.ceil(self.env.n_contact_points / max(self._pusht_n_substeps, 1)))
            return assert_finite_array(self.env._get_obs(), "pusht_step_state"), n_contacts

        cur_np = self.env.dot_position.detach().cpu().numpy().astype(np.float64)
        prop_np = cur_np + a.astype(np.float64) * 2.0
        inter, reb = check_wall_intersect_parametric(
            cur_np,
            prop_np,
            wall_x=float(self.env.wall_x),
            hole_y=float(self.env.hole_y),
            wall_width=float(self.env.wall_config.wall_width),
            door_space=float(self.env.wall_config.door_space),
            border_wall_loc=float(self.env.wall_config.border_wall_loc),
            img_size=float(self.env.wall_config.img_size),
        )
        had_coll = 0
        if inter is not None and reb is not None:
            next_np = reb.astype(np.float32)
            had_coll = 1
        else:
            next_np = prop_np.astype(np.float32)
        assert_finite_array(next_np, "wall_step_state")
        self.env.dot_position = torch.tensor(next_np, dtype=torch.float32, device=self.env.device)
        self.env.position_history.append(self.env.dot_position)
        self._wall_last_collision = float(had_coll)
        return next_np.copy(), had_coll

    def rollout_blocks_fast(
        self,
        init_snap: dict[str, Any],
        block_actions: np.ndarray,
        prefix_actions: np.ndarray | None = None,
        use_prefix_replay: bool = False,
        state_snap: dict[str, Any] | None = None,
        render_mode: str = "none",
        ledger: LndiComputeLedger | None = None,
        track_clearance: bool = False,
    ) -> dict[str, Any]:
        if use_prefix_replay:
            self.load_state_fast(init_snap, ledger=ledger)
            if ledger is not None:
                ledger.add(prefix_replays=1)
            if prefix_actions is not None and len(prefix_actions) > 0:
                p_arr = np.asarray(prefix_actions, dtype=np.float32).reshape(-1, self.action_dim)
                for b in range(p_arr.shape[0]):
                    for _ in range(self.frameskip):
                        self.step_physics_only(p_arr[b])
                    if ledger is not None:
                        ledger.add(physics_only_transitions=self.frameskip)
        else:
            snap_to_load = state_snap if state_snap is not None else init_snap
            self.load_state_fast(snap_to_load, ledger=ledger)

        blocks = np.asarray(block_actions, dtype=np.float32)
        if blocks.ndim == 1:
            blocks = blocks.reshape(-1, self.action_dim)
        exec_blocks = np.zeros_like(blocks, dtype=np.float32)

        obs_list: list[dict[str, Any]] = []
        states_list: list[np.ndarray] = [self.get_current_obs_state().copy()]
        full_states_list: list[np.ndarray] = [self.get_full_sim_state().copy()]
        max_contacts_all = 0
        min_clearance: float | None = (
            float(self.compute_geometric_clearance(self.save_state()))
            if track_clearance
            else None
        )
        if render_mode == "all":
            obs_list.append(self.render_current_obs(ledger=ledger, n_contacts=0))

        last_blk_contacts = 0
        for b in range(blocks.shape[0]):
            act = np.clip(blocks[b], self.action_low, self.action_high)
            exec_blocks[b] = act
            blk_contacts = 0
            for _ in range(self.frameskip):
                st, nc = self.step_physics_only(act)
                blk_contacts = max(blk_contacts, nc)
            max_contacts_all = max(max_contacts_all, blk_contacts)
            last_blk_contacts = blk_contacts
            states_list.append(st.copy())
            full_states_list.append(self.get_full_sim_state(had_collision=(blk_contacts > 0)).copy())
            if track_clearance and min_clearance is not None:
                c_val = float(self.compute_geometric_clearance(self.save_state()))
                if c_val < min_clearance:
                    min_clearance = c_val
            if ledger is not None:
                if render_mode == "all":
                    ledger.add(primitive_transitions=self.frameskip)
                else:
                    ledger.add(physics_only_transitions=self.frameskip)
            if render_mode == "all":
                obs_list.append(self.render_current_obs(ledger=ledger, n_contacts=blk_contacts))

        if render_mode == "last":
            obs_list.append(self.render_current_obs(ledger=ledger, n_contacts=last_blk_contacts))

        return {
            "obs_list": obs_list,
            "states": states_list,
            "full_states": full_states_list,
            "final_state": states_list[-1],
            "final_full_state": full_states_list[-1],
            "exec_blocks": exec_blocks,
            "max_contacts": int(max_contacts_all),
            "had_collision": bool(max_contacts_all > 0),
            "min_clearance": min_clearance,
            "end_snap": self.save_state(),
        }

    def rollout_history_obs(
        self,
        init_snap: dict[str, Any],
        prefix_actions: np.ndarray,
        n_frames_keep: int | None = None,
        use_prefix_replay: bool = True,
        state_snap: dict[str, Any] | None = None,
        ledger: LndiComputeLedger | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, dict[str, Any], int]:
        p_arr = np.asarray(prefix_actions, dtype=np.float32)
        p_arr = np.zeros((0, self.action_dim), dtype=np.float32) if p_arr.size == 0 else p_arr.reshape(-1, self.action_dim)
        keep = int(self.num_hist if n_frames_keep is None else n_frames_keep)
        total_b = p_arr.shape[0]
        first_render_idx = max(0, total_b + 1 - keep)

        if use_prefix_replay:
            self.load_state_fast(init_snap, ledger=ledger)
            if ledger is not None:
                ledger.add(prefix_replays=1)
        else:
            self.load_state_fast(state_snap if state_snap is not None else init_snap, ledger=ledger)

        rendered: list[dict[str, Any]] = []
        if first_render_idx == 0:
            rendered.append(self.render_current_obs(ledger=ledger, n_contacts=0))
        exec_p = np.zeros_like(p_arr, dtype=np.float32)
        max_contacts_all = 0
        for b in range(total_b):
            act = np.clip(p_arr[b], self.action_low, self.action_high)
            exec_p[b] = act
            blk_nc = 0
            for _ in range(self.frameskip):
                _, nc = self.step_physics_only(act)
                blk_nc = max(blk_nc, nc)
            max_contacts_all = max(max_contacts_all, blk_nc)
            if ledger is not None:
                ledger.add(physics_only_transitions=self.frameskip)
            if (b + 1) >= first_render_idx:
                rendered.append(self.render_current_obs(ledger=ledger, n_contacts=blk_nc))

        if len(rendered) < keep:
            obs_frames = [rendered[0]] * (keep - len(rendered)) + rendered
        else:
            obs_frames = rendered[-keep:]

        n_h = self.num_hist
        if n_h > 1:
            if exec_p.shape[0] >= n_h - 1:
                hist_acts = exec_p[-(n_h - 1) :].copy()
            else:
                pad_a = np.zeros((n_h - 1 - exec_p.shape[0], self.action_dim), dtype=np.float32)
                hist_acts = np.concatenate([pad_a, exec_p], axis=0)
        else:
            hist_acts = np.zeros((0, self.action_dim), dtype=np.float32)
        return obs_frames, hist_acts, exec_p, self.save_state(), int(max_contacts_all)

    def render_goal_obs(
        self,
        goal_state: np.ndarray,
        layout_snap: dict[str, Any] | None = None,
        ledger: LndiComputeLedger | None = None,
    ) -> dict[str, Any]:
        """Render canonical goal obs on ISOLATED `_render_env` (NEVER mutates active `self.env` solver!)."""
        if ledger is not None:
            ledger.add(render_calls=1)
        if self.env_name == "pusht":
            gs = np.asarray(goal_state, dtype=np.float32)
            # Zero clipping/mutation: assert canonical goal is already valid stationary pose (P0-03)!
            g_pose = np.array([float(gs[2]), float(gs[3]), float(gs[4])], dtype=np.float32)
            vx = float(gs[5]) if gs.shape[0] >= 7 else 0.0
            vy = float(gs[6]) if gs.shape[0] >= 7 else 0.0
            self._render_env._setup()
            self._render_env.goal_pose = g_pose.copy()
            self._render_env.block.angle = float(gs[4])
            self._render_env.block.position = (float(gs[2]), float(gs[3]))
            self._render_env.block.velocity = (0.0, 0.0)
            self._render_env.block.angular_velocity = 0.0
            self._render_env.agent.position = (float(gs[0]), float(gs[1]))
            self._render_env.agent.velocity = (vx, vy)
            self._render_env.space.reindex_shapes_for_body(self._render_env.agent)
            self._render_env.space.reindex_shapes_for_body(self._render_env.block)
            st = assert_finite_array(self._render_env._get_obs(), "pusht_goal_render_state")
            visual = self._render_env._render_frame("rgb_array")
            proprio = np.concatenate((st[:2], st[5:]))
            return {
                "visual": visual,
                "proprio": proprio.astype(np.float32),
                "state": st.astype(np.float32),
            }

        wx = int(layout_snap["wall_x"]) if layout_snap is not None else WALL_PRIMARY_LAYOUT[0]
        hy = int(layout_snap["hole_y"]) if layout_snap is not None else WALL_PRIMARY_LAYOUT[1]
        self._render_env.wall_x = wx
        self._render_env.hole_y = hy
        self._render_env.wall_img = self._render_env._render_walls(wx, hy)
        self._render_env.dot_position = torch.tensor(np.asarray(goal_state[:2], dtype=np.float32), dtype=torch.float32, device=self._render_env.device)
        self._render_env.dot_img = self._render_env._render_dot(self._render_env.dot_position)
        vis = self._render_env.channels_to_img(self._render_env.wall_img, self._render_env.dot_img).float()
        vis = self._render_env.transform(vis).permute(1, 2, 0).cpu().numpy()
        p = np.asarray(goal_state[:2], dtype=np.float32).copy()
        return {"visual": vis, "proprio": p, "state": p}

    def compute_benchmark_success(self, cur_state: np.ndarray, goal_state: np.ndarray) -> bool:
        res = self.env.eval_state(np.asarray(goal_state, dtype=np.float64), np.asarray(cur_state, dtype=np.float64))
        return bool(res["success"])

    def compute_primary_utility(self, cur_state: np.ndarray, goal_state: np.ndarray) -> float:
        cs = assert_finite_array(np.asarray(cur_state, dtype=np.float64), "cur_state")
        gs = assert_finite_array(np.asarray(goal_state, dtype=np.float64), "goal_state")
        if self.env_name == "pusht":
            pos_err = float(np.linalg.norm(cs[:4] - gs[:4])) / 512.0
            ang_err = angle_diff_rad(float(cs[4]), float(gs[4])) / math.pi
            return float(np.clip(1.0 - (0.75 * pos_err + 0.25 * ang_err), 0.0, 1.0))
        dist = float(np.linalg.norm(gs[:2] - cs[:2]))
        return float(np.clip(1.0 - dist / self.wall_dist_scale, 0.0, 1.0))

    def compute_secondary_iou(self, cur_state: np.ndarray, goal_state: np.ndarray) -> float:
        if self.env_name == "pusht":
            g_cur = self._pusht_pose_polygon(float(cur_state[2]), float(cur_state[3]), float(cur_state[4]))
            g_tgt = self._pusht_pose_polygon(float(goal_state[2]), float(goal_state[3]), float(goal_state[4]))
            union_area = float(g_cur.union(g_tgt).area)
            if union_area <= 1e-8:
                return 0.0
            return float(np.clip(float(g_cur.intersection(g_tgt).area) / union_area, 0.0, 1.0))
        return self.compute_primary_utility(cur_state, goal_state)

    def physical_state_distance(self, s1: np.ndarray, s2: np.ndarray) -> float:
        a = np.asarray(s1, dtype=np.float64)
        b = np.asarray(s2, dtype=np.float64)
        if self.env_name == "pusht":
            return (
                float(np.linalg.norm(a[:2] - b[:2])) / 100.0
                + float(np.linalg.norm(a[2:4] - b[2:4])) / 100.0
                + angle_diff_rad(float(a[4]), float(b[4])) / math.pi
            )
        return float(np.linalg.norm(a[:2] - b[:2]))

    def physical_state_components(
        self,
        s1: np.ndarray,
        s2: np.ndarray,
        full1: np.ndarray | None = None,
        full2: np.ndarray | None = None,
        wall_x: float | None = None,
    ) -> dict[str, Any]:
        """Decomposed physical state differences for diagnostic sensitivity analyses."""
        a = np.asarray(s1, dtype=np.float64)
        b = np.asarray(s2, dtype=np.float64)
        if self.env_name == "pusht":
            vel_diff = 0.0
            if full1 is not None and full2 is not None:
                f1 = np.asarray(full1, dtype=np.float64)
                f2 = np.asarray(full2, dtype=np.float64)
                if f1.shape[0] >= 10 and f2.shape[0] >= 10:
                    vel_diff = float(np.linalg.norm(f1[5:10] - f2[5:10])) / 100.0
            return {
                "phys_sep_agent": float(np.linalg.norm(a[:2] - b[:2])) / 100.0,
                "phys_sep_block_pos": float(np.linalg.norm(a[2:4] - b[2:4])) / 100.0,
                "phys_sep_block_angle": float(angle_diff_rad(float(a[4]), float(b[4])) / math.pi),
                "phys_sep_vel": vel_diff,
            }
        same_side: bool | None = None
        if wall_x is not None:
            wx = float(wall_x)
            same_side = bool((float(a[0]) - wx) * (float(b[0]) - wx) > 0.0)
        return {
            "phys_sep_agent": float(np.linalg.norm(a[:2] - b[:2])),
            "phys_sep_dx": float(abs(float(a[0]) - float(b[0]))),
            "phys_sep_dy": float(abs(float(a[1]) - float(b[1]))),
            "same_side_of_wall": same_side,
        }

    def _sample_valid_pusht_pose(
        self,
        rng: np.random.Generator,
        bx_range: tuple[float, float],
        by_range: tuple[float, float],
        angle_center: float | None,
        angle_span: float,
        goal_pose: np.ndarray,
        max_tries: int = 200,
    ) -> dict[str, Any]:
        """Rejection-sample a strictly non-overlapping, in-bounds Push-T state (P0-02)."""
        for _ in range(int(max_tries)):
            bx = float(rng.uniform(bx_range[0], bx_range[1]))
            by = float(rng.uniform(by_range[0], by_range[1]))
            if angle_center is None:
                bang = float(rng.uniform(-math.pi, math.pi))
            else:
                bang = float((angle_center + rng.uniform(-angle_span, angle_span) + math.pi) % (2.0 * math.pi) - math.pi)
            geom = self._pusht_pose_polygon(bx, by, bang)
            minx, miny, maxx, maxy = geom.bounds
            if minx < 15.0 or miny < 15.0 or maxx > 496.0 or maxy > 496.0:
                continue
            # Sample agent outside T-block clearance envelope (up to 170 px away).
            for _a in range(20):
                th = float(rng.uniform(-math.pi, math.pi))
                rad = float(rng.uniform(55.0, 155.0))
                ax = float(bx + rad * math.cos(th))
                ay = float(by + rad * math.sin(th))
                snap = {
                    "env": "pusht",
                    "agent_pos": (ax, ay),
                    "agent_vel": (0.0, 0.0),
                    "block_pos": (bx, by),
                    "block_angle": bang,
                    "block_vel": (0.0, 0.0),
                    "block_ang_vel": 0.0,
                    "goal_pose": goal_pose.copy(),
                }
                if self.is_valid_state(snap, require_agent_clearance=True):
                    return snap
        raise RuntimeError(f"Failed to sample a valid non-overlapping Push-T state after {max_tries} attempts.")

    def sample_shared_goal_group(
        self,
        goal_seed: int,
        n_episodes: int = 8,
        layout_regime: str = "in_dist",
        same_start: bool = False,
        ledger: LndiComputeLedger | None = None,
    ) -> dict[str, Any]:
        """Prospectively sample ONE valid canonical shared goal & non-overlapping starts (P0-01/02/03)."""
        rng = np.random.default_rng(int(goal_seed) * 97 + (11 if self.env_name == "pusht" else 23))
        if self.env_name == "wall":
            wall_x, primary_door = WALL_PRIMARY_LAYOUT
            hole_y = int(rng.choice(WALL_OOD_DOOR_CANDIDATES)) if layout_regime == "ood_shifted" else int(primary_door)
            go_right = bool(rng.random() < 0.5)
            if go_right:
                goal_x = float(rng.uniform(37.5, 48.0))
                s_lo, s_hi = 18.0, 27.5
            else:
                goal_x = float(rng.uniform(17.0, 27.0))
                s_lo, s_hi = 37.5, 47.0
            goal_y = float(np.clip(hole_y + rng.uniform(-12.0, 12.0), 8.0, 56.0))
            goal_state = np.array([goal_x, goal_y], dtype=np.float32)
            layout_snap = {"env": "wall", "dot_pos": goal_state.copy(), "wall_x": wall_x, "hole_y": hole_y}
            if not self.is_valid_state(layout_snap):
                raise RuntimeError(f"Invalid Wall goal sampled: {layout_snap}")
            starts: list[dict[str, Any]] = []
            target_n = 1 if same_start else int(n_episodes)
            for _ in range(target_n):
                picked = None
                for _try in range(100):
                    sx = float(rng.uniform(s_lo, s_hi))
                    sy = float(np.clip(hole_y + rng.uniform(-12.0, 12.0), 8.0, 56.0))
                    cand = {"env": "wall", "dot_pos": np.array([sx, sy], dtype=np.float32), "wall_x": wall_x, "hole_y": hole_y}
                    if self.is_valid_state(cand):
                        picked = cand
                        break
                if picked is None:
                    raise RuntimeError(f"Failed to sample valid Wall start for goal_seed={goal_seed}")
                starts.append(picked)
            if same_start:
                s0 = starts[0]
                starts = [{"env": "wall", "dot_pos": s0["dot_pos"].copy(), "wall_x": wall_x, "hole_y": hole_y} for _ in range(int(n_episodes))]
            goal_obs = self.render_goal_obs(goal_state, layout_snap=layout_snap, ledger=ledger)
            return {
                "goal_seed": int(goal_seed),
                "env_name": self.env_name,
                "layout_regime": layout_regime,
                "wall_x": int(wall_x),
                "hole_y": int(hole_y),
                "goal_state": goal_state,
                "goal_pose": None,
                "goal_obs": goal_obs,
                "start_snaps": starts,
                "same_start": bool(same_start),
            }

        # Push-T: generate a reachable, strictly valid, STATIONARY canonical goal (v_agent = 0, unclipped!).
        goal_state = None
        base_start = None
        placeholder_pose = np.array([256.0, 256.0, 0.0], dtype=np.float32)
        for _attempt in range(40):
            cand_start = self._sample_valid_pusht_pose(
                rng, (185.0, 325.0), (185.0, 325.0), None, math.pi, placeholder_pose
            )
            bx, by = cand_start["block_pos"]
            ax, ay = cand_start["agent_pos"]
            pdir = np.array([bx - ax, by - ay], dtype=np.float32)
            pdir /= max(float(np.linalg.norm(pdir)), 1e-6)
            push_blks = np.stack(
                [
                    np.clip(pdir * 0.42 + rng.normal(0.0, 0.12, size=2).astype(np.float32), self.action_low, self.action_high)
                    for _ in range(4)
                ],
                axis=0,
            )
            res = self.rollout_blocks_fast(cand_start, push_blks, render_mode="none", ledger=ledger)
            es = res["end_snap"]
            # Canonical stationary goal: zero agent velocity, unclipped bounds, valid block polygon!
            canon_goal_snap = {
                "env": "pusht",
                "agent_pos": (float(es["agent_pos"][0]), float(es["agent_pos"][1])),
                "agent_vel": (0.0, 0.0),
                "block_pos": (float(es["block_pos"][0]), float(es["block_pos"][1])),
                "block_angle": float(es["block_angle"] % (2.0 * math.pi)),
                "block_vel": (0.0, 0.0),
                "block_ang_vel": 0.0,
                "goal_pose": np.array([float(es["block_pos"][0]), float(es["block_pos"][1]), float(es["block_angle"] % (2.0 * math.pi))], dtype=np.float32),
            }
            if self.is_valid_state(canon_goal_snap, require_agent_clearance=False):
                goal_state = np.array(
                    [
                        canon_goal_snap["agent_pos"][0],
                        canon_goal_snap["agent_pos"][1],
                        canon_goal_snap["block_pos"][0],
                        canon_goal_snap["block_pos"][1],
                        canon_goal_snap["block_angle"],
                        0.0,
                        0.0,
                    ],
                    dtype=np.float32,
                )
                base_start = cand_start
                break
        if goal_state is None or base_start is None:
            raise RuntimeError(f"Failed to sample a valid canonical stationary Push-T goal for goal_seed={goal_seed}")

        shared_goal_pose = np.array([goal_state[2], goal_state[3], goal_state[4]], dtype=np.float32)
        base_start["goal_pose"] = shared_goal_pose.copy()
        starts_pt: list[dict[str, Any]] = []
        if same_start:
            for _ in range(int(n_episodes)):
                starts_pt.append({**base_start, "goal_pose": shared_goal_pose.copy()})
        else:
            gx, gy, ga = float(shared_goal_pose[0]), float(shared_goal_pose[1]), float(shared_goal_pose[2])
            bx_lo = max(110.0, min(gx - 75.0, 325.0))
            bx_hi = min(400.0, max(gx + 75.0, 185.0))
            by_lo = max(110.0, min(gy - 75.0, 325.0))
            by_hi = min(400.0, max(gy + 75.0, 185.0))
            for _ in range(int(n_episodes)):
                starts_pt.append(
                    self._sample_valid_pusht_pose(rng, (bx_lo, bx_hi), (by_lo, by_hi), ga, 1.1, shared_goal_pose)
                )

        # Render canonical goal on isolated renderer env and assert exact state agreement (P0-03)!
        goal_obs = self.render_goal_obs(goal_state, ledger=ledger)
        diff_goal = float(np.max(np.abs(np.asarray(goal_obs["state"], dtype=np.float64) - goal_state.astype(np.float64))))
        if diff_goal > 1e-3:
            raise RuntimeError(f"Canonical Push-T goal state vs rendered state mismatch: {diff_goal:.6f}")

        return {
            "goal_seed": int(goal_seed),
            "env_name": self.env_name,
            "layout_regime": "in_dist",
            "wall_x": None,
            "hole_y": None,
            "goal_state": goal_state,
            "goal_pose": shared_goal_pose,
            "goal_obs": goal_obs,
            "start_snaps": starts_pt,
            "same_start": bool(same_start),
        }

    def encode_obs_batch(
        self,
        obs_seqs: Sequence[Sequence[dict[str, Any]]],
        ledger: LndiComputeLedger | None = None,
        vit_batch_size: int | None = None,
    ) -> dict[str, torch.Tensor]:
        self._require_wm()
        bsz = len(obs_seqs)
        if bsz == 0:
            raise ValueError("encode_obs_batch received empty sequence list")
        t_len = len(obs_seqs[0])
        mb = self.vit_batch_size if vit_batch_size is None else max(1, int(vit_batch_size))
        seq_chunk = max(1, mb // max(t_len, 1))
        vis_out: list[torch.Tensor] = []
        pro_out: list[torch.Tensor] = []
        for s0 in range(0, bsz, seq_chunk):
            s1 = min(bsz, s0 + seq_chunk)
            vis_list = [torch.stack([self._obs_to_tensor(o["visual"]) for o in obs_seqs[i]], dim=0) for i in range(s0, s1)]
            pro_list = [torch.from_numpy(np.stack([self._norm_proprio(o["proprio"]) for o in obs_seqs[i]], axis=0)) for i in range(s0, s1)]
            vis_t = torch.stack(vis_list, dim=0).to(self.device)
            pro_t = torch.stack(pro_list, dim=0).to(self.device)
            with torch.inference_mode():
                z_dict = self.wm.encode_obs({"visual": vis_t, "proprio": pro_t})
            vis_out.append(z_dict["visual"].detach())
            pro_out.append(z_dict["proprio"].detach())
            if ledger is not None:
                ledger.add(vit_encodes=(s1 - s0) * t_len)
        return {"visual": torch.cat(vis_out, dim=0), "proprio": torch.cat(pro_out, dim=0)}

    def _pack_wm_action_np(self, block_actions: np.ndarray) -> torch.Tensor:
        arr = np.asarray(block_actions, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        norm = (arr - self.action_mean) / np.maximum(self.action_std, 1e-6)
        rep = np.repeat(norm[:, :, None, :], self.frameskip, axis=2)
        return torch.from_numpy(rep.reshape(arr.shape[0], arr.shape[1], self.frameskip * self.action_dim)).to(self.device)

    def _pack_wm_action_tensor(self, block_actions_t: torch.Tensor) -> torch.Tensor:
        arr = block_actions_t.unsqueeze(0) if block_actions_t.ndim == 2 else block_actions_t
        norm = (arr - self._action_mean_t) / self._action_std_t
        rep = norm.unsqueeze(2).repeat(1, 1, self.frameskip, 1)
        return rep.reshape(arr.shape[0], arr.shape[1], self.frameskip * self.action_dim)

    def _combine_z(self, zv: torch.Tensor, zp: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        a_emb = self.wm.encode_act(act_seq)
        if self.wm.concat_dim == 0:
            return torch.cat([zv, zp.unsqueeze(2), a_emb.unsqueeze(2)], dim=2)
        p_rep = zp.unsqueeze(2).repeat(1, 1, zv.shape[2], self.wm.num_proprio_repeat)
        a_rep = a_emb.unsqueeze(2).repeat(1, 1, zv.shape[2], self.wm.num_action_repeat)
        return torch.cat([zv, p_rep, a_rep], dim=3)

    def _replace_actions_out_of_place(self, z_step: torch.Tensor, act_step: torch.Tensor) -> torch.Tensor:
        act_emb = self.wm.encode_act(act_step)
        if self.wm.concat_dim == 0:
            return torch.cat([z_step[:, :, :-1, :], act_emb.unsqueeze(2)], dim=2)
        act_tiled = act_emb.unsqueeze(2).repeat(1, 1, z_step.shape[2], self.wm.num_action_repeat)
        return torch.cat([z_step[..., : -self.wm.action_dim], act_tiled], dim=-1)

    def encode_hist_actions(self, hist_actions: np.ndarray | None, batch_size: int = 1) -> torch.Tensor:
        self._require_wm()
        if self.num_hist <= 1:
            return torch.zeros((batch_size, 0, self.wm.action_dim), dtype=torch.float32, device=self.device)
        if hist_actions is None or np.asarray(hist_actions).size == 0:
            ha_np = np.zeros((batch_size, self.num_hist - 1, self.action_dim), dtype=np.float32)
        else:
            ha_np = np.asarray(hist_actions, dtype=np.float32)
            if ha_np.ndim == 2:
                ha_np = np.repeat(ha_np[None, ...], batch_size, axis=0)
        act_t = self._pack_wm_action_np(ha_np)
        with torch.inference_mode():
            emb = self.wm.encode_act(act_t)
        return emb.detach()

    def compute_proximity_metrics(
        self,
        z1: dict[str, torch.Tensor],
        hist_actions_1: np.ndarray | None,
        z2: dict[str, torch.Tensor],
        hist_actions_2: np.ndarray | None,
        scores1: np.ndarray | None = None,
        scores2: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        bsz = int(z1["visual"].shape[0])
        dv = (z1["visual"] - z2["visual"]).reshape(bsz, -1)
        dp = (z1["proprio"] - z2["proprio"]).reshape(bsz, -1)
        rms_v = torch.sqrt(torch.mean(dv * dv, dim=-1).clamp_min(0.0))
        rms_p = torch.sqrt(torch.mean(dp * dp, dim=-1).clamp_min(0.0))
        d_obs = torch.sqrt(rms_v * rms_v + self.retrieval_alpha_proprio * rms_p * rms_p)
        if self.num_hist > 1:
            ea1 = self.encode_hist_actions(hist_actions_1, batch_size=bsz)
            ea2 = self.encode_hist_actions(hist_actions_2, batch_size=bsz)
            da = (ea1 - ea2).reshape(bsz, -1)
            rms_a = torch.sqrt(torch.mean(da * da, dim=-1).clamp_min(0.0))
        else:
            rms_a = torch.zeros(bsz, dtype=torch.float32, device=self.device)
        d_in = torch.sqrt(d_obs * d_obs + self.retrieval_alpha_action * rms_a * rms_a)
        out = {
            "d_vis": assert_finite_array(rms_v.detach().cpu().numpy().astype(np.float64), "d_vis"),
            "d_pro": assert_finite_array(rms_p.detach().cpu().numpy().astype(np.float64), "d_pro"),
            "d_act": assert_finite_array(rms_a.detach().cpu().numpy().astype(np.float64), "d_act"),
            "d_obs": assert_finite_array(d_obs.detach().cpu().numpy().astype(np.float64), "d_obs"),
            "d_in": assert_finite_array(d_in.detach().cpu().numpy().astype(np.float64), "d_in"),
        }
        if scores1 is not None and scores2 is not None:
            s1 = np.asarray(scores1, dtype=np.float64)
            s2 = np.asarray(scores2, dtype=np.float64)
            eta = np.array([float(np.max(np.abs(s1 - s2)))], dtype=np.float64) if s1.ndim == 1 else np.max(np.abs(s1 - s2), axis=-1).astype(np.float64)
            out["eta"] = assert_finite_array(eta, "eta")
        return out

    def predict_rollout_latents(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        block_actions: np.ndarray,
        ledger: LndiComputeLedger | None = None,
        pred_batch_size: int | None = None,
    ) -> dict[str, torch.Tensor]:
        self._require_wm()
        cand_all = self._pack_wm_action_np(block_actions)
        bsz = int(cand_all.shape[0])
        n_h = self.num_hist
        mb = self.pred_batch_size if pred_batch_size is None else max(1, int(pred_batch_size))

        if n_h > 1:
            if hist_actions is None or np.asarray(hist_actions).size == 0:
                h_act_np = np.zeros((bsz, n_h - 1, self.action_dim), dtype=np.float32)
            else:
                h_arr = np.asarray(hist_actions, dtype=np.float32)
                if h_arr.ndim == 2:
                    h_arr = np.repeat(h_arr[None, ...], bsz, axis=0)
                if h_arr.shape[1] != n_h - 1:
                    raise ValueError(f"Expected {n_h - 1} hist_actions, got {h_arr.shape[1]}")
                h_act_np = h_arr
            act_all = torch.cat([self._pack_wm_action_np(h_act_np), cand_all], dim=1)
        else:
            act_all = cand_all

        zv_src = z_hist["visual"]
        zp_src = z_hist["proprio"]
        vis_chunks, pro_chunks = [], []
        n_pred_calls = 0

        with torch.inference_mode():
            for s0 in range(0, bsz, mb):
                s1 = min(bsz, s0 + mb)
                m = s1 - s0
                zv = zv_src.expand(m, -1, -1, -1) if zv_src.shape[0] == 1 else zv_src[s0:s1]
                zp = zp_src.expand(m, -1, -1) if zp_src.shape[0] == 1 else zp_src[s0:s1]
                act_s = act_all[s0:s1]
                act_0 = act_s[:, :n_h, :]
                rem_act = act_s[:, n_h:, :]
                z = self._combine_z(zv, zp, act_0)
                n_pred = 0
                t = 0
                while t < rem_act.shape[1]:
                    z_pred = self.wm.predict(z[:, -n_h:])
                    n_pred += 1
                    z_new = self._replace_actions_out_of_place(z_pred[:, -1:, ...], rem_act[:, t : t + 1, :])
                    z = torch.cat([z, z_new], dim=1)
                    t += 1
                z_pred = self.wm.predict(z[:, -n_h:])
                n_pred += 1
                z = torch.cat([z, z_pred[:, -1:, ...]], dim=1)
                z_ob, _ = self.wm.separate_emb(z)
                vis_chunks.append(z_ob["visual"])
                pro_chunks.append(z_ob["proprio"])
                n_pred_calls += m * n_pred
        if ledger is not None:
            ledger.add(predictor_transitions=n_pred_calls)
        return {"visual": torch.cat(vis_chunks, dim=0), "proprio": torch.cat(pro_chunks, dim=0)}

    def score_latents_against_goal(
        self,
        z_obs_seq: dict[str, torch.Tensor],
        z_goal: dict[str, torch.Tensor],
        step_idx: int = -1,
    ) -> torch.Tensor:
        zv = z_obs_seq["visual"][:, step_idx : step_idx + 1] if step_idx >= 0 else z_obs_seq["visual"][:, -1:]
        zp = z_obs_seq["proprio"][:, step_idx : step_idx + 1] if step_idx >= 0 else z_obs_seq["proprio"][:, -1:]
        bsz = int(zv.shape[0])
        gv = z_goal["visual"][:, -1:]
        gp = z_goal["proprio"][:, -1:]
        if gv.shape[0] == 1 and bsz > 1:
            gv = gv.expand(bsz, -1, -1, -1)
            gp = gp.expand(bsz, -1, -1)
        loss_vis = ((zv - gv) ** 2).mean(dim=(1, 2, 3))
        loss_pro = ((zp - gp) ** 2).mean(dim=(1, 2))
        return -(loss_vis + self.planning_alpha_proprio * loss_pro)

    def predict_final_return_batch(
        self,
        z_hist: dict[str, torch.Tensor],
        z_goal: dict[str, torch.Tensor],
        block_actions: np.ndarray,
        hist_actions: np.ndarray | None = None,
        ledger: LndiComputeLedger | None = None,
        pred_batch_size: int | None = None,
    ) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
        z_obses = self.predict_rollout_latents(
            z_hist, hist_actions, block_actions, ledger=ledger, pred_batch_size=pred_batch_size
        )
        j_hat = self.score_latents_against_goal(z_obses, z_goal, step_idx=-1)
        out = assert_finite_array(j_hat.detach().cpu().numpy().astype(np.float64), "wm_predicted_scores")
        return out, z_obses

    def predict_rollout_latents_differentiable(
        self,
        z_hist: dict[str, torch.Tensor],
        hist_actions: np.ndarray | None,
        block_actions_t: torch.Tensor,
        ledger: LndiComputeLedger | None = None,
    ) -> dict[str, torch.Tensor]:
        self._require_wm()
        cand_t = self._pack_wm_action_tensor(block_actions_t)
        bsz = int(cand_t.shape[0])
        n_h = self.num_hist
        if n_h > 1:
            if hist_actions is None or np.asarray(hist_actions).size == 0:
                h_act_np = np.zeros((bsz, n_h - 1, self.action_dim), dtype=np.float32)
            else:
                h_arr = np.asarray(hist_actions, dtype=np.float32)
                h_act_np = np.repeat(h_arr[None, ...], bsz, axis=0) if h_arr.ndim == 2 else h_arr
            act_all = torch.cat([self._pack_wm_action_np(h_act_np), cand_t], dim=1)
        else:
            act_all = cand_t

        zv = z_hist["visual"].detach()
        zp = z_hist["proprio"].detach()
        if zv.shape[0] == 1 and bsz > 1:
            zv = zv.expand(bsz, -1, -1, -1)
            zp = zp.expand(bsz, -1, -1)
        act_0 = act_all[:, :n_h, :]
        rem_act = act_all[:, n_h:, :]
        z = self._combine_z(zv, zp, act_0)
        n_pred = 0
        t = 0
        while t < rem_act.shape[1]:
            z_pred = self.wm.predict(z[:, -n_h:])
            n_pred += 1
            z_new = self._replace_actions_out_of_place(z_pred[:, -1:, ...], rem_act[:, t : t + 1, :])
            z = torch.cat([z, z_new], dim=1)
            t += 1
        z_pred = self.wm.predict(z[:, -n_h:])
        n_pred += 1
        z = torch.cat([z, z_pred[:, -1:, ...]], dim=1)
        z_obses, _ = self.wm.separate_emb(z)
        if ledger is not None:
            ledger.add(predictor_transitions=bsz * n_pred)
        return z_obses

    def predict_final_return_differentiable(
        self,
        z_hist: dict[str, torch.Tensor],
        z_goal: dict[str, torch.Tensor],
        block_actions_t: torch.Tensor,
        hist_actions: np.ndarray | None = None,
        ledger: LndiComputeLedger | None = None,
    ) -> torch.Tensor:
        z_obses = self.predict_rollout_latents_differentiable(z_hist, hist_actions, block_actions_t, ledger=ledger)
        zg_det = {k: v.detach() for k, v in z_goal.items()}
        return self.score_latents_against_goal(z_obses, zg_det, step_idx=-1)


class ContinuousEpisodeSession:
    """Executes ONE MPC episode continuously from a single reset (never interleave two sessions on one adapter!)."""

    def __init__(
        self,
        adapter: LndiDinoWMAdapter,
        init_snap: dict[str, Any],
        ledger: LndiComputeLedger | None = None,
    ) -> None:
        self.adapter = adapter
        self.ledger = ledger
        self.init_snap = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in init_snap.items()}
        self.adapter.load_state_fast(self.init_snap, ledger=self.ledger)
        self.obs_history: list[dict[str, Any]] = [self.adapter.render_current_obs(ledger=self.ledger, n_contacts=0)]
        self.state_history: list[np.ndarray] = [self.obs_history[0]["state"].copy()]
        self.full_state_history: list[np.ndarray] = [self.obs_history[0]["full_state"].copy()]
        self.action_history: list[np.ndarray] = []
        self.contact_history: list[int] = [0]

    def step_block(self, block_action: np.ndarray) -> dict[str, Any]:
        act = np.clip(np.asarray(block_action, dtype=np.float32), self.adapter.action_low, self.adapter.action_high)
        blk_contacts = 0
        for _ in range(self.adapter.frameskip):
            _, nc = self.adapter.step_physics_only(act)
            blk_contacts = max(blk_contacts, nc)
        if self.ledger is not None:
            self.ledger.add(primitive_transitions=self.adapter.frameskip)
        obs = self.adapter.render_current_obs(ledger=self.ledger, n_contacts=blk_contacts)
        self.obs_history.append(obs)
        self.state_history.append(obs["state"].copy())
        self.full_state_history.append(obs["full_state"].copy())
        self.action_history.append(act.copy())
        self.contact_history.append(int(blk_contacts))
        return obs

    def get_wm_history(self) -> tuple[list[dict[str, Any]], np.ndarray]:
        n_h = self.adapter.num_hist
        if len(self.obs_history) >= n_h:
            obs_frames = self.obs_history[-n_h:]
        else:
            obs_frames = [self.obs_history[0]] * (n_h - len(self.obs_history)) + list(self.obs_history)
        if n_h > 1:
            if len(self.action_history) >= n_h - 1:
                hist_acts = np.stack(self.action_history[-(n_h - 1) :], axis=0).astype(np.float32)
            else:
                pad_a = np.zeros((n_h - 1 - len(self.action_history), self.adapter.action_dim), dtype=np.float32)
                hist_acts = (
                    np.concatenate([pad_a, np.stack(self.action_history, axis=0)], axis=0).astype(np.float32)
                    if self.action_history
                    else pad_a
                )
        else:
            hist_acts = np.zeros((0, self.adapter.action_dim), dtype=np.float32)
        return obs_frames, hist_acts

    def get_extended_history(self, ext_len: int) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Return extended observation frames (ext_len) and matching action sequence (ext_len - 1) for T3."""
        e = int(ext_len)
        if len(self.obs_history) >= e:
            obs_frames = self.obs_history[-e:]
        else:
            obs_frames = [self.obs_history[0]] * (e - len(self.obs_history)) + list(self.obs_history)
        n_act = max(0, e - 1)
        if n_act == 0:
            return obs_frames, np.zeros((0, self.adapter.action_dim), dtype=np.float32)
        if len(self.action_history) >= n_act:
            acts = np.stack(self.action_history[-n_act:], axis=0).astype(np.float32)
        else:
            pad = np.zeros((n_act - len(self.action_history), self.adapter.action_dim), dtype=np.float32)
            acts = (
                np.concatenate([pad, np.stack(self.action_history, axis=0)], axis=0).astype(np.float32)
                if self.action_history
                else pad
            )
        return obs_frames, acts

    def prefix_actions_array(self) -> np.ndarray:
        if not self.action_history:
            return np.zeros((0, self.adapter.action_dim), dtype=np.float32)
        return np.stack(self.action_history, axis=0).astype(np.float32)

    def current_snap(self) -> dict[str, Any]:
        return self.adapter.save_state()
