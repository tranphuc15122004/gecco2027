"""Reproducibility, hardware inspection, model resolution, and summary I/O."""

from __future__ import annotations

import json
import os
import random
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional in pure-CPU envs
    torch = None  # type: ignore[assignment]


REQUIRED_SUMMARY_KEYS = (
    "idea_id",
    "highest_green_rung",
    "hardware",
    "dtype",
    "seeds",
    "wall_clock_seconds",
    "primary_metrics",
    "baseline_metrics",
    "gate_results",
    "recommendation",
)


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    if torch is not None:
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)


def get_git_sha(cwd: Path | str | None = None) -> str:
    """Return short git SHA, or 'nogit' cleanly when running outside a Git repo."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        sha = out.decode("utf-8", errors="ignore").strip()
        return sha or "nogit"
    except Exception:
        return "nogit"


def _has_native_bf16() -> bool:
    """Return True only for hardware-native BF16 GPUs (compute capability >= 8.0)."""
    if torch is None or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return bool(major >= 8 and torch.cuda.is_bf16_supported())


def collect_env_info() -> dict[str, Any]:
    """Collect non-identifying hardware and runtime metadata."""
    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": os.sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "git_sha": get_git_sha(),
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_vram_gib": None,
        "bf16_supported": False,
    }
    if torch is not None:
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gib"] = round(props.total_memory / (1024**3), 2)
            info["bf16_supported"] = _has_native_bf16()
    return info


def resolve_dtype(requested: str = "auto"):
    """Resolve torch dtype string while guarding non-BF16 GPUs (e.g., Tesla T4)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for resolve_dtype()")
    req = str(requested).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if _has_native_bf16() else torch.float16
        return torch.float32
    if req in ("bf16", "bfloat16"):
        if torch.cuda.is_available() and not _has_native_bf16():
            warnings.warn(
                "Requested BF16 on a GPU without native BF16 support (cc < 8.0); falling back to FP16.",
                RuntimeWarning,
                stacklevel=2,
            )
            return torch.float16
        return torch.bfloat16
    if req in ("fp16", "float16"):
        return torch.float16
    if req in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {requested!r}")


def dtype_name(dt: Any) -> str:
    """Compact string label for a torch dtype or string."""
    if isinstance(dt, str):
        return dt.lower()
    mapping = {}
    if torch is not None:
        mapping = {
            torch.bfloat16: "bf16",
            torch.float16: "fp16",
            torch.float32: "fp32",
        }
    return mapping.get(dt, str(dt))


def resolve_hf_model_path(
    repo_id: str,
    hf_cache_dir: str | None = None,
) -> tuple[str, bool]:
    """Resolve a HuggingFace repo ID to a local cached snapshot when available.

    Returns (path_or_repo_id, is_local_cache). Never hardcodes user home paths.
    """
    candidate = Path(repo_id)
    if candidate.exists() and (candidate / "config.json").exists():
        return str(candidate), True

    hub_dirs: list[Path] = []
    if hf_cache_dir:
        p = Path(hf_cache_dir)
        hub_dirs.extend([p, p / "hub"])
    for env_var in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        val = os.environ.get(env_var)
        if val:
            hub_dirs.append(Path(val))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hub_dirs.append(Path(hf_home) / "hub")
    hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    model_dir_name = "models--" + repo_id.replace("/", "--")
    seen: set[Path] = set()
    for hub in hub_dirs:
        if hub in seen:
            continue
        seen.add(hub)
        snaps_root = hub / model_dir_name / "snapshots"
        if not snaps_root.is_dir():
            continue
        snaps = sorted(
            (s for s in snaps_root.iterdir() if s.is_dir() and (s / "config.json").exists()),
            key=lambda s: s.stat().st_mtime,
            reverse=True,
        )
        if snaps:
            return str(snaps[0]), True
    return repo_id, False


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_summary_json(out_path: Path | str, payload: dict[str, Any]) -> Path:
    """Atomically write standardized pilot summary JSON, verifying required keys."""
    missing = [k for k in REQUIRED_SUMMARY_KEYS if k not in payload]
    if missing:
        raise ValueError(f"summary.json missing required keys: {missing}")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")
    os.replace(tmp, path)
    return path
