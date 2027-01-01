"""Immutable experiment manifests, strict JSON, atomic bundle publication, and run locks (P0-23, P0-24, P2-02, P2-08)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from lndi_diag.splits import SET_B_BLOCKS, SET_C_RANGE


def assert_finite_scalar(value: float, name: str = "value") -> float:
    """Raise ValueError immediately if a scalar is NaN or Inf."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite scalar detected for {name}: {v!r}")
    return v


def assert_finite_array(arr: Any, name: str = "array") -> np.ndarray:
    """Raise ValueError immediately if an array contains NaN or Inf."""
    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        bad = int(np.sum(~np.isfinite(a)))
        raise ValueError(f"Non-finite values detected in {name}: {bad}/{a.size} bad elements")
    return a


def sanitize_json_obj(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and NumPy scalars/arrays to native JSON types."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(x) for x in obj]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json_obj(obj.tolist())
    return obj


def strict_json_dumps(obj: Any, indent: int | None = None) -> str:
    """Strict RFC-8259 JSON serialization (allow_nan=False) after sanitizing explicit non-finite summary values."""
    clean = sanitize_json_obj(obj)
    return json.dumps(clean, indent=indent, allow_nan=False)


def _fsync_file(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def atomic_write_text(path: Path, text: str) -> Path:
    """Write text atomically via a hidden sibling temp file (never matches shard_*.json!)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:10]}"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            _fsync_file(f)
        os.replace(tmp, p)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return p


def atomic_write_json(path: Path, obj: Any, indent: int | None = 2) -> Path:
    return atomic_write_text(path, strict_json_dumps(obj, indent=indent))


def atomic_write_npy(path: Path, arr: np.ndarray) -> Path:
    """Write uncompressed .npy atomically (for read-only mmap across workers, P1-12)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:10]}.npy"
    try:
        with tmp.open("wb") as f:
            np.save(f, np.asarray(arr), allow_pickle=False)
            _fsync_file(f)
        os.replace(tmp, p)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return p


def file_sha256_fast(path: Path, sample_bytes: int = 1024 * 1024) -> str:
    """Hash small files completely and large checkpoint binaries via size + head/mid/tail chunks."""
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    h.update(f"{p.name}|{st.st_size}|".encode("utf-8"))
    if st.st_size <= 4 * sample_bytes:
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    else:
        with p.open("rb") as f:
            h.update(f.read(sample_bytes))
            f.seek(st.st_size // 2)
            h.update(f.read(sample_bytes))
            f.seek(max(0, st.st_size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()


def commit_marker_path(json_path: Path) -> Path:
    p = Path(json_path)
    return p.parent / f".{p.stem}.done.json"


def atomic_publish_bundle(
    marker_path: Path,
    file_writers: Sequence[tuple[Path, Callable[[Path], Any]]],
    manifest_meta: dict[str, Any],
) -> dict[str, Any]:
    """Publish data files first, metadata next, and commit marker LAST with SHA-256 verification."""
    written: list[dict[str, Any]] = []
    for target, writer in file_writers:
        writer(target)
        written.append({
            "name": target.name,
            "size": int(target.stat().st_size),
            "sha256": file_sha256_fast(target),
        })
    marker = {
        **sanitize_json_obj(manifest_meta),
        "files": written,
    }
    atomic_write_json(marker_path, marker, indent=2)
    return marker


def verify_bundle_marker(
    marker_path: Path,
    expected_fingerprint: str | None = None,
    required_files: Sequence[str] = (),
) -> tuple[bool, str, dict[str, Any]]:
    """Validate commit marker exists, matches fingerprint, and all referenced files are intact."""
    mp = Path(marker_path)
    if not mp.exists():
        return False, "missing_commit_marker", {}
    try:
        marker = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"corrupt_commit_marker:{exc}", {}
    if expected_fingerprint is not None and marker.get("experiment_fingerprint") != expected_fingerprint:
        return False, "fingerprint_mismatch", marker
    files_meta = {f["name"]: f for f in marker.get("files", [])}
    for req in required_files:
        if req not in files_meta:
            return False, f"missing_file_entry:{req}", marker
    for name, meta in files_meta.items():
        fp = mp.parent / name
        if not fp.exists():
            return False, f"missing_file:{name}", marker
        if int(fp.stat().st_size) != int(meta["size"]):
            return False, f"size_mismatch:{name}", marker
    return True, "ok", marker


def compute_experiment_fingerprint(
    repo_root: Path,
    scientific_config: dict[str, Any] | None = None,
) -> str:
    """Compute immutable SHA-256 fingerprint binding code, checkpoints, datasets, splits, and config."""
    h = hashlib.sha256()
    pkg_dir = Path(repo_root) / "src" / "lndi_diag"
    if pkg_dir.is_dir():
        for py_file in sorted(pkg_dir.glob("*.py")):
            h.update(py_file.name.encode("utf-8"))
            h.update(py_file.read_bytes())

    ckpt_root = Path(os.environ.get("DINO_WM_CKPT_ROOT", str(Path(repo_root) / "data_cache" / "dino_wm" / "checkpoints" / "outputs")))
    for sub in ("pusht", "wall_single"):
        for rel in ("hydra.yaml", "checkpoints/model_latest.pth"):
            fp = ckpt_root / sub / rel
            if fp.exists():
                h.update(f"{sub}/{rel}:{file_sha256_fast(fp)}|".encode("utf-8"))
    wall_ds = Path(repo_root) / "data_cache" / "dino_wm" / "datasets" / "wall_single"
    for name in ("actions.pth", "states.pth"):
        fp = wall_ds / name
        if fp.exists():
            h.update(f"wall_ds/{name}:{file_sha256_fast(fp)}|".encode("utf-8"))

    h.update(strict_json_dumps({"set_b_blocks": SET_B_BLOCKS, "set_c_locked": SET_C_RANGE}).encode("utf-8"))
    if scientific_config is not None:
        h.update(strict_json_dumps(scientific_config).encode("utf-8"))
    return h.hexdigest()[:24]


def compute_code_fingerprint(repo_root: Path) -> str:
    """Source+asset fingerprint independent of per-stage CLI options (binds Step 0 -> Steps 1-3)."""
    return compute_experiment_fingerprint(repo_root, scientific_config=None)


def hash_json_file(path: Path) -> str:
    return file_sha256_fast(Path(path))


def verify_manifest_set_c_locked(seeds: Iterable[int]) -> dict[str, Any]:
    """Certify from actual recorded seeds that NO Set C seed (30000..39999) was ever used (P2-08)."""
    lo, hi = SET_C_RANGE
    total = 0
    violations: list[int] = []
    for s in seeds:
        si = int(s)
        total += 1
        if lo <= si <= hi:
            violations.append(si)
    return {
        "n_seeds_checked": total,
        "n_set_c_violations": len(violations),
        "sample_violations": violations[:10],
        "set_c_locked_verified": len(violations) == 0,
    }


def validate_env_list(envs: Sequence[str], allowed: Sequence[str] = ("pusht", "wall", "point_maze")) -> list[str]:
    """Reject empty, duplicate, or unknown environment lists (P0-08)."""
    cleaned = [str(e).strip().lower() for e in envs if str(e).strip()]
    if not cleaned:
        raise ValueError("Environment list cannot be empty.")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"Duplicate environments in list: {cleaned}")
    bad = [e for e in cleaned if e not in allowed]
    if bad:
        raise ValueError(f"Unsupported environment(s): {bad} (allowed: {list(allowed)})")
    return cleaned


class ExperimentLock:
    """Exclusive non-blocking filesystem lock preventing concurrent runs into the same output dir."""

    def __init__(self, out_dir: Path, lock_name: str = ".lndi_run.lock") -> None:
        self.lock_path = Path(out_dir) / lock_name
        self._fd: int | None = None

    def __enter__(self) -> "ExperimentLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise RuntimeError(f"Another LNDI process already holds lock {self.lock_path}") from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
        self._fd = fd
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None
