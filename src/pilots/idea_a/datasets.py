"""Datasets, ERP/crop Markovian view extractors, and synthetic trees for Idea A."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


CHOICES_4 = ("A", "B", "C", "D")
CHOICES_6 = ("A", "B", "C", "D", "E", "F")


@dataclass
class ActiveVisionSample:
    """Single multiple-choice visual or panoramic active-perception question."""

    sample_id: str
    scene_id: str
    domain: str
    question: str
    choices: list[str]
    answer_idx: int
    image_data: Image.Image | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    image_bytes: bytes | None = None
    image_path: str | None = None

    def load_image(self) -> Image.Image:
        """Load RGB PIL image lazily (keeps host RAM flat on large datasets)."""
        if self.image_data is not None:
            return self.image_data
        if self.image_path is not None:
            with Image.open(self.image_path) as im:
                return im.convert("RGB")
        if self.image_bytes is not None:
            with Image.open(io.BytesIO(self.image_bytes)) as im:
                return im.convert("RGB")
        raise ValueError(f"No image payload available for sample {self.sample_id!r}")

    def format_prompt(self, view_hint: str = "") -> str:
        lines = [self.question.strip()]
        if view_hint:
            lines.append(view_hint.strip())
        for idx, ch in enumerate(self.choices):
            label = CHOICES_6[idx] if idx < len(CHOICES_6) else str(idx)
            lines.append(f"({label}) {ch}")
        labels = "/".join(CHOICES_6[: len(self.choices)])
        lines.append(f"Answer with a single letter ({labels}).")
        return "\n".join(lines)


def erp_to_perspective(
    erp_img: Image.Image,
    yaw_deg: float,
    pitch_deg: float,
    fov_deg: float = 90.0,
    out_size: int = 336,
) -> Image.Image:
    """Pure NumPy + PIL equirectangular-to-perspective projection."""
    erp = np.asarray(erp_img.convert("RGB"), dtype=np.uint8)
    h, w, _ = erp.shape

    fov_rad = math.radians(fov_deg)
    f = 0.5 * out_size / math.tan(0.5 * fov_rad)
    grid = np.linspace(-(out_size - 1) * 0.5, (out_size - 1) * 0.5, out_size, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid)
    zz = np.full_like(xx, f)

    norm = np.sqrt(xx * xx + yy * yy + zz * zz)
    x = xx / norm
    y = -yy / norm  # image down -> -y
    z = zz / norm

    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)

    # Rotate around X (pitch), then Y (yaw).
    cp, sp = math.cos(pitch), math.sin(pitch)
    y1 = cp * y - sp * z
    z1 = sp * y + cp * z
    x1 = x

    cy, sy = math.cos(yaw), math.sin(yaw)
    x2 = cy * x1 + sy * z1
    z2 = -sy * x1 + cy * z1
    y2 = y1

    lon = np.arctan2(x2, z2)
    lat = np.arcsin(np.clip(y2, -1.0, 1.0))

    u = ((lon / (2.0 * math.pi)) + 0.5) * (w - 1)
    v = (0.5 - (lat / math.pi)) * (h - 1)

    ui = np.clip(np.rint(u).astype(np.int32) % w, 0, w - 1)
    vi = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
    out = erp[vi, ui]
    return Image.fromarray(out, mode="RGB")


def _compose_two_views(base_img: Image.Image, detail_img: Image.Image, tile: int = 336) -> Image.Image:
    """Side-by-side Markovian composite: context thumbnail + active high-res view."""
    left = base_img.convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)
    right = detail_img.convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (tile * 2 + 8, tile), (24, 24, 24))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (tile + 8, 0))
    return canvas


def extract_pano_view(
    erp_img: Image.Image,
    action_path: tuple[int, ...],
    out_size: int = 336,
) -> tuple[Image.Image, str]:
    """Extract Markovian camera view for PanoEnv (actions 0..3, depth <= 2)."""
    front = erp_to_perspective(erp_img, yaw_deg=0.0, pitch_deg=0.0, fov_deg=90.0, out_size=out_size)
    if not action_path:
        return front, "View: front (yaw 0, pitch 0, FOV 90)."

    d1_angles = {
        0: (-90.0, 0.0, 90.0, "left"),
        1: (90.0, 0.0, 90.0, "right"),
        2: (180.0, 0.0, 90.0, "back"),
        3: (0.0, 0.0, 50.0, "front zoom"),
    }
    yaw, pitch, fov, name = d1_angles[action_path[0] % 4]
    if len(action_path) >= 2:
        d2_offsets = {
            0: (-30.0, 0.0, 0.72, "pan-left"),
            1: (30.0, 0.0, 0.72, "pan-right"),
            2: (0.0, 22.0, 0.80, "tilt-up"),
            3: (0.0, -22.0, 0.80, "tilt-down"),
        }
        dy, dp, fov_scale, sub = d2_offsets[action_path[1] % 4]
        yaw += dy
        pitch = max(-65.0, min(65.0, pitch + dp))
        fov = max(32.0, fov * fov_scale)
        name = f"{name} -> {sub}"
    detail = erp_to_perspective(erp_img, yaw_deg=yaw, pitch_deg=pitch, fov_deg=fov, out_size=out_size)
    return _compose_two_views(front, detail, tile=out_size), f"View: front overview (left) + {name} (right)."


def extract_hrbench_view(
    full_img: Image.Image,
    action_path: tuple[int, ...],
    thumb_size: int = 336,
    crop_size: int = 448,
) -> tuple[Image.Image, str]:
    """Extract Markovian thumbnail + zoomed crop view for HR-Bench 4K/8K."""
    rgb = full_img.convert("RGB")
    w, h = rgb.size
    thumb = rgb.resize((thumb_size, thumb_size), Image.Resampling.BILINEAR)
    if not action_path:
        return thumb, "View: global thumbnail."

    # Slight overlap (10%) prevents cutting objects on quadrant seams.
    def _quad_box(box: tuple[int, int, int, int], q: int) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        mx = (x0 + x1) // 2
        my = (y0 + y1) // 2
        ox = max(1, (x1 - x0) // 10)
        oy = max(1, (y1 - y0) // 10)
        q = q % 4
        if q == 0:
            return (x0, y0, min(x1, mx + ox), min(y1, my + oy))
        if q == 1:
            return (max(x0, mx - ox), y0, x1, min(y1, my + oy))
        if q == 2:
            return (x0, max(y0, my - oy), min(x1, mx + ox), y1)
        return (max(x0, mx - ox), max(y0, my - oy), x1, y1)

    box = (0, 0, w, h)
    quad_names = ("top-left", "top-right", "bottom-left", "bottom-right")
    labels = []
    for a in action_path[:2]:
        box = _quad_box(box, a)
        labels.append(quad_names[a % 4])
    crop = rgb.crop(box).resize((crop_size, crop_size), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (thumb_size + crop_size + 8, max(thumb_size, crop_size)), (24, 24, 24))
    canvas.paste(thumb, (0, (canvas.height - thumb_size) // 2))
    canvas.paste(crop, (thumb_size + 8, (canvas.height - crop_size) // 2))
    return canvas, f"View: global thumbnail (left) + zoomed {' -> '.join(labels)} (right)."


def split_by_scene(
    samples: list[ActiveVisionSample],
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 0,
) -> tuple[list[ActiveVisionSample], list[ActiveVisionSample], list[ActiveVisionSample]]:
    """Strictly scene-disjoint train/val/test split."""
    scenes = sorted({s.scene_id for s in samples})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(scenes))
    scenes = [scenes[i] for i in perm]

    n_scenes = len(scenes)
    if n_scenes < 3:
        raise ValueError(f"Need at least 3 distinct scenes for train/val/test split, got {n_scenes}")
    n_train = max(1, int(round(n_scenes * train_frac)))
    n_val = max(1, int(round(n_scenes * val_frac)))
    if n_train + n_val >= n_scenes:
        n_val = max(1, n_scenes - n_train - 1)
        if n_train + n_val >= n_scenes:
            n_train = max(1, n_scenes - 2)

    train_s = set(scenes[:n_train])
    val_s = set(scenes[n_train : n_train + n_val])
    test_s = set(scenes[n_train + n_val :])
    assert train_s.isdisjoint(val_s) and train_s.isdisjoint(test_s) and val_s.isdisjoint(test_s)

    train = [s for s in samples if s.scene_id in train_s]
    val = [s for s in samples if s.scene_id in val_s]
    test = [s for s in samples if s.scene_id in test_s]
    return train, val, test


def _extract_image_bytes(data: Any) -> bytes:
    """Return raw encoded image bytes for deterministic content-hash deduplication."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        return base64.b64decode(data)
    if isinstance(data, dict) and data.get("bytes") is not None:
        return bytes(data["bytes"])
    if isinstance(data, Image.Image):
        buf = io.BytesIO()
        data.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()
    raise ValueError(f"Unsupported image payload type: {type(data).__name__}")


def _decode_base64_image(data: Any) -> Image.Image:
    if isinstance(data, Image.Image):
        return data.convert("RGB")
    return Image.open(io.BytesIO(_extract_image_bytes(data))).convert("RGB")


def image_content_scene_id(data: Any, prefix: str = "hr4k") -> str:
    """Compute a deterministic scene ID from raw image bytes to prevent split leakage."""
    digest = hashlib.sha256(_extract_image_bytes(data)).hexdigest()[:12]
    return f"{prefix}_{digest}"


def load_hrbench_4k(
    limit: int = 200,
    seed: int = 0,
    cache_dir: str | None = None,
    lazy: bool = True,
) -> list[ActiveVisionSample]:
    """Download and decode a deterministic subset of DreamMr/HR-Bench (4K)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pq_path = hf_hub_download(
        repo_id="DreamMr/HR-Bench",
        filename="hr_bench_4k.parquet",
        repo_type="dataset",
        cache_dir=cache_dir,
    )
    table = pq.read_table(pq_path)
    n_total = table.num_rows
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_total, size=min(limit, n_total), replace=False)
    chosen.sort()

    ans_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    samples: list[ActiveVisionSample] = []
    rows = table.take(chosen).to_pylist()
    del table
    for row in rows:
        ans_letter = str(row["answer"]).strip().upper()[:1]
        if ans_letter not in ans_map:
            continue
        idx = int(row["index"])
        raw_bytes = _extract_image_bytes(row["image"])
        scene_id = image_content_scene_id(raw_bytes, prefix="hr4k")
        img = None if lazy else Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        samples.append(
            ActiveVisionSample(
                sample_id=f"hr4k_{idx}",
                scene_id=scene_id,
                domain="hrbench_4k",
                question=str(row["question"]),
                choices=[str(row[c]) for c in ("A", "B", "C", "D")],
                answer_idx=ans_map[ans_letter],
                image_data=img,
                metadata={"category": str(row.get("category", "")), "cycle_category": str(row.get("cycle_category", ""))},
                image_bytes=raw_bytes if lazy else None,
            )
        )
    return samples


def _match_choice_index(answer: str, choices: list[str]) -> int | None:
    ans_norm = answer.strip().rstrip(".").strip().lower()
    for i, c in enumerate(choices):
        if c.strip().rstrip(".").strip().lower() == ans_norm:
            return i
    # Also tolerate leading article mismatch ("the pipe" vs "pipe").
    ans_bare = re.sub(r"^the\s+", "", ans_norm)
    for i, c in enumerate(choices):
        if re.sub(r"^the\s+", "", c.strip().rstrip(".").strip().lower()) == ans_bare:
            return i
    return None


def parse_panoenv_question(
    q: dict[str, Any],
    sampled_objects: list[dict[str, Any]] | None = None,
) -> tuple[list[str], int] | None:
    """Parse a real 7zkk/PanoEnv question JSON dict into (choices, answer_idx).

    Supports true_false, primary_view/seam_attribution (6 views), env_* MCQs,
    and object comparison MCQs mapped via `related_object_ids` into `sampled_objects`.
    Returns None for open_ended or ambiguous/duplicate-label questions.
    """
    qtype = str(q.get("question_type", "")).lower()
    if qtype not in ("multiple_choice", "true_false"):
        return None
    ans_raw = str(q.get("answer", "")).strip()
    if not ans_raw:
        return None

    if qtype == "true_false":
        choices = ["Yes", "No"]
        ans_low = ans_raw.lower()
        if ans_low in ("yes", "true", "a", "0"):
            return choices, 0
        if ans_low in ("no", "false", "b", "1"):
            return choices, 1
        return None

    # Explicit options/choices field fallback if ever present.
    opts_explicit = q.get("options") or q.get("choices")
    if opts_explicit:
        if isinstance(opts_explicit, dict):
            keys = sorted(opts_explicit.keys())[:6]
            choices = [str(opts_explicit[k]) for k in keys]
            ans_s = ans_raw.upper()[:1]
            if ans_s in keys:
                return choices, keys.index(ans_s)
            m = _match_choice_index(ans_raw, choices)
            return (choices, m) if m is not None else None
        if isinstance(opts_explicit, list) and 2 <= len(opts_explicit) <= 6:
            choices = [str(o) for o in opts_explicit]
            if ans_raw.upper() in CHOICES_6[: len(choices)]:
                return choices, CHOICES_6.index(ans_raw.upper())
            m = _match_choice_index(ans_raw, choices)
            return (choices, m) if m is not None else None
        return None

    sub_cat = str(q.get("sub_category", "")).lower()
    if sub_cat in ("primary_view", "seam_attribution"):
        choices = ["Front", "Back", "Left", "Right", "Top", "Bottom"]
        m = _match_choice_index(ans_raw, choices)
        return (choices, m) if m is not None else None

    if sub_cat in ("env_mcq", "env_confusable_pair", "env_category_identification"):
        q_text = str(q.get("question", "")).strip()
        if ":" not in q_text:
            return None
        tail = q_text.rsplit(":", 1)[1].strip().rstrip("?.!").strip()
        raw_parts = re.split(r",\s*(?:or\s+)?|\s+or\s+", tail)
        choices: list[str] = []
        seen_low: set[str] = set()
        for p in raw_parts:
            opt = p.strip().strip("\"'").strip()
            if not opt:
                continue
            low = opt.lower()
            if low not in seen_low:
                seen_low.add(low)
                choices.append(opt)
        if not (2 <= len(choices) <= 6):
            return None
        m = _match_choice_index(ans_raw, choices)
        return (choices, m) if m is not None else None

    # Object-comparison subcategories (e.g., volume_comparison, depth_compare, shape_flatness, etc.)
    obj_list = sampled_objects or []
    rel_ids = q.get("related_object_ids") or []
    if not rel_ids or not obj_list:
        return None
    obj_by_id = {obj["id"]: obj for obj in obj_list if isinstance(obj, dict) and "id" in obj}
    choices = []
    seen_low = set()
    for oid in rel_ids:
        obj = obj_by_id.get(oid) if obj_by_id else (
            obj_list[oid] if isinstance(oid, int) and 0 <= oid < len(obj_list) else None
        )
        if obj is None or not isinstance(obj, dict) or not obj.get("label"):
            return None
        lbl_str = f"The {str(obj['label']).strip()}"
        low = lbl_str.lower()
        if low in seen_low:
            # Skip ambiguous duplicate-label comparisons.
            return None
        seen_low.add(low)
        choices.append(lbl_str)
    if not (2 <= len(choices) <= 6):
        return None
    m = _match_choice_index(ans_raw, choices)
    return (choices, m) if m is not None else None


def load_panoenv_val(
    limit: int = 200,
    seed: int = 0,
    cache_dir: str | None = None,
    lazy: bool = True,
) -> list[ActiveVisionSample]:
    """Download targeted val split items from 7zkk/PanoEnv (environment-disjoint).

    Matches each question strictly to its own `visualizations/q{question_id}_*.png`
    2560x1280 ERP panorama image.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files("7zkk/PanoEnv", repo_type="dataset")
    qa_files = sorted(f for f in files if f.startswith("val/") and f.endswith("_qa.json"))

    # Index val/<Env>/<SceneID>/visualizations/q<id>_*.png strictly by (dir_prefix, question_id).
    viz_lookup: dict[tuple[str, int], str] = {}
    for f in files:
        if not (f.startswith("val/") and "/visualizations/" in f and f.lower().endswith((".png", ".jpg", ".jpeg"))):
            continue
        parts = f.split("/")
        if len(parts) < 5:
            continue
        m = re.match(r"^q(\d+)_", parts[-1])
        if not m:
            continue
        dir_prefix = "/".join(parts[:-2]) + "/"
        viz_lookup[(dir_prefix, int(m.group(1)))] = f

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(qa_files))
    samples: list[ActiveVisionSample] = []
    for idx in order:
        if len(samples) >= limit:
            break
        qa_rel = qa_files[int(idx)]
        parts = qa_rel.split("/")
        scene_id = parts[1] if len(parts) > 1 else qa_rel
        dir_prefix = "/".join(parts[:-1]) + "/"

        qa_local = hf_hub_download("7zkk/PanoEnv", filename=qa_rel, repo_type="dataset", cache_dir=cache_dir)
        qa_data = json.loads(Path(qa_local).read_text(encoding="utf-8"))
        sampled_objects = qa_data.get("sampled_objects", [])
        questions = list(qa_data.get("questions", []))
        rng.shuffle(questions)
        max_per_scene = max(1, math.ceil(limit / max(1, len(qa_files))))
        taken_scene = 0

        for q in questions:
            if len(samples) >= limit or taken_scene >= max_per_scene:
                break
            qid_raw = q.get("question_id")
            if qid_raw is None:
                continue
            try:
                qid = int(qid_raw)
            except (TypeError, ValueError):
                continue
            img_rel = viz_lookup.get((dir_prefix, qid))
            if img_rel is None:
                continue
            parsed = parse_panoenv_question(q, sampled_objects)
            if parsed is None:
                continue
            choices, ans_idx = parsed
            img_local = hf_hub_download("7zkk/PanoEnv", filename=img_rel, repo_type="dataset", cache_dir=cache_dir)
            erp = None if lazy else Image.open(img_local).convert("RGB")
            samples.append(
                ActiveVisionSample(
                    sample_id=f"pano_{scene_id}_{Path(qa_rel).stem}_q{qid}",
                    scene_id=f"pano_{scene_id}",
                    domain="panoenv",
                    question=str(q.get("question", "")),
                    choices=choices,
                    answer_idx=int(ans_idx),
                    image_data=erp,
                    metadata={
                        "major_category": q.get("major_category", ""),
                        "sub_category": q.get("sub_category", ""),
                        "question_id": qid,
                        "image_rel": img_rel,
                    },
                    image_path=str(img_local) if lazy else None,
                )
            )
            taken_scene += 1
    return samples


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def _entropy(p: np.ndarray) -> float:
    pc = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(pc * np.log(pc)))


def build_synthetic_active_vision(
    n_questions: int = 120,
    n_actions: int = 4,
    max_depth: int = 2,
    embed_dim: int = 16,
    seed: int = 0,
) -> tuple[list[ActiveVisionSample], dict[tuple[str, tuple[int, ...]], dict[str, Any]]]:
    """Build synthetic active-vision trees with true hidden-region signal & ~+28pp headroom.

    Returns (samples, oracle_tree) where oracle_tree[(sample_id, action_path)] matches
    QwenVLBackend's output schema. Step-0 embeddings encode a noisy directional cue toward
    the informative action so a learned Counterfactual World Model genuinely outperforms
    blind entropy/static policies.
    """
    rng = np.random.default_rng(seed)
    n_scenes = max(12, n_questions // 3)
    samples: list[ActiveVisionSample] = []
    oracle_tree: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}

    for i in range(n_questions):
        sid = f"syn_{i:04d}"
        scene_id = f"syn_scene_{i % n_scenes:03d}"
        ans = int(rng.integers(0, 4))
        target_a1 = int(rng.integers(0, n_actions))
        target_a2 = int(rng.integers(0, n_actions))
        # ~32% easy questions already solvable at root; ~68% need finding the hidden target.
        easy_root = bool(rng.random() < 0.32)
        samples.append(
            ActiveVisionSample(
                sample_id=sid,
                scene_id=scene_id,
                domain="synthetic_av",
                question=f"Synthetic question {i}: identify hidden target attribute.",
                choices=["optA", "optB", "optC", "optD"],
                answer_idx=ans,
                image_data=None,
                metadata={"target_a1": target_a1, "target_a2": target_a2, "easy_root": easy_root},
            )
        )

        # Cue vector at root points weakly toward target_a1 (noisy so WM must learn it!).
        emb0 = rng.normal(0.0, 0.35, size=embed_dim)
        emb0[target_a1 % embed_dim] += 1.45
        emb0[(n_actions + target_a2) % embed_dim] += 0.95
        emb0 = emb0 / (np.linalg.norm(emb0) + 1e-8)

        def _make_obs(strength: float, vis_tok: int, lat_ms: float, emb: np.ndarray, wrong_bias: int | None = None) -> dict[str, Any]:
            logits = rng.normal(0.0, 0.55, size=4)
            if strength > 0:
                logits[ans] += strength
            elif wrong_bias is not None:
                logits[wrong_bias] += 1.1
            probs = _softmax(logits)
            sp = np.sort(probs)[::-1]
            return {
                "probs": [float(p) for p in probs],
                "logprobs": [float(np.log(max(p, 1e-12))) for p in probs],
                "entropy": _entropy(probs),
                "top2_margin": float(sp[0] - sp[1]),
                "pred_idx": int(np.argmax(probs)),
                "pred_label": CHOICES_4[int(np.argmax(probs))],
                "visual_tokens": vis_tok,
                "latency_ms": float(lat_ms),
                "has_nan": False,
                "embedding": [round(float(x), 6) for x in emb],
            }

        wrong_bias = (ans + 1) % 4
        root_strength = 3.2 if easy_root else 0.0
        oracle_tree[(sid, ())] = _make_obs(root_strength, 196, 120.0, emb0, wrong_bias=None if easy_root else wrong_bias)

        for a1 in range(n_actions):
            hit1 = a1 == target_a1
            emb1 = rng.normal(0.0, 0.25, size=embed_dim)
            emb1[target_a2 % embed_dim] += 1.65 if hit1 else 0.20
            emb1[target_a1 % embed_dim] += 0.85 if hit1 else 0.0
            emb1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
            s1 = 3.4 if easy_root else (2.4 if hit1 else -0.3)
            oracle_tree[(sid, (a1,))] = _make_obs(s1, 320, 220.0, emb1, wrong_bias=None if (hit1 or easy_root) else wrong_bias)
            if max_depth >= 2:
                for a2 in range(n_actions):
                    hit2 = hit1 and (a2 == target_a2)
                    emb2 = rng.normal(0.0, 0.25, size=embed_dim)
                    emb2 /= np.linalg.norm(emb2) + 1e-8
                    s2 = 3.6 if (easy_root or hit2) else (1.4 if hit1 else -0.4)
                    oracle_tree[(sid, (a1, a2))] = _make_obs(s2, 448, 310.0, emb2, wrong_bias=None if (hit2 or easy_root) else wrong_bias)

    return samples, oracle_tree
