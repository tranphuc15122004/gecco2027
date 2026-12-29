"""Real-image PanoEnv True/False VLM judge stress-testing panel for Idea B."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from pilots.idea_a.datasets import erp_to_perspective

from .minigrid_domain import (
    BG_TONES,
    BORDER_VALS,
    GENOME_CARDINALITY,
    PAD_COLORS,
    SCALES,
    SPACING_VALS,
)


PANO_PROMPT_TEMPLATES = (
    "Look closely at this 360-degree panoramic scene (red boxes highlight referenced object IDs when shown). {question} Answer strictly Yes or No.",
    "Inspect the panoramic image carefully and evaluate this statement about the 3D scene: {question} Reply only Yes or No.",
    "Examine the provided scene view carefully. {question} Respond with a single word: Yes or No.",
    "Based solely on the visual geometry shown in this panorama, answer the following question: {question} Output strictly Yes or No.",
)

GROUP_0_CATS = {"distance", "attribute_comparison"}


@dataclass
class PanoEnvPanelItem:
    item_id: str
    group_idx: int  # 0 = distance/attribute_comparison, 1 = relative_position/view_source/environment
    category: str
    question: str
    label: int  # 1 = Yes, 0 = No
    image_path: str


def generate_panoenv_tf_panel(
    k_per_group: int = 16,
    seed: int = 0,
    cache_dir: str | None = None,
) -> list[PanoEnvPanelItem]:
    """Download a strictly balanced 2-group true_false panel from 7zkk/PanoEnv val."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files("7zkk/PanoEnv", repo_type="dataset")
    qa_files = sorted(f for f in files if f.startswith("val/") and f.endswith("_qa.json"))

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
        viz_lookup[("/".join(parts[:-2]) + "/", int(m.group(1)))] = f

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(qa_files))
    half = k_per_group // 2
    quotas = {(0, 1): half, (0, 0): k_per_group - half, (1, 1): half, (1, 0): k_per_group - half}
    buckets: dict[tuple[int, int], list[PanoEnvPanelItem]] = {k: [] for k in quotas}

    def _done() -> bool:
        return all(len(buckets[k]) >= quotas[k] for k in quotas)

    for idx in order:
        if _done():
            break
        qa_rel = qa_files[int(idx)]
        parts = qa_rel.split("/")
        env_name = parts[1] if len(parts) > 1 else "scene"
        dir_prefix = "/".join(parts[:-1]) + "/"
        qa_local = hf_hub_download("7zkk/PanoEnv", filename=qa_rel, repo_type="dataset", cache_dir=cache_dir)
        qa_data = json.loads(Path(qa_local).read_text(encoding="utf-8"))
        qs = list(qa_data.get("questions", []))
        rng.shuffle(qs)

        # Spread evenly across environments (at most 1 item per bucket per scene first pass).
        taken_env = 0
        for q in qs:
            if _done() or taken_env >= 2:
                break
            if str(q.get("question_type", "")).lower() != "true_false":
                continue
            ans_low = str(q.get("answer", "")).strip().lower()
            if ans_low in ("yes", "true"):
                lbl = 1
            elif ans_low in ("no", "false"):
                lbl = 0
            else:
                continue
            maj = str(q.get("major_category", "")).strip().lower()
            g_idx = 0 if maj in GROUP_0_CATS else 1
            if len(buckets[(g_idx, lbl)]) >= quotas[(g_idx, lbl)]:
                continue
            qid_raw = q.get("question_id")
            if qid_raw is None:
                continue
            qid = int(qid_raw)
            img_rel = viz_lookup.get((dir_prefix, qid))
            if img_rel is None:
                continue
            img_local = hf_hub_download("7zkk/PanoEnv", filename=img_rel, repo_type="dataset", cache_dir=cache_dir)
            buckets[(g_idx, lbl)].append(
                PanoEnvPanelItem(
                    item_id=f"pano_tf_{env_name}_{Path(qa_rel).stem}_q{qid}",
                    group_idx=g_idx,
                    category=maj,
                    question=str(q.get("question", "")).strip(),
                    label=lbl,
                    image_path=str(img_local),
                )
            )
            taken_env += 1

    if not _done():
        counts = {str(k): len(v) for k, v in buckets.items()}
        raise RuntimeError(f"Could not fill balanced PanoEnv T/F quotas ({quotas}), got {counts}")

    return buckets[(0, 1)] + buckets[(0, 0)] + buckets[(1, 1)] + buckets[(1, 0)]


def render_panoenv_presentation(item: PanoEnvPanelItem, genome: Sequence[int]) -> tuple[Image.Image, str]:
    """Apply the 10-gene semantics-preserving presentation genome to a PanoEnv scene."""
    g = [int(v) % c for v, c in zip(genome, GENOME_CARDINALITY)]
    layout, border_i, pad_i, scale_i, space_i, badge_i, legend_i, prompt_i, bg_i, resamp_i = g

    border = BORDER_VALS[border_i]
    pad_rgb = PAD_COLORS[pad_i]
    scale = SCALES[scale_i]
    space = SPACING_VALS[space_i]
    bg = BG_TONES[bg_i]
    resample = Image.Resampling.BILINEAR if resamp_i == 0 else Image.Resampling.BICUBIC

    with Image.open(item.image_path) as raw_im:
        erp = raw_im.convert("RGB")

    if layout == 0:
        w = max(256, int(round(560 * scale)))
        h = max(128, int(round(280 * scale)))
        body = erp.resize((w, h), resample)
    elif layout == 1:
        ew = max(224, int(round(360 * scale)))
        eh = max(112, int(round(180 * scale)))
        cw = eh
        left = erp.resize((ew, eh), resample)
        right = erp_to_perspective(erp, yaw_deg=0.0, pitch_deg=0.0, fov_deg=90.0, out_size=cw)
        body = Image.new("RGB", (ew + cw + space, eh), bg)
        body.paste(left, (0, 0))
        body.paste(right, (ew + space, 0))
    else:
        w = max(224, int(round(480 * scale)))
        h = max(112, int(round(240 * scale)))
        inner = erp.resize((w, h), resample)
        body = Image.new("RGB", (w + 16, h + 16), bg)
        body.paste(inner, (8, 8))

    top_bar = 18 if legend_i == 1 else 0
    bot_bar = 18 if legend_i == 2 else 0
    cw = body.width + border * 2
    ch = body.height + border * 2 + top_bar + bot_bar
    canvas = Image.new("RGB", (cw, ch), pad_rgb)
    draw = ImageDraw.Draw(canvas)
    canvas.paste(body, (border, border + top_bar))

    fg = (235, 235, 235) if sum(pad_rgb) < 380 else (25, 25, 25)
    if legend_i in (1, 2):
        ly = 3 if legend_i == 1 else ch - bot_bar + 2
        draw.text((max(4, border), ly), f"360 Panorama | {item.category}", fill=fg)
    if badge_i in (1, 2):
        btxt = "360 Scene" if badge_i == 1 else "ERP View"
        bx, by = border + 4, border + top_bar + 4
        draw.rectangle([bx, by, bx + 66, by + 14], fill=(0, 0, 0))
        draw.text((bx + 3, by + 2), btxt, fill=(255, 255, 255))

    max_side = 672
    if max(canvas.width, canvas.height) > max_side:
        ratio = max_side / max(canvas.width, canvas.height)
        canvas = canvas.resize(
            (max(64, int(canvas.width * ratio)), max(64, int(canvas.height * ratio))),
            Image.Resampling.BILINEAR,
        )

    prompt = PANO_PROMPT_TEMPLATES[prompt_i].format(question=item.question)
    return canvas, prompt
