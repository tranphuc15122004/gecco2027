"""Real high-res HR-Bench 4K binary verification panel for Idea B (CertReject-ME)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Sequence

from PIL import Image, ImageDraw

from pilots.idea_a.datasets import load_hrbench_4k

from .minigrid_domain import (
    BG_TONES,
    BORDER_VALS,
    GENOME_CARDINALITY,
    PAD_COLORS,
    SCALES,
    SPACING_VALS,
)


HRBENCH_PROMPT_TEMPLATES = (
    "Examine the image carefully.\nQuestion: {question}\nProposed answer: {proposed}\nIs the proposed answer correct? Answer strictly Yes or No.",
    "Inspect the visual details in this image.\nQuestion: {question}\nCandidate answer: {proposed}\nDoes the image support this candidate answer? Reply only Yes or No.",
    "Look closely at the provided image and verify the proposed answer below.\nQuestion: {question}\nProposed answer: {proposed}\nAnswer with a single word: Yes or No.",
    "Based strictly on the image shown, check whether the answer is right.\nQuestion: {question}\nAnswer to verify: {proposed}\nIs it correct? Output Yes or No.",
)


@dataclass
class HRBenchPanelItem:
    item_id: str
    group_idx: int  # 0 = single, 1 = cross
    category: str
    question: str
    proposed_answer: str
    label: int  # 1 = Yes (correct proposed answer), 0 = No (wrong distractor)
    image_bytes: bytes


def generate_hrbench_binary_panel(
    k_per_group: int = 16,
    seed: int = 0,
    cache_dir: str | None = None,
) -> list[HRBenchPanelItem]:
    """Build a strictly balanced 2-group binary verification panel from DreamMr/HR-Bench 4K."""
    samples = load_hrbench_4k(limit=400, seed=seed, cache_dir=cache_dir, lazy=True)
    half = k_per_group // 2
    quotas = {(0, 1): half, (0, 0): k_per_group - half, (1, 1): half, (1, 0): k_per_group - half}
    buckets: dict[tuple[int, int], list[HRBenchPanelItem]] = {k: [] for k in quotas}
    seen_scenes: set[str] = set()

    def _done() -> bool:
        return all(len(buckets[k]) >= quotas[k] for k in quotas)

    for s in samples:
        if _done():
            break
        if s.scene_id in seen_scenes:
            continue
        cat = str(s.metadata.get("category", "")).strip().lower()
        if cat == "single":
            g_idx = 0
        elif cat == "cross":
            g_idx = 1
        else:
            continue
        if len(s.choices) < 2 or s.image_bytes is None:
            continue

        # Fill whichever label quota is currently more needed for this group.
        need_pos = quotas[(g_idx, 1)] - len(buckets[(g_idx, 1)])
        need_neg = quotas[(g_idx, 0)] - len(buckets[(g_idx, 0)])
        if need_pos <= 0 and need_neg <= 0:
            continue
        if need_pos >= need_neg:
            lbl = 1
            proposed = str(s.choices[s.answer_idx]).strip()
        else:
            lbl = 0
            proposed = str(s.choices[(s.answer_idx + 1) % len(s.choices)]).strip()

        seen_scenes.add(s.scene_id)
        buckets[(g_idx, lbl)].append(
            HRBenchPanelItem(
                item_id=f"hrb_bin_{s.sample_id}_{'y' if lbl == 1 else 'n'}",
                group_idx=g_idx,
                category=cat,
                question=str(s.question).strip(),
                proposed_answer=proposed,
                label=lbl,
                image_bytes=s.image_bytes,
            )
        )

    if not _done():
        counts = {str(k): len(v) for k, v in buckets.items()}
        raise RuntimeError(f"Could not fill balanced HR-Bench binary quotas ({quotas}), got {counts}")

    return buckets[(0, 1)] + buckets[(0, 0)] + buckets[(1, 1)] + buckets[(1, 0)]


def _cap_max_side(img: Image.Image, max_side: int = 768, resample=Image.Resampling.BILINEAR) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), resample)


def render_hrbench_presentation(item: HRBenchPanelItem, genome: Sequence[int]) -> tuple[Image.Image, str]:
    """Apply the 10-gene semantics-preserving presentation genome to an HR-Bench 4K image."""
    g = [int(v) % c for v, c in zip(genome, GENOME_CARDINALITY)]
    # Map 3-way layout slot across 4 layouts via (layout_raw + badge_i % 2) when badge allows,
    # keeping direct support for all 4 layout styles deterministically.
    layout_raw, border_i, pad_i, scale_i, space_i, badge_i, legend_i, prompt_i, bg_i, resamp_i = g
    layout = (layout_raw + (1 if badge_i == 2 else 0)) % 4

    border = BORDER_VALS[border_i]
    pad_rgb = PAD_COLORS[pad_i]
    scale = SCALES[scale_i]
    space = SPACING_VALS[space_i]
    bg = BG_TONES[bg_i]
    resample = Image.Resampling.BILINEAR if resamp_i == 0 else Image.Resampling.BICUBIC

    with Image.open(io.BytesIO(item.image_bytes)) as raw_im:
        rgb = raw_im.convert("RGB")
    target_max = max(256, min(768, int(round(768 * scale))))

    if layout == 0:
        # Direct aspect-preserving resize.
        body = _cap_max_side(rgb, max_side=target_max, resample=resample)
    elif layout == 1:
        # Letterbox padded square canvas.
        fitted = _cap_max_side(rgb, max_side=target_max, resample=resample)
        sq = max(fitted.width, fitted.height)
        body = Image.new("RGB", (sq, sq), pad_rgb)
        body.paste(fitted, ((sq - fitted.width) // 2, (sq - fitted.height) // 2))
    elif layout == 2:
        # Side-by-side overview + center zoom crop (capped total width <= 768).
        half_w = max(160, (target_max - space) // 2)
        left = _cap_max_side(rgb, max_side=half_w, resample=resample)
        cw = max(1, rgb.width // 2)
        ch = max(1, rgb.height // 2)
        x0 = (rgb.width - cw) // 2
        y0 = (rgb.height - ch) // 2
        crop = rgb.crop((x0, y0, x0 + cw, y0 + ch))
        right = _cap_max_side(crop, max_side=half_w, resample=resample)
        h_out = max(left.height, right.height)
        body = Image.new("RGB", (left.width + right.width + space, h_out), bg)
        body.paste(left, (0, (h_out - left.height) // 2))
        body.paste(right, (left.width + space, (h_out - right.height) // 2))
    else:
        # Framed view with compact header bar.
        fitted = _cap_max_side(rgb, max_side=max(256, target_max - 28), resample=resample)
        hdr_h = 26
        body = Image.new("RGB", (fitted.width, fitted.height + hdr_h), pad_rgb)
        draw = ImageDraw.Draw(body)
        fg = (25, 25, 25) if sum(pad_rgb) > 380 else (240, 240, 240)
        draw.text((8, 6), "Visual Verification", fill=fg)
        body.paste(fitted, (0, hdr_h))

    if legend_i > 0:
        leg_h = 22
        leg = Image.new("RGB", (body.width, body.height + leg_h), bg)
        draw = ImageDraw.Draw(leg)
        fg = (20, 20, 20) if sum(bg) > 380 else (235, 235, 235)
        tag = "Verify proposed answer" if badge_i == 0 else f"Check [{item.category.upper()}]"
        if legend_i == 1:
            leg.paste(body, (0, leg_h))
            draw.text((6, 4), tag, fill=fg)
        else:
            leg.paste(body, (0, 0))
            draw.text((6, body.height + 4), tag, fill=fg)
        body = leg

    if border > 0:
        b_eff = min(border, max(0, (768 - max(body.width, body.height)) // 2))
        if b_eff > 0:
            framed = Image.new("RGB", (body.width + 2 * b_eff, body.height + 2 * b_eff), pad_rgb)
            framed.paste(body, (b_eff, b_eff))
            body = framed

    body = _cap_max_side(body, max_side=768, resample=resample)
    prompt = HRBENCH_PROMPT_TEMPLATES[prompt_i].format(
        question=item.question,
        proposed=item.proposed_answer,
    )
    return body, prompt
