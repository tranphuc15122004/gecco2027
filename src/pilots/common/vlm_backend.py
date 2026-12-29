"""Frozen Qwen2.5-VL backend (with forced-choice logprobs & embeddings) and CPU Mock."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .repro import dtype_name, resolve_dtype, resolve_hf_model_path
from .timing import CUDATimer


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    s = np.sum(ex)
    return ex / (s if s > 0 else 1.0)


def _shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def _downsample_vector(vec: np.ndarray, out_dim: int = 32) -> list[float]:
    """Deterministically bin a 1D embedding into `out_dim` floats (L2-normalized)."""
    v = np.asarray(vec, dtype=np.float32).ravel()
    if v.size == 0:
        return [0.0] * out_dim
    chunks = np.array_split(v, out_dim)
    pooled = np.array([float(c.mean()) if c.size else 0.0 for c in chunks], dtype=np.float32)
    norm = float(np.linalg.norm(pooled))
    if norm > 1e-8:
        pooled /= norm
    return [round(float(x), 6) for x in pooled]


class QwenVLBackend:
    """Wrapper around cached Qwen2.5-VL-3B/7B-Instruct for single-step scoring."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        dtype: str = "auto",
        load_in_4bit: bool = False,
        attn_impl: str = "sdpa",
        device: str = "cuda",
        hf_cache_dir: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        self.model_id = model_id
        self.resolved_path, self.is_local = resolve_hf_model_path(model_id, hf_cache_dir)
        self.torch_dtype = resolve_dtype(dtype)
        self.dtype_label = "nf4" if load_in_4bit else dtype_name(self.torch_dtype)
        self.device = device if torch.cuda.is_available() else "cpu"
        self._torch = torch

        local_kw = {"local_files_only": True} if self.is_local else {}
        self.processor = AutoProcessor.from_pretrained(
            self.resolved_path,
            use_fast=True,
            **local_kw,
        )
        # Left padding keeps the final generated token at index -1 across a batch.
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "attn_implementation": attn_impl,
            "low_cpu_mem_usage": True,
            **local_kw,
        }
        if load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["dtype"] = self.torch_dtype

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.resolved_path,
            **load_kwargs,
        )
        if not load_in_4bit:
            self.model = self.model.to(self.device)
        self.model.eval()
        self._choice_id_cache: dict[tuple[str, ...], list[int]] = {}

    def _get_choice_token_ids(self, choice_tokens: Sequence[str]) -> list[int]:
        key = tuple(choice_tokens)
        if key in self._choice_id_cache:
            return self._choice_id_cache[key]
        tok = self.processor.tokenizer
        ids: list[int] = []
        for ch in choice_tokens:
            enc = tok.encode(ch, add_special_tokens=False)
            if not enc:
                raise ValueError(f"Choice token {ch!r} encoded to empty id list")
            ids.append(int(enc[-1]))
        self._choice_id_cache[key] = ids
        return ids

    def _format_prompt(self, text: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ],
            }
        ]
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def score_choices(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        choice_tokens: Sequence[str] = ("A", "B", "C", "D"),
        return_embedding: bool = False,
        embed_dim: int = 32,
    ) -> list[dict[str, Any]]:
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have equal length")
        if not images:
            return []

        torch = self._torch
        formatted = [self._format_prompt(p) for p in prompts]
        choice_ids = self._get_choice_token_ids(choice_tokens)

        with CUDATimer() as timer:
            inputs = self.processor(
                text=formatted,
                images=list(images),
                return_tensors="pt",
                padding=True,
            )
            inputs = {
                k: v.to(self.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            with torch.inference_mode():
                if return_embedding:
                    try:
                        out = self.model(
                            **inputs,
                            logits_to_keep=1,
                            use_cache=False,
                            output_hidden_states=True,
                        )
                    except TypeError:
                        out = self.model(
                            **inputs,
                            use_cache=False,
                            output_hidden_states=True,
                        )
                    last_logits = out.logits[:, -1, :]
                    last_h = out.hidden_states[-1]
                    attn_mask = inputs.get("attention_mask")
                    if attn_mask is not None:
                        w = attn_mask.unsqueeze(-1).to(last_h.dtype)
                        pooled = (last_h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                    else:
                        pooled = last_h.mean(dim=1)
                    pooled_np = pooled.float().cpu().numpy()
                else:
                    out = self.model(
                        **inputs,
                        logits_to_keep=1,
                        use_cache=False,
                    )
                    last_logits = out.logits[:, -1, :]
                    pooled_np = None

            sel_logits = last_logits[:, choice_ids].float().cpu().numpy()
            full_finite = bool(torch.isfinite(last_logits).all().item())

        # Estimate visual token count from image_grid_thw when provided by Qwen2.5-VL processor.
        grid_thw = inputs.get("image_grid_thw")
        merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))
        per_item_vis_tokens: list[int] = []
        if grid_thw is not None:
            g = grid_thw.detach().cpu().numpy()
            for row in g:
                per_item_vis_tokens.append(int(np.prod(row) // max(1, merge_size * merge_size)))
        else:
            per_item_vis_tokens = [0] * len(images)

        per_ms = timer.elapsed_ms / max(1, len(images))
        results: list[dict[str, Any]] = []
        for i in range(len(images)):
            row = sel_logits[i]
            sel_finite = bool(np.all(np.isfinite(row)))
            has_nan = not sel_finite
            probs = _softmax(np.nan_to_num(row, nan=0.0, posinf=20.0, neginf=-20.0))
            logp = np.log(np.clip(probs, 1e-12, 1.0))
            sorted_p = np.sort(probs)[::-1]
            top2_margin = float(sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0))
            pred_idx = int(np.argmax(probs))
            item: dict[str, Any] = {
                "probs": [float(p) for p in probs],
                "logprobs": [float(lp) for lp in logp],
                "entropy": _shannon_entropy(probs),
                "top2_margin": top2_margin,
                "pred_idx": pred_idx,
                "pred_label": str(choice_tokens[pred_idx]),
                "visual_tokens": per_item_vis_tokens[i],
                "latency_ms": float(per_ms),
                "has_nan": has_nan,
                "sel_has_nan": has_nan,
                "vocab_nonfinite": not full_finite,
            }
            if pooled_np is not None:
                item["embedding"] = _downsample_vector(pooled_np[i], out_dim=embed_dim)
            results.append(item)
        return results

    def score_binary(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        pos_token: str = "Yes",
        neg_token: str = "No",
    ) -> list[dict[str, Any]]:
        res = self.score_choices(
            images=images,
            prompts=prompts,
            choice_tokens=(neg_token, pos_token),
            return_embedding=False,
        )
        for r in res:
            r["p_pos"] = float(r["probs"][1])
            r["p_neg"] = float(r["probs"][0])
            r["verdict"] = int(r["pred_idx"])  # 1=pos_token, 0=neg_token
        return res

    def peak_vram_gib(self) -> float:
        if not self._torch.cuda.is_available():
            return 0.0
        return float(self._torch.cuda.max_memory_allocated() / (1024**3))


class MockVLMBackend:
    """Fast deterministic CPU mock matching QwenVLBackend's output schema."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.dtype_label = "mock-fp32"
        self.model_id = "mock-vlm"

    def score_choices(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        choice_tokens: Sequence[str] = ("A", "B", "C", "D"),
        return_embedding: bool = False,
        embed_dim: int = 32,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for img, prompt in zip(images, prompts):
            arr = np.asarray(img.resize((8, 8)), dtype=np.float32).mean(axis=(0, 1))
            base = float(arr.sum()) + len(prompt) * 0.13
            local_rng = np.random.default_rng(int(abs(base * 1000)) % (2**31 - 1))
            logits = local_rng.normal(0.0, 1.2, size=len(choice_tokens))
            probs = _softmax(logits)
            logp = np.log(np.clip(probs, 1e-12, 1.0))
            sp = np.sort(probs)[::-1]
            pred_idx = int(np.argmax(probs))
            item: dict[str, Any] = {
                "probs": [float(p) for p in probs],
                "logprobs": [float(lp) for lp in logp],
                "entropy": _shannon_entropy(probs),
                "top2_margin": float(sp[0] - (sp[1] if len(sp) > 1 else 0.0)),
                "pred_idx": pred_idx,
                "pred_label": str(choice_tokens[pred_idx]),
                "visual_tokens": int(max(16, (img.width * img.height) // 784)),
                "latency_ms": float(5.0 + 0.01 * img.width),
                "has_nan": False,
            }
            if return_embedding:
                emb = local_rng.normal(0.0, 1.0, size=embed_dim)
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                item["embedding"] = [round(float(x), 6) for x in emb]
            results.append(item)
        return results

    def score_binary(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        pos_token: str = "Yes",
        neg_token: str = "No",
    ) -> list[dict[str, Any]]:
        res = self.score_choices(
            images=images,
            prompts=prompts,
            choice_tokens=(neg_token, pos_token),
            return_embedding=False,
        )
        for r in res:
            r["p_pos"] = float(r["probs"][1])
            r["p_neg"] = float(r["probs"][0])
            r["verdict"] = int(r["pred_idx"])
        return res

    def peak_vram_gib(self) -> float:
        return 0.0
