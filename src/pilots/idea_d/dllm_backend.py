"""Masked Diffusion LLM backend (LLaDA-8B & Dream-7B) + deterministic CPU mock."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from pilots.common.repro import dtype_name, resolve_dtype, resolve_hf_model_path
from pilots.common.timing import CUDATimer


def _build_step_schedule(remaining: int, steps: int) -> list[int]:
    if remaining <= 0:
        return []
    s_eff = max(1, min(int(steps), remaining))
    base_k = remaining // s_eff
    rem_k = remaining % s_eff
    return [base_k + (1 if s < rem_k else 0) for s in range(s_eff)]


class MaskedDiffusionBackend:
    """Unified masked diffusion generator & partial-remasking repair operator."""

    def __init__(
        self,
        model_id: str = "GSAI-ML/LLaDA-8B-Instruct",
        dtype: str = "auto",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device: str = "cuda",
        hf_cache_dir: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

        if load_in_4bit and load_in_8bit:
            raise ValueError("Cannot set both load_in_4bit and load_in_8bit")
        self.model_id = model_id
        self.resolved_path, self.is_local = resolve_hf_model_path(model_id, hf_cache_dir)
        self.torch_dtype = resolve_dtype(dtype)
        self.dtype_label = "nf4" if load_in_4bit else ("int8" if load_in_8bit else dtype_name(self.torch_dtype))
        self.device = device if torch.cuda.is_available() else "cpu"
        self._torch = torch

        local_kw = {"local_files_only": True} if self.is_local else {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.resolved_path,
            trust_remote_code=True,
            **local_kw,
        )
        load_kw: dict[str, Any] = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            **local_kw,
        }
        quantized = load_in_4bit or load_in_8bit
        if load_in_4bit:
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kw["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"
        elif load_in_8bit:
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kw["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"
        else:
            load_kw["torch_dtype"] = self.torch_dtype

        self.model = self._load_model(AutoModel, model_id, quantized, load_kw, local_kw)
        if not quantized:
            self.model = self.model.to(self.device)
        self.model.eval()

        cfg = self.model.config
        self.model_type = str(getattr(cfg, "model_type", "")).lower()
        self.is_dream = "dream" in self.model_type or "dream" in model_id.lower()
        self.mask_token_id = int(
            getattr(cfg, "mask_token_id", None)
            or getattr(self.tokenizer, "mask_token_id", None)
            or (151666 if self.is_dream else 126336)
        )

    def _load_model(
        self,
        auto_model_cls: Any,
        model_id: str,
        load_in_4bit: bool,
        load_kw: dict[str, Any],
        local_kw: dict[str, Any],
    ) -> Any:
        if load_in_4bit and "llada" in model_id.lower():
            import inspect
            from transformers import AutoConfig
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cfg = AutoConfig.from_pretrained(self.resolved_path, trust_remote_code=True, **local_kw)
            cls_ref = (getattr(cfg, "auto_map", None) or {}).get("AutoModel")
            if cls_ref:
                cls = get_class_from_dynamic_module(cls_ref, self.resolved_path, **local_kw)
                mod = inspect.getmodule(cls)
                llada_cls = getattr(mod, "LLaDAModel", None) if mod is not None else None
                if llada_cls is not None:
                    orig_init = llada_cls.__init__

                    def _meta_aware_init(inst, model_config, init_params=True):
                        model_config.init_device = "meta"
                        return orig_init(inst, model_config, init_params=False)

                    llada_cls.__init__ = _meta_aware_init
                    try:
                        return cls.from_pretrained(self.resolved_path, **load_kw)
                    finally:
                        llada_cls.__init__ = orig_init
        return auto_model_cls.from_pretrained(self.resolved_path, **load_kw)

    def _forward_logits(self, input_ids, return_hidden_states: bool = False):
        if not return_hidden_states:
            out = self.model(input_ids)
            logits = out.logits
            if self.is_dream:
                logits = self._torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            return logits
        out = self.model(input_ids, output_hidden_states=True)
        logits = out.logits
        hs = getattr(out, "hidden_states", None)
        if hs is None or len(hs) == 0:
            raise RuntimeError(
                f"Model {self.model_id!r} did not return hidden_states when output_hidden_states=True"
            )
        last_h = hs[-1]
        if self.is_dream:
            logits = self._torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            last_h = self._torch.cat([last_h[:, :1], last_h[:, :-1]], dim=1)
        return logits, last_h

    def encode_prompt(self, prompt: str) -> list[int]:
        if getattr(self.tokenizer, "chat_template", None):
            try:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text = prompt
        else:
            text = prompt
        return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=True)]

    def decode(self, token_ids: Sequence[int]) -> str:
        clean = [int(t) for t in token_ids if int(t) != self.mask_token_id]
        return self.tokenizer.decode(clean, skip_special_tokens=True)

    def _compute_token_scores(self, probs, score_mode: str = "confidence"):
        torch = self._torch
        pred_conf, pred_ids = probs.max(dim=-1)
        if score_mode == "confidence":
            score = pred_conf
        elif score_mode == "margin":
            if probs.shape[-1] >= 2:
                top2 = torch.topk(probs, k=2, dim=-1).values
                score = top2[..., 0] - top2[..., 1]
            else:
                score = pred_conf
        elif score_mode == "neg_entropy":
            log_denom = math.log(max(2, probs.shape[-1]))
            score = 1.0 + (probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1) / log_denom
        else:
            raise ValueError(f"Unknown score_mode: {score_mode!r}")
        return score, pred_conf, pred_ids

    def _sample_tokens(
        self,
        logits,
        token_temp: float,
        top_p: float,
        rng: np.random.Generator,
    ):
        """Return (base_probs, pred_conf, pred_ids) supporting greedy & stochastic temp/top-p sampling."""
        torch = self._torch
        probs = torch.softmax(logits, dim=-1)
        if token_temp <= 0.0:
            pred_conf, pred_ids = probs.max(dim=-1)
            return probs, pred_conf, pred_ids
        scaled_logits = logits / float(token_temp)
        scaled_probs = torch.softmax(scaled_logits, dim=-1)
        if 0.0 < float(top_p) < 1.0:
            sorted_probs, sorted_idx = torch.sort(scaled_probs, dim=-1, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cum_probs > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            gen = torch.Generator(device=scaled_probs.device)
            gen.manual_seed(int(rng.integers(0, 2**31 - 1)))
            sampled_sorted = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
            pred_ids = sorted_idx.gather(-1, sampled_sorted).squeeze(-1)
        else:
            gen = torch.Generator(device=scaled_probs.device)
            gen.manual_seed(int(rng.integers(0, 2**31 - 1)))
            pred_ids = torch.multinomial(scaled_probs, num_samples=1, generator=gen).squeeze(-1)
        pred_conf = probs.gather(-1, pred_ids.unsqueeze(-1)).squeeze(-1)
        return probs, pred_conf, pred_ids

    def _apply_ose_priority(
        self,
        score,
        mask_bool,
        order_temp: float,
        rng: np.random.Generator,
        ose_mode: str = "rank",
    ):
        """Apply Plackett-Luce / Gumbel perturbation on masked positions.

        ose_mode='rank' (arXiv:2612.30508 Eq. 1): s_i = -rank_i + lambda * G_i
        ose_mode='score' (legacy ablation):       s_i = score_i + tau * G_i
        """
        torch = self._torch
        gen_len = int(score.shape[0])
        if order_temp <= 0.0:
            return score.masked_fill(~mask_bool, -1e9)
        u = np.clip(rng.random(gen_len), 1e-6, 1.0 - 1e-6)
        gumbel = torch.tensor(float(order_temp) * (-np.log(-np.log(u))), dtype=torch.float32, device=score.device)
        if ose_mode == "rank":
            masked_scores = score.float().masked_fill(~mask_bool, -1e9)
            order = torch.argsort(masked_scores, descending=True, stable=True)
            ranks = torch.empty(gen_len, dtype=torch.float32, device=score.device)
            ranks[order] = torch.arange(gen_len, dtype=torch.float32, device=score.device)
            priority = -ranks + gumbel
            return priority.masked_fill(~mask_bool, -1e9)
        if ose_mode == "score":
            return (score.float() + gumbel).masked_fill(~mask_bool, -1e9)
        raise ValueError(f"Unknown ose_mode: {ose_mode!r}")

    def _prepare_bias_tensor(self, order_bias: Sequence[float] | None, gen_len: int):
        if order_bias is None:
            return None
        if len(order_bias) != gen_len:
            raise ValueError(f"order_bias length {len(order_bias)} != gen_len {gen_len}")
        return self._torch.tensor(order_bias, dtype=self._torch.float32, device=self.device)

    def _unmask_loop(
        self,
        prompt_ids: list[int],
        canvas_ids: list[int],
        initial_mask: np.ndarray,
        steps: int,
        order_temp: float,
        seed: int,
        order_bias: Sequence[float] | None = None,
        score_mode: str = "confidence",
        ose_mode: str = "rank",
        token_temp: float = 0.0,
        top_p: float = 1.0,
        capture_trajectory: bool = False,
    ) -> dict[str, Any]:
        torch = self._torch
        rng = np.random.default_rng(seed)
        gen_len = len(canvas_ids)
        p_len = len(prompt_ids)
        bias_t = self._prepare_bias_tensor(order_bias, gen_len)

        seq = torch.tensor([prompt_ids + canvas_ids], dtype=torch.long, device=self.device)
        mask_bool = torch.tensor(initial_mask, dtype=torch.bool, device=self.device)
        conf_arr = np.ones(gen_len, dtype=np.float32)
        margin_arr = np.ones(gen_len, dtype=np.float32)
        ent_arr = np.zeros(gen_len, dtype=np.float32)
        rev_time_arr = np.zeros(gen_len, dtype=np.float32)
        flip_cnt_arr = np.zeros(gen_len, dtype=np.float32)
        prev_argmax: np.ndarray | None = None
        h_commit: Any = None
        h_snaps: dict[int, Any] = {}
        last_norm_h: Any = None
        nfe = 0
        has_nan = False

        remaining = int(mask_bool.sum().item())
        if remaining == 0:
            res0: dict[str, Any] = {
                "token_ids": [int(t) for t in canvas_ids],
                "text": self.decode(canvas_ids),
                "per_token_conf": conf_arr.tolist(),
                "nfe": 0,
                "latency_ms": 0.0,
                "has_nan": False,
            }
            if capture_trajectory:
                res0["trajectory"] = None
            return res0

        schedule = _build_step_schedule(remaining, steps)
        total_steps = max(1, len(schedule))
        snap_steps = {0, total_steps // 2, total_steps - 1}

        with CUDATimer() as timer:
            with torch.inference_mode():
                for step_idx, k_step in enumerate(schedule):
                    if k_step <= 0:
                        continue
                    if capture_trajectory:
                        logits_all, h_all = self._forward_logits(seq, return_hidden_states=True)
                        logits = logits_all[0, p_len : p_len + gen_len]
                        h_resp = h_all[0, p_len : p_len + gen_len].float()
                        h_norm = h_resp / h_resp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        if h_commit is None:
                            h_commit = torch.zeros_like(h_norm)
                        if step_idx in snap_steps:
                            h_snaps[step_idx] = h_norm.detach().clone()
                        last_norm_h = h_norm
                    else:
                        logits = self._forward_logits(seq)[0, p_len : p_len + gen_len]

                    if not bool(torch.isfinite(logits).all().item()):
                        has_nan = True
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    logits = logits.float().clone()
                    if 0 <= self.mask_token_id < logits.shape[-1]:
                        logits[:, self.mask_token_id] = -float("inf")
                    probs, pred_conf, pred_ids = self._sample_tokens(
                        logits, token_temp=float(token_temp), top_p=float(top_p), rng=rng
                    )
                    score, _, _ = self._compute_token_scores(probs, score_mode=score_mode)

                    if capture_trajectory:
                        argmax_ids = probs.argmax(dim=-1).cpu().numpy()
                        if prev_argmax is not None:
                            masked_np = mask_bool.cpu().numpy()
                            flip_cnt_arr[masked_np] += (argmax_ids[masked_np] != prev_argmax[masked_np]).astype(np.float32)
                        prev_argmax = argmax_ids
                        if probs.shape[-1] >= 2:
                            top2 = torch.topk(probs, k=2, dim=-1).values
                            cur_margin = (top2[:, 0] - top2[:, 1]).cpu().numpy()
                        else:
                            cur_margin = probs.max(dim=-1).values.cpu().numpy()
                        log_v = math.log(max(2, probs.shape[-1]))
                        cur_ent = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1) / log_v).cpu().numpy()

                    score = score.clone()
                    if bias_t is not None:
                        score = score + bias_t
                    score = self._apply_ose_priority(
                        score, mask_bool, order_temp=float(order_temp), rng=rng, ose_mode=ose_mode
                    )

                    k_take = min(k_step, int(mask_bool.sum().item()))
                    if k_take <= 0:
                        break
                    sel = torch.topk(score, k=k_take).indices
                    rev_val = float(step_idx) / float(max(1, total_steps - 1))
                    for idx_t in sel:
                        idx = int(idx_t.item())
                        seq[0, p_len + idx] = pred_ids[idx]
                        mask_bool[idx] = False
                        conf_arr[idx] = float(pred_conf[idx].item())
                        if capture_trajectory:
                            margin_arr[idx] = float(cur_margin[idx])
                            ent_arr[idx] = float(cur_ent[idx])
                            rev_time_arr[idx] = rev_val
                            h_commit[idx] = last_norm_h[idx]
                    nfe += 1

        out_ids = [int(t) for t in seq[0, p_len : p_len + gen_len].tolist()]
        if capture_trajectory and last_norm_h is not None and h_commit is not None:
            # Fix M8: one final forward pass on the COMPLETED unmasked sequence so final_hidden has no masks!
            with torch.inference_mode():
                _, h_done_all = self._forward_logits(seq, return_hidden_states=True)
            h_done = h_done_all[0, p_len : p_len + gen_len].float()
            last_norm_h = h_done / h_done.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            h_snaps[max(h_snaps.keys())] = last_norm_h
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        special_ids = {int(x) for x in (eos_id, pad_id, self.mask_token_id) if x is not None}
        result: dict[str, Any] = {
            "token_ids": out_ids,
            "text": self.decode(out_ids),
            "per_token_conf": conf_arr.tolist(),
            "eos_mask": [t in special_ids for t in out_ids],
            "special_token_ids": sorted(special_ids),
            "nfe": nfe,
            "latency_ms": float(timer.elapsed_ms),
            "has_nan": has_nan,
        }
        if capture_trajectory and last_norm_h is not None and h_commit is not None:
            # Final cosine drift between commit-step hidden state and final-step hidden state.
            hid_drift = (1.0 - (h_commit * last_norm_h).sum(dim=-1)).clamp(0.0, 2.0) / 2.0
            s0 = min(h_snaps.keys())
            s2 = max(h_snaps.keys())
            s1 = sorted(h_snaps.keys())[len(h_snaps) // 2]
            curv = (h_snaps[s2] - 2.0 * h_snaps[s1] + h_snaps[s0]).norm(dim=-1) / 4.0
            result["trajectory"] = {
                "conf": conf_arr.copy(),
                "margin": np.clip(margin_arr, 0.0, 1.0),
                "entropy": np.clip(ent_arr, 0.0, 1.0),
                "rev_time": np.clip(rev_time_arr, 0.0, 1.0),
                "flip_cnt": np.clip(flip_cnt_arr / float(total_steps), 0.0, 1.0),
                "hid_drift": np.clip(hid_drift.cpu().numpy().astype(np.float32), 0.0, 1.0),
                "hid_curv": np.clip(curv.cpu().numpy().astype(np.float32), 0.0, 1.0),
                "final_hidden": last_norm_h.cpu().numpy().astype(np.float16),
            }
        return result

    def _unmask_loop_batch(
        self,
        prompt_ids: list[int],
        canvases_ids: Sequence[Sequence[int]],
        initial_masks: Sequence[Sequence[bool]],
        steps: int,
        order_temps: Sequence[float],
        seeds: Sequence[int],
        order_biases: Sequence[Sequence[float] | None] | None = None,
        score_modes: Sequence[str] | None = None,
        ose_mode: str = "rank",
        token_temps: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        torch = self._torch
        bsz = len(canvases_ids)
        if bsz == 0:
            return []
        gen_len = len(canvases_ids[0])
        p_len = len(prompt_ids)
        biases = list(order_biases) if order_biases is not None else [None] * bsz
        modes = list(score_modes) if score_modes is not None else ["confidence"] * bsz
        t_temps = list(token_temps) if token_temps is not None else [0.0] * bsz
        t_tops = list(top_ps) if top_ps is not None else [1.0] * bsz
        bias_tensors = [self._prepare_bias_tensor(b, gen_len) for b in biases]
        rngs = [np.random.default_rng(int(s)) for s in seeds]

        seq_rows = [list(prompt_ids) + [int(t) for t in c] for c in canvases_ids]
        mask_rows = [[bool(v) for v in m] for m in initial_masks]
        for b in range(bsz):
            if len(canvases_ids[b]) != gen_len or len(mask_rows[b]) != gen_len:
                raise ValueError("All batch rows must share identical gen_len")

        schedules = [_build_step_schedule(sum(m), steps) for m in mask_rows]
        max_steps = max((len(sc) for sc in schedules), default=0)

        seq = torch.tensor(seq_rows, dtype=torch.long, device=self.device)
        mask_bool = torch.tensor(mask_rows, dtype=torch.bool, device=self.device)
        conf_arr = np.ones((bsz, gen_len), dtype=np.float32)
        nfe_arr = [0] * bsz
        has_nan_arr = [False] * bsz

        if max_steps == 0:
            return [
                {
                    "token_ids": [int(t) for t in canvases_ids[b]],
                    "text": self.decode(canvases_ids[b]),
                    "per_token_conf": conf_arr[b].tolist(),
                    "nfe": 0,
                    "latency_ms": 0.0,
                    "has_nan": False,
                }
                for b in range(bsz)
            ]

        with CUDATimer() as timer:
            with torch.inference_mode():
                for step_idx in range(max_steps):
                    active = [
                        b for b in range(bsz)
                        if step_idx < len(schedules[b]) and schedules[b][step_idx] > 0
                    ]
                    if not active:
                        break
                    if len(active) == bsz:
                        logits_batch = self._forward_logits(seq)[:, p_len : p_len + gen_len, :]
                    else:
                        sub_idx = torch.tensor(active, dtype=torch.long, device=self.device)
                        logits_batch = self._forward_logits(seq.index_select(0, sub_idx))[:, p_len : p_len + gen_len, :]

                    for local_pos, b in enumerate(active):
                        logits = logits_batch[local_pos]
                        if not bool(torch.isfinite(logits).all().item()):
                            has_nan_arr[b] = True
                            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                        logits = logits.float().clone()
                        if 0 <= self.mask_token_id < logits.shape[-1]:
                            logits[:, self.mask_token_id] = -float("inf")
                        probs, pred_conf, pred_ids = self._sample_tokens(
                            logits, token_temp=float(t_temps[b]), top_p=float(t_tops[b]), rng=rngs[b]
                        )
                        score, _, _ = self._compute_token_scores(probs, score_mode=modes[b])
                        score = score.clone()
                        if bias_tensors[b] is not None:
                            score = score + bias_tensors[b]
                        score = self._apply_ose_priority(
                            score, mask_bool[b], order_temp=float(order_temps[b]), rng=rngs[b], ose_mode=ose_mode
                        )
                        k_take = min(schedules[b][step_idx], int(mask_bool[b].sum().item()))
                        if k_take <= 0:
                            continue
                        sel = torch.topk(score, k=k_take).indices
                        for idx_t in sel:
                            idx = int(idx_t.item())
                            seq[b, p_len + idx] = pred_ids[idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[idx].item())
                        nfe_arr[b] += 1

        per_row_ms = float(timer.elapsed_ms) / max(1, bsz)
        results: list[dict[str, Any]] = []
        for b in range(bsz):
            out_ids = [int(t) for t in seq[b, p_len : p_len + gen_len].tolist()]
            results.append({
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "per_token_conf": conf_arr[b].tolist(),
                "nfe": nfe_arr[b],
                "latency_ms": per_row_ms,
                "has_nan": has_nan_arr[b],
            })
        return results

    def generate_with_order(
        self,
        prompt: str,
        gen_len: int = 48,
        steps: int = 24,
        order_temp: float = 0.0,
        seed: int = 0,
        order_bias: Sequence[float] | None = None,
        score_mode: str = "confidence",
        ose_mode: str = "rank",
        token_temp: float = 0.0,
        top_p: float = 1.0,
        capture_trajectory: bool = False,
    ) -> dict[str, Any]:
        p_ids = self.encode_prompt(prompt)
        canvas = [self.mask_token_id] * int(gen_len)
        m = np.ones(int(gen_len), dtype=bool)
        res = self._unmask_loop(
            p_ids, canvas, m, steps=steps, order_temp=order_temp, seed=seed,
            order_bias=order_bias, score_mode=score_mode,
            ose_mode=ose_mode, token_temp=token_temp, top_p=top_p,
            capture_trajectory=capture_trajectory,
        )
        res["prompt_ids"] = p_ids
        return res

    def generate_batch_same_prompt(
        self,
        prompt: str,
        gen_len: int = 48,
        steps: int = 24,
        order_temps: Sequence[float] | None = None,
        seeds: Sequence[int] | None = None,
        order_biases: Sequence[Sequence[float] | None] | None = None,
        score_modes: Sequence[str] | None = None,
        batch_size: int = 8,
        ose_mode: str = "rank",
        token_temps: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        n = next(
            (len(seq) for seq in (seeds, order_temps, order_biases, score_modes, token_temps, top_ps) if seq is not None),
            0,
        )
        if n == 0:
            return []
        for label, seq_arg in (
            ("seeds", seeds), ("order_temps", order_temps), ("order_biases", order_biases),
            ("score_modes", score_modes), ("token_temps", token_temps), ("top_ps", top_ps),
        ):
            if seq_arg is not None and len(seq_arg) != n:
                raise ValueError(f"{label} length {len(seq_arg)} != inferred batch length {n}")
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
        tts = list(token_temps) if token_temps is not None else [0.0] * n
        tps = list(top_ps) if top_ps is not None else [1.0] * n
        p_ids = self.encode_prompt(prompt)
        chunk = max(1, int(batch_size))
        out: list[dict[str, Any]] = []
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            k = end - start
            canvases = [[self.mask_token_id] * int(gen_len) for _ in range(k)]
            masks = [[True] * int(gen_len) for _ in range(k)]
            res_chunk = self._unmask_loop_batch(
                p_ids, canvases, masks, steps=steps,
                order_temps=ots[start:end],
                seeds=sds[start:end],
                order_biases=biases[start:end],
                score_modes=modes[start:end],
                ose_mode=ose_mode,
                token_temps=tts[start:end],
                top_ps=tps[start:end],
            )
            for r in res_chunk:
                r["prompt_ids"] = p_ids
                out.append(r)
        return out

    def repair_masked_sequence(
        self,
        prompt_ids: list[int],
        canvas_ids: list[int],
        mask_bool: Sequence[bool],
        repair_steps: int = 12,
        order_temp: float = 0.0,
        seed: int = 0,
        order_bias: Sequence[float] | None = None,
        score_mode: str = "confidence",
        ose_mode: str = "rank",
        token_temp: float = 0.0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        c_ids = [int(t) for t in canvas_ids]
        m_arr = np.asarray(mask_bool, dtype=bool)
        for i, is_m in enumerate(m_arr):
            if is_m:
                c_ids[i] = self.mask_token_id
        return self._unmask_loop(
            prompt_ids, c_ids, m_arr, steps=repair_steps, order_temp=order_temp, seed=seed,
            order_bias=order_bias, score_mode=score_mode,
            ose_mode=ose_mode, token_temp=token_temp, top_p=top_p,
        )

    def repair_batch_same_prompt(
        self,
        prompt_ids: list[int],
        canvases_ids: Sequence[Sequence[int]],
        mask_bools: Sequence[Sequence[bool]],
        repair_steps: int = 12,
        order_temps: Sequence[float] | None = None,
        seeds: Sequence[int] | None = None,
        order_biases: Sequence[Sequence[float] | None] | None = None,
        score_modes: Sequence[str] | None = None,
        batch_size: int = 8,
        ose_mode: str = "rank",
        token_temps: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        n = len(canvases_ids)
        if n == 0:
            return []
        if len(mask_bools) != n:
            raise ValueError(f"mask_bools length {len(mask_bools)} != canvases_ids length {n}")
        for label, seq_arg in (
            ("order_temps", order_temps), ("seeds", seeds), ("order_biases", order_biases),
            ("score_modes", score_modes), ("token_temps", token_temps), ("top_ps", top_ps),
        ):
            if seq_arg is not None and len(seq_arg) != n:
                raise ValueError(f"{label} length {len(seq_arg)} != canvases_ids length {n}")
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
        tts = list(token_temps) if token_temps is not None else [0.0] * n
        tps = list(top_ps) if top_ps is not None else [1.0] * n
        masked_canvases: list[list[int]] = []
        clean_masks: list[list[bool]] = []
        for canvas_ids, m_seq in zip(canvases_ids, mask_bools):
            m_list = [bool(v) for v in m_seq]
            c_ids = [self.mask_token_id if m_list[i] else int(t) for i, t in enumerate(canvas_ids)]
            masked_canvases.append(c_ids)
            clean_masks.append(m_list)
        chunk = max(1, int(batch_size))
        out: list[dict[str, Any]] = []
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            out.extend(self._unmask_loop_batch(
                prompt_ids,
                masked_canvases[start:end],
                clean_masks[start:end],
                steps=repair_steps,
                order_temps=ots[start:end],
                seeds=sds[start:end],
                order_biases=biases[start:end],
                score_modes=modes[start:end],
                ose_mode=ose_mode,
                token_temps=tts[start:end],
                top_ps=tps[start:end],
            ))
        return out

    def _remdm_loop_batch(
        self,
        prompt_ids: list[int],
        gen_len: int,
        steps: int,
        seeds: Sequence[int],
        remask_frac: float = 0.15,
        order_temp: float = 0.10,
    ) -> list[dict[str, Any]]:
        """ReMDM-style backward remasking at exact nfe == steps per trajectory."""
        torch = self._torch
        bsz = len(seeds)
        if bsz == 0:
            return []
        p_len = len(prompt_ids)
        s_eff = max(1, min(int(steps), gen_len))
        rngs = [np.random.default_rng(int(sd)) for sd in seeds]
        seqs = torch.tensor(
            [prompt_ids + [self.mask_token_id] * gen_len for _ in range(bsz)],
            dtype=torch.long, device=self.device,
        )
        mask_bool = torch.ones((bsz, gen_len), dtype=torch.bool, device=self.device)
        conf_arr = np.zeros((bsz, gen_len), dtype=np.float32)
        realized_remask_count = [0] * bsz
        has_nan = [False] * bsz
        nfe = 0

        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    if 1 <= s <= s_eff - 2 and remask_frac > 0.0:
                        # Stochastic schedule-derived Bernoulli backward remasking (fixes P0.4 deterministic-24!).
                        t_frac = float(s) / float(max(1, s_eff - 1))
                        # Cosine-like schedule peak in mid-trajectory, scaled by remask_frac.
                        sigma_t = float(remask_frac) * math.sin(math.pi * t_frac)
                        for b in range(bsz):
                            unm_idx = np.flatnonzero(~mask_bool[b].cpu().numpy())
                            if unm_idx.size <= 1:
                                continue
                            # Higher probability for lower-confidence tokens, genuine stochastic draws per token!
                            low_conf_weight = np.clip(1.0 - conf_arr[b, unm_idx], 0.05, 1.0)
                            probs_rm = np.clip(sigma_t * (0.5 + low_conf_weight), 0.0, 0.95)
                            chosen = unm_idx[rngs[b].random(unm_idx.size) < probs_rm]
                            cur_masked = int(mask_bool[b].sum().item())
                            max_allowed = max(0, gen_len - cur_masked - 1)
                            if chosen.size > max_allowed:
                                chosen = chosen[:max_allowed]
                            if chosen.size == 0:
                                continue
                            for idx_rm in chosen:
                                seqs[b, p_len + int(idx_rm)] = self.mask_token_id
                                mask_bool[b, int(idx_rm)] = True
                                conf_arr[b, int(idx_rm)] = 0.0
                            realized_remask_count[b] += int(chosen.size)

                    logits = self._forward_logits(seqs)[:, p_len : p_len + gen_len]
                    if not bool(torch.isfinite(logits).all().item()):
                        for b in range(bsz):
                            if not bool(torch.isfinite(logits[b]).all().item()):
                                has_nan[b] = True
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    logits = logits.float().clone()
                    if 0 <= self.mask_token_id < logits.shape[-1]:
                        logits[:, :, self.mask_token_id] = -float("inf")
                    probs = torch.softmax(logits, dim=-1)
                    pred_conf, pred_ids = probs.max(dim=-1)
                    rem_steps = s_eff - s
                    for b in range(bsz):
                        rem = int(mask_bool[b].sum().item())
                        if rem <= 0:
                            continue
                        scores_b = self._apply_ose_priority(
                            pred_conf[b].clone(), mask_bool[b], order_temp=float(order_temp), rng=rngs[b], ose_mode="rank"
                        )
                        k_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
                        sel = torch.topk(scores_b, k=min(k_take, rem)).indices
                        for idx_t in sel:
                            idx = int(idx_t.item())
                            seqs[b, p_len + idx] = pred_ids[b, idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[b, idx].item())
                    nfe += 1

        lat_each = float(timer.elapsed_ms) / float(bsz)
        results: list[dict[str, Any]] = []
        for b in range(bsz):
            out_ids = [int(t) for t in seqs[b, p_len : p_len + gen_len].tolist()]
            results.append({
                "prompt_ids": list(prompt_ids),
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "per_token_conf": conf_arr[b].tolist(),
                "nfe": nfe,
                "latency_ms": lat_each,
                "has_nan": has_nan[b],
                "realized_remask_count": int(realized_remask_count[b]),
            })
        return results

    def generate_remdm_batch(
        self,
        prompt: str,
        gen_len: int = 64,
        steps: int = 20,
        seeds: Sequence[int] = (0, 1, 2, 3),
        remask_frac: float = 0.15,
        order_temp: float = 0.10,
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        prompt_ids = self.encode_prompt(prompt)
        sds = [int(s) for s in seeds]
        chunk = max(1, int(batch_size))
        out: list[dict[str, Any]] = []
        for start in range(0, len(sds), chunk):
            out.extend(self._remdm_loop_batch(
                prompt_ids, gen_len=gen_len, steps=steps,
                seeds=sds[start : start + chunk], remask_frac=remask_frac, order_temp=order_temp,
            ))
        return out

    def _eb_sampler_loop_batch(
        self,
        prompt_ids: list[int],
        gen_len: int,
        steps: int,
        seeds: Sequence[int],
        gamma: float = 1.5,
        order_temp: float = 0.10,
        force_max_steps: bool = False,
    ) -> list[dict[str, Any]]:
        """EB-Sampler (arXiv:2505.24857 Eq. 2): commit prefix while sum(H) - max(H) <= gamma."""
        torch = self._torch
        bsz = len(seeds)
        if bsz == 0:
            return []
        p_len = len(prompt_ids)
        s_eff = max(1, min(int(steps), gen_len))
        rngs = [np.random.default_rng(int(sd)) for sd in seeds]
        seqs = torch.tensor(
            [prompt_ids + [self.mask_token_id] * gen_len for _ in range(bsz)],
            dtype=torch.long, device=self.device,
        )
        mask_bool = torch.ones((bsz, gen_len), dtype=torch.bool, device=self.device)
        conf_arr = np.zeros((bsz, gen_len), dtype=np.float32)
        has_nan = [False] * bsz
        per_b_nfe = [0] * bsz
        hit_step_cap = [False] * bsz

        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    active_b = [b for b in range(bsz) if bool(mask_bool[b].any().item())]
                    if not active_b:
                        break
                    # Fix M18: only forward active unfinished rows!
                    if len(active_b) == bsz:
                        logits_all = self._forward_logits(seqs)[:, p_len : p_len + gen_len]
                    else:
                        sub_idx = torch.tensor(active_b, dtype=torch.long, device=self.device)
                        logits_all = self._forward_logits(seqs.index_select(0, sub_idx))[:, p_len : p_len + gen_len]
                    rem_steps = s_eff - s
                    for loc_i, b in enumerate(active_b):
                        logits = logits_all[loc_i]
                        if not bool(torch.isfinite(logits).all().item()):
                            has_nan[b] = True
                            logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                        logits = logits.float().clone()
                        if 0 <= self.mask_token_id < logits.shape[-1]:
                            logits[:, self.mask_token_id] = -float("inf")
                        probs = torch.softmax(logits, dim=-1)
                        pred_conf, pred_ids = probs.max(dim=-1)
                        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                        rem = int(mask_bool[b].sum().item())
                        if rem <= 0:
                            continue
                        per_b_nfe[b] += 1
                        scores_b = self._apply_ose_priority(
                            pred_conf.clone(), mask_bool[b], order_temp=float(order_temp), rng=rngs[b], ose_mode="rank"
                        )
                        sorted_idx = torch.argsort(scores_b, descending=True, stable=True)[:rem]
                        ent_vals = ent[sorted_idx].cpu().numpy()
                        k_eb = 1
                        sum_h = float(ent_vals[0])
                        max_h = float(ent_vals[0])
                        for ev_raw in ent_vals[1:]:
                            ev = float(ev_raw)
                            cand_sum = sum_h + ev
                            cand_max = max(max_h, ev)
                            if (cand_sum - cand_max) <= float(gamma):
                                sum_h = cand_sum
                                max_h = cand_max
                                k_eb += 1
                            else:
                                break
                        if rem_steps <= 1 and rem > k_eb:
                            k_take = rem
                            hit_step_cap[b] = True
                        elif force_max_steps:
                            min_take = max(1, (rem + rem_steps - 1) // rem_steps)
                            if min_take > k_eb:
                                hit_step_cap[b] = True
                            k_take = min(rem, max(min_take, k_eb))
                        else:
                            k_take = min(rem, k_eb)
                        for idx_t in sorted_idx[:k_take]:
                            idx = int(idx_t.item())
                            seqs[b, p_len + idx] = pred_ids[idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[idx].item())

        lat_each = float(timer.elapsed_ms) / float(bsz)
        results: list[dict[str, Any]] = []
        for b in range(bsz):
            out_ids = [int(t) for t in seqs[b, p_len : p_len + gen_len].tolist()]
            results.append({
                "prompt_ids": list(prompt_ids),
                "token_ids": out_ids,
                "text": self.decode(out_ids),
                "per_token_conf": conf_arr[b].tolist(),
                "nfe": per_b_nfe[b],
                "latency_ms": lat_each,
                "has_nan": has_nan[b],
                "hit_step_cap": bool(hit_step_cap[b]),
            })
        return results

    def generate_eb_sampler_batch(
        self,
        prompt: str,
        gen_len: int = 64,
        steps: int = 20,
        seeds: Sequence[int] = (0, 1, 2, 3),
        gamma: float = 1.5,
        order_temp: float = 0.10,
        batch_size: int = 4,
        force_max_steps: bool = False,
    ) -> list[dict[str, Any]]:
        prompt_ids = self.encode_prompt(prompt)
        sds = [int(s) for s in seeds]
        chunk = max(1, int(batch_size))
        out: list[dict[str, Any]] = []
        for start in range(0, len(sds), chunk):
            out.extend(self._eb_sampler_loop_batch(
                prompt_ids, gen_len=gen_len, steps=steps,
                seeds=sds[start : start + chunk], gamma=gamma, order_temp=order_temp,
                force_max_steps=force_max_steps,
            ))
        return out

    def peak_vram_gib(self) -> float:
        if not self._torch.cuda.is_available():
            return 0.0
        return float(self._torch.cuda.max_memory_allocated() / (1024**3))


class MockDiffusionBackend:
    """Fast deterministic CPU mock for testing MaskCross, EvoTeam, and R3/R4 pipelines."""

    def __init__(self, vocab_size: int = 64, mask_token_id: int = 126336, seed: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.mask_token_id = int(mask_token_id)
        self.model_id = "mock-dllm"
        self.dtype_label = "mock-cpu"
        self.is_dream = False
        self.seed = int(seed)

    def encode_prompt(self, prompt: str) -> list[int]:
        return [1 + (ord(c) % (self.vocab_size - 2)) for c in prompt[:16]]

    def decode(self, token_ids: Sequence[int]) -> str:
        # Map digits 1..4 cleanly for Sudoku smoke checks.
        chars = []
        for i, t in enumerate(token_ids):
            if int(t) == self.mask_token_id:
                chars.append("_")
            elif 10 <= int(t) <= 13:
                chars.append(str(int(t) - 9))
            else:
                chars.append(str((int(t) % 4) + 1))
            if (i + 1) % 4 == 0:
                chars.append("\n")
            else:
                chars.append(" ")
        return "".join(chars).strip()

    def generate_with_order(
        self,
        prompt: str,
        gen_len: int = 16,
        steps: int = 8,
        order_temp: float = 0.0,
        seed: int = 0,
        order_bias: Sequence[float] | None = None,
        score_mode: str = "confidence",
        ose_mode: str = "rank",
        token_temp: float = 0.0,
        top_p: float = 1.0,
        capture_trajectory: bool = False,
    ) -> dict[str, Any]:
        mode_off = 0 if score_mode == "confidence" else (hash(score_mode) & 0xFF)
        ose_off = 0 if ose_mode == "rank" else 17
        tt_off = int(round(float(token_temp) * 1000)) * 13 + int(round(float(top_p) * 100)) * 7
        bias_off = 0 if order_bias is None else int(round(sum(abs(float(x)) for x in order_bias) * 100))
        rng = np.random.default_rng(self.seed + seed * 37 + int(order_temp * 100) + len(prompt) + mode_off + ose_off + tt_off + bias_off)
        toks = [int(rng.integers(10, 14)) for _ in range(gen_len)]
        confs = rng.uniform(0.3, 0.99, size=gen_len).tolist()
        out: dict[str, Any] = {
            "prompt_ids": self.encode_prompt(prompt),
            "token_ids": toks,
            "text": self.decode(toks),
            "per_token_conf": confs,
            "nfe": min(steps, gen_len),
            "latency_ms": float(steps * 1.5),
            "has_nan": False,
        }
        if capture_trajectory:
            h_raw = rng.normal(size=(gen_len, 16)).astype(np.float32)
            h_norm = h_raw / np.maximum(np.linalg.norm(h_raw, axis=-1, keepdims=True), 1e-8)
            out["trajectory"] = {
                "conf": np.asarray(confs, dtype=np.float32),
                "margin": rng.uniform(0.05, 0.95, size=gen_len).astype(np.float32),
                "entropy": rng.uniform(0.01, 0.8, size=gen_len).astype(np.float32),
                "rev_time": np.linspace(0.0, 1.0, gen_len, dtype=np.float32),
                "flip_cnt": rng.uniform(0.0, 0.5, size=gen_len).astype(np.float32),
                "hid_drift": rng.uniform(0.0, 0.5, size=gen_len).astype(np.float32),
                "hid_curv": rng.uniform(0.0, 0.5, size=gen_len).astype(np.float32),
                "final_hidden": h_norm.astype(np.float16),
            }
        return out

    def generate_batch_same_prompt(
        self,
        prompt: str,
        gen_len: int = 16,
        steps: int = 8,
        order_temps: Sequence[float] | None = None,
        seeds: Sequence[int] | None = None,
        order_biases: Sequence[Sequence[float] | None] | None = None,
        score_modes: Sequence[str] | None = None,
        batch_size: int = 8,
        ose_mode: str = "rank",
        token_temps: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        n = next(
            (len(seq) for seq in (seeds, order_temps, order_biases, score_modes, token_temps) if seq is not None),
            0,
        )
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
        tts = list(token_temps) if token_temps is not None else [0.0] * n
        tps = list(top_ps) if top_ps is not None else [1.0] * n
        return [
            self.generate_with_order(
                prompt, gen_len=gen_len, steps=steps, order_temp=ots[i], seed=sds[i],
                order_bias=biases[i], score_mode=modes[i],
                ose_mode=ose_mode, token_temp=tts[i], top_p=tps[i],
            )
            for i in range(n)
        ]

    def repair_masked_sequence(
        self,
        prompt_ids: list[int],
        canvas_ids: list[int],
        mask_bool: Sequence[bool],
        repair_steps: int = 8,
        order_temp: float = 0.0,
        seed: int = 0,
        order_bias: Sequence[float] | None = None,
        score_mode: str = "confidence",
        ose_mode: str = "rank",
        token_temp: float = 0.0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(
            self.seed + seed * 101 + repair_steps + int(round(token_temp * 1000)) + (0 if ose_mode == "rank" else 19)
        )
        out = [int(t) for t in canvas_ids]
        confs = [1.0] * len(out)
        n_masked = 0
        for i, is_m in enumerate(mask_bool):
            if is_m:
                out[i] = int(rng.integers(10, 14))
                confs[i] = float(rng.uniform(0.4, 0.95))
                n_masked += 1
        return {
            "token_ids": out,
            "text": self.decode(out),
            "per_token_conf": confs,
            "nfe": min(repair_steps, max(1, n_masked)) if n_masked else 0,
            "latency_ms": float(repair_steps * 1.2),
            "has_nan": False,
        }

    def repair_batch_same_prompt(
        self,
        prompt_ids: list[int],
        canvases_ids: Sequence[Sequence[int]],
        mask_bools: Sequence[Sequence[bool]],
        repair_steps: int = 8,
        order_temps: Sequence[float] | None = None,
        seeds: Sequence[int] | None = None,
        order_biases: Sequence[Sequence[float] | None] | None = None,
        score_modes: Sequence[str] | None = None,
        batch_size: int = 8,
        ose_mode: str = "rank",
        token_temps: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        n = len(canvases_ids)
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
        tts = list(token_temps) if token_temps is not None else [0.0] * n
        tps = list(top_ps) if top_ps is not None else [1.0] * n
        return [
            self.repair_masked_sequence(
                prompt_ids, list(canvases_ids[i]), mask_bools[i], repair_steps=repair_steps,
                order_temp=ots[i], seed=sds[i], order_bias=biases[i], score_mode=modes[i],
                ose_mode=ose_mode, token_temp=tts[i], top_p=tps[i],
            )
            for i in range(n)
        ]

    def generate_remdm_batch(
        self,
        prompt: str,
        gen_len: int = 16,
        steps: int = 8,
        seeds: Sequence[int] = (0, 1, 2, 3),
        remask_frac: float = 0.15,
        order_temp: float = 0.10,
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        _ = batch_size
        out = []
        n_rm_est = max(1, int(round(float(remask_frac) * max(1, gen_len // 2)))) if (remask_frac > 0.0 and steps >= 3) else 0
        for sd in seeds:
            r = self.generate_with_order(prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=int(sd) + 50000, score_mode="remdm")
            r["realized_remask_count"] = n_rm_est
            out.append(r)
        return out

    def generate_eb_sampler_batch(
        self,
        prompt: str,
        gen_len: int = 16,
        steps: int = 8,
        seeds: Sequence[int] = (0, 1, 2, 3),
        gamma: float = 1.5,
        order_temp: float = 0.10,
        batch_size: int = 4,
        force_max_steps: bool = False,
    ) -> list[dict[str, Any]]:
        _ = (gamma, batch_size, force_max_steps)
        out = []
        for sd in seeds:
            r = self.generate_with_order(prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=int(sd) + 60000, score_mode="eb_sampler")
            r["nfe"] = max(1, min(steps, max(1, int(steps) - 1)))
            r["hit_step_cap"] = False
            out.append(r)
        return out

    def peak_vram_gib(self) -> float:
        return 0.0
