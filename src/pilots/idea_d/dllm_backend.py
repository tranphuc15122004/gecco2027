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

    def _forward_logits(self, input_ids):
        out = self.model(input_ids)
        logits = out.logits
        if self.is_dream:
            logits = self._torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits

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
    ) -> dict[str, Any]:
        torch = self._torch
        rng = np.random.default_rng(seed)
        gen_len = len(canvas_ids)
        p_len = len(prompt_ids)
        bias_t = self._prepare_bias_tensor(order_bias, gen_len)

        seq = torch.tensor([prompt_ids + canvas_ids], dtype=torch.long, device=self.device)
        mask_bool = torch.tensor(initial_mask, dtype=torch.bool, device=self.device)
        conf_arr = np.ones(gen_len, dtype=np.float32)
        nfe = 0
        has_nan = False

        remaining = int(mask_bool.sum().item())
        if remaining == 0:
            return {
                "token_ids": [int(t) for t in canvas_ids],
                "text": self.decode(canvas_ids),
                "per_token_conf": conf_arr.tolist(),
                "nfe": 0,
                "latency_ms": 0.0,
                "has_nan": False,
            }

        schedule = _build_step_schedule(remaining, steps)

        with CUDATimer() as timer:
            with torch.inference_mode():
                for k_step in schedule:
                    if k_step <= 0:
                        continue
                    logits = self._forward_logits(seq)[0, p_len : p_len + gen_len]
                    if not bool(torch.isfinite(logits).all().item()):
                        has_nan = True
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    logits = logits.float().clone()
                    if 0 <= self.mask_token_id < logits.shape[-1]:
                        logits[:, self.mask_token_id] = -float("inf")
                    probs = torch.softmax(logits, dim=-1)
                    score, pred_conf, pred_ids = self._compute_token_scores(probs, score_mode=score_mode)

                    score = score.clone()
                    if bias_t is not None:
                        score = score + bias_t
                    # Plackett-Luce / Gumbel perturbation of unmasking priority (OSE).
                    if order_temp > 0.0:
                        u = np.clip(rng.random(gen_len), 1e-6, 1.0 - 1e-6)
                        gumbel = -np.log(-np.log(u))
                        score = score + torch.tensor(order_temp * gumbel, dtype=score.dtype, device=self.device)

                    score = score.masked_fill(~mask_bool, -1e9)
                    k_take = min(k_step, int(mask_bool.sum().item()))
                    if k_take <= 0:
                        break
                    sel = torch.topk(score, k=k_take).indices
                    for idx_t in sel:
                        idx = int(idx_t.item())
                        seq[0, p_len + idx] = pred_ids[idx]
                        mask_bool[idx] = False
                        conf_arr[idx] = float(pred_conf[idx].item())
                    nfe += 1

        out_ids = [int(t) for t in seq[0, p_len : p_len + gen_len].tolist()]
        return {
            "token_ids": out_ids,
            "text": self.decode(out_ids),
            "per_token_conf": conf_arr.tolist(),
            "nfe": nfe,
            "latency_ms": float(timer.elapsed_ms),
            "has_nan": has_nan,
        }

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
    ) -> list[dict[str, Any]]:
        torch = self._torch
        bsz = len(canvases_ids)
        if bsz == 0:
            return []
        gen_len = len(canvases_ids[0])
        p_len = len(prompt_ids)
        biases = list(order_biases) if order_biases is not None else [None] * bsz
        modes = list(score_modes) if score_modes is not None else ["confidence"] * bsz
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
                        probs = torch.softmax(logits, dim=-1)
                        score, pred_conf, pred_ids = self._compute_token_scores(probs, score_mode=modes[b])
                        score = score.clone()
                        if bias_tensors[b] is not None:
                            score = score + bias_tensors[b]
                        ot = float(order_temps[b])
                        if ot > 0.0:
                            u = np.clip(rngs[b].random(gen_len), 1e-6, 1.0 - 1e-6)
                            gumbel = -np.log(-np.log(u))
                            score = score + torch.tensor(ot * gumbel, dtype=score.dtype, device=self.device)

                        score = score.masked_fill(~mask_bool[b], -1e9)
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
    ) -> dict[str, Any]:
        p_ids = self.encode_prompt(prompt)
        canvas = [self.mask_token_id] * int(gen_len)
        m = np.ones(int(gen_len), dtype=bool)
        res = self._unmask_loop(
            p_ids, canvas, m, steps=steps, order_temp=order_temp, seed=seed,
            order_bias=order_bias, score_mode=score_mode,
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
    ) -> list[dict[str, Any]]:
        n = next(
            (len(seq) for seq in (seeds, order_temps, order_biases, score_modes) if seq is not None),
            0,
        )
        if n == 0:
            return []
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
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
    ) -> dict[str, Any]:
        c_ids = [int(t) for t in canvas_ids]
        m_arr = np.asarray(mask_bool, dtype=bool)
        for i, is_m in enumerate(m_arr):
            if is_m:
                c_ids[i] = self.mask_token_id
        return self._unmask_loop(
            prompt_ids, c_ids, m_arr, steps=repair_steps, order_temp=order_temp, seed=seed,
            order_bias=order_bias, score_mode=score_mode,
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
    ) -> list[dict[str, Any]]:
        n = len(canvases_ids)
        if n == 0:
            return []
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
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
        has_nan = [False] * bsz
        nfe = 0

        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    if 1 <= s <= s_eff - 2 and remask_frac > 0.0:
                        for b in range(bsz):
                            unm_idx = np.flatnonzero(~mask_bool[b].cpu().numpy())
                            if unm_idx.size == 0:
                                continue
                            max_rm = max(0, (s_eff - s) - int(mask_bool[b].sum().item()))
                            n_rm = min(max(1, int(round(remask_frac * unm_idx.size))), max_rm, int(unm_idx.size))
                            if n_rm <= 0:
                                continue
                            order_rm = np.argsort(conf_arr[b, unm_idx])[:n_rm]
                            for idx_rm in unm_idx[order_rm]:
                                seqs[b, p_len + int(idx_rm)] = self.mask_token_id
                                mask_bool[b, int(idx_rm)] = True
                                conf_arr[b, int(idx_rm)] = 0.0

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
                    scores = pred_conf.clone()
                    if order_temp > 0.0:
                        g_rows = []
                        for rng in rngs:
                            u = np.clip(rng.random(gen_len), 1e-6, 1.0 - 1e-6)
                            g_rows.append(float(order_temp) * (-np.log(-np.log(u))))
                        scores = scores + torch.tensor(np.stack(g_rows, axis=0), dtype=scores.dtype, device=self.device)
                    scores = scores.masked_fill(~mask_bool, -1e9)
                    rem_steps = s_eff - s
                    for b in range(bsz):
                        rem = int(mask_bool[b].sum().item())
                        if rem <= 0:
                            continue
                        k_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
                        sel = torch.topk(scores[b], k=min(k_take, rem)).indices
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
    ) -> list[dict[str, Any]]:
        """EB-Sampler-style entropy-bounded parallel commit guaranteeing nfe <= steps."""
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

        with CUDATimer() as timer:
            with torch.inference_mode():
                for s in range(s_eff):
                    if not bool(mask_bool.any().item()):
                        break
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
                    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                    scores = pred_conf.clone()
                    if order_temp > 0.0:
                        g_rows = []
                        for rng in rngs:
                            u = np.clip(rng.random(gen_len), 1e-6, 1.0 - 1e-6)
                            g_rows.append(float(order_temp) * (-np.log(-np.log(u))))
                        scores = scores + torch.tensor(np.stack(g_rows, axis=0), dtype=scores.dtype, device=self.device)
                    scores = scores.masked_fill(~mask_bool, -1e9)
                    rem_steps = s_eff - s
                    for b in range(bsz):
                        rem = int(mask_bool[b].sum().item())
                        if rem <= 0:
                            continue
                        per_b_nfe[b] += 1
                        min_take = rem if rem_steps <= 1 else max(1, (rem + rem_steps - 1) // rem_steps)
                        sorted_idx = torch.argsort(scores[b], descending=True)[:rem]
                        ent_vals = ent[b, sorted_idx].cpu().numpy()
                        cum = 0.0
                        k_eb = 0
                        for ev in ent_vals:
                            if k_eb >= min_take and cum + float(ev) > float(gamma):
                                break
                            cum += float(ev)
                            k_eb += 1
                        k_take = min(rem, max(min_take, k_eb))
                        for idx_t in sorted_idx[:k_take]:
                            idx = int(idx_t.item())
                            seqs[b, p_len + idx] = pred_ids[b, idx]
                            mask_bool[b, idx] = False
                            conf_arr[b, idx] = float(pred_conf[b, idx].item())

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
    ) -> list[dict[str, Any]]:
        prompt_ids = self.encode_prompt(prompt)
        sds = [int(s) for s in seeds]
        chunk = max(1, int(batch_size))
        out: list[dict[str, Any]] = []
        for start in range(0, len(sds), chunk):
            out.extend(self._eb_sampler_loop_batch(
                prompt_ids, gen_len=gen_len, steps=steps,
                seeds=sds[start : start + chunk], gamma=gamma, order_temp=order_temp,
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
    ) -> dict[str, Any]:
        mode_off = 0 if score_mode == "confidence" else (hash(score_mode) & 0xFF)
        bias_off = 0 if order_bias is None else int(round(sum(abs(float(x)) for x in order_bias) * 100))
        rng = np.random.default_rng(self.seed + seed * 37 + int(order_temp * 100) + len(prompt) + mode_off + bias_off)
        toks = [int(rng.integers(10, 14)) for _ in range(gen_len)]
        confs = rng.uniform(0.3, 0.99, size=gen_len).tolist()
        return {
            "prompt_ids": self.encode_prompt(prompt),
            "token_ids": toks,
            "text": self.decode(toks),
            "per_token_conf": confs,
            "nfe": min(steps, gen_len),
            "latency_ms": float(steps * 1.5),
            "has_nan": False,
        }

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
    ) -> list[dict[str, Any]]:
        n = next(
            (len(seq) for seq in (seeds, order_temps, order_biases, score_modes) if seq is not None),
            0,
        )
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
        return [
            self.generate_with_order(
                prompt, gen_len=gen_len, steps=steps, order_temp=ots[i], seed=sds[i],
                order_bias=biases[i], score_mode=modes[i],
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
    ) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed + seed * 101 + repair_steps)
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
    ) -> list[dict[str, Any]]:
        n = len(canvases_ids)
        ots = list(order_temps) if order_temps is not None else [0.0] * n
        sds = list(seeds) if seeds is not None else list(range(n))
        biases = list(order_biases) if order_biases is not None else [None] * n
        modes = list(score_modes) if score_modes is not None else ["confidence"] * n
        return [
            self.repair_masked_sequence(
                prompt_ids, list(canvases_ids[i]), mask_bools[i], repair_steps=repair_steps,
                order_temp=ots[i], seed=sds[i], order_bias=biases[i], score_mode=modes[i],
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
        _ = (remask_frac, batch_size)
        return [
            self.generate_with_order(prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=int(sd) + 50000, score_mode="remdm")
            for sd in seeds
        ]

    def generate_eb_sampler_batch(
        self,
        prompt: str,
        gen_len: int = 16,
        steps: int = 8,
        seeds: Sequence[int] = (0, 1, 2, 3),
        gamma: float = 1.5,
        order_temp: float = 0.10,
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        _ = (gamma, batch_size)
        out = []
        for sd in seeds:
            r = self.generate_with_order(prompt, gen_len=gen_len, steps=steps, order_temp=order_temp, seed=int(sd) + 60000, score_mode="eb_sampler")
            r["nfe"] = max(1, min(steps, max(1, int(steps) - 1)))
            out.append(r)
        return out

    def peak_vram_gib(self) -> float:
        return 0.0
