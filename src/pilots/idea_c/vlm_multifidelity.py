"""Non-inverted Real VLM Multi-Fidelity benchmark for Idea C (3B draft vs 7B BF16 oracle)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from pilots.common.cache import EvalCache, make_cache_key
from pilots.idea_b.minigrid_domain import (
    MiniGridPanelItem,
    generate_minigrid_panel,
    genome_to_vector,
    render_presentation,
)


class RealVLMMultiFidelityDomain:
    """Draft judge = Qwen2.5-VL-3B (1-frame/compact); Oracle = Qwen2.5-VL-7B BF16 (4-frame)."""

    def __init__(
        self,
        items: list[MiniGridPanelItem],
        draft_backend: Any | None,
        oracle_backend: Any | None,
        cache: EvalCache,
        n_bins: int = 4,
        oracle_cache: EvalCache | None = None,
    ) -> None:
        self.items = items
        self.draft_backend = draft_backend
        self.oracle_backend = oracle_backend
        self.cache = cache
        self.oracle_cache = oracle_cache
        self.n_bins = int(n_bins)

    def _eval_with_backend(self, genome: Sequence[int], backend: Any, tag: str, single_frame: bool) -> dict[str, Any]:
        # Key oracle entries strictly by tag+genome+n_items so A4000 can reload 3090's
        # pre-extracted 7B oracle cache even when oracle_backend=None!
        key = make_cache_key({
            "idea": "c",
            "tag": tag,
            "genome": list(genome),
            "n_items": len(self.items),
        })
        if tag == "oracle_7b_4f" and self.oracle_cache is not None:
            cached = self.oracle_cache.get(key)
            if cached is not None:
                return cached
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if backend is None:
            raise KeyError(f"Missing cache entry for {tag} (key={key[:12]}) and no live backend attached")

        imgs, prompts = [], []
        for it in self.items:
            if single_frame:
                compact_it = MiniGridPanelItem(
                    item_id=it.item_id,
                    group_idx=it.group_idx,
                    env_name=it.env_name,
                    label=it.label,
                    frames=[it.frames[-1]],
                )
                im, pr = render_presentation(compact_it, genome)
            else:
                im, pr = render_presentation(it, genome)
            imgs.append(im)
            prompts.append(pr)
        res = backend.score_binary(imgs, prompts)
        ys = [int(it.label) for it in self.items]
        preds = [int(r["verdict"]) for r in res]
        p_pos = [float(r["p_pos"]) for r in res]
        g0 = [p_pos[i] for i, it in enumerate(self.items) if it.group_idx == 0]
        g1 = [p_pos[i] for i, it in enumerate(self.items) if it.group_idx == 1]
        # Fitness = judge error rate (consistent with stress-testing); descriptor = group mean p_pos.
        err_rate = float(np.mean([p != y for p, y in zip(preds, ys)]))
        mean_conf = float(np.mean([abs(p - 0.5) * 2.0 for p in p_pos]))
        out = {
            "fitness": err_rate,
            "desc": [float(np.mean(g0)), float(np.mean(g1))],
            "judge_conf": mean_conf,
            "has_nan": any(bool(r.get("has_nan")) for r in res),
        }
        self.cache.put(key, out, latency_ms=float(sum(r.get("latency_ms", 0.0) for r in res)))
        return out

    def eval_draft(self, genome: Sequence[int]) -> dict[str, Any]:
        return self._eval_with_backend(genome, self.draft_backend, "draft_3b_1f", single_frame=True)

    def eval_oracle(self, genome: Sequence[int]) -> dict[str, Any]:
        return self._eval_with_backend(genome, self.oracle_backend, "oracle_7b_4f", single_frame=False)

    def cell_from_desc(self, desc: Sequence[float]) -> tuple[int, int]:
        return (
            min(self.n_bins - 1, max(0, int(desc[0] * self.n_bins))),
            min(self.n_bins - 1, max(0, int(desc[1] * self.n_bins))),
        )

    @staticmethod
    def features_from_draft(genome: Sequence[int], draft_out: dict[str, Any]) -> np.ndarray:
        return np.array(
            [draft_out["desc"][0], draft_out["desc"][1], draft_out["judge_conf"]],
            dtype=np.float64,
        )

    @staticmethod
    def genome_vec(genome: Sequence[int]) -> np.ndarray:
        return np.asarray(genome_to_vector(genome), dtype=np.float64)


def make_default_vlm_mf_items(k_per_group: int = 8, seed: int = 0) -> list[MiniGridPanelItem]:
    return generate_minigrid_panel(("DoorKey", "LavaGap"), k_per_group=k_per_group, seed=seed)
