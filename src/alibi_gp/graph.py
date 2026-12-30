"""Remediated bidirectional sparse token graph construction for Alibi-GP (M5, M6, M10, M11)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

FEATURES: tuple[str, ...] = (
    "conf",
    "margin",
    "entropy",
    "rev_time",
    "flip_cnt",
    "hid_drift",
    "hid_curv",
    "lex_deg",
    "rel_pos",
)

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "all", "can", "will", "one",
    "each", "which", "their", "then", "than", "into", "out", "about", "there",
    "what", "when", "where", "who", "how", "why", "its", "his", "her", "our",
    "your", "they", "them", "been", "being", "also", "very", "just", "now",
})


@dataclass
class TokenGraph:
    """Domain-general bidirectional sparse token graph G(x) over a frozen draft."""

    token_ids: list[int]
    token_texts: list[str]
    node_features: np.ndarray  # [L, 9] float32 in [0, 1]
    feature_map: dict[str, np.ndarray]
    eligible_mask: np.ndarray  # [L] bool (True = reasoning token not in F or EOS/pad)
    answer_mask: np.ndarray    # [L] bool (True = designated answer/tail region F)
    eos_mask: np.ndarray       # [L] bool (True = EOS/pad invisible token excluded from both)
    adj: dict[str, dict[str, list[list[int]]]]
    token_categories: list[str]  # "digit" | "punct_op" | "alpha" | "other"
    length: int


def _normalize_literal(text: str) -> str | None:
    """Keep mixed identifiers intact (e.g. 'x2' != '2') to avoid false lexical edges (M11)."""
    stripped = text.strip().lower()
    if not stripped:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", stripped):
        return stripped
    ident = re.sub(r"[^a-z0-9_]", "", stripped)
    if len(ident) >= 2 and ident not in _STOPWORDS:
        return ident
    return None


def _categorize_token(text: str) -> str:
    """Keep mixed alphanumeric identifiers in 'alpha', only pure numerals in 'digit' (M11)."""
    s = text.strip()
    if not s:
        return "other"
    if re.fullmatch(r"-?\d+(?:[.,]\d+)?", s):
        return "digit"
    if all(not ch.isalnum() for ch in s):
        return "punct_op"
    if any(ch.isalpha() for ch in s):
        return "alpha"
    return "other"


def _find_answer_mask(token_texts: Sequence[str], eos_mask: np.ndarray, answer_tail_len: int) -> np.ndarray:
    """Recognize both '####' (GSM8K) and '\\boxed{' (MATH) markers, falling back to trailing active tokens (M5)."""
    L = len(token_texts)
    ans = np.zeros(L, dtype=bool)
    if L == 0 or answer_tail_len <= 0:
        return ans
    joined = ""
    char_spans: list[tuple[int, int]] = []
    for i, t in enumerate(token_texts):
        s = len(joined)
        if not eos_mask[i]:
            joined += t
        char_spans.append((s, len(joined)))
    marker_pos = max(joined.rfind("####"), joined.rfind("\\boxed{"))
    if marker_pos >= 0:
        for i, (start, end) in enumerate(char_spans):
            if not eos_mask[i] and end > marker_pos:
                ans[i] = True
        return ans
    active_idx = np.flatnonzero(~eos_mask)
    if active_idx.size > 0:
        tail = active_idx[max(0, active_idx.size - int(answer_tail_len)) :]
        ans[tail] = True
    return ans


def _cap_and_split_dirs(
    raw_neighbors: list[list[tuple[int, int]]],
    k_deg: int,
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    both_list: list[list[int]] = []
    up_list: list[list[int]] = []
    down_list: list[list[int]] = []
    for i, nbrs in enumerate(raw_neighbors):
        seen: dict[int, int] = {}
        for dist, j in nbrs:
            if j == i:
                continue
            if j not in seen or dist < seen[j]:
                seen[j] = dist
        ranked = sorted(seen.items(), key=lambda kv: (kv[1], kv[0]))[:k_deg]
        ids_sorted = sorted(j for j, _ in ranked)
        both_list.append(ids_sorted)
        up_list.append([j for j in ids_sorted if j < i])
        down_list.append([j for j in ids_sorted if j > i])
    return both_list, up_list, down_list


def _compute_hid_neighbors(
    final_hidden: np.ndarray,
    eligible_mask: np.ndarray,
    k_deg: int,
    hid_percentile: float,
) -> list[list[int]]:
    L = int(final_hidden.shape[0])
    out: list[list[int]] = [[] for _ in range(L)]
    if L <= 1:
        return out
    h = np.asarray(final_hidden, dtype=np.float32)
    if not np.all(np.isfinite(h)):
        raise ValueError("Non-finite values detected in final_hidden")
    norms = np.linalg.norm(h, axis=-1, keepdims=True)
    h = h / np.maximum(norms, 1e-8)

    elig_idx = np.flatnonzero(eligible_mask)
    if elig_idx.size <= 1:
        return out

    h_e = h[elig_idx]
    M = int(h_e.shape[0])
    sim = h_e @ h_e.T
    np.fill_diagonal(sim, -np.inf)
    tri = sim[np.triu_indices(M, k=1)]
    thresh = float(np.percentile(tri, hid_percentile)) if tri.size > 0 else 1.0
    for local_i, i in enumerate(elig_idx):
        row = sim[local_i]
        cand = np.flatnonzero(row >= thresh)
        if cand.size == 0:
            continue
        ranked = sorted(
            ((float(row[c]), -abs(int(elig_idx[c]) - int(i)), -int(elig_idx[c]), int(elig_idx[c])) for c in cand),
            reverse=True,
        )[:k_deg]
        out[int(i)] = sorted(x[3] for x in ranked)
    return out


def build_token_graph(
    token_ids: Sequence[int],
    tokenizer_decode_fn: Callable[[Sequence[int]], str],
    trajectory: dict[str, np.ndarray] | None,
    answer_tail_len: int = 16,
    k_deg: int = 8,
    span_w: int = 4,
    hid_percentile: float = 80.0,
    special_token_ids: Sequence[int] | None = None,
    require_trajectory: bool = False,
) -> TokenGraph:
    """Build domain-general bidirectional sparse token graph G(x) excluding EOS/pad tokens."""
    toks = [int(t) for t in token_ids]
    L = len(toks)
    tok_texts = [tokenizer_decode_fn([t]) for t in toks]
    tok_cats = [_categorize_token(s) for s in tok_texts]
    special_set = set(int(x) for x in special_token_ids) if special_token_ids is not None else set()
    eos_mask = np.array([(t in special_set) for t in toks], dtype=bool)
    ans_mask = _find_answer_mask(tok_texts, eos_mask=eos_mask, answer_tail_len=answer_tail_len)
    elig_mask = (~ans_mask) & (~eos_mask)

    if require_trajectory and trajectory is None:
        raise ValueError("trajectory is required when require_trajectory=True")

    def _get(name: str, default: float) -> np.ndarray:
        if trajectory is None or name not in trajectory:
            if require_trajectory:
                raise ValueError(f"Missing required trajectory feature {name!r}")
            return np.full(L, default, dtype=np.float32)
        arr = np.asarray(trajectory[name], dtype=np.float32)
        if arr.shape[0] != L:
            raise ValueError(f"Trajectory feature {name!r} has len {arr.shape[0]} != {L}")
        if require_trajectory and not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in trajectory feature {name!r}")
        return np.clip(np.nan_to_num(arr, nan=default, posinf=1.0, neginf=0.0), 0.0, 1.0)

    conf = _get("conf", 0.5)
    margin = _get("margin", 0.5)
    entropy = _get("entropy", 0.0)
    rev_time = _get("rev_time", 0.5)
    flip_cnt = _get("flip_cnt", 0.0)
    hid_drift = _get("hid_drift", 0.0)
    hid_curv = _get("hid_curv", 0.0)

    buckets: dict[str, list[int]] = {}
    for i in range(L):
        if not elig_mask[i]:
            continue
        key = _normalize_literal(tok_texts[i])
        if key is not None:
            buckets.setdefault(key, []).append(i)

    lex_raw: list[list[tuple[int, int]]] = [[] for _ in range(L)]
    lex_deg_arr = np.zeros(L, dtype=np.float32)
    denom = float(max(1, int(elig_mask.sum()) - 1))
    for positions in buckets.values():
        if len(positions) <= 1:
            continue
        for i in positions:
            lex_deg_arr[i] = float(len(positions) - 1) / denom
            for j in positions:
                if j != i:
                    lex_raw[i].append((abs(i - j), j))
    lex_deg = np.clip(lex_deg_arr, 0.0, 1.0)
    rel_pos = np.linspace(0.0, 1.0, L, dtype=np.float32) if L > 1 else np.zeros(L, dtype=np.float32)

    span_raw: list[list[tuple[int, int]]] = [[] for _ in range(L)]
    for i in range(L):
        if not elig_mask[i]:
            continue
        lo = max(0, i - span_w)
        hi = min(L, i + span_w + 1)
        for j in range(lo, hi):
            if j != i and elig_mask[j]:
                span_raw[i].append((abs(i - j), j))

    hid_both: list[list[int]] = [[] for _ in range(L)]
    if trajectory is not None and "final_hidden" in trajectory:
        hid_both = _compute_hid_neighbors(trajectory["final_hidden"], elig_mask, k_deg=k_deg, hid_percentile=hid_percentile)
    elif require_trajectory:
        raise ValueError("Missing required trajectory field 'final_hidden'")
    hid_up = [[j for j in nbrs if j < i] for i, nbrs in enumerate(hid_both)]
    hid_down = [[j for j in nbrs if j > i] for i, nbrs in enumerate(hid_both)]

    lex_both, lex_up, lex_down = _cap_and_split_dirs(lex_raw, k_deg=k_deg)
    span_both, span_up, span_down = _cap_and_split_dirs(span_raw, k_deg=k_deg)

    feat_map = {
        "conf": conf, "margin": margin, "entropy": entropy, "rev_time": rev_time,
        "flip_cnt": flip_cnt, "hid_drift": hid_drift, "hid_curv": hid_curv,
        "lex_deg": lex_deg, "rel_pos": rel_pos,
    }
    node_features = np.stack([feat_map[k] for k in FEATURES], axis=-1).astype(np.float32)
    adj = {
        "E_hid": {"both": hid_both, "upstream": hid_up, "downstream": hid_down},
        "E_lex": {"both": lex_both, "upstream": lex_up, "downstream": lex_down},
        "E_span": {"both": span_both, "upstream": span_up, "downstream": span_down},
    }
    return TokenGraph(
        token_ids=toks,
        token_texts=tok_texts,
        node_features=node_features,
        feature_map=feat_map,
        eligible_mask=elig_mask,
        answer_mask=ans_mask,
        eos_mask=eos_mask,
        adj=adj,
        token_categories=tok_cats,
        length=L,
    )
