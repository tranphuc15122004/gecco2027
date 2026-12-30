"""Build strictly disjoint Alibi-GP split manifests with comprehensive historical exclusion & SHA-256 hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
import re
from pathlib import Path
from typing import Any

import numpy as np

from pilots.idea_d.tasks import extract_gsm8k_number, extract_math_answer, verify_countdown

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "data_cache" / "alibi_gp_splits"
EXPOSED_GSM8K_PATH = REPO_ROOT / "src" / "pilots" / "idea_d" / "data" / "gsm8k_splits.json"
HIST_OUTPUT_DIR = REPO_ROOT / "output" / "paper_d2"
ID_MANIFEST_PATH = REPO_ROOT / "src" / "alibi_gp" / "data" / "split_manifest_ids.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _countdown_canon_key(nums: list[int], target: int) -> tuple[tuple[int, ...], int]:
    return (tuple(sorted(int(x) for x in nums)), int(target))


def build_countdown4_splits(
    n_train: int = 400,
    n_dev: int = 150,
    n_mech: int = 200,
    n_conf: int = 900,
    seed: int = 2027,
) -> dict[str, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    ops = [("+", operator.add), ("-", operator.sub), ("*", operator.mul)]
    seen_canon: set[tuple[tuple[int, ...], int]] = set()
    targets = [("train", n_train), ("dev", n_dev), ("mechanism", n_mech), ("confirmation", n_conf)]
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in targets}

    for split_name, need in targets:
        attempts = 0
        max_attempts = need * 100
        while len(splits[split_name]) < need and attempts < max_attempts:
            attempts += 1
            nums = [int(x) for x in rng.integers(1, 13, size=4)]
            perm = rng.permutation(nums).tolist()
            op_choices = [ops[int(rng.integers(0, len(ops)))] for _ in range(3)]
            try:
                v1 = op_choices[0][1](perm[0], perm[1])
                v2 = op_choices[1][1](v1, perm[2])
                target = int(op_choices[2][1](v2, perm[3]))
            except Exception:
                continue
            if not (10 <= target <= 99):
                continue
            key = _countdown_canon_key(nums, target)
            if key in seen_canon:
                continue
            expr = f"(({perm[0]} {op_choices[0][0]} {perm[1]}) {op_choices[1][0]} {perm[2]}) {op_choices[2][0]} {perm[3]}"
            if not verify_countdown(nums, target, expr):
                continue
            seen_canon.add(key)
            idx = len(splits[split_name])
            prompt = (
                f"Use each of the numbers {nums} exactly once with +, -, *, / and parentheses to make {target}.\n"
                "Show brief steps and put ONLY the final arithmetic expression after 'Expression: '.\nExpression: "
            )
            splits[split_name].append({
                "task_id": f"countdown4_{split_name}_{idx:04d}",
                "task_type": "countdown",
                "prompt": prompt,
                "answer_meta": {
                    "numbers": nums,
                    "target": target,
                    "example_solution": expr,
                    "canon_key": f"{list(key[0])}:{key[1]}",
                },
            })
        if len(splits[split_name]) < need:
            raise RuntimeError(f"Only generated {len(splits[split_name])}/{need} unique Countdown-4 {split_name} tasks")
    return splits


def load_exposed_gsm8k_test_indices(
    legacy_path: Path = EXPOSED_GSM8K_PATH,
    hist_dir: Path = HIST_OUTPUT_DIR,
) -> set[int]:
    """Fail-closed historical exposure ledger scanning gsm8k_splits.json AND all output/paper_d2/**/*.json."""
    if not legacy_path.exists():
        raise FileNotFoundError(f"Missing mandatory legacy exposure ledger: {legacy_path}")
    exposed: set[int] = set()
    data = json.loads(legacy_path.read_text(encoding="utf-8"))
    for rows in data.values():
        for r in rows:
            tid = str(r.get("task_id", ""))
            m = re.fullmatch(r"gsm8k_(\d+)", tid)
            if not m:
                raise ValueError(f"Malformed legacy GSM8K task_id: {tid!r}")
            exposed.add(int(m.group(1)))
    if hist_dir.exists():
        for p in sorted(hist_dir.rglob("*.json")):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.findall(r"gsm8k_(\d{4})", txt):
                exposed.add(int(m))
    if len(exposed) < 100:
        raise RuntimeError(f"Suspiciously small historical GSM8K exclusion set: {len(exposed)}")
    return exposed


def build_gsm8k_splits(
    n_train: int = 400,
    n_dev: int = 200,
    n_mech: int = 200,
    n_conf: int = 800,
    seed: int = 2027,
) -> tuple[dict[str, list[dict[str, Any]]], set[int]]:
    from datasets import load_dataset

    exposed_test = load_exposed_gsm8k_test_indices()
    ds_train = load_dataset("openai/gsm8k", "main", split="train", download_mode="reuse_dataset_if_exists")
    ds_test = load_dataset("openai/gsm8k", "main", split="test", download_mode="reuse_dataset_if_exists")

    rng = np.random.default_rng(seed)
    train_perm = rng.permutation(len(ds_train)).tolist()
    need_train_total = n_train + n_dev + n_mech
    if len(train_perm) < need_train_total:
        raise RuntimeError(f"GSM8K train too small: {len(train_perm)} < {need_train_total}")

    def _fmt(row: dict[str, Any], task_id: str) -> dict[str, Any]:
        gold = extract_gsm8k_number(row["answer"]) or ""
        if not gold:
            raise ValueError(f"Empty GSM8K gold answer for {task_id}")
        prompt = (
            f"Question: {row['question'].strip()}\n"
            "Solve step by step concisely and end with '#### <final_number>'.\nAnswer:\n"
        )
        return {
            "task_id": task_id,
            "task_type": "gsm8k",
            "prompt": prompt,
            "answer_meta": {"gold": gold},
        }

    s_train = sorted(train_perm[:n_train])
    s_dev = sorted(train_perm[n_train : n_train + n_dev])
    s_mech = sorted(train_perm[n_train + n_dev : need_train_total])

    clean_test_pool = [i for i in range(len(ds_test)) if i not in exposed_test]
    if len(clean_test_pool) < n_conf:
        raise RuntimeError(f"Clean GSM8K test pool too small: {len(clean_test_pool)} < {n_conf}")
    s_conf = sorted(rng.choice(clean_test_pool, size=n_conf, replace=False).tolist())

    splits = {
        "train": [_fmt(ds_train[int(i)], f"gsm8k_tr_{int(i):04d}") for i in s_train],
        "dev": [_fmt(ds_train[int(i)], f"gsm8k_dev_{int(i):04d}") for i in s_dev],
        "mechanism": [_fmt(ds_train[int(i)], f"gsm8k_mech_{int(i):04d}") for i in s_mech],
        "confirmation": [_fmt(ds_test[int(i)], f"gsm8k_test_{int(i):04d}") for i in s_conf],
    }
    return splits, exposed_test


def build_math_splits(
    n_train: int = 400,
    n_dev: int = 150,
    n_mech: int = 200,
    n_conf: int = 500,
    seed: int = 2027,
) -> dict[str, list[dict[str, Any]]]:
    """Fail-closed MATH (L3-L5 train) and MATH-500 (confirmation) split builder."""
    from datasets import concatenate_datasets, load_dataset

    ds_conf = load_dataset("HuggingFaceH4/MATH-500", split="test")
    conf_problems = {str(r["problem"]).strip() for r in ds_conf}
    configs = [
        "algebra", "counting_and_probability", "geometry",
        "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
    ]
    parts = [load_dataset("EleutherAI/hendrycks_math", cfg, split="train") for cfg in configs]
    ds_tr = concatenate_datasets(parts)

    train_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(ds_tr):
        lvl = str(r.get("level", ""))
        if lvl and not any(k in lvl for k in ("Level 3", "Level 4", "Level 5")):
            continue
        prob = str(r["problem"]).strip()
        if prob in conf_problems:
            continue
        gold = extract_math_answer(str(r.get("solution", "")))
        if not gold:
            continue  # reject unboxed / unclosed solutions strictly (M4)
        train_rows.append({"idx": idx, "problem": prob, "gold": gold, "level": lvl})

    need_tr = n_train + n_dev + n_mech
    if len(train_rows) < need_tr:
        raise RuntimeError(f"Insufficient valid boxed MATH train rows: {len(train_rows)} < {need_tr}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_rows)).tolist()

    def _fmt_row(r: dict[str, Any], tid: str) -> dict[str, Any]:
        gold = str(r["answer"]).strip() if "answer" in r else str(r["gold"]).strip()
        if not gold:
            raise ValueError(f"Empty MATH gold answer for {tid}")
        prompt = (
            f"Problem: {str(r['problem']).strip()}\n"
            "Solve step by step concisely and put your final answer inside \\boxed{...}.\nSolution:\n"
        )
        return {
            "task_id": tid,
            "task_type": "math",
            "prompt": prompt,
            "answer_meta": {"gold": gold, "level": str(r.get("level", ""))},
        }

    return {
        "train": [_fmt_row(train_rows[i], f"math_tr_{train_rows[i]['idx']:05d}") for i in sorted(perm[:n_train])],
        "dev": [_fmt_row(train_rows[i], f"math_dev_{train_rows[i]['idx']:05d}") for i in sorted(perm[n_train : n_train + n_dev])],
        "mechanism": [_fmt_row(train_rows[i], f"math_mech_{train_rows[i]['idx']:05d}") for i in sorted(perm[n_train + n_dev : need_tr])],
        "confirmation": [_fmt_row(dict(ds_conf[i]), f"math500_test_{i:04d}") for i in range(min(n_conf, len(ds_conf)))],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--skip-math", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ID_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    manifest_ids: dict[str, Any] = {"seed": args.seed, "domains": {}}

    print("[1/3] Building GSM8K disjoint splits (full historical exposure exclusion)...")
    gsm_splits, exposed = build_gsm8k_splits(seed=args.seed)
    gsm_file = args.out_dir / "gsm8k.json"
    gsm_file.write_text(json.dumps(gsm_splits, indent=2), encoding="utf-8")
    manifest_ids["domains"]["gsm8k"] = {
        "sha256": _sha256_file(gsm_file),
        "excluded_legacy_test_ids": sorted(exposed),
        "counts": {k: len(v) for k, v in gsm_splits.items()},
        "ids": {k: [r["task_id"] for r in v] for k, v in gsm_splits.items()},
    }
    print("  GSM8K counts:", {k: len(v) for k, v in gsm_splits.items()}, f"| excluded historical test IDs: {len(exposed)}")

    print("[2/3] Building Countdown-4 canonically deduplicated splits...")
    cd_splits = build_countdown4_splits(seed=args.seed)
    cd_file = args.out_dir / "countdown4.json"
    cd_file.write_text(json.dumps(cd_splits, indent=2), encoding="utf-8")
    manifest_ids["domains"]["countdown4"] = {
        "sha256": _sha256_file(cd_file),
        "counts": {k: len(v) for k, v in cd_splits.items()},
        "ids": {k: [r["task_id"] for r in v] for k, v in cd_splits.items()},
    }
    print("  Countdown-4 counts:", {k: len(v) for k, v in cd_splits.items()})

    if not args.skip_math:
        print("[3/3] Building MATH / MATH-500 disjoint splits (fail-closed)...")
        math_splits = build_math_splits(seed=args.seed)
        math_file = args.out_dir / "math.json"
        math_file.write_text(json.dumps(math_splits, indent=2), encoding="utf-8")
        manifest_ids["domains"]["math"] = {
            "sha256": _sha256_file(math_file),
            "counts": {k: len(v) for k, v in math_splits.items()},
            "ids": {k: [r["task_id"] for r in v] for k, v in math_splits.items()},
        }
        print("  MATH counts:", {k: len(v) for k, v in math_splits.items()})

    ID_MANIFEST_PATH.write_text(json.dumps(manifest_ids, indent=2), encoding="utf-8")
    print(f"Saved split manifests to {args.out_dir} and hashed ID index to {ID_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
