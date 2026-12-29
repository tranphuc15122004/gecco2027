"""Top-level Go/No-Go bake-off orchestrator and Decision Memo aggregator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pilots.common.repro import collect_env_info, resolve_hf_model_path


MODEL_LIST = (
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "GSAI-ML/LLaDA-8B-Instruct",
    "Dream-org/Dream-v0-Instruct-7B",
)


def cmd_check_env() -> int:
    env = collect_env_info()
    print("=== HARDWARE & RUNTIME ===")
    print(json.dumps(env, indent=2))
    print("\n=== CACHED MODEL STATUS ===")
    for m in MODEL_LIST:
        path, is_local = resolve_hf_model_path(m)
        status = "LOCAL_CACHE" if is_local else "REMOTE_HF"
        print(f"  [{status:11s}] {m} -> {path}")

    print("\n=== RECOMMENDED R5 PILOT COMMANDS BY MACHINE ===")
    print("""
1) Local Tesla T4 (FP16, 15 GB — Idea B primary):
   PYTHONPATH=src python3 -m pilots.idea_b.run_pilot --rung r5 --domain all --model Qwen/Qwen2.5-VL-3B-Instruct --dtype fp16 --n-candidates 512 --seeds 0,1,2

2) Workstation RTX 3090 (BF16, 24 GB — Idea A, Idea C 7B oracle extraction, Idea D):
   PYTHONPATH=src python3 -m pilots.idea_a.run_pilot --rung r5 --dataset both --model Qwen/Qwen2.5-VL-3B-Instruct --dtype bf16 --limit 200 --seeds 0,1,2
   PYTHONPATH=src python3 -m pilots.idea_c.run_pilot --rung r5 --domain vlm_mf --extract-oracle-cache --oracle-model Qwen/Qwen2.5-VL-7B-Instruct --dtype bf16 --n-candidates 240 --cache-path output/cache/idea_c_oracle_7b.sqlite --seeds 0,1,2
   PYTHONPATH=src python3 -m pilots.idea_d.run_pilot --rung r5 --branch both --model GSAI-ML/LLaDA-8B-Instruct --dtype bf16 --tasks sudoku,countdown,gsm8k --cache-path output/cache/idea_d.sqlite --seeds 0,1,2

3) Workstation RTX A4000 (BF16, 16 GB — Idea C with 7B oracle cache from 3090):
   PYTHONPATH=src python3 -m pilots.idea_c.run_pilot --rung r5 --domain both --draft-model Qwen/Qwen2.5-VL-3B-Instruct --dtype bf16 --n-candidates 240 --oracle-cache output/cache/idea_c_oracle_7b.sqlite --cache-path output/cache/idea_c_draft_3b.sqlite --seeds 0,1,2

4) Aggregate results into DECISION_MEMO.md:
   PYTHONPATH=src python3 -m pilots.run_bakeoff --aggregate
""")
    return 0


def cmd_aggregate(pilots_dir: Path) -> int:
    summaries: list[dict[str, Any]] = []
    for sub in sorted(pilots_dir.glob("idea_*/summary.json")):
        try:
            summaries.append(json.loads(sub.read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"WARN: failed to read {sub}: {exc}")

    lines = [
        "# GECCO 2027 Go/No-Go Pilot Decision Memo",
        "",
        "*(Auto-generated from `output/pilots/idea_*/summary.json`)*",
        "",
        "| Idea ID | Highest Green Rung | Dtype | Seeds | Time (s) | Gate Results | Recommendation |",
        "|---|---|---|---|---:|---|---|",
    ]
    if not summaries:
        lines.append("| *(no pilot summaries found)* | — | — | — | — | — | — |")
    for s in summaries:
        gates_str = ", ".join(f"{k}={v}" for k, v in s.get("gate_results", {}).items())
        lines.append(
            f"| `{s['idea_id']}` | **{s['highest_green_rung']}** | `{s['dtype']}` | "
            f"`{s['seeds']}` | {s['wall_clock_seconds']:.2f} | {gates_str} | {s['recommendation']} |"
        )
    lines.extend([
        "",
        "## Primary Metric Snapshots",
        "",
    ])
    for s in summaries:
        lines.append(f"### `{s['idea_id']}` ({s['highest_green_rung']})")
        lines.append("```json")
        lines.append(json.dumps(s.get("primary_metrics", {}), indent=2, ensure_ascii=False))
        lines.append("```")
        lines.append("")

    out_path = pilots_dir / "DECISION_MEMO.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} ({len(summaries)} summaries)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GECCO 2027 Go/No-Go bake-off orchestrator")
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--pilots-dir", default="output/pilots")
    args = ap.parse_args(argv)
    if args.check_env:
        cmd_check_env()
    if args.aggregate:
        cmd_aggregate(Path(args.pilots_dir))
    if not args.check_env and not args.aggregate:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
