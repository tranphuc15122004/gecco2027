"""Per-domain remote Colab driver for Track 2: Dream-v0-Instruct-7B M=24 + OSE-12 bank."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path("/content/work")
TAR_PATH = Path("/content/pilots_src_paper.tar.gz")
LOG_PATH = WORK_DIR / "dream_paper_colab.log"
MODEL_ID = "Dream-org/Dream-v0-Instruct-7B"


def _log(msg: str) -> None:
    print(msg, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def _stream(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str]:
    _log(f"\n>>> RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, cwd=str(WORK_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    tail: list[str] = []
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
            fh.flush()
            tail.append(line)
            if len(tail) > 200:
                tail.pop(0)
    rc = proc.wait()
    _log(f"<<< EXIT CODE: {rc}")
    return rc, "".join(tail)


def main() -> int:
    domain = os.environ["DOMAIN"]
    n_tasks = os.environ.get("N_TASKS", "50")
    gen_len = os.environ.get("GEN_LEN", "128" if domain == "gsm8k" else "64")
    gen_steps = os.environ.get("GEN_STEPS", "32" if domain == "gsm8k" else "20")
    ose_draws = os.environ.get("OSE_DRAWS", "12")
    setup_only = os.environ.get("SETUP_ONLY", "0") == "1"

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "output/cache").mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "output/paper_d2/banks").mkdir(parents=True, exist_ok=True)
    if setup_only:
        with tarfile.open(TAR_PATH, "r:gz") as tf:
            tf.extractall(path=WORK_DIR)
        _log("Extracted source tarball.")
        _stream(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"])
        _stream(["free", "-h"])
        rc_b, _ = _stream([sys.executable, "-c", "import bitsandbytes, accelerate; print('DEPS_OK')"])
        if rc_b != 0:
            rc_pip, _ = _stream([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate", "datasets"])
            if rc_pip != 0:
                return rc_pip
        rc_tf, out_tf = _stream([sys.executable, "-c", "import transformers; print(transformers.__version__)"])
        if rc_tf != 0 or "5." in out_tf.splitlines()[-1]:
            rc_p, _ = _stream([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])
            if rc_p != 0:
                return rc_p
        _log("SETUP_DONE")
        return 0

    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    # Detect native BF16 capability.
    _, probe_out = _stream([
        sys.executable, "-c",
        "import json, torch; p=torch.cuda.get_device_properties(0); "
        "print('P=' + json.dumps({'gib': p.total_memory/(1024**3), 'bf16': bool(p.major>=8 and torch.cuda.is_bf16_supported())}))"
    ])
    use_bf16 = False
    for ln in probe_out.splitlines():
        if ln.startswith("P="):
            info = json.loads(ln[2:])
            use_bf16 = info["gib"] >= 20.0 and info["bf16"]

    dtype_arg = "bf16" if use_bf16 else "fp16"
    load_4bit = not use_bf16

    if domain == "gsm8k":
        r2_cmd = [
            sys.executable, "-u", "-m", "pilots.idea_d.extract_bank",
            "--model", MODEL_ID, "--dtype", dtype_arg,
            "--domain", "gsm8k", "--gen-len", str(gen_len), "--gen-steps", str(gen_steps),
            "--batch-size", "4", "--r2-cal-only", "--out-dir", "output/paper_d2/r2_cal",
        ]
        if load_4bit:
            r2_cmd.append("--load-in-4bit")
        rc_r2, _ = _stream(r2_cmd, env=env)
        if rc_r2 != 0:
            _log(f"ABORT gsm8k R2 cal failed rc={rc_r2}")
            return rc_r2

    cache_path = f"output/cache/paper_d2_dream_{domain}.sqlite"
    cmd = [
        sys.executable, "-u", "-m", "pilots.idea_d.extract_bank",
        "--model", MODEL_ID, "--dtype", dtype_arg,
        "--domain", domain, "--n-tasks", str(n_tasks),
        "--gen-len", str(gen_len), "--gen-steps", str(gen_steps),
        "--ose-draws", str(ose_draws), "--ose-temp", "0.35",
        "--batch-size", "4", "--cache-path", cache_path,
        "--out-dir", "output/paper_d2/banks",
    ]
    if load_4bit:
        cmd.append("--load-in-4bit")
    rc, _ = _stream(cmd, env=env)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
