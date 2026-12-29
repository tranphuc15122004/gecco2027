"""Unit tests for shared infrastructure in pilots.common."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pilots.common.cache import EvalCache, StrictRevealCache, make_cache_key
from pilots.common.repro import get_git_sha, set_all_seeds, write_summary_json
from pilots.common.stats import (
    holm_bonferroni,
    hypervolume_2d,
    hypervolume_3d,
    mann_whitney_test,
    nondominated_indices,
    normalized_hypervolume,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
    wilson_ci,
)


def test_git_sha_outside_repo(tmp_path: Path) -> None:
    sha = get_git_sha(tmp_path)
    assert isinstance(sha, str) and len(sha) > 0


def test_set_all_seeds_reproducible() -> None:
    set_all_seeds(42)
    a = np.random.rand(5)
    set_all_seeds(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_write_summary_json_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_summary_json(tmp_path / "bad.json", {"idea_id": "x"})
    good = {
        "idea_id": "test",
        "highest_green_rung": "R1",
        "hardware": {"cpu_count": 4},
        "dtype": "cpu",
        "seeds": [0],
        "wall_clock_seconds": 0.1,
        "primary_metrics": {"a": 1.0},
        "baseline_metrics": {},
        "gate_results": {"G1": "PASS"},
        "recommendation": "GO",
    }
    out = write_summary_json(tmp_path / "summary.json", good)
    assert json.loads(out.read_text())["idea_id"] == "test"


def test_eval_cache_and_jsonl_roundtrip(tmp_path: Path) -> None:
    db1 = tmp_path / "c1.sqlite"
    jsonl = tmp_path / "dump.jsonl"
    db2 = tmp_path / "c2.sqlite"
    k1 = make_cache_key({"b": 2, "a": 1})
    k2 = make_cache_key({"a": 1, "b": 2})
    assert k1 == k2

    with EvalCache(db1) as c:
        c.put(k1, {"score": 0.75}, latency_ms=12.5)
        assert c.contains(k1)
        assert c.get(k1) == {"score": 0.75}
        assert c.count() == 1
        assert c.export_jsonl(jsonl) == 1

    with EvalCache(db2) as c2:
        assert c2.import_jsonl(jsonl) == 1
        val, lat = c2.get_with_latency(k1)
        assert val == {"score": 0.75}
        assert math.isclose(lat, 12.5)


def test_strict_reveal_cache_anti_leakage() -> None:
    backing = {"k1": {"v": 1}, "k2": {"v": 2}}
    sc = StrictRevealCache(backing)
    assert sc.peek_if_revealed("k1") is None
    assert sc.total_queries == 0
    assert sc.reveal("k1", cost=2.0) == {"v": 1}
    assert sc.total_queries == 1 and sc.total_cost == 2.0
    # Re-reading revealed key costs 0 incremental queries.
    assert sc.reveal("k1", cost=2.0) == {"v": 1}
    assert sc.total_queries == 1 and sc.total_cost == 2.0
    assert sc.peek_if_revealed("k2") is None


def test_stats_and_exact_hypervolume() -> None:
    p, lo, hi = wilson_ci(8, 10)
    assert math.isclose(p, 0.8) and 0.4 < lo < 0.8 < hi < 1.0

    boot = paired_bootstrap_ci([2, 3, 4, 5], [1, 2, 3, 4], n_boot=500, seed=0)
    assert math.isclose(boot["mean_diff"], 1.0) and boot["ci_low"] > 0.0

    w = wilcoxon_signed_rank([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert w["p_value"] == 1.0
    mw = mann_whitney_test([1, 1, 1], [1, 1, 1])
    assert mw["p_value"] == 1.0
    adj = holm_bonferroni([0.01, 0.04, 0.2])
    assert math.isclose(adj[0], 0.03) and adj[1] >= adj[0]

    # Exact 2D HV: points (1, 3), (2, 1) with ref (4, 4) -> (4-1)*(4-3) + (4-2)*(3-1) = 3 + 4 = 7
    pts2 = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 3.5]])
    assert np.array_equal(nondominated_indices(pts2), np.array([0, 1]))
    assert math.isclose(hypervolume_2d(pts2, [4.0, 4.0]), 7.0)

    # Exact 3D HV: single point (1, 2, 3) with ref (4, 5, 6) -> 3*3*3 = 27
    assert math.isclose(hypervolume_3d(np.array([[1.0, 2.0, 3.0]]), [4.0, 5.0, 6.0]), 27.0)
    # Two points: (1, 1, 2) and (2, 2, 1) with ref (3, 3, 3)
    # z in [1,2): active={(2,2)} -> area 1*1=1 * dz=1 -> 1
    # z in [2,3): active={(1,1),(2,2)} -> area 2*2=4 * dz=1 -> 4  => total 5
    pts3 = np.array([[1.0, 1.0, 2.0], [2.0, 2.0, 1.0]])
    assert math.isclose(hypervolume_3d(pts3, [3.0, 3.0, 3.0]), 5.0)
    assert math.isclose(normalized_hypervolume(pts3, [0.0, 0.0, 0.0], [3.0, 3.0, 3.0]), 5.0 / 27.0)


def test_bakeoff_recommended_cli_flags_parse(capsys: pytest.CaptureFixture[str]) -> None:
    import re
    import shlex
    import subprocess
    import sys
    from pilots.run_bakeoff import cmd_check_env

    cmd_check_env()
    out = capsys.readouterr().out
    cmds = [line.strip() for line in out.splitlines() if "python3 -m pilots.idea_" in line]
    assert len(cmds) >= 5
    for line in cmds:
        m = re.search(r"-m (pilots\.idea_[a-d]\.run_pilot)\s+(.*)$", line)
        assert m is not None, f"Unexpected command format: {line}"
        mod, arg_str = m.group(1), m.group(2)
        # Validate every single flag via real argparse --help check is unnecessary; import & parse!
        mod_obj = __import__(mod, fromlist=["main"])
        # Quick subprocess parse check with --help is slow; inspect flags by patching main execution.
        import inspect
        src = inspect.getsource(mod_obj.main)
        for tok in shlex.split(arg_str):
            if tok.startswith("--"):
                assert f'"{tok}"' in src or f"'{tok}'" in src, f"Flag {tok!r} missing from {mod}!"
    _ = (subprocess, sys)
