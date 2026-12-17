"""End-to-end multi-process runs on CPU (gloo) through torchrun.

These check mechanisms, not speed: DDP keeps replicas identical, no_sync really
skips all-reduces, FSDP trains, and the diagnosis names injected faults.
CPU timings here say nothing about GPU performance.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "configs/train/cpu-smoke.yaml"

pytestmark = pytest.mark.slow


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(tmp_path: Path, name: str, *overrides: str, nproc: int = 2) -> dict[str, Any]:
    sets = [x for o in (f"out_dir={tmp_path}", f"run_name={name}", *overrides) for x in ("--set", o)]
    if nproc:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            "--master_addr=127.0.0.1",
            f"--master_port={_free_port()}",
            "-m",
            "perflens.train.run",
            "--config",
            str(SMOKE),
            *sets,
        ]
    else:  # plain single process, no torchrun
        cmd = [sys.executable, "-m", "perflens.train.run", "--config", str(SMOKE), *sets]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MASTER_ADDR": "127.0.0.1"}
    res = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600, check=False)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    return json.loads((tmp_path / name / "summary.json").read_text())


def test_ddp_two_ranks_stay_in_sync_and_learn(tmp_path: Path):
    s = _run(tmp_path, "ddp")
    assert s["env"]["world_size"] == 2 and s["env"]["backend"] == "gloo"
    assert s["param_checksums"][0] == s["param_checksums"][1]  # replicas identical after training
    evals = s["quality"]["evals"]
    assert len(evals) == 2 and evals[-1]["val_loss"] < evals[0]["val_loss"]
    assert s["throughput"]["tokens_per_s"] > 0 and not s["throughput"]["includes_profiled_steps"]
    assert all(r["window"]["comm_calls_per_step"] >= 1 for r in s["ranks"])
    lines = (tmp_path / "ddp" / "steps.jsonl").read_text().splitlines()
    assert len(lines) == 7  # (40 - 5 warmup) / 5 per interval
    assert len(json.loads(lines[0])["ranks"]) == 2


def test_no_sync_halves_gradient_allreduces(tmp_path: Path):
    skip = _run(tmp_path, "nosync", "grad_accum=2", "no_sync=true")
    every = _run(tmp_path, "sync", "grad_accum=2", "no_sync=false")
    calls_skip = skip["ranks"][0]["window"]["comm_calls_per_step"]
    calls_every = every["ranks"][0]["window"]["comm_calls_per_step"]
    assert calls_every == 2 * calls_skip
    # same data, same math: the gradients end up identical either way
    assert skip["param_checksums"][0] == pytest.approx(every["param_checksums"][0], rel=1e-6)


def test_injected_straggler_is_named(tmp_path: Path):
    s = _run(tmp_path, "straggler", "fault.straggler_rank=1", "fault.straggler_ms=80")
    kinds = {d["kind"]: d for d in s["diagnosis"]}
    assert "straggler" in kinds, s["diagnosis"]
    assert kinds["straggler"]["evidence"]["straggler_rank"] == 1


def test_slow_input_pipeline_is_flagged(tmp_path: Path):
    s = _run(tmp_path, "slowload", "fault.loader_delay_ms=40")
    assert "data" in {d["kind"] for d in s["diagnosis"]}, s["diagnosis"]


def test_fsdp_trains_on_two_ranks(tmp_path: Path):
    s = _run(tmp_path, "fsdp", "strategy=fsdp")
    evals = s["quality"]["evals"]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"]
    assert s["param_checksums"] == [None, None]  # sharded: no full replica to compare
    assert s["ranks"][0]["window"]["comm_calls_per_step"] > 1  # all-gathers + reduce-scatters


def test_single_process_without_torchrun(tmp_path: Path):
    s = _run(tmp_path, "single", "strategy=none", nproc=0)
    assert s["env"]["world_size"] == 1
    assert s["ranks"][0]["window"]["comm_ms"] == 0.0


def test_strategy_none_refuses_multiple_ranks(tmp_path: Path):
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=2",
        "--master_addr=127.0.0.1",
        f"--master_port={_free_port()}",
        "-m",
        "perflens.train.run",
        "--config",
        str(SMOKE),
        "--set",
        f"out_dir={tmp_path}",
        "--set",
        "strategy=none",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MASTER_ADDR": "127.0.0.1"}
    res = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert res.returncode != 0
    assert "unsynchronized" in res.stdout + res.stderr
