"""REPORT.md logic on synthetic summary.json files -- no torch needed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from perflens.cli import main
from perflens.train.config import TrainConfig
from perflens.train.report import load_runs, render, verdict, write_report


def _summary(
    name: str,
    *,
    world: int = 4,
    tps: float = 100_000.0,
    val_loss: float = 2.0,
    group: str = "w4",
    variant: str = "baseline",
    seed: int = 1,
    cfg_overrides: dict | None = None,
    fault: dict | None = None,
    diagnosis: list[dict] | None = None,
    devices: str = "NVIDIA RTX 4090",
) -> dict:
    cfg = TrainConfig(run_name=name, group=group, variant=variant, seed=seed, **(cfg_overrides or {}))
    if fault:
        cfg = cfg.model_copy(update={"fault": cfg.fault.model_copy(update=fault)})
    tokens_per_step = cfg.tokens_per_step(world)
    step_ms = tokens_per_step / tps * 1000
    rank = {
        "rank": 0,
        "step_ms": step_ms,
        "data_wait_ms": 0.4,
        "forward_ms": 20.0,
        "backward_ms": 40.0,
        "optimizer_ms": 3.0,
        "window": {
            "steps": 5,
            "source": "cuda",
            "compute_ms": 60.0,
            "comm_ms": 12.0,
            "exposed_comm_ms": 2.0,
            "memcpy_ms": 0.1,
            "comm_calls_per_step": 3.0,
        },
    }
    return {
        "schema_version": 1,
        "run_name": name,
        "group": group,
        "variant": variant,
        "comparison_key": cfg.comparison_key(),
        "config": cfg.model_dump(),
        "env": {
            "world_size": world,
            "devices": [devices] * world,
            "torch": "2.6.0",
            "cuda": "12.4",
            "nccl": "2.21.5",
            "driver": "550.54",
            "backend": "nccl",
            "topology": "GPU0 X PIX",
        },
        "model": {"n_params": 51_000_000, "flops_per_token": 3.2e8},
        "throughput": {
            "tokens_per_step": tokens_per_step,
            "step_ms": step_ms,
            "tokens_per_s": tps,
            "tokens_per_s_per_gpu": tps / world,
            "mfu": 0.31,
            "intervals_used": 40,
            "includes_profiled_steps": False,
        },
        "memory": {"peak_mem_mib": [4000.0] * world},
        "gpu_util_pct": [95.0] * world,
        "ranks": [rank],
        "param_checksums": [1.0] * world,
        "quality": {
            "evals": [
                {"step": 500, "tokens": 1e6, "train_wall_s": 10.0, "val_loss": val_loss + 0.5},
                {"step": 1000, "tokens": 2e6, "train_wall_s": 20.0, "val_loss": val_loss},
            ],
            "final_val_loss": val_loss,
            "train_wall_s": 20.0,
        },
        "diagnosis": diagnosis or [{"kind": "none", "summary": "nothing", "evidence": {}}],
        "fault": cfg.fault.model_dump(),
    }


def _write(root: Path, summaries: list[dict]) -> None:
    for s in summaries:
        d = root / s["run_name"]
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(s))


def test_verdict_uses_threshold_and_mad_guard():
    base = [100.0, 101.0, 99.0]
    assert verdict(base, 120.0, higher_is_better=True, threshold=0.05) == (pytest.approx(20.0), "better")
    assert verdict(base, 80.0, higher_is_better=True, threshold=0.05)[1] == "worse"
    assert verdict(base, 103.0, higher_is_better=True, threshold=0.05)[1] == "within noise"
    # a noisy baseline needs a bigger move: 8% clears 5% but not 3 x MAD (=3 x 10)
    assert verdict([100.0, 110.0, 90.0], 108.0, higher_is_better=True, threshold=0.05)[1] == "within noise"
    # lower is better for loss
    assert verdict([2.0, 2.01, 1.99], 2.10, higher_is_better=False, threshold=0.01)[1] == "worse"
    assert verdict([2.0], 2.0, higher_is_better=False, threshold=0.01)[1].startswith(
        "within noise (1 baseline"
    )


def test_report_scaling_variants_and_faults(tmp_path: Path):
    runs = [
        _summary("base-s1", tps=400_000, val_loss=2.00, seed=1),
        _summary("base-s2", tps=404_000, val_loss=2.01, seed=2),
        _summary("base-s3", tps=396_000, val_loss=1.99, seed=3),
        _summary("scale-1gpu", world=1, tps=110_000, group="scaling", variant="1gpu"),
        _summary("w4-fp32", tps=250_000, val_loss=2.004, variant="fp32", cfg_overrides={"precision": "fp32"}),
        _summary(
            "accum",
            tps=380_000,
            val_loss=2.0,
            variant="accum4",
            cfg_overrides={"grad_accum": 4, "micro_batch": 4},
        ),  # 2x the baseline's global batch
        _summary(
            "straggler",
            group="faults",
            variant="straggler",
            tps=200_000,
            fault={"straggler_rank": 1, "straggler_ms": 50},
            diagnosis=[
                {"kind": "straggler", "summary": "rank 1 is the straggler", "evidence": {"straggler_rank": 1}}
            ],
        ),
        _summary(
            "slow",
            group="faults",
            variant="slow-loader",
            tps=150_000,
            fault={"loader_delay_ms": 30},
            diagnosis=[{"kind": "none", "summary": "nothing", "evidence": {}}],
        ),
    ]
    _write(tmp_path, runs)
    md = render(load_runs(tmp_path), str(tmp_path), 0.05, 0.01)

    # scaling: 4 GPUs at 400k vs 1 GPU at 110k -> 400 / (4 * 110) = 91%
    assert "| 4 | 3 | 400,000 | 91% |" in md
    assert "| 1 | 1 | 110,000 | 100% |" in md
    # fp32 is much slower but quality is unchanged within noise
    fp32_row = next(line for line in md.splitlines() if line.startswith("| fp32 |"))
    assert "-37.5%" in fp32_row and "worse" in fp32_row and "within noise" in fp32_row
    # different global batch -> no quality verdict
    accum_row = next(line for line in md.splitlines() if line.startswith("| accum4 |"))
    assert "n/a (different global batch)" in accum_row
    # faults: straggler caught, slow loader missed (and said so)
    assert "straggler: yes" in md
    assert "data stall: NO" in md
    # topology and provenance are in the report
    assert "GPU0 X PIX" in md
    assert "base-s1/summary.json" in md


def test_report_handles_empty_and_unmatched_groups(tmp_path: Path):
    assert "No runs found." in render([], str(tmp_path), 0.05, 0.01)
    _write(tmp_path, [_summary("only", variant="baseline")])
    md = render(load_runs(tmp_path), str(tmp_path), 0.05, 0.01)
    assert "No group has both a `baseline` and another variant." in md
    assert "No configuration was run at more than one GPU count." in md


def test_report_skips_unknown_schema(tmp_path: Path):
    s = _summary("old")
    s["schema_version"] = 0
    _write(tmp_path, [s])
    with pytest.warns(UserWarning):
        assert load_runs(tmp_path) == []


def test_cli_train_report_and_diagnose(tmp_path: Path):
    _write(tmp_path, [_summary("base-s1"), _summary("base-s2", seed=2, tps=101_000)])
    runner = CliRunner()
    res = runner.invoke(main, ["train", "report", "--runs", str(tmp_path), "--no-plots"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "REPORT.md").exists()
    res = runner.invoke(main, ["train", "diagnose", str(tmp_path / "base-s1")])
    assert res.exit_code == 0, res.output
    assert "rank 0" in res.output and "-> nothing" in res.output


def test_write_report_with_plots(tmp_path: Path):
    pytest.importorskip("matplotlib")
    _write(tmp_path / "runs", [_summary("base-s1"), _summary("fp32", variant="fp32")])
    out = write_report(tmp_path / "runs", tmp_path / "out" / "REPORT.md", plots=True)
    assert (tmp_path / "out" / "val_loss_w4.png").exists()
    assert "![validation loss, group w4](val_loss_w4.png)" in out.read_text()
