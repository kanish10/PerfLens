from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from perflens.train.config import TrainConfig, apply_overrides, load_config

REPO = Path(__file__).resolve().parents[1]


def test_shipped_configs_validate():
    base = load_config(REPO / "configs/train/base.yaml")
    smoke = load_config(REPO / "configs/train/cpu-smoke.yaml")
    assert base.strategy == "ddp" and base.precision == "bf16"
    assert smoke.precision == "fp32" and smoke.data_dir is None


def test_overrides_are_typed_and_nested(tmp_path: Path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("model:\n  n_layer: 4\nmicro_batch: 2\n")
    cfg = load_config(
        cfg_file,
        ["model.n_layer=6", "precision=fp32", "fault.straggler_ms=12.5", "act_ckpt=true", "peak_tflops=null"],
    )
    assert cfg.model.n_layer == 6
    assert cfg.micro_batch == 2
    assert cfg.precision == "fp32"
    assert cfg.fault.straggler_ms == 12.5
    assert cfg.act_ckpt is True
    assert cfg.peak_tflops is None


def test_unknown_keys_and_bad_values_are_rejected():
    with pytest.raises(ValidationError):
        load_config(None, ["modle.n_layer=4"])  # typo
    with pytest.raises(ValidationError):
        load_config(None, ["precision=fp8"])
    with pytest.raises(ValidationError):
        load_config(None, ["model.d_model=100", "model.n_head=3"])
    with pytest.raises(ValueError):
        apply_overrides({}, ["no-equals-sign"])


def test_profile_window_and_warmup_must_fit_in_the_run():
    with pytest.raises(ValidationError):
        TrainConfig(max_steps=20, profile_start=18, profile_steps=5)
    with pytest.raises(ValidationError):
        TrainConfig(max_steps=20, skip_steps=20, profile_start=0)


def test_comparison_key_ignores_identity_seed_and_faults_only():
    a = TrainConfig(run_name="a", seed=1)
    b = TrainConfig(run_name="b", seed=2, variant="x", fault={"straggler_rank": 1, "straggler_ms": 5})
    assert a.comparison_key() == b.comparison_key()
    assert a.comparison_key() != TrainConfig(precision="fp32").comparison_key()
    assert a.comparison_key() != TrainConfig(bucket_cap_mb=100).comparison_key()


def test_tokens_per_step_counts_accumulation_and_ranks():
    cfg = TrainConfig(micro_batch=4, grad_accum=4, model={"block_size": 128})
    assert cfg.tokens_per_step(world_size=2) == 4 * 4 * 128 * 2
