"""Run configuration: YAML file plus ``key=value`` overrides, validated by pydantic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Strategy = Literal["none", "ddp", "fsdp"]
Precision = Literal["fp32", "bf16"]


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_layer: int = Field(default=8, ge=1)
    n_head: int = Field(default=8, ge=1)
    d_model: int = Field(default=512, ge=8)
    block_size: int = Field(default=512, ge=2)
    vocab_size: int = Field(default=50304, ge=2)

    @model_validator(mode="after")
    def _heads_divide(self) -> ModelConfig:
        if self.d_model % self.n_head:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_head={self.n_head}")
        return self


class FaultConfig(BaseModel):
    """Deliberate faults, used to check that the diagnosis points at the right cause."""

    model_config = ConfigDict(extra="forbid")

    straggler_rank: int = -1  # this rank sleeps before every forward pass
    straggler_ms: float = Field(default=0.0, ge=0)
    loader_delay_ms: float = Field(default=0.0, ge=0)  # added once per batch, inside the loader workers

    def active(self) -> bool:
        return (self.straggler_rank >= 0 and self.straggler_ms > 0) or self.loader_delay_ms > 0


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # identity -- `group` + `variant` decide what a run is compared against in the report
    run_name: str = "run"
    group: str = "default"
    variant: str = "baseline"
    out_dir: str = "results/train"

    model: ModelConfig = ModelConfig()

    # data: a directory holding train.bin / val.bin (uint16 tokens), or synthetic tokens
    data_dir: str | None = None
    synthetic_tokens: int = Field(default=200_000, ge=1000)

    # parallelism and numerics
    strategy: Strategy = "ddp"
    precision: Precision = "bf16"
    bucket_cap_mb: float = Field(default=25.0, gt=0)
    grad_accum: int = Field(default=1, ge=1)
    no_sync: bool = True  # skip the gradient all-reduce on non-final accumulation micro-steps
    act_ckpt: bool = False
    compile: bool = False

    # optimization
    micro_batch: int = Field(default=8, ge=1)  # sequences per GPU per micro-step
    max_steps: int = Field(default=200, ge=1)  # optimizer steps
    lr: float = Field(default=6e-4, gt=0)
    min_lr_frac: float = Field(default=0.1, ge=0, le=1)
    warmup_steps: int = Field(default=20, ge=0)
    weight_decay: float = Field(default=0.1, ge=0)
    grad_clip: float = Field(default=1.0, ge=0)
    seed: int = 1337

    # data loading
    num_workers: int = Field(default=2, ge=0)
    pin_memory: bool = True
    prefetch_factor: int = Field(default=2, ge=1)

    # measurement
    log_every: int = Field(default=10, ge=1)
    skip_steps: int = Field(default=10, ge=0)  # warmup steps excluded from throughput statistics
    eval_every: int = Field(default=50, ge=1)
    eval_sequences: int = Field(default=256, ge=1)  # fixed validation set, same for every run
    profile_start: int = Field(default=20, ge=0)  # 0 disables the profiler window
    profile_steps: int = Field(default=5, ge=1)
    peak_tflops: float | None = Field(default=None, gt=0)  # per GPU, dense, for `precision`; enables MFU
    backend: Literal["auto", "nccl", "gloo"] = "auto"

    fault: FaultConfig = FaultConfig()

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        if self.profile_start and self.profile_start + self.profile_steps > self.max_steps:
            raise ValueError("profile window must end before max_steps (or set profile_start=0)")
        if self.skip_steps >= self.max_steps:
            raise ValueError("skip_steps must be smaller than max_steps, or no step is measured")
        return self

    def tokens_per_step(self, world_size: int) -> int:
        return self.micro_batch * self.grad_accum * self.model.block_size * world_size

    def comparison_key(self) -> str:
        """Hash of every setting that changes *what* is trained, ignoring run
        identity, seeds and faults. Runs with equal keys and different world
        sizes form a scaling group."""
        d = self.model_dump()
        for k in (
            "run_name",
            "group",
            "variant",
            "out_dir",
            "seed",
            "fault",
            "log_every",
            "eval_every",
            "eval_sequences",
            "profile_start",
            "profile_steps",
            "peak_tflops",
        ):
            d.pop(k, None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def _coerce(raw: str) -> Any:
    """Parse an override value with YAML rules (ints, floats, bools, null, strings)."""
    return yaml.safe_load(raw)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = data
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot set {dotted!r}: {k!r} is not a section")
        node[keys[-1]] = _coerce(raw)
    return data


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> TrainConfig:
    data: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text())
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"{path}: top level must be a mapping")
        data = loaded or {}
    data = apply_overrides(data, overrides or [])
    return TrainConfig.model_validate(data)
