"""Train a small GPT under DDP or FSDP and record where every step's time goes.

    torchrun --standalone --nproc_per_node=4 -m perflens.train.run \\
        --config configs/train/base.yaml --set variant=bf16 --set precision=bf16

Writes, under ``<out_dir>/<run_name>/``:

* ``steps.jsonl``   -- one line per log interval: loss, tokens/s, per-rank phase times
* ``evals.jsonl``   -- validation loss at fixed steps, with tokens seen and train wall time
* ``summary.json``  -- config, environment, throughput, MFU, memory, profiler
                       attribution per rank, validation loss and the diagnosis

Timing rules (so numbers mean what they say):

* throughput comes from synchronized wall time over whole log intervals, never
  from a single step, and excludes warmup steps, profiled steps and evaluation;
* forward/backward/optimizer are device-timeline times on GPUs (CUDA events),
  data wait is host time spent blocked on the input pipeline;
* communication and exposed communication come only from the profiler window.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from perflens.train import attribution
from perflens.train.config import TrainConfig, load_config
from perflens.train.data import RankStridedSampler, TokenWindows, make_loader, synthetic_tokens
from perflens.train.model import GPT, Block, flops_per_token, num_params
from perflens.train.timing import PhaseClock, UtilSampler

SCHEMA_VERSION = 1
PHASES = ("forward", "backward", "optimizer")
VAL_SEED = 1_000_003  # fixed: every run is validated on the same windows


@dataclass
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    backend: str
    enabled: bool


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def setup_distributed(cfg: TrainConfig) -> DistInfo:
    use_cuda = torch.cuda.is_available()
    backend = cfg.backend if cfg.backend != "auto" else ("nccl" if use_cuda else "gloo")
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", "0"))
        if use_cuda:
            torch.cuda.set_device(local)
        dist.init_process_group(backend=backend)
    else:
        rank, world, local = 0, 1, 0
        if use_cuda:
            torch.cuda.set_device(0)
        if cfg.strategy != "none":  # DDP/FSDP need a process group even for one process
            dist.init_process_group(
                backend=backend, init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
            )
    device = torch.device("cuda", local) if use_cuda else torch.device("cpu")
    return DistInfo(rank, world, local, device, backend, dist.is_initialized())


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _all_gather(obj: Any, info: DistInfo) -> list[Any]:
    if not info.enabled or info.world_size == 1:
        return [obj]
    out: list[Any] = [None] * info.world_size
    dist.all_gather_object(out, obj)
    return out


def _mean_across_ranks(x: torch.Tensor, info: DistInfo) -> float:
    t = x.detach().float().clone()
    if info.enabled and info.world_size > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= info.world_size
    return float(t.item())


def wrap_model(model: GPT, cfg: TrainConfig, info: DistInfo) -> nn.Module:
    if cfg.strategy == "none":
        return model
    if cfg.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        return DDP(
            model,
            device_ids=[info.local_rank] if info.device.type == "cuda" else None,
            bucket_cap_mb=cfg.bucket_cap_mb,
            gradient_as_bucket_view=True,
        )
    # FSDP2: shard each transformer block, then the root (embeddings, final norm, tied head)
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    kwargs: dict[str, Any] = {}
    if cfg.precision == "bf16":
        kwargs["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for module in model.modules():
        if isinstance(module, Block):
            fully_shard(module, **kwargs)
    fully_shard(model, **kwargs)
    return model


def make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    span = max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / span)
    floor = cfg.lr * cfg.min_lr_frac
    return floor + 0.5 * (cfg.lr - floor) * (1.0 + math.cos(math.pi * progress))


def _autocast_factory(cfg: TrainConfig, device: torch.device) -> Callable[[], Any]:
    # FSDP's MixedPrecisionPolicy already runs compute in bf16; autocast is for DDP/none.
    if cfg.precision == "bf16" and cfg.strategy != "fsdp":
        return lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext


def _build_data(cfg: TrainConfig, info: DistInfo) -> tuple[Any, Any]:
    per_rank_train = cfg.max_steps * cfg.grad_accum * cfg.micro_batch
    block = cfg.model.block_size
    if cfg.data_dir:
        root = Path(cfg.data_dir)
        train_ds = TokenWindows(block, cfg.seed, per_rank_train * info.world_size, path=root / "train.bin")
        val_ds = TokenWindows(block, VAL_SEED, cfg.eval_sequences, path=root / "val.bin")
    else:
        toks = synthetic_tokens(cfg.synthetic_tokens, cfg.model.vocab_size, seed=0)
        cut = len(toks) * 9 // 10
        train_ds = TokenWindows(block, cfg.seed, per_rank_train * info.world_size, tokens=toks[:cut])
        val_ds = TokenWindows(block, VAL_SEED, cfg.eval_sequences, tokens=toks[cut:])
    train_loader = make_loader(
        train_ds,
        RankStridedSampler(per_rank_train, info.rank, info.world_size),
        cfg.micro_batch,
        cfg.num_workers,
        cfg.pin_memory,
        cfg.prefetch_factor,
        delay_ms=cfg.fault.loader_delay_ms,
    )
    # Validation: the same eval_sequences windows on every rank and in every run, whatever the
    # GPU count or micro-batch, so validation losses are comparable. No workers, no faults.
    val_loader = DataLoader(val_ds, batch_size=cfg.micro_batch, shuffle=False, num_workers=0)
    return train_loader, val_loader


@torch.no_grad()
def evaluate(model: nn.Module, val_loader: Any, info: DistInfo, autocast: Callable[[], Any]) -> float:
    """Token-weighted mean loss over the fixed validation set. Every rank evaluates the
    same set (FSDP needs all ranks in each forward anyway); ranks are averaged at the end."""
    model.eval()
    total = torch.zeros(2, device=info.device, dtype=torch.float64)
    for x, y in val_loader:
        x = x.to(info.device, non_blocking=True)
        y = y.to(info.device, non_blocking=True)
        with autocast():
            _, loss = model(x, y)
        assert loss is not None
        total[0] += loss.double() * y.numel()
        total[1] += y.numel()
    if info.enabled and info.world_size > 1:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    model.train()
    return float((total[0] / total[1]).item())


def _shell(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def collect_env(info: DistInfo, device_names: list[str]) -> dict[str, Any]:
    cuda = info.device.type == "cuda"
    nccl = None
    if cuda:
        with contextlib.suppress(Exception):
            nccl = ".".join(str(v) for v in torch.cuda.nccl.version())
    repo = Path(__file__).resolve().parents[2]
    return {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "nccl": nccl,
        "backend": info.backend,
        "world_size": info.world_size,
        "devices": device_names,
        "driver": _shell(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        if cuda
        else None,
        "topology": _shell(["nvidia-smi", "topo", "-m"]) if cuda else None,
        "perflens_git_sha": _shell(["git", "-C", str(repo), "rev-parse", "HEAD"]),
    }


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def train(cfg: TrainConfig) -> dict[str, Any] | None:
    info = setup_distributed(cfg)
    try:
        return _train(cfg, info)
    finally:
        if info.enabled and dist.is_initialized():
            dist.destroy_process_group()


def _train(cfg: TrainConfig, info: DistInfo) -> dict[str, Any] | None:
    if cfg.strategy == "none" and info.world_size > 1:
        raise ValueError("strategy=none trains unsynchronized copies; use ddp or fsdp with >1 rank")
    torch.manual_seed(cfg.seed)
    device = info.device
    cuda = device.type == "cuda"
    out_dir = Path(cfg.out_dir) / cfg.run_name
    if info.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("steps.jsonl", "evals.jsonl", "summary.json"):
            (out_dir / name).unlink(missing_ok=True)

    train_loader, val_loader = _build_data(cfg, info)
    model = GPT(cfg.model, act_ckpt=cfg.act_ckpt).to(device)
    n_params = num_params(model)
    fpt = flops_per_token(cfg.model, n_params)
    wrapped = wrap_model(model, cfg, info)
    if cfg.compile:
        wrapped = torch.compile(wrapped)  # type: ignore[assignment]
    opt = make_optimizer(wrapped, cfg)
    autocast = _autocast_factory(cfg, device)
    tokens_per_step = cfg.tokens_per_step(info.world_size)

    clock = PhaseClock(device)
    util = UtilSampler(device)
    batches: Iterator[Any] = iter(train_loader)
    prof_end = cfg.profile_start + cfg.profile_steps if cfg.profile_start else -1
    prof: Any = None
    window: attribution.WindowStats | None = None

    intervals: list[dict[str, Any]] = []  # this rank's per-interval averages
    evals: list[dict[str, Any]] = []
    eval_s_total = 0.0
    interval_eval_ms = 0.0
    interval_data_ms = 0.0
    interval_start_step = cfg.skip_steps
    interval_t0: float | None = None
    run_t0 = time.perf_counter()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(cfg.max_steps):
        if step == cfg.skip_steps:
            _sync(device)
            clock.flush()  # discard warmup phase times
            interval_t0 = time.perf_counter()
            interval_data_ms = interval_eval_ms = 0.0
            util.start()
        if cfg.profile_start and step == cfg.profile_start:
            _sync(device)
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
            prof = profile(activities=activities)
            prof.start()

        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        if info.rank == cfg.fault.straggler_rank and cfg.fault.straggler_ms > 0:
            # Drain this rank's GPU queue first: a host pause shorter than the queued GPU
            # work is otherwise absorbed and never makes the rank late (seen on 2x RTX 3090).
            _sync(device)
            time.sleep(cfg.fault.straggler_ms / 1000.0)

        loss_sum = torch.zeros((), device=device)
        for micro in range(cfg.grad_accum):
            last = micro == cfg.grad_accum - 1
            t = time.perf_counter()
            x, y = next(batches)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            interval_data_ms += (time.perf_counter() - t) * 1000.0

            sync_grads = last or not cfg.no_sync
            if cfg.strategy == "fsdp":
                wrapped.set_requires_gradient_sync(sync_grads)  # type: ignore[operator]
                ctx: Any = contextlib.nullcontext()
            elif cfg.strategy == "ddp" and not sync_grads:
                ctx = wrapped.no_sync()  # type: ignore[operator]
            else:
                ctx = contextlib.nullcontext()
            with ctx:
                tok = clock.start()
                with autocast():
                    _, loss = wrapped(x, y)
                assert loss is not None
                loss = loss / cfg.grad_accum
                clock.stop("forward", tok)
                tok = clock.start()
                loss.backward()
                clock.stop("backward", tok)
            loss_sum += loss.detach().float()

        tok = clock.start()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(wrapped.parameters(), cfg.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        clock.stop("optimizer", tok)

        if prof is not None and step == prof_end - 1:
            _sync(device)
            prof.stop()
            events = attribution.extract_events(prof, use_cuda=cuda)
            window = attribution.summarize_window(events, cfg.profile_steps, "cuda" if cuda else "cpu")
            prof = None

        boundary = step >= cfg.skip_steps and (
            (step + 1 - cfg.skip_steps) % cfg.log_every == 0 or step == cfg.max_steps - 1
        )
        if boundary and interval_t0 is not None:
            _sync(device)
            now = time.perf_counter()
            n = step + 1 - interval_start_step
            phases = clock.flush()
            rec = {
                "rank": info.rank,
                "first_step": interval_start_step + 1,
                "last_step": step + 1,
                "step_ms": ((now - interval_t0) * 1000.0 - interval_eval_ms) / n,
                "data_wait_ms": interval_data_ms / n,
                **{f"{p}_ms": phases.get(p, 0.0) / n for p in PHASES},
                "profiled": cfg.profile_start > 0
                and interval_start_step < prof_end
                and step + 1 > cfg.profile_start,
            }
            intervals.append(rec)
            train_loss = _mean_across_ranks(loss_sum, info)
            ranks = _all_gather(rec, info)
            if info.rank == 0:
                step_ms = statistics.median(r["step_ms"] for r in ranks)
                line = {
                    "step": step + 1,
                    "tokens": (step + 1) * tokens_per_step,
                    "train_loss": train_loss,
                    "lr": lr_at(step, cfg),
                    "step_ms": step_ms,
                    "tokens_per_s": tokens_per_step / (step_ms / 1000.0),
                    "profiled": rec["profiled"],
                    "ranks": ranks,
                }
                with (out_dir / "steps.jsonl").open("a") as fh:
                    fh.write(json.dumps(line) + "\n")
                print(
                    f"step {step + 1}/{cfg.max_steps}  loss {train_loss:.4f}  "
                    f"{line['tokens_per_s']:,.0f} tok/s  {step_ms:.1f} ms/step",
                    flush=True,
                )
            interval_t0 = time.perf_counter()
            interval_start_step = step + 1
            interval_data_ms = interval_eval_ms = 0.0

        if (step + 1) % cfg.eval_every == 0 or step == cfg.max_steps - 1:
            te = time.perf_counter()
            val_loss = evaluate(wrapped, val_loader, info, autocast)
            spent = time.perf_counter() - te
            eval_s_total += spent
            interval_eval_ms += spent * 1000.0
            evals.append(
                {
                    "step": step + 1,
                    "tokens": (step + 1) * tokens_per_step,
                    "train_wall_s": time.perf_counter() - run_t0 - eval_s_total,
                    "val_loss": val_loss,
                }
            )
            if info.rank == 0:
                with (out_dir / "evals.jsonl").open("a") as fh:
                    fh.write(json.dumps(evals[-1]) + "\n")
                print(f"eval @ step {step + 1}: val loss {val_loss:.4f}", flush=True)

    util_pct = util.stop()
    _sync(device)

    steady = [r for r in intervals if not r["profiled"]] or intervals
    rank_stats = attribution.RankStats(
        rank=info.rank,
        step_ms=_median([r["step_ms"] for r in steady]) or 0.0,
        data_wait_ms=_median([r["data_wait_ms"] for r in steady]) or 0.0,
        forward_ms=_median([r["forward_ms"] for r in steady]) or 0.0,
        backward_ms=_median([r["backward_ms"] for r in steady]) or 0.0,
        optimizer_ms=_median([r["optimizer_ms"] for r in steady]) or 0.0,
        window=window,
    )
    checksum = None
    if cfg.strategy != "fsdp":  # FSDP params are sharded; replicas only exist for DDP/none
        checksum = float(sum(p.detach().double().sum().item() for p in model.parameters()))
    per_rank = {
        "stats": rank_stats.to_dict(),
        "device": torch.cuda.get_device_name(device) if cuda else (platform.processor() or "cpu"),
        "peak_mem_mib": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
        "gpu_util_pct": util_pct,
        "param_checksum": checksum,
        "intervals_used": len(steady),
        "throughput_includes_profiled": not any(not r["profiled"] for r in intervals),
    }
    gathered = _all_gather(per_rank, info)
    if info.rank != 0:
        return None

    all_stats = [attribution.RankStats.from_dict(g["stats"]) for g in gathered]
    step_ms = statistics.median(s.step_ms for s in all_stats)
    tps = tokens_per_step / (step_ms / 1000.0) if step_ms > 0 else None
    mfu = None
    if tps is not None and cfg.peak_tflops:
        mfu = tps * fpt / (info.world_size * cfg.peak_tflops * 1e12)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_name": cfg.run_name,
        "group": cfg.group,
        "variant": cfg.variant,
        "comparison_key": cfg.comparison_key(),
        "config": cfg.model_dump(),
        "env": collect_env(info, [g["device"] for g in gathered]),
        "model": {"n_params": n_params, "flops_per_token": fpt},
        "throughput": {
            "tokens_per_step": tokens_per_step,
            "step_ms": step_ms,
            "tokens_per_s": tps,
            "tokens_per_s_per_gpu": tps / info.world_size if tps else None,
            "mfu": mfu,
            "intervals_used": gathered[0]["intervals_used"],
            "includes_profiled_steps": gathered[0]["throughput_includes_profiled"],
        },
        "memory": {"peak_mem_mib": [g["peak_mem_mib"] for g in gathered]},
        "gpu_util_pct": [g["gpu_util_pct"] for g in gathered],
        "ranks": [s.to_dict() for s in all_stats],
        "param_checksums": [g["param_checksum"] for g in gathered],
        "quality": {
            "evals": evals,
            "final_val_loss": evals[-1]["val_loss"] if evals else None,
            "train_wall_s": evals[-1]["train_wall_s"] if evals else None,
        },
        "diagnosis": [d.to_dict() for d in attribution.diagnose(all_stats)],
        "fault": cfg.fault.model_dump(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out_dir / 'summary.json'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML config file")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set model.n_layer=4 (repeatable)",
    )
    args = ap.parse_args(argv)
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
