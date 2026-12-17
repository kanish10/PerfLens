"""REPORT.md for a set of training runs: every number comes from a run's summary.json.

The questions it answers, in the posting's own terms:

* How does throughput scale with GPUs? (scaling efficiency vs. the 1-GPU run)
* For each infrastructure change, did throughput move, and did model quality
  move -- beyond run-to-run noise? The noise rule is PerfLens's detector rule:
  a change counts only if it clears BOTH a relative threshold and 3x the MAD
  of the baseline seeds.
* Where does a step's time go, and did the diagnosis catch the injected faults?
"""

from __future__ import annotations

import json
import statistics
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
TPS_THRESHOLD = 0.05  # same 5% default as the kernel detector
LOSS_THRESHOLD = 0.01
MAD_K = 3.0


@dataclass
class Run:
    path: Path
    s: dict[str, Any]
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.name = self.s["run_name"]

    @property
    def cfg(self) -> dict[str, Any]:
        return dict(self.s["config"])

    @property
    def world(self) -> int:
        return int(self.s["env"]["world_size"])

    @property
    def tps(self) -> float | None:
        v = self.s["throughput"]["tokens_per_s"]
        return float(v) if v is not None else None

    @property
    def val_loss(self) -> float | None:
        v = self.s["quality"]["final_val_loss"]
        return float(v) if v is not None else None

    @property
    def peak_mem(self) -> float | None:
        vals = [v for v in self.s["memory"]["peak_mem_mib"] if v is not None]
        return max(vals) if vals else None

    @property
    def fault_active(self) -> bool:
        f = self.s.get("fault") or {}
        return (f.get("straggler_rank", -1) >= 0 and f.get("straggler_ms", 0) > 0) or f.get(
            "loader_delay_ms", 0
        ) > 0

    @property
    def hardware(self) -> str:
        env = self.s["env"]
        devices = sorted(set(env.get("devices") or []))
        return f"{self.world}x {', '.join(devices) or 'unknown'} (torch {env.get('torch')})"

    def rank0(self) -> dict[str, Any]:
        return dict(self.s["ranks"][0])

    def median_window(self, key: str) -> float | None:
        vals = [r["window"][key] for r in self.s["ranks"] if r.get("window")]
        return statistics.median(vals) if vals else None


def load_runs(root: str | Path) -> list[Run]:
    runs = []
    for p in sorted(Path(root).glob("*/summary.json")):
        s = json.loads(p.read_text())
        if s.get("schema_version") != SCHEMA_VERSION:
            warnings.warn(f"skipping {p}: schema_version {s.get('schema_version')}", stacklevel=2)
            continue
        runs.append(Run(p, s))
    return runs


def mad(values: list[float]) -> float:
    med = statistics.median(values)
    return statistics.median(abs(v - med) for v in values)


def verdict(base: list[float], new: float, higher_is_better: bool, threshold: float) -> tuple[float, str]:
    """(delta %, verdict) for `new` against baseline samples, using the PerfLens rule."""
    med = statistics.median(base)
    spread = MAD_K * mad(base) if len(base) >= 2 else 0.0
    delta = (new - med) / med * 100.0 if med else 0.0
    up = new > med * (1 + threshold) and new > med + spread
    down = new < med * (1 - threshold) and new < med - spread
    if not (up or down):
        label = "within noise"
    elif up == higher_is_better:
        label = "better"
    else:
        label = "worse"
    if len(base) < 2:
        label += " (1 baseline run, no noise estimate)"
    return delta, label


def _fmt(v: float | None, spec: str = ",.0f", suffix: str = "") -> str:
    return "–" if v is None else f"{format(v, spec)}{suffix}"


def _comparable(a: Run, b: Run) -> str | None:
    """Reason a quality comparison is not meaningful, or None if it is."""
    if a.s["env"].get("devices") != b.s["env"].get("devices"):
        return "different hardware"
    if a.s["throughput"]["tokens_per_step"] != b.s["throughput"]["tokens_per_step"]:
        return "different global batch"
    if a.cfg["max_steps"] != b.cfg["max_steps"]:
        return "different step count"
    return None


def _fault_text(r: Run) -> str:
    f = r.s["fault"]
    parts = []
    if f.get("straggler_rank", -1) >= 0 and f.get("straggler_ms", 0) > 0:
        parts.append(f"rank {f['straggler_rank']} sleeps {f['straggler_ms']:g} ms/step")
    if f.get("loader_delay_ms", 0) > 0:
        parts.append(f"loader +{f['loader_delay_ms']:g} ms/batch, {r.cfg['num_workers']} workers")
    return "; ".join(parts)


def _fault_caught(r: Run) -> str:
    f = r.s["fault"]
    kinds = {d["kind"]: d for d in r.s["diagnosis"]}
    checks = []
    if f.get("straggler_rank", -1) >= 0 and f.get("straggler_ms", 0) > 0:
        d = kinds.get("straggler")
        ok = d is not None and d["evidence"].get("straggler_rank") == f["straggler_rank"]
        checks.append("straggler: yes" if ok else "straggler: NO")
    if f.get("loader_delay_ms", 0) > 0:
        checks.append("data stall: yes" if "data" in kinds else "data stall: NO")
    return ", ".join(checks)


def render(
    runs: list[Run],
    root: str,
    tps_threshold: float,
    loss_threshold: float,
    plots: dict[str, str] | None = None,
) -> str:
    lines: list[str] = []
    w = lines.append
    w("# PerfLens Train report")
    w("")
    w(
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')} from `{root}` ({len(runs)} runs). "
        "Every number below is read from that run's `summary.json`; nothing is estimated."
    )
    w("")
    if not runs:
        w("No runs found.")
        return "\n".join(lines) + "\n"

    w("## Hardware and software")
    w("")
    seen: dict[str, Run] = {}
    for r in runs:
        seen.setdefault(r.hardware, r)
    for hw, r in seen.items():
        env = r.s["env"]
        w(
            f"- **{hw}** -- CUDA {env.get('cuda')}, NCCL {env.get('nccl')}, driver {env.get('driver')}, "
            f"backend {env.get('backend')}"
        )
        if env.get("topology"):
            w("")
            w("  ```")
            for t in str(env["topology"]).splitlines():
                w(f"  {t}")
            w("  ```")
    w("")

    w("## Runs")
    w("")
    w(
        "Per-step times are medians over measured intervals (warmup, profiled and eval steps excluded). "
        "Forward/backward/optimizer are GPU-timeline times; data is host time blocked on the loader; "
        "comm and exposed comm come from the profiler window (exposed = not overlapped with compute)."
    )
    w("")
    w(
        "| run | group/variant | GPUs | strategy | precision | accum | tok/s | tok/s/GPU | MFU | step ms "
        "| data | fwd | bwd | opt | comm | exposed | peak MiB | val loss |"
    )
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        c, t, r0 = r.cfg, r.s["throughput"], r.rank0()
        mfu = t["mfu"] * 100 if t["mfu"] is not None else None
        cells = [
            r.name,
            f"{r.s['group']}/{r.s['variant']}",
            str(r.world),
            c["strategy"],
            c["precision"],
            str(c["grad_accum"]),
            _fmt(r.tps),
            _fmt(t["tokens_per_s_per_gpu"]),
            _fmt(mfu, ".1f", "%"),
            _fmt(t["step_ms"], ".1f"),
            _fmt(r0["data_wait_ms"], ".1f"),
            _fmt(r0["forward_ms"], ".1f"),
            _fmt(r0["backward_ms"], ".1f"),
            _fmt(r0["optimizer_ms"], ".1f"),
            _fmt(r.median_window("comm_ms"), ".1f"),
            _fmt(r.median_window("exposed_comm_ms"), ".1f"),
            _fmt(r.peak_mem),
            _fmt(r.val_loss, ".4f"),
        ]
        w("| " + " | ".join(cells) + " |")
    w("")

    # ---- scaling -----------------------------------------------------------
    clean = [r for r in runs if not r.fault_active and r.tps is not None]
    by_key: dict[str, list[Run]] = {}
    for r in clean:
        by_key.setdefault(r.s["comparison_key"], []).append(r)
    scaling = {k: v for k, v in by_key.items() if len({r.world for r in v}) >= 2}
    w("## Scaling")
    w("")
    if not scaling:
        w("No configuration was run at more than one GPU count.")
        w("")
    for key, rs in scaling.items():
        worlds = sorted({r.world for r in rs})
        med = {n: statistics.median(r.tps for r in rs if r.world == n and r.tps) for n in worlds}
        ref_n = worlds[0]
        label = "1 GPU" if ref_n == 1 else f"{ref_n} GPUs (no 1-GPU run)"
        w(f"Config `{key}` ({rs[0].cfg['strategy']}, {rs[0].cfg['precision']}), efficiency vs {label}:")
        w("")
        w("| GPUs | runs | tok/s (median) | scaling efficiency |")
        w("|---|---|---|---|")
        for n in worlds:
            eff = med[n] / (med[ref_n] * n / ref_n) * 100
            w(f"| {n} | {sum(1 for r in rs if r.world == n)} | {med[n]:,.0f} | {eff:.0f}% |")
        w("")

    # ---- infra changes vs baseline ------------------------------------------
    w("## Infrastructure changes vs. baseline")
    w("")
    w(
        f"Rule (same as the kernel detector): a change counts only if it clears both a relative threshold "
        f"(throughput {tps_threshold:.0%}, val loss {loss_threshold:.0%}) and {MAD_K:g}x the MAD of the "
        "baseline seeds. Quality is compared only at the same hardware, global batch and step count."
    )
    w("")
    groups: dict[str, list[Run]] = {}
    for r in clean:
        groups.setdefault(r.s["group"], []).append(r)
    any_rows = False
    for g, rs in groups.items():
        base = [r for r in rs if r.s["variant"] == "baseline"]
        variants = sorted({r.s["variant"] for r in rs} - {"baseline"})
        if not base or not variants:
            continue
        any_rows = True
        base_tps = [r.tps for r in base if r.tps is not None]
        base_loss = [r.val_loss for r in base if r.val_loss is not None]
        w(
            f"**Group `{g}`** -- baseline: {len(base)} run(s), {statistics.median(base_tps):,.0f} tok/s, "
            f"val loss {statistics.median(base_loss):.4f}"
        )
        w("")
        w("| variant | runs | tok/s | Δ tok/s | throughput | val loss | Δ loss | quality | peak MiB |")
        w("|---|---|---|---|---|---|---|---|---|")
        for v in variants:
            vr = [r for r in rs if r.s["variant"] == v]
            tps = statistics.median(r.tps for r in vr if r.tps is not None)
            d_tps, tps_v = verdict(base_tps, tps, higher_is_better=True, threshold=tps_threshold)
            reason = _comparable(base[0], vr[0])
            losses = [r.val_loss for r in vr if r.val_loss is not None]
            if reason or not losses or not base_loss:
                loss_cell, d_loss_cell, q_v = "–", "–", f"n/a ({reason or 'no eval'})"
            else:
                loss = statistics.median(losses)
                d_loss, q_v = verdict(base_loss, loss, higher_is_better=False, threshold=loss_threshold)
                loss_cell, d_loss_cell = f"{loss:.4f}", f"{d_loss:+.2f}%"
            mems = [r.peak_mem for r in vr if r.peak_mem is not None]
            w(
                f"| {v} | {len(vr)} | {tps:,.0f} | {d_tps:+.1f}% | {tps_v} | {loss_cell} | {d_loss_cell} | "
                f"{q_v} | {_fmt(max(mems) if mems else None)} |"
            )
        w("")
    if not any_rows:
        w("No group has both a `baseline` and another variant.")
        w("")

    # ---- diagnosis -----------------------------------------------------------
    w("## Diagnosis")
    w("")
    faulty = [r for r in runs if r.fault_active]
    if faulty:
        w("Injected faults, and whether the attribution named the right cause:")
        w("")
        w("| run | injected fault | caught | diagnosis |")
        w("|---|---|---|---|")
        for r in faulty:
            summary = "; ".join(d["summary"] for d in r.s["diagnosis"])
            w(f"| {r.name} | {_fault_text(r)} | {_fault_caught(r)} | {summary} |")
        w("")
    flagged = [r for r in runs if not r.fault_active and any(d["kind"] != "none" for d in r.s["diagnosis"])]
    if flagged:
        w("Bottlenecks flagged in runs without injected faults:")
        w("")
        for r in flagged:
            for d in r.s["diagnosis"]:
                w(f"- **{r.name}**: {d['summary']}")
        w("")
    if not faulty and not flagged:
        w("No bottlenecks flagged.")
        w("")

    if plots:
        w("## Plots")
        w("")
        for title, rel in plots.items():
            w(f"![{title}]({rel})")
            w("")

    w("## Sources")
    w("")
    for r in runs:
        w(f"- `{r.name}`: `{r.path}`")
    return "\n".join(lines) + "\n"


def make_plots(runs: list[Run], out_dir: Path) -> dict[str, str]:
    """Validation loss vs tokens per group. Returns {title: relative path}; {} without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {}
    out: dict[str, str] = {}
    groups: dict[str, list[Run]] = {}
    for r in runs:
        if not r.fault_active:
            groups.setdefault(r.s["group"], []).append(r)
    for g, rs in groups.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        for r in rs:
            ev = r.s["quality"]["evals"]
            if ev:
                ax.plot(
                    [e["tokens"] / 1e6 for e in ev],
                    [e["val_loss"] for e in ev],
                    marker="o",
                    label=f"{r.s['variant']} ({r.name})",
                )
        ax.set_xlabel("tokens seen (millions)")
        ax.set_ylabel("validation loss")
        ax.set_title(f"group {g}: validation loss")
        ax.legend(fontsize=7)
        fig.tight_layout()
        name = f"val_loss_{g}.png"
        fig.savefig(out_dir / name, dpi=120)
        plt.close(fig)
        out[f"validation loss, group {g}"] = name
    return out


def write_report(
    root: str | Path,
    out: str | Path,
    tps_threshold: float = TPS_THRESHOLD,
    loss_threshold: float = LOSS_THRESHOLD,
    plots: bool = True,
) -> Path:
    runs = load_runs(root)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pngs = make_plots(runs, out_path.parent) if plots else {}
    out_path.write_text(render(runs, str(root), tps_threshold, loss_threshold, pngs))
    return out_path
