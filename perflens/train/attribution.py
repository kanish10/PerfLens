"""Where does a training step's time go, and which rank or stage is to blame?

Two inputs:

* profiler windows -- a few steps traced with torch.profiler. On GPUs we use the
  device timeline (CUDA kernels): NCCL kernels are communication, everything
  else is compute or memcpy. On CPU (gloo, used by the tests) we use the gloo
  work events and aten ops. From those we compute per-step *communication*
  time (union of collective intervals) and *exposed* communication (the part
  not overlapped by any compute). Unions matter: overlapping collectives must
  not be double-counted.
* per-rank step phase timings -- data wait, forward, backward, optimizer.

``diagnose`` turns these into findings. The straggler rule rests on a simple
fact about collectives: every rank waits inside the all-reduce until the
slowest rank arrives, so the slow rank is the one that spends the *least*
time in communication while the others spend the most.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Kind = Literal["compute", "comm", "memcpy"]

_COMM_RE = re.compile(r"nccl|^gloo:", re.IGNORECASE)
_MEMCPY_RE = re.compile(r"memcpy|memset", re.IGNORECASE)


@dataclass(frozen=True)
class Event:
    name: str
    start_us: float
    end_us: float
    kind: Kind


def classify_cuda_kernel(name: str) -> Kind:
    if _COMM_RE.search(name):
        return "comm"
    if _MEMCPY_RE.search(name):
        return "memcpy"
    return "compute"


def merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of half-open intervals, sorted and non-overlapping."""
    out: list[tuple[float, float]] = []
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def length(merged: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in merged)


def intersection_length(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    """Total overlap between two *merged* interval lists (two-pointer sweep)."""
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


@dataclass
class WindowStats:
    """Per-step averages over one profiler window on one rank."""

    steps: int
    source: str  # "cuda" (device timeline) or "cpu" (gloo work + aten ops)
    compute_ms: float
    comm_ms: float
    exposed_comm_ms: float
    memcpy_ms: float
    comm_calls_per_step: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_window(events: list[Event], steps: int, source: str) -> WindowStats:
    if steps <= 0:
        raise ValueError("steps must be positive")
    compute = merge([(e.start_us, e.end_us) for e in events if e.kind == "compute"])
    comm = merge([(e.start_us, e.end_us) for e in events if e.kind == "comm"])
    memcpy = merge([(e.start_us, e.end_us) for e in events if e.kind == "memcpy"])
    comm_total = length(comm)
    exposed = comm_total - intersection_length(comm, compute)
    n_comm = sum(1 for e in events if e.kind == "comm")
    us_to_ms_per_step = 1.0 / (1000.0 * steps)
    return WindowStats(
        steps=steps,
        source=source,
        compute_ms=length(compute) * us_to_ms_per_step,
        comm_ms=comm_total * us_to_ms_per_step,
        exposed_comm_ms=exposed * us_to_ms_per_step,
        memcpy_ms=length(memcpy) * us_to_ms_per_step,
        comm_calls_per_step=n_comm / steps,
    )


def extract_events(prof: Any, use_cuda: bool) -> list[Event]:
    """Pull the events we classify out of a finished torch.profiler.profile."""
    from torch.autograd import DeviceType

    events: list[Event] = []
    for e in prof.events():
        name = e.name
        start, end = float(e.time_range.start), float(e.time_range.end)
        if use_cuda:
            if e.device_type != DeviceType.CUDA:
                continue
            events.append(Event(name, start, end, classify_cuda_kernel(name)))
        else:
            # CPU/gloo: collectives run on gloo worker threads ("gloo:all_reduce");
            # compute is the aten ops. c10d::* entries are just enqueue calls.
            if name.startswith("gloo:"):
                events.append(Event(name, start, end, "comm"))
            elif name.startswith("aten::"):
                events.append(Event(name, start, end, "compute"))
    return events


# ---------------------------------------------------------------------------
# diagnosis
# ---------------------------------------------------------------------------


@dataclass
class RankStats:
    rank: int
    step_ms: float  # synchronized wall time per optimizer step
    data_wait_ms: float  # host time blocked on the input pipeline, per step
    forward_ms: float
    backward_ms: float
    optimizer_ms: float
    window: WindowStats | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RankStats:
        w = d.get("window")
        return cls(
            rank=d["rank"],
            step_ms=d["step_ms"],
            data_wait_ms=d["data_wait_ms"],
            forward_ms=d["forward_ms"],
            backward_ms=d["backward_ms"],
            optimizer_ms=d["optimizer_ms"],
            window=WindowStats(**w) if w else None,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["window"] = self.window.to_dict() if self.window else None
        return d


@dataclass
class Diagnosis:
    kind: Literal["data", "straggler", "communication", "none"]
    summary: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DATA_FRAC = 0.15  # ranks spend >= 15% of a step waiting for batches
STRAGGLER_FRAC = 0.20  # comm-time spread across ranks >= 20% of a step ...
STRAGGLER_RATIO = 0.35  # ... AND the slow rank's comm time <= 35% of the others' median
COMM_FRAC = 0.25  # >= 25% of a step is communication not hidden behind compute


def diagnose(ranks: list[RankStats]) -> list[Diagnosis]:
    if not ranks:
        return []
    step = statistics.median(r.step_ms for r in ranks)
    if step <= 0:
        return []
    out: list[Diagnosis] = []

    data_frac = statistics.median(r.data_wait_ms / r.step_ms for r in ranks if r.step_ms > 0)
    if data_frac >= DATA_FRAC:
        out.append(
            Diagnosis(
                "data",
                f"input pipeline: ranks wait {data_frac:.0%} of each step for batches "
                "(more loader workers, pinned memory or faster storage would help)",
                {
                    "data_wait_ms": {r.rank: round(r.data_wait_ms, 2) for r in ranks},
                    "step_ms": round(step, 2),
                },
            )
        )

    windowed = [r for r in ranks if r.window is not None]
    straggler_found = False
    if len(windowed) >= 2:
        comm = {r.rank: r.window.comm_ms for r in windowed if r.window is not None}
        slow = min(comm, key=lambda k: comm[k])
        others = [v for k, v in comm.items() if k != slow]
        spread = max(comm.values()) - comm[slow]
        # Both conditions, so ordinary rank-to-rank jitter is not called a straggler:
        # the gap must be a real share of the step, and the slow rank must barely wait.
        if spread >= STRAGGLER_FRAC * step and comm[slow] <= STRAGGLER_RATIO * statistics.median(others):
            straggler_found = True
            out.append(
                Diagnosis(
                    "straggler",
                    f"rank {slow} is the straggler: it spends {comm[slow]:.1f} ms/step in collectives "
                    f"while the other ranks spend {statistics.median(others):.1f} ms waiting for it",
                    {
                        "straggler_rank": slow,
                        "comm_ms": {k: round(v, 2) for k, v in comm.items()},
                        "step_ms": round(step, 2),
                    },
                )
            )

    if windowed and not straggler_found:
        exposed = statistics.median(r.window.exposed_comm_ms for r in windowed if r.window is not None)
        if exposed / step >= COMM_FRAC:
            out.append(
                Diagnosis(
                    "communication",
                    f"communication: {exposed:.1f} ms/step ({exposed / step:.0%}) of collective time is "
                    "not overlapped with compute "
                    "(overlap more, sync less often, or use a faster interconnect)",
                    {"exposed_comm_ms": round(exposed, 2), "step_ms": round(step, 2)},
                )
            )

    if not out:
        out.append(Diagnosis("none", "no input, straggler or communication bottleneck above thresholds"))
    return out
