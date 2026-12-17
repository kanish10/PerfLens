"""Phase timing that does not force a sync every step.

On CUDA, each phase is bracketed by CUDA events and the elapsed times are read
only at log boundaries (after one explicit synchronize), so the host can keep
queueing work ahead of the GPU between boundaries. On CPU everything is
synchronous and a perf_counter is enough.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import torch


class PhaseClock:
    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self._pending: list[tuple[str, Any, Any]] = []
        self._totals: dict[str, float] = defaultdict(float)

    def start(self) -> Any:
        if self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def stop(self, name: str, token: Any) -> None:
        if self.cuda:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._pending.append((name, token, end))
        else:
            self._totals[name] += (time.perf_counter() - token) * 1000.0

    def add_host_ms(self, name: str, ms: float) -> None:
        self._totals[name] += ms

    def flush(self) -> dict[str, float]:
        """Total ms per phase since the last flush. Call after torch.cuda.synchronize()."""
        for name, start, end in self._pending:
            self._totals[name] += float(start.elapsed_time(end))
        self._pending.clear()
        out = dict(self._totals)
        self._totals.clear()
        return out


class UtilSampler:
    """Samples GPU utilization in a background thread via torch.cuda.utilization
    (NVML). Silently disabled if NVML is unavailable."""

    def __init__(self, device: torch.device, period_s: float = 0.5) -> None:
        import threading

        self.device = device
        self.period_s = period_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = device.type == "cuda"
        if self.enabled:
            try:
                torch.cuda.utilization(device)
            except Exception:  # NVML missing or unsupported
                self.enabled = False
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.samples.append(float(torch.cuda.utilization(self.device)))
            except Exception:
                return

    def start(self) -> None:
        if self._thread is not None:
            self._thread.start()

    def stop(self) -> float | None:
        if self._thread is None:
            return None
        self._stop.set()
        self._thread.join(timeout=2)
        return sum(self.samples) / len(self.samples) if self.samples else None
