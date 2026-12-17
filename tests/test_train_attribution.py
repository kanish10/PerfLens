"""Interval math and diagnosis rules -- pure Python, no torch needed."""

from __future__ import annotations

import pytest

from perflens.train.attribution import (
    Event,
    RankStats,
    WindowStats,
    classify_cuda_kernel,
    diagnose,
    intersection_length,
    length,
    merge,
    summarize_window,
)


def test_merge_unions_overlapping_and_nested_intervals():
    assert merge([(5, 10), (0, 3), (2, 4), (6, 8), (12, 12)]) == [(0, 4), (5, 10)]
    assert length(merge([(0, 10), (2, 3), (9, 15)])) == 15


def test_intersection_length_sweeps_both_lists():
    a = merge([(0, 10), (20, 30)])
    b = merge([(5, 25)])
    assert intersection_length(a, b) == 10  # [5,10] + [20,25]
    assert intersection_length(a, []) == 0


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>)", "comm"),
        ("ncclKernel_ReduceScatter_RING_LL_Sum_bf16", "comm"),
        ("Memcpy HtoD (Pinned -> Device)", "memcpy"),
        ("Memset (Device)", "memcpy"),
        ("ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn", "compute"),
    ],
)
def test_classify_cuda_kernel(name: str, kind: str):
    assert classify_cuda_kernel(name) == kind


def test_summarize_window_counts_overlap_once_and_reports_exposed_comm():
    events = [
        Event("gemm", 0, 10_000, "compute"),
        Event("gemm", 20_000, 30_000, "compute"),
        Event("nccl_a", 5_000, 25_000, "comm"),
        Event("nccl_b", 6_000, 8_000, "comm"),  # inside nccl_a: must not double-count
        Event("memcpy", 30_000, 31_000, "memcpy"),
    ]
    w = summarize_window(events, steps=2, source="cuda")
    assert w.compute_ms == pytest.approx(10.0)  # 20 ms over 2 steps
    assert w.comm_ms == pytest.approx(10.0)  # union [5,25] ms = 20 ms over 2 steps
    assert w.exposed_comm_ms == pytest.approx(5.0)  # [10,20] ms not overlapped = 10 ms / 2
    assert w.memcpy_ms == pytest.approx(0.5)
    assert w.comm_calls_per_step == 1.0


def test_summarize_window_rejects_zero_steps():
    with pytest.raises(ValueError):
        summarize_window([], steps=0, source="cpu")


def _rank(rank: int, step: float, comm: float, exposed: float | None = None, data: float = 0.5) -> RankStats:
    window = WindowStats(1, "cuda", step - comm, comm, comm if exposed is None else exposed, 0.0, 2.0)
    return RankStats(rank, step, data, 10.0, 20.0, 2.0, window)


def test_diagnose_names_the_rank_that_barely_waits_as_straggler():
    ranks = [_rank(0, 100, 55), _rank(1, 100, 52), _rank(2, 100, 4), _rank(3, 100, 57)]
    kinds = {d.kind: d for d in diagnose(ranks)}
    assert kinds["straggler"].evidence["straggler_rank"] == 2
    assert "communication" not in kinds  # waiting caused by a straggler is not a network problem


def test_diagnose_ignores_ordinary_jitter_between_ranks():
    # 30% spread, but the "fast" rank still waits half as long as the others: jitter, not a straggler
    ranks = [_rank(0, 100, 30, exposed=5), _rank(1, 100, 60, exposed=5)]
    assert [d.kind for d in diagnose(ranks)] == ["none"]


def test_diagnose_flags_data_stalls():
    ranks = [_rank(r, 100, 5, data=40) for r in range(2)]
    assert diagnose(ranks)[0].kind == "data"


def test_diagnose_flags_exposed_communication_when_balanced():
    ranks = [_rank(r, 100, 40, exposed=30) for r in range(4)]
    (d,) = diagnose(ranks)
    assert d.kind == "communication"
    assert d.evidence["exposed_comm_ms"] == 30


def test_diagnose_without_profiler_windows_still_checks_data():
    ranks = [RankStats(0, 50, 1, 10, 20, 2, None)]
    assert [d.kind for d in diagnose(ranks)] == ["none"]
    assert diagnose([]) == []


def test_rank_stats_round_trip():
    r = _rank(3, 80, 12)
    assert RankStats.from_dict(r.to_dict()) == r
