"""PerfLens Train: ties distributed-training performance to model quality.

PerfLens itself catches CUDA kernel regressions. This subpackage applies the
same discipline (repeated runs, median + MAD noise guards, evidence before
conclusions) to multi-GPU training runs:

* ``run``         -- a torchrun entry point that trains a small GPT with DDP or
                     FSDP and records per-step phase timings, throughput, MFU,
                     memory, communication time and validation loss.
* ``attribution`` -- turns profiler windows into compute / communication /
                     exposed-communication time and diagnoses stragglers and
                     data-loader stalls.
* ``report``      -- joins every run's system metrics with its loss curve and
                     says, per infrastructure change, whether throughput and
                     quality moved beyond run-to-run noise.

Nothing here invents a number: every figure in a generated report comes from a
run's ``summary.json`` and is labeled with the hardware it ran on.
"""
