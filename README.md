# PerfLens

A nightly CI system that catches and explains CUDA kernel performance
regressions. GitHub Actions on a self-hosted RTX 3060 runner profiles a
kernel suite with Nsight Compute, logs hardware metrics to SQLite, a
noise-aware statistical detector flags regressions against stored baselines,
and an LLM triage agent correlates the metric deltas with the kernel source
diff to produce a root-cause report that gates PRs.

The agent explains; it never auto-reverts or auto-merges. A human reads the
report and decides.

## Features

- Nsight Compute collection across a configurable kernel suite (`suite.yaml`),
  5 reps per kernel, results logged to SQLite
- Per-GPU baselines (median + MAD); comparisons across a different GPU or
  driver are refused rather than silently producing a misleading result
- Regression detection gated on both a relative-delta threshold and a noise
  floor (median + 3×MAD), so it neither fires on noisy kernels nor misses
  small, consistent regressions on stable ones
- A root-cause triage agent with four read-only tools -- findings, metric
  history, source diff, commit log -- backed by Claude or Groq
- Markdown reports, PR comments, and commit-status gating via `gh`
- A read-only FastAPI + React dashboard over the same SQLite store
- `perflens tune`: compiler-in-the-loop search over a kernel's compile flags
  and launch parameters, comparing random, evolutionary, and agent-guided
  search against exhaustive ground truth (see below)
- `perflens train`: the same discipline applied to multi-GPU training. A
  small GPT trains under DDP or FSDP; every step is split into data,
  forward, backward, optimizer and (exposed) communication time; and each
  infrastructure change is judged on throughput *and* validation loss
  against run-to-run noise (see below)

## Case study: a caught regression

`paged_attention_kernel` in [`gpu-engine`](https://github.com/kanish10/LLM-Inference-Server/tree/main/gpu-engine)
was deliberately regressed on a
[`demo-regression` branch](https://github.com/kanish10/LLM-Inference-Server/blob/demo-regression/gpu-engine/src/kernels/attention.cu):
128 per-thread running-sum accumulators were added, framed as debug
instrumentation for tracing a NaN back to its source key -- the kind of
change an engineer might genuinely make without weighing its register cost.

Run against a real RTX 3060, PerfLens's detector caught it:

```
[MINOR] inference.paged_attention/...paged_attention_kernel(...) duration_ns: 4416 -> 5024 (+13.77%)
```

`launch__registers_per_thread` went from 40 to 155 (+287.5%). Every other
suite entry was unaffected, confirming the regression was correctly isolated
to the one kernel that actually changed. Correctness held: 24/41 exact
top-1 token matches against the CPU oracle, unchanged from baseline.

The triage agent's report (Groq `openai/gpt-oss-120b` via
`perflens/groq_adapter.py`; Claude is the default backend, see "How the
triage agent works"):

> **Evidence:** duration_ns increased from 4416 to 5024 (+13.77%).
> regs_per_thread increased by +287.5%. dram throughput decreased by
> -1.024%. occupancy changed by +0.936%. L2 hit rate decreased by -2.459%.
> The diff adds a per-thread float array `chk[128]` and associated loops,
> which directly raises register usage.
>
> **Root-cause hypothesis:** The added diagnostic checksum array
> `float chk[128]` and its initialization/accumulation loops increase
> registers per thread by ~287%, causing register pressure and likely
> spills, leading to the observed ~14% runtime regression.
>
> **Confidence:** high
>
> **Next diagnostic step:** Run Nsight Compute with `--section=Registers
> --section=Spills` or `--set full` on `paged_attention_kernel` to verify
> register count and spill metrics, and examine `__launch_bounds__` or
> consider moving `chk` to shared memory or removing it.

Full report: [`reports/2026-08-23.md`](reports/2026-08-23.md).

Occupancy stayed essentially flat here rather than dropping -- this kernel's
block size already keeps it scheduling-bound, not register-bound, even at
155 registers/thread. The agent reported that correctly instead of assuming
the more common "registers up, occupancy down" pattern, and still correctly
attributed the slowdown to register-pressure and spill overhead adding raw
per-thread latency.

Running this end to end surfaced and fixed two real bugs, both with
regression tests: `collect.py`'s CSV parser assumed `ncu`'s stdout was pure
CSV, but `ncu`'s own progress messages and the profiled program's stdout are
interleaved with the `--csv` block; and `report.py` matched the agent's
narrative back to a finding on the full demangled kernel name, which a model
restating it doesn't always reproduce byte-for-byte -- it now matches on the
suite entry name instead, and the rendered severity always comes from the
detector rather than the agent's restatement of it. A stale `suite.yaml`
(wrong `kernel_regex`, source paths pointing at files that no longer existed,
a CLI flag `bench_decode` doesn't have) and a `gpu-engine` build bug (three
missing source files in `CMakeLists.txt`, so its CUDA path had never linked)
were also found and fixed along the way.

## Architecture

```mermaid
flowchart LR
    subgraph runner ["self-hosted RTX 3060 runner"]
        ncu["Nsight Compute\n(ncu --csv)"] --> collect["collect.py\nparse CSV"]
        collect --> db[("SQLite\nWAL mode")]
        db --> detect["detect.py\nmedian + 3*MAD"]
        detect --> triage["triage.py\ntriage agent\n(read-only tools)"]
        gitctx["gitctx.py\ndiff + log,\nscoped to source_paths"] --> triage
        triage --> report["report.py\nMarkdown + gh"]
    end
    report --> pr["PR comment +\ncommit status"]
    report --> issue["nightly issue\non major finding"]
    db --> dash["dashboard/ (FastAPI)\ndashboard-ui/ (React)"]
```

Design lineage: the statistical discipline (repeated trials against
nondeterminism, hermetic baselines) comes from a benchmark orchestrator built
for a prior project; the nightly-pipeline plumbing (Actions -> analyze ->
report) comes from an options-screener pipeline. PerfLens fuses both and
points them at GPU kernels.

## Repo layout

```
perflens/
  cli.py       perflens run|baseline|detect|triage|report|gate|tune
  collect.py   ncu invocation + CSV parsing -> KernelResultRecord
  store.py     SQLite (WAL) schema + queries: runs, kernel_results, baselines
  detect.py    median + 3*MAD noise-aware regression/improvement detector
  triage.py    triage agent: read-only tools + strict-schema final report
  groq_adapter.py  Groq backend for triage.py (Claude is the default)
  report.py    Markdown rendering + gh PR comment / commit status
  gitctx.py    diffs and commit logs scoped to a suite entry's source_paths
  models.py    shared pydantic models
  dashboard/   FastAPI read-only API over the SQLite store
  tune/        compiler-in-the-loop tuning: search spaces, ptxas parsing,
               GPU runner, random/evo/exhaustive search, the tuning agent,
               SQLite tables, and the results report
  train/       distributed training: the GPT, the torchrun entry point,
               data loading, phase timing, profiler attribution and
               diagnosis, and the throughput-vs-quality report
tests/         179 tests: synthetic detector cases, fixture CSV parsing,
                a stubbed-client triage run, a real temp git repo for
                gitctx, full CLI wiring, the tuner (real nvcc 12.8
                ptxas logs, a scripted agent client, a synthetic landscape),
                and training (interval math, report rules, and two-process
                gloo runs through torchrun)
configs/train/ base.yaml (the GPU experiment) and cpu-smoke.yaml
dashboard-ui/  React + TypeScript dashboard
scripts/       demo_fixture_triage.py -- run the real agent on fixture data
               run_tune_experiment.sh -- the full tuning experiment on the GPU box
               run_train_matrix.sh -- the distributed-training experiment
.github/workflows/
  ci.yml        lint + type-check + test, plus CPU training tests (GitHub-hosted)
  nightly.yml   the nightly collection + triage pipeline (self-hosted GPU runner)
  pr-gate.yml   the PR gate (self-hosted GPU runner, same-repo + label only)
reports/        generated Markdown lands here (nightly + PR runs)
suite.yaml      kernel suite manifest
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dashboard]"

pytest                    # 137 tests, no GPU required
ruff check perflens tests
mypy perflens
```

Everything above runs on any machine. The commands below need a real NVIDIA
GPU with Nsight Compute (`ncu`) on `PATH`, and the sibling `gpu-engine` /
`cuda-ray-tracer` checkouts that `suite.yaml` points at:

```bash
perflens run --branch main                       # collect the whole suite
perflens baseline set --run 1                     # seed a baseline from run 1
perflens run --branch main                        # a second run to compare
perflens detect --run 2                           # print findings vs. baseline
perflens triage --run 2                           # needs ANTHROPIC_API_KEY or GROQ_API_KEY
perflens report --run 2 --nightly                 # render reports/YYYY-MM-DD.md
perflens gate --run 2 --pr 42                      # detect+triage+report+gate, exit 1 on major
```

`perflens triage`/`gate` don't take `--base-sha`/`--head-sha` in the normal
path -- each suite entry's own source commits are resolved automatically per
entry (see "How the triage agent works" below); those flags exist only to
force one explicit pair, which is only correct when every entry shares one
repo. `perflens --help` and `perflens <command> --help` document every flag.

## How detection works

For each `(entry, kernel)` in a run, compare the median `duration_ns` across
`suite.yaml`'s `reps` (5 by default) against a stored baseline median + MAD
(median absolute deviation). It's a **regression** iff *both*:

```
median_new > median_base * 1.05        # 5% relative-delta threshold
median_new > median_base + 3 * MAD_base  # noise-floor guard
```

Both gates matter: the first alone would flag a kernel with high natural
variance on every noisy run; the second alone would let a low-variance
kernel's real 3% regression slide by unflagged forever. Secondary metrics
(`occupancy_pct`, `dram_pct`, `l2_hit_pct`, `regs_per_thread`, block/grid
size, IPC) are attached as **diagnostic evidence only** -- they never gate a
finding by themselves, they just give the triage agent something to reason
about. The mirror condition on the other side flags an **improvement**, with
a suggested `perflens baseline set` command so the new normal gets adopted.
Baselines never compare across a different `gpu`/`driver` string -- that
comparison is silently skipped rather than producing a misleading finding.

`tests/test_detect.py` covers the cases this logic is held to: a clean 20%
regression is caught, 3% noise is not flagged, a kernel with naturally high
variance needs a proportionally bigger delta to trip the gate, and the
improvement path is exercised too.

## How the triage agent works

By default `triage.py` talks to Claude (`--model claude-*`, needs
`ANTHROPIC_API_KEY`). It can also talk to any Groq model (`--model` set to
anything else, e.g. `openai/gpt-oss-120b`, needs `GROQ_API_KEY` and the
`groq` extra: `pip install -e ".[groq]"`) via `perflens/groq_adapter.py`,
which translates between Anthropic's Messages-API tool-call shape and Groq's
OpenAI-compatible chat-completions shape on every call -- the agent loop is
written once, against the Anthropic shape, and doesn't need to know which
backend is actually running.

The agent gets four **read-only** tools -- `get_findings`,
`get_metric_history`, `get_kernel_diff`, `get_commit_log` -- all scoped to the
specific suite entry's `source_paths`, so it can never see a diff outside the
kernel that actually regressed. It never gets write access to the repo, the
database, or CI. Its final answer is forced through a `submit_triage_report`
tool with a strict JSON schema, so the output is always a validated Pydantic
`TriageReport`, never freeform prose a downstream renderer has to parse
hopefully. Only `regression` findings go to the agent -- an `improvement` has
no severity to report and no root cause to explain.

**Resolving the right source commits across sibling repos.** A suite entry's
kernel source doesn't live in this repo -- `suite.yaml`'s `cwd` points at a
sibling checkout (`../gpu-engine`, `../cuda-ray-tracer`), each with its own
independent commit history that shares no SHA namespace with this repo or
with each other. So `get_kernel_diff`/`get_commit_log` don't take `base_sha`/
`head_sha` as agent-supplied arguments -- the agent can't know the right
values for a repo it's never seen. Instead, `collect.py` records each entry's
own repo HEAD (`source_sha`) alongside every measurement at collection time,
and `TriageContext.resolve_shas` looks up, per entry: `head` = this run's
recorded `source_sha` for that entry, `base` = the `source_sha` recorded for
that entry in whichever run its baseline was set from. The agent just names
the `entry`; the correct commit pair for that entry's own repo comes back
automatically (`tests/test_triage.py::test_resolve_shas_uses_recorded_source_sha_not_this_repos_history`).

The system prompt asks for, per finding: severity (as set by the detector),
an evidence summary quoting exact metric deltas, a root-cause hypothesis tied
to a *specific* diff hunk or commit the agent actually saw via the tools, a
confidence level, and a next diagnostic step. If the diff can't explain the
delta, the agent is instructed to say so and hypothesize environment causes
(clock state, driver version, thermal throttling) rather than invent a code
change that isn't there.

## Compiler-in-the-loop tuning (`perflens tune`)

The triage agent explains slowdowns after the fact. `perflens tune` puts an
agent inside the optimization loop instead, and measures whether that
actually beats conventional search.

For one gpu-engine kernel, it searches a declared space of compile flags and
launch parameters. Every candidate goes through the same pipeline:

1. compiled with nvcc `-Xptxas -v`, recording compile time plus registers,
   spills, and ptxas warnings;
2. checked against the FP32 CPU reference, so a fast but wrong
   configuration is never accepted;
3. timed on the GPU (cudaEvent median of 200 samples, with MAD).

The kernel-side harness that builds, checks, and times candidates lives in
gpu-engine ([`bench/TUNING.md`](https://github.com/kanish10/LLM-Inference-Server/blob/main/gpu-engine/bench/TUNING.md)).

**The experiment.** Four strategies run at an equal evaluation budget, and
all of them start from the shipped default:

- **exhaustive:** every config in the space. This is the ground truth.
- **random:** uniform sampling without replacement.
- **evo:** (mu + lambda) evolution with tournament selection and
  one-dimension mutation.
- **agent:** an LLM proposes the next candidates through a
  `propose_candidates` tool and gives a rationale for each. It has two
  read-only tools, the kernel source and the raw ptxas log of any
  evaluated candidate, plus the results of everything evaluated so far.
  Proposals are validated against the search space before anything is
  built. Duplicates and out-of-space configs are rejected without spending
  budget, and the report counts them. The agent has no shell and cannot
  write files.

| Kernel | Search space | Configs |
|---|---|---|
| `bias_gelu` | threads {32..1024} × blocks per row {1,2,4,8,12} × half2 vectorization {off,on} × `--use_fast_math` | 120 |
| `add_layernorm`, `argmax` | threads {32..1024} × `--use_fast_math` | 12 each |

At batch 8, the shipped `bias_gelu` launch is one block per row: 8 blocks
on a 28-SM GPU. Splitting rows across blocks is the knob that targets the
8–17% achieved occupancy measured in M7.

`-maxrregcount` and `__launch_bounds__` are supported by the harness but
left out of the spaces. ptxas showed they cannot bind for these kernels:
every config uses at most 22 registers, and on sm_86 ptxas raises any
`-maxrregcount` below 24 up to 24.

```bash
perflens tune spaces
perflens tune run --kernel bias_gelu --batch 8 --strategy exhaustive
perflens tune run --kernel bias_gelu --batch 8 --strategy agent --budget 20 --seed 1
perflens tune verify --kernel bias_gelu --batch 8     # Nsight Compute: default vs. best
perflens tune report                                  # results/tune/{summary.csv,REPORT.md}
scripts/run_tune_experiment.sh                        # the whole matrix, on the GPU box
```

`--runner fake` swaps in a synthetic landscape for dry runs without a GPU.
Any report that includes fake runs is stamped as synthetic.

**How runs are scored.** Each strategy decides using its own measurements,
but the report scores its picks on the exhaustive run's measurement of the
same config, so timing noise can't flip the comparison. For each strategy
and kernel/batch, across seeds, the report gives:

- evaluations needed to reach within 5% of the exhaustive best;
- final regret against the exhaustive best;
- invalid agent proposals;
- total nvcc time spent.

`REPORT.md` ends with a claims ledger that ties every headline number to
the `summary.csv` row it comes from.

**Results:** pending the first run on GPU hardware. `results/tune/` is
committed once that run is done.

## Distributed training (`perflens train`)

Kernel speed is only part of the story at training scale: a run can be
starved by its input pipeline, held back by one slow rank, or spend its time
in all-reduce instead of compute. And a change that makes training faster is
only a win if model quality holds. `perflens train` measures both sides on
the same runs.

`perflens/train/run.py` is a torchrun entry point that trains a small GPT
(written from scratch, ~51M parameters in `configs/train/base.yaml`) on
GPT-2-tokenized TinyStories. Knobs: DDP or FSDP2, bf16 or fp32, DDP bucket
size, gradient accumulation with or without `no_sync`, activation
checkpointing, loader workers and pinned memory. Each run records:

- **throughput** from synchronized wall time over whole log intervals
  (warmup, profiled and eval steps excluded): tokens/s, tokens/s per GPU,
  and MFU when you pass your GPU's peak TFLOPS;
- **a per-step breakdown**: forward, backward and optimizer on the GPU
  timeline (CUDA events), and host time blocked on the data loader;
- **communication** from a short torch.profiler window: total collective
  time per step, and *exposed* communication, the part not overlapped with
  any compute kernel. Overlapping collectives are unioned, not summed;
- **quality**: validation loss at fixed steps, with tokens seen and training
  wall time, on a fixed validation set shared by every run;
- **environment**: GPUs, driver, CUDA, NCCL and `nvidia-smi topo -m`.

**Diagnosis.** Every rank waits inside a collective until the slowest rank
arrives, so a straggler is the rank that spends the *least* time in
communication while the others spend the most. `attribution.diagnose` flags
a straggler only when that gap is at least 20% of a step and the slow rank
waits at most 35% as long as the others, so normal jitter isn't reported.
It also flags data stalls (at least 15% of a step waiting on the loader) and
exposed communication (at least 25% of a step). The experiment injects both
faults on purpose (a rank that sleeps every step, a slow loader) and the
report records whether the diagnosis named the right cause.

**Judging a change.** The report compares every variant in a group with
that group's `baseline` runs, using the kernel detector's rule: a change
counts only if it clears a relative threshold (5% for throughput, 1% for
validation loss) **and** 3x the MAD of the baseline seeds. Quality is only
compared at the same hardware, global batch and step count, and a verdict
from a single baseline run says it has no noise estimate.

```bash
pip install -e '.[train,train-data]'
perflens train prepare-data --out data/tinystories      # GPT-2 BPE, uint16 bins
NGPU=4 PEAK_TFLOPS=<your GPU's dense bf16 TFLOPS> scripts/run_train_matrix.sh
perflens train report --runs results/train             # results/train/REPORT.md + loss plots
perflens train diagnose results/train/fault-straggler  # one run's breakdown
```

One experiment: three baseline seeds at N GPUs, the same config on 1 (and
2) GPUs for scaling efficiency, then one change at a time (fp32, 5 MB and
100 MB buckets, 4-step accumulation with and without `no_sync` at the same
global batch, FSDP, activation checkpointing), then the two injected faults.

**What the CPU tests verify** (gloo, two processes, run in CI): DDP replicas
stay bit-identical; with 2-step accumulation, `no_sync` halves the number of
gradient all-reduces per step and still produces the same weights as
syncing every micro-step; FSDP trains; an injected straggler is named by
rank; and a slow loader is flagged as a data stall. CPU timings say nothing
about GPU performance and are never reported as results.

### Results: 2x RTX 3090 (PCIe, no NVLink)

Full report: [`results/train/REPORT.md`](results/train/REPORT.md), with the
`summary.json` behind every number. Setup: a 51.0M-parameter GPT,
GPT-2-tokenized TinyStories, 1,000 steps of 16,384 tokens, DDP unless noted,
three baseline seeds (val loss 2.3282–2.3346).

| change (vs. bf16 DDP baseline, 108,420 tok/s) | throughput | val loss |
|---|---|---|
| fp32 instead of bf16 | -40.0% (bf16 is 1.67x faster) | within noise |
| 4-step accumulation, `no_sync` | -10.9% (smaller micro-batches) | within noise |
| 4-step accumulation, sync every micro-step | -60.6% (`no_sync` is 2.26x faster) | within noise |
| 100 MB DDP buckets | -5.6% | within noise |
| 5 MB DDP buckets | within noise | within noise |
| FSDP2 | within noise (-4.9%) | within noise |
| activation checkpointing | -5.2% (peak memory 7,572 -> 6,487 MiB) | within noise |

What the attribution found:

- **The interconnect is the bottleneck.** About 35% of every baseline step
  (52 of 150 ms) is all-reduce time not overlapped with compute, so two GPUs
  reach 56% scaling efficiency over one. 100 MB buckets make it worse
  (78 ms exposed): fewer, later buckets leave less backward pass to hide
  behind.
- **Injected straggler, caught.** With rank 1 pausing 200 ms per step, rank
  0 spent 279 ms/step waiting inside the all-reduce against rank 1's 75 ms;
  the diagnosis named rank 1.
- **Injected slow loader, caught.** 30 ms per batch with no workers: ranks
  waited 20% of each step for data, flagged as an input stall.
- **A pause the GPU absorbs is not a straggler.** The first attempt paused
  rank 1 for 50 ms on the host without draining its GPU queue. Step time
  moved only 150 -> 154 ms because queued GPU work covered the pause, and
  the diagnosis correctly found no straggler. The fault now drains the queue
  first, and the rerun above uses 200 ms.

Not measured: MFU (no peak TFLOPS was passed), more than two GPUs, NVLink,
or models larger than 51M parameters.

## Self-hosted runner setup

`nightly.yml` and `pr-gate.yml` both require `runs-on: [self-hosted, gpu]`.

1. **The repo must be private, or PR-triggered self-hosted jobs must be
   restricted to same-repo branches.** `pr-gate.yml` checks
   `github.event.pull_request.head.repo.full_name == github.repository`
   before running anything, and is additionally label-gated (`perf`) so a
   maintainer has to opt a PR in -- this repo is currently public, so both
   layers matter, not just one.
2. **Run the runner as a dedicated non-admin user.** Don't reuse an existing
   login; create one scoped to this job (`sudo adduser --disabled-password
   perflens-runner`).
3. **Register the runner with the `gpu` label:**
   ```bash
   ./config.sh --url https://github.com/kanish10/PerfLens \
               --token <runner-registration-token> \
               --labels gpu --name rtx3060-runner
   ./svc.sh install perflens-runner
   ./svc.sh start
   ```
4. **Secrets:** `ANTHROPIC_API_KEY` and/or `GROQ_API_KEY` as repo secrets
   (Settings -> Secrets and variables -> Actions). `GITHUB_TOKEN` is provided
   automatically by Actions for the `gh` calls in `report.py`.
5. Install Nsight Compute and confirm profiling counters are accessible to
   `perflens-runner` (not just root) -- `perflens run` fails loudly with the
   exact fix (`NVreg_RestrictProfilingToAdminUsers=0` or a profiling group)
   if `ncu` exits nonzero for permission reasons. This needs a real VM or
   bare-metal box: container-based cloud GPU instances (including Vast.ai's
   default container type) don't grant the kernel-level access `ncu` needs --
   a VM instance type does.
6. Clone `gpu-engine` and `cuda-ray-tracer` as siblings of this repo's
   checkout on the runner box, matching the `cwd` paths in `suite.yaml`.

## Limitations

- **Cross-repo PR triggering isn't wired up.** `pr-gate.yml` triggers on PRs
  to *this* repo, but a real kernel regression lives in a commit to a
  *sibling* repo (`gpu-engine` or `cuda-ray-tracer`). `nightly.yml` sidesteps
  this by pulling each sibling's latest default-branch commit on its own
  schedule, but `pr-gate.yml` as written assumes the sibling checkouts are
  already sitting at the commit under test. The working assumption until this
  is built: either the sibling repo's own CI cross-triggers this workflow
  (`repository_dispatch`/`workflow_dispatch` with the target SHA), or a
  maintainer updates the sibling checkout by hand before applying the `perf`
  label. Triage itself is correct regardless of how the sibling repo got to
  that commit -- it's specifically the cross-repo trigger plumbing that's
  unbuilt.
- **Unattended nightly operation isn't proven over multiple nights yet.** The
  pipeline itself has run end to end on real hardware (the case study above);
  what's unverified is a self-hosted runner staying online through repeated
  unattended cron firings, which is an operational question rather than one
  about the pipeline's correctness.
- **Tuning spaces are small, and results come from one GPU.** The `bias_gelu`
  space has 120 configs and the others have 12, all at GPT-2 124M shapes on
  one RTX 3060. Exhaustive search is affordable at this size, which is
  exactly what makes it usable as ground truth. The flip side is that a
  search strategy's advantage here may not carry over to larger spaces or
  other GPUs.
- **The agent only picks configurations.** It can't edit kernel source;
  source-level variants (like the half2 path) have to exist as macros
  first.
- **PerfLens Train has run on one 2-GPU PCIe box.** Scaling beyond two
  GPUs, NVLink, multi-node and larger models are untested, and MFU wasn't
  measured. The diagnosis thresholds (15%, 20%/35%, 25%) are starting
  points; on that box every run without faults was flagged for exposed
  communication, which is accurate there but would need checking on faster
  interconnects.
- **Wall-clock ingestion isn't built.** `bench_decode`'s own CSV output
  (app-level throughput, distinct from `ncu`'s kernel-level durations) isn't
  ingested as a second PerfLens channel yet.

## Dashboard

`perflens/dashboard/api.py` is a small read-only FastAPI service over the
same SQLite file `perflens run` writes to -- no separate data pipeline.
`dashboard-ui/` is a React + TypeScript frontend for it. See
[`dashboard-ui/README.md`](dashboard-ui/README.md) for how to run both
together locally.

## License

MIT, see [`LICENSE`](LICENSE).
