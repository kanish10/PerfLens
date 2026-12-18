# PerfLens Train report

Generated 2026-12-18T01:56:33+00:00 from `results/train` (13 runs). Every number below is read from that run's `summary.json`; nothing is estimated.

## Hardware and software

- **2x NVIDIA GeForce RTX 3090 (torch 2.16.0+cu132)** -- CUDA 13.2, NCCL 2.32.3, driver 615.71.09
615.71.09, backend nccl

  ```
  [4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
  GPU0	 X 	NODE	32-63,96-127	1		N/A
  GPU1	NODE	 X 	32-63,96-127	1		N/A
  
  Legend:
  
    X    = Self
    SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
    NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
    PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
    PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
    PIX  = Connection traversing at most a single PCIe bridge
    NV#  = Connection traversing a bonded set of # NVLinks
  ```
- **1x NVIDIA GeForce RTX 3090 (torch 2.16.0+cu132)** -- CUDA 13.2, NCCL 2.32.3, driver 615.71.09
615.71.09, backend nccl

  ```
  [4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
  GPU0	 X 	NODE	32-63,96-127	1		N/A
  GPU1	NODE	 X 	32-63,96-127	1		N/A
  
  Legend:
  
    X    = Self
    SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
    NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
    PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
    PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
    PIX  = Connection traversing at most a single PCIe bridge
    NV#  = Connection traversing a bonded set of # NVLinks
  ```

## Runs

Per-step times are medians over measured intervals (warmup, profiled and eval steps excluded). Forward/backward/optimizer are GPU-timeline times; data is host time blocked on the loader; comm and exposed comm come from the profiler window (exposed = not overlapped with compute).

| run | group/variant | GPUs | strategy | precision | accum | tok/s | tok/s/GPU | MFU | step ms | data | fwd | bwd | opt | comm | exposed | peak MiB | val loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fault-slow-loader | faults/slow-loader | 2 | ddp | bf16 | 1 | 107,111 | 53,555 | – | 153.0 | 30.8 | 27.2 | 118.5 | 5.7 | 83.1 | 52.9 | 7,572 | 2.3348 |
| fault-straggler | faults/straggler | 2 | ddp | bf16 | 1 | 106,654 | 53,327 | – | 153.6 | 0.3 | 27.2 | 120.7 | 5.7 | 88.6 | 59.6 | 7,572 | 2.3369 |
| scale-1gpu | scaling/1gpu | 1 | ddp | bf16 | 1 | 96,128 | 96,128 | – | 85.2 | 0.3 | 29.0 | 50.5 | 5.7 | 0.0 | 0.0 | 7,572 | 2.6232 |
| w2-accum4-nosync | w2/accum4-nosync | 2 | ddp | bf16 | 4 | 96,586 | 48,293 | – | 169.6 | 1.3 | 32.7 | 131.2 | 5.7 | 90.6 | 72.3 | 2,758 | 2.3330 |
| w2-accum4-sync | w2/accum4-sync-every-micro | 2 | ddp | bf16 | 4 | 42,759 | 21,379 | – | 383.2 | 1.2 | 31.3 | 346.1 | 5.7 | 315.1 | 224.3 | 2,561 | 2.3337 |
| w2-actckpt | w2/act-ckpt | 2 | ddp | bf16 | 1 | 102,742 | 51,371 | – | 159.5 | 0.2 | 27.2 | 126.5 | 5.7 | 85.3 | 53.9 | 6,487 | 2.3369 |
| w2-baseline-s1 | w2/baseline | 2 | ddp | bf16 | 1 | 109,092 | 54,546 | – | 150.2 | 0.3 | 27.0 | 117.5 | 5.7 | 80.0 | 52.0 | 7,572 | 2.3338 |
| w2-baseline-s2 | w2/baseline | 2 | ddp | bf16 | 1 | 108,420 | 54,210 | – | 151.1 | 0.3 | 27.2 | 118.2 | 5.7 | 84.0 | 54.9 | 7,572 | 2.3346 |
| w2-baseline-s3 | w2/baseline | 2 | ddp | bf16 | 1 | 108,233 | 54,116 | – | 151.4 | 0.3 | 27.2 | 118.5 | 5.7 | 83.9 | 54.1 | 7,572 | 2.3282 |
| w2-bucket100 | w2/bucket100mb | 2 | ddp | bf16 | 1 | 102,380 | 51,190 | – | 160.0 | 0.3 | 27.2 | 127.2 | 5.7 | 78.2 | 78.2 | 7,572 | 2.3282 |
| w2-bucket5 | w2/bucket5mb | 2 | ddp | bf16 | 1 | 110,008 | 55,004 | – | 148.9 | 0.3 | 27.3 | 115.9 | 5.7 | 85.3 | 49.9 | 7,575 | 2.3343 |
| w2-fp32 | w2/fp32 | 2 | ddp | fp32 | 1 | 65,093 | 32,546 | – | 251.7 | 0.3 | 59.9 | 186.1 | 5.7 | 84.6 | 49.9 | 9,161 | 2.3318 |
| w2-fsdp | w2/fsdp | 2 | fsdp | bf16 | 1 | 103,161 | 51,580 | – | 158.8 | 0.3 | 51.4 | 104.4 | 2.9 | 107.8 | 52.5 | 6,898 | 2.3394 |

## Scaling

Config `74e158252c0e` (ddp, bf16), efficiency vs 1 GPU:

| GPUs | runs | tok/s (median) | scaling efficiency |
|---|---|---|---|
| 1 | 1 | 96,128 | 100% |
| 2 | 3 | 108,420 | 56% |

## Infrastructure changes vs. baseline

Rule (same as the kernel detector): a change counts only if it clears both a relative threshold (throughput 5%, val loss 1%) and 3x the MAD of the baseline seeds. Quality is compared only at the same hardware, global batch and step count.

**Group `w2`** -- baseline: 3 run(s), 108,420 tok/s, val loss 2.3338

| variant | runs | tok/s | Δ tok/s | throughput | val loss | Δ loss | quality | peak MiB |
|---|---|---|---|---|---|---|---|---|
| accum4-nosync | 1 | 96,586 | -10.9% | worse | 2.3330 | -0.03% | within noise | 2,758 |
| accum4-sync-every-micro | 1 | 42,759 | -60.6% | worse | 2.3337 | -0.00% | within noise | 2,561 |
| act-ckpt | 1 | 102,742 | -5.2% | worse | 2.3369 | +0.13% | within noise | 6,487 |
| bucket100mb | 1 | 102,380 | -5.6% | worse | 2.3282 | -0.24% | within noise | 7,572 |
| bucket5mb | 1 | 110,008 | +1.5% | within noise | 2.3343 | +0.02% | within noise | 7,575 |
| fp32 | 1 | 65,093 | -40.0% | worse | 2.3318 | -0.09% | within noise | 9,161 |
| fsdp | 1 | 103,161 | -4.9% | within noise | 2.3394 | +0.24% | within noise | 6,898 |

## Diagnosis

Injected faults, and whether the attribution named the right cause:

| run | injected fault | caught | diagnosis |
|---|---|---|---|
| fault-slow-loader | loader +30 ms/batch, 0 workers | data stall: yes | input pipeline: ranks wait 20% of each step for batches (more loader workers, pinned memory or faster storage would help); communication: 52.9 ms/step (35%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect) |
| fault-straggler | rank 1 sleeps 50 ms/step | straggler: NO | communication: 59.6 ms/step (39%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect) |

Bottlenecks flagged in runs without injected faults:

- **w2-accum4-nosync**: communication: 72.3 ms/step (43%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-accum4-sync**: communication: 224.3 ms/step (59%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-actckpt**: communication: 53.9 ms/step (34%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-baseline-s1**: communication: 52.0 ms/step (35%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-baseline-s2**: communication: 54.9 ms/step (36%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-baseline-s3**: communication: 54.1 ms/step (36%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-bucket100**: communication: 78.2 ms/step (49%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-bucket5**: communication: 49.9 ms/step (33%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)
- **w2-fsdp**: communication: 52.5 ms/step (33%) of collective time is not overlapped with compute (overlap more, sync less often, or use a faster interconnect)

## Plots

![validation loss, group scaling](val_loss_scaling.png)

![validation loss, group w2](val_loss_w2.png)

## Sources

- `fault-slow-loader`: `results/train/fault-slow-loader/summary.json`
- `fault-straggler`: `results/train/fault-straggler/summary.json`
- `scale-1gpu`: `results/train/scale-1gpu/summary.json`
- `w2-accum4-nosync`: `results/train/w2-accum4-nosync/summary.json`
- `w2-accum4-sync`: `results/train/w2-accum4-sync/summary.json`
- `w2-actckpt`: `results/train/w2-actckpt/summary.json`
- `w2-baseline-s1`: `results/train/w2-baseline-s1/summary.json`
- `w2-baseline-s2`: `results/train/w2-baseline-s2/summary.json`
- `w2-baseline-s3`: `results/train/w2-baseline-s3/summary.json`
- `w2-bucket100`: `results/train/w2-bucket100/summary.json`
- `w2-bucket5`: `results/train/w2-bucket5/summary.json`
- `w2-fp32`: `results/train/w2-fp32/summary.json`
- `w2-fsdp`: `results/train/w2-fsdp/summary.json`
