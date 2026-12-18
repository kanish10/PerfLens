#!/usr/bin/env bash
# PerfLens Train: the full experiment matrix on one multi-GPU machine.
#
#   pip install -e '.[train,train-data]'
#   perflens train prepare-data --out data/tinystories        # once
#   NGPU=4 PEAK_TFLOPS=<per-GPU dense bf16 TFLOPS> scripts/run_train_matrix.sh
#
# Then read results/train/REPORT.md. Each run takes a few minutes on modern GPUs.
set -euo pipefail

NGPU=${NGPU:-4}
CFG=${CFG:-configs/train/base.yaml}
OUT=${OUT:-results/train}
PEAK=${PEAK_TFLOPS:-}

extra=(--set "out_dir=$OUT")
if [[ -n "$PEAK" ]]; then extra+=(--set "peak_tflops=$PEAK"); fi

# Refuse to start unless PyTorch sees NGPU CUDA devices: a CPU fallback would waste the rental
# and produce numbers that must never be reported.
python3 -c "import torch, sys; n = torch.cuda.device_count(); \
sys.exit(0 if torch.cuda.is_available() and n >= $NGPU else f'need $NGPU CUDA GPUs, torch sees {n}')"
mkdir -p "$OUT"
{ nvidia-smi; nvidia-smi topo -m; df -h /dev/shm; } > "$OUT/host.txt" 2>&1 || true

failed=()
run() {
  local n=$1
  shift
  echo "=== torchrun x$n $*"
  if ! torchrun --standalone --nproc_per_node="$n" -m perflens.train.run --config "$CFG" "${extra[@]}" "$@"; then
    failed+=("$*")
    echo "!!! FAILED: $*"
    return 1
  fi
}

G="w$NGPU"

# 1. Baseline at NGPU, three seeds: run-to-run noise for every comparison below.
# The first run is the smoke test: if it fails, stop before spending more GPU time.
run "$NGPU" --set run_name="$G-baseline-s1" --set group="$G" --set variant=baseline --set seed=1 || exit 1
for s in 2 3; do
  run "$NGPU" --set run_name="$G-baseline-s$s" --set group="$G" --set variant=baseline --set seed="$s" || true
done

# 2. Scaling: same per-GPU batch on fewer GPUs (compared with the baseline automatically).
run 1 --set run_name=scale-1gpu --set group=scaling --set variant=1gpu || true
if (( NGPU > 2 )); then
  run 2 --set run_name=scale-2gpu --set group=scaling --set variant=2gpu || true
fi

# 3. One infrastructure change at a time, same global batch, seed 1.
run "$NGPU" --set run_name="$G-fp32" --set group="$G" --set variant=fp32 --set precision=fp32 || true
run "$NGPU" --set run_name="$G-bucket5" --set group="$G" --set variant=bucket5mb --set bucket_cap_mb=5 || true
run "$NGPU" --set run_name="$G-bucket100" --set group="$G" --set variant=bucket100mb --set bucket_cap_mb=100 || true
run "$NGPU" --set run_name="$G-accum4-nosync" --set group="$G" --set variant=accum4-nosync \
  --set grad_accum=4 --set micro_batch=4 --set no_sync=true || true
run "$NGPU" --set run_name="$G-accum4-sync" --set group="$G" --set variant=accum4-sync-every-micro \
  --set grad_accum=4 --set micro_batch=4 --set no_sync=false || true
run "$NGPU" --set run_name="$G-fsdp" --set group="$G" --set variant=fsdp --set strategy=fsdp || true
run "$NGPU" --set run_name="$G-actckpt" --set group="$G" --set variant=act-ckpt --set act_ckpt=true || true

# 4. Injected faults: the diagnosis must name the right cause.
run "$NGPU" --set run_name=fault-straggler --set group=faults --set variant=straggler \
  --set fault.straggler_rank=1 --set fault.straggler_ms=200 || true
run "$NGPU" --set run_name=fault-slow-loader --set group=faults --set variant=slow-loader \
  --set fault.loader_delay_ms=30 --set num_workers=0 || true

perflens train report --runs "$OUT"
if ((${#failed[@]})); then
  printf 'FAILED RUNS:\n'; printf '  %s\n' "${failed[@]}"
  exit 1
fi
