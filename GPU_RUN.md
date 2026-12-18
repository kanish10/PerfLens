# GPU_RUN.md: run the PerfLens Train experiment on a rented multi-GPU box

**For Claude Code**, running either on the GPU box itself or on a laptop that can
`ssh` into it. To start, say: *"Follow GPU_RUN.md."*

## Rules

- Never edit code, configs, thresholds or any number in `results/`. If something
  fails, stop and show me the error and the last 50 lines of the log; don't improvise
  a fix.
- Never report CPU numbers. If PyTorch can't see the GPUs, stop.
- Don't print or commit secrets. Push only the `train-results-*` branch, never `main`.
- When finished, remind me to **destroy the instance** so it stops billing.

## Step 0: where you are

If you are on a laptop, ask me for the SSH command for the box (for example
`ssh -p PORT root@HOST`) and run every step below on the box through it. Use a
`tmux` session there so a dropped connection doesn't kill the run.

## Step 1: check the box

```bash
nvidia-smi
nvidia-smi topo -m
df -h /dev/shm        # NCCL needs more than the 64 MB Docker default
nproc; free -g
```

Show me the output. Stop if there are fewer than 2 GPUs or /dev/shm is under 1 GB.

## Step 2: install

```bash
git clone https://github.com/kanish10/PerfLens ~/PerfLens   # add -b train if PR #2 isn't merged
cd ~/PerfLens
python3 -m venv .venv && . .venv/bin/activate
pip install -U pip
pip install -e '.[train,train-data]'
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
```

If the device count is 0, the driver is older than this torch build expects.
Reinstall torch from the CUDA 12.6 wheels, then check again:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

## Step 3: data (about 10 minutes)

```bash
perflens train prepare-data --out data/tinystories --max-docs 500000
```

## Step 4: the experiment (inside tmux)

```bash
mkdir -p results/train && NGPU=$(nvidia-smi -L | wc -l) scripts/run_train_matrix.sh 2>&1 | tee results/train/run.log
```

The first run is a smoke test; the script stops if it fails. Later failures are
listed at the end and the report is still written. Give me a short progress note
after each run (its name and tok/s).

## Step 5: save the results

```bash
B=train-results-$(date -u +%Y%m%d-%H%M)
git checkout -b "$B"
git add -f results/train
git -c user.name=kanish10 -c user.email=kkhanna7@student.ubc.ca commit -m "PerfLens Train results: $(nvidia-smi -L | wc -l)x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
git push -u origin "$B"
```

If the push asks for credentials, stop and ask me: I'll either sign in to GitHub on
the box or copy `results/train` off it with `scp`.

## Step 6: report back

Show me `results/train/REPORT.md` in full, and the branch name. Don't summarize the
numbers in your own words; I'll check them against the `summary.json` files.
