"""Token data for the training experiments.

Training data is a flat array of uint16 token ids on disk (``train.bin`` /
``val.bin``), read through a memmap. Each sample is a random window of
``block_size + 1`` tokens; the window position is a pure function of
(seed, sample index), so runs are reproducible and every rank reads a
disjoint stream of indices.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.dataloader import default_collate

TOKEN_DTYPE = np.uint16


def write_bin(path: str | Path, tokens: np.ndarray) -> None:
    arr = np.asarray(tokens)
    if arr.size and int(arr.max()) > np.iinfo(TOKEN_DTYPE).max:
        raise ValueError("token id does not fit in uint16")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr.astype(TOKEN_DTYPE).tofile(path)


def read_bin(path: str | Path) -> np.ndarray:
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def synthetic_tokens(n: int, vocab_size: int, seed: int = 0, p_follow: float = 0.9) -> np.ndarray:
    """A learnable token stream for CPU tests and smoke runs: each token is a
    fixed function of the previous one with probability `p_follow`, otherwise
    uniform noise. A working training loop drives loss well below ln(vocab)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n, dtype=np.int64)
    out[0] = rng.integers(vocab_size)
    noise = rng.integers(vocab_size, size=n)
    follow = rng.random(n) < p_follow
    for i in range(1, n):
        out[i] = (out[i - 1] * 7 + 3) % vocab_size if follow[i] else noise[i]
    return out.astype(TOKEN_DTYPE)


class TokenWindows(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Random (x, y) windows over a token array; y is x shifted by one token."""

    def __init__(
        self,
        block_size: int,
        seed: int,
        length: int,
        path: str | Path | None = None,
        tokens: np.ndarray | None = None,
    ) -> None:
        if (path is None) == (tokens is None):
            raise ValueError("pass exactly one of path= or tokens=")
        self.block_size = block_size
        self.seed = seed
        self.length = length
        self.path = str(path) if path is not None else None
        self._tokens = tokens  # opened lazily per worker when reading from a path
        n = len(read_bin(self.path)) if self.path is not None else len(tokens)  # type: ignore[arg-type]
        if n <= block_size + 1:
            raise ValueError(f"need more than block_size + 1 = {block_size + 1} tokens, got {n}")
        self.n_tokens = n

    def __len__(self) -> int:
        return self.length

    def _arr(self) -> np.ndarray:
        if self._tokens is None:
            assert self.path is not None
            self._tokens = read_bin(self.path)
        return self._tokens

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng((self.seed, i))
        start = int(rng.integers(0, self.n_tokens - self.block_size - 1))
        chunk = np.asarray(self._arr()[start : start + self.block_size + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


class RankStridedSampler(Sampler[int]):
    """Rank r reads indices r, r + world, r + 2*world, ... so ranks never share a sample."""

    def __init__(self, n_per_rank: int, rank: int, world_size: int, offset: int = 0) -> None:
        self.n_per_rank = n_per_rank
        self.rank = rank
        self.world_size = world_size
        self.offset = offset

    def __iter__(self) -> Iterator[int]:
        base = self.offset * self.world_size
        return iter(base + self.rank + self.world_size * k for k in range(self.n_per_rank))

    def __len__(self) -> int:
        return self.n_per_rank


class DelayedCollate:
    """default_collate plus an optional fixed delay per batch, used to simulate a
    slow input pipeline. Runs inside the loader workers, so more workers can
    hide the delay -- exactly as with a real slow decoder."""

    def __init__(self, delay_ms: float = 0.0) -> None:
        self.delay_ms = delay_ms

    def __call__(self, batch: list[Any]) -> Any:
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000.0)
        return default_collate(batch)


def make_loader(
    dataset: TokenWindows,
    sampler: Sampler[int],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int,
    delay_ms: float = 0.0,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    kwargs: dict[str, Any] = {}
    if num_workers > 0:
        kwargs.update(prefetch_factor=prefetch_factor, persistent_workers=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        collate_fn=DelayedCollate(delay_ms),
        drop_last=True,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# dataset preparation (run once on the GPU box: `perflens train prepare-data`)
# ---------------------------------------------------------------------------

BYTE_VOCAB = 256


def encode_bytes(texts: Iterable[str], eot: int = 0) -> np.ndarray:
    """UTF-8 byte tokens (vocab 256), documents separated by `eot`. A
    dependency-free fallback when tiktoken is unavailable."""
    parts: list[np.ndarray] = []
    for t in texts:
        parts.append(np.frombuffer(t.encode("utf-8"), dtype=np.uint8).astype(TOKEN_DTYPE))
        parts.append(np.array([eot], dtype=TOKEN_DTYPE))
    return np.concatenate(parts) if parts else np.empty(0, dtype=TOKEN_DTYPE)


def encode_gpt2(
    texts: Iterable[str], chunk_docs: int = 20_000, num_threads: int = 8, enc: Any = None
) -> np.ndarray:
    """GPT-2 BPE tokens via tiktoken, documents separated by <|endoftext|>.

    Encodes in chunks with tiktoken's thread pool and stores each chunk as one
    uint16 array right away, so a corpus of a few hundred million tokens never
    exists as a Python list of ints. `enc` is injectable for tests."""
    if enc is None:
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - exercised only on data-prep hosts
            raise RuntimeError("GPT-2 tokenization needs: pip install -e '.[train-data]'") from exc
        enc = tiktoken.get_encoding("gpt2")
    parts: list[np.ndarray] = []
    batch: list[str] = []

    def flush() -> None:
        encoded = enc.encode_ordinary_batch(batch, num_threads=num_threads)
        arr = np.empty(sum(len(ids) + 1 for ids in encoded), dtype=TOKEN_DTYPE)
        pos = 0
        for ids in encoded:
            arr[pos : pos + len(ids)] = ids
            arr[pos + len(ids)] = enc.eot_token
            pos += len(ids) + 1
        parts.append(arr)
        batch.clear()

    for t in texts:
        batch.append(t)
        if len(batch) >= chunk_docs:
            flush()
    if batch:
        flush()
    return np.concatenate(parts) if parts else np.empty(0, dtype=TOKEN_DTYPE)


def prepare_dataset(
    train_texts: Iterable[str], val_texts: Iterable[str], out_dir: str | Path, tokenizer: str
) -> dict[str, int]:
    encode = encode_gpt2 if tokenizer == "gpt2" else encode_bytes
    out = Path(out_dir)
    train = encode(train_texts)
    val = encode(val_texts)
    write_bin(out / "train.bin", train)
    write_bin(out / "val.bin", val)
    return {"train_tokens": int(train.size), "val_tokens": int(val.size)}
