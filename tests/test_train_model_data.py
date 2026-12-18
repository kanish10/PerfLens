from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from perflens.train.config import ModelConfig  # noqa: E402
from perflens.train.data import (  # noqa: E402
    DelayedCollate,
    RankStridedSampler,
    TokenWindows,
    encode_bytes,
    encode_gpt2,
    prepare_dataset,
    read_bin,
    synthetic_tokens,
    write_bin,
)
from perflens.train.model import GPT, flops_per_token, num_params  # noqa: E402

TINY = ModelConfig(n_layer=2, n_head=2, d_model=32, block_size=16, vocab_size=64)


def test_forward_shapes_and_initial_loss_near_uniform():
    torch.manual_seed(0)
    model = GPT(TINY)
    idx = torch.randint(0, 64, (3, 16))
    targets = torch.randint(0, 64, (3, 16))  # independent of idx: tied embeddings favor copying
    logits, loss = model(idx, targets)
    assert logits.shape == (3, 16, 64)
    assert loss is not None and abs(loss.item() - math.log(64)) < 0.3
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_param_count_counts_tied_weights_once():
    model = GPT(TINY)
    assert model.lm_head.weight is model.wte.weight
    d, v, t, n_layer = 32, 64, 16, 2
    per_block = (3 * d * d + 3 * d) + (d * d + d) + (4 * d * d + 4 * d) + (4 * d * d + d) + 4 * d
    expected = v * d + n_layer * per_block + 2 * d  # wte (= lm_head) + blocks + ln_f
    assert num_params(model) == expected
    assert num_params(model, exclude_position_embedding=False) == expected + t * d
    assert flops_per_token(TINY, expected) == 6 * expected + 12 * n_layer * d * t


def test_activation_checkpointing_gives_identical_loss_and_grads():
    torch.manual_seed(0)
    a = GPT(TINY)
    b = GPT(TINY, act_ckpt=True)
    b.load_state_dict(a.state_dict())
    idx = torch.randint(0, 64, (2, 16))
    _, la = a(idx, idx)
    _, lb = b(idx, idx)
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6)


def test_model_learns_the_synthetic_stream():
    torch.manual_seed(0)
    toks = synthetic_tokens(20_000, 64, seed=0)
    ds = TokenWindows(16, seed=0, length=4000, tokens=toks)
    model = GPT(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for i in range(60):
        batch = [ds[i * 8 + j] for j in range(8)]
        x = torch.stack([b[0] for b in batch])
        y = torch.stack([b[1] for b in batch])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-5:]) / 5 < 0.6 * sum(losses[:5]) / 5


def test_windows_are_shifted_by_one_and_deterministic(tmp_path: Path):
    toks = np.arange(1000, dtype=np.uint16)
    write_bin(tmp_path / "t.bin", toks)
    assert np.array_equal(read_bin(tmp_path / "t.bin"), toks)
    a = TokenWindows(8, seed=3, length=10, path=tmp_path / "t.bin")
    b = TokenWindows(8, seed=3, length=10, tokens=toks)
    x, y = a[4]
    assert torch.equal(y[:-1], x[1:]) and int(y[-1]) == int(x[-1]) + 1
    assert torch.equal(a[4][0], b[4][0])
    assert not torch.equal(a[4][0], TokenWindows(8, seed=4, length=10, tokens=toks)[4][0])
    with pytest.raises(ValueError):
        TokenWindows(2000, seed=0, length=1, tokens=toks)


def test_ranks_read_disjoint_indices():
    seen = [set(RankStridedSampler(50, r, 4)) for r in range(4)]
    assert all(len(s) == 50 for s in seen)
    assert len(set().union(*seen)) == 200


def test_delayed_collate_sleeps_once_per_batch():
    batch = [(torch.zeros(4), torch.zeros(4))] * 3
    t = time.perf_counter()
    out = DelayedCollate(30)(batch)
    assert time.perf_counter() - t >= 0.03
    assert out[0].shape == (3, 4)


def test_prepare_dataset_with_byte_tokenizer(tmp_path: Path):
    counts = prepare_dataset(["ab", "c"], ["z"], tmp_path, tokenizer="bytes")
    assert counts == {"train_tokens": 5, "val_tokens": 2}
    assert list(read_bin(tmp_path / "train.bin")) == [97, 98, 0, 99, 0]
    assert list(encode_bytes(["é"])) == [0xC3, 0xA9, 0]
    with pytest.raises(ValueError):
        write_bin(tmp_path / "x.bin", np.array([70_000]))


class _FakeBPE:
    eot_token = 50256

    def encode_ordinary_batch(self, texts, num_threads=1):
        return [[len(w) for w in t.split()] for t in texts]


def test_gpt2_encoding_chunks_and_separates_documents():
    docs = ["a bb ccc", "dddd", "", "ee f"]
    out = encode_gpt2(docs, chunk_docs=3, enc=_FakeBPE())
    assert out.dtype == np.uint16
    assert list(out) == [1, 2, 3, 50256, 4, 50256, 50256, 2, 1, 50256]
    assert encode_gpt2([], enc=_FakeBPE()).size == 0
