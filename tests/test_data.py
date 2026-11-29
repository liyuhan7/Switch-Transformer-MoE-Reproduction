from __future__ import annotations

from pathlib import Path

import numpy as np

from data.dataset import (
    iter_val_batches_np,
    load_tiny_shakespeare,
    sample_train_batch_np,
)
from data.tokenizer import CharTokenizer


def test_char_tokenizer_roundtrip_and_persistence(tmp_path: Path) -> None:
    sample = "First Citizen:\nBefore we proceed any further, hear me speak.\n"
    tok = CharTokenizer.from_text(sample)
    assert tok.vocab_size == len(set(sample))
    assert tok.chars == sorted(set(sample))
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample

    save_path = tmp_path / "vocab.json"
    tok.save(save_path)
    loaded = CharTokenizer.load(save_path)
    assert loaded.chars == tok.chars
    assert loaded.encode(sample) == ids


def test_split_and_batch_shapes_match_spec(tmp_path: Path) -> None:
    # Construct synthetic text with exact Tiny Shakespeare length (1,115,394) and 65 unique chars
    alphabet = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    assert len(alphabet) == 65
    reps = (1_115_394 // len(alphabet)) + 1
    text = (alphabet * reps)[:1_115_394]
    text_path = tmp_path / "input.txt"
    text_path.write_text(text, encoding="utf-8")

    data = load_tiny_shakespeare(text_path, download=False)
    assert data.vocab_size == 65
    assert len(data.train_ids) == 1_003_854
    assert len(data.val_ids) == 111_540
    assert data.num_val_windows(64) == 1_742
    assert data.num_val_batches(32, 64) == 54

    rng = np.random.default_rng(42)
    x_tr, y_tr = sample_train_batch_np(data.train_ids, batch_size=32, seq_len=64, rng=rng)
    assert x_tr.shape == (32, 64)
    assert y_tr.shape == (32, 64)
    # Next-token shift property within each sampled window
    assert np.array_equal(x_tr[:, 1:], y_tr[:, :-1])

    val_batches = list(iter_val_batches_np(data.val_ids, batch_size=32, seq_len=64))
    assert len(val_batches) == 54
    total_val_targets = sum(y.size for _, y in val_batches)
    assert total_val_targets == 54 * 32 * 64 == 110_592
    for x_v, y_v in val_batches:
        assert x_v.shape == (32, 64)
        assert y_v.shape == (32, 64)
        assert np.array_equal(x_v[:, 1:], y_v[:, :-1])

    # Non-overlapping windows: adjacent sequences across batches are contiguous in val_ids
    flat_x = np.concatenate([x.reshape(-1) for x, _ in val_batches])
    flat_y = np.concatenate([y.reshape(-1) for _, y in val_batches])
    assert np.array_equal(flat_x, data.val_ids[:110_592])
    assert np.array_equal(flat_y, data.val_ids[1:110_593])
