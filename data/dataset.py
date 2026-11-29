from __future__ import annotations

import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .tokenizer import CharTokenizer

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_tiny_shakespeare(
    path: str | Path = "data/raw/input.txt",
    url: str = TINY_SHAKESPEARE_URL,
) -> Path:
    """Download Tiny Shakespeare text file if it does not already exist."""
    target = Path(path)
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as resp:
        raw = resp.read()
    target.write_bytes(raw)
    return target


@dataclass(frozen=True)
class TinyShakespeareData:
    tokenizer: CharTokenizer
    train_ids: np.ndarray
    val_ids: np.ndarray

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def num_val_windows(self, seq_len: int) -> int:
        return max(0, (len(self.val_ids) - 1) // seq_len)

    def num_val_batches(self, batch_size: int, seq_len: int) -> int:
        return self.num_val_windows(seq_len) // batch_size


def load_tiny_shakespeare(
    path: str | Path = "data/raw/input.txt",
    train_ratio: float = 0.9,
    download: bool = True,
) -> TinyShakespeareData:
    """Load Tiny Shakespeare and apply a chronological 90/10 train/val split."""
    file_path = download_tiny_shakespeare(path) if download else Path(path)
    text = file_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    all_ids = np.asarray(tokenizer.encode(text), dtype=np.int64)
    split_idx = int(len(all_ids) * train_ratio)
    return TinyShakespeareData(
        tokenizer=tokenizer,
        train_ids=all_ids[:split_idx],
        val_ids=all_ids[split_idx:],
    )


def sample_train_batch_np(
    train_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly sample batch_size windows of length seq_len + 1."""
    max_start = len(train_ids) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"train_ids length ({len(train_ids)}) is too short for seq_len ({seq_len})"
        )
    if rng is None:
        starts = np.random.randint(0, max_start, size=batch_size)
    else:
        starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(seq_len, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    x = train_ids[idx]
    y = train_ids[idx + 1]
    return x, y


def iter_val_batches_np(
    val_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield deterministic non-overlapping full validation batches of shape [B, S]."""
    num_windows = (len(val_ids) - 1) // seq_len
    num_full_batches = num_windows // batch_size
    used_windows = num_full_batches * batch_size
    if used_windows == 0:
        return
    total_tokens = used_windows * seq_len
    x_all = val_ids[:total_tokens].reshape(num_full_batches, batch_size, seq_len)
    y_all = val_ids[1 : total_tokens + 1].reshape(num_full_batches, batch_size, seq_len)
    for b in range(num_full_batches):
        yield x_all[b], y_all[b]


def sample_train_batch(
    train_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: Any,
    rng: np.random.Generator | None = None,
) -> tuple[Any, Any]:
    import torch

    x_np, y_np = sample_train_batch_np(train_ids, batch_size, seq_len, rng=rng)
    return (
        torch.from_numpy(x_np).to(device=device, dtype=torch.long),
        torch.from_numpy(y_np).to(device=device, dtype=torch.long),
    )


def iter_val_batches(
    val_ids: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: Any,
) -> Iterator[tuple[Any, Any]]:
    import torch

    for x_np, y_np in iter_val_batches_np(val_ids, batch_size, seq_len):
        yield (
            torch.from_numpy(x_np).to(device=device, dtype=torch.long),
            torch.from_numpy(y_np).to(device=device, dtype=torch.long),
        )
