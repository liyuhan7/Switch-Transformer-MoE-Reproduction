from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
