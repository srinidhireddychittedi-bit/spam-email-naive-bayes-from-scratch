"""Small deterministic train/test split helper."""

from __future__ import annotations

import numpy as np


def train_test_split_indices(n_items: int, test_size: float = 0.2, random_state: int = 42):
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    rng = np.random.default_rng(random_state)
    indices = np.arange(n_items)
    rng.shuffle(indices)
    test_count = max(1, int(round(n_items * test_size)))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    return train_indices, test_indices

