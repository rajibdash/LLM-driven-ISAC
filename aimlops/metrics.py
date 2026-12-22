# Author: Rajib Dash
"""Performance metrics: NMSE for sensing, BER and achievable rate for communication."""

from __future__ import annotations

import numpy as np
import torch


def nmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Total squared error over total signal energy. Always predicting zero scores 1."""
    return float(np.sum((estimate - truth) ** 2) / np.sum(truth**2))


def rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def count_bit_errors(decided: torch.Tensor, labels: torch.Tensor, order: int) -> tuple[int, int]:
    """Returns (bit errors, data bits). Index bits are the Gray labels; -1 marks non-data."""
    bits = order.bit_length() - 1
    mask = labels >= 0
    difference = torch.bitwise_xor(decided[mask], labels[mask])
    errors = sum(int(((difference >> b) & 1).sum()) for b in range(bits))
    return errors, bits * int(mask.sum())


def achievable_rate(ber: float, order: int, data_fraction: float) -> float:
    """Hard-decision rate [bit per resource element]: a binary symmetric channel per bit."""
    p = min(max(ber, 1e-12), 0.5)
    entropy = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return float((order.bit_length() - 1) * (1 - entropy) * data_fraction)
