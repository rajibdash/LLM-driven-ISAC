# Author: Rajib Dash
import numpy as np
import pytest
import torch

from aimlops.metrics import achievable_rate, count_bit_errors, nmse


def test_nmse():
    truth = np.array([3.0, 4.0])
    assert nmse(truth, truth) == 0 and nmse(np.zeros(2), truth) == 1


def test_bit_errors_ignore_non_data():
    labels = torch.tensor([0, 5, -1])
    decided = torch.tensor([3, 5, 7])
    assert count_bit_errors(decided, labels, 32) == (2, 10)


def test_achievable_rate_limits():
    assert achievable_rate(0.0, 32, 0.5) == pytest.approx(2.5, abs=1e-6)
    assert achievable_rate(0.5, 32, 0.5) == pytest.approx(0.0)
