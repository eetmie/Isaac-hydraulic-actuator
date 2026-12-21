"""Tests for shared deterministic training seeding."""

import random

import numpy as np
import pytest
import torch

from training.common import seed_everything


def test_seed_everything_repeats_all_rngs():
    seed_everything(123)
    first = (random.random(), float(np.random.rand()), torch.rand(4))
    seed_everything(123)
    second = (random.random(), float(np.random.rand()), torch.rand(4))
    assert first[0] == second[0]
    assert first[1] == second[1]
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=0)


@pytest.mark.parametrize("cuda_available", [True, False])
def test_seed_everything_seeds_cuda_only_when_available(monkeypatch, cuda_available):
    cpu_calls, cuda_calls = [], []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: cpu_calls.append(seed))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: cuda_calls.append(seed))
    seed_everything(9)
    assert cpu_calls == [9]
    assert cuda_calls == ([9] if cuda_available else [])
