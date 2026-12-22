"""The current raw-gyro trainer must obey the deployed model's history contract."""

from pathlib import Path

import numpy as np
import torch

from actuators import HydraulicActuatorNet
from training.train_booms import DEFAULT_MODEL, Predictor

ROOT = Path(__file__).resolve().parents[1]


def _zero_padded_history(values, index, taps):
    """Newest-first history ending at ``index`` with taps before row 0 zero-padded."""
    rows = index - np.arange(taps)
    history = np.zeros((taps,) + values.shape[1:], dtype=values.dtype)
    valid = rows >= 0
    history[valid] = values[rows[valid]]
    return history


@torch.no_grad()
def test_training_predictor_matches_the_deployed_history_reader():
    runtime = HydraulicActuatorNet(DEFAULT_MODEL, device="cpu", sim_dt=0.01)
    training = Predictor(DEFAULT_MODEL, "cpu")
    rng = np.random.default_rng(17)
    q = rng.normal(0, 0.1, (110, 4)).astype(np.float32)
    v = rng.normal(0, 0.2, (110, 4)).astype(np.float32)
    u = rng.uniform(-0.8, 0.8, (110, 3)).astype(np.float32)
    runs = []
    for run in range(2):
        runtime.reset()
        actual_run = []
        for i in range(len(q)):
            actual = runtime.predict_velocity(q[i], v[i], u[i])
            actual_run.append(actual)
            if run == 0:
                predicted = training.next_velocity(
                    torch.from_numpy(q[i : i + 1]),
                    torch.from_numpy(_zero_padded_history(v, i, 41)[None]),
                    torch.from_numpy(_zero_padded_history(u, i, 61)[None]),
                ).numpy()[0]
                np.testing.assert_allclose(predicted, actual, atol=2e-6, rtol=2e-6)
        runs.append(actual_run)
    np.testing.assert_allclose(runs[1][0], runs[0][0], atol=0, rtol=0)
    for again, first in zip(runs[1], runs[0]):
        np.testing.assert_allclose(again, first, atol=0, rtol=0)
