import numpy as np
import torch

from actuators import HydraulicActuatorNet
from tests.test_release import ROOT
from training.train_slew import HU, HV, WARM, Slew


def test_training_rollout_matches_the_runtime_on_the_shipped_model():
    folder = ROOT / "models/model_slew"
    runtime = HydraulicActuatorNet(folder, device="cpu", sim_dt=0.01)
    model = Slew([64, 64], np.zeros((2, HV + HU), np.float32), np.zeros((2, 1), np.float32), "cpu")
    model.net.load_state_dict(torch.load(folder / "mlp_state_dict.pt", weights_only=True))
    model.xm, model.xs, model.ym, model.ys = (
        torch.tensor(np.load(folder / f"{n}.npy")).float() for n in ("x_mean", "x_std", "y_mean", "y_std")
    )
    u = np.clip(np.cumsum(np.random.default_rng(0).normal(0, 0.05, 400)), -1, 1).astype(np.float32)
    v, q, expected = np.zeros(1, np.float32), np.zeros(1, np.float32), []
    for k in range(len(u)):
        v = runtime.predict_velocity(q, v, u[k : k + 1])
        q = q + 0.01 * v
        expected.append(v[0])
    with torch.no_grad():
        got = model.rollout(
            torch.zeros(1, HV), torch.tensor(np.r_[np.zeros(WARM, np.float32), u])[None], len(u)
        )
    np.testing.assert_allclose(got[0].numpy(), expected, atol=1e-5)
