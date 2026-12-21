"""Contract validation tests for actuator normalizers and the booms training predictor."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from actuators import HydraulicActuatorNet
from training.train_booms import DEFAULT_MODEL, Predictor

ROOT = Path(__file__).resolve().parents[1]
MODEL_SLEW = ROOT / "models/model_slew"
MODEL_BOOMS_V5 = ROOT / "models/model_booms_v5"


def _copy_model(source: Path, tmp_path: Path) -> Path:
    target = tmp_path / source.name
    shutil.copytree(source, target)
    return target


def _replace_first(values: np.ndarray, replacement: float) -> np.ndarray:
    corrupted = values.copy()
    corrupted[0] = replacement
    return corrupted


@pytest.mark.parametrize(
    "name, corrupt",
    [
        ("x_std", lambda a: a[:-1]),
        ("x_std", lambda a: _replace_first(a, 0.0)),
        ("x_std", lambda a: _replace_first(a, -1.0)),
        ("x_mean", lambda a: _replace_first(a, np.nan)),
        ("y_mean", lambda a: a[:-1]),
        ("y_std", lambda a: a[:-1]),
        ("y_std", lambda a: _replace_first(a, 0.0)),
        ("y_std", lambda a: _replace_first(a, np.inf)),
    ],
)
def test_actuator_net_rejects_invalid_normalizers(tmp_path, name, corrupt):
    model = _copy_model(MODEL_SLEW, tmp_path)
    path = model / f"{name}.npy"
    np.save(path, corrupt(np.load(path)))

    with pytest.raises(ValueError, match=name):
        HydraulicActuatorNet(model, device="cpu")


def test_actuator_net_accepts_shipped_slew_model():
    net = HydraulicActuatorNet(MODEL_SLEW, device="cpu", sim_dt=0.01)
    assert net.num_joints == 1
    assert net.num_commands == 1


def _edit_meta(model_dir: Path, **updates):
    path = model_dir / "model_meta.json"
    meta = json.loads(path.read_text())
    meta.update(updates)
    path.write_text(json.dumps(meta))


@pytest.mark.parametrize(
    "case, expected",
    [
        ("target_mode", "target_mode"),
        ("include_q", "include_q"),
        ("history", "history contract"),
        ("x_mean", "x_mean"),
        ("x_std", "x_std"),
        ("y_mean", "y_mean"),
        ("y_std", "y_std"),
    ],
)
def test_predictor_rejects_noncanonical_models(tmp_path, case, expected):
    model = _copy_model(DEFAULT_MODEL, tmp_path)
    if case == "target_mode":
        _edit_meta(model, target_mode="velocity")
    elif case == "include_q":
        _edit_meta(model, include_q=False)
    elif case == "history":
        _edit_meta(model, hist_qdot=40)
    else:
        path = model / f"{case}.npy"
        np.save(path, np.load(path)[:-1])

    with pytest.raises(ValueError, match=expected):
        Predictor(model, "cpu")


@pytest.mark.parametrize("model_dir", [DEFAULT_MODEL, MODEL_BOOMS_V5])
def test_predictor_accepts_shipped_booms_models(model_dir):
    predictor = Predictor(model_dir, "cpu")
    assert predictor.src.num_joints == 4
    assert predictor.src.num_commands == 3
    assert predictor.src._x_mean.numel() == 231
    assert predictor.src._y_mean.numel() == 4
